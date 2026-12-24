# TensorTrace — A Single-Step Neural Activity Visualizer for Open-Weight LLMs

**Version:** 0.2 — implemented end to end (executor, 3D scene, interactive
shell, edit layer, probing/abliteration, export)
**Format target:** GGUF v3 (quantized and full-precision tensors)

![TensorTrace flying through Qwen3-0.6B](docs/screenshot.png)

The scene above is real: the residual/head/FFN sphere rows, attention arcs,
token strip, and HUD of a Qwen3-0.6B forward pass, rendered by
`tensortrace render` — and flyable in a live window with
`tensortrace fly MODEL --prompt "..."`.

---

## About This Repository

The specification is split across three documents:

- **[README.md](README.md)** (this file) — the core visualizer: overview, capabilities, user experience, supported models, performance characteristics, target audience, and limitations.
- **[ARCHITECTURE.md](ARCHITECTURE.md)** — the technical architecture, plus Appendix A: a proposed Python module layout and class signatures for the patch table and stepper.
- **[PART-II-EDIT-LAYER.md](PART-II-EDIT-LAYER.md)** — Part II: the edit layer — editing, persistence, the workflow, the edit ledger, chain tamping, visualization, export, safety, and limitations.
- **[IMPLEMENTATION-PLAN.md](IMPLEMENTATION-PLAN.md)** — the build plan: design outline, phased steps, testing strategy, risks, and milestones.
- **[MANUAL.md](MANUAL.md)** — the user manual: installation, model setup, command reference, Python API, and troubleshooting.

---

## Table of Contents

**Part I — Core Visualizer**
1. [Overview](#1-overview)
2. [Core Capabilities](#2-core-capabilities)
3. [User Experience](#3-user-experience)
4. [Technical Architecture](ARCHITECTURE.md#4-technical-architecture)
5. [Supported Models and Formats](#5-supported-models-and-formats)
6. [Performance Characteristics](#6-performance-characteristics)
7. [Target Audience and Use Cases](#7-target-audience-and-use-cases)
8. [Limitations and Scope](#8-limitations-and-scope)

**Part II — The Edit Layer** — [PART-II-EDIT-LAYER.md](PART-II-EDIT-LAYER.md)
9. [What Can Be Edited](PART-II-EDIT-LAYER.md#9-what-can-be-edited)
10. [The Edit Overlay Architecture](PART-II-EDIT-LAYER.md#10-the-edit-overlay-architecture)
11. [The Editing Workflow — Editing at a Breakpoint](PART-II-EDIT-LAYER.md#11-the-editing-workflow--editing-at-a-breakpoint)
12. [The Edit Ledger, Undo, and Branching](PART-II-EDIT-LAYER.md#12-the-edit-ledger-undo-and-branching)
13. [Chain Tamping — Suppressing a Path of Activity](PART-II-EDIT-LAYER.md#13-chain-tamping--suppressing-a-path-of-activity)
14. [Visualizing Edits](PART-II-EDIT-LAYER.md#14-visualizing-edits)
15. [Export, Scripting, and Reproducibility](PART-II-EDIT-LAYER.md#15-export-scripting-and-reproducibility)
16. [Safety and Failure Modes](PART-II-EDIT-LAYER.md#16-safety-and-failure-modes)
17. [Limitations of the Edit Layer](PART-II-EDIT-LAYER.md#17-limitations-of-the-edit-layer)

---

# Part I — Core Visualizer

## 1. Overview

**TensorTrace** is a Python-based interactive debugger for transformer language models that renders the internal computation of a forward pass as a navigable 3D scene. Instead of treating inference as a black box, TensorTrace exposes every token, every layer, and every weight as inspectable objects, allowing the user to single-step through the model exactly as one would step through code in a traditional debugger.

The tool is **intentionally slow**. It is not optimized for throughput; it is optimized for *seeing*. Each forward step is decomposed into individual operations, and the resulting activations are surfaced visually before the next operation is allowed to proceed. The target user is a researcher, educator, or engineer who wants to build mechanistic intuition by watching a token's "path of neural activity" propagate through the network, one layer at a time.

TensorTrace loads GGUF files directly, supporting both quantized tensors (Q4_K, Q5_K, Q6_K, Q8_0, and related block formats) and full-precision tensors (F16, F32, BF16), and dequantizes only the slices needed for the current visualization step, keeping memory pressure bounded even for large models.

---

## 2. Core Capabilities

### 2.1 GGUF-First Model Loading

TensorTrace reads GGUF v3 files natively and exposes the full tensor index, metadata, and quantization type of every weight. Quantized weights are dequantized on demand using block-aware decoders that match ggml's arithmetic, so the values rendered on screen are the values the model actually computes with — not approximations.

| Quantization family | Block size (values) | Bytes per block | Dequantization path |
|---|---|---|---|
| Q4_0 / Q8_0 | 32 | 18 / 34 | f16 scale + packed quants |
| Q4_K | 256 | 144 | d + dmin + scales + 4-bit quants |
| Q5_K | 256 | 176 | d + dmin + scales + quants + high bits |
| Q6_K | 256 | 210 | ql + qh + scales + d |
| Q8_K (activations) | 256 | 292 | f32 scale + int8 quants + bsums |
| F16 / F32 / BF16 | — | full precision | direct tensor read |

The loader distinguishes between *weight tensors* (which may be quantized) and *activation tensors* (which are usually full precision), and it surfaces the quantization type in the inspector panel whenever a tensor is selected. For models that use mixed quantization — for example, Q4_K attention projections with Q6_K feed-forward weights — TensorTrace dequantizes each tensor according to its own type, so the visualization remains faithful to the model's actual numerical behavior.

### 2.2 Token-Level Single-Step Execution

The execution model is a **coroutine-based stepper**. Given an input prompt, TensorTrace tokenizes the text and constructs a sequence of computational steps: embedding lookup, per-layer attention (Q/K/V projection, attention score computation, value aggregation, output projection), feed-forward projection, activation function, residual addition, and final logit projection.

At each step the user can:

- **Step Over** — execute the operation and advance to the next one, updating the 3D view.
- **Step Into** — for operations that themselves consist of sub-operations (e.g., a quantized matmul), decompose the operation into its block-level or element-level execution and visualize the intermediate values.
- **Step Out** — skip the remainder of the current layer and advance to the next layer, preserving the residual stream state.
- **Continue** — run until the next breakpoint (set on a layer, a tensor, a token position, or a condition such as "attention weight > 0.3").

Because the stepper yields control after every primitive operation, the user can observe *when* a particular weight becomes active, *how strongly* it fires, and *what value* it contributes to the residual stream, without needing to predefine hooks for every possible operation.

### 2.3 3D Sphere-Based Layer Visualization

Each layer is rendered as a horizontal plane of spheres. A sphere's **color** encodes its activation magnitude (a diverging colormap: cool for near-zero or negative, warm for high positive), and its **size** encodes the L2 norm of the corresponding tensor slice when that slice is too large to display element-by-element. Overlayed text labels show the exact dequantized value for the currently selected sphere, and a side panel shows the full tensor metadata: shape, quantization type, block count, and the numerical range of the slice.

The layer planes are stacked vertically in execution order, with the embedding layer at the bottom and the output projection at the top. Attention heads within a layer are arranged as sub-rows, so the user can see at a glance which heads are active for the current token and which are quiescent.

Rendering is handled by **PyVista**, which wraps VTK and can comfortably render tens of thousands of spheres with native point picking and per-object color mapping. Because the tool is deliberately slow, the rendering budget is spent on clarity rather than frame rate: each step triggers a full redraw of the scene graph, and the camera automatically frames the active region of the network.

### 2.4 Attention Trails

When a token attends to earlier tokens in the sequence, TensorTrace draws **arcs** between the query token's position and the key positions it attends to. The arc width and opacity are proportional to the attention weight, and the arc is colored by the head that produced it. Trails persist across steps, so the user can see the *accumulated* attention pattern build up as the token moves through the layers, rather than only viewing a static heatmap.

This is the visual equivalent of watching a call stack: the token "reaches back" to previous tokens, and the arcs show which earlier representations are being read and how strongly. Because the arcs are rendered in the same 3D scene as the layer spheres, the user can rotate the camera and see the attention geometry in relation to the layer structure.

### 2.5 Click-to-Inspect State

Every sphere, arc, and label is a **pickable object**. Clicking a sphere opens an inspector panel showing:

- The full tensor name and shape.
- The quantization type and block layout (for quantized tensors).
- The dequantized values for the selected slice, with a button to expand the raw block bytes for verification.
- The gradient (if available) or the contribution of that slice to the current residual stream.

Clicking an attention arc shows the query token, key token, head index, layer index, and the exact attention weight. This is the closest analogue to examining a variable in a debugger: the user points at the thing that fired, and the tool shows what it contains and why it fired.

---

## 3. User Experience

### 3.1 Workflow

1. **Load a model.** `tensortrace load path/to/model.gguf` opens a file browser or accepts a path. The tensor index is displayed, and the user selects the layers or tensors to include in the visual scene (the full model can be loaded, but rendering all layers at once may be deferred until the user zooms in).
2. **Enter text.** The prompt is tokenized, and the token sequence is displayed as a horizontal strip at the bottom of the scene. Each token is a clickable object.
3. **Step through execution.** The user steps over operations, stepping into quantized matmuls or attention score computations when finer granularity is needed.
4. **Inspect.** Clicking a sphere, arc, or token updates the inspector panel. The panel is docked to the right of the 3D view and stays synchronized with the current execution step.
5. **Set breakpoints.** The user can set a breakpoint on a layer, a tensor name pattern, a token position, or a numerical condition. Execution pauses at the breakpoint and the scene updates to show the state at that moment.

### 3.2 Visual Design

- **Layer planes** are separated by a configurable vertical gap. A translucent residual-stream "column" connects corresponding positions across layers, so the user can trace a token's representation as it moves upward.
- **Active tokens** are highlighted in the token strip; the currently executing operation is highlighted in the layer plane.
- **Quantization metadata** is always visible for the selected tensor: a small badge shows `Q4_K`, `Q6_K`, `F16`, etc., and hovering over the badge shows the block layout.
- **Attention arcs** fade with age: arcs from the current step are bright, and arcs from earlier steps become progressively more transparent, so the scene does not become visually saturated over long sequences.

---

*Section 4 (Technical Architecture) lives in [ARCHITECTURE.md](ARCHITECTURE.md).*

---

## 5. Supported Models and Formats

TensorTrace is **architecture-agnostic at the tensor level**: it does not require a model-specific implementation to load and visualize tensors, because GGUF provides a uniform tensor index and naming convention. It does, however, need a small amount of architecture-specific knowledge to know which tensors correspond to attention Q/K/V projections, feed-forward weights, and layer norms, so that the scene can arrange them meaningfully.

The initial release targets the **Qwen family** (including Qwen3, Qwen3.5, and Qwen4-style architectures) and **Llama-family** models, with a generic fallback that displays tensors in declaration order when the architecture is not recognized. Qwen-specific support includes:

- Correct handling of grouped-query attention (GQA) and multi-head attention layouts.
- Recognition of MoE router tensors and expert weight naming patterns.
- Support for hybrid layers (e.g., Gated DeltaNet layers in Qwen3.5/3.8, which use linear-attention state tensors alongside standard attention).

The tool does **not** require the model to be runnable by `llama.cpp` or `transformers`; it reads the GGUF directly and executes the mathematical operations defined by the tensor names and shapes. This means it can visualize models that are not yet supported by mainstream inference engines, provided the GGUF contains the necessary tensors.

---

## 6. Performance Characteristics

TensorTrace is **intentionally not fast**. The design goal is inspectability, not throughput. The following design choices make the tool slow by construction:

- **Per-operation yielding.** The execution engine yields after every primitive operation, not after every layer. A single token's forward pass through a 40-layer model therefore produces hundreds of step events, each of which requires a scene update.
- **On-demand dequantization.** Quantized tensors are dequantized only for the slice being visualized. This keeps memory usage low but adds latency to each step, because the dequantizer must decode the relevant blocks before the scene can render.
- **Full redraws.** The 3D scene is redrawn after every step, including recomputation of sphere positions, colors, and labels. PyVista's rendering pipeline is used in a conservative mode that favors correctness over frame rate.
- **Synchronous inspector updates.** The inspector panel is updated synchronously with each step, so the user always sees a consistent state. This prevents race conditions between the execution thread and the UI thread, at the cost of additional per-step latency.

The result is a tool that may take **seconds or tens of seconds per token** on a large model, depending on the number of layers and the quantization format. This is acceptable — even desirable — for the intended use case: the user is not trying to generate text quickly; they are trying to *understand* what happens as a token moves through the network.

---

## 7. Target Audience and Use Cases

- **Mechanistic interpretability researchers** who want to inspect individual weights and activations without writing ad-hoc hooking code for every model. TensorTrace provides a uniform interface over GGUF tensors and a visual record of the execution path.
- **Educators and students** who want to build intuition for how transformers process tokens. The single-step metaphor and 3D scene make the computation tangible in a way that static attention heatmaps do not.
- **Engineers debugging unexpected model behavior** who need to see which layers or tensors deviate from expected activation patterns. The click-to-inspect feature and breakpoint system turn the model into a debuggable system rather than a black box.
- **Model developers evaluating quantization** who want to compare the activation patterns of a quantized model against a full-precision reference. Because TensorTrace dequantizes on demand and displays the actual numerical values, the user can step through the same token in both models and compare sphere colors and inspector values side by side.

---

## 8. Limitations and Scope

- **Speed.** The tool is deliberately slow and is not suitable for interactive text generation or production inference.
- **Architecture coverage.** While the tensor loader is generic, the scene arrangement and operation semantics are architecture-aware. Unrecognized architectures fall back to a declaration-order display, which is less informative.
- **MoE visualization.** Router logits and expert selections are surfaced as step events, but the full expert computation is not decomposed into per-expert sub-steps in the initial release; the user sees *which* experts fired and *their aggregate contribution*, not the internal computation of each expert.
- **MoE coverage.** Mixtral-style and Qwen3 MoE gating (softmax, top-k, renormalized) is implemented; Qwen3 MoE is checked against `llama.cpp` on a small random model, not yet on a released one. **Qwen2 MoE is not supported**: it adds a shared expert and does not renormalize, so TensorTrace refuses to run it. The Tensor Surgeon does not support any MoE model.
- **GGUF only.** The initial release targets GGUF files. Support for other formats (safetensors, PyTorch checkpoints) is out of scope for the first version, because the GGUF block-quantization structure is central to the tool's dequantization-on-demand design.

---

TensorTrace is the neural-network equivalent of a hardware single-step debugger: it does not make the model faster, it makes the model **visible**. By combining GGUF-native loading, block-aware dequantization, coroutine-level execution stepping, and 3D sphere-based rendering, it gives researchers and educators a way to watch a token's path through a transformer as a sequence of inspectable events — one layer, one weight, one attention arc at a time.

---

## Where to Go Next

- **[ARCHITECTURE.md](ARCHITECTURE.md)** — component architecture, the execution/visualization separation, and Appendix A with the proposed Python module layout and class signatures for the patch table and stepper.
- **[PART-II-EDIT-LAYER.md](PART-II-EDIT-LAYER.md)** — the edit layer: modifying values at a breakpoint, patch-table semantics, the editing workflow, chain tamping, and reproducibility.
- **[IMPLEMENTATION-PLAN.md](IMPLEMENTATION-PLAN.md)** — the design outline and step-by-step build plan for implementing TensorTrace in Python.
- **[MANUAL.md](MANUAL.md)** — how to install, run, and use TensorTrace (commands, breakpoints, Python API, troubleshooting).
