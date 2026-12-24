# TensorTrace — Part II: The Edit Layer

**Version:** 0.2 (Edit Layer addendum)
**Status:** The original design. Most of it is built; the table below says what is not.

> This document is part of the TensorTrace specification. The core visualizer is in [README.md](README.md); the technical architecture and Appendix A (module layout, patch table and stepper) are in [ARCHITECTURE.md](ARCHITECTURE.md).

## What Is Built

For how to use the edit layer, see [MANUAL.md, section 5.11](MANUAL.md#511-editing-weights-and-activations-part-ii).
The sections below describe the design as planned. The code differs from it as follows.

| Section | Planned | In the code |
|---|---|---|
| 9 | structural edits: force an expert, skip a layer | not built |
| 9.2 | selecting several objects with Shift or Ctrl; addresses such as `[head=3]` | not built; mark spheres for a chain instead |
| 10.1 | original and edited value side by side in the Inspector | not built; a ghost sphere shows the original size |
| 10.1 | bake into block | Q4_0 and Q8_0, from Python only (`PatchTable.put_baked`) |
| 10.2 | step-scoped edits | built, but some last longer than one step ([known gaps](docs/ONBOARDING.md#11-known-gaps)) |
| 11 | preview an edit before stepping | not built |
| 11, 14 | "what changed" pulse after each step | instead: color by change from the previous token, or compare recordings |
| 12 | ledger as a list under the scene | not built; Undo, Redo and Revert all exist |
| 12, 14 | branches side by side or overlaid | instead: a summary and a heat overlay, or compare recordings |
| 13 | a separate factor for each link of a chain | not built; one operation for the whole chain |
| 15 | export the ledger as an edit script | from Python (`edits.script.save_script`); the window has no button |
| 15 | sidecar patches for llama.cpp-style tools | written as TensorTrace's own JSON; no other tool is known to read it |
| 16 | divergence warning in the scene | from Python only (`divergence_threshold`) |

Built since, and not in this design: attention masks from the window, matrix surgeries, saving an
edited model as a new GGUF file ([MANUAL.md, section 5.14](MANUAL.md#514-tensor-surgeon)).

## Table of Contents

9. [What Can Be Edited](#9-what-can-be-edited)
10. [The Edit Overlay Architecture](#10-the-edit-overlay-architecture)
11. [The Editing Workflow — Editing at a Breakpoint](#11-the-editing-workflow--editing-at-a-breakpoint)
12. [The Edit Ledger, Undo, and Branching](#12-the-edit-ledger-undo-and-branching)
13. [Chain Tamping — Suppressing a Path of Activity](#13-chain-tamping--suppressing-a-path-of-activity)
14. [Visualizing Edits](#14-visualizing-edits)
15. [Export, Scripting, and Reproducibility](#15-export-scripting-and-reproducibility)
16. [Safety and Failure Modes](#16-safety-and-failure-modes)
17. [Limitations of the Edit Layer](#17-limitations-of-the-edit-layer)

---

# Part II — The Edit Layer

The original specification described TensorTrace as a *read-only* debugger: you can observe, step, and inspect, but the model's computation is immutable. This part adds the capability to **modify values at a breakpoint** — the equivalent of editing a variable in Visual Studio while execution is paused. This turns TensorTrace from an observatory into an experimental apparatus: you can disable a neuron, damp a chain of weights, clamp an activation, and then continue execution to observe how the downstream computation changes.

The design principle is that **edits are an overlay, not a mutation**. The GGUF file on disk is never written to. All modifications live in a session-scoped patch table that the executor consults at the moment it reads a value. This preserves the original model, makes every edit reversible, and enables branching and replay.

---

## 9. What Can Be Edited

Edits fall into three families, distinguished by what they modify and how long they persist.

| Family | Target | Lifetime | Example |
|---|---|---|---|
| **Weight edits** | Model parameters (tensors in the GGUF) | Persist across tokens for the session (or until reverted) | Set `blk.7.ffn_gate.weight[1342]` to 0.0 to disable one feed-forward neuron |
| **Activation edits** | Intermediate tensors at the current step | Transient — apply only to the current step/token unless pinned | Clamp the residual stream at layer 12, position 5, channel 88 to a fixed value |
| **Structural edits** | Attention masks, expert routing, layer skipping | Session-scoped, evaluated at execution time | Force MoE router to select expert 3 regardless of logits; mask token 2 out of attention for all heads in layer 9 |

### 9.1 Edit Operations

Every editable object supports the same set of primitive operations, chosen from the inspector panel or via a keyboard shortcut on the selected sphere:

| Operation | Effect | Typical use |
|---|---|---|
| **Set** | Replace the value with a user-specified float | Force a neuron to a known value; inject a signal |
| **Zero / Disable** | Set to 0.0 and mark as disabled | Remove a weight's contribution entirely |
| **Scale** | Multiply by a factor (e.g., `0.1`, `-1.0`) | "Tamp down" a weight or a whole chain by a uniform factor |
| **Clamp** | Bound the value to `[min, max]` | Prevent a runaway activation; test saturation behavior |
| **Add** | Add a delta to the current value | Perturb a representation slightly and observe sensitivity |
| **Mask** | Exclude from computation (for attention scores, expert routing) | Remove a token from attention; suppress an expert |
| **Freeze** | Pin the value so later steps cannot overwrite it | Hold a residual-stream channel constant across layers |

### 9.2 Edit Granularity and Addressing

Edits can be applied at any level of the tensor hierarchy, and the addressing scheme is uniform:

- **Single element** — one weight or one activation: `blk.7.attn_q.weight[1342]`
- **Slice** — a row, a column, a head, a channel range: `blk.7.attn_q.weight[:, 88]`, `blk.7.attn_q.weight[head=3]`
- **Named group** — a logical unit the architecture recognizes: an attention head, a feed-forward neuron, a MoE expert, a layer-norm channel
- **Whole tensor** — scale an entire projection matrix by a factor (useful for testing layer ablation)

Selecting a sphere and holding **Shift** extends the selection to a contiguous slice; **Ctrl** adds discontiguous spheres to the selection. The inspector shows the aggregate effect of a multi-object edit (e.g., "scale 256 weights by 0.25") before it is committed.

---

## 10. The Edit Overlay Architecture

Edits are stored in a **patch table** — a sparse map from `(tensor_name, index)` to an `EditRecord`. The executor consults the patch table at the point of read, after dequantization, so the edit takes effect regardless of the tensor's quantization format.

```text
EditRecord {
    tensor:      str            # e.g. "blk.7.ffn_gate.weight"
    index:       tuple[int,...] # element or slice coordinates
    op:          SET | SCALE | ADD | CLAMP | ZERO | MASK | FREEZE
    value:       float | tuple  # operand
    scope:       WEIGHT | ACTIVATION | STRUCTURAL
    lifetime:    STEP | TOKEN | SESSION
    label:       str            # user-facing name, e.g. "disable neuron 1342"
    created_at:  (layer, op, token_pos)  # execution point where the edit was made
}
```

*The proposed Python signatures for `EditRecord` and the `PatchTable` are given in [ARCHITECTURE.md](ARCHITECTURE.md#a3-patch-table).*

### 10.1 Editing Quantized Tensors

This is the technically interesting case. A Q4_K block packs 256 values into 144 bytes; you cannot simply write a float32 into the block without either re-quantizing the whole block or breaking the block's arithmetic. TensorTrace uses override semantics:

- The executor dequantizes the block as usual.
- It then checks the patch table for any `EditRecord` covering the requested index.
- If an override exists, the override value is substituted after dequantization and before the multiply-accumulate.

This means an edit is exact — setting a weight to 0.0 produces exactly 0.0, not the nearest representable Q4_K value — and it never corrupts the file. The inspector shows both values side by side when a quantized tensor is edited: the original dequantized value (greyed out) and the override (highlighted), with the block's `d`, `dmin`, and `scale` metadata visible for reference.

For edits that are representable in the block format (e.g., zeroing an element, which Q4_K can encode exactly), TensorTrace optionally offers a "bake into block" mode that re-quantizes the affected block in memory, so the edit participates in the block's scale arithmetic exactly as the original values do. This is slower and lossy for arbitrary values, and is clearly badged as such in the inspector; the default remains the exact override.

### 10.2 Persistence and Scope

Every edit carries an explicit lifetime, and the UI makes the distinction visible:

- **Step-scoped** edits revert automatically when the user steps past the operation that produced them. Useful for "what if this activation had been X" without contaminating the rest of the run.
- **Token-scoped** edits persist for the current token's forward pass but revert when the next token begins. Useful for probing a single token's path.
- **Session-scoped** weight edits persist across tokens until explicitly reverted. Useful for "I want to disable this neuron for the whole prompt and see what happens."

A scope selector in the inspector toolbar sets the lifetime of new edits, and an edit ledger (section 12) shows every active edit with its scope and a one-click revert.

---

## 11. The Editing Workflow — Editing at a Breakpoint

The interaction model is deliberately close to a source-level debugger. The user pauses at a breakpoint, selects an object in the scene, edits it, and continues — and the edit takes effect on the next step.

1. **Pause at a breakpoint.** Execution halts at the breakpoint (layer, tensor, token position, or numeric condition). The scene shows the state at that moment; the residual-stream column and attention arcs are frozen.
2. **Select and inspect.** Click a sphere or arc. The inspector shows its value, tensor metadata, quantization type, and (for activations) its contribution to the residual stream.
3. **Edit.** Choose an operation from the inspector or the context menu. The sphere updates immediately to reflect the pending edit — a pin badge appears on the sphere, and its color shifts to the edited value so the change is visible before execution resumes.
4. **Preview the effect (optional).** Before stepping, the user can request a local recompute of the current operation with the edit applied, showing the immediate downstream tensor without committing to a full step. This is the analogue of "evaluate expression" in a debugger.
5. **Step or continue.** The next step reads the overridden value. Downstream spheres update as the new value propagates; the user watches the change spread through the network.

A "what changed?" diff view is available after each step: it highlights the spheres whose values differ from the pre-edit baseline, so the propagation of an edit is immediately legible even in a dense scene.

---

## 12. The Edit Ledger, Undo, and Branching

Every edit is recorded in an edit ledger — a chronological, filterable list docked below the scene. Each entry shows the tensor, index, operation, value, scope, the execution point where it was created, and a revert button.

- **Undo / Redo** operate on the ledger like a command history; Ctrl+Z reverts the most recent edit.
- **Revert all** restores the pristine model state in one action.
- **Branching** — the user can fork the execution at the current breakpoint into a new branch, make a set of edits, and run the branch to completion. The original branch remains untouched. Branches are shown side by side in a comparison view, with sphere colors and attention arcs overlaid, and with the diff view highlighting where the two branches diverge. This is the mechanism for the "tamp down a chain and compare" workflow: branch A is the baseline, branch B has the chain damped, and the comparison view shows exactly which downstream activations changed.
- **Checkpointing for replay** — at any breakpoint the user can snapshot the execution state (residual stream, KV cache, position, RNG state if sampled). A snapshot allows edits to be tested by replaying from the checkpoint rather than re-running the whole prompt, which makes iterative experimentation practical even though the tool is slow.

---

## 13. Chain Tamping — Suppressing a Path of Activity

The specific workflow the user described — observing a query's flow, then disabling or damping the neurons along that path — is supported as a first-class mode called Tamp.

- **Trace.** Step through the token's forward pass and let the attention trails accumulate. The user marks the spheres that fire in sequence — the "chain" — by clicking each one with the Mark tool. Marked spheres are collected in a chain tray.
- **Tamp.** With the chain assembled, the user applies a uniform operation to the whole tray: Scale by 0.1, Zero all, or a per-element factor. Because the chain is a heterogeneous set of objects (some weights, some activations, possibly across layers), the operation is dispatched by scope: weight entries become session-scoped weight edits, activation entries become token-scoped activation edits.
- **Replay from checkpoint.** The chain is tamped and execution replays from the checkpoint taken before the chain fired. The user watches the downstream effect: which spheres go dark, which attention arcs disappear, which alternative paths light up.
- **Iterate.** The chain tray remains available, so the user can loosen one element, tamp another harder, and replay again — building up an understanding of which links in the chain are load-bearing.

A conditional tamp variant turns the chain into an automated rule: "whenever blk.7.attn_q.weight fires above 0.5, scale it by 0.1." This is the equivalent of a data breakpoint with a side effect, and it is how the user tamps a chain that fires repeatedly across tokens without editing each occurrence by hand.

---

## 14. Visualizing Edits

Edits must be visible in the scene at all times, so the user never mistakes an edited computation for an unedited one.

- **Pin badge** — every edited sphere carries a small pin glyph and a colored ring. The ring color encodes the operation (blue = scale, red = zero, amber = clamp, green = set).
- **Original-value ghost** — when a sphere is selected and edited, a faint outline shows the original value, so the magnitude and direction of the change are visible at a glance.
- **Edited-layer tint** — a layer plane containing any active edit is tinted at its edge, and the layer index in the vertical stack carries an edit count badge.
- **Diff view** — after each step following an edit, spheres whose values differ from the pre-edit baseline pulse briefly and remain outlined, making the propagation of the change through the network traceable.
- **Branch comparison** — in branch mode, the scene renders two overlaid sets of spheres (baseline and edited) with a shared camera, so differences in activation magnitude and attention geometry are directly comparable.

---

## 15. Export, Scripting, and Reproducibility

An experimental edit session is only useful if it can be reproduced. The edit ledger is exportable in two forms:

- **Edit script (YAML/JSON)** — a declarative record of every edit, its scope, and the breakpoint conditions under which it was applied. A script can be loaded into a fresh session to recreate the experiment, or edited by hand to run batch experiments (e.g., sweeping a scale factor over a range of values).
- **Patch file (GGUF-compatible)** — for session-scoped weight edits, an optional export produces a sidecar patch that llama.cpp-style tools can apply at load time, so an edit discovered interactively in TensorTrace can be carried into production inference for validation. The patch records the original value, the override, and the quantization metadata, so the receiving tool can apply the same override-after-dequantize semantics.

The ledger also supports intervention logs — a machine-readable trace of every breakpoint hit, edit applied, and downstream delta observed — which can be consumed by analysis scripts for quantitative follow-up (e.g., "how often did disabling neuron 1342 change the top-1 logit?").

---

## 16. Safety and Failure Modes

Editing a live computation can break the model in ways that are instructive but occasionally confusing. TensorTrace treats this as a first-class concern:

- **NaN / Inf detection** — the executor checks for non-finite values after every operation and halts with a clear indicator on the offending sphere, rather than silently propagating NaNs through the rest of the network.
- **Divergence warning** — if an edit causes the residual-stream norm to exceed a configurable threshold (a proxy for "the model has left its training distribution"), the scene flags the affected layer and the diff view shows the norm trajectory.
- **Irreversibility guard** — "bake into block" edits (section 10.1) are explicitly marked as lossy, and the original block bytes are retained in the ledger so the block can be restored exactly.
- **Read-only guarantee** — the GGUF file is opened read-only; no code path writes to it. All persistence is via the sidecar patch file.

---

## 17. Limitations of the Edit Layer

- **MoE expert internals** remain aggregate: a user can force an expert to be selected or suppressed via a structural edit, and can see the expert's aggregate contribution, but cannot yet single-step inside an individual expert's feed-forward computation in the initial release.
- **Conditional tamp rules** are evaluated at the granularity of a step event; a rule that depends on a value produced within a fused operation (e.g., inside a quantized matmul kernel) requires stepping into that operation first.
- **Branch comparison** is pairwise; comparing three or more branches simultaneously is deferred to a later release.
- **Edit performance** — because edits are applied after dequantization and checked per read, dense edits (scaling an entire tensor element-by-element) impose a measurable per-step cost. The tool remains intentionally slow, but the user should expect dense edits to be slower than sparse ones.
