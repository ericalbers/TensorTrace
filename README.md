# TensorTrace: see inside, explain and edit open-weight LLMs

[![CI](https://github.com/ericalbers/TensorTrace/actions/workflows/ci.yml/badge.svg)](https://github.com/ericalbers/TensorTrace/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)
![Model format: GGUF](https://img.shields.io/badge/models-GGUF-orange.svg)

**A 3D step-by-step visualizer, debugger and weight editor for language models that run on your own
computer.**

![The 3-D view of Qwen3-0.6B](docs/screenshot.png)

TensorTrace is an open-source tool for **LLM interpretability and model editing**. It runs a
GGUF language model (Llama, Qwen, Gemma, Phi, Mistral and others) one operation at a time and draws what happens as a
3-D scene you can fly through, click on and change. The picture above is a real forward pass of
Qwen3-0.6B.

- **See inside a transformer:** attention heads, neurons, weights, latent space, logit lens.
- **Find out why** it predicted a word, and which parts did it.
- **Change its behavior:** remove a direction (abliteration), scale heads and neurons, score the
  result, and export a new `.gguf` file.
- **Compare** prompts, runs and models, and combine two models.
- **Let an LLM agent do it:** JSON commands and an MCP server. Agents: start with
  [llms.txt](llms.txt) and [the agent guide](docs/AGENTS-GUIDE.md).

Install it and open a small model (Linux, Python 3.12 or later, about 4 GB of free memory):

```bash
git clone https://github.com/ericalbers/TensorTrace.git && cd TensorTrace
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[viz,tokenizer]"
mkdir -p models && curl -L -o models/Qwen3-0.6B-Q4_K_M.gguf \
  https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q4_K_M.gguf
tensortrace ui models/Qwen3-0.6B-Q4_K_M.gguf --prompt "The capital of France is" --tokenizer llamacpp
```

Without a window, the same model can be asked, explained and edited:

```bash
M=models/Qwen3-0.6B-Q4_K_M.gguf
tensortrace ask $M --prompt "Who wrote Romeo and Juliet?" --chat --tokens 20
tensortrace explain $M --prompt "The capital of France is"
tensortrace patch new $M fix.json
tensortrace patch add fix.json --scale L20.H13 --factor 0      # silence one attention head
tensortrace patch export fix.json edited.gguf                  # save the change as a new model
```

[MANUAL.md](MANUAL.md) explains how to install it and get a model, and has
[more example commands](MANUAL.md#43-example-commands-to-start-with).

---

## Documentation

| Read | For |
|---|---|
| [ericalbers.github.io/TensorTrace](https://ericalbers.github.io/TensorTrace/) | what TensorTrace can do, on one page to show to others (source: [docs/overview/index.html](docs/overview/index.html)) |
| [docs/TensorTrace-overview.pptx](docs/TensorTrace-overview.pptx) | presenting TensorTrace: 17 slides with speaker notes |
| [docs/TensorTrace-user-guide.pptx](docs/TensorTrace-user-guide.pptx) | learning the window: every tab and feature on a slide, with captures and steps |
| [MANUAL.md](MANUAL.md) | installing and using TensorTrace: the window, every command, the Python API |
| [docs/ONBOARDING.md](docs/ONBOARDING.md) | working on the code: a guided tour with diagrams. **New engineers start here** |
| [docs/diagrams/](docs/diagrams/) | the same diagrams as Mermaid files |
| [docs/DISTILLATION-PLAN.md](docs/DISTILLATION-PLAN.md) | training one model on the skills of two: the plan and its results so far. The code is a separate project |
| [ARCHITECTURE.md](ARCHITECTURE.md) | the rules the design depends on, and the main types |
| [PART-II-EDIT-LAYER.md](PART-II-EDIT-LAYER.md) | the design of the edit layer, and which parts of it are built |
| [IMPLEMENTATION-PLAN.md](IMPLEMENTATION-PLAN.md) | the original build plan, kept for history |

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

TensorTrace is an interactive debugger for transformer language models, written in Python. It
steps through a model the way a debugger steps through code: every token, layer, head, neuron
and weight can be inspected, and changed, while the model is paused.

It is **intentionally slow**. It is built for *seeing*, not for generating text quickly. It is
meant for researchers, teachers and engineers who want to understand what a model does with a
token.

It reads GGUF files directly and decodes only the weights each step needs. It keeps what it
decoded for the next token if there is memory to spare.

---

## 2. Core Capabilities

### 2.1 GGUF-First Model Loading

TensorTrace reads GGUF v3 files and shows every tensor's shape, quantization type and raw
block bytes. Quantized weights are decoded on demand. The decoders are checked bit for bit
against llama.cpp's own.

| Quantization family | Block size (values) | Bytes per block | Dequantization path |
|---|---|---|---|
| Q4_0 / Q8_0 | 32 | 18 / 34 | f16 scale + packed quants |
| Q5_0 | 32 | 22 | f16 scale + 4-bit quants + high bits |
| Q4_1 / Q5_1 | 32 | 20 / 24 | f16 scale + f16 minimum + packed quants |
| Q2_K | 256 | 84 | d + dmin + scales + 2-bit quants |
| Q3_K | 256 | 110 | d + scales + 2-bit quants + high bits |
| Q4_K | 256 | 144 | d + dmin + scales + 4-bit quants |
| Q5_K | 256 | 176 | d + dmin + scales + quants + high bits |
| Q6_K | 256 | 210 | ql + qh + scales + d |
| Q8_K (activations) | 256 | 292 | f32 scale + int8 quants + bsums |
| IQ1_S / IQ1_M | 256 | 50 / 56 | scales + lookup table of 8 values at a time |
| IQ2_XXS / IQ2_XS / IQ2_S | 256 | 66 / 74 / 82 | scales + signs + lookup table |
| IQ3_XXS / IQ3_S | 256 | 98 / 110 | scales + signs + lookup table |
| IQ4_NL / IQ4_XS | 32 / 256 | 18 / 136 | scales + 16 unevenly spaced levels |
| F16 / F32 / BF16 | — | full precision | direct tensor read |

Models that mix formats work: each tensor is decoded according to its own type.

### 2.2 Token-Level Single-Step Execution

The model runs as a Python generator that stops after every operation: embedding lookup,
normalization, attention (projections, scores, softmax, values, output), feed-forward
projections, activation, residual additions and the final scores. You can:

- **Step Over** — run one operation.
- **Step Into** — run one operation and show a matrix product in chunks of rows.
- **Next Layer / Next Token** — run ahead without skipping anything in the display.
- **Continue** — run to a breakpoint on a layer, tensor, token or condition, such as
  `values.max() > 0.3`.
- **Play** — step automatically at a chosen speed.

### 2.3 3D Sphere-Based Layer Visualization

Each layer is a horizontal plane of spheres, with the embedding at the bottom and the output
at the top. A plane has a row for the attention heads, one for the residual stream and one for
the feed-forward neurons.

**Color** shows the value: dark is near zero, blue to cyan negative, red to yellow positive.
**Size** follows magnitude. A long row is drawn with fewer spheres than channels; each sphere
then shows the strongest channel of its group.

**Flow lines** show the largest contributions between spheres: orange adds, blue subtracts.

### 2.4 Attention Trails

When a token reads earlier tokens, **arcs** join them. The color tells which head is reading
and the brightness how strongly. Arcs of different heads fan out, so each has its own curve,
and older ones fade.

### 2.5 Click-to-Inspect State

Click a sphere to see its value, what feeds it, what it feeds and the tensors behind it. Click
an arc to see which token reads which, in which layer and head, and with what share of
attention. Press **F** to fly to the object and show only what is connected to it.

A word such as *Plant* can also be **lit up**: the neurons, heads and channels that make up its
vector shine in every layer, without running a prompt.

The **Vectors** tab draws the path of a token, or of any word you type, through the layers, with
**trails** for the neurons and heads that moved it. Click one for its **dossier**: what was
measured about that part, and a test of what the model predicts without it.

### 2.6 Recording, Replay and Comparison

Every run is recorded and can be replayed without computing it again. Two recordings can be
compared, to see where two prompts, or one prompt with and without an edit, part ways. A
**prediction chain** follows the predicted word back through the heads and neurons that
contributed most.

### 2.7 Editing

Any neuron, channel, head or weight can be set, scaled, zeroed or clamped, and a head can be
kept from reading a token. Edits live in memory and can be undone. The **Tensor Surgeon** finds
what separates two sets of prompts, searches for the best way to remove it from the weights, and can save the result as a
*new* GGUF file. The original file is never changed.

### 2.8 Concepts and Circuits

With a published concept set for the model, the **Concepts** tab shows which ideas are active at
each word and what happens without them. The **Circuit** tab draws how they lead from the prompt to
the answer, and a concept can be weakened or strengthened in the weights. So far this is tested
with Qwen3-0.6B; mixture-of-experts models are not supported.

---

## 3. User Experience

### 3.1 Workflow

1. **Open a model** with `tensortrace ui MODEL.gguf`, or pick one from the **Model** drop-down.
   TensorTrace detects its design.
2. **Enter text** and press Tokenize. Each token appears as a clickable chip.
3. **Step or play** through the run.
4. **Inspect** by clicking spheres, arcs and chips.
5. **Look back** with the timeline, or compare with another run.
6. **Edit** something and run again to see what changes.

### 3.2 The Tabs

| Tab | Shows |
|---|---|
| Model | the 3-D scene |
| Vectors | each token's hidden state as a path through the layers, with the neurons and heads that moved it, or as arrows |
| Words by layer | what the model would predict if it stopped at each layer |
| Attention | every head's attention map |
| Latent space | how a list of words is grouped, and how close two words are |
| Layers & heads | what every layer, head and neuron mostly does |
| Concepts | what a prompt activates, in parts more readable than neurons (needs a published concept set) |
| Circuit | how a prompt's words lead to its answer through those concepts |
| Common ground | how far another model's latent space maps onto this one's |
| Tensor Surgeon | what separates two sets of prompts, and edits to remove it |
| Activation patching | which part causes one answer instead of another, tested by copying activity between two prompts |
| Steering | what the model writes when pushed toward a behavior, with a slider |

Section 4.3 of the [manual](MANUAL.md#43-example-commands-to-start-with) has commands to copy.
Scripts and LLM agents can study, patch and score a model with JSON commands or over MCP: see
[docs/AGENTS-GUIDE.md](docs/AGENTS-GUIDE.md).

`tensortrace merge` makes a child of two models and scores it next to both. Fine-tunes of one model
are averaged into a normal `.gguf` file: a child of a French and a math version of Qwen3-0.6B was
better than the original at both. For models of any size and family, both predict
together: see [section 5.19 of the manual](MANUAL.md#519-merging-two-models).

Most of this also works without a window, through the [command line](MANUAL.md#5-command-reference)
and the [Python API](MANUAL.md#8-python-api).

---

*Section 4 (Technical Architecture) is in [ARCHITECTURE.md](ARCHITECTURE.md).*

---

## 5. Supported Models and Formats

**Llama-family**, **Qwen2 / Qwen3 / Qwen3.5**, **Gemma 1, 2 and 3** (text), **Phi-3 and Phi-4**, **Mistral** up to **Ministral 3** and **Granite 3** models can be run,
and the **mixture-of-experts** models Mixtral, Qwen2 MoE, Qwen3 MoE, Qwen3.5 MoE, Qwen 4 MoE, OLMoE and Granite MoE. Results are checked
against `llama.cpp` with `tensortrace parity`; most testing has been on Qwen3-0.6B. Gemma was checked
on Gemma 2 2B and Gemma 3 270M and 1B; the larger sizes only through tiny models with their settings.
Qwen3.5, most of whose layers have linear attention, was checked on the 0.8B and 35B-A3B models.
Phi was checked on Phi-4-mini and Phi-3.5-mini, and Mistral on Ministral 3 3B.
Models split into several files open as one. Gemma 3n, Gemma 4 and the Gemma embedding models are refused, and pictures are not read.
Of the mixture-of-experts models, Granite 3.1 1B A400M, OLMoE 1B-7B, Qwen3.5-35B-A3B and Qwen4-35B-A3B were checked on the released
files; the others only through tiny random models.

`inspect` lists the tensors of any GGUF file whose formats are supported. `describe` lists
tensors it does not recognize. Designs that are not listed here are refused, not guessed at.

Supported formats are those in [section 2.1](#21-gguf-first-model-loading). The
ternary (TQ1_0, TQ2_0) and 4-bit float (MXFP4, NVFP4) formats are not supported.

---

## 6. Performance Characteristics

On Qwen3-0.6B a token is 367 operations and takes about a second at first, and
a fraction of that once the weights are decoded.
Larger models take proportionally longer.

- **Decoded weights are kept** between tokens, up to 4 GB or a quarter of the free memory. What
  does not fit is decoded for every use, which is much slower.
- **The model runs on its own thread**, so the window stays responsive. Long runs redraw in
  batches; when playing, each step waits until the previous one is drawn.
- Setting `OPENBLAS_NUM_THREADS=4` can help on machines with many cores.

The Latent space tab and the Tensor Surgeon use a faster path that runs many prompts at once.

---

## 7. Target Audience and Use Cases

- **Interpretability researchers** who want to look at weights and activations, trace a
  prediction or test an intervention without writing hooks for each model.
- **Teachers and students** who want to see how a transformer processes a token.
- **Engineers** who need to find out which layer, head or neuron causes a behavior.

---

## 8. Limitations and Scope

- **Speed.** Not suitable for ordinary text generation.
- **Mixture-of-experts models** cannot be merged, compared in Common ground, or used with concepts
  and circuits yet. Kinds with other rules, such as DeepSeek, are refused.
- **Qwen3.5** cannot be averaged with another model or used with concepts and circuits yet.
- **Qwen 4** can be stepped through, asked, compared and edited, and an edited copy can be saved. Its
  predictions can be explained, and activation patching works. Merging, concepts and circuits do not support it yet.
- **GGUF only.** Safetensors and PyTorch checkpoints are not supported.
- **Numbers differ slightly from `llama.cpp`** on quantized models, typically by 1–2 per score,
  because `llama.cpp` also rounds activations ([manual, section 5.6](MANUAL.md#56-tensortrace-parity-model)).

---

## Search Keywords

TensorTrace (also written *Tensor Trace*) is useful if you are looking for: an LLM visualizer, LLM
debugger or GGUF viewer; a way to see neurons, attention heads and weights inside a transformer;
mechanistic interpretability and explainable AI (XAI) tools; logit lens, activation patching, causal
tracing, attribution graphs, circuits, transcoder features and activation steering for local models;
abliteration, refusal removal, weight editing, model merging or model surgery on GGUF files; an MCP
server or JSON command line that lets AI agents study and patch a language model.

---

## Author and License

TensorTrace is made by Eric Albers ([website](https://www.ericalbers.com),
[LinkedIn](https://www.linkedin.com/in/ericalbers314)) and released under the
[MIT License](LICENSE). Contact: <eric@ericalbers.com>. To report a bug, suggest something or
help, see [CONTRIBUTING.md](CONTRIBUTING.md); to cite TensorTrace, [CITATION.cff](CITATION.cff). Models are not part of it: each has its own license, which also applies
to edited copies.
