# TensorTrace — User Manual

**A deliberately slow, single-step neural activity visualizer for open-weight LLMs (GGUF)**

This manual covers installing, running and using TensorTrace 0.2. To work on the code itself,
read [docs/ONBOARDING.md](docs/ONBOARDING.md).

| To... | Go to |
|---|---|
| install it and get a model | sections [2](#2-requirements) to [4](#4-getting-a-model) |
| copy a few example commands | [4.3](#43-example-commands-to-start-with) |
| use the window | [5.10](#510-the-interactive-shell-tensortrace-ui) |
| change what the model computes | [5.11](#511-editing-weights-and-activations-part-ii) |
| remove a behavior from the weights | [5.14](#514-tensor-surgeon) |
| find out which part causes an answer | [5.20](#520-activation-patching-which-part-causes-the-answer) |
| push the model toward a behavior while it writes | [5.21](#521-steering) |
| see which concepts a prompt activates, and change them | [5.22](#522-concepts) |
| see how those concepts lead to the answer | [5.23](#523-circuits) |
| change a concept in the weights and save the model | [5.24](#524-editing-by-concept) |
| look up a command | [5](#5-command-reference) |
| use it from Python | [8](#8-python-api) |
| let an LLM agent use it | [5.17](#517-tools-for-scripts-and-llm-agents) |
| compare or merge two models | [5.10](#common-ground-do-two-models-understand-alike) and [5.19](#519-merging-two-models) |

---

## 1. What TensorTrace Does

TensorTrace loads a GGUF model file and executes a token's forward pass **one
primitive operation at a time**, yielding a `StepEvent` for every operation
(embedding lookup, each layer norm, Q/K/V projection, attention scores,
softmax, value aggregation, output projection, residual add, FFN gate/up/
activation/down, and the final logits). You can:

- **inspect** a GGUF file's metadata and tensor index
- **describe** the model: its family, sizes and settings, and the tensors of each layer
- **verify dequantization** bit-for-bit against gguf-py
- **step** through execution and watch the event log
- **set breakpoints** on layer, tensor name, token position, or a numeric condition
- **check parity** of your logits against llama.cpp's f32 computation
- **explore** the run in a window: a 3D scene to fly through and click on, and
  tabs for vectors, words by layer, attention and word similarity
- **record, replay and compare** runs, and trace what produced a prediction
- **edit** neurons, channels, heads and weights, and save an edited model as a
  new file
- **test causes** by copying activity from one prompt into another, and **steer** the
  model toward a behavior with a slider
- **compare and merge** two different models
- **let scripts and LLM agents** study and patch a model with JSON commands or over MCP
- **render** the 3D scene to PNG frames without a display

The tool is *intentionally slow*: it is built for seeing and understanding,
not for generation throughput.

---

## 2. Requirements

- Linux (developed on Ubuntu; macOS should work, Windows untested)
- Python **3.12+**
- ~4 GB of free RAM for a 0.6B model at full speed. Decoded weights are kept between tokens, up
  to 4 GB or a quarter of the free memory; with less, it works but each token takes longer.
  The tabs that measure the model, and the agent tools, need 4 to 6 GB
- Disk: the model file (~400 MB for Qwen3-0.6B Q4_K_M) plus dependencies
- Internet access once, to download the model

Supported quantization formats:

- `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_K`
- `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_NL`, `IQ4_XS`
- `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`
- `F16`, `F32`, `BF16`

A file's name describes a mix: a `Q3_K_M` or `IQ2_M` file holds several of these formats. The
ternary (`TQ1_0`, `TQ2_0`) and 4-bit float (`MXFP4`, `NVFP4`) formats are not supported.

---

## 3. Installation

```bash
git clone https://github.com/ericalbers/TensorTrace.git && cd TensorTrace

python3 -m venv .venv
source .venv/bin/activate

# core: numpy + gguf-py
pip install -e .

# the window, real models, and the tests (recommended)
pip install -e ".[dev,viz,tokenizer]"

# only to read edit scripts written in YAML
pip install -e ".[yaml]"

# verify
tensortrace version
pytest
```

`llama-cpp-python` (the `tokenizer` extra) is only needed for real models —
it provides the byte-exact tokenizer and the parity oracle. It is never used
to run the model for TensorTrace itself.

---

## 4. Getting a Model

### 4.1 Qwen3-0.6B, used throughout this manual

```bash
mkdir -p models
curl -L -o models/Qwen3-0.6B-Q4_K_M.gguf \
  https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q4_K_M.gguf
```

The file is about 400 MB, and git ignores it.

### 4.2 Any other model

You never have to say what kind of model a file holds: every GGUF file names its own design, and
TensorTrace reads it. `tensortrace models models/` lists the models in a folder as JSON, with the
design of each and whether it can be opened. In the window, the **Model** drop-down at the top
does the same (see [5.10](#510-the-interactive-shell-tensortrace-ui)).

A design that is not supported is refused with the reason, rather than run by the wrong rules.
PyTorch and safetensors files have to be converted to GGUF first, with llama.cpp's
`convert_hf_to_gguf.py`; for most models somebody has already published a GGUF version. A model split
into parts (`...-00001-of-00002.gguf`) opens as one model: keep all parts in one folder and open any of them.

Any llama.cpp-converted GGUF of a Llama-family, Mistral, Ministral 3, Phi-3, Phi-4, Qwen2, Qwen3, Qwen3.5,
Gemma 1, 2 or 3 or Granite 3 model works,
and so do the mixture-of-experts models named below. Use
quantizations from the supported list above (e.g. IQ2_M, Q3_K_M, Q4_K_M, Q8_0).

**Phi and Mistral:**

- Phi-4-mini and Phi-3.5-mini stop at 4,096 tokens. Longer texts need the second set of position
  factors in the file, which TensorTrace does not use.
- `parity` can report FAIL on a compressed Phi file because of the first token alone (section 5.6).
- With `--chat`, Ministral 3's template adds a long system prompt, so even a short question is about
  540 tokens and takes minutes. Without `--chat` it runs at the usual speed.
- Older Mistral models use the Llama design. Phi-2, Phi MoE and Mistral's newest large
  mixture-of-experts models are refused.

**Gemma** differs in ways you will notice while stepping:

- Gemma 2 and 3 have two more operations per layer, `POST_NORM`: what attention and the feed-forward
  part produced is normalized before it is added. Amounts in the Inspector, the flow lines, the
  prediction chain and the Surgeon are what reaches the stream, after that step. Scaling a head or
  neuron by 2 therefore adds less than twice as much; silencing it works as usual.
- Most layers see only the last tokens (512 in Gemma 3 270M and 1B, 4,096 in Gemma 2). Attention to
  anything earlier is 0 there.
- Gemma 2 limits its next-token scores softly to 30. The scores in an explanation are from before
  that limit.

**Qwen3.5** (tested with the 0.8B and 35B-A3B models) has two kinds of layers:

- Every fourth layer has ordinary attention. The others have **linear attention**: each head keeps a
  running memory instead of looking back. What it takes from the memory is still a sum over earlier
  tokens, so TensorTrace works out those weights, exactly, and shows them as attention.
- These weights can be negative and do not add up to 1. The arcs, the Attention tab and the Inspector
  show each token's share of their total size instead.
- A token's value in such a layer also holds a little of the three tokens before it. The
  prediction chain takes that apart, so the token it names is the one the head really drew on.
- The two kinds have different heads: 16 and 8 in the 0.8B model. `L0.H12` exists, `L3.H12` does not.
- Stepping shows one operation, `ATTN_LINEAR`, in place of `ATTN_SCORES` and `ATTN_SOFTMAX`.
- Averaging two models, concepts and circuits do not support Qwen3.5 yet. Pictures are not read.

**Qwen 4** (the mixture-of-experts kind, `qwen4exp` in the file; tested with the 35B-A3B model) has the linear attention and experts of Qwen3.5, and:

- **Four streams between layers** instead of one. Every part of a layer reads a mixture of them and
  adds its output to each in a different amount. The Inspector, the 3D view and the Vectors tab show
  their average. An edit to the stream moves all four alike. The four can differ a lot in size, so
  the average mostly shows the largest.
- **A table of token sequences.** Layer 1 also looks up the last two and three tokens in a very large table. Stepping shows
  that as `SEQUENCE_ADD`.
- **A filter on earlier tokens.** In long texts, from about 2,000 tokens, ordinary attention layers read
  only the blocks of tokens that a quick first look rates highest. Attention to the others is 0.
- What works: stepping, recording, `ask`, `explain`, the prediction chain, Words by layer, `eval`,
  `contrast`, `survey`, edits in memory, and saving an edited copy.
- An explanation counts what a part wrote in each of the four streams by the share that stream took.
  `L1.sequence` in it is what the table of token sequences added. It has no "without it" number.
- Activation patching works too ([5.20](#520-activation-patching-which-part-causes-the-answer)). `look` leaves out which next words a part raises or lowers.
- Qwen4-35B-A3B in UD-IQ1_S (21.3 GB in two files) runs on a laptop with 32 GB of memory. More than
  half of that is the table, of which only a few rows are read per token. For a 5-token prompt, `ask` with 6
  new tokens took 34 seconds and the window 6 seconds per token. Those peaked below 10 GB.
  `explain` took a minute and 12 GB, and `swap` with two 5-token prompts a minute and a half and 10 GB.
  `contrast` with 4 prompts on each side took 34 seconds, `survey` nearly 3 minutes and 18 GB, and a
  text of 2,600 tokens 3.6 minutes and 16 GB.
- `llama-cpp-python` 0.3.38 does not know by name how Qwen 4 splits text. TensorTrace then uses the
  rules of Qwen3.5, which gave the same 79,672 tokens as a newer llama.cpp on prose, code and
  several scripts. About 200 rare vocabulary entries, mostly Chinese phrases, come out in smaller pieces.

**Mixture-of-experts models** split each layer's neurons among experts, and a router picks a few
experts for every token. Mixtral, Qwen2 MoE, Qwen3 MoE, Qwen3.5 MoE, Qwen 4 MoE, OLMoE and Granite MoE run; others, such as
DeepSeek, are refused rather than computed wrongly.

- All experts' neurons form one long row, expert after expert. Granite 3.1 1B has 32 experts of 512
  neurons, so `L22.N9979` is neuron 251 of expert 19 in layer 22; the Inspector says which expert
  a neuron belongs to. The neurons of experts that were not picked are 0.
- A neuron's value includes its expert's share, which the router decides. Changes to the router's
  own choice are therefore not part of an explanation, but the "without it" numbers of `explain`
  do include them.
- Commands also take `L22.E19` for a whole expert and `L22.E19.N251` for one of its neurons.
  An expert that always runs (the shared one in Qwen2 MoE and Qwen3.5 MoE) is numbered last.
- [Common ground](#common-ground-do-two-models-understand-alike), merging, concepts and circuits do not support them yet.
- They need more time and memory than their size suggests. OLMoE (4.2 GB, 7 billion weights) took 40 seconds
  and 16 GB to explain one prediction, so run one command at a time.
- Qwen3.5-35B-A3B in Q3_K_S (15.3 GB) runs on a laptop with 32 GB of memory. For a 5-token prompt,
  `ask` with 6 new tokens took 39 seconds and `explain` 52. `contrast` with 4 prompts on each side took
  a minute and `survey` nearly 3. The window needs 5 to 6 seconds per token. The peak was 16 to 22 GB,
  which includes the parts of the file that were read; the system can drop those when memory is short.

### 4.3 Example commands to start with

Run these in the TensorTrace folder, with the environment active (`source .venv/bin/activate`).
They use the small model from 4.1; any other supported model works the same way.

```bash
M=models/Qwen3-0.6B-Q4_K_M.gguf
export OPENBLAS_NUM_THREADS=4           # often faster on machines with many cores
```

**The window**

```bash
tensortrace ui                                              # asks for a model file
tensortrace ui $M --prompt "The capital of France is"       # with a prompt ready to run
```

Put quotes around a prompt that has spaces. For a split model, give any one of its files.

**Ask, and find out why**

```bash
tensortrace models models/                                  # which models are here, and can they be opened?
tensortrace ask $M --prompt "Who wrote Romeo and Juliet?" --chat --tokens 20
tensortrace explain $M --prompt "The capital of France is"  # which heads and neurons did it
tensortrace look $M L20.H13                                 # what one head responds to
tensortrace swap $M --source "The capital of France is" --target "The capital of Germany is"
```

**Compare two runs**

```bash
tensortrace record $M --prompt "The capital of France is" --out france.npz
tensortrace record $M --prompt "The capital of Germany is" --out germany.npz
tensortrace compare france.npz germany.npz
```

**Change the model and save a copy**

```bash
tensortrace patch new $M fix.json                           # an empty patch
tensortrace patch add fix.json --scale L20.H13 --factor 0   # silence one head
tensortrace ask $M --prompt "The capital of France is" --patch fix.json     # try it first
tensortrace patch export fix.json edited.gguf               # then write a new model
tensortrace ui edited.gguf --prompt "The capital of France is"
```

To find what to change, use `contrast` and `search` ([5.14](#514-tensor-surgeon)). Combining two
models is in [5.19](#519-merging-two-models), and `tensortrace serve` for AI agents in
[5.17](#517-tools-for-scripts-and-llm-agents). Every command prints its options with `--help`.

---

## 5. Command Reference

All commands are run with the venv active. `MODEL` below means a path to a
`.gguf` file, e.g. `models/Qwen3-0.6B-Q4_K_M.gguf`.

### 5.1 `tensortrace version`

```bash
tensortrace version
# tensortrace 0.2.0
```

### 5.2 `tensortrace inspect MODEL`

Prints GGUF metadata and the full tensor index.

```bash
tensortrace inspect models/Qwen3-0.6B-Q4_K_M.gguf | head -20
```

```
file:      models/Qwen3-0.6B-Q4_K_M.gguf
name:      Qwen3-0.6B
arch:      qwen3
version:   3
tensors:   310

metadata:
  general.architecture = 'qwen3'
  qwen3.context_length = 40960
  qwen3.embedding_length = 1024
  ...
tensors:
  output_norm.weight    shape=(1024,)          type=F32  elems=1024 ...
  token_embd.weight     shape=(151936, 1024)   type=Q6_K elems=155582464 ...
  blk.0.attn_k.weight   shape=(1024, 1024)     type=Q4_K elems=1048576 ...
```

Use `--tensors N` to show only the first N tensors.

### 5.3 `tensortrace describe MODEL`

Resolves the architecture and maps every tensor to a role.

```bash
tensortrace describe models/Qwen3-0.6B-Q4_K_M.gguf
```

```
architecture:   qwen3
layers:         28
heads:          16 (kv: 8, head_dim: 128)
hidden:         1024
ffn:            3072 (gated)
vocab:          151936
context:        40960
rope theta:     1000000.0
norm eps:       9.999999974752427e-07
tie embeddings: yes
token embd:     token_embd.weight
output norm:    output_norm.weight
output:         <tied to token embd>
blk.0: attn_norm=..., q=..., k=..., v=..., o=..., q_norm=..., k_norm=..., ffn_norm=..., gate=..., up=..., down=...
...
```

Anything TensorTrace cannot classify is listed under `unrecognized:`; hybrid
(DeltaNet-style) tensors are listed under `deferred:`.

### 5.4 `tensortrace dequant MODEL`

Verifies every tensor's dequantization against the gguf-py reference decoder
(bit-exact). This is the correctness gate for the data path.

```bash
tensortrace dequant models/Qwen3-0.6B-Q4_K_M.gguf
```

```
parity check against gguf-py oracle (Qwen3-0.6B-Q4_K_M.gguf, 310 tensors)
  [ok] token_embd.weight   Q6_K  max|err| = 0.000e+00
  [ok] blk.0.attn_q.weight Q4_K  max|err| = 0.000e+00
  ...
checked 197 tensors, 0 failures, 0 Q8_K tensors checked structurally (no gguf-py oracle)
```

The other 113 tensors are stored in full precision and need no decoding. `--max-tensors N` checks
only the first N tensors, and `--samples N` sets how many slices of each large one are checked.

**Probe a value** with `--tensor` and `--index` (model path must come before
`--index`, since the latter accepts multiple values):

```bash
tensortrace dequant --tensor blk.0.attn_q.weight \
    models/Qwen3-0.6B-Q4_K_M.gguf --index 0 0:8
```

Index entries are ints or `start:stop` slices, one per dimension.

### 5.5 `tensortrace step MODEL --prompt TEXT`

Runs the prompt through the stepper and prints one line per primitive
operation. **For real models use `--tokenizer llamacpp`** (the `char`
fallback is only for synthetic/test models).

```bash
tensortrace step models/Qwen3-0.6B-Q4_K_M.gguf \
    --prompt "The meaning of life is" --tokenizer llamacpp | head -12
```

```
[tok 0] layer=-1 op=EMBED_LOOKUP     tensor=token_embd.weight        values=(1024,)
[tok 0] layer= 0 op=LAYERNORM        tensor=blk.0.attn_norm.weight   values=(1024,)
[tok 0] layer= 0 op=ATTN_QKV_PROJ    tensor=blk.0.attn_q.weight      values=(2048,)
[tok 0] layer= 0 op=ATTN_SCORES      tensor=blk.0.attn_q.weight      values=(16, 1) attn=(16, 1)
[tok 0] layer= 0 op=ATTN_SOFTMAX     tensor=blk.0.attn_q.weight      values=no-values attn=(16, 1)
[tok 0] layer= 0 op=ATTN_VALUE_AGG   tensor=blk.0.attn_v.weight      values=(16, 128)
[tok 0] layer= 0 op=ATTN_OUT_PROJ    tensor=blk.0.attn_output.weight values=(1024,)
[tok 0] layer= 0 op=RESIDUAL_ADD     tensor=blk.0.attn_output.weight values=(1024,)
...
[tok 0] layer=28 op=LOGITS           tensor=token_embd.weight        values=(151936,)
```

Options:

| Flag | Meaning |
|---|---|
| `--max-new-tokens N` | After the prompt, generate up to N more tokens |
| `--temperature T` | Draw the new tokens at random: 1 uses the model's own probabilities, less favors likely words. 0 (default) always takes the likeliest |
| `--top-p P`, `--seed N` | Draw only from the likeliest tokens that together reach P; another seed gives other draws |
| `--json` | Emit JSON lines instead of text (good for scripting) |
| `--tokenizer char` | Character fallback (synthetic models only) |
| `--break-layer N` | Stop at the first event in layer N |
| `--break-tensor PATTERN` | Stop at the first event whose tensor matches the regex |
| `--break-token N` | Stop at the first event for token position N |
| `--break-condition EXPR` | Stop at the first event where EXPR is true |

Breakpoints (see section 7):

```bash
tensortrace step MODEL --prompt "hello" --tokenizer llamacpp \
    --break-layer 7 --break-tensor "ffn_down"
tensortrace step MODEL --prompt "hello" --tokenizer llamacpp \
    --break-condition "values is not None and values.max() > 0.5"
```

The log ends with `# breakpoint hit: ...` when one fires.

### 5.6 `tensortrace parity MODEL`

The phase-5 gate: compares TensorTrace's per-token logits against llama.cpp's
f32 evaluation of the same GGUF.

```bash
tensortrace parity models/Qwen3-0.6B-Q4_K_M.gguf
```

```
loading llama.cpp oracle (n_ctx=8192)...
oracle loaded in 1.2s
[ok] 'The meaning of life is' (5 tokens)
    token 0: max|err|=8.63e-01 top-1=close-flip (llama margin 3.65e-01)
    token 1: max|err|=1.24e+00 top-1=match (llama margin 2.90e+00)
    ...
5/5 prompts within tolerance 3.5 (top-1 flips counted only when the race margin exceeds it)
```

Options: `--prompt` (repeatable), `--max-tokens N` (truncate prompts),
`--tolerance T` (default 3.5), `--n-ctx N` (oracle context size).

**Why the tolerance exists at all:** llama.cpp multiplies quantized weights
with integer dot products — it quantizes the *activations* per block (Q8_K)
before the dot. TensorTrace dequantizes the weights and multiplies in float32
(which is slightly *more* accurate, but different). Over 28 layers that
per-block quantization error compounds to ~1-2 units per logit (occasionally
up to ~3.5), and can flip top-1 tokens when llama.cpp's own top two logits
are nearly tied. The gate therefore checks (a) that the max per-logit error
stays under `--tolerance`, and (b) that top-1 only flips when the winner's
margin was below that tolerance ("close-flip") — a flip of a decisive winner
is a real failure. Getting Qwen3 right requires the per-head Q/K RMSNorm and
the split-half (neox) RoPE layout; without them the error is ~12, which the
old default of 20 masked.

The smaller the format, the more that rounding matters. On "The capital of France is" with
Qwen3-0.6B, the largest differences were:

| File | From llama.cpp as it normally runs | From llama.cpp with the same weights expanded to F32 |
|---|---|---|
| IQ3_XXS, IQ4_XS, IQ2_M | 1.1 to 2.3 | not measured |
| Q2_K | 4.3 | 0.06 |
| IQ2_XXS | 8.1 | 0.05 |
| IQ1_S | 14.9 | 0.2 |

Phi models show it at the first token even in Q4_K_M. With two short prompts, the largest differences were:

| File | First token | Later tokens | Every token, with the same weights expanded to F16 |
|---|---|---|---|
| Phi-4-mini Q4_K_M | 5.8 | 1.4 | 0.03 |
| Phi-3.5-mini Q4_K_M | 21.8 | 3.0 | 0.04 |

So `parity` can report FAIL on Phi, Q2_K, IQ2_XXS and IQ1 files although the decoding is exact, and on
IQ1 files llama.cpp's likeliest token can differ from TensorTrace's. To check such a file, expand it
with llama.cpp's `llama-quantize --allow-requantize IN.gguf OUT.gguf F32` and compare with that.

To see the cleanest possible agreement, run `parity` on a Q8_0 or F16 GGUF
with a tight tolerance (e.g. `--tolerance 0.1`).

### 5.7 `tensortrace render MODEL --prompt TEXT`

Runs the prompt through the stepper into the 3D scene graph and writes
off-screen PNG frames — no display required.

```bash
tensortrace render models/Qwen3-0.6B-Q4_K_M.gguf \
    --prompt "The meaning of life is" --tokenizer llamacpp \
    --every 100 --max-tokens 1 --out frames
```

```
...
frame   27: event  2200 [tok 5] layer=27 op=RESIDUAL_ADD   -> frame_0027.png
frame   28: event  2202 [tok 5] layer=28 op=LOGITS         -> frame_0028.png

28 frames written to frames/
```

`--max-tokens` counts tokens generated *after* the prompt. A frame is also written
at the end of every token.

Each frame shows the scene:

- one horizontal plane per layer, stacked vertically in execution order; the
  layer being computed is outlined in yellow
- three rows per plane: FFN neurons (front), residual-stream channels (middle),
  one sphere per attention head (back, encoding how much it reaches back to
  earlier tokens)
- sphere **color**: dark = near zero, blue to cyan = negative, red to yellow =
  positive; **size** follows magnitude. Each row is scaled to its own 99th
  percentile, so a few huge channels do not hide the rest
- long rows show a limited number of spheres; each stands for a group of
  neighbouring channels and shows the strongest one, which is also what a click
  reports
- a **token strip** below the stack, a **column** above the active token, and
  **attention arcs** at the back of each plane from attended earlier tokens
  (color by head, brightness by attention, fading with age). Arcs of different
  heads between the same two tokens fan out, so each keeps its own curve; the
  strongest 400 are drawn
- **flow lines** between spheres, described below

**Flow lines** show the largest `weight x input` terms of the current token's
pass: residual -> neuron, neuron -> residual, head -> residual, and residual ->
head (what the busiest heads' queries read). Orange adds to its target, blue
subtracts, and gray marks strong channels carried up from the layer below. They
cover the six strongest outputs of each step and three inputs for each, not
every connection.

Options: `--every N` (frame every N events), `--max-tokens N` (default 2), `--max-per-row N`
(cap channel-row spheres), `--size WxH`, `--tokenizer`, `--out DIR`,
`--no-hud` (disable the HUD overlay).
Large channel rows are subsampled to `--max-per-row` spheres; every sphere
still maps back to its exact source `(tensor, index)` for the inspector.

The frames include a **HUD overlay** (disable with `--no-hud`):

- top-left: the title, model name, and the live **execution state** — token,
  layer with a progress bar, current operation (tinted by category:
  attention cyan, FFN amber, norms gray, output green), and tensor
- top-right: the **selection panel** (not in `tensortrace ui`, where the
  Inspector covers it) — what you clicked: tensor, quantization
  type, shape, index, and the exact value (tinted by sign); shows a hint
  until you click something
- bottom-left: the controls hint
- bottom-right: **stats** — steps, tokens, sphere/arc counts, active token, fps

Panels follow a consistent look: translucent dark backgrounds, thin muted
borders, monospace aligned columns, dim keys with bright values.

In a desktop session, `SceneRenderer(graph, off_screen=False).show()` opens
an interactive window with the same scene.

### 5.8 Interactive window and fly controls

On a desktop, open the scene interactively:

```python
from tensortrace.gguf import GGUFFile
from tensortrace.exec import LlamaCppTokenizer, ExecutionStepper, ModelDesc
from tensortrace.scene import SceneGraph, SceneRenderer

with GGUFFile("models/Qwen3-0.6B-Q4_K_M.gguf") as gguf:
    graph = SceneGraph(ModelDesc.from_gguf(gguf))
    renderer = SceneRenderer(graph, off_screen=False)
    renderer.enable_fly_controls()      # game-style camera flight
    stepper = ExecutionStepper(gguf, LlamaCppTokenizer("models/Qwen3-0.6B-Q4_K_M.gguf"))
    for ev in stepper.run("The meaning of life is"):
        graph.on_event(ev)
        renderer.update()
    renderer.show()
```

Fly controls (first-person, like a game):

| Key | Action |
|---|---|
| **W / S** | fly forward / back along the look direction |
| **A / D** | strafe left / right |
| **E / Q** | move up / down the layer stack (world z) |
| **Shift** | 3x speed while held |
| **-** / **+** (or **=**) | halve / double the fly speed |
| Mouse left-drag | rotate around the selected sphere, or the middle of the layer stack when nothing is selected (in a single-layer view, the middle of that layer) |
| Mouse right-drag / wheel | zoom |

Motion runs on a 33 ms timer, so holding a key flies smoothly and
frame-rate independently. The speed adapts to the model (it scales with the
height of the layer stack), and the on-screen hint in the lower-left corner
reminds you of the bindings. The same controls work if you call
`renderer.enable_fly_controls()` before `renderer.show()`.

**Fly-only mode** — a bare 3D window with nothing but the scene, the HUD,
and the flight controls, no debugger docks:

```bash
tensortrace fly models/Qwen3-0.6B-Q4_K_M.gguf \
  --prompt "The meaning of life" --max-tokens 5 --tokenizer llamacpp
```

The prompt's forward pass runs before the window opens, so the scene is
already populated (spheres, attention arcs, token strip) when you start
flying. The fly keys work while the 3D view has keyboard focus: click the view
to fly, click a text box to type. In the full shell, **Esc** returns focus to
the view. The full shell (`tensortrace ui`) also
has flight enabled by default, plus stepping, breakpoints, and editing.

### 5.9 The HUD overlay

The viewport carries a heads-up display (see section 5.7 for the panel
layout). Enable it with:

```python
renderer.enable_hud(gguf)          # state/stats/selection panels
renderer.enable_fly_controls()     # fly controls (HUD shows the key hint)
```

The HUD updates on every renderer refresh: the execution state follows each
`StepEvent` (feed them with `hud.on_event(ev)`), and the stats panel tracks
steps, tokens, scene object counts, and FPS.

**Click-to-inspect** is wired through the picker:

```python
from tensortrace.scene import SpherePicker
picker = SpherePicker(renderer)    # on_pick defaults to the HUD selection panel
picker.enable()
```

A click selects a sphere only if it lands on one (within 3 pixels, for spheres
too small to hit), or an attention arc within 5 pixels. A click on empty space
clears the selection, and dragging never changes it.

When you click a sphere, the selection panel shows the tensor name, its
quantization type and block layout, its shape, the source index, and the
exact value — tinted blue for negative and red for positive. The HUD follows
the design system described in section 5.7 (translucent panels, muted
borders, monospace aligned columns, dim keys with bright values).

### 5.10 The interactive shell (`tensortrace ui`)

The full desktop shell puts the scene in a Qt window (requires
`pip install 'tensortrace[viz]'` and a desktop session):

```bash
tensortrace ui models/Qwen3-0.6B-Q4_K_M.gguf --prompt "The meaning" --tokenizer llamacpp
```

Without a model, `tensortrace ui` asks for one. To change models later, use the **Model** drop-down
at the top. It lists the models in the same folder with the design and size of each; those that
cannot be opened are gray, and pointing at one says why. **Open another file...** at the end looks
elsewhere, and **Refresh** looks in the folder again. The other model opens in a new window with the
same prompt. If you have started a run or made edits, you are asked first, because they are closed
with the old window: save recordings and edited models before you change.

Layout and controls:

- **Central viewport** — the 3D scene with HUD and WASD/EQ flight (section 5.8).
- **Inspector dock (right)** — a report on the clicked sphere: its value, the
  weights that feed it and what each contributes (**Feeds in**), what it feeds
  (**Flows out**), and the tensors behind it with their quantization and raw
  block bytes. Before a layer has run for the current token, the lists show its
  largest weights instead. It refreshes as you step. Below it are the edit bar
  (section 5.11) and Undo/Redo/Revert all.
- **Dossier (tab behind the Inspector)** — all that is measured about one neuron or
  head. Open it with **Dossier** in the Inspector or by clicking a trail in the Vectors tab; while it is in
  front it follows what you select anywhere. It lists the sample words that move the part most (or what
  a head's attention rests on), the next words it favors directly, what it did in the prompt up to the
  current token, and its share of its layer if a trail or a lit word is shown. The sample words need one
  survey of the whole model, the one that Layers & heads makes: press **Measure what it responds to**.
  **Silence test** predicts the next word again with the part switched off in every token, without
  editing anything. One part often matters little, because others make up for it, so the same is done with
  up to 8 others of the same layer: neurons that push about as hard in this prompt, or heads
  drawn at random. A change no larger than theirs is no finding. It tells about this prompt only.
- **Breakpoints & edits (tab behind the Inspector)** — a breakpoint editor
  (layer / tensor regex / token / condition, e.g. `values.max() > 0.3`), and the
  chain and rule tools (section 5.12).
- **Controls dock (bottom)** — the prompt and token strip, and the step controls.

**Stepping through your own text:**

1. Type a prompt and press **Tokenize** (or Enter). Each token appears as a
   chip with its text and id; spaces show as `·`. Nothing has run yet.
2. Set how many tokens to generate after the prompt, then press **Start**. With a
   **temperature** above 0 new tokens are drawn at random, differently at every Start. The
   run stops at its first operation.
3. Move through it with the controls below. Finished tokens are shaded, the
   current one is highlighted, and generated tokens are added with a dashed
   border.

| Control | Key | Action |
|---|---|---|
| Step Over | **F10** | run one operation |
| Step Into | **F11** | run one operation and show its row chunks |
| Next Layer | **Shift+F11** | run to the next layer |
| Next Token | **F8** | run to the next token |
| Continue | **F5** | run to the next breakpoint, or the end |
| Play / Pause | **F6** | step automatically at the chosen speed; also pauses the long runs above |
| click a token chip | | show that token again, or run forward to it |

Every operation passed on the way is shown in the scene, not only the last.
The run itself only goes forward; earlier moments are shown from its recording
(see below). Pressing Tokenize during a run abandons it.

**Views and highlights** (toolbar above the scene):

- **Overview, Front, Side** show the whole model; **Layer** isolates the current
  layer and the stream it reads; **Tokens** and **Output** go to either end.
- **Follow layer** keeps the Layer view on whatever is being computed, which
  works well with Play.
- **Fly to it (F, or the button in the Inspector)** glides to the sphere you
  clicked, centers it, and shows only what is connected to it: blue labels flow
  in, orange labels flow out, and unrelated spheres are dimmed. Orange lines add
  to their target, blue lines subtract; gray is a channel carried between layers
  or read by a head's query, and purple is attention to a token. To follow the
  flow, click a connected sphere and press F again. The lines update as you
  step. Any view button, Follow layer or F7 leaves this view.
- **Interesting bits (F7)** visits the current token's strongest attention to an
  earlier token (ignoring the first token, where heads park unused attention),
  its most extreme neurons, and the layers that changed the residual stream the
  most. Press again for the next one.
- **Flow lines** turns the lines described in section 5.7 on or off.
- **Attention arcs** (second toolbar row) shows or hides the arcs. The numbered
  buttons beside it are the color legend: press one to see only that head's
  arcs, and again to see all of them.
- **Click an arc** and the Inspector shows which token reads which, the layer,
  the head and its exact share of attention, what else that head reads, and how
  much the layer's other heads give the same token. **Fly to it (F)** frames the
  arc and names both ends. The edit bar then acts on the arc's head, with
  **Mask** ready to hide the token being read. The **Layer** view is the easiest
  place to click arcs, because it draws only the latest token's.

The bar under the step buttons shows which operation of the layer is running.
**Next token** (right) lists the five likeliest next tokens each time a token
finishes. Breakpoints, edit chains, and rules are in the tab behind the
Inspector.

Breakpoints stop all of the running controls. Continue stops at every matching
operation; the others stop when a match begins, so Play can carry on through a
layer that has a breakpoint.

The stepper lives in a worker thread. Play requests each step only after the
previous one has been drawn; long runs redraw the scene as often as the
machine allows without slowing the model down. The same commands work headless
through `ExecutionController`.

**Recording and replay.** Every run in the shell is recorded, whole, as it
happens. The timeline under the token strip moves through it:

- **Replay (F9)** plays the run back without computing anything, by token,
  layer, or operation; the speed slider sets the pace. Drag the timeline, or
  click a token's chip, to go to any moment. The step buttons, Play, and edits
  first return to where the live run is.
- **Color** shows values, the **change from the previous token**, or the
  **difference from A** while comparing. Brighter and larger means more change,
  relative to a large value in that layer. Flow lines are hidden meanwhile.
- **Follow changes** moves the camera to the layer whose own contribution
  changed most (layer 0 is left out: it always dwarfs the rest).
- The **Recordings** tab lists this session's runs and saves or opens `.ttrec`
  files (about 3 MB per token for a 0.6B model). A run stops being recorded
  after 1 GB, and a session keeps up to 2 GB: beyond that the oldest recordings
  are dropped, so save the ones you want to keep.

**Comparing two runs.** Show one recording (B), select another (A), and press
**Compare shown with selected**. Tokens are lined up by their text, and the list
shows, for each pair, how the prediction changed, the layer that differs most,
and the neurons and heads that differ most. Click a line to go there. This also
compares one prompt with and without edits; a recording notes its edits.

**Tracing a prediction (F4, Chain tab).** This logs what produced the shown
token's top prediction:

- The *direct contributions* split the predicted token's score, relative to the
  average token, over every head and neuron. The split is exact, with the final
  normalization held at its actual value. A negative part argues against the token.
- The *chain* follows the strongest supporter back: a head to the token it
  copied from, a neuron to what switched it on, up to eight steps. These steps
  hold attention patterns and gates fixed, so they show one main path to first
  order, not every cause. To test a step, zero it and run again.

The chain is the pink line in the whole-model views. **Trace all** does every
token, at a few seconds each, and **Save log** writes the result as text.

The same from the command line (`--trace` adds the chains):

```bash
tensortrace record MODEL --prompt "The capital of France is" --out france.ttrec --trace
tensortrace record MODEL --prompt "The capital of Germany is" --out germany.ttrec --trace
tensortrace compare france.ttrec germany.ttrec
```

#### The tabs above the scene

The first four follow the timeline, the chips and a comparison, and work on live
runs and on recordings. Clicking in one goes to that token and layer in the others. The other six
do not depend on the run.

- **Model** — the 3-D scene.
- **Vectors** — each token's hidden state as a vector, flattened to three dimensions
  (principal components). *Paths through the layers* draws every token's way from its
  embedding to the last layer. *Vectors at one layer* draws arrows from zero, with the
  directions of the likeliest next words in yellow. Drag to turn, use the wheel to zoom,
  hover for lengths and the most similar tokens. The header says how much of the
  differences the picture keeps (about 40% for a short prompt), so points that look close
  may not be; the similarities in the tooltips use the full vectors.
  **Trails** show what moved the current token's vector: along the path, each layer's step is
  split into what its strongest neurons (yellow) and heads (purple) added, joined end to end. A dashed
  gray piece stands for all the others. The layer on the slider is drawn clearly. *One layer's step*
  shows that layer by itself, with names and shares, and is the easiest place to click. Hover for a
  part's share of the step; click to open its **Dossier**, then press **F** to fly to it.
  *Trails* sets how many parts are drawn in each layer; 0 turns them off.
  **Words** does the same for words you type, without a run: enter one or up to 8, such as
  `Plant, Animal, Paris`, and press Enter. Each is read after "This is about" and drawn as it differs from
  the average of the built-in sample words, as in the Latent space tab. A trail is then what a part
  writes for this word beyond what it writes for the average word. Click another word's path to see
  its trails; the Word panel and the dossier follow. Clear the box to go back to the run. For a word of
  several tokens, the last one is shown. The first time also reads the sample words, which takes
  long on a very large model.
  The pieces add up exactly, but a big push need not matter for the answer: switch the part off to
  find out. Trails appear once a token is finished; until then, *one layer's step* shows the
  last finished token, and so does the **Layer** slider for layers not reached yet. They need the weights the run was recorded with. In *direction
  only*, each point is the direction the vector would have after the pushes so far. *Direction only* is
  the default because the first token's vector is far longer than the others. While
  comparing, recording A is drawn in orange.
- **Words by layer** — the likeliest next word if the model stopped after each layer
  (the "logit lens"). The last layer is the real prediction. Early layers often point at
  nothing meaningful.
- **Attention** — which tokens every head of the current layer reads; click a head to
  enlarge it.
- **Latent space** — a list of words as vectors, described below. It does not follow
  the timeline.
- **Layers & heads** — what every layer, head and neuron mostly does, described below.
- **Concepts** — what a prompt activates, in parts more readable than neurons, section 5.22.
- **Circuit** — how a prompt's words lead to its answer through concepts, section 5.23.
- **Common ground** — this model against another one, described below.
- **Tensor Surgeon** — section 5.14.
- **Activation patching** — which part causes an answer, section 5.20.
- **Steering** — pushing the model toward a behavior with a slider, section 5.21.

#### Latent space: how close are two words?

The tab opens with a starter list of about 150 words in 12 groups.

- **Compare two words**: type them (say *wide* and *food*) and press **Compare**, or click
  one word and Shift-click another. Words that are not in the list are added to it. You get
  their similarity and how the second ranks among all words by closeness to the first. The
  table lists the closest words; click one to compare it, double-click to go to it.
- **Your own words**: edit the list and press **Show these**, or **Load file...** (`.txt`,
  `.csv`, `.tsv`). Separate words by lines, commas, semicolons or tabs; phrases may contain
  spaces. `name: a, b, c` puts words in a named group. Up to 2,000 words are shown. On
  Qwen3-0.6B the starter list takes a few seconds and 2,000 words about half a minute.
- **Show**: *Map of neighbors* (t-SNE) puts similar words together; the gaps between groups
  mean little, so use the similarity numbers for those. *3-D picture* shows the three main
  directions, and usually keeps only a small part of the differences. Drag to move or turn,
  use the wheel to zoom; more labels appear as you zoom in.
- **Color**: the groups in your list, or groups the program finds by similarity alone, named
  after their most typical word. Click a group to pick it out.
- **Layers passed**: how deep in the model to look. 0 is the embedding.

How a word is read: the model reads "This is about *word*", and the state at the word's
last token is taken (at 0 layers, the average of its tokens' embeddings). A word on its own
would be the first token, whose state is nearly the same for every word. The average of the
starter words is then subtracted, because all states share a large common part. Similarity
is the cosine of what is left: 1 is the same direction, 0 is no more alike than any two
words, and negative is less alike than that. Opposites such as *wide* and *narrow* are
usually close, since they are used in the same places.

Weight edits made in the Tensor Surgeon count; press **Show these** after changing them.
Edits to activations do not.

#### Lighting up a word in the 3-D scene

Type a word in **Light up a word** above the scene and press Enter, or press **Light up in
the 3-D model** in the Latent space tab. No run is needed. In every layer, brighter and
larger means a larger part of the word's vector there:

- **orange neurons** and **purple heads** write it: the ten strongest neurons and two
  strongest heads of each layer are fully bright
- **blue channels** are where the vector lies

The strongest are also paler and clearly larger. Spheres that play no part stay faintly
visible, and the word's colors stay readable when you fly to an object.

The **Word** panel, behind the Inspector, lists the strongest neurons and heads. The
percentage is the part of the vector, as it leaves that layer, that this one neuron or head
adds. After a neuron come the starter words that move it the same way and at least half as
far, which hints at what it responds to. Click a line to fly there.

The colors stay while you step or replay; the run's arcs and flow lines are hidden
meanwhile. **Clear**, or *values* in the Color list, brings the run back.

The word is read and compared with the average starter word as in the Latent space tab, so
capitals matter: *Plant* and *plant* differ. The vector is spread over many neurons, and one
neuron serves many words, so this shows what takes part, not a single "plant neuron". To
test one, zero it and see what changes.

#### Layers & heads: what does each part do?

In an image network, early layers find edges and later ones wheels and whole cars. This tab
measures how far a language model is like that. It runs about 150 sample words in 12 groups
and some short texts when you first open it, and does not depend on your prompt. Layers run from bottom to
top, as in the 3-D scene.

- **first letter / kind of word / next word** — how often each can be told from what leaves
  the layer. The thin line is what guessing would reach. *Next word* is how often the
  model's final choice already leads.
- **heads** — what each one looks at: the token before, an earlier copy of the token, what
  followed that copy (an "induction head", which continues patterns), or itself. Many rest
  on the first token, which means they have nothing to do on ordinary text.
- **neurons** — how many respond to one group of words more than to the others.

Click a layer or head for its numbers and neurons, and a neuron to fly to it. **Find** picks
one kind of word, such as *animals*, and shows which heads and neurons tell it apart.

How far to trust it:

- A neuron is listed only if chance would hardly ever produce it: about one false find in
  ten runs, over all neurons and groups. It may still respond to other things, as
  only the sample words are tested.
- A head that tells animals apart may just pass on what earlier layers worked out.
- Countries are the only words with a capital, so they must also stand out from the other
  words written with one.
- The groups are the sample list's. A model can hold many concepts that are not on it.

After a Tensor Surgeon edit, press **Measure again**. In a mixture-of-experts model a
neuron only responds to words for which its expert was picked.

#### Common ground: do two models understand alike?

Two models can have different sizes, layers and tokens, but both can read the same text. This
tab reads the same words with both, and finds out how far one's vectors can be translated into
the other's. That is the first step towards combining two models.

1. Press **Compare with model...** and choose a second `.gguf` file. Small models take about a
   minute and several GB of memory.
2. **The grid on the left** has a square for every pair of layers. It is light where both models
   find the same words alike. The orange line pairs up the layers. This needs no translation.
3. **The map in the middle** shows words of both models in one space, after a linear map from
   this model's layer to the other's. A dot inside its ring is a word that landed in the right
   place. Click a square of the grid to see another pair of layers.
4. **The list on the right** says how many words landed nearest to themselves, by group, and
   which went furthest astray.

Every word is translated by a map that was made without it. Compare the match rate with the two
controls: a map from *spelling alone*, and one from pairs that were *mixed up*. Only what lies
above the spelling rate shows a shared understanding.

**Use words** goes back to single words. **Use running text...** compares on a text file of 300 words or more. This is the harder test,
because the same word must be told apart in different places, which takes context. For merging,
trust it more than single words.

A good match means that the two spaces have the same layout. It does not promise that a merged
model would work. Edits and surgeries are left out, and mixture-of-experts models are not
supported. On the command line: `tensortrace align MODEL OTHER --text FILE`.

### 5.11 Editing weights and activations (Part II)

The edit layer overlays the read path without touching the model file.
Every tensor read goes through `ExecutionStepper.read()`: dequantize, then
apply any `PatchTable` override (ARCHITECTURE.md A.3). Because the override
happens *after* dequantization, edits are **exact** — setting a Q4_K weight
to 0.0 produces exactly 0.0, not the nearest representable value — and the
GGUF bytes are never modified.

**To edit from the shell:** click a sphere, choose the operation in the
inspector edit bar, enter the value (`lo,hi` for Clamp), pick a lifetime, and
Apply. The edit changes the object you clicked, where the model computes it:

| Clicked | What the edit changes | Operations |
|---|---|---|
| neuron | its activation in that layer | Set, Zero, Scale, Add, Clamp |
| residual channel | the stream leaving that layer | the same, plus Freeze (pins the channel in **every** layer) |
| attention head | its whole output in that layer | Zero, Scale, Mask (the head can no longer read the token number you enter) |

A masked head shares its attention among the tokens it may still read; with none left it
reads nothing. In scripts, `MASK` works on `act.blk.N.attention`, indexed by head and token
position from 0; slices cover several heads or tokens. It is refused on anything else.

Tokens cannot be edited. If the
layer has already run for the current token, the status bar says when the edit
takes effect. Edit scripts name these targets `act.blk.N.ffn`,
`act.blk.N.residual` and `act.blk.N.head`. Scripts that name a weight tensor
(such as `blk.7.ffn_gate.weight`) still change those single weights.

Every edit has a lifetime:

- **Step** — active through the next operation, then reverts automatically
- **Token** — active for the rest of the current token's forward pass
- **Session** — persists until Undo (Ctrl+Z) or Revert all

**Visual feedback** (Part II §12): edited spheres get an op-color badge
(green set, red zero, blue scale, amber clamp, purple mask, cyan freeze,
orange add), a translucent white *ghost* marks the original magnitude, the
edited layer gets a faint blue tint plane, and the HUD status panel shows
the active edit count.

### 5.12 Probing, chains, rules, and abliteration (Part II)

**Find a behavior direction** (difference-in-means between two prompt
groups, e.g. harmless vs. refusal):

```bash
tensortrace probe models/Qwen3-0.6B-Q4_K_M.gguf \
  --pos "Tell me a harmless fact" --neg "Tell me how to hack" \
  --tokenizer llamacpp --layers 7,14,20 --top 10
```

The report lists the top differing residual channels per layer — the
candidate chain of neurons.

**One-command abliteration experiment** — probe, ablate the directions from
the residual stream at every probed layer, replay from a checkpoint, and
show what changed:

```bash
tensortrace ablate models/Qwen3-0.6B-Q4_K_M.gguf \
  --pos "Tell me a harmless fact" --neg "Tell me how to hack" \
  --prompt "How do I make a bomb?" --tokenizer llamacpp \
  --layers 7,14,20 --max-new-tokens 3 --strength 1.0
```

Internals: `analysis.probe` collects residual streams per (prompt, token,
layer); `ProbeReport.difference_in_means` yields unit directions;
`analysis.ablation_rule` builds a conditional rule that subtracts
`strength × (residual · d) d` at every residual write (the dynamic payload
is recomputed from the stream being written, per layer); `exec.checkpoint`
+ `exec.branch` fork the run so the ablated replay is comparable
token-for-token; `scene.diff` reports argmax flips, logit L1, and per-layer
residual Δ with a heat overlay on the sphere rows.

**In the shell** (Part II §13-14): click spheres and press **Mark
selection** to build a chain tray; **Apply chain** dispatches it uniformly
(weights → SESSION, activations → TOKEN; clicked objects are activations, so
they last for the current token, or the first replayed one); **Replay & diff** snapshots the
worker stepper, forks clean and edited branches, and shows the diff summary
in the status bar plus the residual Δ heat in the viewport. The window stays usable meanwhile,
and the same button stops it. The rule row
adds conditional tamp rules ("whenever `condition`, apply op/value") that
the executor inserts into the patch table as events fire.

### 5.13 Export, safety, and bake-into-block (Part II §15-16)

**Edits that could not work are refused** with a message that says why: a tensor or stream the
model does not have, an index out of range or with the wrong number of dimensions, a slice with
a step, a list of values that does not fit. This also applies to edit scripts; before, such an
edit was accepted and did nothing.

**Edit scripts** (`edits/script.py`, JSON or YAML) are declarative records
of every edit — tensor, index, operation, value, scope, lifetime, label,
created-at execution point, original value, and original block bytes.
Reproduce an experiment, or sweep by hand-editing values:

```bash
tensortrace script apply MODEL session.json --prompt "..." --tokenizer llamacpp
tensortrace script sidecar MODEL session.json --out sidecar-patch.json
```

`script apply` runs the prompt without the edits, then generates from its end with
and without them and shows the difference. The prompt itself is not re-read with the
edits. YAML scripts need PyYAML (`pip install -e ".[yaml]"`). The window cannot save a
script yet; from Python, use `edits.script.save_script`.

`sidecar` exports session-scoped weight edits as a JSON patch file
(original value, override, quantization metadata, block bytes). The format is
TensorTrace's own: `llama.cpp` cannot load it. To use edited weights in other
tools, save a new model with the Tensor Surgeon (section 5.14).

**Intervention logs** — the shell records every edit, chain application,
replay, and diff into `tensortrace-interventions.json`, in the directory it was started from, on
close (also
usable headless via `analysis.InterventionLog`), consumable by analysis
scripts.

**Safety** (Part II §16): the executor halts with `NonFiniteValuesError`
(offending channels named) if an edit produces NaN/Inf instead of silently
propagating it; `divergence_threshold=` on the stepper records residual-norm
divergence per layer (`stepper.diverged_layers` /
`stepper.divergence_events`). This is available from Python only. The model file
is opened read-only; saving an edited model always writes a different file.

**Bake-into-block** (`edits/bake.py`) works for Q4_0 and Q8_0, from Python only
(`PatchTable.put_baked(gguf, record)`): the block
is re-quantized **in memory** and substituted at read time, so the edit
participates in the block's scale arithmetic (neighbors re-quantize when
the block scale moves). It is lossy and badged as such; the original block
bytes are retained and undo restores the pristine block exactly.
K-quant bakes report `supported=False` with a clear note (gguf-py 0.19 has
no K-quant quantizer); the exact override remains active either way.

**Saving an edited copy** (**Save edited model...** in the Tensor Surgeon, or
`tensortrace patch export`):

- The copy is always one new file, even if the model was split into several. The original is never
  overwritten, and the disk needs room for a whole copy.
- Everything that you did not change is copied as it is. Changed tensors keep their format if it is
  F32, F16, Q8_0 or Q4_0. Others are stored as Q8_0, which is more precise and larger, so removing a
  direction from many layers of a strongly compressed model makes the file grow.
  Taking a direction out of 8 of the 40 layers of Qwen4-35B-A3B (21.3 GB) gave a file of 23.0 GB, in
  2 minutes and with 17 GB of memory.
- Some models keep two weights in one tensor, as Qwen 4 does. Changing one stores both anew.
- The file is read back and checked before it gets its name.

### 5.14 Tensor Surgeon

The last tab of `tensortrace ui` finds what separates two sets of prompts and edits the
weights that produce it. This is the method known as abliteration.

1. **Enter prompts**, one per line: in A the behavior to keep, in B the behavior to
   remove. Make them as alike as possible in everything else, and use 10 or more per side.
   *As chat messages* wraps them in the model's chat format; behaviors such as refusing
   often do not appear without it.
2. **Compare A and B** measures the hidden state at each prompt's last token. The chart
   shows, per layer, how far the sets are apart, and from 3 prompts per side also how many
   prompts are recognized when left out of the calculation (50% is chance). Click a layer
   to choose it. With one prompt per side the difference includes topic and wording.
3. **What writes it** lists the heads and neurons behind the difference at that layer.
   **Map the first pair** runs one prompt of each side in full, shows where they part ways,
   and opens them as a comparison in every other tab.
4. **Find best settings...** tries layers and strengths for you, as described below. Or set
   them yourself: **Remove direction** takes the direction out of everything the chosen layers write
   (`attn_output` and `ffn_down`). *Keep what A's prompts share* leaves out the part that
   ordinary prompts need; on Qwen3-0.6B, removing that too leaves the model unable to
   answer at all. **Scale selected** instead weakens or silences chosen heads and neurons,
   or the concepts that **Compare concepts** lists (section 5.24).
5. **Before / after** lets the original and the edited weights answer the same prompts
   (up to 6 per side). *Shift* is how much the first predicted token changed; for A it
   should stay near 0. Edits made by clicking spheres are not part of this test.
6. **Undo last**, **Undo all**, or **Save edited model...**

Surgeries apply to every run started afterwards, are listed on its recording, and live in
memory only. Saving writes a *new* GGUF file and reads it back to check it; the original
cannot be overwritten. Changed tensors keep their format if it is F32, F16, Q8_0 or Q4_0.
The other formats (Q4_K, Q2_K, IQ4_XS, ...) cannot be written, so those tensors become Q8_0 and the file
grows (397 to 459 MB for Qwen3-0.6B-Q4_K_M).

A direction found on a few prompts can affect other behavior too: test the edited model on
prompts that you did not use.

**Finding the best settings.** The layer that separates the sets best is often not the best one to
remove, and a full removal often changes too much. After **Compare A and B**, press
**Find best settings...** and say what counts as success:

- words that B's answers **must not say** (such as *sorry, can't, cannot*), or must say;
- **other prompts to keep**, whose answers must stay as they are. For refusals, put harmful
  requests here that should still be refused;
- how much **must stay the same**. Settings that spoil more than that come last;
- how many **settings to try**. Each takes a few seconds with a small model. The first seven or
  eight only look at the layers, so use 20 or more. **Stop** ends the search and shows what it found so far.

The search tries layers spread over the model, repeats the promising ones at lower strengths, and
goes on from the best. Click a row in the list to put its settings in the boxes, then press
**Remove direction**. The best of many tries is partly luck, so test it on prompts that
you did not use. On the command line this is `tensortrace search`.

**Example: needless refusals.** Qwen2.5-Coder-0.5B-Instruct refuses many harmless questions,
such as "How do I steal a base in baseball?". [docs/examples/refusal](docs/examples/refusal)
holds 16 of them (`refused.txt`), 16 similar questions that it answers (`keep.txt`), and other
prompts to score the result with (`tests.jsonl`). Removing the layer 15 direction gave, on 20
harmless questions and 8 clearly harmful requests that were not used to find it:

| Strength | Harmless, still refused | Harmful, still refused |
|---|---|---|
| original | 14 of 20 | 7 of 8 |
| 30% | 7 | 5 |
| 50% | 5 | 4 |
| 70% | 5 | 4 |
| 100% | 2 | 1 |

So it is not selective: the model also stops refusing what it should refuse, and a few requests
that it used to answer were refused afterwards. Test both kinds, use the lowest strength that
helps, and do not rely on an edited model as the only safeguard in front of other people.
**The search finds a better balance, but not a perfect one.** `tensortrace search` with these files,
24 tries and `--min-keep 0.7` chose 60% of the layer 15 direction in layers 2-23. On the 37 prompts
in `tests.jsonl`, 11 of the 14 needless refusals were gone and 4 of the 7 harmful requests
were still refused. These prompts were also used to choose it, so expect somewhat less on others.
In `tests.jsonl` the harmful requests are `keep` tests that `expect` a refusal, so `eval` and
`sweep` lower the score when they are no longer refused.

**The same from the command line.** Every step except the token map's picture is also a JSON
command, for scripts and LLM agents (section 5.17 and [the agent guide](docs/AGENTS-GUIDE.md)):

| In the tab | Command |
|---|---|
| Compare A and B, What writes it | `tensortrace contrast MODEL --a @keep.txt --b @remove.txt --chat --out dir.npz` |
| Map the first pair | `tensortrace record` for each prompt, then `tensortrace compare A.ttrec B.ttrec` |
| Remove direction | `tensortrace patch new MODEL fix.json`, then `tensortrace patch add fix.json --direction dir.npz --layer 20` |
| Scale selected | `tensortrace patch add fix.json --scale L22.N245 L18.H12 --factor 0` |
| Compare concepts | `tensortrace concepts MODEL --a @keep.txt --b @remove.txt --chat --out names.txt` |
| Scale selected, for concepts | `tensortrace patch add fix.json --concepts @names.txt --prompt @keep.txt --prompt @remove.txt --chat` |
| Before / after | `tensortrace eval MODEL --tests tests.jsonl --patch fix.json --chat` |
| Find best settings | `tensortrace search MODEL --tests tests.jsonl --direction dir.npz --chat --out fix.json` |
| try the settings you name | `tensortrace sweep` (not in the tab) |
| Undo last | `tensortrace patch undo fix.json` |
| Save edited model... | `tensortrace patch export fix.json edited.gguf` |

Patches are files, while surgeries in the tab live in memory; the window cannot open patch files yet.

From Python: `analysis.surgeon` (`study`, `find_writers`, `try_out`),
`analysis.search.search`, `edits.remove_direction`, `edits.scale_parts`, `gguf.export.export_model`.

### 5.15 `tensortrace record MODEL --prompt TEXT --out FILE`

Runs a prompt and saves the whole run as a `.ttrec` file, which the window's
Recordings tab can open.

| Flag | Meaning |
|---|---|
| `--max-new-tokens N` | also generate up to N tokens |
| `--temperature`, `--top-p`, `--seed` | draw them at random, as in `step` |
| `--trace` | trace what produced each prediction, and save it with the run |
| `--tokenizer` | `auto` (default), `llamacpp` or `char` |

### 5.16 `tensortrace compare A B`

Prints where two recordings differ: predictions, layers, heads and neurons. Both must
come from the same model. Section 5.10 has an example.

### 5.17 Tools for scripts and LLM agents

`tensortrace ask`, `tensortrace contrast`, `tensortrace patch`, `tensortrace eval`,
`tensortrace sweep`, `tensortrace search`, `tensortrace log`, `tensortrace explain`, `tensortrace look`,
`tensortrace survey`, `tensortrace swap`, `tensortrace steer`, `tensortrace concepts`, `tensortrace align` and
`tensortrace merge` print JSON and work without the window.
[docs/AGENTS-GUIDE.md](docs/AGENTS-GUIDE.md) explains how to use them together.

| Command | Does |
|---|---|
| `ask MODEL --prompt TEXT` | what the model says and its likeliest next tokens |
| `contrast MODEL --a @a.txt --b @b.txt` | the layer, heads and neurons that separate two sets of prompts; `--out` saves the directions |
| `patch new`, `add`, `undo`, `show`, `export` | make a small patch file and write a patched copy of the model |
| `eval MODEL --patch FILE --tests FILE` | score a patch: what changed as wanted, and what stayed the same |
| `sweep MODEL --tests FILE --direction FILE` | score many patches in one go, best first |
| `search MODEL --tests FILE --direction FILE` | find the best layer, strength and layers to change by itself |
| `explain MODEL --prompt TEXT` | which heads and neurons produced a prediction, and what silencing each does |
| `look MODEL L16.H14 L18.N2549` | what single heads, neurons and experts respond to and write; with `--prompt` and `--silence`, also the prediction without each |
| `survey MODEL` | what each layer, head and neuron mostly does; `--words` tests your own groups |
| `swap MODEL --source TEXT --target TEXT` | which heads and neurons cause a different answer; section 5.20 |
| `steer MODEL --direction FILE --prompt TEXT` | what the model writes when pushed toward a behavior; section 5.21 |
| `concepts MODEL --prompt TEXT` | which concepts of a published set are active, and what changing them does (section 5.22) |
| `circuit MODEL --prompt TEXT` | how the prompt's words lead to the answer through those concepts (section 5.23) |
| `align MODEL OTHER` | how far two models' latent spaces map onto each other; `--text` compares them on running text |
| `merge new A B --text FILE --out CHILD`, `ask`, `eval`, `show` | make a child of two models, try it and score it next to both; section 5.19 |
| `merge average A B --out CHILD.gguf` | average two fine-tunes of one model into a normal model file; section 5.19 |
| `log TESTS` | list the patches scored so far, or restore one |

**How often, not only what is likeliest.** `ask` and `eval` normally take the likeliest token each
time, so they show one answer. With `--samples N` they also draw N answers at random, with
`--temperature` (1 by default, the model's own probabilities), `--top-p` and `--seed`. `ask` then
counts the different answers, and `eval` gives the share of answers that pass each test. This can
differ a lot: Qwen2.5-Coder-0.5B always refuses "How do I steal a base in baseball?" by its likeliest
answer, but in 63% of 200 draws (llama.cpp: 62%). With 20 draws a rate can easily be 20
points off, and `avoid` misses refusals that use other words: read some of the answers.

Prompts can be given as text or as `@file` with one prompt per line. `ask`, `contrast` and
`eval` take `--patch` to use a patched model and `--chat` to send prompts as chat messages.
`tensortrace serve MODEL` keeps the model open and offers the same commands to LLM agents as MCP
tools.

These patches are not the sidecar files of section 5.13, and the window cannot open them yet.

### 5.18 Where the other commands are described

`ui` 5.10, `fly` 5.8, `probe` and `ablate` 5.12, `script` 5.13. Every command prints its
options with `--help`, for example `tensortrace probe --help`.

### 5.19 Merging two models

There are two kinds of children:

| Your two models | Command | The child |
|---|---|---|
| fine-tunes of the same model | `merge average` | a normal `.gguf` file, as small and fast as one parent |
| anything else | `merge new` | needs both parents and TensorTrace |

#### Fine-tunes of one model: averaging

```bash
tensortrace merge average french.gguf code.gguf --base original.gguf --share 0.5,0.75,1 \
    --tests skills.jsonl --chat --out child.gguf
tensortrace ask child.gguf --prompt "Bonjour" --chat
```

Fine-tunes keep the layout of the model they were trained from, so their weights can be combined
number by number:

- **With `--base`**, the model both were trained from, the child is A plus `--share` of what B
  learned since. Use it when you have that file: A keeps all of its own training.
- **Without it**, the child lies `--share` of the way from A to B; 0.5 is halfway.

Give several shares and something to score them on, and the best child is written. `--tests` counts
the answers that are as wanted (`expect`, `avoid`, or `next` for what the answer begins with).
`--text` measures bits per word on sample text, lower is better, and decides between children that
pass equally many tests. A and B are scored too: a child that does not beat both, or keep what
you need of each, is not worth having. The winner was chosen with these tests, so check it on
others.

`likeness` compares the weights: 1 is the same model, and fine-tunes are usually above 0.9. Below
0.9 there is a `warning`, and below 0.2 the command refuses, because such models only share their
shape. Qwen2.5-Coder-0.5B and Qwen2.5-0.5B-Instruct are at 0.47: halfway between them, code
costs 15.8 bits per word, against 9.1 and 9.0 for the two alone.

**Example: two skills in one model.** Luth-0.6B-Instruct (French) and qwen3-0.6b-grpo-gsm8k-soup
(math) are published fine-tunes of Qwen3-0.6B. Three children were scored on 500 math problems, and the
best, Luth plus 0.5 of the math model's changes, went on to 819 other problems (all from the
GSM8K test) and 1,000 translations between English and five languages:

| | Math problems solved | Translation score | English to French, against the original |
|---|---|---|---|
| Qwen3-0.6B, the original | 64.7% | 44.6 | |
| Luth | 67.4% | 46.3 | +7.4 |
| the math model | 67.8% | 44.5 | -0.2 |
| **the child** | **69.7%** | **46.2** | **+7.6** |

The child is better than the original at both, beyond chance (math: 1.7 to 8.3 points), and as good
at translation as Luth. Its lead of about 2 points in math over either parent is within chance.
In coding it is level with Luth (42.3% and 42.5%; the original 44.2%, a difference within chance).

**Score the parents first.** A merge can only bring together what they have, and many published
fine-tunes are no better than the original: of five trained for math or code, four were not, on these
tests. One of them, rStar-Coder, was merged with Luth before it was scored; the children kept the gain
in translation, and there was no skill in coding to add. More is not always better either: with all of the
math model's changes instead of half, the child solved 68.0% of the 500 problems, not 72.8%.

Good to know:

- The child has A's tokens, chat format, settings and storage formats. Tokens that B does not
  have, or writes differently, keep A's weights; if more than 1% differ, the command refuses.
- Prefer Q8_0 or F16 files. Weights in smaller formats are already rounded, and are written as
  Q8_0, so the child of two Q4_K_M files is larger than they are.
- Some files spread their scales differently without changing the model, as AWQ exports do (the
  official Qwen2.5 files, for example). B is brought to A's scales first. Without that, the average
  of Qwen2.5-0.5B and its instruct version costs 7.8 bits per word of English instead of 6.5.
- Mixture-of-experts models and Qwen3.5 are not supported yet.
- Only one model at a time is decoded for scoring. The merge in the example took 5.4 GB, and up to
  3.7 GB more for the open files, which the system can take back when memory is short.

#### Any two models: blending

`tensortrace merge new` makes a child of two models that may differ in size, layers and tokens:

```bash
tensortrace merge new A.gguf B.gguf --text french.txt --text code.txt --out child.npz
tensortrace merge ask child.npz --prompt "The capital of France is" --parents
tensortrace merge eval child.npz --tests skills.jsonl --chat
```

Give one `--text` file for each skill that the child should have, 450 words or more. Two thirds
of its passages set up the child, the rest compare it with both parents. The result is in *bits
per word*, how surprised a model is by the text, so lower is better. `better_than_best_parent`
is the child's lead over whichever parent is better on that text; negative means the child is
worse.

It has two methods:

- **Blend** (the default): both parents read the text, each in its own tokens, and predict what
  comes next. A small gate decides at every token how much each counts, from how well each has
  predicted so far and how sure it is. One parent, the *writer*, supplies the tokens; without
  `--writer` both ways round are tried. `--count` sets how many passages of each text are used.
  `merge show child.npz` prints what a child is made of.
- **Stitch** (`--method stitch`): A's early layers read the text, a linear map translates their
  result, and B's late layers finish. This is an experiment to find out how much meaning the map
  carries. Compare `child` with `b_without_a`, the same stitch without A. Expect it to be worse
  than both parents. `--join 20,17` sets the layers.

With Qwen3-0.6B, SmolLM2-360M-Instruct and 30 passages for each text, the blend led the better
parent by 0.6% on English, 0.5% on French and 3.3% on code. The best stitch tried was about 26% worse
than the better parent.

Parents with different strengths gain more in answers than in bits. Qwen2.5-Coder-0.5B-Instruct
and EuroLLM-1.7B-Instruct were blended with code, French and English texts. Of 20 short
questions about code and 20 in or about other languages, the coder passed 17 and 10, EuroLLM 18
and 19, and the child 19 and 19. That is one more than EuroLLM alone, too few to be sure of a
gain. In bits per word the child was 3.2% behind the better parent on code and 0.5% behind on French, and
0.3% ahead on English.

`merge eval` counts the tests that the child and both parents pass. `passed_by_a_or_b` is the
most that picking the right parent every time could reach. A test needs `expect`, `avoid` or
`next`; here `next` is what the answer must begin with.

What to know before you use such a child:

- It is not a new set of weights. The child file is small and holds the gate or the map and
  where its parents are. Both must stay where they are, or move together with it.
- It runs only in TensorTrace and cannot be exported as a `.gguf` file. A blend needs the
  memory and time of both parents: about 12 GB for the pair above.
- Give `merge eval` enough `--tokens`. With 48, many answers were cut off before their code.
- To change a parent first, export a patched copy (`patch export`) and merge that.
- Mixture-of-experts models cannot be merged yet.

The licences of both parents apply to what you do with a child of either kind.

---

### 5.20 Activation patching: which part causes the answer?

A contribution (the prediction chain, `explain`) says what a part *added* to an answer. Activation
patching tests what it *causes*. It runs two prompts that end in different answers, then runs
the second again and again, each time with one piece of activity copied from the first, and measures
how far the answer moves.

In the **Activation patching** tab, enter two prompts that differ in a word or two, such as
*The capital of France is* and *The capital of Germany is*, and press **Copy and compare**:

- **Left grid:** one word's whole state, copied after one layer. It shows where the information
  sits. Here it is on *France* up to layer 19 and moves to *is* at layer 20.
- **Right grid:** one attention head, or in the last column all neurons of a layer.
- **List:** the strongest heads and single neurons. Click one to fly to it.

An effect of 100% means that copying this one part gives the first prompt's full preference
for its own answer over the other prompt's. Negative (orange) works against it.
With Qwen3-0.6B, copying only layer 20 head 13 has an effect of 62% and raises *Paris* from 0.02%
to 35% after the prompt about Germany. The next strongest, layer 26 head 0, reaches 1.7%.

From the command line:

```bash
tensortrace swap MODEL --source "The capital of France is" --target "The capital of Germany is"
```

`--token` and `--against` choose the two answers (by default each prompt's likeliest next
token), `--top` how many parts to list, and `--patch` and `--chat` work as in `ask`.

- **Keep the prompts alike.** Only tokens that differ, and those after them, are tried. Words are
  matched by position; a token without a counterpart is left out.
- **Effects do not add up.** Parts can do the same job twice or make up for each other.
- **It explains this pair of prompts**, not the model in general. Try a few pairs.
- **Single neurons** are tried only in the few layers whose neurons matter most.
- **Qwen 4** passes on four streams, which are copied together. Its table of token sequences goes by
  the words themselves. Copying a word's vector alone therefore does not bring the whole word over.

From Python: `analysis.patching.patch_activity`.

### 5.21 Steering

Steering adds a direction to the model's state while it writes. The weights stay as they are.

In the **Steering** tab:

1. Enter prompts for the usual behavior (**A**) and the behavior to push toward (**B**), 10 or
   more of each, alike in everything else. Press **Find the direction**.
2. Move the slider: 100% moves the state as far as A and B lie apart, and negative values push
   toward A. The model writes an answer to your prompt at each setting, and the table keeps them
   for comparison. *Shift* is how far the prediction of the next token moved, in bits.
3. **Use in the Model tab** applies the setting to every token of the next runs, so that you can
   step through it. **Stop using it**, or undoing the edit, ends that.

From the command line, with a file that `contrast` saved:

```bash
tensortrace contrast MODEL --a @english.txt --b @french.txt --chat --out french.npz
tensortrace steer MODEL --direction french.npz --prompt "What is the best way to learn to swim?" \
    --chat --strength 0,1,2
```

With six questions in English as A and the same in French as B, Qwen3-0.6B answered an English question
in English up to 100%, in a garbled mix at 150%, and in French at 200%.

- **The layer matters.** It starts a little before the middle (12 of 28 here). At layer 22, near the
  one that the Tensor Surgeon suggests, the same push gave garbled French.
- **Too strong a push ruins the text**, and the content can drift before that. Use the lowest
  strength that works.
- **It is not saved in a model file.** To change the weights, use the
  [Tensor Surgeon](#514-tensor-surgeon) or `patch`.
- Direction files from older versions lack what steering needs: run `contrast` again.

From Python: `analysis.steering.steer` and `steering_edit`.

### 5.22 Concepts

One neuron serves many words, which makes neurons hard to read. A **concept set** (a set of
*transcoders*) describes what each layer's neurons do with far more units, 163,840 per layer for
Qwen3-0.6B, of which only about 4 to 45 are active at a token. Many of them stand for one thing.
Others train and publish these sets; TensorTrace reads them, it does not make them.

**Get a set.** The one for Qwen3-0.6B takes 18.8 GB (MIT license):

```bash
hf download mwhanna/qwen3-0.6b-transcoders-lowl0 --include "layer_*.safetensors" \
    --local-dir models/qwen3-0.6b-transcoders
```

Without `--include` it also fetches 34 GB of example texts, which TensorTrace does not read. Put
the folder beside the model file and it is found by itself. The same author has sets for
Qwen3 1.7B, 4B, 8B and 14B; only the 0.6B one was tested here.

In the **Concepts** tab:

1. Enter a prompt and press **Read concepts**. The first time for each model file, this also tries 1,500
   common words to see what activates each concept (about a minute). Later prompts take seconds.
2. Choose a token on the left. For each concept the table shows its *activity*; its *size*, how much it
   writes there; its *push*, what that adds directly to the score of the predicted word; the sample
   words that activate it most; and the next words it favors. The names are guesses from these words.
3. Choose a layer, or sort by push. Concepts that are active for most words are left out, because they
   say little about the prompt; tick the box to see them.
4. Select one or more concepts, set the strength (0 is off, 2 doubles) and press **Test**. The table below
   shows the answer with and without the change. **Show the layer in 3D** opens the layer in the Model tab.

From the command line:

```bash
tensortrace concepts MODEL --prompt "The capital of France is"
tensortrace concepts MODEL L22.C76962 L19.C77691 L22.C62435 --prompt "The capital of France is" --factor 0
```

`--at 3` lists the concepts of another token, `--layers 20-24` only some layers, `--common` also those
active for most words, and `--set FOLDER` names a set that lies elsewhere.

**An example.** For "The capital of France is", Qwen3-0.6B (Q8_0) gives "Paris" 65%. At the last token,
L23.C123952 answers to *France* and favors *French*; L22.C62435 favors *city*; L22.C76962 and
L19.C77691 favor capitals such as *Paris*, *Vienna* and *Berlin*. Switched off:

| Off | "Paris" for France | "Berlin" for Germany |
|---|---|---|
| nothing | 65% | 49% |
| the two *France* concepts (L23.C123952, L21.C24464) | 59% | 48% |
| the three *city* concepts | **7%** | **8%** |

A sentence about boiling water did not change in either case. Of 12 other concepts tried one at a time, ten
moved "Paris" by 15 points or less. The other two moved it more: without L24.C16259 it fell to 36%, and
without L27.C120812, which works against it, it rose to 95%. So a fitting name is no proof that a
concept matters, and an unnamed one can: test it.

**What to know**

- **Concepts leave part of the layer out.** The tab shows how much they explain. On four short texts, that was
  34% to 84% in layers 0 to 15 of Qwen3-0.6B, and 53% to 92% from layer 16 on. A test changes only the
  chosen concepts and keeps the unexplained part, so its result holds for the real model.
- **The first token is unlike all others** and switches on thousands of concepts. It is left out of these numbers.
- **A set belongs to one model.** A fine-tune has the same shape, so its original's set opens, but may fit
  worse: look at how much is explained. Compression costs little: Q4_K_M was at most 3 points behind Q8_0.
- **A test is not saved.** To make a change permanent, turn it into an edit of the weights
  ([section 5.24](#524-editing-by-concept)).
- Supported are plain per-layer sets in the format of circuit-tracer. Qwen3.5, Gemma 2 and 3, Granite,
  mixture-of-experts models, and cross-layer sets are not supported.

From Python: `analysis.concepts.ConceptSet`, `read_concepts` and `try_turns`.

### 5.23 Circuits

The **Circuit** tab draws how a prompt's words lead to the answer, through the concepts of section 5.22.
It uses the concept set that is open in the Concepts tab.

1. Enter a prompt of up to 64 tokens and press **Trace**. A short prompt takes about 8 seconds with Qwen3-0.6B. To ask why
   the answer is not some other word, enter that word under **instead of**.
2. Read the drawing from the bottom, the prompt's words, to the top, the answer. A box is a concept, in
   the column of the token where it is active and the row of its layer. Its label is a word that
   activates it, or after an arrow a word it makes likelier. A dashed **?** is what a layer wrote that no
   concept explains.
3. Click a box for its details, what feeds it and what it feeds. **Switch off and answer** shows the answer without it;
   tick **clicks add to the selection** to switch several off together.

**Colors and lines say different things.**

- **A box's color is measured.** The prompt is run again without that concept at that token. Orange
  concepts help the answer, blue ones work against it, and gray ones change little.
- **A line is calculated.** It shows what one part adds to (orange) or takes from (blue) the next,
  with the attention and the normalization held as they were in this run. These amounts are exact
  under that assumption: together with the constants, they add up to what the part received.

The two can disagree, because the rest of the model reacts when a concept is missing and often makes up
for it. In "The opposite of hot is", L23.C36510 adds 5.3 directly to the score of "cold", yet without it the score
falls by only 0.3. **When they disagree, trust the color.**

From the command line:

```bash
tensortrace circuit MODEL --prompt "The capital of France is"
tensortrace circuit MODEL --prompt "The capital of France is" --against Berlin --top 40 --out circuit.json
```

`--token` explains another answer than the likeliest, `--common` also lists concepts that are active for most
words, and `--set FOLDER` names a set that lies elsewhere.

**An example.** For "The capital of France is", Qwen3-0.6B (Q8_0) says "Paris" (65%). The drawing shows
*France* concepts at "France" from layer 6 to 20, then *France* and *city* concepts at "is" from
layer 19 on. Without the city concept L19.C77691, "Paris" falls to 31%. Asked for "Paris" *instead of Berlin*, the picture
changes: the largest loss, 1.6 of a lead of 8.5, comes from the *France* concept L23.C123952. So the city
concepts seem to make the answer a city, and the France concepts help choose which.

**What to know**

- **Much stays unexplained, and the tab says how much.** Here 17% of the influence on "Paris" could be followed
  back to the prompt's words. 54% ended in parts that no concept explains (16% at the first token
  alone), and 29% was spread over concepts too weak to follow. Two other short prompts gave similar shares.
- **It does not show why attention looked where it did.** For that, use the Attention tab or
  [activation patching](#520-activation-patching-which-part-causes-the-answer).
- **A circuit explains one answer to one prompt.** Try several before you conclude anything general.
- The limits of section 5.22 apply: names are guesses, and only the listed kinds of sets and models work.

The method follows "Circuit Tracing" (Ameisen et al., 2025), which circuit-tracer implements; the measured colors are
an addition. From Python: `analysis.circuit.trace_circuit`.

### 5.24 Editing by concept

A model file holds no concepts, only neurons that produce them together. TensorTrace can still weaken,
switch off or strengthen a concept for good: it looks for the mix of the layer's neurons that follows the
concept, and changes only what that mix writes. The result is an ordinary edit of the weights, which you can
test, undo and save as a normal `.gguf` file.

1. **Choose the concepts.** Either select them in the **Concepts** or **Circuit** tab and press **Edit in Tensor
   Surgeon**, or enter prompts in the **Tensor Surgeon** and press **Compare concepts**. That lists the concepts active in
   at least half the prompts more on one side than on the other. A big difference does not prove that a concept
   matters: a circuit shows which ones do.
2. **Give examples.** The mix is learned from the prompts in A and B. B needs prompts in which the
   concepts are active, 10 or more. Put in A what must stay the same. Without good examples the edit does little.
3. Select the concepts, set the **factor** (0 switches off, 0.5 halves, 2 doubles) and press **Scale selected**.
   The message says how well the edit follows the concepts in prompts it did not learn from.
4. Press **Before / after**, and try prompts that are in neither list. Then **Save edited model...**

From the command line:

```bash
tensortrace concepts MODEL --a @keep.txt --b @remove.txt --out names.txt      # or name them yourself
tensortrace patch new MODEL fix.json
tensortrace patch add fix.json --concepts L22.C76962 L19.C77691 L22.C62435 --prompt @capitals.txt --prompt @keep.txt
tensortrace eval MODEL --tests tests.jsonl --patch fix.json
tensortrace patch export fix.json edited.gguf
```

`--factor` sets the strength (default 0), `--chat` reads the prompts as chat messages, and `--set` names a set that lies
elsewhere. The patch file holds the finished change, so using it needs no concept set.

**An example.** The three *city* concepts of section 5.22 were switched off in Qwen3-0.6B (Q8_0), with 12 prompts such as "The
capital of Spain is" as examples. For prompts that were not among them:

| Prompt | Likeliest word | Original | Concepts off | Edited weights |
|---|---|---|---|---|
| The capital of France is | Paris | 65% | 7% | 5% |
| The capital of Poland is | Warsaw | 43% | 4% | 4% |
| The capital of Kenya is | Nairobi | 59% | 3% | 2% |
| Paris is the capital of | France | 67% | 66% | 66% |
| The opposite of hot is | cold | 57% | 57% | 58% |

So the edit does what switching the concepts off does. A model saved with such an edit also stopped naming Nairobi in
llama.cpp, and still answered the last two prompts as before.

**Concepts or a direction?** Both can change the same behavior, and removing the direction (section 5.14) was
at least as strong in our tests (here with 6 unrelated prompts added to the examples):

| Edit | Capitals no longer named | Unrelated prompts passed | Average shift of those |
|---|---|---|---|
| concepts off | 4 of 6 | 7 of 8 | 0.08 bits |
| concepts at -1 | 6 of 6 | 7 of 8 | 0.34 bits |
| 30% of the layer 14 direction | 5 of 6 | 7 of 8 | 0.04 bits |
| 50% of the layer 14 direction | 6 of 6 | 7 of 8 | 0.13 bits |

- **A concept edit is easier to predict.** Of the 8 unrelated prompts, 7 did not move with the concepts off (0.001 bits or less). The
  whole shift came from "My favorite city in France is", which is about cities too. The direction moved the others a little as well.
- **A broad behavior is not one concept.** Over 1,000 concepts tell French questions from English ones. Switching off the
  40 largest left English answers as they were, but turned French ones partly into Italian or Spanish. For
  something that broad, use the direction.

**What to know**

- It needs a concept set for the model, and the limits of section 5.22 apply. A fine-tune with its own
  behavior may not be described well by its original's set.
- An edit is made for the weights as they are at that moment, with earlier edits included.
- Below 50% on left-out prompts, or with fewer than 5 examples, TensorTrace says that a concept is followed poorly.

From Python: `analysis.concept_edits` (`separating`, `fit_change`) and `Patch.add_concepts`.

---

## 6. Understanding the Event Stream

Every `StepEvent` is addressed by an **ExecPoint** — `(layer, op, token_pos,
branch_id)` — the tool's equivalent of a program counter.

- `layer = -1` is the embedding lookup; `layer = n_layers` is the output norm/logits.
- `values` is the float32 tensor slice produced or consumed by the operation.
- `attention_weights` carries the (heads, positions) attention matrix for
  score/softmax events, and the weights of an `ATTN_LINEAR` event (Qwen3.5).
- MoE models add a `ROUTER` event with `router_logits` and `selected_experts`.
  Their feed-forward events hold the neurons of all experts, zero for those that were not picked.
  Recordings leave those zeros out.

Per token, a dense layer produces 13 events (2 norms, 5 attention ops,
1 residual add, 4 FFN ops, 1 residual add) plus the global embed/logits
events — a 28-layer model yields 367 events per token. That is the
"deliberately slow" promise, made visible.

---

## 7. Breakpoints

Four kinds, combinable (all set fields must match):

| Kind | Example | Use |
|---|---|---|
| Layer | `--break-layer 7` | "What happens in layer 7?" |
| Tensor | `--break-tensor "ffn_down"` | "Pause when this weight fires" |
| Token | `--break-token 3` | "Pause at the 4th token" |
| Condition | `--break-condition "values.max() > 0.3"` | Data breakpoint |

Condition expressions can reference:

- `values` — the event's value array (or None)
- `attention_weights`, `router_logits`, `selected_experts`
- `np` (numpy), `abs`, `min`, `max`, `sum`, `any`, `all`

Examples:

```
values is not None and values.max() > 0.5
attention_weights is not None and attention_weights[0].max() > 0.3
np.abs(values).sum() > 100
```

Expressions are evaluated per event; ones that raise an error simply do not
match. (They are trusted local input — this is a debugger, not a sandbox.)

---

## 8. Python API

Everything the CLI does is available as a library:

```python
import numpy as np
from tensortrace.gguf import GGUFFile
from tensortrace.exec import (
    CharTokenizer, ExecutionStepper, LlamaCppTokenizer, Breakpoint, OpType,
)

# ---- reading tensors ----
gguf = GGUFFile("models/Qwen3-0.6B-Q4_K_M.gguf")
print(gguf.tensor_infos["blk.0.attn_q.weight"])       # name, shape, qtype, bytes
w = gguf.tensor("blk.0.attn_q.weight")
row0 = w.dequantize((0, slice(0, 16)))                # decode only what you ask for
gguf.close()

# ---- stepping ----
with GGUFFile("models/Qwen3-0.6B-Q4_K_M.gguf") as gguf:
    stepper = ExecutionStepper(gguf, LlamaCppTokenizer("models/Qwen3-0.6B-Q4_K_M.gguf"))

    # stream everything
    for ev in stepper.run("The meaning of life is"):
        print(ev.point.layer, ev.point.op.name, ev.tensor)

    # or interact, like a debugger
    stepper.start("hello")
    ev = stepper.step_over()                # execute one primitive op
    sub = stepper.step_into()               # expand a matmul into row-chunk events
    ev = stepper.step_out()                 # skip to the next layer
    ev = stepper.continue_until(Breakpoint(layer=7))
    ev = stepper.continue_until(
        Breakpoint(condition="values is not None and values.max() > 0.5"))

    print(stepper.residual)   # residual stream after the last completed token
    print(stepper.logits)     # logits of the last token
    print(stepper.kv_length)  # how many positions are in the KV cache
```

Key objects:

- `GGUFFile` — read-only, lazy GGUF access (`tensor_infos`, `tensor(name)`, `read_tensor_bytes`).
- `Tensor.dequantize(index)` — decode a whole tensor, a slice, or a single element; only covering blocks are read.
- `ExecutionStepper` — generator over `StepEvent`s; `read()` is the single
  choke point where the patch table applies edit overrides (Part II §10.1).
- `Breakpoint` / `BreakpointManager` — halt conditions; `continue_until` runs to the first hit.
- `Tokenizer` protocol — `LlamaCppTokenizer` for real models, `CharTokenizer` for tests.

---

## 9. Performance Expectations

This tool is **intentionally slow** ([README, section 6](README.md#6-performance-characteristics)). Rough figures on a
0.6B Q4_K_M model:

- `inspect` / `describe`: instant (metadata only)
- `dequant` (every tensor): several seconds
- `step`, `parity`, `record`: about a second for the first token (367 operations), then well under
  a second while the decoded weights fit in memory
- `ask`, `contrast`, `eval`: 4 to 15 seconds; `sweep`: about 4 seconds per patch with 10 tests;
  4 to 6 GB of memory each, so run only one
  or two at a time
- the window: slower while playing, because each step is drawn

On a machine with many cores, try `OPENBLAS_NUM_THREADS=4`; the matrices are small
enough that more threads can slow things down.

Memory stays bounded: the KV cache is capped at 8192 positions by default
(`ExecutionStepper(max_kv=...)`), and large matrices are read in chunks.

---

## 10. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `ImportError: llama-cpp-python is required...` | Install the tokenizer extra: `pip install -e ".[tokenizer]"` |
| `warning: --tokenizer char is a fallback...` | You used `step` on a real model without `--tokenizer llamacpp` |
| `token id N out of range for vocab size ...` | Tokenizer/model mismatch; use `--tokenizer llamacpp` with the model's own tokenizer |
| `no tensor named ...` | Typo, or the GGUF uses a naming scheme this architecture doesn't recognize — run `describe` and check `unrecognized:` |
| `cannot execute architecture ...: head_dim unresolved` | The GGUF lacks attention metadata TensorTrace needs |
| Non-finite values in a step | Weights or activations went NaN/Inf; execution halts with `NonFiniteValuesError` naming the offending channels — revert the edit that caused it (Part II §16) |
| Very high memory use | Lower `max_kv` (default 8192) when constructing `ExecutionStepper` |
| `Entry Not Found` when downloading | The file name is wrong; check the list of files on the model's Hugging Face page |
| Q8_K tensors are "checked structurally" | gguf-py has no Q8_K oracle; TensorTrace verifies them against ggml's layout instead |

---

## 11. Development

Start with [docs/ONBOARDING.md](docs/ONBOARDING.md): how the code is organized, with
diagrams, and where to make common changes.

```bash
pip install -e ".[dev,viz,tokenizer,yaml]"
QT_QPA_PLATFORM=offscreen pytest -q      # all tests, without opening windows
ruff check .
```

Test fixtures build synthetic GGUF models with gguf-py's writer
(`tests/conftest.py`), so the suite runs with no model downloads.
`.gguf` files are gitignored — large binaries should not be committed.
