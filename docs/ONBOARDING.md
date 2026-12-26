# TensorTrace for New Engineers

This is the place to start if you are going to change the code. It explains how the program
is put together, in the order you will need it. For using the program, read
[MANUAL.md](../MANUAL.md); for the rules the design depends on, [ARCHITECTURE.md](../ARCHITECTURE.md).

1. [Get it running](#1-get-it-running)
2. [Five ideas that explain most of the code](#2-five-ideas-that-explain-most-of-the-code)
3. [The packages](#3-the-packages)
4. [One token through the model](#4-one-token-through-the-model)
5. [How edits take effect](#5-how-edits-take-effect)
6. [What happens when you press Step](#6-what-happens-when-you-press-step)
7. [The data structures](#7-the-data-structures)
8. [The Tensor Surgeon](#8-the-tensor-surgeon)
9. [The agent tools and two models](#9-the-agent-tools-and-two-models)
10. [Where to make common changes](#10-where-to-make-common-changes)
11. [Testing](#11-testing)
12. [Known gaps](#12-known-gaps)
13. [Words used here](#13-words-used-here)

---

## 1. Get it running

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,viz,tokenizer,yaml]"
QT_QPA_PLATFORM=offscreen pytest -q      # needs no model file; opens no windows
```

To see the program work, download a model ([MANUAL.md, section 4](../MANUAL.md#4-getting-a-model)) and run:

```bash
tensortrace ui models/Qwen3-0.6B-Q4_K_M.gguf --prompt "The capital of France is" --tokenizer llamacpp
```

Press **Next Token** (F8) a few times, click a bright sphere, then press **F**. That exercises
most of what is described below.

## 2. Five ideas that explain most of the code

1. **The model runs one operation at a time.** `ExecutionStepper` is a Python generator. It
   yields a `StepEvent` after every operation and does nothing until asked for the next one.
2. **Everything on screen comes from `StepEvent`s.** The scene, the recordings and the panels
   never look inside the stepper. This is why a saved recording can be replayed without running
   the model.
3. **Weights are read through `ExecutionStepper.read()`** and changed activations go through
   `write()`. Edits are applied there, so no operation needs to know that edits exist.
4. **The model file is never changed.** Edits live in a `PatchTable` in memory. Saving an edited
   model writes a new file.
5. **The model runs on a worker thread, the window on the main thread.** They talk only through
   Qt signals.

## 3. The packages

```mermaid
%% Packages and what they import at run time. Arrows point at what is used.
%% cli also uses every package below directly, for the commands without JSON.
flowchart TD
    agents(["scripts and LLM agents"]) -.-> cli
    agents -.->|"MCP"| serve
    cli["cli<br/>all commands"]
    serve["serve<br/>the JSON commands as MCP tools"]
    tools["tools<br/>JSON commands: ask, contrast, patch,<br/>eval, search, explain, align, merge ..."]
    ui["ui<br/>Qt window, tabs, worker thread"]
    scene["scene<br/>spheres, arcs, camera, mouse"]
    analysis["analysis<br/>surgeon, patching, steering, scoring, word vectors,<br/>roles of parts, comparing and merging models"]
    exec["exec<br/>stepper, batch runs, events, recordings,<br/>explanations, children of two models"]
    edits["edits<br/>patch table, checks, rules,<br/>surgery, patch files"]
    gguf["gguf<br/>file reader, dequantizers, export"]
    util["util<br/>NaN and divergence checks"]

    cli --> ui
    cli --> tools
    cli --> serve
    serve --> tools
    tools --> analysis
    tools --> exec
    tools --> edits
    tools --> gguf
    ui --> scene
    ui --> analysis
    ui --> exec
    ui --> edits
    ui --> gguf
    scene --> exec
    scene --> edits
    analysis --> exec
    analysis --> edits
    exec --> edits
    exec --> gguf
    exec --> util
    edits -->|"bake.py only"| gguf
    edits -.->|"script.py and recipe.py,<br/>inside a function"| exec
```

Source: [01-packages.mmd](diagrams/01-packages.mmd)

`exec`, `edits`, `gguf` and `analysis` never import Qt or PyVista, so they work in scripts and
tests without a display. `edits` needs one type from `exec` to read edit scripts and imports it
inside the function, to avoid a circular import.

| To find... | Look in |
|---|---|
| the model's math | `exec/stepper.py` (order of operations), `exec/ops.py` (the formulas), `exec/attention.py` (heads) |
| how tensor names become roles | `exec/roles.py` |
| what is special about a model family | `exec/arch/`, one module each |
| how quantized blocks are decoded | `gguf/dequant.py`, `gguf/tensors.py` |
| keeping decoded weights between tokens | `exec/weights.py` |
| recordings and the `.ttrec` format | `exec/recording.py` |
| why the model predicted something | `exec/explain.py` (chains), `exec/trace.py` (one object) |
| mixture-of-experts layers | `exec/experts.py` |
| linear attention (Qwen3.5) | `exec/linear.py` |
| parallel streams, the sequence table and the attention filter (Qwen 4) | `exec/streams.py`; `exec/replay.py` rebuilds the streams from a recording |
| which model designs can be run | `exec/support.py` |
| fast runs of many prompts | `exec/batch.py` |
| choosing the next token | `exec/sampling.py`, `ExecutionStepper.next_token`, `batch.sample` |
| the search for the best settings | `analysis/search.py` (the strategy); `tools.search` and `ui/surgeon_search.py` measure |
| what an edit does | `edits/patch_table.py`, `edits/surgery.py` |
| which edits are refused, and why | `edits/check.py`; the names and sizes are `ExecutionStepper.edit_targets` |
| where spheres and arcs go | `scene/scene_graph.py`; drawing them is `scene/render.py` |
| mouse and keyboard in the 3-D view | `scene/picking.py`, `FlyControls` in `scene/render.py` |
| the window, buttons and threads | `ui/shell.py`; the worker thread is `ui/controller.py`, recordings are `ui/playback.py`, breakpoints and edit chains are `ui/edit_tools.py`; the operation bar and predictions are `ui/flow_panels.py` |
| stopping when a value becomes NaN or infinite | `util/finite.py` |
| a tab | `ui/views.py`, `ui/latent_space.py`, `ui/layer_roles.py`, `ui/common_ground.py`, `ui/surgeon.py`, `ui/patching.py`, `ui/steering.py`, `ui/concepts.py`, `ui/circuit.py` |
| lighting up a word in the scene | `analysis/activity.py`, `ui/word_light.py` |
| the dossier of a part, and the silence test | `analysis/parts.py`, `ui/dossier.py`; `tensortrace look` prints the same |
| the trails along the path of a token or a typed word | `analysis/trails.py`, drawn by `VectorView` in `ui/views.py` |
| activation patching and steering | `analysis/patching.py`, `analysis/steering.py`; both use `BatchRunner.change` |
| concepts from published sets | `analysis/concepts.py`, `ui/concepts.py`; uses `BatchRunner.mlp` |
| circuits through concepts | `analysis/circuit.py`, `ui/circuit.py` |
| concepts as weight edits | `analysis/concept_edits.py`; the Tensor Surgeon tab and `patch add --concepts` |
| comparing two models | `analysis/common_ground.py`, `ui/common_ground.py` |
| merging two models | `analysis/average.py` for fine-tunes of one model; otherwise `exec/child.py`, `exec/vocabulary.py`, `analysis/merge.py` |
| what layers, heads and neurons respond to | `analysis/roles.py`, `ui/layer_roles.py` |
| the command line | `cli.py`; the JSON commands for agents are in `tools/`, served over MCP by `serve.py` |
| patch files and their scores | `edits/recipe.py`, `analysis/evaluate.py`, `analysis/attempts.py` |

## 4. One token through the model

Boxes with names in capitals are the events, in order. Dashed arrows show where edits to
activations apply.

```mermaid
%% One token through a dense model. Each box with a capital name is one StepEvent.
%% Dashed arrows show where edits to activations apply (PatchTable).
flowchart TD
    token(["token id"]) --> embed["EMBED_LOOKUP<br/>layer -1"]
    embed --> stream1(["residual stream x"])

    subgraph layer["repeated for every layer: 13 events"]
        direction TB
        stream1 -. "Qwen 4, layer 1: SEQUENCE_ADD" .-> norm1
        stream1 --> norm1["LAYERNORM"]
        norm1 --> qkv["ATTN_QKV_PROJ"]
        qkv --> pos["Q/K norm (Qwen3), RoPE,<br/>append K and V to the cache<br/>(no event)"]
        pos --> scores["ATTN_SCORES"]
        scores --> soft["ATTN_SOFTMAX<br/>attention per head and token"]
        qkv -. "Qwen3.5, most layers" .-> linear["ATTN_LINEAR<br/>weights per head and token"]
        linear -.-> agg
        soft --> agg["ATTN_VALUE_AGG<br/>one vector per head"]
        agg --> out["ATTN_OUT_PROJ"]
        out -. "Gemma 2, 3: POST_NORM" .-> add1["RESIDUAL_ADD<br/>x + attention"]
        add1 --> norm2["LAYERNORM"]
        norm2 --> gate["FFN_GATE"]
        norm2 --> up["FFN_UP"]
        gate --> act["ACTIVATION<br/>silu(gate) * up (Gemma: gelu) = the neurons"]
        up --> act
        act --> down["FFN_DOWN"]
        down -. "Gemma 2, 3: POST_NORM" .-> add2["RESIDUAL_ADD<br/>x + feed-forward"]
        stream1 -->|"skip"| add1
        add1 -->|"skip"| add2
    end

    add2 --> norm3["LAYERNORM<br/>layer n_layers"]
    norm3 --> logits["LOGITS<br/>a score for every word"]
    logits --> next(["likeliest token, or drawn by a Sampler,<br/>when generating"])

    mask["act.blk.N.attention<br/>MASK"] -.-> soft
    mask -.-> linear
    head["act.blk.N.head"] -.-> agg
    ffn["act.blk.N.ffn"] -.-> act
    res1["residual"] -.-> add1
    res2["residual, then<br/>act.blk.N.residual"] -.-> add2
```

Source: [02-forward-pass.mmd](diagrams/02-forward-pass.mmd)

A dense layer gives 13 events. Add the embedding, the final norm and the logits, and
Qwen3-0.6B, with 28 layers, gives 367 events per token. Gemma 2 and 3 layers give 15,
and the linear attention layers of Qwen3.5 give 12.

Things that surprise people:

- `layer` is -1 for the embedding and `n_layers` for the final norm and logits.
- One token is processed at a time, prompt tokens included. Earlier tokens are only present as
  keys and values in the cache.
- There are two `RESIDUAL_ADD` events per layer. The second one is the state that leaves it.
- Qwen models rotate positions with a different pairing (`neox`) from Llama, and Qwen3 also
  normalizes queries and keys per head. Getting either wrong still produces fluent-looking
  numbers, so check with `tensortrace parity`.
- Gemma 2 and 3 normalize what a layer adds. Code that asks what a head or neuron contributes to
  the stream must go through `ops.as_added` and the norm's gain. `ModelDesc` holds all other
  per-family rules, and `tests/test_family_parity.py` checks each against llama.cpp.
- Mixture-of-experts layers have a `ROUTER` event first. After it, all experts' neurons are one
  row, already multiplied by their experts' shares and zero for those not picked, so that
  what a layer writes is one matrix times that row. `exec/experts.py` joins that matrix from the
  experts' tensors: read `roles.down`, not `roles.ffn_down`, and use `experts.onto` for a product with
  all of it. `tests/test_moe_parity.py` checks each family, `tests/test_experts.py` the tools.
- **Layers of one model can differ.** In Qwen3.5 most layers have linear attention, with other heads
  than the ordinary ones. Use `roles.heads`, `roles.head_dim`, `roles.query_rows(head)` and
  `roles.value_rows(head)`, never `model.n_heads`; `model.pad_heads` makes room for any layer in one array.
  A linear layer's event is `ATTN_LINEAR` instead of scores and softmax (`events.ATTENDED` names
  both kinds). Its weights are exact but can be negative and do not add up to 1;
  `ops.attention_shares` turns them into shares for display. `tests/test_linear.py` checks all this.

## 5. How edits take effect

```mermaid
%% The three places where an edit can change a computation. PatchTable.put refuses
%% an edit that could not work (edits/check.py), so none is silently ignored.
flowchart TB
    subgraph read["Weights: ExecutionStepper.read(tensor, index)"]
        direction TB
        file[("GGUF file<br/>read-only")] --> deq["Tensor.dequantize(index), or<br/>kept by a WeightCache"]
        baked["baked blocks<br/>replace their bytes"] -.-> deq
        deq --> surgery["surgeries, in order<br/>LowRank, ScaleColumns"]
        surgery --> records["EditRecords on this tensor<br/>SET ZERO SCALE ADD CLAMP"]
    end

    subgraph mask["Attention: _attend(layer, scores)"]
        direction TB
        raw["scores"] --> hide["PatchTable.mask_attention<br/>masked entries become -inf"]
        hide --> softmax["softmax"]
    end

    subgraph write["Activations: ExecutionStepper.write(name, values)"]
        direction TB
        value["computed values"] --> apply["PatchTable.apply_write<br/>SET ZERO SCALE ADD CLAMP FREEZE"]
    end

    records --> op["the operation"]
    softmax --> op
    op --> value
    apply --> event["StepEvent is yielded"]
    event --> after["_after_event:<br/>expire STEP and TOKEN edits,<br/>then RuleEngine may add records"]
    after -.->|"seen by the next operation"| records
```

Source: [03-edit-paths.mmd](diagrams/03-edit-paths.mmd)

Activations have names of their own:

| Name | What it is |
|---|---|
| `act.blk.N.attention` | attention scores of layer N, by head and token; only `MASK` works here, and only here |
| `act.blk.N.head` | each head's output in layer N |
| `act.blk.N.ffn` | the neurons of layer N |
| `act.blk.N.residual` | the stream leaving layer N |
| `residual` | the stream at every write, in every layer (used by `FREEZE` and by ablation) |

Two edits at the same place do not add up: the newer one replaces the older. Surgeries are
different. They change whole matrices, they do add up, and edit records apply on top of them.

`exec/batch.py` has its own, faster version of the forward pass. It honors surgeries and weight
edits but **ignores edits to activations**. The math of attention, experts and streams
is in functions that both runners call. If you change anything else in `stepper.py`, change it
there too; `tests/test_surgeon.py` compares the two.

## 6. What happens when you press Step

```mermaid
%% What happens between pressing Step Over and seeing the result.
sequenceDiagram
    actor User
    box UI thread
        participant Shell as TensorTraceShell
        participant Scene as SceneGraph + SceneRenderer
    end
    box Worker thread
        participant Ctl as ExecutionController
        participant Step as ExecutionStepper
    end

    User->>Shell: F10 (Step Over)
    Shell->>Shell: _request: go to the live run, _pending += 1
    Shell-)Ctl: command signal ("step_over", None)
    Ctl->>Step: step_over()
    Step->>Step: resume the generator for one operation
    Step-->>Ctl: StepEvent
    Ctl->>Ctl: check breakpoints, FlowTracer.trace(event)
    Ctl-)Shell: event_ready(event)
    Ctl-)Shell: idle(reason)
    Shell->>Shell: live.append(event)
    Shell->>Scene: graph.on_event(event)
    Note over Shell: _on_idle: _pending -= 1, redraw now
    Shell->>Scene: renderer.update()
    Scene-->>User: new picture
    Note over Shell,Ctl: Play asks for the next step only here, after drawing
```

Source: [04-one-step.mmd](diagrams/04-one-step.mmd)

Rules that keep this working:

- Only the worker advances the stepper. The window may call `stepper.read()` to look at weights.
  `PatchTable` has a lock, because the window changes it while the worker reads it.
- Every advancing command ends with exactly one `idle` signal. `_pending` counts them; if one
  went missing, the buttons would stop responding.
- Long runs send events faster than the scene can draw. A 30 ms timer draws the latest state;
  every event still reaches the scene graph and the recording.
- Long analysis goes through `shell.run_job(title, work, done)`: `work(progress, stop)` runs on
  the worker, `done(result, error)` in the window. Only one job runs at a time, and none starts
  while the model is being advanced.

An event goes to these places. Replaying a recording enters the same path at `_show_event`:

```mermaid
%% Who uses a StepEvent, live or replayed. Replaying runs no model code.
flowchart LR
    stepper["ExecutionStepper"] --> tracer["FlowTracer<br/>adds the flow lines"]
    tracer --> record["Recording.append"]
    record -->|"live, or rebuild(index)<br/>from the timeline"| show["shell._show_event"]
    file[(".ttrec file")] <-->|"save, load"| record

    show --> graph3d["SceneGraph<br/>3-D scene"]
    show --> passes["PassRecorder<br/>feeds the Inspector's trace"]
    show --> hud["Hud"]
    show --> pred["PredictionPanel"]
    show --> strip["TokenStrip"]

    record -->|"passes(position)"| views["Vectors and Attention tabs"]
    record --> words["Words by layer tab<br/>(read_as_words)"]
    record --> explain["Explainer<br/>prediction chain"]
    record -->|"two of them"| diff["RecordingDiff"]
```

Source: [05-event-consumers.mmd](diagrams/05-event-consumers.mmd)

The step buttons depend on the state of the run:

```mermaid
%% The shell's run, as seen by the step buttons.
stateDiagram-v2
    [*] --> NoRun
    NoRun --> Tokenized: Tokenize
    NoRun --> Advancing: Start, Play or a step button
    Tokenized --> Advancing: Start, Play, a step button or a chip
    Advancing --> Paused: idle (step done, breakpoint, or pause)
    Paused --> Advancing: a step button, Play, or a later chip
    Advancing --> Finished: stream_finished
    Finished --> Advancing: Start (a new run)
    Paused --> LookingBack: timeline, an earlier chip, Replay
    Finished --> LookingBack: timeline, a chip, Replay
    LookingBack --> Advancing: a step button or Play returns to the live run and moves on
    LookingBack --> Finished: the same, if the run had ended
    Paused --> Tokenized: Tokenize drops the run
    Finished --> Tokenized: Tokenize drops the run

    note right of Advancing
        _pending > 0
        The worker owns the stepper.
    end note
    note right of LookingBack
        shown and cursor pick the moment.
        live still points at the run.
    end note
```

Source: [06-run-states.mmd](diagrams/06-run-states.mmd)

`live` is the run being computed, `shown` is the recording on screen and `cursor` the event it
has reached. They differ while you look back or have opened another recording. A run can keep
advancing while you look at an earlier moment.

## 7. The data structures

Not every field is shown, only those you will meet first. Notes such as "heads x tokens" give
an array's shape.

### The model file

`ModelDesc` holds tensor *names*, not data. Ask the stepper's `read()` for values.

```mermaid
%% The model file and what TensorTrace learns from it.
classDiagram
    direction LR
    class GGUFFile {
        path: Path
        tensor_infos: dict
        architecture: str
        get(key) metadata
        tensor(name) Tensor
        read_tensor_bytes(name)
    }
    class TensorInfo {
        <<dataclass>>
        name: str
        shape: tuple
        qtype: GGMLQuantizationType
        n_elements: int
        n_bytes: int
        data_offset: int
    }
    class Tensor {
        name: str
        shape: tuple
        qtype: GGMLQuantizationType
        dequantize(index) float32 array
    }
    class ModelDesc {
        <<dataclass>>
        architecture: str
        n_layers: int
        n_heads: int
        n_kv_heads: int
        head_dim: int
        hidden_dim: int
        intermediate_dim: int
        vocab_size: int
        context_length: int
        token_embd: tensor name
        output: tensor name or None if tied
        output_norm: tensor name
        unrecognized: list
        from_gguf(gguf)
    }
    class LayerRoles {
        <<dataclass, values are tensor names>>
        index: int
        attn_norm: str
        attn_q: str
        attn_k: str
        attn_v: str
        attn_o: str
        ffn_norm: str
        ffn_gate: str
        ffn_up: str
        ffn_down: str
        router: str
        blocks: list~Block~
        is_moe: bool
    }
    GGUFFile "1" *-- "*" TensorInfo : tensor_infos
    GGUFFile ..> Tensor : creates
    Tensor --> TensorInfo : describes
    ModelDesc ..> GGUFFile : read from
    ModelDesc "1" *-- "*" LayerRoles : layers
```

Source: [07-data-model-file.mmd](diagrams/07-data-model-file.mmd)

### Running and recording

```mermaid
%% Running a model: the stepper, its events, and what is kept of them.
classDiagram
    direction LR
    class ExecutionStepper {
        model: ModelDesc
        patch_table: PatchTable
        rule_engine: RuleEngine
        weights: WeightCache
        edit_targets() names and sizes
        run(prompt) events
        start(prompt)
        step_over() StepEvent
        read(tensor, index) weights
        write(tensor, values) activations
        snapshot() Checkpoint
        replay(checkpoint) events
    }
    class WeightCache {
        read(tensor, index) weights as in the file
    }
    class StepEvent {
        <<dataclass>>
        point: ExecPoint
        tensor: str
        values: array or None
        attention_weights: heads x tokens, or None
        router_logits: array or None
        selected_experts: tuple
        flow: tuple of FlowEdges
    }
    class ExecPoint {
        <<frozen dataclass>>
        layer: int, -1 is the embedding
        op: OpType
        token_pos: int
        branch_id: str
    }
    class FlowEdges {
        <<dataclass>>
        stage: str
        layer: int
        src_kind: str
        src_layer: int
        dst_kind: str
        src: indices
        dst: indices
        weight: contributions
    }
    class Recording {
        model: dict with fingerprint
        prompt: str
        tokens: list of id and text
        events: list of StepEvent
        starts: first event of each token
        top: predictions by token
        explanations: dict by token
        edits: labels
        rebuild(index) events
        passes(position) LayerPass by layer
        save(path)
        load(path)
    }
    class LayerPass {
        <<dataclass>>
        token_pos: int
        attn_in: array
        attention: heads x tokens
        mixed: heads x head_dim
        ffn_in: array
        neurons: array
        before: stream entering
        mid: stream after attention
        after: stream leaving
    }
    class Explanation {
        <<dataclass>>
        position: int
        token_id: int
        probability: float
        parts: list of Part
        chain: list of Part
    }
    class Part {
        <<dataclass>>
        kind: str
        layer: int
        index: int
        token: int
        amount: float
        source: int
    }
    class Checkpoint {
        <<dataclass>>
        kv: K and V by layer
        kv_len: int
        logits: array
        token_ids: list
    }
    class Branch {
        <<dataclass>>
        name: str
        checkpoint: Checkpoint
        patch_table: PatchTable
        rules: RuleEngine
    }
    ExecutionStepper --> WeightCache : keeps decoded weights
    ExecutionStepper ..> StepEvent : yields
    StepEvent *-- ExecPoint
    StepEvent *-- "0..n" FlowEdges
    Recording *-- "*" StepEvent
    Recording ..> LayerPass : passes
    Recording *-- "0..n" Explanation
    Explanation *-- "*" Part
    Branch --> Checkpoint
    Checkpoint <.. ExecutionStepper : snapshot
```

Source: [08-data-execution.mmd](diagrams/08-data-execution.mmd)

`Recording.passes(position)` turns a token's events back into one `LayerPass` per layer. Most
analysis starts there. `Recording.model` has a fingerprint, so that recordings from different
models are not compared by mistake.

A `Checkpoint` holds finished tokens only. Taken in the middle of a token, a replay continues
after the last finished one.

### Edits

```mermaid
%% Edits: small records in one table that the stepper consults.
classDiagram
    direction LR
    class PatchTable {
        check(record) raises if it cannot work
        put(record)
        put_baked(gguf, record)
        remove(tensor, index)
        expire(point)
        apply(tensor, values, index)
        apply_write(tensor, values, layer)
        mask_attention(layer, scores)
        add_surgery(surgery)
        surgeries: tuple
        surgeries_only() PatchTable
        copy(replay_from) PatchTable
    }
    class EditRecord {
        <<frozen dataclass>>
        tensor: weight or activation name
        index: ints and slices
        op: EditOp
        value: float or tuple
        scope: EditScope
        lifetime: Lifetime
        label: str
        created_at: ExecPoint
        original_value: float
    }
    class EditOp {
        <<enumeration>>
        SET
        ZERO
        SCALE
        ADD
        CLAMP
        MASK
        FREEZE
    }
    class Lifetime {
        <<enumeration>>
        STEP
        TOKEN
        SESSION
    }
    class EditLedger {
        table: PatchTable
        commit(record)
        undo()
        redo()
        revert_all()
    }
    class RuleEngine {
        rules: list
        check(event) records
        reset()
    }
    class TampRule {
        <<dataclass>>
        condition: expression on an event
        tensor: str
        op: EditOp
        value: float
        lifetime: Lifetime
        max_fires: int
    }
    class Chain {
        <<dataclass>>
        name: str
        links: list
    }
    class ChainLink {
        <<dataclass>>
        tensor: str
        index: tuple
        op: EditOp
        value: float
        scope: EditScope
    }
    class Surgery {
        <<frozen dataclass>>
        label: str
        changes: tuple
    }
    class LowRank {
        <<frozen dataclass>>
        tensor: str
        left: rows x k
        right: k x columns
    }
    class ScaleColumns {
        <<frozen dataclass>>
        tensor: str
        start: int
        stop: int
        factor: float
    }
    EditLedger --> PatchTable : commits to
    PatchTable o-- "0..n" EditRecord
    PatchTable o-- "0..n" Surgery
    EditRecord --> EditOp
    EditRecord --> Lifetime
    Surgery *-- LowRank
    Surgery *-- ScaleColumns
    RuleEngine o-- TampRule
    TampRule ..> EditRecord : makes
    Chain *-- ChainLink
    ChainLink ..> EditRecord : apply_chain
```

Source: [09-data-edits.mmd](diagrams/09-data-edits.mmd)

`EditLedger` provides undo for edit records. Surgeries have their own undo, in the Tensor Surgeon.

### The 3-D scene

```mermaid
%% The 3-D view: SceneGraph is plain data, SceneRenderer draws it with VTK.
classDiagram
    direction LR
    class SceneGraph {
        rows: SphereRow by kind and layer
        arcs: list of Arc
        flows: FlowEdges by layer and stage
        chain: list
        selected: kind, layer, index
        selected_arc: Arc key
        focus: ObjectTrace or None
        active_layer: int
        active_token: int
        on_event(event)
        hit_of(kind, layer, index) SphereHit
        drawn_arcs(layer)
        set_edits(records)
        reset()
    }
    class SphereRow {
        <<dataclass>>
        kind: RowKind
        layer: int
        tensor: str
        centers: n x 3
        source_indices: channel shown by each sphere
        values: n
        radii: n
        colors: n x RGBA
        vmax: color scale
        n_source: channels the row stands for
        full: every channel's latest value
    }
    class RowKind {
        <<enumeration>>
        RESIDUAL
        FFN
        HEAD
        TOKEN
    }
    class Arc {
        <<dataclass>>
        layer: int
        head: int
        key_token: the token read
        query_token: the token reading
        weight: share of attention
        age: tokens since
    }
    class SphereHit {
        <<dataclass>>
        kind: RowKind
        layer: int
        tensor: str
        index: tuple
        value: float
        point_id: sphere number
    }
    class SceneRenderer {
        graph: SceneGraph
        plotter: PyVista plotter
        paused: bool
        update()
        view(name)
        focus(hit, trace)
        show_arc(arc)
    }
    class SpherePicker {
        on_pick: callback
        pick(x, y) SphereHit or Arc
    }
    class FlyControls {
        speed: float
        camera_pose()
        glide_from(pose)
    }
    class Hud {
        on_event(event)
        set_picked(hit)
        refresh()
    }
    SceneGraph *-- "*" SphereRow
    SceneGraph *-- "0..n" Arc
    SphereRow --> RowKind
    SceneGraph ..> SphereHit : creates
    SceneRenderer --> SceneGraph : draws
    SceneRenderer *-- FlyControls
    SceneRenderer *-- Hud
    SpherePicker --> SceneRenderer
    SpherePicker ..> SphereHit : reports
    SpherePicker ..> Arc : reports
```

Source: [10-data-scene.mmd](diagrams/10-data-scene.mmd)

A row can stand for more channels than it has spheres. Each sphere then shows the strongest
channel of its group, and `source_indices` says which one. Never assume that sphere 5 is
channel 5: use `sphere_of()` and `hit_of()`.

`SceneGraph` has no PyVista in it and can be tested as plain data. Its `*_dirty` flags tell
`SceneRenderer.update()` what to rebuild; set them when you change what they cover.

## 8. The Tensor Surgeon

```mermaid
%% The Tensor Surgeon, from two sets of prompts to an edited model file.
flowchart TD
    a["prompts A<br/>behavior to keep"] --> run
    b["prompts B<br/>behavior to remove"] --> run
    run["run_group, once per set<br/>(BatchRunner: all prompts together, no events)"]
    run -->|"stream, neurons and heads<br/>at each prompt's last token"| study["compare_groups<br/>Study: direction and gap per layer,<br/>suggested layer"]
    study --> writers["find_writers<br/>heads and neurons that write<br/>the difference"]
    study -->|"Study.removable: without<br/>what A's prompts share"| remove["remove_direction"]
    writers --> scale["scale_parts"]
    remove --> surgery["Surgery<br/>added to the PatchTable"]
    scale --> surgery
    surgery --> test["try_out<br/>same prompts, original and<br/>edited weights"]
    test -->|"not good enough"| undo["undo_surgery"]
    undo --> study
    test -->|"good"| save["export_model<br/>new GGUF file, read back and checked"]
    surgery --> runs["every run started afterwards"]
```

Source: [11-tensor-surgeon.mmd](diagrams/11-tensor-surgeon.mmd)

`analysis/search.py` picks the settings of `remove_direction` by itself. It knows nothing about models: it
is given a `measure(setting)` function and tries settings until the budget is used up.

Two neighbors change activity, not weights, through the `BatchRunner.change` hook, which is called
with every head output, neuron activation and stream:

- **Activation patching** (`analysis/patching.py`) replaces one part's values in a target prompt
  with those of a source prompt.
- **Steering** (`analysis/steering.py`) adds a multiple of `Study.gap(layer)` to the stream. For
  runs in the Model tab, `steering_edit` makes the same push an ordinary edit record.

**Concepts** (`analysis/concepts.py`) use a second hook, `BatchRunner.mlp`, which sees what every
feed-forward layer reads and writes. `ConceptSet` maps the files and decodes one block at a time, because a
set is far larger than its model. `turning` adds only the change of the chosen concepts to the layer's real
output, so what the set leaves unexplained stays as it was.

**Circuits** (`analysis/circuit.py`) hold one run's attention patterns and norm gains still, which makes everything
between two feed-forward layers linear. `Tracer.back` then runs from several targets back to
the word vectors and collects what every concept, unexplained part and constant adds to each.
`trace_circuit` follows the most influential concepts first. `tests/test_circuit.py` checks that the parts
add up to what each target received; keep that true when you change the stepper. `_measure`
runs the prompt again without each concept, 32 copies in a batch.

**Editing by concept** (`analysis/concept_edits.py`). `fit_change` finds, by ridge regression, neurons of a layer that
follow a concept, and returns a `Surgery` with one `LowRank` change of `ffn_down`: what the concept
writes, times that mix. It learns from the user's prompts, the texts in `analysis/roles.py` and common words. `Patch.add_concepts` stores the
finished matrices, unlike the other operations, which are worked out again on each use.

The Latent space tab uses the same `BatchRunner` to read many words at once
(`analysis/words.py`), and so does the Layers & heads tab (`analysis/roles.py`).

## 9. The agent tools and two models

The JSON commands are in `tools/`, one file per group. A command `x` has `add_x` (its options), `run_x`
(checks the input before the model is loaded) and the function that does the work; `COMMANDS` in
`tools/__init__.py` lists them, so a new command needs a line there. Each gets a `Session`, prints one
JSON object, and is offered over MCP by `serve.py` (all but `merge`). An agent goes round this loop:

```mermaid
%% The loop that a script or an LLM agent goes through with the JSON commands.
flowchart TD
    subgraph learn["Learn"]
        direction LR
        ask["ask<br/>what does it say?"]
        explain["explain, look, survey, swap<br/>which parts, and what do they do?"]
        contrast["contrast<br/>what separates prompts A from B?"]
    end
    contrast -->|"--out"| direction[("found.npz<br/>Direction")]
    learn --> patch["patch new, patch add"]
    direction --> patch
    patch --> file[("patch.json<br/>Patch: a list of operations,<br/>tied to one model file")]
    tests[("tests.jsonl<br/>what should change,<br/>what should stay")] --> eval
    file --> eval["eval<br/>one patch"]
    direction --> steer["steer<br/>push without changing weights"]
    direction --> sweep["search, sweep<br/>many patches"]
    tests --> sweep
    eval --> log[("tests.log.jsonl<br/>every patch scored")]
    sweep --> log
    log -->|"log --restore"| file
    eval -->|"score too low:<br/>patch undo, try another"| patch
    eval -->|"good, also on fresh prompts"| export["patch export<br/>new GGUF file"]

    session["Session (tools/base.py)<br/>the open model, its decoded weights, earlier results"]
    session -.->|"one command, or kept open by serve"| learn
    session -.-> eval
    session -.-> sweep
```

Source: [12-agent-tools.mmd](diagrams/12-agent-tools.mmd)

A patch file is not an edit script: it holds whole-part operations (`edits/recipe.py`), and
`Patch.table()` turns them into surgeries and edit records.

Two models are compared and combined through the text they read, because their tokens, sizes and
layers differ. Only fine-tunes of one model are combined weight by weight (`analysis/average.py`):

```mermaid
%% Two models: how alike they are, and a child of both.
flowchart TD
    a[("model A")] --> read
    b[("model B")] --> read
    text["the same words or running text"] --> read
    read["read_both<br/>each in its own tokens;<br/>positions matched by text"]
    read --> compare["compare_models"]
    compare --> ground["CommonGround<br/>which layers correspond, and how often<br/>a translated word lands on itself"]
    ground --> tab["Common ground tab,<br/>tensortrace align"]

    a -->|"fine-tunes of one model"| average["Average<br/>lines up B's scales, then mixes the weights,<br/>or adds what B learned since a base"]
    b --> average
    average --> file[("child.gguf<br/>a normal model file")]

    a --> parents["two Parents"]
    b --> parents
    skills["one sample text per skill"] --> split["split_text<br/>two thirds to learn, one third held back"]
    split --> blend
    split --> stitch
    parents --> blend["make_blend<br/>both predict; fits the Gate that mixes them"]
    parents --> stitch["make_stitch<br/>A's early layers, a Translation,<br/>B's late layers (experiment)"]
    blend --> child[("child.npz<br/>ChildFile: the gate or the map,<br/>and where the parents are")]
    stitch --> child
    child -->|"build(parents)"| write["Blend or Stitch: write(prompt)"]
    write --> judge["merge ask, merge eval<br/>next to both parents"]
```

Source: [13-two-models.mmd](diagrams/13-two-models.mmd)

`Interpreter` (`exec/vocabulary.py`) carries one parent's predictions over to the other's tokens.
What these parts keep:

```mermaid
%% What the agent tools and merging keep: patch files, scores and children.
classDiagram
    direction LR
    class Session {
        gguf: GGUFFile
        base: the decoded original weights
        fingerprint: str
        tokenizer(chat)
        stepper(table) KeepingStepper
        original(tests, chat, tokens) earlier results
        survey(patch)
    }
    class Patch {
        <<dataclass, saved as JSON>>
        model_name: str
        model_file: str
        fingerprint: str
        ops: list of dict
        add_scale()
        add_direction()
        add_concepts()
        add_weights()
        table(gguf) PatchTable
    }
    class Direction {
        <<dataclass, saved as npz>>
        vectors: one per layer
        whole: with what A's prompts share
        suggested: int
        source: str
        fingerprint: str
    }
    class Test {
        <<dataclass>>
        prompt: str
        kind: change or keep
        expect: tuple
        avoid: tuple
        next: str
    }
    class Result {
        <<dataclass>>
        test: Test
        text: str
        passed: bool
        why: str
        probability: float
        shift: bits the prediction moved
    }
    class ChildFile {
        <<dataclass, saved as npz>>
        method: blend or stitch
        parents: name, file and fingerprint of each
        writer: int
        arrays: the gate or the map
        report: dict
        build(parents) Blend or Stitch
    }
    class Parent {
        gguf: GGUFFile
        runner: BatchRunner
        vocabulary: Vocabulary
        read(texts)
    }
    class Blend {
        writer: Parent
        listener: Parent
        gate: Gate
        interpreter: Interpreter
        write(prompt, count)
    }
    class Gate {
        <<dataclass>>
        weights: five numbers
        fit(inputs, own, other) Gate
    }
    class Interpreter {
        interpret()
    }
    class Stitch {
        first: Parent
        second: Parent
        translation: Translation
        write(prompt, count)
    }
    class Translation {
        <<dataclass>>
        sources: where A is read
        depth: layer of B it continues at
        weights: the linear map
    }
    Session ..> Patch : applies
    Patch ..> Direction : add_direction copies from
    Result --> Test
    ChildFile ..> Blend : builds
    ChildFile ..> Stitch : builds
    Blend --> "2" Parent
    Blend *-- Gate
    Blend *-- Interpreter : turns one's tokens into the other's
    Stitch --> "2" Parent
    Stitch *-- Translation
```

Source: [14-data-patches-children.mmd](diagrams/14-data-patches-children.mmd)

## 10. Where to make common changes

**Support another quantization format.** Add a decoder to `gguf/dequant.py` and to its tables.
`tests/test_dequant.py` compares it with llama.cpp and gguf-py; `tensortrace dequant MODEL` checks a real file.

**Support another architecture.** Add a module to `exec/arch/` that returns the settings in which
the family differs, and enter it in `RULES` there and in `FAMILIES` in `exec/support.py`. New tensor
names go in `exec/roles.py`. Matrices that a file stacks in one tensor are taken apart in
`gguf/reader.py`, so that nothing else needs to know. Handle any
differences in attention in `exec/attention.py`, and others in both `exec/stepper.py` and
`exec/batch.py`. Run `tensortrace parity`.
If part of a model is not implemented, refuse to run it, as is done for DeepSeek; a wrong
answer looks just like a right one here.

**Add an operation to the event stream.** Add it to `OpType`, yield it from the stepper, and
decide what `SceneGraph.on_event`, `PassRecorder` and `OperationBar` do with it. Files save the
name of the operation, so do not rename existing ones.

**Add a tab.** Tabs that follow the timeline subclass `_View` in `ui/views.py` and implement
`show_moment(moment)`. Tabs with their own data follow `ui/latent_space.py`. Register the tab in
`TensorTraceShell.__init__`, and put anything slow into `run_job`.

**Add an edit operation.** Add it to `EditOp`, implement it in `edits/apply.py`, and list it in
`editable_ops` in `ui/inspector.py`.

**Add a command.** One that prints JSON goes in its group's file in `tools/`: write `add_x`, `run_x` and the
work, and add a line to `tools/__init__.py`. Any other command gets a parser in `build_parser` and a
`cmd_...` function in `cli.py`. Either way, add a section to the manual. A test fails if the manual does not mention the command.

**Change something shown in a diagram.** Edit the file in [diagrams/](diagrams/) and copy it into
this page. `tests/test_docs.py` fails if the two differ, or if a class diagram names a field that
no longer exists.

## 11. Testing

```bash
QT_QPA_PLATFORM=offscreen pytest -q      # everything
pytest -q tests/test_stepper.py          # one file
ruff check .
```

- Tests build tiny random models (`tests/conftest.py`). They check the math against an
  independent implementation, not against stored numbers.
- Tests that need the real model or `llama_cpp` skip themselves when it is missing. Run them
  before changing the math: a layout mistake once passed every synthetic test.
- **Qwen 4 passes on four streams.** Inside the stepper and `BatchRunner` the state is
  `(streams, channels)`; events, edits and callbacks see the average. `BatchRunner.states` holds all of them.
  Each stream takes its own share of a layer's output, and the gains include the average share, so
  heads and neurons still add up to what the average stream gained. Code that goes from the
  stream to the scores cannot use the average. Either take all streams, from `Recording.streams(stepper)`
  as `Explainer` does, or call `model.needs_one_stream(...)`.
- **Files may be split, and tensors stacked.** `GGUFFile` opens all parts, and shows two weights that a
  file keeps in one tensor (`attn_qkv_gate`, for example) as two. `GGUFFile.stacked` names them.
  `export_model` puts both back into one tensor and writes a single file, whatever the original was.
- `tests/test_shell.py` drives the real window in a separate process, with real mouse and key
  events.
- `QTest.qWait` keeps Python's lock, so the worker barely moves. When a test waits for a long
  job, use a `QEventLoop`, as `drawn()` in that file does.
- CI (`.github/workflows/ci.yml`) runs ruff and the tests on every pull request and on pushes to
  `main`.

## 12. Known gaps

- **Mixture-of-experts models** cannot be merged, compared in Common ground, or used with concepts and circuits.
  Models with linear attention cannot be averaged, or used with concepts and circuits.
  Kinds whose router works differently, and models where only some layers have experts, are refused.
- **Parts of the original design were never built.** The table at the top of
  [PART-II-EDIT-LAYER.md](../PART-II-EDIT-LAYER.md) lists them for the edit layer.

## 13. Words used here

| Word | Meaning |
|---|---|
| token | a piece of text, often a word, with a number |
| residual stream | the vector carried from layer to layer; every layer adds to it |
| channel | one number of that vector (1,024 in Qwen3-0.6B) |
| neuron | one value in a layer's feed-forward part, after the activation function |
| head | one of a layer's attention units; it decides which earlier tokens to read |
| logits | the scores of every possible next token |
| quantization | storing weights in fewer bits, in blocks that must be decoded together |
| GGUF | the model file format used by llama.cpp |
| surgery | a change to whole weight matrices, made in the Tensor Surgeon |
| abliteration | removing a behavior by removing its direction from the weights |
| tamp | to weaken or silence part of the model during a run |
