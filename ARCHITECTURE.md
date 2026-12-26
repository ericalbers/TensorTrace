# TensorTrace — Technical Architecture

**Version:** 0.2. Describes the code as it is.

> New to the code? Start with [docs/ONBOARDING.md](docs/ONBOARDING.md), which has the diagrams.
> This document is the reference for the rules that the rest of the code relies on. The design
> of the edit layer is in [PART-II-EDIT-LAYER.md](PART-II-EDIT-LAYER.md).

## Table of Contents

4. [Technical Architecture](#4-technical-architecture)
- Appendix A.1 [Module Layout](#a1-module-layout)
- Appendix A.2 [Shared Types](#a2-shared-types)
- Appendix A.3 [Patch Table](#a3-patch-table)
- Appendix A.4 [Execution Stepper](#a4-execution-stepper)
- Appendix A.5 [Threads](#a5-threads)

(The numbering continues from [README.md](README.md).)

---

## 4. Technical Architecture

| Component | Responsibility | Built with |
|---|---|---|
| **GGUF reader** | header, metadata, tensor index, raw bytes; read-only | own code |
| **Dequantizer** | decode only the blocks that are needed | NumPy; checked against llama.cpp and gguf-py |
| **Execution stepper** | run the model, one operation per event | Python generator |
| **Batch runner** | run many prompts fast, without events | NumPy |
| **Patch table** | hold edits and apply them where values are read or written | plain data and a lock |
| **Recording** | keep a run's events, save them, rebuild any moment | NumPy `.npz` |
| **Scene graph** | turn events into spheres, arcs and lines | NumPy, no graphics |
| **Renderer** | draw the scene graph; camera and picking | PyVista (VTK) |
| **Shell** | window, tabs, worker thread | Qt (PySide6, pyvistaqt) |

**Execution is separate from display.** The stepper produces `StepEvent` objects and knows
nothing about who reads them. The window, the command line, the recordings and the analysis
code all read the same events.

**Edits are an overlay.** They are applied after a weight is decoded, or when an activation is
written. The model file is never written to. Saving an edited model creates a new file, and
`gguf/export.py` refuses to overwrite the original,
and always writes one file, also for a model that is split into several.

---

## Appendix A — Code Reference

### A.1 Module Layout

```text
tensortrace/
├── cli.py                  # all commands
├── tools/                  # the JSON commands for scripts and agents
│   ├── __init__.py         # COMMANDS: every command, and carrying one out
│   ├── base.py             # Session (the open model); reading and checking input
│   ├── sampling.py         # answers drawn at random
│   ├── ask.py              # ask, contrast, swap, steer
│   ├── explain.py          # explain, survey, look
│   ├── evaluate.py         # eval, search, sweep, log
│   ├── concepts.py         # concepts, circuit
│   ├── patch.py            # patch
│   └── merge.py            # align, merge
├── serve.py                # the same tools over MCP
├── gguf/
│   ├── reader.py           # GGUFFile: header, metadata, tensor index
│   ├── dequant.py          # block decoders
│   ├── tensors.py          # Tensor: decode a slice
│   └── export.py           # write an edited model to a new file
├── exec/
│   ├── model.py            # ModelDesc: a model's sizes, settings and layers
│   ├── roles.py            # which tensor plays which role
│   ├── arch/               # what sets each family of models apart
│   │   ├── draft.py        # the settings a family can change
│   │   ├── gemma.py        # Gemma 1, 2 and 3
│   │   ├── granite.py      # Granite 3 and Granite MoE
│   │   ├── mistral3.py     # Ministral 3
│   │   ├── phi3.py         # Phi-3 and Phi-4
│   │   ├── qwen35.py       # Qwen3.5 and Qwen3.5 MoE
│   │   └── qwen4.py        # Qwen 4 MoE
│   ├── rotation.py         # how a file stretches positions for long texts
│   ├── describe.py         # a model as text
│   ├── stepper.py          # ExecutionStepper
│   ├── ops.py              # the math
│   ├── events.py           # StepEvent, OpType, ExecPoint
│   ├── breakpoints.py      # Breakpoint, BreakpointManager
│   ├── checkpoint.py       # state after a finished token
│   ├── branch.py           # checkpoint + edits + rules, replayable
│   ├── weights.py          # keeps decoded weights between tokens
│   ├── experts.py          # mixture-of-experts layers as one wide layer
│   ├── attention.py        # ordinary attention, shared by the stepper and BatchRunner
│   ├── linear.py           # linear attention, as weights on earlier tokens
│   ├── streams.py          # Qwen 4: parallel streams, sequence table, attention filter
│   ├── support.py          # what a file is, and which designs can be run
│   ├── batch.py            # BatchRunner: many prompts at once
│   ├── sampling.py         # Sampler: draws the next token
│   ├── vocabulary.py       # one model's predictions in another's tokens
│   ├── child.py            # Blend and Stitch: two models that write together
│   ├── recording.py        # Recording, .ttrec files
│   ├── flow.py             # the largest contributions, for flow lines
│   ├── trace.py            # what feeds one object and what it feeds
│   ├── replay.py           # Qwen 4's streams, rebuilt from a recording
│   ├── explain.py          # prediction chains
│   ├── lens.py             # reading a hidden state as words
│   ├── tokenizer.py        # llama.cpp tokenizer, character fallback
│   └── chat.py             # chat templates
├── edits/
│   ├── records.py          # EditRecord, EditOp, EditScope, Lifetime
│   ├── patch_table.py      # PatchTable
│   ├── apply.py            # what each operation does to an array
│   ├── lifetime.py         # when edits expire
│   ├── ledger.py           # undo and redo
│   ├── surgery.py          # edits to whole matrices
│   ├── recipe.py           # patch files: a list of surgeries for one model
│   ├── chain.py, rules.py  # uniform edits to a selection; conditional edits
│   ├── bake.py             # re-quantize a block in memory
│   ├── check.py            # refuse edits that could not take effect
│   └── script.py, patch_export.py   # saving edits
├── scene/
│   ├── scene_graph.py      # positions, colors, arcs; no graphics
│   ├── render.py           # PyVista drawing, camera, fly controls
│   ├── picking.py          # clicks and drags
│   ├── hud.py              # text over the scene
│   └── diff.py             # comparing two branches
├── analysis/
│   ├── compare.py          # RecordingDiff
│   ├── surgeon.py          # Tensor Surgeon: study, find writers, try out
│   ├── patching.py         # activation patching: copy activity between two prompts
│   ├── search.py           # looks for the best direction edit
│   ├── steering.py         # push the stream along a direction
│   ├── concepts.py         # published transcoder sets: active concepts, changing them
│   ├── circuit.py          # how words lead to an answer through concepts
│   ├── concept_edits.py    # concepts that separate prompts, and changing them in the weights
│   ├── evaluate.py         # scoring a patch on test prompts
│   ├── attempts.py         # the log of scored patches
│   ├── words.py, latent.py # word vectors and projections
│   ├── trails.py           # what each head and neuron added to the path of a token or a typed word
│   ├── parts.py            # one head or neuron: what is known of it, and a run without it
│   ├── activity.py         # which neurons and heads write a word's vector
│   ├── common_ground.py    # two models: which layers correspond, and a map between them
│   ├── merge.py            # fits a child of two models and compares it with both
│   ├── average.py          # one set of weights from two fine-tunes of a model
│   ├── roles.py            # what every layer, head and neuron mostly does
│   ├── probe.py, ablation.py        # the probe and ablate commands
│   └── intervention_log.py
├── ui/
│   ├── shell.py            # main window: layout, stepping, camera, selection
│   ├── controller.py       # ExecutionController: runs the model on the worker thread
│   ├── playback.py         # recordings: timeline, replay, save, open, compare
│   ├── edit_tools.py       # breakpoints, edit chains, rules, Replay & diff
│   ├── views.py            # Vectors, Words by layer, Attention
│   ├── garbage.py          # garbage collection on the window's thread only
│   ├── model_picker.py     # the Model drop-down, and asking for a model
│   ├── latent_space.py, layer_roles.py, common_ground.py, surgeon.py, patching.py, steering.py, concepts.py, circuit.py  # the tabs with their own data
│   ├── surgeon_search.py   # the Surgeon's search dialog and job
│   ├── word_light.py       # lighting up a word in the scene
│   ├── dossier.py          # the Dossier panel
│   ├── flow_panels.py      # operation bar and next-token predictions
│   ├── recordings.py       # widgets: timeline, recordings and prediction chain
│   ├── inspector.py        # the Inspector and edit bar
│   └── token_strip.py, scope_selector.py, ledger_view.py (empty)
└── util/finite.py          # NaN and divergence checks
```

**Layering.** `gguf` depends on nothing here. `edits` does not import `exec` when loaded
(`script.py` does so inside a function). `exec`, `edits`, `gguf` and `analysis` never import
Qt or PyVista. Nothing imports `ui` except `cli.py`.

### A.2 Shared Types

Defined in `exec/events.py` and `edits/records.py`; the class diagrams are in the
[onboarding guide](docs/ONBOARDING.md#7-the-data-structures).

- **`ExecPoint(layer, op, token_pos, branch_id)`** is an address in the run. `layer` is -1 for
  the embedding and `n_layers` for the final norm and logits.
- **`StepEvent`** is an `ExecPoint` with the tensor name and the values computed there.
- **`EditRecord`** says what to change (`tensor`, `index`), how (`op`, `value`) and for how long
  (`lifetime`). `index` holds ints and slices. Records are immutable.
- **`EditScope.STRUCTURAL`** exists but nothing uses it yet.

Recordings and edit scripts store the *names* of `OpType` and `EditOp` members, so renaming one
breaks saved files.

### A.3 Patch Table

`PatchTable` maps `(tensor, index)` to `EditRecord`, and holds the list of surgeries.

- `apply(tensor, values, index)` is called for weights that were just decoded. It returns the
  values to use.
- `put(record)` raises `ValueError` for an edit that could not take effect: an unknown tensor or
  stream, an index outside it, a value of the wrong shape. The stepper tells the table what the
  model has (`bind`), so names and sizes are checked from then on, and once for earlier edits.
- `apply_write(tensor, values, layer)` is called for activations.
- `mask_attention(layer, scores)` hides tokens from heads, before the softmax.
- A record replaces an earlier one with the same tensor and index. Records that merely overlap
  both apply, in the order they were added.
- Surgeries apply before records, in order, and add up.
- `expire(point)` removes records whose lifetime is over. `revert_all()` removes every
  record and surgery.
- Every method that changes the table takes a lock, because the window edits it while the
  worker reads it.

**Contract.** An edit is exact: setting a Q4_K weight to 0.0 gives 0.0, not the nearest value
the format can store. The exception is a *baked* edit, which re-quantizes the block on purpose; the block then
replaces the edit. Edits baked into the same block are baked together.

### A.4 Execution Stepper

```python
stepper = ExecutionStepper(gguf, tokenizer, patch_table=None, rule_engine=None,
                           weights=None, ...)

stepper.run(prompt, max_new_tokens=0)    # iterate over all events, or:
stepper.start(prompt, max_new_tokens=0)
stepper.step_over()                      # the next event, or None at the end
stepper.step_into()                      # the next event, and its row chunks
stepper.step_out()                       # first event of the next layer
stepper.continue_until(breakpoint)
stepper.snapshot()                       # -> Checkpoint
stepper.replay(checkpoint, max_new_tokens=1)
stepper.read(tensor, index)              # weights, with edits applied
```

**Contract.**

- Every weight an operation uses comes from `read()`: decode first, then edits.
- With `weights=WeightCache(gguf)`, decoded weights are kept for the next token, before edits and
  read-only. The window and the stepping commands do this. Steppers can share one cache.
- Every activation that can be edited goes through `write()`, or `_attend()` for attention.
- Before an event is handed out, its values are checked. NaN or infinity raises
  `NonFiniteValuesError`.
- After an event, expired edits are removed and rules may add new ones, so a rule affects the
  *next* operation.
- A checkpoint holds finished tokens only.
- Generation takes the likeliest token unless `stepper.sampler` is set, so a run with the same edits
  gives the same result. A `Sampler` with the same seed gives the same draws.

`BatchRunner` computes the same results without events. It honors surgeries and weight edits but
not edits to activations.

### A.5 Threads

The shell has two threads. `ExecutionController` lives on the worker and is the only one that
advances the stepper. The window sends it commands and receives results through Qt signals;
every advancing command ends with one `idle` signal. Stop and pause requests are
`threading.Event`s, because the worker reads no signals while it computes.

Long work, such as *Replay & diff* or the measurements of a tab, runs on the worker as a job
(`run_job`), one at a time.
