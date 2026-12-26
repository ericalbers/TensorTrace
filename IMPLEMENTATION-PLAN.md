# TensorTrace — Implementation Plan

**Version:** 0.1
**Status:** Historical. All phases are done, and this plan is no longer updated.
**Related docs:** [README.md](README.md) · [ARCHITECTURE.md](ARCHITECTURE.md) · [PART-II-EDIT-LAYER.md](PART-II-EDIT-LAYER.md)

> Some choices below were changed while building. For the code as it is, see
> [ARCHITECTURE.md](ARCHITECTURE.md) and [docs/ONBOARDING.md](docs/ONBOARDING.md).

---

## 1. What We Are Building

**TensorTrace** is a deliberately slow, Python-based, single-step debugger for transformer LLMs distributed as GGUF files. A token's forward pass is decomposed into primitive operations; every operation becomes a `StepEvent` that a 3D scene (PyVista spheres and attention arcs) renders before the next operation proceeds. The user steps through layers the way a developer steps through code, inspects any weight or activation by clicking it, and — in the edit layer — modifies values at a breakpoint and watches the change propagate.

Two releases, mapped directly to the spec:

- **v0.1 — the visualizer** (spec Part I, sections 1–8): load, step, inspect, breakpoint. Read-only.
- **v0.2 — the edit layer** (spec Part II, sections 9–17): patch table, edit workflow, ledger/undo/branching, chain tamping, export, safety.

**Non-goals for v0.1/v0.2:** throughput, production inference, training, autograd, safetensors/PyTorch checkpoint loading (spec §8). The execution engine must work headless; the 3D UI is one consumer of its event stream.

---

## 2. Design Outline

### 2.1 Runtime Architecture

```text
                 ┌───────────────────────────── UI layer ─────────────────────────────┐
                 │  trame shell (recommended) or Qt: 3D viewport, inspector, ledger,  │
                 │  token strip, step controls, breakpoint panel, scope selector      │
                 └───────────────▲───────────────────────────────────┬────────────────┘
                                 │ StepEvents (render queue)         │ commands (queue)
                 ┌───────────────┴───────────────────────────────────▼────────────────┐
                 │                    Execution layer (worker thread)                 │
                 │  ExecutionStepper (generator) ── yields StepEvent ── BreakpointMgr │
                 │        │ read(tensor, index)   ← single choke point                │
                 │        ▼                                                           │
                 │  PatchTable.apply(dequantized_slice) ── EditRecord / Lifetime      │
                 │        ▲                                                           │
                 │  Dequantizer (block-aware, on-demand, float32)                     │
                 └────────┼───────────────────────────────────────────────────────────┘
                          │ read-only mmap
                 ┌────────▼────────┐
                 │  GGUF v3 file   │   (never written to)
                 └─────────────────┘
```

The stepper is a **generator** pulled by a worker thread; the UI sends commands (step over/into/out, continue, edit) through one queue and receives `StepEvent`s through another. Because the stepper yields after every primitive operation, "intentionally slow" falls out of the design for free.

### 2.2 Technology Choices

| Area | Choice | Why | Alternative |
|---|---|---|---|
| Language / runtime | Python 3.12, NumPy (float32 compute) | Matches spec; readability over speed | — |
| GGUF parsing | `gguf` (gguf-py) for header/metadata; custom lazy tensor reader | Battle-tested parser; we own lazy slice I/O | Hand-rolled parser |
| Dequantization | In-house `gguf/dequant.py`, pure NumPy per block | Step-by-step decode at slice granularity is the core capability | Using `gguf.quants` directly |
| Tokenizer | `llama-cpp-python` low-level tokenize API (v1) | Byte-exact parity with the ecosystem; never runs the model | Native GGUF tokenizer parser (later) |
| 3D rendering | PyVista (VTK): one `PolyData` per layer, in-place scalar updates | Tens of thousands of spheres, point picking, arcs | vispy, three.js |
| UI shell | trame (browser UI on PyVista) recommended; Qt fallback | Inspector/ledger widgets beside the viewport; spec lists trame as an option | PySide6, Tkinter |
| Threading | Executor worker + two queues; generator pull model | Stepper must pause after every op; UI sets the pace | asyncio |
| Testing | pytest; oracles = gguf-py + llama.cpp | Numeric parity is the project's biggest risk | — |

### 2.3 Invariants (Carried from the Spec)

1. **Single read choke point.** Every operation obtains tensor values through `ExecutionStepper.read()`, which dequantizes and then applies the patch table. No other path exists — this is what makes edits exact for quantized tensors (Part II §10.1).
2. **All math in float32.** Rendered values are the computed values; no hidden fp16/bf16 arithmetic.
3. **GGUF is opened read-only.** mmap only; zero write paths (Part II §16).
4. **Edits are overlay records.** Quantized block bytes are never modified except by explicit "bake into block" mode.
5. **The stepper yields after every primitive op.** The UI, not the executor, sets the pace.
6. **`ExecPoint` (layer, op, token_pos, branch_id) addresses every event and edit** — it is the tool's equivalent of a program counter.

### 2.4 Module Layout

Full annotated tree and class signatures: [ARCHITECTURE.md Appendix A](ARCHITECTURE.md). Condensed, with the phase that builds each package:

```text
tensortrace/
├── gguf/          # Phase 1–2: reader.py, dequant.py, tensors.py
├── exec/          # Phase 3–5, 9: model.py, stepper.py, events.py, ops.py,
│                  #             breakpoints.py, checkpoint.py
├── edits/         # Phase 8–10: patch_table.py, records.py, lifetime.py,
│                  #             apply.py, bake.py, ledger.py, script.py,
│                  #             patch_export.py
├── scene/         # Phase 6, 8: scene_graph.py, render.py, picking.py, diff.py
├── ui/            # Phase 7: inspector.py, ledger_view.py, scope_selector.py
├── analysis/      # Phase 10: intervention_log.py
└── util/          # Phase 0, 10: finite.py, log.py
```

Dependency rule: `exec` depends on `gguf` and `edits`; `edits` depends on nothing below it; `scene`/`ui` depend on everything below them and never the reverse.

---

## 3. Phases at a Glance

| Phase | Name | Deliverable | Exit criterion |
|---|---|---|---|
| 0 | Scaffolding | Package, deps, test harness | `pytest` green on smoke tests |
| 1 | GGUF reader | Lazy tensor index + metadata | `tensortrace inspect` prints a full index |
| 2 | Dequantizers | Block decoders for every spec format | Parity vs gguf-py oracle, max err < 1e-6 |
| 3 | Model description | Arch recipes (Llama, Qwen, MoE) | `tensortrace describe` resolves every tensor role |
| 4 | Stepper (headless) | `StepEvent` stream for a forward pass | Coherent greedy text on a tiny model |
| 5 | Parity + breakpoints | Logits match llama.cpp | Parity gate green; breakpoints pause correctly |
| 6 | 3D scene | Spheres, arcs, picking | Interactive load + step on a 0.5B model |
| 7 | Inspector + shell | Full Part I UI | **v0.1 demo** end-to-end |
| 8 | Edit layer core | Patch table, ledger, inspector edits | Exact zero override on a Q4_K weight verified |
| 9 | Advanced editing | Checkpoints, branches, tamping, rules | Part II §11–14 workflows run |
| 10 | Export + safety | Scripts, sidecar patch, logs, guards | **v0.2 demo** end-to-end |

---

## 4. Phase Details

### Phase 0 — Scaffolding

**Goal:** a runnable, testable package skeleton before any model code.

> **Status (2026-12-22): done** — setuptools `src/tensortrace` layout, optional-dependency extras, full module skeleton, CLI shell, synthetic fixture writer. CI and real test-model downloads remain.

- [x] `pyproject.toml` (uv or hatchling), `src/tensortrace` layout, Python 3.12
- [x] Pinned deps: `numpy`, `gguf`, `llama-cpp-python`, `pyvista`, `trame` (optional), `pyyaml`, `pytest`, `ruff`
- [x] Empty module skeletons exactly matching ARCHITECTURE.md Appendix A.1
- [x] `tensortrace --version` / `--help` CLI shell (argparse or typer)
- [ ] CI (GitHub Actions) running `pytest` + `ruff` on push — optional but cheap now
- [x] Test model kit: download tiny real models (Qwen2.5-0.5B-Instruct Q4_K_M, Llama-3.2-1B Q4_K_M) + a script that writes a **synthetic tiny GGUF** (1 layer, 128 dims) with gguf-py's writer for fast CI fixtures

**Exit:** `pytest` green; CLI skeleton runs; both real test models and the synthetic fixture available.

### Phase 1 — GGUF Reader

**Goal:** open a GGUF v3 file read-only and expose every tensor lazily.

> **Status (2026-12-22): done** — `GGUFFile` wrapper (gguf-py parser, read-only mmap), `TensorInfo` index, `Tensor` accessor, `tensortrace inspect`. Real-model verification pending the Phase 0 downloads.

- [x] `gguf/reader.py`: parse magic, version, tensor count, KV metadata (use `gguf` package as the parser; keep a thin `GGUFFile` wrapper we own)
- [x] Tensor infos: name, dimensions, ggml type, byte offset; `np.memmap` views for F16/F32/BF16
- [x] `gguf/tensors.py`: `QuantizedTensor` with a `dequantize(index) -> np.float32` method — stubbed to zeros in this phase, filled in Phase 2
- [x] CLI: `tensortrace inspect model.gguf` prints metadata + per-tensor name/shape/type/bytes
- [x] Fixture test: write a synthetic GGUF with gguf-py, read it back, assert index equality

**Exit:** full tensor index printed for both real models; the file is opened with read-only flags only; no code path can write.

### Phase 2 — Dequantizers

**Goal:** decode every format in the README §2.1 table, at slice granularity, with proven parity. This is the project's correctness foundation.

> **Status (2026-12-22): done** — all seven formats decode at parity with the gguf-py oracle (bit-exact in tests). Q8_K has no gguf-py oracle and is verified structurally against the ggml layout. The LRU block cache is deliberately deferred (per-read decode is numpy-vectorized; revisit when profiling says so).

- [x] `gguf/dequant.py`, pure NumPy, vectorized per block:

| Format | Block size (values) | Bytes/block | Layout to decode |
|---|---|---|---|
| Q4_0 | 32 | 18 | f16 scale + 32 nibbles |
| Q8_0 | 32 | 34 | f32 scale + 32 int8 |
| Q4_K | 256 | 144 | d + dmin + 6-bit scales + 4-bit quants |
| Q5_K | 256 | 176 | d + dmin + scales + quants + high bits |
| Q6_K | 256 | 210 | ql + qh + scales + d |
| Q8_K (activations) | 256 | 292 | f32 scale + int8 quants + bsums |
| F16 / F32 / BF16 | — | full precision | direct read (bf16 via `ml_dtypes` or manual bit conversion) |

- [x] Slice-granular decode: only blocks intersecting the requested index are touched
- [ ] Small LRU cache of decoded blocks (weights are re-read every token)
- [x] **Oracle test suite:** random blocks vs `gguf.quants.dequantize`, plus llama.cpp spot checks; max error < 1e-6; exact round-trip cases (zeros, representable values)
- [x] CLI: `tensortrace dequant --check model.gguf` runs the whole parity suite against a file

**Exit:** every listed format decodes at parity; the Q4_K super-block path (the fiddly one) is covered by targeted tests before anything visual depends on it.

### Phase 3 — Model Description

**Goal:** turn tensor names into architecture roles so the stepper and scene know what everything means.

> **Status (2026-12-22): done** — `ModelDesc` resolves llama.cpp- and HF-style tensor names for dense and MoE (qwen `_exps` + llama per-expert) layouts, hybrid hints are collected as deferred, and `tensortrace describe` prints the resolved architecture. Real-model verification pending the Phase 0 downloads.

- [x] `exec/model.py`: `ModelDesc` dataclass — n_layers, n_heads, n_kv_heads, head_dim, vocab, rope theta/base, norm eps, gated vs non-gated FFN, MoE flag (n_experts, top_k), tie-embeddings, residual layout
- [x] Recipe modules for **Llama** and **Qwen** families mapping name patterns → roles: `attn_q/k/v/o`, `ffn_gate/up/down`, `attn_norm`, `ffn_norm`, `output_norm`, `token_embd`, `output`, MoE `router`/expert tensors
- [x] Generic fallback: declaration-order display, unrecognized tensors listed explicitly (spec §5)
- [x] Hybrid layer detection (Qwen3.5/3.8 Gated DeltaNet): recognize and display, execution marked deferred for v0.1/v0.2 (consistent with spec §5 and §17)
- [x] CLI: `tensortrace describe model.gguf` prints the resolved architecture

**Exit:** describe resolves every tensor of both target models to a role; unknowns are explicit, never silent.

### Phase 4 — Execution Stepper (Headless)

**Goal:** the coroutine that turns a prompt into a stream of `StepEvent`s.

> **Status (2026-12-22): done** — the stepper executes dense and MoE-aggregate forward passes token by token, verified against an independent reference implementation in tests (logits match to 1e-4 on synthetic F32 models). `step_out` exists; `continue_until` waits for Phase 5 breakpoints. Real-model parity is the Phase 5 gate.

- [x] `exec/events.py`: `OpType`, `ExecPoint`, `StepEvent` per ARCHITECTURE.md A.2/A.4
- [x] `exec/ops.py`: float32 NumPy primitives — RMSNorm, RoPE (with per-arch interleaving/base), Q/K/V projection, attention scores, causal-masked softmax, value aggregation, output projection, residual add, gated FFN, MoE router + aggregate expert contribution, final norm, logits
- [x] KV cache per layer (numpy arrays) so multi-token sequences replay attention correctly
- [x] `exec/stepper.py`: `run(prompt)` generator yielding one `StepEvent` per primitive op; `step_over` / `step_into` (block- or element-level sub-events for matmuls) / `step_out`
- [x] **Implement `read()` now**, with a passthrough `PatchTable` stub — the choke point must exist from day one so Phase 8 is wiring, not refactoring
- [x] `exec/tokenizer.py`: tokenizer protocol, `CharTokenizer` fallback, lazy `LlamaCppTokenizer` (real models use the latter)
- [x] CLI: `tensortrace step --max-tokens 1` prints the event log

**Exit:** a headless forward pass on the synthetic model produces a coherent event trace; greedy decode on the 0.5B model produces plausible text (sanity, not yet parity).

### Phase 5 — Parity and Breakpoints

**Goal:** prove the math is right before a single sphere is drawn.

> **Status (2026-12-22): done** — verified against the real **Qwen3-0.6B Q4_K_M** GGUF: all 197 quantized tensors dequantize bit-exact vs gguf-py, `tensortrace parity` passes 5/5 prompts vs the llama.cpp f32 oracle under the documented drift gate, and breakpoints pause deterministically. The dequantize-then-f32 executor necessarily drifts from ggml's integer dot products (which quantize activations per block), so the gate is margin-aware: top-1 flips only count when llama.cpp's winner was decisive (see MANUAL.md §5.6). Two Qwen3-specific discoveries were folded in: **head_dim is metadata-driven** (`attention.key_length`, 128 ≠ hidden/heads) and **per-head Q/K RMSNorm** (`attn_q_norm`/`attn_k_norm` before RoPE). Golden traces are covered by the synthetic event-structure tests instead.

- [x] Parity harness: same GGUF + 10 prompts → compare full logits vs `llama_cpp` (f32 compute); tolerance ~1e-3, documented
- [x] Debug in this order (most likely culprits first): embedding tie → norm epsilon → RoPE interleaving/base → GQA head repeat → attention mask → FFN gating → MoE routing
- [x] `exec/breakpoints.py`: `BreakpointManager` evaluating layer / tensor name pattern / token position / numeric condition (e.g., `attention_weight > 0.3`); `continue_until`
- [x] Golden `StepEvent` traces for a fixed prompt committed as regression fixtures

**Exit:** parity suite green (top-1 logit matches on all prompts); breakpoints pause at exactly the right event, deterministically.

### Phase 6 — 3D Scene

**Goal:** the spheres, arcs, and picking from spec §2.3–2.5.

> **Status (2026-12-22): done** — pure-NumPy `SceneGraph` (layer planes with residual/head/FFN rows, token strip, fading attention arcs, per-sphere glyph math, pick lookup) + `SceneRenderer` (one PyVista actor per row, in-place point/RGBA writes, arc actor rebuilt only when dirty, auto-framing camera) + `SpherePicker`. Verified off-screen against the real Qwen3-0.6B: frames show the stacked planes, residual column, token strip, and arcs (`tensortrace render`). Interactive window available via `SceneRenderer(...).show()`; the inspector that consumes `SphereHit` is phase 7.

- [x] `scene/scene_graph.py`: per-layer `PolyData`; sphere color = activation magnitude (diverging colormap), size = L2 norm of slice; attention heads as sub-rows; translucent residual-stream column; token strip
- [x] `scene/render.py`: one actor per layer; **in-place scalar updates** (`point_data[...] = ...`) instead of full rebuilds; rebuild arc geometry only on attention steps; arcs colored by head, width/opacity by weight, fading with age; camera auto-frames the active region
- [x] `scene/picking.py`: `enable_point_picking` → sphere → `(tensor, index)` event routed to the inspector
- [x] Off-screen smoke tests (`pyvista.OFF_SCREEN`): step → assert scalar arrays changed

**Exit (manual):** load the 0.5B model, step a token, watch colors/sizes update, click a sphere, see attention arcs persist and fade.

### Phase 7 — Inspector and Shell UI

**Goal:** the full Part I interaction loop.

- [x] Shell decision: **Qt via pyvistaqt + PySide6** (viewport embeds directly in a QMainWindow with docks; trame remains the browser/remote option)
- [x] Command queue + render queue; executor (`ui/controller.py::ExecutionController`) runs in a worker QThread, UI pulls one event per command
- [x] `ui/inspector.py`: tensor name/shape, quantization badge + block layout, dequantized values (weight-row neighborhood), raw block bytes, residual-stream contribution, head details
- [x] Step controls (over/into/out/continue, F10/F11/Shift+F11/F5), breakpoint panel, token strip; `tensortrace ui MODEL`
- [x] HUD overlay (phase 6.5): state/stats/selection panels with a design system, click-to-inspect wiring

**Exit:** **v0.1 complete.** Demo script: load → enter text → step over/into/out → set a breakpoint → continue → click-to-inspect, entirely per Part I.

### Phase 8 — Edit Layer Core

**Goal:** the overlay machinery from Part II §9–10, exactly as specified.

- [x] `edits/records.py`, `patch_table.py`, `lifetime.py`, `apply.py` per ARCHITECTURE.md A.2/A.3 (no shortcuts on the contracts); thread-safe table shared by UI + executor
- [x] Lifetime expiry: STEP edits die after their producing op; TOKEN edits at token advance; SESSION until reverted (§10.2); expiry runs in `run()` right after each yield
- [x] Wire `read()`: dequantize → `patch_table.apply()` with rank padding + concrete slice mapping. **First test written:** set one Q4_K weight to 0.0 → the matmul input is exactly 0.0, not the nearest representable value (verified on the real Qwen3 Q4_K model too)
- [x] Inspector edit operations (set/zero/scale/clamp/add/mask/freeze) + lifetime scope selector (`ui/scope_selector.py`); FREEZE consumed at the new `write()` choke point (residual stream); MASK registered/displayed, execution deferred to phase 9
- [x] `edits/ledger.py`: undo/redo (Ctrl+Z/Ctrl+Y), revert-all; ledger entries show tensor/index/op/value/scope/lifetime/created_at
- [x] Visual feedback: op-color sphere badges (blue=scale, red=zero, amber=clamp, green=set, purple=mask, cyan=freeze, orange=add), original-value ghost glyphs, layer tint planes, edit count in the HUD
- [x] "Bake into block" stub: badged as lossy/unsupported, original block bytes retained on quantized single-element edits for exact revert (full impl in Phase 10)

**Exit:** exact override verified on a quantized weight (synthetic + real Qwen3); undo restores pristine values; every active edit is visible in the scene.

### Phase 9 — Advanced Editing

**Goal:** the Part II §11–14 workflows.

- [x] `exec/checkpoint.py`: snapshot (residual stream, KV cache, token position) and `replay()` from a checkpoint; `stepper.snapshot()/restore()/resume()/replay()`; deterministic-replay test
- [x] Branching: `exec/branch.py` (checkpoint + patch table + rules); `scene/diff.py` compares clean vs tamped replays (argmax flips, logit L1, per-layer residual Δ) and `SceneGraph.set_diff()` renders the Δ heat overlay
- [x] Chain tamping: Mark tool + chain tray in the shell; `edits/chain.py` dispatches uniformly by scope (weights → SESSION, activations → TOKEN); replay from the pre-chain checkpoint without rebuilding the tray
- [x] Conditional tamp rules: `edits/rules.py` TampRule/RuleEngine with side-effect edits inserted into the patch table as events fire; dynamic apply-time payloads for ablation projections
- [x] **Abliteration workflow**: `analysis/probe.py` (residual collection + difference-in-means directions, CLI `tensortrace probe`) + `analysis/ablation.py` (subtract `strength × (residual·d)d` per layer via the write choke point) + CLI `tensortrace ablate` — verified end-to-end on the real Qwen3-0.6B (clean vs ablated generation differs, diff propagates beyond ablated layers)

**Exit:** a complete tamp-a-chain-and-compare session runs end-to-end on a small model, including the "what changed?" diff view.

### Phase 10 — Export, Safety, and Polish

**Goal:** Part II §15–17, then v0.2.

- [x] `edits/script.py`: YAML/JSON edit-script import/export (tensor/index/op/value/scope/lifetime/label/created_at + original value and block bytes); CLI `tensortrace script apply` replays a script and diffs it
- [x] `edits/patch_export.py`: GGUF-compatible sidecar patch (original value + override + quantization metadata) for llama.cpp-style tools; CLI `tensortrace script sidecar`
- [x] `edits/bake.py`: real in-memory block re-quantization for Q4_0/Q8_0 (lossy, badged; neighbors re-quantize when the block scale moves), original bytes retained, undo restores the pristine block exactly; K-quant bakes report unsupported with a clear note
- [x] `util/finite.py`: NaN/Inf halt (`NonFiniteValuesError` names the offending channels); residual-norm divergence threshold with per-layer events; `tensortrace step` prints warnings and halts on non-finite values
- [x] `analysis/intervention_log.py`: JSON/JSONL trace of breakpoint hits, edits, chain applications, replays, and diffs; the shell writes `tensortrace-interventions.json` on close
- [x] Read-only enforcement: GGUF remains mode="r" everywhere; bake substitutes bytes at read time (no write path exists)
- [x] Performance note documented (baked reads decode the full tensor; dense edits are slower than sparse — the tool remains deliberately slow)

**Exit:** **v0.2 complete.** Demo: disable a weight → watch propagation → export edit script + sidecar patch → reload in a fresh session (`tensortrace script apply`); safety guards fire on demand. Version bumped to 0.2.0.

---

## 5. Testing Strategy

- **Unit tests** per module, pytest, from Phase 0 onward
- **Oracle parity tests (the big one):** dequantizers vs `gguf.quants` (Phase 2) and full logits vs llama.cpp f32 (Phase 5), with documented tolerances
- **Synthetic tiny GGUF fixtures** (1 layer, 128 dims, all quant formats) generated by gguf-py — fast CI, no 400 MB downloads
- **Golden `StepEvent` traces** for a fixed prompt as regression fixtures
- **Patch-table property tests:** random edit sets vs brute-force expected values (covers slice/overlap/expiry logic)
- **Off-screen PyVista smoke tests** for scene updates and diff highlighting
- **Manual QA checklist** per milestone — the spec is explicitly about *seeing* the computation, so some acceptance is human

---

## 6. Risks and Mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| Dequant parity bugs (esp. Q4_K super-blocks) | High — every visual is wrong | Oracle tests per format before any UI work (Phase 2 gate) |
| RoPE/GQA/norm/FFN mismatches → logits diverge | High — hidden wrongness | Parity gate vs llama.cpp before the scene exists (Phase 5 gate) |
| PyVista performance with full redraws | Medium — sluggish UX | Per-layer actors, in-place scalar updates, arc-only rebuilds; LOD when zoomed out |
| MoE scale (40 layers × 256 experts) | Medium — memory/latency | Lazy expert tensor loads; aggregate expert view in v1/v2 (spec §17) |
| Hybrid layers (Gated DeltaNet in Qwen3.5/3.8) | Medium — unknown ops | Detect + display + defer execution; document explicitly (spec §5) |
| Tokenizer drift from ecosystem | Medium — confusing mismatches | llama-cpp tokenizer in v1; native GGUF tokenizer parser later |
| Dense edits slowing every read | Low-medium | Patch-table `overlaps()` fast path; per-read cost documented (spec §17) |
| UI/executor race conditions | Medium — corrupted state | Two queues, single writer per queue, synchronous inspector updates (spec §6) |
| VTK/trame packaging pain across platforms | Medium — setup friction | Pin versions; Qt fallback shell; CI smoke on Linux first |

---

## 7. Milestones and Rough Effort

| Milestone | Phases | Deliverable | Rough effort |
|---|---|---|---|
| **M0 — data path** | 0–2 | File → tensor index → verified dequantization | 3–5 person-days |
| **M1 — headless correctness** | 3–5 | Correct step events + logits parity + breakpoints | 8–12 person-days |
| **M2 — v0.1 visualizer** | 6–7 | The full Part I interactive tool | 6–10 person-days |
| **M3 — v0.2 edit layer** | 8–10 | The full Part II experimental tool | 10–16 person-days |
| **Total** | 0–10 | | ~4–7 weeks solo |

Estimates are rough and exclude rabbit holes. Ordering rationale: the **parity gate (M1) precedes all UI work (M2)** so the scene renders truth; the **read() choke point is built in Phase 4** so the edit layer (M3) is wiring rather than an executor refactor.

---

## 8. Definition of Done

**v0.1 (spec Part I):** loads Qwen2.5-0.5B Q4_K_M and Llama-3.2-1B; step over/into/out/continue; breakpoints on layer/tensor/token/condition; click-to-inspect with raw block bytes; attention trails that persist and fade; token strip; documented, deliberate slowness.

**v0.2 (spec Part II):** exact overrides on quantized tensors (zero is exactly zero); STEP/TOKEN/SESSION lifetimes; ledger with undo/redo/revert-all; checkpoint + replay; tamp workflow with chain tray; branches with comparison/diff views; YAML/JSON edit scripts + GGUF sidecar patch; NaN/Inf halt and divergence warning; the GGUF provably read-only.

---

## Appendix — First Session Checklist

```bash
# Day one, in order:
git clone <repo> && cd TensorTrace
uv sync --dev                          # or pip install -e ".[dev]"
pytest                                 # Phase 0 exit criterion
tensortrace inspect  Qwen2.5-0.5B-Instruct-Q4_K_M.gguf    # Phase 1
tensortrace dequant --check Qwen2.5-0.5B-Instruct-Q4_K_M.gguf   # Phase 2
tensortrace describe Qwen2.5-0.5B-Instruct-Q4_K_M.gguf    # Phase 3
tensortrace step --max-tokens 1                            # Phase 4
tensortrace parity --prompts fixtures/prompts.txt          # Phase 5
tensortrace ui                                             # Phase 6+
```
