# TensorTrace — Technical Architecture

**Version:** 0.2
**Status:** Specification / Design Document — Part I, section 4, plus Appendix A

> This document is part of the TensorTrace specification. The core visualizer is in [README.md](README.md); the edit layer is in [PART-II-EDIT-LAYER.md](PART-II-EDIT-LAYER.md).

## Table of Contents

4. [Technical Architecture](#4-technical-architecture)
- Appendix A.1 [Proposed Python Module Layout](#a1-proposed-python-module-layout)
- Appendix A.2 [Shared Types](#a2-shared-types)
- Appendix A.3 [Patch Table](#a3-patch-table)
- Appendix A.4 [Execution Stepper](#a4-execution-stepper)

---

## 4. Technical Architecture

| Component | Responsibility | Library / Approach |
|---|---|---|
| **GGUF reader** | Parse file header, metadata, tensor index, and raw tensor bytes | `gguf` (gguf-py) or `tensmath` for block-level dequantization |
| **Dequantizer** | Convert quantized blocks to float32 on demand | `tensmath` (Q4_K, Q5_K, Q6_K, Q8_0, IQ formats) + custom fallbacks for legacy quants |
| **Execution stepper** | Yield after each primitive operation; maintain residual-stream state | Python generator / coroutine, with per-operation hooks |
| **Tensor abstraction** | Uniform interface for quantized and full-precision tensors; lazy dequantization | NumPy arrays with a `dequantize(slice)` method |
| **3D scene** | Render spheres, arcs, labels; handle picking | PyVista (VTK backend) |
| **Inspector** | Display tensor metadata, values, block bytes | Qt / Tkinter panel (or browser-based panel via PyVista's trame backend) |
| **Breakpoint manager** | Evaluate user-defined breakpoints against execution state | Condition evaluator over layer index, tensor name, token position, activation value |
| **Patch table** | Store and apply edit overrides at the point of read | Sparse `(tensor, index) -> EditRecord` map consulted by the stepper |

The architecture separates **execution** from **visualization** through a message queue. The stepper produces `StepEvent` objects (layer, operation, tensor name, slice values, attention weights), and the visualizer consumes them at its own pace. This is what makes the tool intentionally slow: the stepper can be paused after any event, and the visualizer does not begin rendering the next step until the user advances. The separation also means the execution engine can be reused without the 3D frontend — for example, for scripted logging or automated analysis.

For models with Mixture-of-Experts layers (such as Qwen MoE variants), the stepper surfaces the router logits and the selected expert indices as part of the step event, so the user can see which experts were activated for each token. Qwen4-class models, for example, may have 40 layers with 256 experts and 8 routed experts per token; TensorTrace exposes the routing decision as a first-class visual event rather than hiding it inside a fused MoE kernel.

The edit layer is an **overlay on this machinery, not a modification of it**. The patch table sits between the dequantizer and the operation that consumes the value (Part II §10.1): dequantization proceeds exactly as it would in a read-only session, and only then is an override substituted. Because the override happens at a single choke point — the stepper's tensor read — the semantics are uniform for quantized and full-precision tensors, and the GGUF file itself is never written to.

---

## Appendix A — Proposed Python Module Layout and Class Signatures

The module layout and signatures below are a **proposal** for the implementation, not a fixed API. They exist so that the architecture in section 4, the patch-table semantics in Part II §10, and the stepper's override-after-dequantize contract have a concrete shape to build against. Names, signatures, and module boundaries may change during implementation.

### A.1 Proposed Python Module Layout

```text
tensortrace/
├── __init__.py
├── cli.py                     # tensortrace load / step / edit / export commands
├── gguf/
│   ├── reader.py              # GGUF v3 header, metadata, tensor index parsing
│   ├── dequant.py             # block-aware decoders: Q4_K, Q5_K, Q6_K, Q8_0, IQ, ...
│   └── tensors.py             # QuantizedTensor / FPTensor with lazy dequantize(slice)
├── exec/
│   ├── model.py               # architecture recognition: Qwen, Llama, MoE, hybrid layers
│   ├── stepper.py             # ExecutionStepper — coroutine that yields StepEvent
│   ├── events.py              # StepEvent, OpType, ExecPoint
│   ├── ops.py                 # primitive ops: matmul, attention, rmsnorm, softmax, ...
│   ├── breakpoints.py         # BreakpointManager: layer / tensor / token / condition
│   ├── checkpoint.py          # Checkpoint snapshots for replay (Part II §13)
│   └── branch.py              # Branch: checkpoint + patch table + rules, replayable
├── edits/
│   ├── patch_table.py         # PatchTable — sparse (tensor, index) -> EditRecord map
│   ├── records.py             # EditRecord, EditOp, EditScope, Lifetime
│   ├── lifetime.py            # STEP / TOKEN / SESSION expiry policy (Part II §10.2)
│   ├── apply.py               # set / zero / scale / add / clamp application to a slice
│   ├── bake.py                # "bake into block" re-quantization (Part II §10.1)
│   ├── ledger.py              # edit ledger, undo/redo, revert-all (Part II §12)
│   ├── chain.py               # chain tray: ordered links, scope-dispatched lifetimes (§13)
│   ├── rules.py               # conditional tamp rules with side-effect edits (§14)
│   ├── script.py              # YAML/JSON edit-script import/export (Part II §15)
│   └── patch_export.py        # GGUF-compatible sidecar patch writer (Part II §15)
├── scene/
│   ├── scene_graph.py         # spheres, arcs, layer planes
│   ├── render.py              # PyVista rendering and camera
│   ├── picking.py             # pickable objects -> selection events
│   └── diff.py                # diff view and branch comparison overlay (Part II §13)
├── ui/
│   ├── shell.py               # Qt shell: QMainWindow, docks, worker-thread executor
│   ├── inspector.py           # inspector panel (values, quant metadata, raw bytes)
│   ├── ledger_view.py         # edit ledger dock
│   └── scope_selector.py      # edit-lifetime selector in the toolbar
├── analysis/
│   ├── probe.py               # residual probing + difference-in-means directions (§13)
│   ├── ablation.py            # ablation rule: subtract behavior direction (§13)
│   └── intervention_log.py    # machine-readable intervention logs (Part II §15)
└── util/
    ├── finite.py              # NaN/Inf detection and divergence checks (Part II §16)
    └── log.py
```

The layering rule is: `exec` depends on `gguf` and `edits`; `edits` never depends on `exec` or `scene`; `scene` and `ui` depend on everything below them but never the reverse. The patch table is a plain data structure with no rendering or execution dependencies, which is what keeps it trivially serializable to the edit ledger, the edit script, and the sidecar patch file.

### A.2 Shared Types

```python
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
from typing import Iterator

import numpy as np
from numpy.typing import NDArray


class OpType(Enum):
    """Primitive operations between which the stepper can yield."""
    EMBED_LOOKUP = auto()
    ATTN_QKV_PROJ = auto()
    ATTN_SCORES = auto()
    ATTN_SOFTMAX = auto()
    ATTN_VALUE_AGG = auto()
    ATTN_OUT_PROJ = auto()
    FFN_GATE = auto()
    FFN_UP = auto()
    FFN_DOWN = auto()
    ACTIVATION = auto()
    RESIDUAL_ADD = auto()
    LAYERNORM = auto()
    ROUTER = auto()
    LOGITS = auto()


@dataclass(frozen=True)
class ExecPoint:
    """An address in the execution stream; also the 'where' of an edit record."""
    layer: int
    op: OpType
    token_pos: int
    branch_id: str = "main"


class EditScope(Enum):
    WEIGHT = auto()
    ACTIVATION = auto()
    STRUCTURAL = auto()


class Lifetime(Enum):
    STEP = auto()
    TOKEN = auto()
    SESSION = auto()


class EditOp(Enum):
    SET = auto()
    ZERO = auto()
    SCALE = auto()
    ADD = auto()
    CLAMP = auto()
    MASK = auto()
    FREEZE = auto()


@dataclass(frozen=True)
class EditRecord:
    """One entry in the patch table; corresponds to §10 of Part II."""
    tensor: str
    index: tuple[int | slice, ...]          # element or slice coordinates
    op: EditOp
    value: float | tuple[float, ...]        # operand: factor, bound, delta, ...
    scope: EditScope
    lifetime: Lifetime
    label: str                              # user-facing name, e.g. "disable neuron 1342"
    created_at: ExecPoint
    original_value: float | None = None     # dequantized value before the edit
    original_block: bytes | None = None     # retained for exact "bake" revert (Part II §16)
```

`index` uses `int` entries for single-element edits and `slice` entries for row / column / channel-range edits. A whole-tensor edit is represented as a single record whose `index` is all-slices (`(slice(None), ...)`), so the patch table never needs to materialize one record per element.

### A.3 Patch Table

```python
class PatchTable:
    """Sparse (tensor, index) -> EditRecord map.

    The executor consults the patch table at the point of read — after
    dequantization, before the multiply-accumulate or other consuming
    operation (Part II §10.1). Lookup supports exact element hits and slice
    coverage, so one record can govern an entire slice, and a slice query
    (e.g. a matmul reading a whole weight row) finds every record whose
    index overlaps the requested range.
    """

    def __init__(self) -> None: ...

    def put(self, record: EditRecord) -> None: ...
        """Insert (or replace) an edit. The edit ledger is the caller's job."""

    def get(self, tensor: str, index: tuple[int, ...]) -> EditRecord | None: ...
        """Exact element hit, or None."""

    def find(self, tensor: str, index: tuple[int, ...]) -> EditRecord | None: ...
        """Most specific hit: exact element first, then smallest covering slice."""

    def overlaps(self, tensor: str, index: tuple[int | slice, ...]) -> list[EditRecord]: ...
        """All records whose index overlaps the requested slice (for dense reads)."""

    def covers(self, tensor: str, index: tuple[int | slice, ...]) -> bool: ...
        """True if at least one record overlaps the requested slice."""

    def remove(self, tensor: str, index: tuple[int, ...]) -> EditRecord | None: ...
        """Remove the most specific record at the address; return it for undo."""

    def active(self, point: ExecPoint) -> Iterator[EditRecord]: ...
        """Records still in effect at the given execution point (for the ledger)."""

    def expire(self, point: ExecPoint) -> None: ...
        """Drop STEP-scoped edits once execution moves past their producing
        operation, and TOKEN-scoped edits at token advance (Part II §10.2)."""

    def revert_all(self) -> None: ...
        """Restore the pristine model state in one action (Part II §12)."""

    def apply(self,
              tensor: str,
              values: NDArray[np.float32],
              index: tuple[slice, ...]) -> NDArray[np.float32]: ...
        """Return `values` with every covering edit substituted.

        This is the override-after-dequantize step. SET/ZERO replace the
        dequantized value exactly; SCALE/ADD/CLAMP derive the override from
        the dequantized value; MASK and FREEZE are consumed by the executor
        at the attention-mask and write paths respectively, not here.
        Quantized block bytes are never modified by this method.
        """

    def is_clean(self) -> bool: ...
    def __len__(self) -> int: ...
```

**Contract.** `PatchTable.apply` is pure: it takes a dequantized slice and returns the slice the consuming operation should see. It never writes to tensors, and it never touches the GGUF file. The executor calls it inside its single tensor-read choke point (`ExecutionStepper.read`), which is what makes edits exact for quantized tensors and uniform across the whole tool.

### A.4 Execution Stepper

```python
@dataclass
class StepEvent:
    """What the stepper emits after each primitive operation."""
    point: ExecPoint
    tensor: str
    values: NDArray[np.float32] | None = None         # slice produced or consumed
    attention_weights: NDArray[np.float32] | None = None
    router_logits: NDArray[np.float32] | None = None
    selected_experts: tuple[int, ...] = ()


class ExecutionStepper:
    """Coroutine-based executor: yields after every primitive operation.

    The stepper is deliberately single-threaded and yields per operation; the
    visualizer pulls StepEvents at the user's pace (README §2.2). Every tensor
    read funnels through read(), which is where the patch table is consulted.
    """

    def __init__(self,
                 model: LoadedModel,               # gguf reader + dequantizer
                 patch_table: PatchTable,
                 breakpoints: BreakpointManager,
                 rng: np.random.Generator | None = None) -> None: ...

    def run(self, prompt: str) -> Iterator[StepEvent]: ...
        """Tokenize and drive a full forward pass, yielding per operation."""

    def step_over(self) -> StepEvent: ...
        """Execute one primitive operation and return its event."""

    def step_into(self) -> Iterator[StepEvent]: ...
        """Decompose a fused operation (e.g. a quantized matmul) into
        block-level or element-level sub-events."""

    def step_out(self, target_layer: int) -> StepEvent: ...
        """Skip the rest of the current layer; return the first event of
        the target layer."""

    def continue_until(self, breakpoint: Breakpoint) -> StepEvent: ...
        """Run until a breakpoint on layer, tensor pattern, token position,
        or numeric condition matches; return the event at which it fired."""

    def read(self, tensor: str,
             index: tuple[int | slice, ...]) -> NDArray[np.float32]: ...
        """The single read choke point.

        Dequantizes the requested slice (no-op for full-precision tensors),
        then returns patch_table.apply(tensor, dequantized, index). Every op
        in exec/ops.py must obtain its inputs through this method so that
        edits are exact and uniform (Part II §10.1).
        """

    def snapshot(self) -> Checkpoint: ...
        """Capture execution state at the current point for replay."""

    def replay(self, checkpoint: Checkpoint) -> Iterator[StepEvent]: ...
        """Re-run from a checkpoint instead of the start of the prompt
        (Part II §12)."""


@dataclass
class Checkpoint:
    """Execution state sufficient to replay from a breakpoint (Part II §12)."""
    point: ExecPoint
    residual_stream: dict[str, NDArray[np.float32]]
    kv_cache: object                       # per-layer K/V state
    token_pos: int
    rng_state: object | None = None        # present only if sampling is enabled
```

**Contract.** `read()` is the only path by which an operation obtains tensor values. Dequantization happens first, unchanged; the patch table is consulted second. This single choke point is what gives the tool its guarantees from Part II §16: edits are exact (a `SET 0.0` is exactly 0.0, never the nearest Q4_K value), reversible (the original value and block bytes live in the ledger), and read-only with respect to the GGUF file.
