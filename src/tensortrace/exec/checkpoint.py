"""Checkpoint and replay (Part II section 13).

A checkpoint captures everything needed to rewind execution: the KV caches,
the residual stream, the logits, and the token position. Replay restores the
state and resumes greedy generation from that point, so a tamped branch can
be compared against its clean counterpart token-for-token.

The functions here operate on the stepper's internal state; the stepper
exposes them as ``snapshot()`` / ``restore()`` / ``resume()`` / ``replay()``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Iterator

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray
    from .events import ExecPoint, StepEvent
    from .stepper import ExecutionStepper

    Float32Array = NDArray[np.float32]


@dataclass
class Checkpoint:
    """Complete executor state at a token boundary (or any step)."""

    kv: dict[int, tuple["Float32Array", "Float32Array"]]
    kv_len: int
    residual: "Float32Array | None"
    logits: "Float32Array | None"
    token_pos: int
    token_ids: list[int] = field(default_factory=list)
    branch_id: str = "main"
    created_at: "ExecPoint | None" = None
    note: str = ""

    def describe(self) -> str:
        at = f" @[{self.created_at.token_pos}:{self.created_at.layer}:{self.created_at.op.name}]" \
            if self.created_at is not None else ""
        return f"checkpoint({self.branch_id}) kv={self.kv_len}{at} {self.note}".rstrip()


def snapshot(stepper: "ExecutionStepper", created_at: "ExecPoint | None" = None,
             note: str = "") -> Checkpoint:
    """Capture the stepper's state (KV, residual, logits, position)."""
    kv: dict[int, tuple] = {}
    for layer, arrays in stepper._kv.items():
        kv[layer] = tuple(a[:, : stepper._kv_len].copy() for a in arrays)
    return Checkpoint(
        kv=kv,
        kv_len=stepper._kv_len,
        residual=None if stepper._residual is None else stepper._residual.copy(),
        logits=None if stepper._logits is None else stepper._logits.copy(),
        token_pos=stepper._kv_len,
        token_ids=list(stepper.token_ids),
        branch_id="main",
        created_at=created_at,
        note=note,
    )


def restore(stepper: "ExecutionStepper", cp: Checkpoint) -> None:
    """Rewind the stepper to the checkpointed state."""
    for layer, arrays in cp.kv.items():
        for target, saved in zip(stepper._kv[layer], arrays):
            target[:, : cp.kv_len] = saved
            # Only what was used, up to a token in progress. The rest was never written
            # and takes no memory until it is: up to 16 GB for a large model.
            target[:, cp.kv_len:stepper._kv_len + 1] = 0.0
    stepper._kv_len = cp.kv_len
    stepper._residual = None if cp.residual is None else cp.residual.copy()
    stepper._logits = None if cp.logits is None else cp.logits.copy()
    stepper._token_pos = cp.token_pos
    stepper.token_ids = list(cp.token_ids)
    stepper._iter = None
    stepper._current = None


def resume_stream(stepper: "ExecutionStepper",
                  max_new_tokens: int) -> Iterator["StepEvent"]:
    """Generate from the current state (must have logits)."""
    for _ in range(max_new_tokens):
        assert stepper._logits is not None, "resume requires a checkpoint with logits"
        next_id = stepper.next_token()
        if next_id == stepper.tokenizer.eos_token_id:
            break
        position = stepper._kv_len
        yield from stepper._forward_token(next_id, position=position, token_idx=position)


def replay(stepper: "ExecutionStepper", cp: Checkpoint,
           max_new_tokens: int = 1) -> Iterator["StepEvent"]:
    """Restore ``cp`` and resume greedy generation (branch replay)."""
    restore(stepper, cp)
    yield from resume_stream(stepper, max_new_tokens)
