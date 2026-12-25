"""Steering: pushing the stream along a direction while the model runs.

The weights stay as they are. After one layer, a multiple of a vector is added
to every token's stream; with the step from set A's average state to set B's
(:meth:`tensortrace.analysis.surgeon.Study.gap`), a strength of 1 moves every
state as far as the two sets lie apart, and -1 moves it the other way.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable

import numpy as np

from tensortrace.edits.records import EditOp, EditRecord, EditScope, Lifetime
from tensortrace.exec.batch import BatchRunner, generate
from tensortrace.exec.events import ExecPoint, OpType

from .surgeon import _shift

if TYPE_CHECKING:
    from tensortrace.edits import PatchTable
    from tensortrace.gguf import GGUFFile


def usual_layer(n_layers: int) -> int:
    """Where steering tends to work: early enough for later layers to turn the
    push into fluent text, late enough for the state to hold a meaning."""
    return int(n_layers * 0.45)


@dataclass(frozen=True)
class Steered:
    strength: float
    texts: list[str]            # one per prompt
    shifts: np.ndarray          # bits the next-token prediction moved, per prompt


def push(layer: int, amount: np.ndarray):
    """A ``BatchRunner.change`` that adds ``amount`` to the stream leaving ``layer``."""
    amount = np.asarray(amount, dtype=np.float32)

    def change(where: str, at: int, values: np.ndarray) -> np.ndarray:
        return values + amount if where == "stream" and at == layer else values
    return change


def steer(gguf: "GGUFFile", tokenizer, prompts: list[str], layer: int, vector: np.ndarray,
          strengths: list[float], count: int = 24, table: "PatchTable | None" = None,
          stop: Callable[[], bool] = lambda: False,
          progress: Callable[[str], None] = lambda text: None, base=None) -> list[Steered]:
    """Continue the prompts at every strength; shifts are against strength 0."""
    if not prompts or not all(prompts):
        raise ValueError("enter a prompt to steer")
    ids = [tokenizer.encode(p) for p in prompts]
    runner = BatchRunner(gguf, tokenizer, patch_table=table, stop=stop, keep_weights=True,
                         base=base)
    if not 0 <= layer < runner.model.n_layers:
        raise ValueError(f"layer {layer} does not exist; use 0-{runner.model.n_layers - 1}")
    plain = runner.begin(ids)
    out = []
    for strength in strengths:
        progress(f"strength {strength:+.0%}")
        runner.change = push(layer, strength * vector) if strength else None
        written, scores = generate(runner, ids, count)
        out.append(Steered(strength, [tokenizer.decode(w) for w in written],
                           _shift(plain, scores)))
    return out


def steering_edit(layer: int, vector: np.ndarray, strength: float) -> EditRecord:
    """The same as an edit for the stepper, in every later token of a run."""
    return EditRecord(
        f"act.blk.{layer}.residual", (slice(0, len(vector)),), EditOp.ADD,
        tuple(float(v) for v in strength * np.asarray(vector)), EditScope.ACTIVATION,
        Lifetime.SESSION, f"Steer {strength:+.0%} after layer {layer}",
        ExecPoint(-1, OpType.EMBED_LOOKUP, 0))
