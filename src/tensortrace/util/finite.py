"""Finite-value and divergence checks (Part II section 16).

Two failure modes matter when live-editing a network:

- **NaN / Inf propagation** — non-finite values after an operation must
  halt execution with the offending channels named, not silently poison
  the rest of the forward pass.
- **Divergence** — if the residual-stream norm explodes past a
  configurable threshold (the model has left its training distribution),
  the affected layer is flagged and the trajectory is recorded.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from tensortrace.exec.events import ExecPoint, StepEvent


class NonFiniteValuesError(RuntimeError):
    """Raised when a step event carries NaN/Inf values (Part II §16)."""

    def __init__(self, point: "ExecPoint", tensor: str,
                 bad_indices: "NDArray[np.intp]") -> None:
        self.point = point
        self.tensor = tensor
        self.bad_indices = bad_indices
        shown = ", ".join(str(int(i)) for i in bad_indices[:8])
        more = f" (+{len(bad_indices) - 8} more)" if len(bad_indices) > 8 else ""
        super().__init__(
            f"non-finite values at [{point.token_pos}:{point.layer}:{point.op.name}] "
            f"in {tensor} — channels {shown}{more}; "
            "an edit has broken the computation (revert it)")


@dataclass
class DivergenceEvent:
    layer: int
    norm: float
    token_pos: int


def find_nonfinite(values) -> "NDArray[np.intp]":
    """Flat indices of non-finite entries (empty if all finite)."""
    values = np.asarray(values)
    flat = values.reshape(-1)
    if flat.dtype.kind == "f":
        mask = ~np.isfinite(flat)
    else:
        mask = np.zeros(flat.shape[0], dtype=bool)
    return np.flatnonzero(mask)


def residual_norm(values) -> float:
    return float(np.linalg.norm(np.asarray(values, dtype=np.float32).reshape(-1)))


def check_event(ev: "StepEvent", divergence_threshold: float | None = None) -> None:
    """Apply the §16 checks to one event; raises on non-finite values.

    Returns nothing on success. Divergence checking is stateful per stepper
    (see :class:`~tensortrace.exec.stepper.ExecutionStepper`), so only the
    non-finite halt lives here.
    """
    if ev.values is not None:
        bad = find_nonfinite(ev.values)
        if bad.size:
            raise NonFiniteValuesError(ev.point, ev.tensor, bad)
