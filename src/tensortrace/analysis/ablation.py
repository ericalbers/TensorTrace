"""Abliteration rule (phase 9).

Given per-layer behavior directions from
:func:`tensortrace.analysis.probe.ProbeReport.difference_in_means`, build a
conditional tamp rule that subtracts the residual stream's projection onto
the direction at each layer — the activation-space ablation step of
abliteration.

The rule fires on every attention-score event (before that layer's FFN
residual write and the writes of every later layer) and installs a *dynamic*
ADD record: its payload is recomputed at each residual write from the stream
actually being written (``values - strength * (values @ d) * d`` for the
writing layer), so the ablation stays exact for every layer and every token.
The record participates in undo/ledger/expiry like every other edit.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from tensortrace.edits import EditOp, EditScope, Lifetime
from tensortrace.edits.rules import TampRule

if TYPE_CHECKING:
    pass


def ablation_rule(
    directions: dict[int, np.ndarray],
    *,
    strength: float = 1.0,
    lifetime: Lifetime = Lifetime.TOKEN,
    label: str = "ablate behavior direction",
) -> TampRule:
    """Subtract ``strength`` times the residual's projection onto each
    layer's direction, at every layer that has one."""

    def dynamic(values, layer: int | None):
        if layer is None:
            direction = next(iter(directions.values()), None)
        else:
            direction = directions.get(layer)
        if direction is None:
            return None
        values = np.asarray(values, dtype=np.float32).reshape(-1)
        direction = np.asarray(direction, dtype=np.float32).reshape(-1)
        if values.shape[0] != direction.shape[0]:
            return None
        projection = float(values @ direction) * direction
        return (-strength * projection).astype(np.float32)

    return TampRule(
        condition='point.op.name in ("ATTN_SCORES", "ATTN_LINEAR")',
        tensor="residual",
        index=(slice(None),),
        op=EditOp.ADD,
        value=0.0,
        lifetime=lifetime,
        scope=EditScope.ACTIVATION,
        label=label,
        max_fires=1 << 30,
        dynamic_fn=dynamic,
    )
