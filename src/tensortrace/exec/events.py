"""Execution-layer shared types: operation kinds, addresses, step events.

These are the concrete Python shapes from ARCHITECTURE.md Appendix A.2/A.4.
``ExecPoint`` is the program counter of a TensorTrace run: every step event
and every edit record is addressed by one.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto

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
    ATTN_LINEAR = auto()      # the weights that linear attention amounts to (Qwen3.5)
    POST_NORM = auto()        # what attention or the FFN adds, normalized first (Gemma 2, 3)
    SEQUENCE_ADD = auto()     # what a table holds for the last few tokens (Qwen 4)


#: The events whose ``attention_weights`` are what each head takes of each token.
ATTENDED = (OpType.ATTN_SOFTMAX, OpType.ATTN_LINEAR)


@dataclass(frozen=True)
class ExecPoint:
    """An address in the execution stream; also the 'where' of an edit record."""

    layer: int
    op: OpType
    token_pos: int
    branch_id: str = "main"


@dataclass
class StepEvent:
    """What the stepper emits after each primitive operation."""

    point: ExecPoint
    tensor: str
    values: NDArray[np.float32] | None = None          # slice produced or consumed
    attention_weights: NDArray[np.float32] | None = None
    router_logits: NDArray[np.float32] | None = None
    selected_experts: tuple[int, ...] = ()
    flow: tuple = ()                                   # FlowEdges, when traced (exec.flow)
