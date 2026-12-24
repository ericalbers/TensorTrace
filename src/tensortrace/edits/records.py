"""Edit records and enums (ARCHITECTURE.md Appendix A.2).

The edit layer depends on nothing below it in the package graph; ``ExecPoint``
is referenced only as a string annotation to keep the ``edits`` package free
of runtime ``exec`` imports.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
from typing import TYPE_CHECKING, Callable

if TYPE_CHECKING:
    from tensortrace.exec.events import ExecPoint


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
    """One entry in the patch table; corresponds to Part II section 10."""

    tensor: str
    index: tuple[int | slice, ...]          # element or slice coordinates
    op: EditOp
    value: float | tuple[float, ...]        # operand: factor, bound, delta, ...
    scope: EditScope
    lifetime: Lifetime
    label: str                              # user-facing name, e.g. "disable neuron 1342"
    created_at: "ExecPoint"
    original_value: float | None = None     # dequantized value before the edit
    original_block: bytes | None = None     # retained for exact "bake" revert
    # Phase-9 extension: computed at APPLY time (e.g. ablation projections,
    # which depend on the values being written). Called as
    # ``dynamic(values, layer)`` on the write path; the result replaces
    # ``value`` for that application. Kept out of the A.2 contract on purpose.
    dynamic: "Callable | None" = None
    # Phase-10 extension: the block index of a baked-in-memory edit (set by
    # PatchTable.put_baked), so remove()/revert_all() can drop the baked
    # bytes and restore the pristine block exactly.
    baked_block: int | None = None
