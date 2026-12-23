"""Bake-into-block stub (Part II section 10.1, full implementation Phase 10).

Baking re-quantizes the affected block in memory so an edit participates in
the block's scale arithmetic exactly as the original values do. It is
inherently lossy for arbitrary values and is badged as such; the default
remains the exact override (``PatchTable.apply``).

Phase 8 ships the *stub*: the API exists, is always ``lossy=True``,
``supported=False``, and records retain ``original_block`` bytes for exact
revert (ARCHITECTURE.md A.2).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from .records import EditRecord

if TYPE_CHECKING:
    from tensortrace.gguf import GGUFFile


@dataclass(frozen=True)
class BakeResult:
    record: EditRecord
    supported: bool = False
    lossy: bool = True
    note: str = "bake-into-block is not implemented in v0.1 (phase 10); " \
                "the exact override remains active"


def bake_record(gguf: "GGUFFile", record: EditRecord) -> BakeResult:
    """Stub: never modifies anything, always reports unsupported/lossy.

    The full implementation (Phase 10) will re-quantize the block that
    contains ``record.index`` into an in-memory writable shadow of the file,
    preserving the original block bytes in ``record.original_block``.
    """
    return BakeResult(record=record)
