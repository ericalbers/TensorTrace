"""Bake-into-block (Part II section 10.1).

Baking re-quantizes the affected block **in memory** so an edit participates
in the block's scale arithmetic exactly as the original values do. It is
lossy for arbitrary values and is badged as such; the default remains the
exact override. The original block bytes are retained on the record, and
the GGUF file is never modified — the baked bytes are substituted at read
time via :func:`tensortrace.gguf.tensors.dequantize_with_blocks`.

gguf-py 0.19 can re-quantize the simple formats (Q4_0, Q8_0); the K-quants
have no quantizer in that release, so K-quant bakes report
``supported=False`` with a clear note (exact override still applies).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from .records import EditOp, EditRecord

if TYPE_CHECKING:
    from tensortrace.gguf import GGUFFile


@dataclass(frozen=True)
class BakeResult:
    record: EditRecord
    supported: bool = False
    lossy: bool = True
    note: str = ""
    baked_bytes: bytes | None = None
    original_bytes: bytes | None = None
    block: int | None = None
    qtype: str | None = None

    def __bool__(self) -> bool:
        return self.supported


_BAKABLE = {"Q4_0", "Q8_0"}


def _apply_op(values: np.ndarray, pos: int, record: EditRecord) -> np.ndarray:
    if record.op == EditOp.SET:
        values[pos] = np.float32(record.value[0] if isinstance(record.value, tuple)
                                 else record.value)
    elif record.op == EditOp.ZERO:
        values[pos] = np.float32(0.0)
    elif record.op == EditOp.SCALE:
        values[pos] *= np.float32(record.value[0] if isinstance(record.value, tuple)
                                  else record.value)
    elif record.op == EditOp.ADD:
        values[pos] += np.float32(record.value[0] if isinstance(record.value, tuple)
                                  else record.value)
    elif record.op == EditOp.CLAMP:
        lo, hi = record.value
        values[pos] = np.clip(values[pos], lo, hi)
    else:
        raise ValueError(f"{record.op.name} cannot be baked into a block")
    return values


def bake_record(gguf: "GGUFFile", record: EditRecord,
                current: bytes | None = None) -> BakeResult:
    """Re-quantize the block containing a single-element edit, in memory.

    ``current`` is the block with earlier edits baked in, if there are any.
    """
    from gguf.quants import quantize

    from tensortrace.gguf import dequant

    info = gguf.tensor_infos.get(record.tensor)
    if info is None or not info.is_quantized:
        return BakeResult(record, note="bake requires a quantized tensor")
    if any(isinstance(entry, slice) for entry in record.index):
        return BakeResult(record, note="bake requires a single-element edit")
    if record.op in (EditOp.MASK, EditOp.FREEZE):
        return BakeResult(record, note=f"{record.op.name} cannot be baked into a block")
    if info.qtype.name not in _BAKABLE:
        return BakeResult(
            record,
            note=(f"{info.qtype.name} re-quantization is unavailable in gguf-py 0.19; "
                  "the exact override remains active"))

    flat = int(np.ravel_multi_index(tuple(int(e) for e in record.index), info.shape))
    block = flat // info.block_size
    pos = flat % info.block_size
    ts = dequant.type_size(info.qtype)
    raw = np.frombuffer(gguf.read_tensor_bytes(record.tensor), dtype=np.uint8)
    original_bytes = bytes(raw[block * ts:(block + 1) * ts])

    # decode the whole block, apply the edit, re-quantize
    values = dequant.dequantize(
        np.frombuffer(current or original_bytes, dtype=np.uint8),
        info.qtype).reshape(-1).astype(np.float32)
    values = _apply_op(values, pos, record)
    try:
        baked = quantize(values.reshape(1, -1), info.qtype).astype(np.uint8).reshape(-1)
    except Exception as exc:
        return BakeResult(record, note=f"re-quantization failed: {exc}")

    return BakeResult(
        record=record, supported=True, lossy=True,
        note=(f"block {block} re-quantized in memory ({info.qtype.name}); "
              "lossy for arbitrary values, original bytes retained"),
        baked_bytes=bytes(baked), original_bytes=original_bytes,
        block=block, qtype=info.qtype.name,
    )
