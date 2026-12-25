"""Pure application of edit records to dequantized value arrays.

The mapping between an :class:`EditRecord` index (element/slice coordinates
in *tensor* space) and a read slice (``read_slices``, the slice tuple the
executor used to obtain ``values``) is done here, once, correctly:

- the read slice must be contiguous (step 1) in every dimension — the
  executor only ever reads contiguous chunks;
- integer entries in the record index land on a single element;
- slice entries overlap a range; the overlap is translated into coordinates
  relative to ``values``.

Semantics (Part II section 10.1): SET/ZERO substitute the override exactly,
after dequantization; SCALE/ADD/CLAMP derive the override from the
dequantized value. MASK and FREEZE act on activations
(``PatchTable.mask_attention`` and ``apply_write``) and are skipped here.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from .check import region_shape
from .records import EditOp, EditRecord

IndexEntry = int | slice


def _norm_slice(s: slice) -> tuple[float, float]:
    """Normalize a slice to (start, stop); open ends become ±inf."""
    start = s.start if s.start is not None else -np.inf
    stop = s.stop if s.stop is not None else np.inf
    return (start, stop)


def overlap_region(
    record_index: tuple[IndexEntry, ...],
    read_slices: tuple[slice, ...],
) -> tuple[slice, ...] | None:
    """Translate record coordinates into the read-slice coordinate frame.

    Returns a slice tuple indexing into ``values`` (the read result), or
    ``None`` when the record does not overlap the read slice. Integer record
    entries land on a single element; slice entries overlap a range. The
    read slice must be contiguous (step 1) in every dimension — the executor
    only ever reads contiguous chunks.
    """
    if len(record_index) != len(read_slices):
        return None
    write: list[slice] = []
    for entry, s in zip(record_index, read_slices):
        start, stop = _norm_slice(s)
        if s.step not in (None, 1):
            return None  # executor never reads strided; refuse to guess
        if isinstance(entry, int):
            if not (start <= entry < stop):
                return None
            base = start if np.isfinite(start) else 0.0
            pos = int(entry - base)
            write.append(slice(pos, pos + 1))
        else:
            lo, hi = _norm_slice(entry)
            lo = max(lo, start)
            hi = min(hi, stop)
            if lo >= hi:
                return None
            w0 = lo - start if np.isfinite(lo) and np.isfinite(start) else None
            w1 = hi - start if np.isfinite(hi) and np.isfinite(start) else None
            write.append(slice(int(w0) if w0 is not None else None,
                               int(w1) if w1 is not None else None))
    return tuple(write)


def _operand(record: EditRecord, view: np.ndarray, write: tuple[slice, ...],
             read: tuple[slice, ...]) -> np.ndarray:
    """The record's value for ``view``: a number, or the part of its list of
    values that this read reaches (weights are read a block of rows at a time)."""
    values = np.asarray(record.value, dtype=np.float32)
    if values.ndim == 0 or values.shape == view.shape:
        return values
    part = []
    for entry, w, r, size in zip(record.index, write, read, view.shape):
        first = entry if isinstance(entry, int) else entry.start or 0
        start = (r.start or 0) + (w.start or 0) - first
        part.append(slice(start, start + size))
    return values.reshape(region_shape(record))[tuple(part)]


def apply_record(
    record: EditRecord,
    values: NDArray[np.float32],
    read_slices: tuple[slice, ...],
) -> NDArray[np.float32]:
    """Apply one record to ``values`` in place; returns ``values``.

    MASK and FREEZE are no-ops here (consumed by the executor elsewhere).
    """
    write_region = overlap_region(record.index, read_slices)
    if write_region is None:
        return values
    if record.op in (EditOp.MASK, EditOp.FREEZE):
        return values
    if not values.flags.writeable:
        values = values.copy()

    view = values[write_region]
    if record.op == EditOp.SET:
        view[...] = _operand(record, view, write_region, read_slices)
    elif record.op == EditOp.ZERO:
        view[...] = np.float32(0.0)
    elif record.op == EditOp.SCALE:
        view *= np.float32(record.value[0] if isinstance(record.value, tuple)
                           else record.value)
    elif record.op == EditOp.ADD:
        view += _operand(record, view, write_region, read_slices)
    elif record.op == EditOp.CLAMP:
        lo, hi = record.value
        np.clip(view, lo, hi, out=view)
    return values


def apply_many(
    records: list[EditRecord],
    values: NDArray[np.float32],
    read_slices: tuple[slice, ...],
) -> NDArray[np.float32]:
    """Apply records in insertion order (later records win)."""
    for record in records:
        values = apply_record(record, values, read_slices)
    return values
