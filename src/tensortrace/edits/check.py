"""Refusing edits that could not do what they say.

An edit that names a stream nobody writes, or an index outside it, would be
accepted and then do nothing; a payload of the wrong length would only fail in
the middle of a run. :meth:`PatchTable.put` calls this instead, so the mistake
is reported when the edit is made. Names and sizes can only be checked once the
table knows its model (:meth:`PatchTable.bind`, called by the stepper).
"""

from __future__ import annotations

import difflib
import re
from typing import Mapping

from .records import EditOp, EditRecord

#: The stream MASK edits act on: (head, position) of one layer.
_ATTENTION = re.compile(r"act\.blk\.(\d+)\.attention$")


def is_stream(name: str) -> bool:
    """Whether this names an activation stream, not a weight tensor."""
    return name == "residual" or name.startswith("act.")


def check_record(record: EditRecord, shapes: Mapping[str, tuple[int, ...]] | None = None
                 ) -> None:
    """Raise ``ValueError`` if ``record`` cannot take effect as written."""
    what = f"cannot {record.op.name} {record.tensor}"
    if (record.op == EditOp.MASK) != bool(_ATTENTION.match(record.tensor)):
        raise ValueError(f"{what}: MASK works on act.blk.N.attention[head, position], "
                         "and nothing else does")
    if record.op == EditOp.FREEZE and not is_stream(record.tensor):
        raise ValueError(f"{what}: FREEZE pins activations; use SET for a weight")
    _check_index(record, what)
    if shapes is not None:
        _check_place(record, what, shapes)
    if record.dynamic is None and record.op not in (EditOp.MASK, EditOp.ZERO):
        _check_value(record, what)


def _check_index(record: EditRecord, what: str) -> None:
    for entry in record.index:
        if isinstance(entry, slice):
            if entry.step not in (None, 1):
                raise ValueError(f"{what}: slices with a step are not supported; "
                                 "make one edit per range")
            ends = [e for e in (entry.start, entry.stop) if e is not None]
            if any(e < 0 for e in ends) or (len(ends) == 2 and ends[0] >= ends[1]):
                raise ValueError(f"{what}: {entry.start}:{entry.stop} selects nothing; "
                                 "count from 0, start before stop")
        elif not isinstance(entry, int) or entry < 0:
            raise ValueError(f"{what}: index {entry!r} must be a whole number from 0, "
                             "or a slice")


def _check_place(record: EditRecord, what: str, shapes: Mapping[str, tuple[int, ...]]) -> None:
    shape = shapes.get(record.tensor)
    if shape is None:
        near = difflib.get_close_matches(record.tensor, shapes, n=1)
        raise ValueError(f"{what}: this model has no such tensor or stream"
                         + (f"; did you mean {near[0]}?" if near else ""))
    if len(record.index) != len(shape):
        raise ValueError(f"{what}: it has {len(shape)} dimension(s) {shape}, "
                         f"but the index has {len(record.index)}")
    for entry, size in zip(record.index, shape):
        last = entry if isinstance(entry, int) else max((entry.stop or 1) - 1, entry.start or 0)
        if last >= size:
            raise ValueError(f"{what}: index {last} is out of range; use 0 to {size - 1}")


def _check_value(record: EditRecord, what: str) -> None:
    value = record.value
    if record.op == EditOp.CLAMP:
        if not isinstance(value, tuple) or len(value) != 2 or value[0] > value[1]:
            raise ValueError(f"{what}: CLAMP needs a low and a high value, not {value!r}")
        return
    if not isinstance(value, tuple):
        return
    if record.op in (EditOp.SCALE, EditOp.FREEZE):
        if len(value) != 1:
            raise ValueError(f"{what}: it takes one number, not {len(value)}")
        return
    sizes = region_shape(record)
    if sizes.count(-1) > 1:
        raise ValueError(f"{what}: with a list of values, give both ends of the slices")
    known = 1
    for size in sizes:
        known *= abs(size)
    if len(value) % known if -1 in sizes else len(value) != known:
        raise ValueError(f"{what}: {len(value)} value(s) do not fit an index of shape {sizes}")


def region_shape(record: EditRecord) -> tuple[int, ...]:
    """The shape an edit covers; -1 where a slice runs to the end."""
    return tuple(1 if isinstance(e, int) else -1 if e.stop is None
                 else e.stop - (e.start or 0) for e in record.index)
