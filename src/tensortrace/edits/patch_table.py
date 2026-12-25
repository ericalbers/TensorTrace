"""Sparse (tensor, index) -> EditRecord map (ARCHITECTURE.md Appendix A.3).

The executor consults the patch table at the point of read — after
dequantization, before the multiply-accumulate (Part II section 10.1).
Lookup supports exact element hits and slice coverage, so one record can
govern an entire slice, and a slice query (e.g. a matmul reading a whole
weight row) finds every record whose index overlaps the requested range.

``PatchTable.apply`` is pure: it takes a dequantized slice and returns the
slice the consuming operation should see. It never writes to tensors and
never touches the GGUF file. All mutation methods take a lock because the
table is shared between the UI thread (ledger) and the executor thread.
"""

from __future__ import annotations

import threading
from dataclasses import replace
from typing import TYPE_CHECKING, Iterator, Mapping

import numpy as np
from numpy.typing import NDArray

from .apply import apply_many, apply_record
from .bake import bake_record
from .check import check_record
from .lifetime import should_expire
from .records import EditOp, EditRecord, Lifetime
from .surgery import Surgery

if TYPE_CHECKING:
    from tensortrace.exec.events import ExecPoint

IndexEntry = int | slice
Index = tuple[IndexEntry, ...]


def _is_exact(index: Index) -> bool:
    return all(isinstance(entry, int) for entry in index)


def _specificity(record: EditRecord) -> tuple[int, float]:
    """Sort key: exact element hits first, then more-int-dims, then smaller span."""
    n_ints = sum(1 for entry in record.index if isinstance(entry, int))
    span = 1.0
    for entry in record.index:
        if isinstance(entry, slice):
            lo = entry.start if entry.start is not None else 0
            hi = entry.stop if entry.stop is not None else 1e12
            span *= max(0.0, float(hi) - float(lo))
    return (-n_ints, span)


class PatchTable:
    """Sparse (tensor, index) -> EditRecord map."""

    def __init__(self) -> None:
        self._exact: dict[tuple[str, Index], EditRecord] = {}
        self._slices: dict[str, list[EditRecord]] = {}
        self._order: list[EditRecord] = []  # insertion order for apply_many
        self._baked: dict[tuple[str, int], bytes] = {}  # bake-into-block bytes
        self._bake_source = None    # the model file that they were made from
        self._shapes: Mapping[str, tuple[int, ...]] | None = None
        self._surgeries: tuple[Surgery, ...] = ()   # in the order they were made
        self._passed: set["ExecPoint"] = set()      # events of the current token so far
        self._lock = threading.RLock()

    # ---------------------------------------------------------- checking

    def bind(self, shapes: Mapping[str, tuple[int, ...]]) -> None:
        """Learn what the model has, and refuse edits of anything else from now
        on. Raises ``ValueError`` if an edit already here does not fit it."""
        with self._lock:
            for record in self._order:
                check_record(record, shapes)
            self._shapes = shapes

    def check(self, record: EditRecord) -> None:
        """Raise ``ValueError`` if :meth:`put` would refuse this edit."""
        check_record(record, self._shapes)

    # ----------------------------------------------------------- surgery

    @property
    def surgeries(self) -> tuple[Surgery, ...]:
        return self._surgeries

    def add_surgery(self, surgery: Surgery) -> None:
        """Change whole matrices from now on. Point edits apply on top."""
        with self._lock:
            self._surgeries += (surgery,)

    def undo_surgery(self) -> Surgery | None:
        """Take back the latest one; later ones were computed from earlier ones."""
        with self._lock:
            if not self._surgeries:
                return None
            last = self._surgeries[-1]
            self._surgeries = self._surgeries[:-1]
            return last

    def clear_surgeries(self) -> None:
        with self._lock:
            self._surgeries = ()

    def surgeries_only(self) -> "PatchTable":
        """A table with the same surgeries and no other edits."""
        clone = PatchTable()
        clone._surgeries = self._surgeries
        clone._shapes = self._shapes
        return clone

    # ------------------------------------------------------------ baking

    def put_baked(self, gguf, record: EditRecord):
        """Bake a single-element edit into its block (in memory) and store it.

        Returns the :class:`~tensortrace.edits.bake.BakeResult`; on success
        the table's record is replaced with one carrying ``baked_block`` and
        the baked bytes substitute the block at read time, instead of the edit.
        """
        result = bake_record(gguf, record)
        if not result.supported:
            return result
        with self._lock:
            self._bake_source = gguf
            self.put(replace(record, baked_block=result.block,
                             original_block=result.original_bytes))
            baked = self._baked[(record.tensor, result.block)]
        return replace(result, baked_bytes=baked)   # with earlier bakes of the block

    def baked_bytes(self, tensor: str) -> dict[int, bytes]:
        with self._lock:
            return {block: data for (name, block), data in self._baked.items()
                    if name == tensor}

    def has_baked(self, tensor: str) -> bool:
        with self._lock:
            return any(name == tensor for name, _ in self._baked)

    def _rebake(self, record: EditRecord) -> None:
        """Work out the block of an edit that came or went, from all edits baked
        into it. Several can share one."""
        if record.baked_block is None or self._bake_source is None:
            return
        key = (record.tensor, record.baked_block)
        self._baked.pop(key, None)
        for other in self._order:
            if (other.tensor, other.baked_block) == key:
                self._baked[key] = bake_record(
                    self._bake_source, other, self._baked.get(key)).baked_bytes

    def _is_baked(self, record: EditRecord) -> bool:
        return (record.tensor, record.baked_block) in self._baked

    # ------------------------------------------------------------ mutation

    def put(self, record: EditRecord) -> None:
        """Insert (or replace) an edit. The edit ledger is the caller's job.

        Replacing an edit with the same footprint drops the OLD record from
        the apply order too — otherwise both would apply (a SCALE 2 followed
        by a SCALE 3 on the same slice would compound into 6x). An edit that
        could not take effect raises ``ValueError`` (:mod:`.check`).
        """
        self.check(record)
        with self._lock:
            replaced = []
            if _is_exact(record.index):
                key = (record.tensor, record.index)
                if key in self._exact:
                    replaced = [self._exact[key]]
                    self._order.remove(self._exact[key])
                self._exact[key] = record
            else:
                bucket = self._slices.setdefault(record.tensor, [])
                replaced = [r for r in bucket if _same_footprint(r, record)]
                for old in replaced:
                    self._order.remove(old)
                    bucket.remove(old)
                bucket.append(record)
            self._order.append(record)
            for changed in (*replaced, record):
                self._rebake(changed)

    def remove(self, tensor: str, index: Index) -> EditRecord | None:
        """Remove the most specific record at the address; return it for undo."""
        with self._lock:
            record = self.find(tensor, index)
            if record is None:
                return None
            if _is_exact(record.index):
                self._exact.pop((record.tensor, record.index), None)
            else:
                self._slices.get(record.tensor, []).remove(record)
            self._order.remove(record)
            self._rebake(record)
            return record

    def revert_all(self) -> None:
        """Restore the pristine model state in one action (Part II section 12)."""
        with self._lock:
            self._exact.clear()
            self._slices.clear()
            self._order.clear()
            self._baked.clear()
            self._surgeries = ()

    def copy(self, replay_from: "ExecPoint | None" = None) -> "PatchTable":
        """Deep-enough copy for branch replays (records are immutable).

        TOKEN edits last for the token they are replayed into (Part II §13):
        with ``replay_from`` they count as made there, rather than expiring
        because the replay starts after the token they were made on.
        """
        clone = self.surgeries_only()
        with self._lock:
            clone._bake_source = self._bake_source
            for record in self._order:
                if replay_from is not None and record.lifetime == Lifetime.TOKEN:
                    record = replace(record, created_at=replay_from)
                clone.put(record)
        return clone

    def expire(self, point: "ExecPoint") -> None:
        """Drop STEP edits after the operation that follows their creation, and
        TOKEN edits at token advance (Part II 10.2). Call it for every event."""
        with self._lock:
            if point.layer < 0:   # the embedding: a new token, or a new run
                self._passed.clear()
            self._passed.add(point)
            gone = [r for r in self._order
                    if should_expire(r, point, r.created_at in self._passed)]
            for record in gone:
                if _is_exact(record.index):
                    self._exact.pop((record.tensor, record.index), None)
                else:
                    bucket = self._slices.get(record.tensor, [])
                    if record in bucket:
                        bucket.remove(record)
                self._order.remove(record)
                self._rebake(record)

    # ------------------------------------------------------------ queries

    def get(self, tensor: str, index: tuple[int, ...]) -> EditRecord | None:
        """Exact element hit, or None."""
        with self._lock:
            return self._exact.get((tensor, index))

    def find(self, tensor: str, index: Index) -> EditRecord | None:
        """Most specific hit: exact element first, then smallest covering slice."""
        with self._lock:
            if _is_exact(index):
                hit = self._exact.get((tensor, index))
                if hit is not None:
                    return hit
            covering = [r for r in self._slices.get(tensor, [])
                        if _slice_covers(r.index, index)]
            return min(covering, key=_specificity) if covering else None

    def overlaps(self, tensor: str, index: Index) -> list[EditRecord]:
        """All records whose index overlaps the requested slice (dense reads)."""
        with self._lock:
            found: list[EditRecord] = []
            for record in self._order:
                if record.tensor != tensor:
                    continue
                if _is_exact(record.index) and not _is_exact(index):
                    if _element_in_slice(record.index, index):
                        found.append(record)
                elif _is_exact(index) and not _is_exact(record.index):
                    if _slice_covers(record.index, index):
                        found.append(record)
                elif _is_exact(index) and _is_exact(record.index):
                    if record.index == index:
                        found.append(record)
                elif _slices_overlap(record.index, index):
                    found.append(record)
            return found

    def covers(self, tensor: str, index: Index) -> bool:
        """True if at least one record overlaps the requested slice."""
        return bool(self.overlaps(tensor, index))

    def active(self, point: "ExecPoint") -> Iterator[EditRecord]:
        """Records still in effect at the given execution point (for the ledger)."""
        with self._lock:
            for record in list(self._order):
                if not should_expire(record, point, record.created_at in self._passed):
                    yield record

    def touches(self, tensor: str) -> bool:
        """Whether anything here changes this tensor's weights."""
        with self._lock:
            return (any(r.tensor == tensor for r in self._order)
                    or any(tensor in s.tensors for s in self._surgeries)
                    or self.has_baked(tensor))

    def is_clean(self) -> bool:
        return not (self._order or self._surgeries or self._baked)

    def __len__(self) -> int:
        return len(self._order)

    # ------------------------------------------------------------ apply

    def apply(
        self,
        tensor: str,
        values: NDArray[np.float32],
        index: tuple[slice, ...],
    ) -> NDArray[np.float32]:
        """Return ``values`` with every covering edit substituted.

        This is the override-after-dequantize step. SET/ZERO replace the
        dequantized value exactly; SCALE/ADD/CLAMP derive the override from
        the dequantized value; MASK (:meth:`mask_attention`) and FREEZE
        (:meth:`apply_write`) act on activations, not here.
        Quantized block bytes are never modified by this method.
        """
        with self._lock:
            # Defensive rank padding: records are full-rank tensor
            # coordinates; partial-rank read slices (e.g. a row chunk) get
            # trailing full slices so the two coordinate frames line up.
            if len(index) < values.ndim:
                index = index + (slice(None),) * (values.ndim - len(index))
            # Concrete-ify open slice ends against the values shape so the
            # coordinate mapping never has to reason about infinities.
            index = tuple(
                slice(s.start or 0, s.stop if s.stop is not None else values.shape[i])
                if isinstance(s, slice) else s
                for i, s in enumerate(index)
            )
            records = [r for r in self.overlaps(tensor, index) if not self._is_baked(r)]
            surgeries = self._surgeries
        ranges = None
        for surgery in surgeries:
            for change in surgery.changes:
                if change.tensor == tensor:
                    ranges = ranges or tuple(
                        slice(int(s), int(s) + 1) if not isinstance(s, slice) else s
                        for s in index)
                    values = change.apply(values, ranges)
        if not records:
            return values
        return apply_many(records, values, index)

    def mask_attention(self, layer: int, scores: NDArray[np.float32]
                       ) -> NDArray[np.float32]:
        """Set masked entries of one token's ``(heads, positions)`` scores to -inf."""
        with self._lock:
            records = [r for r in self._order if r.op == EditOp.MASK
                       and r.tensor == f"act.blk.{layer}.attention"]
        if not records:
            return scores
        scores = scores.copy()
        for record in records:      # slices, as positions may not exist yet
            scores[tuple(slice(e, e + 1) if isinstance(e, int) else e
                         for e in record.index)] = -np.inf
        return scores

    def apply_write(self, tensor: str, values: NDArray[np.float32],
                    layer: int | None = None) -> NDArray[np.float32]:
        """Full write-path application (phase 9).

        The executor's write choke point consumes SET/ZERO/SCALE/ADD/CLAMP
        records on activation streams (e.g. the residual stream, keyed
        ``"residual"``) in addition to FREEZE pins, so ablation projections
        and tamped activations apply exactly where the stream is written.
        Records with a ``dynamic`` payload compute their value at apply time
        from the stream being written (and the writing layer). MASK records
        never name such a stream; see :meth:`mask_attention`.
        """
        with self._lock:
            records = [r for r in self._order if r.tensor == tensor]
        if not records:
            return values
        out = values
        for record in records:
            if record.op == EditOp.FREEZE:
                pinned = record.value[0] if isinstance(record.value, tuple) else record.value
                record = replace(record, op=EditOp.SET, value=pinned)
            elif record.dynamic is not None:
                computed = record.dynamic(out, layer)
                if computed is None:
                    continue
                record = replace(record, value=computed, dynamic=None)
            out = apply_record(record, out, tuple(slice(0, n) for n in out.shape))
        return out


# ------------------------------------------------------------ index helpers

def _same_footprint(a: EditRecord, b: EditRecord) -> bool:
    return a.index == b.index


def _element_in_slice(element: Index, region: Index) -> bool:
    if len(element) != len(region):
        return False
    for e, r in zip(element, region):
        if isinstance(r, int):
            if e != r:
                return False
        else:
            lo = r.start if r.start is not None else -np.inf
            hi = r.stop if r.stop is not None else np.inf
            if not (lo <= e < hi):
                return False
    return True


def _slice_covers(record_index: Index, index: Index) -> bool:
    if len(record_index) != len(index):
        return False
    for rec, q in zip(record_index, index):
        if isinstance(q, int):
            if not isinstance(rec, slice):
                if rec != q:
                    return False
                continue
            lo = rec.start if rec.start is not None else -np.inf
            hi = rec.stop if rec.stop is not None else np.inf
            if not (lo <= q < hi):
                return False
        else:
            if isinstance(rec, int):
                qlo = q.start if q.start is not None else -np.inf
                qhi = q.stop if q.stop is not None else np.inf
                if not (qlo <= rec < qhi):
                    return False
            else:
                lo = max(rec.start if rec.start is not None else -np.inf,
                         q.start if q.start is not None else -np.inf)
                hi = min(rec.stop if rec.stop is not None else np.inf,
                         q.stop if q.stop is not None else np.inf)
                if lo >= hi:
                    return False
    return True


def _slices_overlap(a: Index, b: Index) -> bool:
    """Overlap test for possibly mixed int/slice index tuples."""
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        if isinstance(x, int) and isinstance(y, int):
            if x != y:
                return False
        elif isinstance(x, int):
            lo, hi = _open_bounds(y)
            if not (lo <= x < hi):
                return False
        elif isinstance(y, int):
            lo, hi = _open_bounds(x)
            if not (lo <= y < hi):
                return False
        else:
            xlo, xhi = _open_bounds(x)
            ylo, yhi = _open_bounds(y)
            if max(xlo, ylo) >= min(xhi, yhi):
                return False
    return True


def _open_bounds(s: slice) -> tuple[float, float]:
    return (s.start if s.start is not None else -np.inf,
            s.stop if s.stop is not None else np.inf)
