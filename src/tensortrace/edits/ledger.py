"""Edit ledger: undo/redo and revert-all over a patch table (Part II §12).

The ledger owns the *history*; the patch table owns the *state*. Every edit
enters through :meth:`commit`, which pushes it to the patch table and onto
the undo stack. Undo removes the record from the table (restoring the
pristine dequantized value) and moves it to the redo stack.

Entries render as: ``tensor[index] op value · scope · lifetime · created_at``
so the dock can show everything the spec asks for.
"""

from __future__ import annotations

from .patch_table import PatchTable
from .records import EditOp, EditRecord


def describe(record: EditRecord) -> str:
    """One-line ledger entry (tensor/index/op/value/scope/created_at)."""
    index = ", ".join(
        str(entry) if isinstance(entry, int) else f"{entry.start or ''}:{entry.stop or ''}"
        for entry in record.index
    )
    op = record.op.name
    if record.op in (EditOp.SCALE, EditOp.ADD, EditOp.FREEZE):
        operand = record.value[0] if isinstance(record.value, tuple) else record.value
        op_text = f"{op} {operand:g}"
    elif record.op == EditOp.CLAMP:
        op_text = f"CLAMP {record.value[0]:g}..{record.value[1]:g}"
    elif record.op == EditOp.SET:
        operand = record.value[0] if isinstance(record.value, tuple) else record.value
        op_text = f"SET {operand:g}"
    else:
        op_text = op
    created = (f"[{record.created_at.token_pos}:"
               f"{record.created_at.layer}:{record.created_at.op.name}]")
    return (f"{record.tensor}[{index}] {op_text} · {record.lifetime.name} · "
            f"{record.scope.name} · {created}")
    # note: the label is user-facing text appended by the UI when shown


class EditLedger:
    """Undo/redo stack over a :class:`PatchTable`."""

    def __init__(self, patch_table: PatchTable) -> None:
        self.table = patch_table
        self._undo: list[EditRecord] = []
        self._redo: list[EditRecord] = []

    def commit(self, record: EditRecord) -> EditRecord:
        """Insert an edit into the patch table and the undo stack."""
        self.table.put(record)
        self._undo.append(record)
        self._redo.clear()
        return record

    def undo(self) -> EditRecord | None:
        """Revert the most recent edit; returns it (or None)."""
        if not self._undo:
            return None
        record = self._undo.pop()
        self.table.remove(record.tensor, record.index)
        for earlier in reversed(self._undo):
            if (earlier.tensor, earlier.index) == (record.tensor, record.index):
                self.table.put(earlier)   # the edit that this one had replaced
                break
        self._redo.append(record)
        return record

    def withdraw(self, record: EditRecord) -> None:
        """Take back one edit, whatever was made after it."""
        if any(record is mine for mine in self._undo):
            self._undo = [mine for mine in self._undo if mine is not record]
            self.table.remove(record.tensor, record.index)

    def redo(self) -> EditRecord | None:
        """Re-apply the most recently undone edit; returns it (or None)."""
        if not self._redo:
            return None
        record = self._redo.pop()
        self.table.put(record)
        self._undo.append(record)
        return record

    def revert_all(self) -> list[EditRecord]:
        """Revert every active edit, returning them in undo order."""
        self._redo.clear()
        reverted: list[EditRecord] = []
        while self._undo:
            record = self._undo.pop()
            self.table.remove(record.tensor, record.index)
            reverted.append(record)
        return reverted

    def active(self) -> list[EditRecord]:
        """All records currently in the patch table (insertion order)."""
        return [record for record in self._undo]

    def __len__(self) -> int:
        return len(self._undo)

    @property
    def can_undo(self) -> bool:
        return bool(self._undo)

    @property
    def can_redo(self) -> bool:
        return bool(self._redo)
