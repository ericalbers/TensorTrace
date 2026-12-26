"""Inspector panel (phase 7).

Displays everything the user needs to know about a picked object: what it is,
its value, which weights feed it and how much each contributes, what it feeds
in turn, and the tensors, quantization and raw block bytes behind that.

The report is built by the pure :func:`inspector_sections` function (unit
testable without Qt); :class:`InspectorPanel` renders it in a Qt panel.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from tensortrace.edits import EditOp, EditRecord, EditScope, Lifetime
from tensortrace.exec.experts import find_block
from tensortrace.exec.trace import (
    ATTENDS, READS, WEIGHT, Link, ObjectTrace, PassRecorder, trace_object,
)
from tensortrace.scene import Arc, RowKind, SphereHit

from .token_strip import chip_text

if TYPE_CHECKING:
    from tensortrace.exec import ExecutionStepper
    from tensortrace.gguf import GGUFFile

Section = tuple[str, list[str]]

_TRACED = {RowKind.RESIDUAL: "residual", RowKind.HEAD: "head", RowKind.FFN: "ffn"}


def _fmt_value(value: float) -> str:
    if not np.isfinite(value):
        return f"{value:.3e}"
    return f"{value:+.6f}"


def _hex_block(raw: bytes, width: int = 16, limit: int = 128) -> str:
    raw = raw[:limit]
    lines = []
    for i in range(0, len(raw), width):
        chunk = raw[i : i + width]
        hexes = " ".join(f"{b:02x}" for b in chunk)
        lines.append(f"  {i:06x}  {hexes}")
    if len(raw) < limit:
        lines.append(f"  ({len(raw)} bytes shown)")
    else:
        lines.append(f"  (first {limit} of ... bytes)")
    return "\n".join(lines)


def _link_line(link: Link) -> str:
    """One line of the "Feeds in" / "Flows out" lists."""
    name = {"residual": f"layer {link.layer} channel {link.index}",
            "ffn": f"layer {link.layer} neuron {link.index}",
            "head": f"layer {link.layer} head {link.index}",
            "token": f"token {link.index + 1}",
            "embedding": f"embedding channel {link.index}"}[link.kind]
    if link.how == ATTENDS:
        return f"  {name:<24} {link.amount:>9.1%} of its attention"
    if link.how == READS:
        return f"  {name:<24} {link.amount:>9.3f} query strength"
    if link.how == WEIGHT:
        return f"  {name:<24} weight {link.amount:+.4f}"
    if link.weight is None:
        return f"  {name:<24} {link.amount:+9.3f}"
    return f"  {name:<24} {link.amount:+9.3f}  (weight {link.weight:+.4f})"


def _feeding_tensors(hit: SphereHit, stepper: "ExecutionStepper | None"
                     ) -> list[tuple[str, int]]:
    """(weight tensor, first row) of the weights that compute the object."""
    if hit.kind == RowKind.TOKEN:
        return []
    if stepper is None:
        return [(hit.tensor, 0)]
    roles, index = stepper.model.layers[hit.layer], hit.index[0]
    if roles.is_moe and hit.kind == RowKind.RESIDUAL:
        return [(roles.attn_o, index)]          # and a row of every expert
    block = find_block(roles, index) if hit.kind == RowKind.FFN else None
    if block is not None:
        row = (block.at or 0) * block.width + index - block.start
        return [(block.gate, row), (block.up, row)]
    return {
        RowKind.RESIDUAL: [(roles.attn_o, index), (roles.ffn_down, index)],
        RowKind.HEAD: [(roles.query, roles.query_rows(index).start)],
        RowKind.FFN: [(name, index) for name in (roles.ffn_gate, roles.ffn_up) if name],
    }[hit.kind]


def inspector_sections(
    hit: SphereHit,
    gguf: "GGUFFile | None",
    stepper: "ExecutionStepper | None" = None,
    trace: ObjectTrace | None = None,
    record: PassRecorder | None = None,
) -> list[Section]:
    """Build the inspector report as a list of (title, lines) sections.

    ``trace`` supplies the weights feeding the object and what it feeds;
    ``record`` the state of the stream around it.
    """
    kind_label = {
        RowKind.RESIDUAL: "residual channel",
        RowKind.FFN: "ffn neuron",
        RowKind.HEAD: "attention head",
        RowKind.TOKEN: "token",
    }[hit.kind]
    sections: list[Section] = [("Object", [f"  {hit.name} ({kind_label})"])]

    if hit.kind == RowKind.TOKEN:
        return sections
    if hit.kind == RowKind.HEAD:
        sections.append(("Attention", [f"  reach-back weight  {_fmt_value(hit.value)}"]))
    else:
        sections.append(("Value", [f"  {_fmt_value(hit.value)}"]))
    block = (find_block(stepper.model.layers[hit.layer], hit.index[0])
             if stepper is not None and hit.kind == RowKind.FFN else None)
    if block is not None:
        ran = record.layers.get(hit.layer) if record is not None else None
        state = ("" if ran is None or ran.neurons is None else ", which ran for this token"
                 if ran.neurons[block.span].any() else ", which the router did not pick here")
        sections.append(("Expert", [f"  neuron {hit.index[0] - block.start} of "
                                    f"{block.name()}{state}"]))

    if trace is not None:
        note = "" if trace.measured else ": largest weights, not computed yet for this token"
        if hit.kind == RowKind.FFN and trace.measured:
            note = ": weight x input, summed by its gate"
        if trace.inputs:
            sections.append((f"Feeds in{note}", [_link_line(i) for i in trace.inputs]))
        if trace.outputs:
            note = "" if trace.measured else ": largest weights"
            sections.append((f"Flows out{note}", [_link_line(o) for o in trace.outputs]))

    run = record.layers.get(hit.layer) if record is not None else None
    if hit.kind == RowKind.RESIDUAL and run is not None and run.after is not None:
        norm = float(np.linalg.norm(run.after))
        share = abs(float(run.after[hit.index[0]])) / norm if norm > 0 else 0.0
        sections.append((f"Share of the stream leaving layer {hit.layer}", [
            f"  stream L2      {norm:.6f}",
            f"  share          {share:.4%}",
        ]))

    # The tensors behind it, and the bytes where its weights begin.
    for tensor, row in _feeding_tensors(hit, stepper):
        info = gguf.tensor_infos.get(tensor) if gguf is not None else None
        if info is None:
            continue
        lines = [f"  row {row} of {info.shape}"]
        if info.is_quantized:
            from tensortrace.gguf import dequant

            block = row * info.shape[-1] // info.block_size
            size = dequant.type_size(info.qtype)
            raw = bytes(gguf.read_tensor_bytes(tensor)[block * size: (block + 1) * size])
            lines += [f"  {info.qtype.name} · block {info.block_size} "
                      f"· {info.n_blocks} blocks · {info.n_bytes} bytes",
                      f"  first block of that row ({size} bytes):",
                      *_hex_block(raw).splitlines()]
        else:
            lines.append(f"  {info.qtype.name} · full precision · {info.n_bytes} bytes")
        sections.append((f"Weights: {tensor}", lines))
    return sections


def arc_sections(arc: Arc, tokens: list[tuple[int, str]],
                 attention: np.ndarray | None = None) -> list[Section]:
    """The report on an attention arc.

    ``attention`` is what every head of its layer gave each token, as
    ``(heads, tokens)``, when the reading token was processed.
    """
    def name(position: int) -> str:
        text = chip_text(tokens[position][1]) if position < len(tokens) else ""
        return f"token {position + 1} {text}".rstrip()

    reader, source = arc.query_token, arc.key_token
    sections = [
        ("Attention arc", [f"  {name(reader)}  reads  {name(source)}",
                           f"  layer {arc.layer} · head {arc.head}"]),
        ("Share of the head's attention", [f"  {arc.weight:.2%}"])]
    if attention is None:
        return sections
    row = attention[arc.head]
    top = np.argsort(-row, kind="stable")[:6]
    sections.append((f"What head {arc.head} reads from {name(reader)}", [
        f"  {name(int(p)):<24} {row[p]:>7.1%}"
        + ("  (itself)" if p == reader else "  <- this arc" if p == source else "")
        for p in top]))
    column = attention[:, source]
    top = [h for h in np.argsort(-column, kind="stable") if h != arc.head][:6]
    sections.append((f"Other heads of layer {arc.layer} on the same two tokens", [
        f"  head {h:<19} {column[h]:>7.1%}" for h in top]))
    return sections


def inspector_text(sections: list[Section]) -> str:
    """Render sections to a plain-text report."""
    out: list[str] = []
    for title, lines in sections:
        out.append(f"[{title}]")
        out.extend(lines)
        out.append("")
    return "\n".join(out).rstrip()


def parse_edit_value(text: str, op: EditOp) -> float | tuple[float, ...]:
    """Parse the value field for an edit operation."""
    stripped = text.strip()
    if op == EditOp.CLAMP:
        lo, hi = (part.strip() for part in stripped.split(","))
        return (float(lo), float(hi))
    if op == EditOp.ZERO:
        return 0.0
    if op == EditOp.MASK:
        number = int(stripped)      # the token to hide, counted from 1
        if number < 1:
            raise ValueError("tokens are counted from 1")
        return float(number)
    return float(stripped)


_VALUE_HINTS = {EditOp.CLAMP: "low,high", EditOp.MASK: "token number",
                EditOp.ZERO: "no value needed"}


def editable_ops(hit: SphereHit) -> tuple[EditOp, ...]:
    """The edits that make sense for an object."""
    if hit.kind == RowKind.HEAD:
        return (EditOp.ZERO, EditOp.SCALE, EditOp.MASK)   # a whole output vector, not a number
    if hit.kind == RowKind.TOKEN:
        return ()
    ops = (EditOp.SET, EditOp.ZERO, EditOp.SCALE, EditOp.ADD, EditOp.CLAMP)
    return ops + (EditOp.FREEZE,) if hit.kind == RowKind.RESIDUAL else ops


def build_edit(
    hit: SphereHit,
    op: EditOp,
    value: float | tuple[float, ...],
    lifetime: Lifetime,
    created_at,
    label: str = "",
) -> EditRecord:
    """Build the EditRecord that changes a picked object itself.

    It applies where the executor writes the object: one neuron's activation,
    one head's output, or one channel of the stream leaving that layer. FREEZE
    pins the channel in every layer, at both of each layer's writes. MASK stops
    a head from reading token number ``value``.
    """
    if op not in editable_ops(hit):
        raise ValueError(f"cannot {op.name.lower()} {hit.name}")
    number = int(hit.index[0])
    if op == EditOp.FREEZE:
        tensor, index = "residual", (number,)
    elif op == EditOp.MASK:
        token = int(value)
        tensor, index = f"act.blk.{hit.layer}.attention", (number, token - 1)
        value, label = 0.0, label or f"Mask token {token} from {hit.name}"
    elif hit.kind == RowKind.HEAD:
        tensor, index = f"act.blk.{hit.layer}.head", (number, slice(None))
    else:
        stream = "residual" if hit.kind == RowKind.RESIDUAL else "ffn"
        tensor, index = f"act.blk.{hit.layer}.{stream}", (number,)
    if not label:
        target = f"channel {number} in every layer" if op == EditOp.FREEZE else hit.name
        label = f"{op.name.title()} {target}"
    return EditRecord(
        tensor=tensor, index=index, op=op, value=value, scope=EditScope.ACTIVATION,
        lifetime=lifetime, label=label, created_at=created_at,
        original_value=float(hit.value))


class InspectorPanel:
    """Qt panel rendering the inspector report for the current selection.

    Constructed lazily so this module is importable without PySide6 (the pure
    report functions above are what the tests exercise).
    """

    def __init__(self, gguf: "GGUFFile | None" = None, parent=None) -> None:
        from PySide6.QtWidgets import (
            QComboBox, QHBoxLayout, QLabel, QLineEdit, QPlainTextEdit,
            QPushButton, QVBoxLayout, QWidget,
        )

        self.gguf = gguf
        self.stepper = None
        self.record: PassRecorder | None = None
        self.current_hit: SphereHit | None = None   # for an arc, its head
        self.current_arc: Arc | None = None
        self.on_fly = None        # callable()
        self.on_dossier = None    # callable()
        self.on_apply = None      # callable(hit, op, value, lifetime)
        self.on_undo = None       # callable()
        self.on_redo = None
        self.on_revert = None

        widget = QWidget(parent)
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(8, 8, 8, 8)
        self._title = QLabel("Inspector — click a sphere or an arc")
        self._title.setStyleSheet("font-weight: bold;")
        self._body = QPlainTextEdit()
        self._body.setReadOnly(True)
        from PySide6.QtGui import QFont
        font = QFont("Monospace")
        font.setStyleHint(QFont.StyleHint.TypeWriter)
        self._body.setFont(font)
        title_row = QHBoxLayout()
        title_row.addWidget(self._title, 1)
        self.fly_button = QPushButton("Fly to it (F)")
        self.fly_button.setToolTip(
            "center it, with everything that flows in and out of it;\n"
            "any View button goes back")
        self.fly_button.setEnabled(False)
        self.fly_button.clicked.connect(lambda: self.on_fly and self.on_fly())
        self.dossier_button = QPushButton("Dossier")
        self.dossier_button.setToolTip("all that is measured about this neuron or head")
        self.dossier_button.setEnabled(False)
        self.dossier_button.clicked.connect(lambda: self.on_dossier and self.on_dossier())
        title_row.addWidget(self.dossier_button)
        title_row.addWidget(self.fly_button)
        layout.addLayout(title_row)
        layout.addWidget(self._body)

        # edit bar
        self._edit_row = QHBoxLayout()
        self.op_combo = QComboBox()
        self.op_combo.currentIndexChanged.connect(self._op_changed)
        self.value_edit = QLineEdit()
        self.value_edit.setPlaceholderText("value")
        self.value_edit.setMinimumWidth(80)
        self.value_edit.setMaximumWidth(140)
        from .scope_selector import LifetimeSelector
        self.lifetime_selector = LifetimeSelector()
        self.apply_button = QPushButton("Apply edit")
        self.apply_button.setEnabled(False)
        self.apply_button.clicked.connect(self._apply_clicked)
        self._edit_row.addWidget(QLabel("Edit:"))
        self._edit_row.addWidget(self.op_combo)
        self._edit_row.addWidget(self.value_edit)
        self._edit_row.addWidget(self.lifetime_selector.widget)
        self._edit_row.addWidget(self.apply_button)
        layout.addLayout(self._edit_row)

        history_row = QHBoxLayout()
        self.undo_button = QPushButton("Undo (Ctrl+Z)")
        self.redo_button = QPushButton("Redo")
        self.revert_button = QPushButton("Revert all")
        self.undo_button.clicked.connect(lambda: self.on_undo and self.on_undo())
        self.redo_button.clicked.connect(lambda: self.on_redo and self.on_redo())
        self.revert_button.clicked.connect(lambda: self.on_revert and self.on_revert())
        history_row.addWidget(self.undo_button)
        history_row.addWidget(self.redo_button)
        history_row.addWidget(self.revert_button)
        layout.addLayout(history_row)

        self.widget = widget

    def set_stepper(self, stepper, record: PassRecorder | None = None) -> None:
        self.stepper = stepper
        self.record = record

    def trace(self, hit: SphereHit) -> ObjectTrace | None:
        """What flows in and out of an object (``None`` for tokens)."""
        if hit.kind not in _TRACED or self.stepper is None or self.record is None:
            return None
        return trace_object(self.stepper, self.record, _TRACED[hit.kind],
                            hit.layer, hit.index[0])

    def show_hit(self, hit: SphereHit) -> None:
        """Show an object; calling it again refreshes the values."""
        self._leave_arc()
        self.current_hit = hit
        self.fly_button.setEnabled(True)
        self.dossier_button.setEnabled(hit.kind in (RowKind.FFN, RowKind.HEAD))
        self._offer_ops(hit)
        text = inspector_text(inspector_sections(
            hit, self.gguf, self.stepper, self.trace(hit), self.record))
        self._set_report(hit.name, text)

    def show_arc(self, arc: Arc, head: SphereHit, sections: list[Section]) -> None:
        """Show an attention arc; the edit bar then acts on its head.

        Mask is offered first, filled in with the token the arc reads.
        """
        self.current_hit, self.current_arc = head, arc
        self.fly_button.setEnabled(True)
        self.dossier_button.setEnabled(True)
        self._offer_ops(head)
        self.op_combo.setCurrentIndex(self.op_combo.findData(EditOp.MASK))
        self._op_changed()
        self._set_report(arc.name, inspector_text(sections))

    def _leave_arc(self) -> None:
        if self.current_arc is not None:
            self.current_arc = None
            self.value_edit.clear()      # it held the arc's token number

    def _op_changed(self) -> None:
        op = self.op_combo.currentData()
        self.value_edit.setPlaceholderText(_VALUE_HINTS.get(op, "value"))
        if self.current_arc is not None:
            self.value_edit.setText(
                str(self.current_arc.key_token + 1) if op == EditOp.MASK else "")

    def _set_report(self, title: str, text: str) -> None:
        self._title.setText(title[0].upper() + title[1:])
        if text != self._body.toPlainText():
            scroll = self._body.verticalScrollBar().value()
            self._body.setPlainText(text)
            self._body.verticalScrollBar().setValue(scroll)

    def _offer_ops(self, hit: SphereHit) -> None:
        """List the edits this object supports, keeping the chosen one."""
        ops = editable_ops(hit)
        if ops != tuple(self.op_combo.itemData(i) for i in range(self.op_combo.count())):
            chosen = self.op_combo.currentData()
            self.op_combo.clear()
            for op in ops:
                self.op_combo.addItem(op.name.title(), op)
            if chosen in ops:
                self.op_combo.setCurrentIndex(ops.index(chosen))
        self.apply_button.setEnabled(bool(ops))

    def clear(self) -> None:
        self._leave_arc()
        self.current_hit = None
        self.apply_button.setEnabled(False)
        self.fly_button.setEnabled(False)
        self.dossier_button.setEnabled(False)
        self._title.setText("Inspector — click a sphere or an arc")
        self._body.setPlainText("")

    def _apply_clicked(self) -> None:
        if self.current_hit is None or self.on_apply is None:
            return
        op = self.op_combo.currentData()
        try:
            value = parse_edit_value(self.value_edit.text(), op)
        except ValueError:
            return  # leave the field for the user to fix
        self.on_apply(self.current_hit, op, value,
                      self.lifetime_selector.lifetime)
