"""Inspector panel (phase 7).

Displays everything the user needs to know about a picked object: what it is,
which tensor it maps to, the quantization layout, the exact value, nearby
values in the same slice, the raw block bytes (hex), and — for residual
channels — the contribution to the residual stream.

The report is built by the pure :func:`inspector_sections` function (unit
testable without Qt); :class:`InspectorPanel` renders it in a Qt panel.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from tensortrace.edits import EditOp, EditRecord, EditScope, Lifetime
from tensortrace.scene import RowKind, SphereHit

if TYPE_CHECKING:
    from tensortrace.exec import ExecutionStepper
    from tensortrace.gguf import GGUFFile

Section = tuple[str, list[str]]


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


def inspector_sections(
    hit: SphereHit,
    gguf: "GGUFFile | None",
    stepper: "ExecutionStepper | None" = None,
) -> list[Section]:
    """Build the inspector report as a list of (title, lines) sections."""
    sections: list[Section] = []

    kind_label = {
        RowKind.RESIDUAL: "residual channel",
        RowKind.FFN: "ffn activation",
        RowKind.HEAD: "attention head",
        RowKind.TOKEN: "token",
    }[hit.kind]

    sections.append(("Object", [
        f"  {kind_label} in layer {hit.layer}",
        f"  row: {hit.kind.name.lower()}",
    ]))

    tensor = hit.tensor
    sections.append(("Tensor", [f"  {tensor}"]))

    info = gguf.tensor_infos.get(tensor) if gguf is not None else None
    if info is not None:
        if info.is_quantized:
            quant = (f"  {info.qtype.name} · block {info.block_size} "
                     f"· {info.n_blocks} blocks · {info.n_bytes} bytes")
        else:
            quant = f"  {info.qtype.name} · full precision · {info.n_bytes} bytes"
        sections.append(("Quantization", [quant]))
        sections.append(("Shape", [f"  {str(info.shape)}"]))

    sections.append(("Index", [f"  {hit.index}"]))

    value_color = "+" if hit.value >= 0 else "-"
    sections.append(("Value", [f"  {value_color} {_fmt_value(hit.value)}"]))

    # Nearby values in the source tensor's row (context for the picked
    # element). For 2-D+ tensors the flat index is unraveled and the
    # neighborhood is taken along the last axis of the containing row.
    if gguf is not None and tensor in gguf.tensor_infos and hit.kind != RowKind.TOKEN:
        info = gguf.tensor_infos[tensor]
        flat = hit.index[0]
        values: np.ndarray
        if len(info.shape) >= 2:
            row, col = np.unravel_index(flat, info.shape)[0], np.unravel_index(flat, info.shape)[-1]
            lo = max(0, col - 4)
            hi = min(info.shape[-1], col + 5)
            values = gguf.tensor(tensor).dequantize((row, slice(lo, hi))).reshape(-1)
            base = lo
            marker = col
            title = f"Weight row {row}, columns {lo}..{hi - 1}"
        else:
            lo = max(0, flat - 4)
            hi = min(info.n_elements, flat + 5)
            values = gguf.tensor(tensor).dequantize((slice(lo, hi),)).reshape(-1)
            base = lo
            marker = flat
            title = f"Elements {lo}..{hi - 1}"
        lines = []
        for j, v in enumerate(values):
            mark = ">" if base + j == marker else " "
            lines.append(f"  {mark} [{base + j:>8d}]  {_fmt_value(float(v))}")
        sections.append((title, lines))

    # Raw bytes of the block containing the picked element.
    if gguf is not None and info is not None and info.is_quantized:
        from tensortrace.gguf import dequant

        block = hit.index[0] // info.block_size
        ts = dequant.type_size(info.qtype)
        raw = bytes(gguf.read_tensor_bytes(tensor)[block * ts: (block + 1) * ts])
        sections.append((f"Raw block {block} ({ts} bytes)", [
            *_hex_block(raw).splitlines()]))

    # Residual-stream contribution for residual channels.
    if hit.kind == RowKind.RESIDUAL and stepper is not None:
        residual = stepper.residual
        if residual is not None:
            norm = float(np.linalg.norm(residual))
            share = abs(hit.value) / norm if norm > 0 else 0.0
            sections.append(("Residual contribution", [
                f"  |value|        {abs(hit.value):.6f}",
                f"  stream L2      {norm:.6f}",
                f"  share          {share:.4%}",
            ]))

    if hit.kind == RowKind.HEAD:
        sections.append(("Attention", [
            f"  head {hit.index[0]} of {gguf.tensor_infos[tensor].shape[0] if gguf and tensor in gguf.tensor_infos else '?'} heads"
            if gguf and tensor in gguf.tensor_infos
            else f"  head {hit.index[0]}",
            f"  reach-back weight  {_fmt_value(hit.value)}",
        ]))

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
    if op in (EditOp.ZERO, EditOp.MASK):
        return 0.0
    return float(stripped)


def build_edit(
    gguf: "GGUFFile | None",
    hit: SphereHit,
    op: EditOp,
    value: float | tuple[float, ...],
    lifetime: Lifetime,
    created_at,
    label: str = "",
) -> EditRecord:
    """Build a full EditRecord for a picked object.

    Flat sphere indices are unraveled into full-rank tensor coordinates so
    the patch table's coordinate frames line up with the executor's reads.
    Quantized single-element edits retain the original dequantized value
    and the raw block bytes (exact bake revert, Part II §16). FREEZE edits
    target the residual write choke point instead of a weight tensor.
    """
    if op == EditOp.FREEZE:
        tensor, index = "residual", (int(hit.index[0]),)
        original_value, original_block = None, None
    else:
        tensor = hit.tensor
        info = gguf.tensor_infos.get(tensor) if gguf is not None else None
        if info is not None and len(info.shape) >= 2:
            coords = np.unravel_index(int(hit.index[0]), info.shape)
            index = tuple(int(c) for c in coords)
        else:
            index = (int(hit.index[0]),)
        original_value = None
        if gguf is not None and tensor in gguf.tensor_infos:
            element = gguf.tensor(tensor).dequantize(index)
            original_value = float(np.asarray(element).reshape(-1)[0])
        original_block = None
        if info is not None and info.is_quantized and original_value is not None:
            from tensortrace.gguf import dequant
            ts = dequant.type_size(info.qtype)
            block = int(hit.index[0]) // info.block_size
            original_block = bytes(gguf.read_tensor_bytes(tensor)[block * ts:(block + 1) * ts])
    scope = EditScope.ACTIVATION if tensor == "residual" else EditScope.WEIGHT
    return EditRecord(
        tensor=tensor, index=index, op=op, value=value, scope=scope,
        lifetime=lifetime, label=label, created_at=created_at,
        original_value=original_value, original_block=original_block)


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
        self.current_hit: SphereHit | None = None
        self.on_apply = None      # callable(hit, op, value, lifetime)
        self.on_undo = None       # callable()
        self.on_redo = None
        self.on_revert = None

        widget = QWidget(parent)
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(8, 8, 8, 8)
        self._title = QLabel("Inspector — click a sphere to inspect")
        self._title.setStyleSheet("font-weight: bold;")
        self._body = QPlainTextEdit()
        self._body.setReadOnly(True)
        from PySide6.QtGui import QFont
        font = QFont("Monospace")
        font.setStyleHint(QFont.StyleHint.TypeWriter)
        self._body.setFont(font)
        layout.addWidget(self._title)
        layout.addWidget(self._body)

        # edit bar
        self._edit_row = QHBoxLayout()
        self.op_combo = QComboBox()
        for op in EditOp:
            self.op_combo.addItem(op.name.title(), op)
        self.value_edit = QLineEdit()
        self.value_edit.setPlaceholderText("value (lo,hi for clamp)")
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

    def set_stepper(self, stepper) -> None:
        self.stepper = stepper

    def show_hit(self, hit: SphereHit) -> None:
        self.current_hit = hit
        self.apply_button.setEnabled(True)
        sections = inspector_sections(hit, self.gguf, self.stepper)
        self._title.setText(
            f"Inspector — {hit.tensor} · {hit.kind.name.lower()} · layer {hit.layer}")
        self._body.setPlainText(inspector_text(sections))

    def clear(self) -> None:
        self.current_hit = None
        self.apply_button.setEnabled(False)
        self._title.setText("Inspector — click a sphere to inspect")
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
