"""The Activation patching tab: copy activity between two runs, see what causes the answer."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (
    QCheckBox, QHBoxLayout, QLabel, QLineEdit, QListWidget, QListWidgetItem, QSizePolicy,
    QSplitter, QVBoxLayout, QWidget,
)

from tensortrace.analysis.patching import Patching, patch_activity
from tensortrace.exec import ChatTokenizer

from .recordings import _button
from .token_strip import chip_text
from .views import INK, MUTED, OTHER, Canvas, ramp_color

if TYPE_CHECKING:
    from .shell import TensorTraceShell

_EXAMPLE = ("The capital of France is", "The capital of Germany is")


def effect_color(effect: float) -> QColor:
    """Blue, brighter toward 1; orange where a part works against the answer."""
    if effect >= 0:
        return ramp_color(min(effect, 1.0))
    share, back = min(-effect, 1.0), ramp_color(0.0)
    return QColor(*(int(b + (o - b) * share) for b, o in zip(
        (back.red(), back.green(), back.blue()), (OTHER.red(), OTHER.green(), OTHER.blue()))))


class PatchingTab:
    """Owns the tab; the runs happen on the shell's worker."""

    def __init__(self, shell: "TensorTraceShell") -> None:
        self.shell = shell
        self.found: Patching | None = None
        try:
            self._chat = ChatTokenizer(shell.tokenizer, shell.gguf.metadata)
        except ValueError:
            self._chat = None
        self._streams = self._heads = QRectF()
        self._build()

    def _build(self) -> None:
        self.widget = QWidget()
        outer = QVBoxLayout(self.widget)
        outer.setContentsMargins(6, 4, 6, 4)
        row = QHBoxLayout()
        outer.addLayout(row)
        self.source, self.target = QLineEdit(_EXAMPLE[0]), QLineEdit(_EXAMPLE[1])
        for text, edit, tip in (
                ("Copy from:", self.source, "the prompt whose answer you want to explain"),
                ("into:", self.target, "the same prompt but for a word or two, "
                                       "with a different answer")):
            row.addWidget(QLabel(text))
            edit.setToolTip(tip)
            edit.returnPressed.connect(self.measure)
            row.addWidget(edit, 1)
        row = QHBoxLayout()
        outer.addLayout(row)
        self.measure_button = _button(
            "Copy and compare", "run both prompts, then copy each part's activity over in turn",
            row)
        self.measure_button.clicked.connect(self.measure)
        self.chat = QCheckBox("as chat messages")
        self.chat.setEnabled(self._chat is not None)
        row.addWidget(self.chat)
        self.stop_button = _button("Stop", "end what is running", row)
        self.stop_button.clicked.connect(self.shell.stop_job)
        self.message = QLabel()
        self.message.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        row.addWidget(self.message, 1)

        split = QSplitter(Qt.Orientation.Horizontal)
        outer.addWidget(split, 1)
        self.canvas = Canvas(self)
        split.addWidget(self.canvas)
        side = QWidget()
        column = QVBoxLayout(side)
        column.setContentsMargins(4, 0, 0, 0)
        self.text = QLabel()
        self.text.setWordWrap(True)
        self.text.setTextFormat(Qt.TextFormat.RichText)
        column.addWidget(self.text)
        self.list = QListWidget()
        self.list.setWordWrap(True)
        self.list.itemClicked.connect(
            lambda item: self.shell.open_object(*item.data(Qt.ItemDataRole.UserRole)))
        column.addWidget(self.list, 1)
        split.addWidget(side)
        split.setStretchFactor(0, 1)
        split.setSizes([700, 330])
        self._fill()
        self.sync()

    def say(self, text: str) -> None:
        self.message.setText("  " + text)
        self.message.setToolTip(text)

    def sync(self) -> None:
        busy = self.shell.job_running
        self.measure_button.setEnabled(not busy)
        self.stop_button.setEnabled(busy)

    # ------------------------------------------------------------ measuring

    def measure(self) -> None:
        source, target = self.source.text(), self.target.text()
        if not source or not target:
            self.say("enter a prompt on both sides")
            return
        shell = self.shell
        tokenizer = self._chat if self.chat.isChecked() else shell.tokenizer
        table = shell.patch_table.surgeries_only()

        def done(found: Patching | None, error: str) -> None:
            self.say(error)
            if not error:
                self.found = found
                self._fill()
                self.canvas.update()
        if shell.run_job("copying activity", lambda progress, stop: patch_activity(
                shell.gguf, tokenizer, source, target, table=table, count=40, stop=stop,
                progress=progress), done):
            self.sync()
        else:
            self.say("something is still running: pause or stop it first")

    def _word(self, token: int) -> str:
        return chip_text(self.shell.tokenizer.decode([token]))

    def _fill(self) -> None:
        self.list.clear()
        found = self.found
        if found is None:
            self.text.setText(
                "Which parts <b>cause</b> an answer? Enter two prompts that differ in a word or "
                "two and lead to different answers. The second is run again and again, each time "
                "with one part's activity copied over from the first. If the answer follows, "
                "that part carries what makes the difference.")
            return
        wanted, other = self._word(found.wanted), self._word(found.other)
        skipped = ("" if not found.unpaired else
                   f"<br>{found.unpaired} differing words have no counterpart and were not tried; "
                   "prompts of equal length work better.")
        self.text.setText(
            f"<b>{wanted}</b> instead of <b>{other}</b>: {found.chances[0]:.2%} likely after the "
            f"first prompt, {found.chances[1]:.2%} after the second.<br>An effect of 100% means "
            f"that copying this one part gives the first prompt's full preference. Effects do not "
            f"add up.{skipped}<br><b>Strongest heads and neurons</b> (click one to fly to it):")
        for part in found.parts:
            kind = "head" if part.kind == "head" else "neuron"
            item = QListWidgetItem(f"layer {part.layer} {kind} {part.index}: {part.effect:+.0%}, "
                                   f"{wanted} becomes {part.chance:.2%} likely")
            item.setData(Qt.ItemDataRole.UserRole, (part.kind, part.layer, part.index))
            self.list.addItem(item)

    # -------------------------------------------------------------- drawing

    def paint(self, painter: QPainter, width: int, height: int) -> None:
        found = self.found
        if found is None:
            painter.setPen(MUTED)
            painter.drawText(QRectF(0, 0, width, height), Qt.AlignmentFlag.AlignCenter,
                             "press Copy and compare to try the example")
            return
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        line = painter.fontMetrics().height()
        depths, pairs = found.stream.shape
        layers, heads = found.heads.shape
        name, top, foot = 78.0, line + 12.0, 2.0 * line + 14
        room, tall = width - name - 34, height - top - foot
        left = min(room * 0.42, pairs * 90.0)
        self._streams = QRectF(name, top, left, tall)
        self._heads = QRectF(name + left + 28, top, room - left, tall * layers / depths)
        painter.setPen(INK)
        painter.drawText(QPointF(name, line), "one word's whole state")
        painter.drawText(QPointF(self._heads.left(), line), "one head (last column: all neurons)")
        self._grid(painter, self._streams, found.stream)
        both = np.concatenate([found.heads, found.mlps[:, None]], axis=1)
        self._grid(painter, self._heads, both)
        step = tall / depths
        painter.setPen(MUTED)
        for depth in range(depths):
            if step >= line * 0.8 or depth % 4 == 1 or depth == 0:
                painter.drawText(
                    QRectF(0, top + (depths - 1 - depth) * step - line, name - 6, step + 2 * line),
                    int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight),
                    "word vector" if depth == 0 else f"layer {depth - 1}")
        wide = left / pairs
        for i, (p, q) in enumerate(found.pairs):
            one, two = chip_text(found.source[p]), chip_text(found.target[q])
            text = one if one == two else f"{one}→{two}"
            if wide > 16:
                painter.drawText(QRectF(name + i * wide, top + tall + 3, wide, line + 2),
                                 Qt.AlignmentFlag.AlignCenter, painter.fontMetrics().elidedText(
                                     text, Qt.TextElideMode.ElideRight, int(wide) - 2))
        cell = self._heads.width() / (heads + 1)
        every = max(1, int(np.ceil(22 / cell)))
        for h in range(0, heads, every):
            painter.drawText(QRectF(self._heads.left() + h * cell - 10,
                                    self._heads.bottom() + 3, cell + 20, line + 2),
                             Qt.AlignmentFlag.AlignCenter, str(h))
        y, x = height - line - 2.0, name
        for color, text in ((effect_color(0), "no effect"), (effect_color(1), "the answer follows"),
                            (effect_color(-1), "works against it")):
            painter.fillRect(QRectF(x, y + 2, line - 4, line - 4), color)
            painter.setPen(QPen(MUTED, 1))
            painter.drawRect(QRectF(x, y + 2, line - 4, line - 4))
            painter.drawText(QPointF(x + line + 2, y + line - 4), text)
            x += painter.fontMetrics().horizontalAdvance(text) + line + 24

    @staticmethod
    def _grid(painter: QPainter, box: QRectF, values: np.ndarray) -> None:
        rows, columns = values.shape
        high, wide = box.height() / rows, box.width() / columns
        for row in range(rows):
            for column in range(columns):
                if np.isnan(values[row, column]):        # this layer has fewer heads
                    continue
                painter.fillRect(QRectF(box.left() + column * wide + 0.5,
                                        box.bottom() - (row + 1) * high + 0.5,
                                        max(wide - 1, 1), max(high - 1, 1)),
                                 effect_color(float(values[row, column])))

    def _at(self, at: QPointF) -> tuple[str, int, int] | None:
        """("stream", depth, pair) or ("head", layer, head)."""
        if self.found is None:
            return None
        for kind, box, shape in (
                ("stream", self._streams, self.found.stream.shape),
                ("head", self._heads, (len(self.found.heads), self.found.heads.shape[1] + 1))):
            if box.contains(at):
                row = int((box.bottom() - at.y()) / box.height() * shape[0])
                column = int((at.x() - box.left()) / box.width() * shape[1])
                row, column = min(row, shape[0] - 1), min(column, shape[1] - 1)
                heads = self.found.heads
                missing = (kind == "head" and column < heads.shape[1]
                           and np.isnan(heads[row, column]))
                return None if missing else (kind, row, column)
        return None

    def describe(self, at: QPointF) -> str:
        cell = self._at(at)
        if cell is None:
            return ""
        found, (kind, row, column) = self.found, cell
        if kind == "stream":
            p, q = found.pairs[column]
            where = f"after layer {row - 1}" if row else "in the word vectors"
            return (f"{chip_text(found.target[q])} given the state of "
                    f"{chip_text(found.source[p])} {where}: {found.stream[row, column]:+.0%}")
        if column == found.heads.shape[1]:
            return f"all neurons of layer {row}: {found.mlps[row]:+.0%}"
        return f"layer {row} head {column}: {found.heads[row, column]:+.0%}\nclick to fly to it"

    def clicked(self, at: QPointF) -> None:
        cell = self._at(at)
        if cell is not None and cell[0] == "head" and cell[2] < self.found.heads.shape[1]:
            self.shell.open_object("head", cell[1], cell[2])
