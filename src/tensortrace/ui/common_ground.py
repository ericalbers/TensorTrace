"""The Common ground tab: this model's latent space against another model's."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (
    QFileDialog, QHBoxLayout, QLabel, QListWidget, QPushButton, QSizePolicy, QSplitter,
    QVBoxLayout, QWidget,
)

from tensortrace.analysis.common_ground import Match, compare_models, match, read_both
from tensortrace.analysis.words import neighbor_map
from tensortrace.gguf import GGUFFile
from tensortrace.scene import head_color

from .latent_space import read_word_file
from .views import INK, MUTED, WORD, Canvas, heat_image

if TYPE_CHECKING:
    from .shell import TensorTraceShell

_MOST_DRAWN = 160           # words on the shared map; more would only overlap


def layer_name(depth: int) -> str:
    return "embedding" if depth == 0 else f"layer {depth - 1}"


class _Grid:
    """Every layer of A against every layer of B."""

    def __init__(self, owner: "CommonGroundTab") -> None:
        self.owner = owner
        self.canvas = Canvas(self)
        self._area = QRectF()

    def paint(self, painter: QPainter, width: int, height: int) -> None:
        owner = self.owner
        if owner.found is None:
            return
        grid = owner.found.relations
        left, bottom, top = 58, 56, 42
        self._area = area = QRectF(left, top, max(width - left - 12, 10),
                                   max(height - bottom - top, 10))
        low, high = float(grid.min()), float(grid.max())    # they differ by little
        painter.drawImage(area, heat_image(((grid - low) / max(high - low, 1e-9))[::-1]))
        w, h = area.width() / grid.shape[1], area.height() / grid.shape[0]

        def middle(a, b):
            return QPointF(area.left() + (b + 0.5) * w, area.bottom() - (a + 0.5) * h)
        painter.setPen(QPen(WORD, 2))
        steps = [middle(a, b) for a, b in enumerate(owner.found.path)]
        for one, two in zip(steps, steps[1:]):
            painter.drawLine(one, two)
        painter.setPen(QPen(INK, 2))
        painter.drawEllipse(middle(*owner.shown.depths), 7, 7)
        painter.setPen(INK)
        painter.drawText(QRectF(0, 2, width, top - 4), Qt.AlignmentFlag.AlignCenter,
                         "Do both find the same words alike?\nLighter is more; click a pair of "
                         "layers")
        painter.setPen(MUTED)
        for depth in range(0, grid.shape[0], max(1, int(np.ceil(16 / h)))):
            painter.drawText(QRectF(0, middle(depth, 0).y() - 8, left - 6, 16),
                             Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                             "embed" if depth == 0 else str(depth - 1))
        for depth in range(0, grid.shape[1], max(1, int(np.ceil(44 / w)))):
            painter.drawText(QRectF(middle(0, depth).x() - 24, area.bottom() + 2, 48, 16),
                             Qt.AlignmentFlag.AlignCenter,
                             "embed" if depth == 0 else str(depth - 1))
        painter.drawText(QRectF(0, height - 38, width, 36), Qt.AlignmentFlag.AlignCenter,
                         f"across: {owner.names[1]}\nup: {owner.names[0]}")

    def _pair(self, at: QPointF) -> tuple[int, int] | None:
        if self.owner.found is None or not self._area.contains(at):
            return None
        rows, columns = self.owner.found.relations.shape
        a = int((self._area.bottom() - at.y()) / self._area.height() * rows)
        b = int((at.x() - self._area.left()) / self._area.width() * columns)
        return min(a, rows - 1), min(b, columns - 1)

    def describe(self, at: QPointF) -> str:
        pair = self._pair(at)
        if pair is None:
            return ""
        return (f"{self.owner.names[0]} {layer_name(pair[0])}\n{self.owner.names[1]} "
                f"{layer_name(pair[1])}\nrelations agree: {self.owner.found.relations[pair]:+.2f}")

    def clicked(self, at: QPointF) -> None:
        pair = self._pair(at)
        if pair is not None:
            self.owner.compare_pair(pair)


class _Shared:
    """Words of both models in one space: A's translated (dot), B's own (ring)."""

    def __init__(self, owner: "CommonGroundTab") -> None:
        self.owner = owner
        self.canvas = Canvas(self)
        self._spots = np.zeros((0, 2))

    def paint(self, painter: QPainter, width: int, height: int) -> None:
        owner = self.owner
        if owner.points is None:
            painter.setPen(MUTED)
            painter.drawText(QRectF(20, 0, width - 40, height),
                             Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
                             owner.busy or "Open a second model to see what both have in common")
            return
        points = owner.points
        low, high = points.min(axis=0), points.max(axis=0)
        size = np.array([width - 90, height - 70]) / np.maximum(high - low, 1e-9)
        self._spots = (points - (low + high) / 2) * size + np.array([width / 2, height / 2 + 16])
        count = len(owner.drawn)
        groups = [g for g in dict.fromkeys(owner.found.groups) if g]
        metrics = painter.fontMetrics()
        taken: list[QRectF] = []
        for i, word in enumerate(owner.drawn):
            group = owner.found.groups[word]
            shade = QColor(*head_color(groups.index(group))) if group else MUTED
            a, b = QPointF(*self._spots[i]), QPointF(*self._spots[count + i])
            painter.setPen(QPen(shade, 1))
            painter.drawLine(a, b)
            painter.setBrush(shade)
            painter.drawEllipse(a, 3, 3)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawEllipse(b, 4.5, 4.5)
            text = owner.found.words[word]
            box = QRectF(b.x() + 7, b.y() - metrics.height() / 2,
                         metrics.horizontalAdvance(text) + 4, metrics.height())
            if box.right() < width and not any(box.intersects(t) for t in taken):
                taken.append(box)
                painter.drawText(box, Qt.AlignmentFlag.AlignVCenter, text)
        painter.setPen(INK)
        painter.drawText(QRectF(0, 2, width, 38), Qt.AlignmentFlag.AlignCenter,
                         f"● {owner.names[0]}, translated    ○ {owner.names[1]}\n"
                         "a dot in its ring: the word lands in the right place")

    def describe(self, at: QPointF) -> str:
        if self.owner.points is None or not len(self._spots):
            return ""
        far = np.hypot(self._spots[:, 0] - at.x(), self._spots[:, 1] - at.y())
        i = int(np.argmin(far))
        if far[i] > 12:
            return ""
        count = len(self.owner.drawn)
        word, shown = self.owner.drawn[i % count], self.owner.shown
        near = shown.target @ shown.placed[word]
        lines = [f"{self.owner.found.words[word]}, translated, is nearest to:"]
        lines += [f"{near[j]:+.2f}  {self.owner.found.words[j]}"
                  for j in np.argsort(-near)[:5]]
        return "\n".join(lines)

    def clicked(self, _at: QPointF) -> None:
        pass


class CommonGroundTab:
    """Owns the tab; jobs run on the shell's worker."""

    def __init__(self, shell: "TensorTraceShell") -> None:
        self.shell = shell
        self.found = None
        self.shown: Match | None = None         # the pair of layers on the shared map
        self.names = ("", "")
        self.other = ""                         # path of the second model
        self.text_file = ""
        self.points: np.ndarray | None = None   # A's drawn words, then B's
        self.drawn: list[int] = []
        self.busy = ""
        self._states: tuple | None = None
        self._build()

    def _build(self) -> None:
        self.widget = QWidget()
        outer = QVBoxLayout(self.widget)
        outer.setContentsMargins(6, 4, 6, 4)
        header = QHBoxLayout()
        outer.addLayout(header)
        self.open_button = QPushButton("Compare with model...")
        self.open_button.clicked.connect(lambda: self.open())
        self.words_button = QPushButton("Use words")
        self.words_button.setToolTip("compare single words: those in the Latent space tab's "
                                     "list, and common ones that both models know")
        self.words_button.clicked.connect(lambda: self.use_text(""))
        self.text_button = QPushButton("Use running text...")
        self.text_button.setToolTip("compare on a text file of 300 words or more: "
                                    "shows whether the models also use context alike")
        self.text_button.clicked.connect(lambda: self.use_text(None))
        self.stop_button = QPushButton("Stop")
        self.stop_button.clicked.connect(self.shell.stop_job)
        for button in (self.open_button, self.words_button, self.text_button, self.stop_button):
            header.addWidget(button)
        self.message = QLabel()
        self.message.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        header.addWidget(self.message, 1)
        split = QSplitter(Qt.Orientation.Horizontal)
        outer.addWidget(split, 1)
        self.grid, self.shared = _Grid(self), _Shared(self)
        split.addWidget(self.grid.canvas)
        split.addWidget(self.shared.canvas)
        side = QWidget()
        column = QVBoxLayout(side)
        column.setContentsMargins(4, 0, 0, 0)
        self.report = QLabel("Finds out how far two models share an understanding: do they "
                             "find the same words alike, and can one's vectors be translated "
                             "into the other's? They can differ in size, layers and tokens. "
                             "It takes about a minute for small models.")
        self.report.setWordWrap(True)
        self.report.setTextFormat(Qt.TextFormat.RichText)
        column.addWidget(self.report)
        self.list = QListWidget()
        self.list.setWordWrap(True)
        column.addWidget(self.list, 1)
        split.addWidget(side)
        split.setSizes([330, 420, 260])
        self.sync()

    def say(self, text: str) -> None:
        self.message.setText("  " + text)
        self.message.setToolTip(text)

    def sync(self) -> None:
        busy = self.shell.job_running
        self.open_button.setEnabled(not busy)
        for button in (self.words_button, self.text_button):
            button.setEnabled(not busy and bool(self.other))
        self.stop_button.setEnabled(busy)

    def _job(self, what: str, work, done) -> None:
        def finished(result, error: str) -> None:
            self.busy = ""
            self.say(error)
            if not error:
                done(result)
            self._draw()
        if self.shell.run_job(what, work, finished):
            self.busy = what + "..."
        else:
            self.say("something is still running: stop or pause it, then try again")
        self.sync()
        self._draw()

    def _draw(self) -> None:
        self.grid.canvas.update()
        self.shared.canvas.update()

    # ------------------------------------------------------------ measuring

    def open(self, path: str | None = None) -> None:
        if path is None:
            path, _ = QFileDialog.getOpenFileName(
                self.widget, "Second model", str(Path(self.shell.gguf.path).parent),
                "Models (*.gguf)")
        if path:
            self.other = path
            self.measure()

    def use_text(self, path: str | None) -> None:
        if path is None:
            path, _ = QFileDialog.getOpenFileName(
                self.widget, "Running text", "", "Text (*.txt *.md);;All files (*)")
            if not path:
                return
        self.text_file = path
        self.measure()

    def measure(self) -> None:
        """Read both models, then compare them. The weights are the files' own:
        edits and surgeries are left out."""
        shell, other = self.shell, self.other
        try:
            text = read_word_file(self.text_file) if self.text_file else ""
            if self.text_file and not text.strip():
                raise ValueError(f"{Path(self.text_file).name} is empty")
        except (OSError, ValueError) as exc:
            self.say(str(exc))
            return
        own = shell.latent.words.toPlainText()

        def work(progress, stop):
            with GGUFFile(other) as second:
                a, b, words, groups, passages = read_both(
                    shell.gguf, second, shell.tokenizer, shell.tokenizer_for(second), own, text,
                    stop=stop, progress=progress)
                name = second.name
            found = compare_models(a, b, words, groups, passages, stop, progress)
            parts = np.arange(len(words)) if passages is None else np.unique(
                passages, return_inverse=True)[1]
            return (a, b, parts), found, name, *self._arrange(found, found.best, stop)

        def done(result) -> None:
            self._states, self.found, name, self.drawn, self.points = result
            self.names = shell.gguf.name, name
            self.shown = self.found.best
            self._report()
        self._job("comparing the models", work, done)

    def compare_pair(self, depths: tuple[int, int]) -> None:
        """Show another pair of layers on the shared map."""
        a, b, parts = self._states
        found = self.found

        def work(_progress, stop):
            pair = match(a[:, depths[0]], b[:, depths[1]], depths, parts)
            return pair, *self._arrange(found, pair, stop)

        def done(result) -> None:
            self.shown, self.drawn, self.points = result
            self._report()
        self._job("translating between two layers", work, done)

    @staticmethod
    def _arrange(found, pair: Match, stop) -> tuple[list[int], np.ndarray]:
        """Which words to draw, and where: both models' on one map."""
        rows = [i for i, g in enumerate(found.groups) if g] or list(range(len(found.words)))
        rows = [rows[i] for i in np.unique(
            np.linspace(0, len(rows) - 1, min(_MOST_DRAWN, len(rows))).astype(int))]
        return rows, neighbor_map(np.concatenate([pair.placed[rows], pair.target[rows]]),
                                  stop=stop)

    # ------------------------------------------------------------- reporting

    def _report(self) -> None:
        found, shown = self.found, self.shown
        a, b = (layer_name(d) for d in shown.depths)
        lines = [f"<b>{self.names[0]}</b> {a}, translated to <b>{self.names[1]}</b> {b}:",
                 f"<b>{shown.rate:.0%}</b> of {len(found.words):,} words land nearest to "
                 "themselves. Each was left out when its map was made."]
        if shown is found.best:
            lines.append(f"A map from spelling alone reaches {found.spelling:.0%}, and pairs "
                         f"that were mixed up {found.shuffled:.1%}.")
            if found.occurrence is not None:
                lines.append(f"Among repeats of the same word, the right one is found "
                             f"{found.occurrence[0]:.0%} of the time ({found.occurrence[1]:.0%} "
                             "by chance): only context tells them apart.")
        lines.append(f"Word-to-word similarities agree by {found.relations[shown.depths]:+.2f} "
                     "(1 is the same picture).")
        self.report.setText("<br>".join(lines))
        self.list.clear()
        if shown is found.best:
            for name, size, rate in found.by_group():
                self.list.addItem(f"{name}: {rate:.0%} of {size} match")
            for word, rank, near in found.hardest(25):
                self.list.addItem(f"“{word}” lands on “{near}” (itself is number {rank})")
