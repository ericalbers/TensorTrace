"""The Layers & heads tab: what every layer, head and neuron mostly does."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (
    QComboBox, QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QPushButton, QSizePolicy,
    QSplitter, QVBoxLayout, QWidget,
)

from tensortrace.analysis.roles import LOOKS, Roles, survey

from .views import GRID, INK, MUTED, SHOWN, Canvas, ramp_color

if TYPE_CHECKING:
    from .shell import TensorTraceShell

#: What a head mostly looks at: color, legend, and a sentence about it.
#: Colors are for heads that read other tokens, grays for the rest.
LOOK_STYLE = {
    "previous": ("#338ced", "the token before", "reads the token just before the current one"),
    "same": ("#e76624", "the same token earlier",
             "finds an earlier copy of the current token"),
    "followed": ("#00a888", "what followed it last time",
                 "finds where the current token appeared before and reads what came next, "
                 "which lets the model continue a pattern (an “induction head”)"),
    "itself": ("#d8d8d8", "the token itself", "reads mostly the current token itself"),
    "first": ("#6f6f6f", "resting on the first token",
              "parks its attention on the first token: on ordinary text it has little to do"),
    "": ("#333333", "no single habit", "spreads its attention, or looks at something "
                                       "not tested here"),
}
_BARS = (("spelling", "first letter"), ("meaning", "kind of word"), ("settled", "next word"))
_MOST = 200                 # neurons listed at once


class LayerRoles:
    """Owns the tab; the survey runs on the shell's worker."""

    def __init__(self, shell: "TensorTraceShell") -> None:
        self.shell = shell
        self.found: Roles | None = None
        self._read_with: tuple = ()             # the surgeries it was measured with
        self.layer: int | None = None
        self.head: int | None = None
        self._rows: dict[int, QRectF] = {}      # by layer; -1 is the embedding
        self._heads: dict[tuple[int, int], QRectF] = {}
        self._build()

    # -------------------------------------------------------------- widgets

    def _build(self) -> None:
        self.widget = QWidget()
        outer = QVBoxLayout(self.widget)
        outer.setContentsMargins(6, 4, 6, 4)
        header = QHBoxLayout()
        outer.addLayout(header)
        header.addWidget(QLabel("Find:"))
        self.group = QComboBox()
        self.group.addItem("everything", "")
        self.group.setToolTip("pick a kind of word to see which heads and neurons tell it apart")
        self.group.currentIndexChanged.connect(self._changed)
        header.addWidget(self.group)
        self.measure_button = QPushButton("Measure again")
        self.measure_button.clicked.connect(self.measure)
        self.stop_button = QPushButton("Stop")
        self.stop_button.clicked.connect(self.shell.stop_job)
        header.addWidget(self.measure_button)
        header.addWidget(self.stop_button)
        self.message = QLabel()
        self.message.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        header.addWidget(self.message, 1)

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
        self.fly_button = QPushButton("Show this head in the 3-D model")
        self.fly_button.clicked.connect(
            lambda: self.shell.open_object("head", self.layer, self.head))
        column.addWidget(self.fly_button)
        self.list_title = QLabel()
        self.list_title.setWordWrap(True)
        column.addWidget(self.list_title)
        self.list = QListWidget()
        self.list.setWordWrap(True)
        self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.list.itemClicked.connect(self._clicked)
        column.addWidget(self.list, 1)
        split.addWidget(side)
        split.setStretchFactor(0, 1)
        split.setSizes([680, 320])
        self.sync()
        self._fill()

    def say(self, text: str) -> None:
        self.message.setText("  " + text)
        self.message.setToolTip(text)

    def sync(self) -> None:
        busy = self.shell.job_running
        self.measure_button.setEnabled(not busy)
        self.stop_button.setEnabled(busy)

    # ------------------------------------------------------------ measuring

    def opened(self) -> None:
        """The tab came to the front."""
        if self.found is None:
            self.measure()
        elif self._stale:
            self.say("the weights changed since: press Measure again")

    @property
    def _stale(self) -> bool:
        now = self.shell.patch_table.surgeries
        return len(now) != len(self._read_with) or any(
            old is not new for old, new in zip(self._read_with, now))

    def current(self) -> "Roles | None":
        """The survey, if it was made with the weights in use."""
        return None if self.found is None or self._stale else self.found

    def measure(self) -> None:
        shell = self.shell
        made = tuple(shell.patch_table.surgeries)
        table = shell.patch_table.surgeries_only()

        def done(found: Roles | None, error: str) -> None:
            self.say(error)
            if error:
                return
            self.found, self._read_with = found, made
            self.shell.dossier.measured()
            if self.group.count() == 1:
                for name in found.groups:
                    self.group.addItem(name, name)
            self._changed()
        if shell.run_job("measuring the layers", lambda progress, stop: survey(
                shell.gguf, shell.tokenizer, table, stop, progress), done):
            self.sync()
        else:
            self.say("something is still running: pause or stop it, then press Measure again")

    # -------------------------------------------------------------- choosing

    def choose(self, layer: int | None, head: int | None = None) -> None:
        self.layer, self.head = layer, head
        self._changed()

    def _changed(self) -> None:
        self._fill()
        self.canvas.update()

    @property
    def wanted(self) -> str:
        """The kind of word to find, or "" for everything."""
        return self.group.currentData() or ""

    def _fill(self) -> None:
        self.list.clear()
        self.fly_button.setVisible(self.head is not None)
        if self.found is None:
            self.text.setText("Measures what each layer, head and neuron responds to, with "
                              "about 150 sample words and some text. It takes a few seconds.")
            self.list_title.clear()
            return
        self.text.setText(self._head_text() if self.head is not None
                          else self._model_text() if self.layer is None else self._layer_text())
        found = self.found.neurons_of(self.layer, self.wanted)
        where = "in all layers" if self.layer is None else f"in layer {self.layer}"
        kind = f"for <b>{self.wanted}</b> " if self.wanted else "for one group of words "
        more = f" The surest {_MOST} are listed." if len(found) > _MOST else ""
        self.list_title.setText(f"<b>{len(found):,}</b> neurons {kind}{where}, with the words "
                                f"that move each most.{more} Click one to fly to it.")
        for neuron in found[:_MOST]:
            place = "" if self.layer is not None else f"layer {neuron.layer} "
            item = QListWidgetItem(f"{place}neuron {neuron.index}  {neuron.group}: "
                                   f"{', '.join(neuron.words)}")
            item.setToolTip(f"a word of “{neuron.group}” moves it more than another word does "
                            f"{neuron.apart:.0%} of the time (50% is chance)")
            item.setData(Qt.ItemDataRole.UserRole, (neuron.layer, neuron.index))
            self.list.addItem(item)

    def _model_text(self) -> str:
        found = self.found
        counts = found.counts().sum(axis=1)
        settled = np.flatnonzero(found.settled >= 0.5)
        return (
            "<b>The whole model</b> (bottom to top, as text flows through it)<br>"
            f"Neurons for one group of words are most common in layer {int(np.argmax(counts))}. "
            f"The next word is usually settled after layer {int(settled[0]) - 1}: "
            "from there on, the final choice already leads at least half the time.<br>"
            "Click a layer or a head for details.")

    def _layer_text(self) -> str:
        found, layer = self.found, self.layer
        guess = found.chance
        looks = [found.main_look(layer, h) for h in found.heads_of(layer)]
        habits = [f"{looks.count(key)} {LOOK_STYLE[key][1]}"
                  for key in LOOK_STYLE if key in looks]
        return (
            f"<b>Layer {layer}</b>, of what leaves it:<br>"
            f"• the word's first letter can be told {found.spelling[layer + 1]:.0%} of the time "
            f"(guessing: {guess[0]:.0%})<br>"
            f"• the kind of word {found.meaning[layer + 1]:.0%} (guessing: {guess[1]:.0%})<br>"
            f"• the final next word already leads {found.settled[layer + 1]:.0%} of the time<br>"
            f"Heads: {', '.join(habits)}.")

    def _head_text(self) -> str:
        found, layer, head = self.found, self.layer, self.head
        shares = dict(zip(LOOKS, found.looks[layer, head]))
        order = np.argsort(-found.tells[layer, head])[:3]
        told = [f"{found.groups[g]} {found.tells[layer, head, g]:.0%}" for g in order
                if found.tells[layer, head, g] > found.tells_bar]
        lines = "".join(f"<br>• {LOOK_STYLE[key][1]}: {shares[key]:.0%}"
                        for key in ("previous", "itself", "first", "same", "followed"))
        return (
            f"<b>Layer {layer} head {head}</b> {LOOK_STYLE[found.main_look(layer, head)][2]}."
            f"<br>Its attention:{lines}<br>(the last two on a repeated list of random words)<br>"
            + (f"What it writes tells apart: {', '.join(told)} (50% is chance)." if told else
               "What it writes does not clearly tell any kind of word apart."))

    def _clicked(self, item: QListWidgetItem) -> None:
        layer, index = item.data(Qt.ItemDataRole.UserRole)
        self.shell.open_object("ffn", layer, index)
        self.shell._status(f"layer {layer} {item.text().removeprefix(f'layer {layer} ')}")

    # -------------------------------------------------------------- drawing

    def paint(self, painter: QPainter, width: int, height: int) -> None:
        self._rows, self._heads = {}, {}
        if self.found is None:
            painter.setPen(MUTED)
            painter.drawText(QRectF(0, 0, width, height), Qt.AlignmentFlag.AlignCenter,
                             "nothing measured yet")
            return
        found, wanted = self.found, self.wanted
        layers, heads = found.looks.shape[:2]
        line = painter.fontMetrics().height()
        top = 2 * line + 10
        foot = line * 2 + 10
        pitch = max((height - top - foot) / (layers + 1), 3.0)
        name = painter.fontMetrics().horizontalAdvance("embedding") + 10
        rest = width - name - 12
        bar = rest * 0.13
        grid = rest * 0.40
        bars = [name + i * (bar + 8) for i in range(3)]
        left = name + 3 * (bar + 8) + 8
        cell = (grid - 8) / heads
        count_at = left + grid + 4
        count_wide = max(width - count_at - 46, 20)
        counts = (np.array([len(found.neurons_of(i, wanted)) for i in range(layers)]) if wanted
                  else found.counts().sum(axis=1))

        def title(x, wide, text):
            painter.drawText(QRectF(x, 2, wide, 2 * line + 2), int(
                Qt.AlignmentFlag.AlignBottom | Qt.AlignmentFlag.AlignLeft
                | Qt.TextFlag.TextWordWrap), text)
        painter.setPen(INK)
        for x, (_, text) in zip(bars, _BARS):
            title(x, bar + 6, text)
        title(left, grid, f"heads: how well each tells {wanted} apart" if wanted
              else "heads: what each looks at")
        title(count_at, width - count_at, f"neurons for {wanted}" if wanted
              else "neurons for one group of words")

        for layer in range(-1, layers):
            y = top + (layers - 1 - layer) * pitch      # the last layer on top, as in 3-D
            row = QRectF(0, y, width, pitch)
            self._rows[layer] = row
            if layer == self.layer:
                painter.fillRect(row, QColor(255, 255, 255, 28))
            if pitch >= line * 0.8 or layer % 4 == 0 or layer in (-1, layers - 1):
                painter.setPen(MUTED)
                painter.drawText(QRectF(0, y - line, name - 6, pitch + 2 * line), int(
                    Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight),
                    "embedding" if layer < 0 else str(layer))
            thick = min(pitch * 0.62, 12.0)
            middle = y + (pitch - thick) / 2
            for x, (key, _) in zip(bars, _BARS):
                painter.fillRect(QRectF(x, middle, bar, thick), QColor("#262626"))
                share = float(getattr(found, key)[layer + 1])
                painter.fillRect(QRectF(x, middle, bar * share, thick), SHOWN)
            if layer < 0:
                continue
            for head in found.heads_of(layer):
                box = QRectF(left + head * cell + 1, y + 1, max(cell - 2, 1), max(pitch - 2, 1))
                self._heads[layer, head] = box
                if wanted:
                    apart = float(found.tells[layer, head, found.groups.index(wanted)])
                    painter.fillRect(box, ramp_color(0.08 + 0.92 * max(
                        apart - found.tells_bar, 0) / max(1 - found.tells_bar, 1e-6)))
                else:
                    painter.fillRect(box, QColor(LOOK_STYLE[found.main_look(layer, head)][0]))
                if (layer, head) == (self.layer, self.head):
                    painter.setPen(QPen(INK, 2))
                    painter.drawRect(box)
            many = int(counts[layer])
            long = count_wide * many / max(int(counts.max()), 1)
            painter.fillRect(QRectF(count_at, middle, long, thick), SHOWN)
            if pitch >= line * 0.8:
                painter.setPen(MUTED)
                painter.drawText(QPointF(count_at + long + 4, y + pitch / 2 + line * 0.32),
                                 f"{many:,}")

        painter.setPen(QPen(GRID, 1))
        for x, share in zip(bars, (*found.chance, None)):
            if share is not None:                       # what guessing would reach
                painter.drawLine(QPointF(x + bar * share, top),
                                 QPointF(x + bar * share, top + (layers + 1) * pitch))
        self._legend(painter, width, height - foot + 6, line)

    def _legend(self, painter: QPainter, width: int, y: float, line: int) -> None:
        x = 8.0
        entries = ([(ramp_color(0.08).name(), "no better than chance"),
                    (ramp_color(1.0).name(), "always")] if self.wanted
                   else [style[:2] for style in LOOK_STYLE.values()])
        for color, text in entries:
            wide = painter.fontMetrics().horizontalAdvance(text) + line + 18
            if x + wide > width and x > 8:
                x, y = 8.0, y + line + 2
            painter.fillRect(QRectF(x, y + 2, line - 4, line - 4), QColor(color))
            painter.setPen(MUTED)
            painter.drawText(QPointF(x + line + 2, y + line * 0.8), text)
            x += wide

    # ---------------------------------------------------------------- mouse

    def _at(self, at: QPointF) -> tuple[int | None, int | None]:
        for (layer, head), box in self._heads.items():
            if box.contains(at):
                return layer, head
        for layer, row in self._rows.items():
            if layer >= 0 and row.contains(at):
                return layer, None
        return None, None

    def describe(self, at: QPointF) -> str:
        if self.found is None:
            return ""
        layer, head = self._at(at)
        found, wanted = self.found, self.wanted
        if head is not None:
            if wanted:
                apart = found.tells[layer, head, found.groups.index(wanted)]
                return f"layer {layer} head {head}: tells {wanted} apart {apart:.0%} of the time"
            return f"layer {layer} head {head}: {LOOK_STYLE[found.main_look(layer, head)][1]}"
        depth = 0 if self._rows.get(-1, QRectF()).contains(at) else (
            None if layer is None else layer + 1)
        if depth is None:
            return ""
        text = "embedding" if depth == 0 else f"layer {layer}"
        text += "".join(f"\n{label}: {getattr(found, key)[depth]:.0%}" for key, label in _BARS)
        if depth:
            text += f"\nneurons: {len(found.neurons_of(layer, wanted)):,}"
        return text

    def clicked(self, at: QPointF) -> None:
        if self.found is not None:
            layer, head = self._at(at)
            again = (layer, head) == (self.layer, self.head)
            self.choose(*((None, None) if again else (layer, head)))
