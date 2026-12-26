"""The flat views beside the 3-D scene: vectors, words by layer, attention.

Each shows the recording on the timeline at the current moment. They only
display and report clicks as ``on_seek(token position, layer)``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING
from weakref import WeakKeyDictionary

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import (
    QAbstractItemView, QComboBox, QHBoxLayout, QLabel, QLineEdit, QSlider, QSpinBox, QTableWidget,
    QTableWidgetItem, QToolTip, QVBoxLayout, QWidget,
)

from tensortrace.analysis.latent import path, project, similarity, unit
from tensortrace.analysis.trails import MOST, Trail
from tensortrace.exec.ops import attention_shares

from .token_strip import chip_text

if TYPE_CHECKING:
    from tensortrace.analysis import RecordingDiff
    from tensortrace.exec import Recording

SURFACE = QColor("#191919")
INK, MUTED, GRID = QColor("#efefef"), QColor("#9c9c9c"), QColor("#4a4a4a")
#: The shown run, the run it is compared with, and predicted words.
SHOWN, OTHER, WORD = QColor("#3987e5"), QColor("#d95926"), QColor("#d28e05")
#: Pushes along a path, by what made them; None is everything not drawn by itself.
PUSHES = {"head": QColor("#a98be8"), "ffn": WORD, "sequence": QColor("#4fb3a5"),
          None: QColor("#8a8a8a")}
_RAMP = [QColor(c) for c in ("#191919", "#0e3d7e", "#1b64be", "#338ced", "#84b9f3", "#cce3fd")]


def _ramp_table() -> np.ndarray:
    stops = np.array([[c.red(), c.green(), c.blue()] for c in _RAMP], dtype=float)
    at = np.linspace(0, len(stops) - 1, 256)
    return np.stack([np.interp(at, range(len(stops)), stops[:, i]) for i in range(3)],
                    axis=1).astype(np.uint8)


_TABLE = _ramp_table()


def ramp_color(share: float) -> QColor:
    return QColor(*map(int, _TABLE[int(np.clip(share, 0, 1) * 255)]))


def heat_image(values: np.ndarray) -> QImage:
    """Values from 0 to 1 as an image, one pixel each; NaN is background."""
    shades = _TABLE[(np.clip(np.nan_to_num(values), 0, 1) * 255).astype(int)]
    shades = np.ascontiguousarray(shades)
    height, width = values.shape
    return QImage(shades.data, width, height, 3 * width,
                  QImage.Format.Format_RGB888).copy()


@dataclass
class Moment:
    """What the timeline shows."""

    recording: "Recording"
    position: int                       # current token
    layer: int                          # last layer reached, -1 before the first
    diff: "RecordingDiff | None" = None  # set while comparing; the recording is B

    @property
    def n_layers(self) -> int:
        return len(self.recording.model["layers"])

    @property
    def shown_layer(self) -> int:
        return min(max(self.layer, 0), self.n_layers - 1)

    @property
    def finished(self) -> int | None:
        """The current token if its pass is complete, or the last one before it."""
        return next((p for p in range(self.position, -1, -1) if self.recording.complete(p)), None)

    def name(self, position: int) -> str:
        return chip_text(self.recording.tokens[position][1])


class Canvas(QWidget):
    """A painted area that asks its owner to draw, and passes on the mouse."""

    def __init__(self, owner) -> None:
        super().__init__()
        self.owner = owner
        self.setMouseTracking(True)
        self.setMinimumSize(120, 90)

    def paintEvent(self, _event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), SURFACE)
        self.owner.paint(painter, self.width(), self.height())
        painter.end()

    def mousePressEvent(self, event) -> None:  # noqa: N802
        self._pressed = self._last = event.position()
        self._dragged = False

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        at = event.position()
        if event.buttons() & Qt.MouseButton.LeftButton:
            self._dragged |= (at - self._pressed).manhattanLength() > 4
            if self._dragged and hasattr(self.owner, "dragged"):
                self.owner.dragged(at - self._last)
            self._last = at
            return
        text = self.owner.describe(at)
        if text:
            QToolTip.showText(event.globalPosition().toPoint(), text, self)
        else:
            QToolTip.hideText()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if not self._dragged:
            self.owner.clicked(event.position())

    def wheelEvent(self, event) -> None:  # noqa: N802
        if hasattr(self.owner, "zoomed"):
            self.owner.zoomed(event.angleDelta().y())


class _View:
    """Shared frame: a header row, a layer slider, and the moment shown."""

    def __init__(self) -> None:
        self.on_seek = None              # callable(token position, layer)
        self.moment: Moment | None = None
        self.widget = QWidget()
        self._outer = QVBoxLayout(self.widget)
        self._outer.setContentsMargins(6, 4, 6, 4)
        self.header = QHBoxLayout()
        self._outer.addLayout(self.header)

    def _add_layer_slider(self) -> None:
        self.header.addWidget(QLabel("Layer:"))
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setFixedWidth(280)      # or a long note beside it squeezes it to nothing
        self.slider.setPageStep(1)          # a click beside the handle: one layer
        self.slider.setToolTip("moves the timeline to this layer of the current token;\n"
                               "click beside the handle, or press the arrow keys, for one layer")
        self.slider.valueChanged.connect(self._slide)
        self.header.addWidget(self.slider)
        self.layer_label = QLabel()
        self.layer_label.setMinimumWidth(24)
        self.header.addWidget(self.layer_label)

    def _sync_slider(self) -> None:
        self.slider.blockSignals(True)
        self.slider.setEnabled(self.moment is not None)
        if self.moment is not None:
            self.slider.setRange(0, self.moment.n_layers - 1)
            self.slider.setValue(self.moment.shown_layer)
            self.layer_label.setText(str(self.moment.shown_layer))
        self.slider.blockSignals(False)

    def _slide(self, layer: int) -> None:
        """Go to a layer: of the last finished token, if this one has not got there."""
        m = self.moment
        if m is None:
            return
        run, position = m.recording, m.position
        if (m.finished is not None and not run.complete(position)
                and run.events[run.end_of(position)].point.layer < layer):
            position = m.finished
        self._seek(position, layer)
        self._sync_slider()             # the handle never stays where nothing is shown

    def _seek(self, position: int, layer: int) -> None:
        if self.on_seek is not None:
            self.on_seek(position, layer)


def _short(push) -> str:
    return {"head": f"head {push.index}", "ffn": f"neuron {push.index}",
            "sequence": "sequence table"}[push.kind]


class VectorView(_View):
    """Hidden states as points and arrows, flattened to three dimensions."""

    def __init__(self) -> None:
        super().__init__()
        self.words = None      # callable(token ids) -> output directions, or None
        self.mode = QComboBox()
        self.mode.addItem("paths through the layers", "paths")
        self.mode.addItem("one layer's step", "step")
        self.mode.addItem("vectors at one layer", "arrows")
        self.mode.setToolTip("paths: each token's vector, layer after layer\n"
                             "one layer's step: what each neuron and head added there\n"
                             "vectors: all tokens at the current layer, with the "
                             "directions of the likeliest next words")
        self.scale = QComboBox()
        self.scale.addItem("direction only", "unit")
        self.scale.addItem("with length", "raw")
        self.scale.setToolTip("the first token's vector is often ten times longer than "
                              "the rest, which hides them when lengths are shown")
        self.header.addWidget(QLabel("Show:"))
        self._given: Moment | None = None        # where the timeline is
        self.mode.currentIndexChanged.connect(lambda: self.show_moment(self._given))
        self.scale.currentIndexChanged.connect(self.refresh)
        for combo in (self.mode, self.scale):
            self.header.addWidget(combo)
        self.count = QSpinBox()
        self.count.setRange(0, MOST)
        self.count.setValue(8)
        self.count.setSpecialValueText("off")
        self.count.setToolTip("how many neurons and heads to draw along the path in each\n"
                              "layer, strongest first; all others together are one gray piece")
        self.count.valueChanged.connect(self._count_changed)
        self.mode.currentIndexChanged.connect(lambda: self.on_trails and self.on_trails())
        self.header.addWidget(QLabel("Trails:"))
        self.header.addWidget(self.count)
        self._add_layer_slider()
        self.header.addStretch(1)
        self.typed = None                   # WordPaths shown in place of the run
        self._typed_at = (0, 0)             # word, layer
        self.on_typed = None                # callable(text): words were entered, or cleared
        self.on_word = None                 # callable(number): another of them was clicked
        self.word_edit = QLineEdit()
        self.word_edit.setPlaceholderText("the run, or type: Plant, Animal")
        self.word_edit.setFixedWidth(240)
        self.word_edit.setClearButtonEnabled(True)
        self.word_edit.setToolTip(
            "Enter one or more words, with commas between, to see their vectors and what\n"
            "built them, compared with the average word. No run is needed.\n"
            "Clear the box to go back to the run.")
        self.word_edit.returnPressed.connect(
            lambda: self.on_typed and self.on_typed(self.word_edit.text()))
        self.word_edit.textChanged.connect(
            lambda text: self.show_typed(None) if self.typed and not text else None)
        second = QHBoxLayout()
        second.addWidget(QLabel("Words:"))
        second.addWidget(self.word_edit)
        self.note = QLabel()                # it is long
        self.note.setWordWrap(True)
        second.addWidget(self.note, 1)
        self._outer.addLayout(second)
        self.canvas = Canvas(self)
        self._outer.addWidget(self.canvas, 1)
        self._turn, self._tilt, self._zoom = 0.6, 0.35, 1.0
        self._fit = None
        self._fit_key: tuple = ()
        self._reach = 1.0
        self._lines: list[dict] = []     # what is drawn, in fitted coordinates
        self._spots: list[tuple[QPointF, dict, int]] = []
        self.on_part = None              # callable(kind, layer, index): one was clicked
        self._progress = ""              # of finding the trails
        self.on_trails = None            # callable(): more or fewer are wanted
        self.trails: WeakKeyDictionary = WeakKeyDictionary()    # recording -> {position: trails}
        self._drawn: list[tuple[Trail, np.ndarray]] = []        # with their fitted points
        self._pieces: list[tuple[QPointF, QPointF, Trail, int]] = []    # on screen
        self._picked: tuple | None = None                       # (kind, layer, index)

    # -------------------------------------------------------------- trails

    @property
    def missing(self) -> int | None:
        """The token whose trails are wanted but not worked out yet."""
        m = self.moment
        if (m is None or not self.count.value() or self.mode.currentData() == "arrows"
                or not m.recording.complete(m.position)
                or m.position in self.trails.get(m.recording, {})):
            return None
        return m.position

    def say(self, text: str) -> None:
        """Where the picture will be, how far the work on it is."""
        self._progress = text
        self.canvas.update()

    def _count_changed(self) -> None:
        self.refresh()
        if self.on_trails is not None:
            self.on_trails()

    def _reached(self) -> list[Trail]:
        """The current token's trails, as far as the timeline has come."""
        m = self.moment
        if not self.count.value():
            return []
        return [trail for trail in self.trails.get(m.recording, {}).get(m.position, [])
                if trail.layer <= m.layer]

    # ------------------------------------------------------------- content

    def show_typed(self, paths) -> None:
        """Show typed words (``WordPaths``), or the run again with ``None``."""
        self.typed = paths
        if paths is not None:
            self._typed_at = (0, len(paths.model["layers"]) - 1)
        self.show_moment(self._given)
        if paths is None and self.on_trails is not None:
            self.on_trails()                # the run's may be missing

    def _seek(self, position: int, layer: int) -> None:
        if self.typed is None:
            super()._seek(position, layer)
            return
        other = position != self._typed_at[0]
        self._typed_at = (position, max(layer, 0))
        self.show_moment(self._given)
        if other and self.on_word is not None:
            self.on_word(position)

    @property
    def _last(self) -> int:
        """The last token to draw: the current one, but all of typed words."""
        return self.moment.position if self.typed is None else len(self.typed.starts) - 1

    def show_moment(self, moment: Moment | None) -> None:
        self._given = self.moment = moment
        if self.typed is not None:
            self.moment = Moment(self.typed, *self._typed_at)
        elif (moment is not None and self.mode.currentData() == "step"
                and moment.finished not in (None, moment.position)):
            # what moved a vector is known only once its token is finished
            self.moment = Moment(moment.recording, moment.finished, moment.n_layers - 1,
                                 moment.diff)
        self._sync_slider()
        self.refresh()

    def refresh(self) -> None:
        self._lines, self._drawn = [], []
        step = self.mode.currentData() == "step"
        self.scale.setEnabled(not step)
        self.note.clear()
        if self.moment is not None:
            if step:
                self._build_step()
            else:
                self._build()
        self.canvas.update()

    def _build_step(self) -> None:
        """One layer's step by itself, in the directions that show it best."""
        m = self.moment
        layer = m.shown_layer
        known = self.trails.get(m.recording, {}).get(m.position, [])
        trail = next((t for t in known if t.layer == layer), None) if self.count.value() else None
        if trail is None:
            return
        points = trail.points(self.count.value())
        key = (id(m.recording), m.position, layer, "step")
        self._fit = project(points, like=self._fit if key == self._fit_key else None)
        self._fit_key = key
        fitted = self._fit(points)
        self._reach = float(np.abs(fitted).max()) or 1.0
        self._drawn = [(trail, fitted)]
        ends = np.stack([trail.start, trail.end])
        self._lines = [dict(points=fitted[[0, -1]], layers=np.array([layer - 1, layer]),
                            full=ends, color=SHOWN, label=f"after layer {layer}",
                            position=m.position, front=True, a_side=False)]
        behind = ("" if m is self._given else
                  f"“{m.name(m.position)}” against the average word · " if self.typed else
                  f"token {m.position + 1} {m.name(m.position)}, the last finished one · ")
        self.note.setText(f"{behind}the pieces drawn make up {1 - trail.rest(self.count.value()):.0%} "
                          f"of this step · this picture keeps {self._fit.kept:.0%} of it")

    def _build(self) -> None:
        m = self.moment
        raw = self.scale.currentData() == "raw"
        arrows = self.mode.currentData() == "arrows"
        shape = (lambda v: v) if raw else unit
        done = sum(1 for p in range(len(m.recording.starts)) if m.recording.complete(p))
        fitted = range(max(done, m.position + 1))
        paths = {p: path(m.recording, p) for p in fitted}
        others = {}
        if m.diff is not None:
            others = {q: path(m.diff.a, p) for p, q in m.diff.pairs if q in paths}
        layer = m.shown_layer
        words = []
        if arrows and self.words is not None and m.position in m.recording.top:
            top = m.recording.top[m.position][:3]
            directions = self.words([i for i, _, _ in top])
            if directions is not None:
                size = 1.0
                if raw:
                    size = float(np.nanmedian(np.linalg.norm(
                        [v[layer + 1] for v in paths.values()], axis=1)))
                words = [(chip_text(text), chance, vector * size) for (_, text, chance), vector
                         in zip(top, unit(directions))]

        pool = [v[layer + 1:layer + 2] if arrows else v
                for v in (*paths.values(), *others.values())]
        pool = np.concatenate(pool + [w[None] for *_, w in words])
        pool = shape(pool[np.isfinite(pool[:, 0])])
        if not len(pool):
            return
        key = (id(m.recording), id(m.diff), arrows, raw)
        self._fit = project(pool, centered=not arrows,
                            like=self._fit if key == self._fit_key else None)
        self._fit_key = key
        self._reach = float(np.abs(self._fit(pool)).max()) or 1.0
        if not arrows:
            # each point is what the stream would be with only those pushes added
            self._drawn = [(trail, self._fit(shape(trail.points(self.count.value()))))
                           for trail in self._reached()]
        self.note.setText(("against the average word · " if self.typed else "")
                          + f"this picture keeps {self._fit.kept:.0%} of the differences · "
                          "drag to turn, wheel to zoom, click to go there")

        def add(vectors, position, color, label, front, a_side=False):
            layers = np.arange(-1, len(vectors) - 1)
            seen = np.isfinite(vectors[:, 0])
            if position == m.position:
                seen &= layers <= m.layer
            if arrows:
                seen &= layers == layer
            if seen.any():
                points = self._fit(shape(vectors[seen]))
                self._lines.append(dict(
                    points=points, layers=layers[seen], full=vectors[seen], color=color,
                    label=label, position=position, front=front, a_side=a_side))

        for p in range(self._last + 1):
            if p in others and p != m.position and not np.array_equal(
                    others[p], paths[p], equal_nan=True):
                add(others[p], p, OTHER.darker(170), "", False, True)
            add(paths[p], p, MUTED if p != m.position else SHOWN, m.name(p), p == m.position)
        if m.position in others:
            match = m.diff.a_of[m.position]
            add(others[m.position], m.position, OTHER,
                "A: " + chip_text(m.diff.a.tokens[match][1]), True, True)
        for text, chance, vector in words:
            self._lines.append(dict(
                points=self._fit(vector[None]), layers=None, full=None, color=WORD,
                label=f"→ {text} {chance:.0%}", position=None, front=True, a_side=False))

    # ------------------------------------------------------------- drawing

    def _place(self, points: np.ndarray, width: int, height: int) -> np.ndarray:
        """Fitted coordinates to screen x, y and depth."""
        c, s = np.cos(self._turn), np.sin(self._turn)
        x = points[:, 0] * c + points[:, 2] * s
        z = -points[:, 0] * s + points[:, 2] * c
        c, s = np.cos(self._tilt), np.sin(self._tilt)
        y, z = points[:, 1] * c - z * s, points[:, 1] * s + z * c
        size = 0.42 * min(width, height * 1.3) * self._zoom / self._reach
        return np.stack([width / 2 + x * size, height / 2 - y * size, z], axis=1)

    def paint(self, painter: QPainter, width: int, height: int) -> None:
        self._spots, self._pieces = [], []
        if not self._lines:
            painter.setPen(MUTED)
            painter.drawText(QRectF(0, 0, width, height), Qt.AlignmentFlag.AlignCenter,
                             self._empty())
            return
        arrows = self.mode.currentData() == "arrows"
        axes = self._place(np.vstack([np.zeros(3), np.eye(3) * self._reach * 0.25]),
                           width, height)
        shift = QPointF(46 - axes[0][0], height - 46 - axes[0][1])
        painter.setPen(QPen(GRID, 1))
        for tip in axes[1:]:
            painter.drawLine(QPointF(*axes[0][:2]) + shift, QPointF(*tip[:2]) + shift)
        taken: list[QRectF] = []
        for line in sorted(self._lines, key=lambda one: one["front"]):
            spots = [QPointF(x, y) for x, y, _ in
                     self._place(line["points"], width, height)]
            color, front = line["color"], line["front"]
            painter.setPen(QPen(color, 2 if front else 1))
            if arrows:
                middle = QPointF(width / 2, height / 2)
                painter.drawLine(middle, spots[-1])
                self._arrow_head(painter, middle, spots[-1], color)
            else:
                painter.drawPolyline(QPolygonF(spots))
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(color)
                for i, spot in enumerate(spots):
                    r = 5.0 if i == len(spots) - 1 else 2.5 if front else 1.5
                    painter.drawEllipse(spot, r, r)
                painter.setBrush(Qt.BrushStyle.NoBrush)
            if line["layers"] is not None:
                self._spots += [(spot, line, i) for i, spot in enumerate(spots)]
            self._label(painter, spots[-1], line["label"], front, taken, width, height)
        self._paint_trails(painter, width, height, taken)
        self._legend(painter)

    def _empty(self) -> str:
        if self.moment is None:
            return "Run a prompt to see its vectors"
        if not self.count.value():
            return "Set Trails to 1 or more to see what moved the vector"
        if not self.moment.recording.complete(self.moment.position):
            return "Finish this token to see what moved its vector (F8)"
        return self._progress or "Not worked out yet; the status line below says more"

    def _paint_trails(self, painter, width: int, height: int, taken: list[QRectF]) -> None:
        """The pushes of the layer on the slider clearly, those of others faintly."""
        alone, shown = self.mode.currentData() == "step", self.moment.shown_layer
        # the clear one last, and so on top
        for trail, points in sorted(self._drawn, key=lambda one: one[0].layer == shown):
            spots = [QPointF(x, y) for x, y, _ in self._place(points, width, height)]
            clear = trail.layer == shown
            for i, (a, b) in enumerate(zip(spots, spots[1:])):
                push = trail.pushes[i] if i < len(spots) - 2 else None
                color = QColor(PUSHES[push.kind if push else None])
                picked = push is not None and self._picked == (push.kind, trail.layer, push.index)
                color.setAlpha(255 if clear or picked else 170)
                painter.setPen(QPen(INK if picked else color, 4 if picked else 2 if clear else 1,
                                    Qt.PenStyle.DashLine if push is None else Qt.PenStyle.SolidLine))
                painter.drawLine(a, b)
                if clear:
                    if alone and push is not None:
                        self._arrow_head(painter, a, b, INK if picked else color)
                    self._pieces.append((a, b, trail, i))
                else:
                    self._pieces.insert(0, (a, b, trail, i))
                if alone and push is not None:
                    self._label(painter, (a + b) / 2, f"{_short(push)} {push.share:+.0%}",
                                True, taken, width, height)

    def _arrow_head(self, painter, start, end, color) -> None:
        along = end - start
        size = max(np.hypot(along.x(), along.y()), 1e-6)
        along /= size
        side = QPointF(-along.y(), along.x())
        painter.setBrush(color)
        painter.drawPolygon(QPolygonF([end, end - along * 9 + side * 4,
                                       end - along * 9 - side * 4]))
        painter.setBrush(Qt.BrushStyle.NoBrush)

    def _label(self, painter, spot, text, front, taken, width, height) -> None:
        """Write a label where it covers no other, or leave it to the tooltip."""
        if not text:
            return
        metrics = painter.fontMetrics()
        w, h = metrics.horizontalAdvance(text) + 4, metrics.height()
        right, left = (8, -h / 2), (-w - 8, -h / 2)
        sides = (left, right) if spot.x() < width / 2 else (right, left)   # outward first
        for dx, dy in (*sides, (-w / 2, -h - 7), (-w / 2, 7), (8, -1.6 * h), (8, 0.6 * h)):
            box = QRectF(spot.x() + dx, spot.y() + dy, w, h)
            if (box.left() >= 0 and box.right() <= width and box.top() >= 0
                    and box.bottom() <= height
                    and not any(box.intersects(other) for other in taken)):
                taken.append(box)
                painter.setPen(INK if front else MUTED)
                painter.drawText(box, Qt.AlignmentFlag.AlignCenter, text)
                return

    def _legend(self, painter) -> None:
        entries = [(SHOWN, "current token"), (MUTED, "earlier tokens")]
        if self.typed:
            entries = [(SHOWN, f"“{self.moment.name(self.moment.position)}”"),
                       (MUTED, "other words: click one to see its trails")][:len(self.typed.starts)]
        if any(line["a_side"] for line in self._lines):
            entries.insert(1, (OTHER, "same token in recording A"))
        if any(line["layers"] is None for line in self._lines):
            entries.append((WORD, "likeliest next words"))
        if self._drawn:
            if self.mode.currentData() == "step":
                entries = [(SHOWN, "the whole step")]
            kinds = {push.kind for trail, _ in self._drawn
                     for push in trail.pushes[:self.count.value()]}
            entries += [(PUSHES[kind], text) for kind, text in (
                ("ffn", "added by a neuron"), ("head", "added by a head"),
                ("sequence", "added by the sequence table")) if kind in kinds]
            entries.append((PUSHES[None], "everything else (dashed)"))
        for i, (color, text) in enumerate(entries):
            painter.fillRect(QRectF(10, 13 + i * 18, 14, 3), color)
            painter.setPen(MUTED)
            painter.drawText(QPointF(30, 19 + i * 18), text)

    # --------------------------------------------------------------- mouse

    def _nearest(self, at: QPointF):
        found = min(self._spots, default=None, key=lambda s: (
            (s[0] - at).manhattanLength(), not s[1]["front"]))
        return found if found and (found[0] - at).manhattanLength() < 14 else None

    def _piece_at(self, at: QPointF):
        """The push under the mouse, unless a point of the path is nearer."""
        best, near = None, 6.0
        for a, b, trail, i in self._pieces:     # clear ones come last and win ties
            along, to = b - a, at - a
            size = QPointF.dotProduct(along, along)
            share = np.clip(QPointF.dotProduct(to, along) / size, 0, 1) if size else 0.0
            off = to - along * float(share)
            away = float(np.hypot(off.x(), off.y()))
            if away <= near:
                best, near = (trail, i), away
        point = self._nearest(at)
        if best is None or (point is not None and (point[0] - at).manhattanLength() < 5):
            return None
        return best

    def _describe_piece(self, trail: Trail, i: int) -> str:
        count = min(self.count.value(), len(trail.pushes))
        if i >= count:
            return (f"everything else in layer {trail.layer}\n"
                    f"{trail.rest(count):+.0%} of the layer's step, in many small pieces")
        push = trail.pushes[i]
        text = (f"layer {trail.layer} {_short(push)}\n{push.share:+.0%} of the layer's step"
                + (", against it" if push.share < 0 else "")
                + f"\nlength {np.linalg.norm(push.vector):.1f}")
        return text + ("" if push.kind == "sequence" else "\nclick for its dossier, F to fly to it")

    def describe(self, at: QPointF) -> str:
        piece = self._piece_at(at)
        if piece is not None:
            return self._describe_piece(*piece)
        found = self._nearest(at)
        if found is None:
            return ""
        _, line, i = found
        m, layer = self.moment, int(line["layers"][i])
        vector, position = line["full"][i], line["position"]
        where = "embedding" if layer < 0 else f"after layer {layer}"
        side = "A, " if line["a_side"] else ""
        name = (f"“{m.name(position)}”" if self.typed else
                f"{side}token {position + 1} {line['label'] or m.name(position)}")
        text = (f"{name}, {where}\n"
                f"length {np.linalg.norm(vector):.1f}")
        peers = [(p, path(m.recording, p)[layer + 1]) for p in range(self._last + 1)
                 if line["a_side"] or p != position]
        peers = [(p, v) for p, v in peers if np.isfinite(v[0])]
        if peers:
            likeness = similarity(vector, np.stack([v for _, v in peers]))
            for j in np.argsort(-likeness)[:3]:
                p = peers[j][0]
                text += (f"\n{likeness[j]:+.2f} similar to "
                         + ("" if self.typed else f"token {p + 1} ") + m.name(p))
        return text

    def clicked(self, at: QPointF) -> None:
        piece = self._piece_at(at)
        if piece is not None:
            trail, i = piece
            push = trail.pushes[i] if i < min(self.count.value(), len(trail.pushes)) else None
            if push is None or push.kind == "sequence":
                self._seek(self.moment.position, trail.layer)
                return
            if self.typed is None and self.moment is not self._given:      # the dossier tells about the timeline's token
                self._seek(self.moment.position, trail.layer)
            self._picked = (push.kind, trail.layer, push.index)
            self.canvas.update()
            if self.on_part is not None:
                self.on_part(*self._picked)
            return
        found = self._nearest(at)
        if found is not None:
            self._seek(found[1]["position"], int(found[1]["layers"][found[2]]))

    def dragged(self, by: QPointF) -> None:
        self._turn += by.x() * 0.008
        self._tilt = float(np.clip(self._tilt + by.y() * 0.008, -1.5, 1.5))
        self.canvas.update()

    def zoomed(self, by: int) -> None:
        self._zoom = float(np.clip(self._zoom * 1.0015 ** by, 0.2, 20))
        self.canvas.update()


class WordsView(_View):
    """What the model would say if it stopped after each layer."""

    def __init__(self) -> None:
        super().__init__()
        self.note = QLabel("The likeliest next word if the model stopped after that layer. "
                           "Early layers often point at nothing meaningful.")
        self.note.setWordWrap(True)
        self.header.addWidget(self.note)
        self.table = QTableWidget()
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setStyleSheet("QTableWidget { background: #191919; color: #efefef; "
                                 "gridline-color: #333333; }")
        self.table.verticalHeader().setDefaultSectionSize(22)
        self.table.cellClicked.connect(self._clicked)
        self._outer.addWidget(self.table, 1)
        self._filled: tuple = ()

    @property
    def missing(self) -> list[int]:
        """Complete tokens whose words have not been worked out."""
        if self.moment is None:
            return []
        r = self.moment.recording
        return [p for p in range(len(r.starts)) if r.complete(p) and p not in r.words]

    def show_moment(self, moment: Moment | None) -> None:
        self.moment = moment
        if moment is None:
            self.table.setRowCount(0)
            self.table.setColumnCount(0)
            self._filled = ()
            return
        r, layers = moment.recording, moment.n_layers
        key = (id(r), len(r.starts), len(r.words))
        if key != self._filled:
            self._filled = key
            self.table.clear()
            self.table.setRowCount(layers)
            self.table.setColumnCount(len(r.starts))
            self.table.setVerticalHeaderLabels(
                [f"layer {layers - 1 - row}" for row in range(layers)])
            self.table.setHorizontalHeaderLabels(
                [moment.name(p) for p in range(len(r.starts))])
            for p, words in r.words.items():
                for layer, top in enumerate(words):
                    text, chance = top[0]
                    item = QTableWidgetItem(chip_text(text))
                    item.setBackground(ramp_color(0.5 * chance))
                    item.setToolTip(f"after layer {layer}, token {p + 1}:\n" + "\n".join(
                        f"{chip_text(t)}  {c:.1%}" for t, c in top))
                    self.table.setItem(layers - 1 - layer, p, item)
        self.table.blockSignals(True)
        self.table.setCurrentCell(layers - 1 - moment.shown_layer, moment.position)
        self.table.blockSignals(False)

    def _clicked(self, row: int, column: int) -> None:
        self._seek(column, self.moment.n_layers - 1 - row)


class AttentionView(_View):
    """Every head of a layer: which tokens each token reads."""

    _LEFT, _TOP = 110, 70        # room for names around the enlarged head

    def __init__(self) -> None:
        super().__init__()
        self._add_layer_slider()
        self.note = QLabel("Rows read from columns; brighter is more. "
                           "Click a head to enlarge it, or its name to go back.")
        self.header.addWidget(self.note, 1)
        self.canvas = Canvas(self)
        self._outer.addWidget(self.canvas, 1)
        self.maps = np.zeros((0, 0, 0), dtype=np.float32)    # (heads, tokens, tokens)
        self.head: int | None = None
        self._boxes: list[QRectF] = []

    def show_moment(self, moment: Moment | None) -> None:
        self.moment = moment
        self._sync_slider()
        self.maps = np.zeros((0, 0, 0), dtype=np.float32)
        if moment is not None:
            rows = []
            for p in range(moment.position + 1):
                run = moment.recording.passes(p).get(moment.shown_layer)
                hidden = p == moment.position and moment.layer < moment.shown_layer
                rows.append(None if run is None or hidden else attention_shares(run.attention))
            heads = next((len(r) for r in rows if r is not None), 0)
            self.maps = np.full((heads, len(rows), len(rows)), np.nan, dtype=np.float32)
            for p, row in enumerate(rows):
                if row is not None:
                    self.maps[:, p, :row.shape[1]] = row
        self.canvas.update()

    def paint(self, painter: QPainter, width: int, height: int) -> None:
        self._boxes = []
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, False)
        heads, tokens = self.maps.shape[:2]
        if not heads:
            painter.setPen(MUTED)
            painter.drawText(QRectF(0, 0, width, height), Qt.AlignmentFlag.AlignCenter,
                             "Run at least one layer to see its attention")
            return
        if self.head is not None and self.head < heads:
            self._paint_one(painter, width, height, tokens)
            return
        columns = min(range(1, heads + 1), key=lambda c: -min(
            width / c, height / np.ceil(heads / c) - 18))
        cell = min(width / columns, height / np.ceil(heads / columns) - 18)
        for head in range(heads):
            x = (head % columns) * width / columns + (width / columns - cell) / 2
            y = (head // columns) * (cell + 18)
            box = QRectF(x + 4, y + 18, cell - 8, cell - 8)
            painter.setPen(MUTED)
            painter.drawText(QPointF(box.left(), box.top() - 4), f"head {head}")
            painter.drawImage(box, heat_image(self.maps[head]))
            painter.setPen(QPen(GRID, 1))
            painter.drawRect(box)
            self._boxes.append(box)

    def _paint_one(self, painter, width, height, tokens) -> None:
        side = max(40.0, min(width - self._LEFT - 20, height - self._TOP - 12))
        box = QRectF(self._LEFT, self._TOP, side, side)
        painter.setPen(INK)
        painter.drawText(QPointF(8, 18), f"◂ head {self.head}")
        painter.drawImage(box, heat_image(self.maps[self.head]))
        painter.setPen(QPen(GRID, 1))
        painter.drawRect(box)
        self._boxes = [box]
        step = side / tokens
        every = max(1, int(np.ceil(14 / step)))
        metrics = painter.fontMetrics()
        for p in range(0, tokens, every):
            name = metrics.elidedText(self.moment.name(p), Qt.TextElideMode.ElideRight,
                                      self._LEFT - 12)
            painter.setPen(INK if p == self.moment.position else MUTED)
            painter.drawText(QRectF(0, box.top() + (p + 0.5) * step - 8, self._LEFT - 6, 16),
                             Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, name)
            painter.save()
            painter.translate(box.left() + (p + 0.5) * step + 4, box.top() - 5)
            painter.rotate(-50)
            painter.drawText(QPointF(0, 0), metrics.elidedText(
                self.moment.name(p), Qt.TextElideMode.ElideRight, 80))
            painter.restore()

    def _cell(self, at: QPointF) -> tuple[int, int, int] | None:
        """(head, reading token, read token) under the mouse."""
        for i, box in enumerate(self._boxes):
            if box.contains(at):
                n = self.maps.shape[1]
                row = min(int((at.y() - box.top()) / box.height() * n), n - 1)
                column = min(int((at.x() - box.left()) / box.width() * n), n - 1)
                return (self.head if self.head is not None else i), row, column
        return None

    def describe(self, at: QPointF) -> str:
        cell = self._cell(at)
        if cell is None or not np.isfinite(self.maps[cell]):
            return ""
        head, row, column = cell
        return (f"head {head}: token {row + 1} {self.moment.name(row)} gives "
                f"{self.maps[cell]:.1%}\nto token {column + 1} {self.moment.name(column)}")

    def clicked(self, at: QPointF) -> None:
        cell = self._cell(at)
        if self.head is None:
            self.head = None if cell is None else cell[0]
        elif cell is None:
            self.head = None
        else:
            self._seek(cell[1], self.moment.shown_layer)
            return
        self.canvas.update()
