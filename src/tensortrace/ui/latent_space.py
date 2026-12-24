"""The Latent space tab: many words as vectors, their groups and distances."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView, QApplication, QComboBox, QFileDialog, QHBoxLayout, QHeaderView,
    QLabel, QLineEdit, QListWidget, QListWidgetItem, QPlainTextEdit, QPushButton, QSlider,
    QSizePolicy, QSplitter, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from tensortrace.analysis.latent import project
from tensortrace.analysis.words import (
    MOST_WORDS, STARTER_WORDS, WordVectors, find_groups, neighbor_map, parse_words,
    word_vectors,
)
from tensortrace.scene import head_color

from .views import INK, MUTED, WORD, Canvas

if TYPE_CHECKING:
    from .shell import TensorTraceShell

_ADDED = "added:"           # the line of the list that compared words go to
_FILE_LIMIT = 4_000_000     # bytes
_CELL = 4                   # pixels per cell of the grid that keeps labels apart


def read_word_file(path: str | Path) -> str:
    """The text of a word list, refusing files that cannot be one."""
    path = Path(path)
    if path.stat().st_size > _FILE_LIMIT:
        raise ValueError(f"{path.name} is too large for a word list")
    data = path.read_bytes()
    if b"\0" in data and not data.startswith((b"\xff\xfe", b"\xfe\xff")):
        raise ValueError(f"{path.name} is not a text file")
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16", errors="replace")
    return data.decode("utf-8", errors="replace")


class LatentSpace:
    """Owns the tab; jobs run on the shell's worker."""

    def __init__(self, shell: "TensorTraceShell") -> None:
        self.shell = shell
        self.found: WordVectors | None = None
        self._read_with: tuple = ()             # the surgeries the vectors were read with
        self._named: list[str] = []             # each word's group in the list, or ""
        self._maps: dict[int, np.ndarray] = {}  # by depth, for the words in ``found``
        self._busy = ""
        self._turn, self._tilt = 0.6, 0.35
        self._zoom, self._shift = 1.0, QPointF()
        self._points: np.ndarray | None = None  # what is drawn: (n, 2) or (n, 3)
        self._spots = np.zeros((0, 2))
        self.word_a = self.word_b = ""
        self._group = np.zeros(0, dtype=int)    # -1 is no group
        self._group_names: list[str] = []
        self._picked_group = -1
        self._nearest: list[tuple[str, float]] = []
        self._build()

    # -------------------------------------------------------------- widgets

    def _build(self) -> None:
        self.widget = QWidget()
        outer = QVBoxLayout(self.widget)
        outer.setContentsMargins(6, 4, 6, 4)
        header = QHBoxLayout()
        outer.addLayout(header)
        self.mode = QComboBox()
        self.mode.addItem("map of neighbors", "map")
        self.mode.addItem("3-D picture", "3d")
        self.mode.setToolTip("map: similar words sit together; gaps between groups mean little\n"
                             "3-D: the three directions in which the words differ most")
        self.color = QComboBox()
        self.color.addItem("groups in my list", "named")
        self.color.addItem("groups found by similarity", "found")
        self.layer = QSlider(Qt.Orientation.Horizontal)
        self.layer.setMinimumWidth(110)
        self.layer.setMaximumWidth(200)
        layers = self.shell.desc.n_layers
        if any(roles.is_moe for roles in self.shell.desc.layers):
            layers = 0                          # only embeddings can be read
        self.layer.setRange(0, layers)
        self.layer.setValue(layers // 4)
        self.layer.setEnabled(layers > 0)
        self.layer.setToolTip("how far into the model to look: 0 is the word's embedding;\n"
                              "early-middle layers tend to group words by meaning best")
        self.layer_label = QLabel()
        for item in (QLabel("Show:"), self.mode, QLabel("Color:"), self.color,
                     QLabel("Layers passed:"), self.layer, self.layer_label):
            header.addWidget(item)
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
        split.addWidget(side)
        split.setStretchFactor(0, 1)
        split.setSizes([680, 300])

        row = QHBoxLayout()
        self.edit_a, self.edit_b = QLineEdit(), QLineEdit()
        self.edit_a.setPlaceholderText("wide")
        self.edit_b.setPlaceholderText("food")
        self.compare_button = QPushButton("Compare")
        for item in (self.edit_a, self.edit_b, self.compare_button):
            row.addWidget(item)
        column.addLayout(row)
        self.result = QLabel("Type two words, or click one and Shift-click another.")
        self.result.setWordWrap(True)
        self.result.setMinimumHeight(52)
        column.addWidget(self.result)
        self.model_button = QPushButton("Light up in the 3-D model")
        self.model_button.setToolTip("show which neurons and heads make up the first word's vector")
        column.addWidget(self.model_button)
        self.table = QTableWidget(0, 2)
        self.table.setHorizontalHeaderLabels(["Closest words", "similarity"])
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(20)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setToolTip("click a word to compare it, double-click to go to it")
        column.addWidget(self.table, 3)
        column.addWidget(QLabel("Groups (click one to pick it out):"))
        self.groups = QListWidget()
        column.addWidget(self.groups, 2)
        column.addWidget(QLabel("Words, by line or comma; “group: a, b, c” names a group:"))
        self.words = QPlainTextEdit(STARTER_WORDS)
        column.addWidget(self.words, 2)
        row = QHBoxLayout()
        self.show_button = QPushButton("Show these")
        self.load_button = QPushButton("Load file...")
        self.starter_button = QPushButton("Starter list")
        self.stop_button = QPushButton("Stop")
        for item in (self.show_button, self.load_button, self.starter_button, self.stop_button):
            row.addWidget(item)
        column.addLayout(row)

        self._layer_timer = QTimer(self.widget)     # a moving slider asks only once
        self._layer_timer.setSingleShot(True)
        self._layer_timer.setInterval(150)
        self._layer_timer.timeout.connect(self.refresh)
        self.layer.valueChanged.connect(self._layer_moved)
        self.mode.currentIndexChanged.connect(self._mode_changed)
        self.color.currentIndexChanged.connect(self._regroup)
        self.compare_button.clicked.connect(lambda: self.compare())
        self.model_button.clicked.connect(
            lambda: self.shell.word_light.show(self.edit_a.text() or self.word_a))
        self.edit_a.returnPressed.connect(self.compare)
        self.edit_b.returnPressed.connect(self.compare)
        self.table.cellClicked.connect(lambda r, _c: self.choose(self.word_a, self._listed(r)))
        self.table.cellDoubleClicked.connect(lambda r, _c: self.choose(self._listed(r)))
        self.groups.itemClicked.connect(self._group_clicked)
        self.show_button.clicked.connect(lambda: self.show_words())
        self.load_button.clicked.connect(lambda: self.load())
        self.starter_button.clicked.connect(self._starter)
        self.stop_button.clicked.connect(self.shell.stop_job)
        self._layer_moved()
        self.sync()

    def say(self, text: str) -> None:
        self.message.setText("  " + text)
        self.message.setToolTip(text)

    def sync(self) -> None:
        busy = self.shell.job_running
        for button in (self.show_button, self.load_button, self.starter_button,
                       self.compare_button, self.model_button):
            button.setEnabled(not busy)
        self.stop_button.setEnabled(busy)

    # ---------------------------------------------------------- the words

    def opened(self) -> None:
        """The tab came to the front."""
        if self.found is None:
            self.show_words()
        elif self._stale:
            self.say("the weights changed since: press Show these to read the words again")
        else:
            self.refresh()

    @property
    def _stale(self) -> bool:
        now = self.shell.patch_table.surgeries
        return len(now) != len(self._read_with) or any(
            old is not new for old, new in zip(self._read_with, now))

    def _starter(self) -> None:
        self.words.setPlainText(STARTER_WORDS)
        self.show_words()

    def load(self, path: str | None = None) -> None:
        if path is None:
            path, _ = QFileDialog.getOpenFileName(
                self.widget, "Load words", "", "Word lists (*.txt *.csv *.tsv);;All files (*)")
        if not path:
            return
        try:
            text = read_word_file(path)
        except (OSError, ValueError) as exc:
            self.say(str(exc))
            return
        self.words.setPlainText(text)
        self.show_words()

    def show_words(self, then=None) -> None:
        """Read the vectors of the words in the list, then draw them."""
        listed = parse_words(self.words.toPlainText())
        if not listed:
            self.say("the list is empty")
            return
        cut = len(listed) - MOST_WORDS
        listed = listed[:MOST_WORDS]
        words = [w for w, _ in listed]
        known = None if self._stale else self.found
        gguf, tokenizer = self.shell.gguf, self.shell.tokenizer
        made = tuple(self.shell.patch_table.surgeries)
        table = self.shell.patch_table.surgeries_only()

        def done(found: WordVectors) -> None:
            if self.found is None or found.words != self.found.words or found.average is not (
                    self.found.average):
                self._maps, self._points = {}, None
                self._zoom, self._shift = 1.0, QPointF()
            self.found, self._read_with = found, made
            self._named = [g for _, g in listed]
            self.word_a, self.word_b = (w if w in words else ""
                                        for w in (self.word_a, self.word_b))
            self._regroup()
            self.refresh()
            if cut > 0:
                self.say(f"showing the first {MOST_WORDS:,} words; {cut:,} were left out")
            if then is not None:
                then()
        self._job("reading the words", lambda progress, stop: word_vectors(
            gguf, tokenizer, words, table, stop, progress, known), done)

    def _job(self, what: str, work, done) -> None:
        def finished(result, error: str) -> None:
            self._busy = ""
            if error:
                self.say(error)
                self.canvas.update()
            else:
                self.say("")
                done(result)
            self.sync()
        if self.shell.run_job(what, work, finished):
            self._busy = what
            self.say(what + "...")
            self.canvas.update()
        else:
            self.say("something is still running: stop or pause it, then press Show these")
        self.sync()

    # ----------------------------------------------------------- the picture

    @property
    def depth(self) -> int:
        return self.layer.value()

    def _layer_moved(self) -> None:
        self.layer_label.setText(f"{self.depth} of {self.layer.maximum()}")
        self._layer_timer.start()

    def _mode_changed(self) -> None:
        self._zoom, self._shift = 1.0, QPointF()
        self.refresh()

    def refresh(self) -> None:
        """Bring everything up to date with the words, layer and mode."""
        self._layer_timer.stop()
        if self.found is None:
            return
        if self.color.currentData() == "found":
            self._regroup()
        self._report()
        depth, vectors = self.depth, self.found.at(self.depth)
        if self.mode.currentData() == "3d":
            fit = project(vectors)
            self._points = fit(vectors)
            self.say(f"this picture keeps {fit.kept:.0%} of the differences; "
                     "the similarities use all of them")
        elif depth in self._maps:
            self._points = self._maps[depth]
            self.say("near = similar; gaps between groups mean little")
        elif not self._busy:
            found = self.found
            start = self._points if self._points is not None and (
                self._points.shape == (len(vectors), 2)) else None

            def done(points) -> None:
                if self.found is found:
                    self._maps[depth] = points
                self.refresh()          # the slider may have moved on meanwhile
            self._job("arranging the map",
                      lambda _progress, stop: neighbor_map(vectors, start, stop), done)
        self.canvas.update()

    def _regroup(self) -> None:
        """Assign the group colors, from the list or from similarity."""
        if self.found is None:
            return
        words, named = self.found.words, self._named
        names = [g for g in dict.fromkeys(named) if g]
        if self.color.currentData() == "found":
            count = len(names) if len(names) > 1 else max(2, round((len(words) / 2) ** 0.5))
            self._group, typical = find_groups(self.found.at(self.depth), min(count, 24))
            self._group_names = [f"like “{words[i]}”" for i in typical]
        else:
            self._group = np.array([names.index(g) if g else -1 for g in named])
            self._group_names = names
        self.groups.clear()
        for g, name in enumerate(self._group_names):
            members = [words[i] for i in np.flatnonzero(self._group == g)]
            swatch = QPixmap(12, 12)
            swatch.fill(QColor(*head_color(g)))
            item = QListWidgetItem(swatch, f"{name} ({len(members)}): {', '.join(members[:40])}")
            item.setToolTip(", ".join(members[:200]))
            self.groups.addItem(item)
        self._picked_group = -1
        self.canvas.update()

    def _group_clicked(self, item) -> None:
        row = self.groups.row(item)
        self._picked_group = -1 if row == self._picked_group else row
        if self._picked_group < 0:
            self.groups.clearSelection()
        self.canvas.update()

    def _place(self, width: int, height: int) -> np.ndarray:
        """Screen x and y of every word."""
        points = np.asarray(self._points, dtype=np.float64)
        if points.shape[1] == 3:
            c, s = np.cos(self._turn), np.sin(self._turn)
            x = points[:, 0] * c + points[:, 2] * s
            z = points[:, 2] * c - points[:, 0] * s
            y = points[:, 1] * np.cos(self._tilt) - z * np.sin(self._tilt)
            reach = np.linalg.norm(points, axis=1).max() or 1.0
            size = 0.46 * min(width, height) / reach
            across, up = x * size, y * size
        else:
            low, high = points.min(axis=0), points.max(axis=0)
            size = np.array([width - 110, height - 40]) / np.maximum(high - low, 1e-9)
            across, up = ((points - (low + high) / 2) * np.maximum(size, 1e-3)).T
        return np.stack([width / 2 + self._shift.x() + across * self._zoom,
                         height / 2 + self._shift.y() - up * self._zoom], axis=1)

    def paint(self, painter: QPainter, width: int, height: int) -> None:
        if self.found is None or self._points is None or (
                len(self._points) != len(self.found.words)):
            self._spots = np.zeros((0, 2))
            painter.setPen(MUTED)
            text = self._busy + "..." if self._busy else "Press Show these to see the words"
            painter.drawText(QRectF(0, 0, width, height), Qt.AlignmentFlag.AlignCenter, text)
            return
        words = self.found.words
        self._spots = self._place(width, height)
        a, b = (words.index(w) if w else -1 for w in (self.word_a, self.word_b))
        near = [words.index(w) for w, _ in self._nearest[:5]] if a >= 0 else []
        spot = [QPointF(x, y) for x, y in self._spots]
        painter.setPen(QPen(QColor("#777777"), 1))
        for i in near:
            painter.drawLine(spot[a], spot[i])
        if a >= 0 and b >= 0:
            painter.setPen(QPen(WORD, 2))
            painter.drawLine(spot[a], spot[b])

        first = [i for i in (a, b, *near) if i >= 0]
        rank = {i: n for n, i in reversed(list(enumerate(first)))}
        order = sorted(range(len(words)), key=lambda i: (
            rank.get(i, len(rank)), self._group[i] != self._picked_group, i))
        dim = self._picked_group >= 0
        painter.setPen(Qt.PenStyle.NoPen)
        shades = []
        for i in range(len(words)):
            shade = QColor(*head_color(int(self._group[i]))) if self._group[i] >= 0 else MUTED
            if dim and self._group[i] != self._picked_group and i not in rank:
                shade = QColor(shade.red() // 4, shade.green() // 4, shade.blue() // 4)
            shades.append(shade)
        for i in reversed(order):
            painter.setBrush(shades[i])
            size = 6.0 if i in (a, b) else 3.5
            painter.drawEllipse(spot[i], size, size)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        for i in (a, b):
            if i >= 0:
                painter.setPen(QPen(INK, 2))
                painter.drawEllipse(spot[i], 9, 9)
        self._write(painter, order, set(first), shades, width, height)

    def _write(self, painter, order, bold, shades, width, height) -> None:
        """Words beside their dots, the important ones first, without overlaps.

        The rest have a tooltip, and appear when zoomed in.
        """
        taken = np.zeros((height // _CELL + 2, width // _CELL + 2), dtype=bool)
        dots = np.zeros(taken.shape, dtype=int)
        rows, columns = (self._spots[:, ::-1] // _CELL).T
        seen = ((rows >= 0) & (rows < dots.shape[0])
                & (columns >= 0) & (columns < dots.shape[1]))
        np.add.at(dots, (rows[seen].astype(int), columns[seen].astype(int)), 1)
        metrics = painter.fontMetrics()
        h = metrics.height()
        for i in order:
            x, y = self._spots[i]
            if not (0 <= x < width and 0 <= y < height):
                continue
            text = self.found.words[i]
            if len(text) > 32:
                text = text[:31] + "…"
            w = metrics.horizontalAdvance(text) + 4
            best = None                 # the free place that covers the fewest dots
            for dx, dy in ((7, -h / 2), (-w - 7, -h / 2), (-w / 2, -h - 5), (-w / 2, 5)):
                left, top = x + dx, y + dy
                if left < 0 or top < 0 or left + w > width or top + h > height:
                    continue
                cells = (slice(int(top) // _CELL, int(top + h) // _CELL + 1),
                         slice(int(left) // _CELL, int(left + w) // _CELL + 1))
                covered = int(dots[cells].sum())
                if not taken[cells].any() and (best is None or covered < best[0]):
                    best = covered, cells, QRectF(left, top, w, h)
            if best is not None:
                taken[best[1]] = True
                painter.setPen(INK if i in bold else shades[i])
                painter.drawText(best[2], Qt.AlignmentFlag.AlignCenter, text)

    # --------------------------------------------------------------- mouse

    def _word_at(self, at: QPointF) -> str:
        if not len(self._spots):
            return ""
        far = np.hypot(self._spots[:, 0] - at.x(), self._spots[:, 1] - at.y())
        return self.found.words[int(np.argmin(far))] if far.min() < 14 else ""

    def describe(self, at: QPointF) -> str:
        word = self._word_at(at)
        if not word:
            return ""
        i = self.found.words.index(word)
        text = word
        if self._group[i] >= 0:
            text += f"  ({self._group_names[self._group[i]]})"
        for other, likeness in self.found.closest(word, self.depth)[:5]:
            text += f"\n{likeness:+.2f}  {other}"
        return text

    def clicked(self, at: QPointF) -> None:
        word = self._word_at(at)
        shift = QApplication.keyboardModifiers() & Qt.KeyboardModifier.ShiftModifier
        if shift and word and self.word_a:
            self.choose(self.word_a, word)
        else:
            self.choose(word)           # an empty place clears the choice

    def dragged(self, by: QPointF) -> None:
        if self.mode.currentData() == "3d":
            self._turn += by.x() * 0.008
            self._tilt = float(np.clip(self._tilt + by.y() * 0.008, -1.5, 1.5))
        else:
            self._shift += by
        self.canvas.update()

    def zoomed(self, by: int) -> None:
        before = self._zoom
        self._zoom = float(np.clip(before * 1.0015 ** by, 0.3, 40))
        self._shift *= self._zoom / before          # keep the middle where it is
        self.canvas.update()

    # ----------------------------------------------------------- comparing

    def compare(self) -> None:
        """Compare the two typed words, adding those not in the list yet."""
        a, b = (" ".join(e.text().split()) for e in (self.edit_a, self.edit_b))
        if not a:
            self.say("type a word first")
            return
        if self.found is None or self._stale or not {a, b} - {""} <= set(self.found.words):
            listed = parse_words(self.words.toPlainText())
            here = {w for w, _ in listed}
            new = [w for w in dict.fromkeys((a, b)) if w and w not in here]
            if any(parse_words(_ADDED + w) != [(w, _ADDED[:-1])] for w in new):
                self.say("one word or phrase in each box, please")
                return
            if len(listed) + len(new) > MOST_WORDS:
                self.say(f"the list is full ({MOST_WORDS:,} words): remove some first")
                return
            if new:
                lines = self.words.toPlainText().rstrip().splitlines()
                if lines and lines[-1].startswith(_ADDED):
                    lines[-1] += ", " + ", ".join(new)
                else:
                    lines.append(f"{_ADDED} " + ", ".join(new))
                self.words.setPlainText("\n".join(lines) + "\n")
            self.show_words(then=lambda: self.choose(a, b))
            return
        self.choose(a, b)

    def _listed(self, row: int) -> str:
        return self.table.item(row, 0).text()

    def choose(self, a: str, b: str = "") -> None:
        """Select one word, and maybe a second to compare it with."""
        if self.found is None:
            return
        self.word_a, self.word_b = a, b if b != a else ""
        self.edit_a.setText(a)
        self.edit_b.setText(self.word_b)
        self._report()
        self.canvas.update()

    def _report(self) -> None:
        a, b = self.word_a, self.word_b
        self._nearest = self.found.closest(a, self.depth) if a else []
        self.table.setRowCount(min(len(self._nearest), 50))
        self.table.setHorizontalHeaderLabels([f"Closest to {a}" if a else "Closest words",
                                              "similarity"])
        for row, (word, likeness) in enumerate(self._nearest[:50]):
            for column, text in enumerate((word, f"{likeness:+.2f}")):
                self.table.setItem(row, column, QTableWidgetItem(text))
        if not a:
            self.result.setText("Type two words, or click one and Shift-click another.")
        elif not b:
            self.result.setText(f"<b>{_safe(a)}</b>: Shift-click another word to compare it.")
        else:
            rank = next(i for i, (word, _) in enumerate(self._nearest) if word == b)
            likeness = self._nearest[rank][1]
            self.result.setText(
                f"<b>{_safe(a)}</b> and <b>{_safe(b)}</b>: <b>{likeness:+.2f}</b> similar "
                "(1 the same, 0 like any two words).<br>"
                f"{_safe(b)} is number {rank + 1} of {len(self._nearest)} in closeness "
                f"to {_safe(a)}.")


def _safe(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;")
