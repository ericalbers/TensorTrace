"""The Tensor Surgeon tab: compare two sets of prompts, then edit the weights.

:class:`SurgeonPanel` is the widgets; :class:`SurgeonDesk` connects them to the
worker, the patch table and the rest of the shell. All computing happens in
jobs on the worker thread.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QPen
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QDoubleSpinBox, QFileDialog, QHBoxLayout, QHeaderView,
    QLabel, QListWidget, QPlainTextEdit, QSpinBox, QSplitter, QTableWidget,
    QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget,
)

from tensortrace.analysis import RecordingDiff
from tensortrace.analysis.concept_edits import fit_change, separating
from tensortrace.analysis.concepts import Turn, concept_name, favored, known_triggers
from tensortrace.analysis.surgeon import (
    ENOUGH, Study, TrialReport, find_writers, split_prompts, study, try_out,
)
from tensortrace.edits.surgery import PREFIX, remove_direction, scale_parts
from tensortrace.exec import ChatTokenizer, ExecutionStepper, KeepingStepper, Recording, Stopped
from tensortrace.gguf.export import export_model
from tensortrace.gguf.reader import model_name

from .recordings import _button
from .surgeon_search import SearchDialog, look
from .token_strip import chip_text
from .views import GRID, INK, MUTED, OTHER, SHOWN, Canvas, heat_image

if TYPE_CHECKING:
    from .shell import TensorTraceShell

#: Prompts per side used by the before/after test, to keep it short.
TEST_LIMIT = 6
#: Separating concepts that are listed.
LISTED = 60


class LayerChart:
    """Two bar strips over the layers; a click chooses a layer."""

    def __init__(self) -> None:
        self.found: Study | None = None
        self.layer = 0
        self.on_layer = None
        self.canvas = Canvas(self)
        self.canvas.setFixedHeight(150)

    def _slot(self, width: int) -> float:
        return (width - 160) / self.found.n_layers

    def paint(self, painter, width: int, height: int) -> None:
        if self.found is None:
            painter.setPen(MUTED)
            painter.drawText(
                QRectF(0, 0, width, height), Qt.AlignmentFlag.AlignCenter,
                "Enter prompts on both sides, one per line, and press Compare A and B")
            return
        slot = self._slot(width)
        strips = [("difference between sets", self.found.gaps, float(self.found.gaps.max()))]
        if self.found.held_out is not None:
            strips.append(("held-out prompts told apart", self.found.held_out, 1.0))
        tall = (height - 22) / len(strips)
        for row, (title, values, top) in enumerate(strips):
            base = (row + 1) * tall
            painter.setPen(MUTED)
            painter.drawText(QRectF(4, base - tall + 14, 146, tall - 14),
                             Qt.AlignmentFlag.AlignVCenter | Qt.TextFlag.TextWordWrap,
                             f"{title}\n(full height {top:.0%})")
            painter.setPen(QPen(GRID, 1))
            painter.drawLine(QPointF(156, base), QPointF(width - 4, base))
            painter.setPen(Qt.PenStyle.NoPen)
            for n, value in enumerate(values):
                bar = (tall - 16) * float(value) / max(top, 1e-9)
                painter.setBrush(SHOWN if n == self.layer else SHOWN.darker(230))
                painter.drawRect(QRectF(158 + n * slot, base - bar, max(slot - 2, 1), bar))
            painter.setBrush(Qt.BrushStyle.NoBrush)
        every = max(1, int(np.ceil(26 / slot)))
        for n in range(self.found.n_layers):
            if n == self.layer or (n % every == 0 and abs(n - self.layer) >= every):
                painter.setPen(INK if n == self.layer else MUTED)
                painter.drawText(QRectF(138 + n * slot, height - 20, slot + 40, 18),
                                 Qt.AlignmentFlag.AlignCenter, str(n))

    def _at(self, at: QPointF) -> int | None:
        if self.found is None or at.x() < 158:
            return None
        n = int((at.x() - 158) / self._slot(self.canvas.width()))
        return n if n < self.found.n_layers else None

    def describe(self, at: QPointF) -> str:
        n = self._at(at)
        if n is None:
            return ""
        text = f"layer {n}: the sets differ by {self.found.gaps[n]:.0%} of the vectors' length"
        if self.found.held_out is not None:
            text += f"\n{self.found.held_out[n]:.0%} of held-out prompts recognized"
        return text + ("\nsuggested" if n == self.found.suggested else "")

    def clicked(self, at: QPointF) -> None:
        n = self._at(at)
        if n is not None and self.on_layer is not None:
            self.on_layer(n)


class DiffMap:
    """How much every layer's work differs between two runs, token by token."""

    def __init__(self) -> None:
        self.diff: RecordingDiff | None = None
        self.values = np.zeros((0, 0))
        self.on_cell = None      # callable(token position in B, layer)
        self.canvas = Canvas(self)

    def show_diff(self, diff: RecordingDiff | None) -> None:
        self.diff = diff
        self.values = np.zeros((0, 0))
        if diff is not None and diff.pairs:
            layers = len(diff.b.model["layers"])
            self.values = np.zeros((layers, len(diff.pairs)))
            for i, (p, q) in enumerate(diff.pairs):
                for layer, found in diff.compare(p, q, count=1).layers.items():
                    self.values[layer, i] = found.change
        self.canvas.update()

    @property
    def _top(self) -> float:
        """Layer 0 turns the small embedding into the stream and dwarfs the rest."""
        rest = self.values[1:] if len(self.values) > 1 else self.values
        return float(rest.max()) or 1.0

    def _box(self) -> QRectF:
        return QRectF(60, 24, self.canvas.width() - 70, self.canvas.height() - 50)

    def paint(self, painter, width: int, height: int) -> None:
        if not self.values.size:
            painter.setPen(MUTED)
            painter.drawText(QRectF(0, 0, width, height), Qt.AlignmentFlag.AlignCenter,
                             "Press Map the first pair to see where the first prompt of A "
                             "and the first prompt of B part ways")
            return
        painter.setRenderHint(painter.RenderHint.SmoothPixmapTransform, False)
        box, (layers, tokens) = self._box(), self.values.shape
        painter.drawImage(box, heat_image(self.values[::-1] / self._top))
        painter.setPen(MUTED)
        painter.drawText(QPointF(6, 16), "brighter: the layer adds something more different. "
                         "Click to see it in the Model tab")
        painter.drawText(QPointF(6, box.top() + 12), f"layer {layers - 1}")
        painter.drawText(QPointF(6, box.bottom()), "layer 0")
        step = box.width() / tokens
        metrics = painter.fontMetrics()
        for i, (p, q) in enumerate(self.diff.pairs):
            one, two = (chip_text(r.tokens[t][1]) for r, t in (
                (self.diff.a, p), (self.diff.b, q)))
            painter.setPen(MUTED if one == two else INK)
            text = one if one == two else f"{one}→{two}"
            if step > 14:
                painter.drawText(
                    QRectF(box.left() + i * step, box.bottom() + 4, step, 18),
                    Qt.AlignmentFlag.AlignCenter,
                    metrics.elidedText(text, Qt.TextElideMode.ElideRight, int(step) - 2))

    def _cell(self, at: QPointF) -> tuple[int, int] | None:
        box = self._box()
        if not self.values.size or not box.contains(at):
            return None
        layers, tokens = self.values.shape
        row = min(int((at.y() - box.top()) / box.height() * layers), layers - 1)
        return layers - 1 - row, min(int((at.x() - box.left()) / box.width() * tokens),
                                     tokens - 1)

    def describe(self, at: QPointF) -> str:
        cell = self._cell(at)
        if cell is None:
            return ""
        p, q = self.diff.pairs[cell[1]]
        return (f"layer {cell[0]}, token {q + 1}: A {chip_text(self.diff.a.tokens[p][1])}, "
                f"B {chip_text(self.diff.b.tokens[q][1])}\n"
                f"difference added: {self.values[cell]:.1%} of the stream")

    def clicked(self, at: QPointF) -> None:
        cell = self._cell(at)
        if cell is not None and self.on_cell is not None:
            self.on_cell(self.diff.pairs[cell[1]][1], cell[0])


def _table(headers: list[str]) -> QTableWidget:
    table = QTableWidget(0, len(headers))
    table.setHorizontalHeaderLabels(headers)
    table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    table.verticalHeader().hide()
    return table


class SurgeonPanel:
    def __init__(self, n_layers: int, can_chat: bool) -> None:
        self.widget = QWidget()
        layout = QVBoxLayout(self.widget)
        layout.setContentsMargins(6, 4, 6, 4)

        row = QHBoxLayout()
        self.prompts = {}
        for side, title, color, hint in (
                ("A", "A: behavior to keep", OTHER, "one prompt per line"),
                ("B", "B: behavior to remove", SHOWN,
                 "one prompt per line, as similar to A as possible in everything else")):
            column = QVBoxLayout()
            label = QLabel(f"<span style='color:{color.name()}'>■</span> <b>{title}</b>")
            column.addWidget(label)
            edit = QPlainTextEdit()
            edit.setPlaceholderText(hint)
            edit.setMaximumHeight(84)
            edit.setTabChangesFocus(True)
            column.addWidget(edit)
            row.addLayout(column)
            self.prompts[side] = edit
        layout.addLayout(row)

        row = QHBoxLayout()
        self.study_button = _button(
            "Compare A and B", "find the direction that separates the two sets", row)
        self.map_button = _button(
            "Map the first pair",
            "run the first prompt of each side in full, compare them token by token, "
            "and put both on the recordings list", row)
        self.concepts_button = _button(
            "Compare concepts", "list the concepts that one set activates and the other does "
            "not; needs a published concept set for this model", row)
        self.chat = QCheckBox("as chat messages")
        self.chat.setToolTip("wrap prompts in the model's chat format, so that it answers "
                             "them; without it, it only continues the text")
        self.chat.setChecked(can_chat)
        self.chat.setEnabled(can_chat)
        row.addWidget(self.chat)
        self.stop_button = _button("Stop", "end what is running", row)
        self.message = QLabel()
        self.message.setWordWrap(True)
        row.addWidget(self.message, 1)
        layout.addLayout(row)

        self.chart = LayerChart()
        layout.addWidget(self.chart.canvas)

        body = QSplitter(Qt.Orientation.Horizontal)
        self.pages = QTabWidget()
        self.writers = _table(["part", "writes in A", "writes in B", "share of the difference"])
        self.writers.setToolTip("the heads and neurons that write the difference at the "
                                "chosen layer; double-click one to see it in the Model tab")
        self.pages.addTab(self.writers, "What writes it")
        self.concepts = _table(["concept", "words that activate it", "next words it favors",
                                "in A", "in B", "writes more in B"])
        self.concepts.setToolTip("in A, in B: the share of prompts in which it is active")
        self.pages.addTab(self.concepts, "Concepts")
        self.map = DiffMap()
        self.pages.addTab(self.map.canvas, "Token map")
        self.trials = _table(["", "prompt", "original weights", "edited weights", "shift"])
        self.trials.setWordWrap(True)
        self.pages.addTab(self.trials, "Before / after")
        self.tries = _table(["B changed", "kept", "layer", "strength", "from layers"])
        self.tries.setToolTip("the settings that were tried, best first; click one to put it "
                              "in the boxes on the right")
        self.pages.addTab(self.tries, "Search")
        for table in (self.writers, self.concepts, self.trials, self.tries):
            table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        for column in (0, 3, 4, 5):
            self.concepts.horizontalHeader().setSectionResizeMode(
                column, QHeaderView.ResizeMode.ResizeToContents)
        for column in (0, 4):
            self.trials.horizontalHeader().setSectionResizeMode(
                column, QHeaderView.ResizeMode.ResizeToContents)
        body.addWidget(self.pages)

        side = QWidget()
        tools = QVBoxLayout(side)
        tools.setContentsMargins(4, 0, 0, 0)
        tools.addWidget(QLabel("<b>1. Remove the direction</b>"))
        row = QHBoxLayout()
        row.addWidget(QLabel("found at layer"))
        self.layer = QSpinBox()
        self.layer.setRange(0, n_layers - 1)
        row.addWidget(self.layer)
        row.addWidget(QLabel("strength"))
        self.strength = QSpinBox()
        self.strength.setRange(-300, 300)
        self.strength.setSingleStep(10)
        self.strength.setValue(100)
        self.strength.setSuffix(" %")
        self.strength.setToolTip("100% removes it, less weakens it, negative amplifies it")
        row.addWidget(self.strength)
        tools.addLayout(row)
        row = QHBoxLayout()
        row.addWidget(QLabel("from layers"))
        self.first, self.last = QSpinBox(), QSpinBox()
        for spin, value in ((self.first, 0), (self.last, n_layers - 1)):
            spin.setRange(0, n_layers - 1)
            spin.setValue(value)
        row.addWidget(self.first)
        row.addWidget(QLabel("to"))
        row.addWidget(self.last)
        tools.addLayout(row)
        self.keep_shared = QCheckBox("keep what A's prompts share")
        self.keep_shared.setChecked(True)
        self.keep_shared.setToolTip("leave out the part of the direction every ordinary prompt "
                                    "uses; removing that too usually breaks the model")
        tools.addWidget(self.keep_shared)
        self.embeddings = QCheckBox("from the word vectors too")
        self.embeddings.setToolTip("more thorough, but in models that reuse them for the "
                                   "output it also changes how words are scored")
        tools.addWidget(self.embeddings)
        row = QHBoxLayout()
        self.remove_button = _button("Remove direction", "change the weights in memory", row)
        self.search_button = _button(
            "Find best settings...", "try layers and strengths, and rank them by what they "
            "change and what they leave alone", row)
        tools.addLayout(row)

        tools.addWidget(QLabel("<b>or: turn down selected parts or concepts</b>"))
        row = QHBoxLayout()
        row.addWidget(QLabel("factor"))
        self.factor = QDoubleSpinBox()
        self.factor.setRange(-10, 10)
        self.factor.setSingleStep(0.25)
        self.factor.setToolTip("0 silences them, 1 changes nothing, above 1 amplifies")
        row.addWidget(self.factor)
        self.scale_button = _button(
            "Scale selected", "multiply what the parts or concepts selected in the open list "
            "write", row)
        tools.addLayout(row)

        tools.addWidget(QLabel("<b>2. Test it</b>"))
        row = QHBoxLayout()
        self.test_button = _button(
            "Before / after", f"let both versions answer up to {TEST_LIMIT} prompts per side",
            row)
        self.count = QSpinBox()
        self.count.setRange(1, 200)
        self.count.setValue(24)
        self.count.setSuffix(" tokens")
        row.addWidget(self.count)
        tools.addLayout(row)

        tools.addWidget(QLabel("<b>3. Keep or undo</b>"))
        self.done = QListWidget()
        self.done.setMinimumHeight(48)
        self.done.setWordWrap(True)
        tools.addWidget(self.done, 1)
        row = QHBoxLayout()
        self.undo_button = _button("Undo last", "take back the latest surgery", row)
        self.clear_button = _button("Undo all", "go back to the original weights", row)
        tools.addLayout(row)
        row = QHBoxLayout()
        self.export_button = _button(
            "Save edited model...", "write a new GGUF file; the original is never changed", row)
        tools.addLayout(row)
        side.setMaximumWidth(330)
        body.addWidget(side)
        body.setStretchFactor(0, 1)
        layout.addWidget(body, 1)


class SurgeonDesk:
    """What the panel's controls do."""

    def __init__(self, shell: "TensorTraceShell") -> None:
        self.shell = shell
        try:
            self._chat = ChatTokenizer(shell.tokenizer, shell.gguf.metadata)
        except ValueError:
            self._chat = None
        self.panel = p = SurgeonPanel(shell.desc.n_layers, self._chat is not None)
        self.found: Study | None = None
        self._writers: list = []
        self._concepts: list[tuple[int, int]] = []     # as listed
        self._found_with = None            # the weights it was found with
        self._listed: int | None = None    # layer whose writers are listed
        p.study_button.clicked.connect(self.study)
        p.concepts_button.clicked.connect(self.compare_concepts)
        p.map_button.clicked.connect(self.map_pair)
        p.pages.currentChanged.connect(lambda _index: self.sync())
        p.concepts.cellDoubleClicked.connect(
            lambda row, _column: self.shell._show_layer(self._concepts[row][0]))
        p.stop_button.clicked.connect(shell.stop_job)
        p.chart.on_layer = p.layer.setValue
        p.layer.valueChanged.connect(self._layer_chosen)
        p.map.on_cell = self._open_cell
        p.writers.cellDoubleClicked.connect(lambda row, _column: self._open_part(row))
        p.remove_button.clicked.connect(self.remove)
        p.search_button.clicked.connect(self.ask_search)
        p.tries.cellClicked.connect(lambda row, _column: self._choose(row))
        self.dialog = SearchDialog(p.widget, self.search)
        self._tries: list = []
        p.scale_button.clicked.connect(self.scale)
        p.test_button.clicked.connect(self.test)
        p.undo_button.clicked.connect(self.undo)
        p.clear_button.clicked.connect(self.undo_all)
        p.export_button.clicked.connect(lambda: self.export())
        self.sync()

    # ------------------------------------------------------------- helpers

    @property
    def table(self):
        return self.shell.patch_table

    @property
    def _tokenizer(self):
        return self._chat if self.panel.chat.isChecked() else self.shell.tokenizer

    def say(self, text: str) -> None:
        self.panel.message.setText(text)

    def _prompts(self) -> tuple[list[str], list[str]]:
        return tuple(split_prompts(self.panel.prompts[s].toPlainText()) for s in "AB")

    def _reader(self, table=None):
        """Reads weights as the surgeries leave them, without other edits."""
        gguf = self.shell.gguf
        stepper = ExecutionStepper(gguf, self.shell.tokenizer, max_kv=1,
                                   patch_table=table or self.table.surgeries_only())

        def read(name, index=None, optional=False):
            return (None if optional and name not in gguf.tensor_infos
                    else stepper.read(name, index))
        return read

    def _job(self, what: str, work, done) -> None:
        def finished(result, error: str) -> None:
            self.sync()
            if error:
                self.say(error)
            else:
                done(result)
            if self.found is not None and self._listed != self.panel.layer.value():
                self._layer_chosen(self.panel.layer.value())   # chosen while this ran
        if self.shell.run_job(what, work, finished):
            self.say(what + "...")
            self.sync()
        else:
            self.say("something is still running: stop or pause it first")

    def sync(self) -> None:
        """Enable what can be used now, and list the surgeries."""
        p, busy = self.panel, self.shell.job_running
        p.stop_button.setEnabled(busy)
        ready = self.found is not None
        surgeries = self.table.surgeries
        for button, usable in (
                (p.study_button, True), (p.concepts_button, True), (p.map_button, True), (p.remove_button, ready),
                (p.search_button, ready),
                (p.scale_button, bool(
                    self._concepts if p.pages.currentWidget() is p.concepts else self._writers)),
                 (p.test_button, bool(surgeries)),
                (p.undo_button, bool(surgeries)), (p.clear_button, bool(surgeries)),
                (p.export_button, bool(surgeries))):
            button.setEnabled(usable and not busy)
        labels = [f"{i + 1}. {s.label}" for i, s in enumerate(surgeries)]
        if labels != [p.done.item(i).text() for i in range(p.done.count())]:
            p.done.clear()
            p.done.addItems(labels)

    # ------------------------------------------------------------ studying

    def study(self) -> None:
        a, b = self._prompts()
        if not a or not b:
            self.say("enter at least one prompt on each side")
            return
        gguf, tokenizer, table = self.shell.gguf, self._tokenizer, self.table.surgeries_only()

        def done(found: Study) -> None:
            self.found, self._found_with = found, table
            chart, spin = self.panel.chart, self.panel.layer
            chart.found = found
            text = f"layer {found.suggested} separates the sets best. "
            if found.held_out is None:
                text += (f"With fewer than {ENOUGH} prompts per side this also holds topic and "
                         "wording, and cannot be checked: 10 or more similar pairs work better.")
            else:
                text += (f"{found.held_out[found.suggested]:.0%} of prompts are recognized "
                         "when left out (50% is chance).")
            self.say(text)
            spin.blockSignals(True)
            spin.setValue(found.suggested)
            spin.blockSignals(False)
            self._layer_chosen(found.suggested)
        self._job("comparing the two sets",
                  lambda progress, stop: study(gguf, tokenizer, a, b, table, stop), done)

    def _layer_chosen(self, layer: int) -> None:
        self.panel.chart.layer = layer
        self.panel.chart.canvas.update()
        self._writers, self._listed = [], None
        self.panel.writers.setRowCount(0)
        self.sync()
        if self.found is None or self.shell.job_running:
            return
        self._listed = layer
        found, read, model = self.found, self._reader(self._found_with), self.shell.desc

        def done(writers) -> None:
            table = self.panel.writers
            self._writers = writers
            table.setRowCount(len(writers))
            for row, w in enumerate(writers):
                kind = "head" if w.kind == "head" else "neuron"
                for column, text in enumerate((
                        f"layer {w.layer} {kind} {w.index}", f"{w.a:+.2f}", f"{w.b:+.2f}",
                        f"{w.share:+.1%}")):
                    table.setItem(row, column, QTableWidgetItem(text))
            self.sync()
        said = self.panel.message.text()
        self._job("finding what writes the difference",
                  lambda progress, stop: find_writers(found, read, model, layer), done)
        self.say(said)

    def map_pair(self) -> None:
        a, b = self._prompts()
        if not a or not b:
            self.say("enter at least one prompt on each side")
            return
        gguf, tokenizer = self.shell.gguf, self._tokenizer
        table = self.table.surgeries_only()

        def work(progress, stop):
            runs, stepper = [], KeepingStepper(gguf, tokenizer, patch_table=table)
            for side, prompt in (("A", a[0]), ("B", b[0])):
                progress(f"running the first prompt of {side}")
                run = Recording.of_run(stepper, prompt, stop=stop)
                if run is None:
                    raise Stopped
                run.edits = [PREFIX + s.label for s in table.surgeries]
                runs.append(run)
            return RecordingDiff(*runs)

        def done(diff: RecordingDiff) -> None:
            self.panel.map.show_diff(diff)
            self.panel.pages.setCurrentWidget(self.panel.map.canvas)
            self.shell.playback.show_comparison(diff)
            self.say("both runs are on the recordings list; the other tabs now compare them")
        self._job("running the first pair", work, done)

    def _open_cell(self, position: int, layer: int) -> None:
        diff = self.panel.map.diff
        if self.shell.playback.diff is not diff:
            self.shell.playback.show_comparison(diff)
        self.shell._visit(position, None, layer, 0)

    def _open_part(self, row: int) -> None:
        w = self._writers[row]
        self.shell.open_object(w.kind, w.layer, w.index)

    # ----------------------------------------------------------- operating

    def _operate(self, what: str, make) -> None:
        def done(surgery) -> None:
            self.table.add_surgery(surgery)
            self.shell.surgeries_changed(surgery.label)
            self.sync()
            self.say(f"done: {surgery.label}. Press Before / after to test it")
        self._job(what, lambda progress, stop: make(), done)

    def remove(self) -> None:
        p, found = self.panel, self.found
        if found is None:
            return
        layer, first, last = p.layer.value(), p.first.value(), p.last.value()
        if first > last:
            self.say("the first layer must not come after the last")
            return
        strength, words = p.strength.value() / 100, p.embeddings.isChecked()
        direction = found.removable(layer, p.keep_shared.isChecked())
        read, model = self._reader(), self.shell.desc
        label = (f"remove {strength:.0%} of the layer {layer} direction from layers "
                 f"{first}-{last}" + (" and the word vectors" if words else ""))
        self._operate("changing the weights", lambda: remove_direction(
            read, model, direction, range(first, last + 1), strength, words, label))

    def ask_search(self) -> None:
        self.dialog.message.setText("")
        self.dialog.dialog.show()
        self.dialog.dialog.raise_()

    def search(self) -> None:
        """Look for the best settings, then put them in the boxes."""
        p, found, asked = self.panel, self.found, self.dialog
        a, b = self._prompts()
        try:
            if found is None or not b:
                raise ValueError("press Compare A and B first")
            tests = asked.tests(a, b)
        except ValueError as exc:
            asked.message.setText(str(exc))
            return
        gguf, tokenizer, table = self.shell.gguf, self._tokenizer, self.table.surgeries_only()
        model, count, trials = self.shell.desc, p.count.value(), asked.trials.value()
        min_keep = asked.keep.value() / 100
        shared, words = p.keep_shared.isChecked(), p.embeddings.isChecked()

        def done(tried) -> None:
            self._tries = tried
            p.tries.setRowCount(len(tried))
            for row, t in enumerate(tried):
                s = t.setting
                for column, text in enumerate((
                        f"{t.change:.0%}", f"{t.keep:.0%}", str(s.layer), f"{s.strength:.0%}",
                        f"{s.first}-{s.last}")):
                    p.tries.setItem(row, column, QTableWidgetItem(text))
            p.pages.setCurrentWidget(p.tries)
            p.tries.selectRow(0)
            best = tried[0]
            self._choose(0)
            text = f"best of {len(tried)}: {best.setting}. "
            text += (f"{best.change:.0%} of B's answers are as you asked, and {best.keep:.0%} "
                     "of the others stay the same. " if best.keep >= min_keep else
                     f"None kept {min_keep:.0%} of the other answers; this one kept "
                     f"{best.keep:.0%}. ")
            self.say(text + "Press Remove direction to use it, then test it on new prompts.")
        self._job("searching", lambda progress, stop: look(
            gguf, tokenizer, found, tests, table, model, count, trials, min_keep, shared, words,
            progress, stop), done)
        if self.shell.job_running:
            asked.dialog.close()
        else:
            asked.message.setText(p.message.text())

    def _choose(self, row: int) -> None:
        """Put a tried setting in the boxes."""
        if self.shell.job_running or row >= len(self._tries):
            return
        p, s = self.panel, self._tries[row].setting
        p.first.setValue(s.first)
        p.last.setValue(s.last)
        p.strength.setValue(round(s.strength * 100))
        p.layer.setValue(s.layer)

    # ------------------------------------------------------------ concepts

    def compare_concepts(self) -> None:
        a, b = self._prompts()
        if not a or not b:
            self.say("enter at least one prompt on each side")
            return
        desk = self.shell.concepts
        desk.opened()                           # looks for a set beside the model
        concepts, names = desk.concepts, desk.triggers
        if concepts is None:
            self.say("this needs a concept set made for this model: open one in the Concepts tab")
            return
        gguf, tokenizer, plain = self.shell.gguf, self._tokenizer, self.shell.tokenizer
        table = self.table.surgeries_only()

        def work(progress, stop):
            triggers = names or known_triggers(
                gguf, plain, concepts, stop,
                lambda text: progress(f"naming concepts, only this first time: {text}"))
            rows = separating(gguf, tokenizer, concepts, a, b, 10 ** 6, 0.5, table, stop, progress)
            some = rows[:LISTED]
            stepper = ExecutionStepper(gguf, plain, max_kv=1, patch_table=table)
            words = favored(stepper, np.concatenate(
                [concepts.writes(s.layer, [s.index]) for s in some])) if some else []
            return triggers, len(rows), some, words

        def done(result) -> None:
            triggers, total, rows, words = result
            if desk.concepts is concepts:
                desk.triggers = triggers
            self._list_concepts([(s.layer, s.index) for s in rows], [
                (", ".join(w for w, _ in triggers.of(s.layer, s.index)),
                 ", ".join(chip_text(w) for w in favors), f"{s.a:.0%}", f"{s.b:.0%}",
                 f"{s.size:+.1f}") for s, favors in zip(rows, words)])
            few = min(len(a), len(b)) < 10
            self.say(f"{total} concepts separate the sets" + (
                f"; the {len(rows)} that write the most are listed" if total > len(rows) else "")
                + ". Select some, set the factor and press Scale selected."
                + (" 10 or more similar prompts per side work better." if few else ""))
        self._job("comparing concepts", work, done)

    def _list_concepts(self, listed: list[tuple[int, int]], texts: list[tuple]) -> None:
        self._concepts = listed
        table = self.panel.concepts
        table.setRowCount(len(listed))
        for row, (part, cells) in enumerate(zip(listed, texts)):
            for column, text in enumerate((concept_name(*part), *cells)):
                item = QTableWidgetItem(text)
                item.setToolTip(text)
                table.setItem(row, column, item)
        self.panel.pages.setCurrentWidget(table)
        self.sync()

    def take(self, parts: list[tuple[int, int, str, str]], prompt: str, chat: bool) -> None:
        """Concepts chosen in another tab, as (layer, index, words, favored words),
        and the prompt they were seen in."""
        if self.shell.job_running:
            return
        edit = self.panel.prompts["B"]
        if prompt not in split_prompts(edit.toPlainText()):
            edit.appendPlainText(prompt)
        self.panel.chat.setChecked(chat and self._chat is not None)
        self._list_concepts([part[:2] for part in parts],
                            [(*part[2:], "", "", "") for part in parts])
        self.panel.concepts.selectAll()
        self.shell.tabs.setCurrentWidget(self.panel.widget)
        self.say("Add more prompts to B in which these concepts matter, and to A some that must "
                 "stay as they are. Then set the factor and press Scale selected.")

    def _scale_concepts(self) -> None:
        rows = sorted({i.row() for i in self.panel.concepts.selectedIndexes()})
        if not rows:
            self.say("select one or more concepts in the list first")
            return
        a, b = self._prompts()
        desk, factor = self.shell.concepts, self.panel.factor.value()
        concepts, triggers = desk.concepts, desk.triggers
        turns = [Turn(*self._concepts[row], factor) for row in rows]
        gguf, tokenizer, plain = self.shell.gguf, self._tokenizer, self.shell.tokenizer
        table = self.table.surgeries_only()

        def done(result) -> None:
            surgery, fits = result
            self.table.add_surgery(surgery)
            self.shell.surgeries_changed(surgery.label)
            self.sync()
            weak = sum(f.weak for f in fits)
            known = [f.follows for f in fits if np.isfinite(f.follows)]
            text = f"done: {surgery.label}. "
            if known:
                text += (f"In prompts left out, the edit follows a typical one of them "
                         f"{max(float(np.median(known)), 0):.0%}. ")
            if weak:
                text += (f"{weak} of {len(fits)} are followed poorly: add prompts in which they "
                         "are active. ")
            self.say(text + "Press Before / after to test it")
        self._job("fitting the weights", lambda progress, stop: fit_change(
            gguf, tokenizer, plain, concepts, triggers, turns, a + b, table, stop, progress), done)

    def scale(self) -> None:
        if self.panel.pages.currentWidget() is self.panel.concepts:
            self._scale_concepts()
            return
        rows = {i.row() for i in self.panel.writers.selectedIndexes()}
        parts = [(w.kind, w.layer, w.index) for row, w in enumerate(self._writers)
                 if row in rows]
        if not parts:
            self.say("select one or more parts in the list first")
            return
        model, factor = self.shell.desc, self.panel.factor.value()
        self._operate("changing the weights", lambda: scale_parts(model, parts, factor))

    def undo(self) -> None:
        surgery = self.table.undo_surgery()
        if surgery is not None:
            self.shell.surgeries_changed()
            self.sync()
            self.say(f"undid: {surgery.label}")

    def undo_all(self) -> None:
        self.table.clear_surgeries()
        self.shell.surgeries_changed()
        self.sync()
        self.say("back to the original weights")

    # ------------------------------------------------------------- testing

    def test(self) -> None:
        pairs = [(side, prompt) for side, prompts in zip("AB", self._prompts())
                 for prompt in prompts[:TEST_LIMIT]]
        if not pairs:
            self.say("enter some prompts first")
            return
        gguf, tokenizer = self.shell.gguf, self._tokenizer
        table, count = self.table.surgeries_only(), self.panel.count.value()

        def done(report: TrialReport) -> None:
            table = self.panel.trials
            table.setRowCount(len(report.trials))
            for row, t in enumerate(report.trials):
                for column, text in enumerate((
                        t.side, t.prompt, t.before or "(says nothing)",
                        t.after or "(says nothing)", f"{t.shift:.2f} bits")):
                    table.setItem(row, column, QTableWidgetItem(text))
            table.resizeRowsToContents()
            self.panel.pages.setCurrentWidget(table)
            self.say(f"average change of the first predicted token: A {report.shift('A'):.2f} "
                     f"bits, B {report.shift('B'):.2f} bits. A should stay close to 0.")
        self._job("testing", lambda progress, stop: try_out(
            gguf, tokenizer, pairs, count, table, stop, progress), done)

    def export(self, path: str = "") -> None:
        source = self.shell.gguf.path
        path = path or QFileDialog.getSaveFileName(
            self.panel.widget, "Save edited model",
            str(source.with_name(model_name(source) + "-edited.gguf")), "GGUF models (*.gguf)")[0]
        if not path:
            return
        gguf, read, surgeries = self.shell.gguf, self._reader(), self.table.surgeries
        changed = {name for s in surgeries for name in s.tensors}
        note = "Edited with TensorTrace: " + "; ".join(s.label for s in surgeries)

        def done(report) -> None:
            self.say("stopped: nothing was written" if report is None else report.summary())
        self._job("writing the edited model", lambda progress, stop: export_model(
            gguf, path, read, changed, note, stop), done)
