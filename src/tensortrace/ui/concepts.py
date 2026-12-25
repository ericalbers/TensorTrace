"""The Concepts tab: what a prompt activates, in parts more readable than neurons."""

from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QHBoxLayout, QHeaderView, QLabel,
    QLineEdit, QListWidget, QSizePolicy, QSpinBox, QSplitter, QTableWidgetItem, QVBoxLayout,
    QWidget,
)

from tensortrace.analysis.concepts import (
    Active, ConceptRun, ConceptSet, Triggers, Turn, concept_name, favored, find_set,
    known_triggers, read_concepts, try_turns,
)
from tensortrace.exec import ChatTokenizer

from .recordings import _button
from .surgeon import _table
from .token_strip import chip_text

if TYPE_CHECKING:
    from .shell import TensorTraceShell

_SHOWN = 40                 # concepts listed at once
_COLUMNS = ["concept", "activity", "size", "push", "words that activate it",
            "next words it favors"]


class ConceptsTab:
    """Owns the tab; reading and testing happen on the shell's worker."""

    def __init__(self, shell: "TensorTraceShell") -> None:
        self.shell = shell
        self.concepts: ConceptSet | None = None
        self.triggers: Triggers | None = None
        self.run: ConceptRun | None = None
        self.rows: list[Active] = []            # as listed
        self._favors: dict[tuple[int, int], list[str]] = {}
        self._looked = False
        try:
            self._chat = ChatTokenizer(shell.tokenizer, shell.gguf.metadata)
        except ValueError:
            self._chat = None
        self._build()

    def _build(self) -> None:
        self.widget = QWidget()
        outer = QVBoxLayout(self.widget)
        outer.setContentsMargins(6, 4, 6, 4)
        row = QHBoxLayout()
        outer.addLayout(row)
        row.addWidget(QLabel("Prompt:"))
        self.prompt = QLineEdit("The capital of France is")
        self.prompt.returnPressed.connect(self.read)
        row.addWidget(self.prompt, 1)
        self.chat = QCheckBox("as a chat message")
        self.chat.setEnabled(self._chat is not None)
        row.addWidget(self.chat)
        self.read_button = _button("Read concepts", "run the prompt and list what it activates",
                                   row)
        self.read_button.clicked.connect(self.read)
        self.stop_button = _button("Stop", "end what is running", row)
        self.stop_button.clicked.connect(self.shell.stop_job)
        self.set_button = _button("Open concept set...", "a folder with layer_0.safetensors, "
                                  "layer_1.safetensors, ... made for this model", row)
        self.set_button.clicked.connect(self.choose)
        self.message = QLabel()
        self.message.setWordWrap(True)
        self.message.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        outer.addWidget(self.message)

        split = QSplitter(Qt.Orientation.Horizontal)
        outer.addWidget(split, 3)
        self.tokens = QListWidget()
        self.tokens.setToolTip("choose the token whose concepts are listed")
        self.tokens.currentRowChanged.connect(self._list)
        split.addWidget(self.tokens)
        right = QWidget()
        column = QVBoxLayout(right)
        column.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        column.addLayout(row)
        row.addWidget(QLabel("Layer"))
        self.layer = QComboBox()
        self.layer.addItems(["all", *map(str, range(self.shell.desc.n_layers))])
        self.layer.currentIndexChanged.connect(self._list)
        row.addWidget(self.layer)
        row.addWidget(QLabel("strongest by"))
        self.order = QComboBox()
        self.order.addItems(["how much it writes", "push on the answer"])
        self.order.setToolTip("push: what the concept adds directly to the score of the "
                              "predicted word; it counts at the last token")
        self.order.currentIndexChanged.connect(self._list)
        row.addWidget(self.order)
        self.common = QCheckBox("also those active for most words")
        self.common.setToolTip("they are often large, but say little about this prompt")
        self.common.toggled.connect(self._list)
        row.addWidget(self.common)
        self.fit = QLabel()
        row.addWidget(self.fit, 1)
        self.table = _table(_COLUMNS)
        head = self.table.horizontalHeader()
        for n in range(4):
            head.setSectionResizeMode(n, QHeaderView.ResizeMode.ResizeToContents)
        for n in (4, 5):
            head.setSectionResizeMode(n, QHeaderView.ResizeMode.Stretch)
        self.table.itemSelectionChanged.connect(self.sync)
        column.addWidget(self.table, 1)
        split.addWidget(right)
        split.setSizes([150, 850])

        row = QHBoxLayout()
        outer.addLayout(row)
        row.addWidget(QLabel("<b>Test</b> the selected concepts at"))
        self.factor = QDoubleSpinBox()
        self.factor.setRange(-10, 20)
        self.factor.setSingleStep(0.5)
        self.factor.setDecimals(1)
        self.factor.setValue(0)
        self.factor.setSuffix(" x their activity")
        self.factor.setToolTip("0 switches them off, 1 changes nothing, 2 doubles them")
        row.addWidget(self.factor)
        self.count = QSpinBox()
        self.count.setRange(1, 200)
        self.count.setValue(12)
        self.count.setSuffix(" tokens")
        row.addWidget(self.count)
        self.test_button = _button("Test", "answer the prompt with and without this change", row)
        self.test_button.clicked.connect(self.test)
        self.fly_button = _button("Show the layer in 3D", "fly to the layer of the selected "
                                  "concept in the Model tab", row)
        self.fly_button.clicked.connect(self.fly)
        self.edit_button = _button("Edit in Tensor Surgeon", "turn the change into an edit of "
                                   "the weights, which can be saved in a model file", row)
        self.edit_button.clicked.connect(self.edit)
        row.addStretch(1)
        self.answers = _table(["change", "predicted word before", "its chance", "likeliest now",
                               "answer before", "answer now"])
        self.answers.setWordWrap(True)
        head = self.answers.horizontalHeader()
        for n in range(1, 4):
            head.setSectionResizeMode(n, QHeaderView.ResizeMode.ResizeToContents)
        for n in (0, 4, 5):
            head.setSectionResizeMode(n, QHeaderView.ResizeMode.Stretch)
        outer.addWidget(self.answers, 2)
        self.sync()

    # -------------------------------------------------------------- helpers

    def say(self, text: str) -> None:
        self.message.setText(text)

    @property
    def _tokenizer(self):
        return self._chat if self.chat.isChecked() else self.shell.tokenizer

    def chosen(self) -> list[Active]:
        return [self.rows[i.row()] for i in self.table.selectionModel().selectedRows()]

    def sync(self) -> None:
        busy = self.shell.job_running
        self.read_button.setEnabled(not busy and self.concepts is not None)
        self.set_button.setEnabled(not busy)
        self.stop_button.setEnabled(busy)
        picked = self.run is not None and bool(self.chosen())
        self.test_button.setEnabled(picked and not busy)
        self.fly_button.setEnabled(picked)
        self.edit_button.setEnabled(picked and not busy)

    def _run(self, title: str, work, done) -> bool:
        def finished(result, error: str) -> None:
            self.say(error)
            if not error:
                done(result)
        if self.shell.run_job(title, work, finished):
            self.sync()
            return True
        self.say("something is still running: pause or stop it first")
        return False

    # -------------------------------------------------------------- the set

    def opened(self) -> None:
        """The tab came to the front: look for a set once."""
        self.sync()
        if self._looked:
            return
        self._looked = True
        where = find_set(self.shell.gguf.path, self.shell.desc)
        if where is None:
            self.say("Concepts come from a set that was made for this model; none lies beside "
                     "the model file. The manual (section 5.22) says where to get one. Then "
                     "press <b>Open concept set...</b>")
        else:
            self.open_set(where)

    def choose(self) -> None:
        folder = QFileDialog.getExistingDirectory(self.widget, "Folder of the concept set",
                                                  str(self.shell.gguf.path.parent))
        if folder:
            self.open_set(folder)

    def open_set(self, folder) -> None:
        try:
            found = ConceptSet(folder)
            found.check(self.shell.desc)
        except (ValueError, OSError) as exc:
            self.say(str(exc))
            return
        self.concepts, self.triggers, self.run = found, None, None
        self._favors.clear()
        self.tokens.clear()
        self._list()
        self.say(f"{found.folder.name}: {found.count:,} concepts in each of {found.n_layers} "
                 "layers. Press Read concepts")
        self.sync()

    # ------------------------------------------------------------- the work

    def read(self) -> None:
        prompt = self.prompt.text().strip()
        if self.concepts is None or self.shell.job_running:
            return
        if not prompt:
            self.say("enter a prompt")
            return
        gguf, tokenizer, concepts = self.shell.gguf, self._tokenizer, self.concepts
        plain, triggers = self.shell.tokenizer, self.triggers
        table = self.shell.patch_table.surgeries_only()

        def work(progress, stop):
            names = triggers or known_triggers(
                gguf, plain, concepts, stop,
                lambda text: progress(f"naming concepts, only this first time: {text}"))
            return names, read_concepts(gguf, tokenizer, concepts, prompt, table, stop, progress)

        def done(found) -> None:
            self.triggers, self.run = found
            self.tokens.blockSignals(True)
            self.tokens.clear()
            self.tokens.addItems([f"{n + 1}  {chip_text(t)}"
                                  for n, t in enumerate(self.run.tokens)])
            self.tokens.setCurrentRow(len(self.run.tokens) - 1)
            self.tokens.blockSignals(False)
            answer = chip_text(self.shell.tokenizer.decode([self.run.answer]))
            self.say(f"The model's next word: <b>{answer}</b> ({self.run.chance:.0%}). The words "
                     "are samples that activate a concept, so take its meaning as a guess")
            self._list()
        self._run("reading concepts", work, done)

    def _list(self, _row: int = 0) -> None:
        """Fill the table for the chosen token and layer."""
        token, layer = self.tokens.currentRow(), self.layer.currentIndex() - 1
        self.table.setRowCount(0)
        self.rows, self.fit_text = [], ""
        if self.run is not None and token >= 0:
            layers = None if layer < 0 else {layer}
            rows = [a for a in self.run.strongest(token, 10 ** 6, layers)
                    if self.common.isChecked()
                    or not self.triggers.always_on(a.layer, a.index)]
            if self.order.currentIndex() == 1:
                rows.sort(key=lambda a: -abs(a.push))
            self.rows = rows[:_SHOWN]
            if layer < 0:
                fits = sorted(f for n in range(self.run.counts.shape[1])
                              if (f := self.run.fit(n)) == f)
                self.fit_text = "too many concepts are active to describe this" if not fits else (
                    f"concepts explain {fits[len(fits) // 2]:.0%} of a typical "
                    f"layer's output here ({max(fits[0], 0):.0%} to {fits[-1]:.0%})")
            else:
                fit, count = self.run.fit(layer), self.run.counts[token, layer]
                self.fit_text = (f"concepts explain {max(fit, 0):.0%} of this layer's output; "
                                 if fit == fit else "") + f"{count:,} are active at this token"
            if token == 0 and len(self.run.tokens) > 1:
                self.fit_text += ". The first token is unlike all others: do not read much into it"
        self.fit.setText("  " + self.fit_text)
        self.table.setRowCount(len(self.rows))
        for n, a in enumerate(self.rows):
            words = ", ".join(w for w, _ in self.triggers.of(a.layer, a.index))
            for column, text in enumerate((a.name, f"{a.activity:.2f}", f"{a.size:.1f}",
                                           f"{a.push:+.2f}", words or "(none of the sample words)",
                                           self._favored(a))):
                item = QTableWidgetItem(text)
                item.setToolTip(text)
                self.table.setItem(n, column, item)
        self.sync()
        self._name_favored()

    def _favored(self, a: Active) -> str:
        return ", ".join(chip_text(w) for w in self._favors.get((a.layer, a.index), []))

    def _name_favored(self) -> None:
        """Work out the last column for rows that lack it."""
        missing = [(a.layer, a.index) for a in self.rows if (a.layer, a.index) not in self._favors]
        if not missing or self.shell.job_running:
            return
        import numpy as np
        concepts, stepper = self.concepts, self.shell.controller.stepper
        said = self.message.text()

        def work(_progress, _stop):
            return favored(stepper, np.concatenate(
                [concepts.writes(layer, [index]) for layer, index in missing]))

        def done(found) -> None:
            self.say(said)
            if concepts is not self.concepts:
                return
            self._favors |= dict(zip(missing, found))
            for n, a in enumerate(self.rows):
                self.table.item(n, 5).setText(self._favored(a))
                self.table.item(n, 5).setToolTip(self._favored(a))
        self._run("finding the words they favor", work, done)

    def test(self) -> None:
        picked, prompt = self.chosen(), self.prompt.text().strip()
        if not picked or not prompt or self.shell.job_running:
            return
        factor, gguf, tokenizer = self.factor.value(), self.shell.gguf, self._tokenizer
        concepts, count = self.concepts, self.count.value()
        table = self.shell.patch_table.surgeries_only()
        turns = [Turn(a.layer, a.index, factor) for a in picked]
        name = ", ".join(concept_name(t.layer, t.index) for t in turns) + (
            " off" if factor == 0 else f" x{factor:g}")
        said = self.message.text()

        def done(outcomes) -> None:
            self.say(said)
            found = outcomes[0]
            now, chance = found.likely[1][0]
            self.answers.insertRow(0)
            for column, text in enumerate((
                    name, chip_text(found.answer), f"{found.chances[0]:.1%} → {found.chances[1]:.1%}",
                    f"{chip_text(now)} ({chance:.0%})", found.texts[0], found.texts[1])):
                item = QTableWidgetItem(text)
                item.setToolTip(text)
                self.answers.setItem(0, column, item)
            self.answers.resizeRowToContents(0)
            self.answers.scrollToTop()
        self._run("testing", lambda progress, stop: try_turns(
            gguf, tokenizer, concepts, [prompt], turns, count, table, stop), done)

    def edit(self) -> None:
        picked = self.chosen()
        if picked:
            self.shell.surgeon.panel.factor.setValue(self.factor.value())
            self.shell.surgeon.take(
                [(a.layer, a.index, ", ".join(w for w, _ in self.triggers.of(a.layer, a.index)),
                  self._favored(a)) for a in picked],
                self.prompt.text().strip(), self.chat.isChecked())

    def fly(self) -> None:
        picked = self.chosen()
        if picked:
            self.shell._show_layer(picked[0].layer)
