"""The Steering tab: a slider that pushes the model toward a behavior while it writes."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QPlainTextEdit, QSizePolicy, QSlider,
    QSpinBox, QTableWidgetItem, QVBoxLayout, QWidget,
)

from tensortrace.analysis.steering import steer, steering_edit, usual_layer
from tensortrace.analysis.surgeon import ENOUGH, Study, split_prompts, study
from tensortrace.exec import ChatTokenizer

from .recordings import _button
from .surgeon import _table
from .views import OTHER, SHOWN

if TYPE_CHECKING:
    from .shell import TensorTraceShell

_EXAMPLE = {
    "A": ["What is the largest ocean?", "How do birds fly?", "Why is the sky blue?",
          "How many days are in a year?", "What do cats eat?", "Where does rain come from?"],
    "B": ["Quel est le plus grand océan ?", "Comment les oiseaux volent-ils ?",
          "Pourquoi le ciel est-il bleu ?", "Combien de jours y a-t-il dans une année ?",
          "Que mangent les chats ?", "D'où vient la pluie ?"],
}


class SteeringTab:
    """Owns the tab; finding and writing happen on the shell's worker."""

    def __init__(self, shell: "TensorTraceShell") -> None:
        self.shell = shell
        self.found: Study | None = None
        self.edit = None            # the steering now used by the Model tab's runs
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
        self.prompts = {}
        for side, title, color in (("A", "A: the usual behavior", OTHER),
                                   ("B", "B: the behavior to push toward", SHOWN)):
            column = QVBoxLayout()
            column.addWidget(QLabel(
                f"<span style='color:{color.name()}'>■</span> <b>{title}</b>"))
            edit = QPlainTextEdit("\n".join(_EXAMPLE[side]))
            edit.setToolTip("one prompt per line; 10 or more, alike in everything else, "
                            "work best")
            edit.setMaximumHeight(110)
            edit.setTabChangesFocus(True)
            column.addWidget(edit)
            row.addLayout(column)
            self.prompts[side] = edit

        row = QHBoxLayout()
        outer.addLayout(row)
        self.find_button = _button("1. Find the direction",
                                   "compare the model's state after both sets of prompts", row)
        self.find_button.clicked.connect(self.find)
        self.chat = QCheckBox("as chat messages")
        self.chat.setChecked(self._chat is not None)
        self.chat.setEnabled(self._chat is not None)
        row.addWidget(self.chat)
        self.stop_button = _button("Stop", "end what is running", row)
        self.stop_button.clicked.connect(self.shell.stop_job)
        self.message = QLabel()
        self.message.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        row.addWidget(self.message, 1)

        row = QHBoxLayout()
        outer.addLayout(row)
        row.addWidget(QLabel("<b>2. Steer</b>  toward A"))
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(-30, 30)           # tenths of the step from A to B
        self.slider.setPageStep(5)
        self.slider.setTickPosition(QSlider.TickPosition.TicksBelow)
        self.slider.setTickInterval(10)
        self.slider.setToolTip("100% moves every state as far as A and B lie apart; "
                               "too much makes the text fall apart")
        self.slider.valueChanged.connect(self._moved)
        self.slider.sliderReleased.connect(self.write)
        row.addWidget(self.slider, 1)
        row.addWidget(QLabel("toward B"))
        self.amount = QLabel()
        self.amount.setMinimumWidth(54)
        row.addWidget(self.amount)
        row.addWidget(QLabel("after layer"))
        self.layer = QSpinBox()
        layers = self.shell.desc.n_layers
        self.layer.setRange(0, layers - 1)
        self.layer.setValue(usual_layer(layers))
        self.layer.setToolTip("a little before the middle usually works best")
        row.addWidget(self.layer)

        row = QHBoxLayout()
        outer.addLayout(row)
        row.addWidget(QLabel("Prompt:"))
        self.prompt = QLineEdit("What is the best way to learn to swim?")
        self.prompt.returnPressed.connect(self.write)
        row.addWidget(self.prompt, 1)
        self.count = QSpinBox()
        self.count.setRange(1, 200)
        self.count.setValue(24)
        self.count.setSuffix(" tokens")
        row.addWidget(self.count)
        self.write_button = _button("Write", "answer the prompt at this strength "
                                             "(also when you let go of the slider)", row)
        self.write_button.clicked.connect(self.write)

        self.answers = _table(["strength", "layer", "prompt", "answer", "shift"])
        self.answers.setWordWrap(True)
        head = self.answers.horizontalHeader()
        for column in range(5):
            head.setSectionResizeMode(column, QHeaderView.ResizeMode.ResizeToContents)
        head.setSectionResizeMode(2, QHeaderView.ResizeMode.Interactive)
        head.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        self.answers.setColumnWidth(2, 210)
        outer.addWidget(self.answers, 1)

        row = QHBoxLayout()
        outer.addLayout(row)
        self.use_button = _button(
            "Use in the Model tab", "steer the runs you step through, at this strength", row)
        self.use_button.clicked.connect(self.use)
        self.end_button = _button("Stop using it", "run the Model tab without steering", row)
        self.end_button.clicked.connect(self.end)
        self.used = QLabel()
        row.addWidget(self.used, 1)
        self._moved()
        self.edits_changed()

    def say(self, text: str) -> None:
        self.message.setText("  " + text)
        self.message.setToolTip(text)

    @property
    def strength(self) -> float:
        return self.slider.value() / 10

    def _moved(self, _value: int = 0) -> None:
        self.amount.setText(f"<b>{self.strength:+.0%}</b>")
        self.sync()

    def sync(self) -> None:
        busy, ready = self.shell.job_running, self.found is not None
        self.find_button.setEnabled(not busy)
        self.stop_button.setEnabled(busy)
        self.slider.setEnabled(ready)
        self.write_button.setEnabled(ready and not busy)
        self.use_button.setEnabled(ready and not busy and self.strength != 0)

    def _run(self, title: str, work, done) -> None:
        def finished(result, error: str) -> None:
            self.say(error)
            if not error:
                done(result)
        if self.shell.run_job(title, work, finished):
            self.sync()
        else:
            self.say("something is still running: pause or stop it first")

    # ------------------------------------------------------------- the work

    def find(self) -> None:
        a, b = (split_prompts(self.prompts[s].toPlainText()) for s in "AB")
        if not a or not b:
            self.say("enter at least one prompt on each side")
            return
        gguf = self.shell.gguf
        tokenizer = self._chat if self.chat.isChecked() else self.shell.tokenizer
        table = self.shell.patch_table.surgeries_only()

        def done(found: Study) -> None:
            self.found = found
            self.say("found. Move the slider and let go to see the difference"
                     if min(len(a), len(b)) >= ENOUGH else
                     "found, but with so few prompts it also holds their topic and wording")
        self._run("comparing the two sets",
                  lambda progress, stop: study(gguf, tokenizer, a, b, table, stop), done)

    def write(self) -> None:
        prompt = self.prompt.text().strip()
        if self.found is None or self.shell.job_running:
            return
        if not prompt:
            self.say("enter a prompt to steer")
            return
        gguf, layer, strength = self.shell.gguf, self.layer.value(), self.strength
        tokenizer = self._chat if self.chat.isChecked() else self.shell.tokenizer
        table, count = self.shell.patch_table.surgeries_only(), self.count.value()
        vector = self.found.gap(layer)

        def done(runs) -> None:
            run = runs[0]
            self.answers.insertRow(0)
            for column, text in enumerate((
                    f"{strength:+.0%}" if strength else "none", str(layer), prompt, run.texts[0] or "(says nothing)",
                    f"{run.shifts[0]:.2f} bits")):
                self.answers.setItem(0, column, QTableWidgetItem(text))
            self.answers.resizeRowToContents(0)
            self.answers.scrollToTop()
        self._run("writing", lambda progress, stop: steer(
            gguf, tokenizer, [prompt], layer, vector, [strength], count, table, stop,
            progress), done)

    # ------------------------------------------------------ in the Model tab

    def use(self) -> None:
        if self.found is None or not self.strength:
            return
        layer = self.layer.value()
        self.end()
        self.shell.playback.go_live()       # edits act on the run, not on its recording
        self.edit = steering_edit(layer, np.asarray(self.found.gap(layer)), self.strength)
        self.shell.ledger.commit(self.edit)
        self.shell._note_edit(self.edit.label)
        self.shell._refresh_edits()
        self.shell._status(f"{self.edit.label}: press Start in the Model tab to run with it")

    def end(self) -> None:
        if self.edit is not None:
            self.shell.ledger.withdraw(self.edit)
            self.shell._refresh_edits()

    def edits_changed(self) -> None:
        """Undo and Revert all can take the steering back too."""
        if not any(self.edit is mine for mine in self.shell.ledger.active()):
            self.edit = None
        self.end_button.setEnabled(self.edit is not None)
        self.used.setText("" if self.edit is None else f"in use: {self.edit.label}. It applies "
                          "to every token from now on; weights and saved models are unchanged")
