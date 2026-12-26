"""Lighting up a word's vector in the 3-D scene."""

from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QLabel, QLineEdit, QListWidget, QListWidgetItem, QToolBar, QVBoxLayout, QWidget,
)

from tensortrace.analysis.activity import WordActivity, word_activity

if TYPE_CHECKING:
    from .shell import TensorTraceShell


class WordLight:
    """Owns the word box, the Word panel and the word that is shown."""

    def __init__(self, shell: "TensorTraceShell") -> None:
        self.shell = shell
        self.found: WordActivity | None = None
        self._read_with: tuple = ()             # the surgeries it was read with
        self.widget = QWidget()
        layout = QVBoxLayout(self.widget)
        self.title = QLabel()
        self.title.setWordWrap(True)
        layout.addWidget(self.title)
        self.list = QListWidget()
        self.list.itemClicked.connect(self._clicked)
        layout.addWidget(self.list, 1)
        self._fill()

    def add_to(self, bar: QToolBar) -> None:
        bar.addWidget(QLabel(" Light up a word: "))
        self.edit = QLineEdit()
        self.edit.setPlaceholderText("Plant")
        self.edit.setMaximumWidth(120)
        self.edit.setToolTip(
            "light up the neurons, heads and channels that make up this word's vector")
        self.edit.returnPressed.connect(lambda: self.show(self.edit.text()))
        bar.addWidget(self.edit)
        self.show_action = bar.addAction("Light up")
        self.show_action.triggered.connect(lambda: self.show(self.edit.text()))
        self.clear_action = bar.addAction("Clear")
        self.clear_action.setToolTip("go back to the colors of the run")
        self.clear_action.setEnabled(False)
        self.clear_action.triggered.connect(self.clear)

    # -------------------------------------------------------------- showing

    @property
    def on(self) -> bool:
        return self.shell.color_combo.currentData() == "word"

    def show(self, word: str) -> None:
        """Read a word on the worker, then light it up in the scene."""
        shell, word = self.shell, " ".join(word.split())
        if not word:
            shell._status("type a word to light up first")
            self.edit.setFocus()
            return
        self.edit.setText(word)
        made = tuple(shell.patch_table.surgeries)
        table, usual = shell.patch_table.surgeries_only(), self.usual

        def done(found: WordActivity | None, error: str) -> None:
            if error:
                shell._status(error)
                return
            self.take(found, made)
            combo = shell.color_combo
            row = combo.findData("word")
            shell._show_model()
            if combo.currentIndex() == row:
                shell._recolor()
            else:
                combo.setCurrentIndex(row)
            self.dock.raise_()
            shell._focus_viewport()
            shell._status(f"“{word}”: neurons orange, heads purple, channels blue; "
                          "brighter = a larger part of its vector in that layer")
        if not shell.run_job(f"reading “{word}”", lambda progress, stop: word_activity(
                shell.gguf, shell.tokenizer, word, table, stop, progress, usual), done):
            shell._status("something is still running: pause or stop it first")

    @property
    def usual(self):
        """What the starter words do, if it was read with the weights in use."""
        return None if self.found is None or self.stale else self.found.usual

    def take(self, found: WordActivity, made: tuple) -> None:
        """List a word that was read with the surgeries ``made``."""
        self.found, self._read_with = found, made
        self._fill()
        combo = self.shell.color_combo
        combo.setItemText(combo.findData("word"), f"word: {found.word[:20]}")

    def clear(self) -> None:
        if self.on:
            self.shell.color_combo.setCurrentIndex(0)

    @property
    def stale(self) -> bool:
        now = self.shell.patch_table.surgeries
        return len(now) != len(self._read_with) or any(
            old is not new for old, new in zip(self._read_with, now))

    def weights_changed(self) -> None:
        """What was read no longer holds."""
        if self.found is not None and self.stale:
            self.clear()
            self.found = None
            self.shell.color_combo.setItemText(
                self.shell.color_combo.findData("word"), "a word")
            self._fill()

    def recolor(self) -> None:
        """Another word is listed: show it, if a word is what the scene shows."""
        if self.on:
            self.shell._recolor()

    def color(self) -> None:
        """Put the word's colors on the scene, if they are chosen."""
        if self.on and self.found is not None:
            self.shell.graph.set_word(self.found.colors())

    # ------------------------------------------------------------ the panel

    def _fill(self) -> None:
        self.list.clear()
        if self.found is None:
            self.title.setText("Type a word in “Light up a word” above the scene to see "
                               "which neurons and heads make up its vector.")
            return
        self.title.setText(
            f"What writes the vector of <b>{self.found.word.replace('<', '&lt;')}</b>, "
            "strongest first. The percentage is the part of the vector, as it leaves that "
            "layer, that this one neuron or head adds. Click one to fly to it.")
        for source in self.found.strongest():
            item = QListWidgetItem(self.describe(source.kind, source.layer, source.index))
            item.setToolTip(item.text())
            item.setData(Qt.ItemDataRole.UserRole, (source.kind, source.layer, source.index))
            self.list.addItem(item)

    def describe(self, kind: str, layer: int, index: int) -> str:
        shares = self.found.neurons if kind == "ffn" else self.found.heads
        text = (f"{shares[layer, index]:+.1%}  layer {layer} "
                f"{'neuron' if kind == 'ffn' else 'head'} {index}")
        if kind == "ffn":
            alike = self.found.alike(layer, index)
            text += f"  (also {', '.join(alike)})" if alike else "  (no starter word as strongly)"
        return text

    def _clicked(self, item: QListWidgetItem) -> None:
        kind, layer, index = item.data(Qt.ItemDataRole.UserRole)
        self.shell.open_object(kind, layer, index)
        self.shell._status(f"“{self.found.word}”: {item.text()}")
