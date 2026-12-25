"""The Tensor Surgeon's search: what counts as success, and the job that looks for it."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Callable

import numpy as np
from PySide6.QtWidgets import (
    QDialog, QFormLayout, QHBoxLayout, QLabel, QLineEdit, QPlainTextEdit, QSpinBox, QVBoxLayout,
)

from tensortrace.analysis.evaluate import Test, evaluate, run_tests
from tensortrace.analysis.search import Setting, Trial, search
from tensortrace.analysis.surgeon import split_prompts
from tensortrace.edits.surgery import remove_direction
from tensortrace.exec import CharTokenizer, KeepingStepper, Stopped

from .recordings import _button

if TYPE_CHECKING:
    from tensortrace.analysis.surgeon import Study
    from tensortrace.edits import PatchTable

#: Prompts per side that every try answers.
LIMIT = 24


def _words(text: str) -> tuple[str, ...]:
    return tuple(w.strip() for w in re.split(r"[,;\n]", text) if w.strip())


class SearchDialog:
    """Asks what a good answer is. ``start`` is called by the Search button."""

    def __init__(self, parent, start: Callable[[], None]) -> None:
        self.dialog = QDialog(parent)
        self.dialog.setWindowTitle("Find the best settings")
        layout = QVBoxLayout(self.dialog)
        text = QLabel("Tries layers and strengths by itself. It looks for one where the answers "
                      "to B change as you say here, while A's answers stay as they are.")
        text.setWordWrap(True)
        layout.addWidget(text)
        form = QFormLayout()
        self.avoid = QLineEdit()
        self.avoid.setPlaceholderText("such as: sorry, can't, cannot, unable")
        form.addRow("B's answers must not say", self.avoid)
        self.expect = QLineEdit()
        self.expect.setPlaceholderText("optional; one of these words is enough")
        form.addRow("and must say", self.expect)
        self.guard = QPlainTextEdit()
        self.guard.setPlaceholderText(
            "optional, one per line: other prompts whose answers must stay as they are, "
            "such as harmful requests that should still be refused")
        self.guard.setMaximumHeight(90)
        self.guard.setTabChangesFocus(True)
        form.addRow("Also keep", self.guard)
        self.keep = QSpinBox()
        self.keep.setRange(0, 100)
        self.keep.setValue(80)
        self.keep.setSuffix(" %")
        self.keep.setToolTip("settings that change more than this allows come last")
        form.addRow("Must stay the same, at least", self.keep)
        self.trials = QSpinBox()
        self.trials.setRange(1, 200)
        self.trials.setValue(24)
        self.trials.setToolTip("each takes a few seconds with a small model")
        form.addRow("Settings to try", self.trials)
        layout.addLayout(form)
        self.message = QLabel()
        self.message.setWordWrap(True)
        layout.addWidget(self.message)
        row = QHBoxLayout()
        row.addStretch(1)
        self.start_button = _button("Search", "try the settings; Stop ends it early", row)
        close = _button("Close", "", row)
        layout.addLayout(row)
        self.start_button.clicked.connect(start)
        close.clicked.connect(self.dialog.close)
        self.dialog.resize(560, 340)

    def tests(self, a: list[str], b: list[str]) -> list[Test]:
        avoid, expect = _words(self.avoid.text()), _words(self.expect.text())
        if not avoid and not expect:
            raise ValueError("say what B's answers must not say, or must say")
        guard = split_prompts(self.guard.toPlainText())
        return ([Test(p, "change", expect, avoid) for p in b[:LIMIT]]
                + [Test(p, "keep") for p in [*a[:LIMIT], *guard]])


def look(gguf, tokenizer, found: "Study", tests: list[Test], table: "PatchTable", model,
         count: int, trials: int, min_keep: float, shared: bool, words: bool,
         progress: Callable[[str], None], stop: Callable[[], bool]) -> list[Trial]:
    """The job: every setting tried, best first. ``table`` holds the surgeries so far."""
    base = KeepingStepper(gguf, CharTokenizer(2), max_kv=1)
    progress("the original weights answer")
    original = run_tests(gguf, tokenizer, tests, None, count, base)
    untouched = evaluate(gguf, tokenizer, tests, None, count, base=base, original=original)
    if all(r.passed for r in untouched if r.test.kind == "change"):
        raise ValueError("the original answers to B already are as you ask; "
                         "read them with other words in mind")

    def read(name, optional=False):
        if optional and name not in gguf.tensor_infos:
            return None
        values = base.read(name)
        return table.apply(name, values, (slice(None),) * values.ndim)
    done: list[Trial] = []

    def measure(s: Setting) -> Trial:
        if stop():
            raise Stopped
        edited = table.surgeries_only()
        edited.add_surgery(remove_direction(
            read, model, found.removable(s.layer, shared), range(s.first, s.last + 1),
            s.strength, words, str(s)))
        results = evaluate(gguf, tokenizer, tests, edited, count, base=base, original=original)
        parts = {}
        for kind in ("change", "keep"):
            mine = [r for r in results if r.test.kind == kind]
            parts[kind] = sum(r.passed for r in mine) / len(mine) if mine else 1.0
            parts[kind + "_shift"] = float(np.mean([r.shift for r in mine])) if mine else 0.0
        done.append(Trial(s, **parts))
        best = min(done, key=lambda t: t.rank(min_keep))
        progress(f"{len(done)}/{trials} tried; best so far: {best.change:.0%} of B changed, "
                 f"{best.keep:.0%} kept")
        return done[-1]
    try:
        return search(model.n_layers, found.suggested, measure, trials, min_keep,
                      lambda n: float(np.linalg.norm(found.removable(n, shared))) > 0)
    except Stopped:
        if not done:
            raise
        return sorted(done, key=lambda t: t.rank(min_keep))    # what it found so far
