"""Timeline, recordings and prediction-chain panels of the shell.

These widgets only display and report clicks; the shell owns the state.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox, QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QPushButton,
    QSlider, QVBoxLayout, QWidget,
)

from tensortrace.exec.explain import part_name

from .token_strip import chip_text

if TYPE_CHECKING:
    from tensortrace.analysis import RecordingDiff
    from tensortrace.exec import Explanation, Recording

_REPLAY_TEXT = "▶ Replay (F9)"
_PAUSE_TEXT = "❚❚ Pause (F9)"


def _button(text: str, tip: str, layout) -> QPushButton:
    button = QPushButton(text)
    button.setToolTip(tip)
    button.setFocusPolicy(Qt.FocusPolicy.TabFocus)  # clicks keep the fly keys live
    layout.addWidget(button)
    return button


class Timeline:
    """Replay controls and a slider over the shown recording."""

    #: Replay steps per second, relative to the speed slider.
    RATES = {"operation": 1.0, "layer": 0.5, "token": 0.125}

    def __init__(self) -> None:
        self.widget = QWidget()
        layout = QHBoxLayout(self.widget)
        layout.setContentsMargins(0, 0, 0, 0)
        self.replay_button = _button(
            _REPLAY_TEXT, "play this run back from its recording, without computing", layout)
        layout.addWidget(QLabel("by"))
        self.unit_combo = QComboBox()
        for unit in ("token", "layer", "operation"):
            self.unit_combo.addItem(unit, unit)
        self.unit_combo.setCurrentIndex(1)
        self.unit_combo.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.unit_combo.setToolTip("how far each replay step goes; the speed slider sets the pace")
        layout.addWidget(self.unit_combo)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.slider.setToolTip("drag to any moment of the run")
        layout.addWidget(self.slider, 1)
        self.label = QLabel()
        self.label.setMinimumWidth(110)
        layout.addWidget(self.label)
        self.show_position(-1, 0, live=False)

    def show_position(self, index: int, count: int, live: bool) -> None:
        self.slider.blockSignals(True)
        self.slider.setEnabled(count > 1)
        self.slider.setRange(0, max(0, count - 1))
        self.slider.setValue(max(0, index))
        self.slider.blockSignals(False)
        self.replay_button.setEnabled(count > 1)
        self.label.setText("" if not count else
                           "live" if live and index == count - 1 else f"{index + 1} / {count}")

    def set_playing(self, playing: bool) -> None:
        self.replay_button.setText(_PAUSE_TEXT if playing else _REPLAY_TEXT)


class RecordingsPanel:
    """The session's recordings, and what differs between two of them."""

    def __init__(self) -> None:
        self.recordings: list["Recording"] = []
        self.on_object = None        # callable(token position in b, kind, layer, index)
        self.widget = QWidget()
        layout = QVBoxLayout(self.widget)
        layout.addWidget(QLabel("<b>Recordings</b> (every run is recorded)"))
        self.list = QListWidget()
        self.list.setMaximumHeight(130)
        layout.addWidget(self.list)
        row = QHBoxLayout()
        self.show_button = _button("Show", "replay the selected recording", row)
        self.compare_button = _button(
            "Compare shown with selected",
            "line up the tokens of the shown run (B) with the selected one (A)", row)
        layout.addLayout(row)
        row = QHBoxLayout()
        self.save_button = _button("Save selected...", "write it to a .ttrec file", row)
        self.open_button = _button("Open...", "read a .ttrec file", row)
        layout.addLayout(row)
        self.diff_title = QLabel("Select a recording, then compare the shown run with it")
        self.diff_title.setWordWrap(True)
        layout.addWidget(self.diff_title)
        self.diff_list = QListWidget()
        self.diff_list.itemClicked.connect(self._clicked)
        layout.addWidget(self.diff_list, 1)

    def refresh(self, shown: "Recording | None") -> None:
        selected = self.selected
        self.list.clear()
        for recording in self.recordings:
            mark = "▸ " if recording is shown else "   "
            self.list.addItem(f"{mark}{recording.title} · {len(recording.starts)} tokens")
        if selected in self.recordings:
            self.list.setCurrentRow(self.recordings.index(selected))

    @property
    def selected(self) -> "Recording | None":
        row = self.list.currentRow()
        return self.recordings[row] if 0 <= row < len(self.recordings) else None

    def show_diff(self, diff: "RecordingDiff") -> None:
        """List the differences per token; objects can be clicked."""
        self.diff_title.setText(f"<b>A</b> {diff.a.title}<br><b>B</b> {diff.b.title}"
                                .replace("  [", " ["))
        self.diff_list.clear()
        for p, q in diff.pairs:
            found = diff.compare(p, q, count=4)
            a, b = chip_text(diff.a.tokens[p][1]), chip_text(diff.b.tokens[q][1])
            head = f"token {q + 1}: {a}" + ("" if found.same_token else f" → {b}")
            if found.identical:
                self._add(f"{head}   identical", None)
                continue
            tops = diff.a.top.get(p), diff.b.top.get(q)
            if all(tops):
                (_, one, x), (_, two, y) = tops[0][0], tops[1][0]
                head += f"   predicts {chip_text(one)} {x:.0%} → {chip_text(two)} {y:.0%}"
            peak = found.peak
            self._add(head, (q, None, peak, 0), bold=True)
            self._add(f"    differs most in layer {peak}", (q, None, peak, 0))
            for layer, index, x, y in found.neurons:
                self._add(f"    layer {layer} neuron {index}: {x:+.2f} → {y:+.2f}",
                          (q, "ffn", layer, index))
            for layer, index, share in found.heads:
                self._add(f"    layer {layer} head {index}: output differs by {share:.0%} "
                          "of the layer's largest", (q, "head", layer, index))

    def _add(self, text: str, target, bold: bool = False) -> None:
        item = QListWidgetItem(text)
        item.setData(Qt.ItemDataRole.UserRole, target)
        if bold:
            font = item.font()
            font.setBold(True)
            item.setFont(font)
        self.diff_list.addItem(item)

    def _clicked(self, item: QListWidgetItem) -> None:
        target = item.data(Qt.ItemDataRole.UserRole)
        if target is not None and self.on_object is not None:
            self.on_object(*target)


class ChainPanel:
    """What produced the shown token's prediction."""

    def __init__(self) -> None:
        self.on_object = None        # callable(token position, kind, layer, index)
        self.shown: "Explanation | None" = None
        self.widget = QWidget()
        layout = QVBoxLayout(self.widget)
        row = QHBoxLayout()
        self.trace_button = _button(
            "Trace this prediction (F4)",
            "find the heads and neurons behind the token's top prediction", row)
        self.trace_all_button = _button(
            "Trace all", "do it for every token of the run (seconds per token)", row)
        self.log_button = _button("Save log...", "write the traced chains to a file", row)
        layout.addLayout(row)
        self.title = QLabel()
        self.title.setWordWrap(True)
        layout.addWidget(self.title)
        self.list = QListWidget()
        self.list.itemClicked.connect(self._clicked)
        layout.addWidget(self.list, 1)
        self.show_explanation(None, None)

    def show_explanation(self, found: "Explanation | None",
                         recording: "Recording | None") -> None:
        if found is self.shown and self.list.count():
            return
        self.shown = found
        self.list.clear()
        if found is None:
            self.title.setText("No chain for this token yet: press Trace")
            self.list.addItem("")
            return
        text = chip_text(found.text)
        self.title.setText(
            f"After token {found.position + 1} the model predicts <b>{text}</b> "
            f"({found.probability:.0%}), scoring {found.score:+.1f} over the average token.")
        self._add("Chain, from the prediction back to its source:")
        for step, part in enumerate(found.chain, 1):
            line = f"  {step}. {part_name(part)}"
            token = part.source if part.source >= 0 else part.token
            if part.source >= 0:
                line += f", reading token {token + 1} {chip_text(recording.tokens[token][1])}"
            self._add(line, part)
        self._add("Strongest direct contributions to the score:")
        for part in found.parts:
            self._add(f"  {part.amount:+6.2f}  {part_name(part)}", part)

    def _add(self, text: str, part=None) -> None:
        item = QListWidgetItem(text)
        if part is not None and part.kind in ("ffn", "head"):
            item.setData(Qt.ItemDataRole.UserRole,
                         (part.token, part.kind, part.layer, part.index))
        self.list.addItem(item)

    def _clicked(self, item: QListWidgetItem) -> None:
        target = item.data(Qt.ItemDataRole.UserRole)
        if target is not None and self.on_object is not None:
            self.on_object(*target)
