"""Operation bar (where in the layer execution is) and next-token predictions."""

from __future__ import annotations

import numpy as np
from PySide6.QtWidgets import QHBoxLayout, QLabel, QProgressBar, QVBoxLayout, QWidget

from tensortrace.exec.events import OpType, StepEvent
from tensortrace.exec.model import ModelDesc

from .token_strip import chip_text

_STEPS = ("Embed", "Norm", "Q K V", "Scores", "Softmax", "Mix values", "Project",
          "+ Residual", "Norm", "Gate", "Up", "Activate", "Down", "+ Residual",
          "Final norm", "Logits")
_BY_OP = {
    OpType.EMBED_LOOKUP: 0, OpType.SEQUENCE_ADD: 0, OpType.ATTN_QKV_PROJ: 2, OpType.ATTN_SCORES: 3,
    OpType.ATTN_SOFTMAX: 4, OpType.ATTN_LINEAR: 4, OpType.ATTN_VALUE_AGG: 5, OpType.ATTN_OUT_PROJ: 6,
    OpType.ROUTER: 9, OpType.FFN_GATE: 9, OpType.FFN_UP: 10, OpType.ACTIVATION: 11,
    OpType.FFN_DOWN: 12, OpType.LOGITS: 15,
}


def step_index(ev: StepEvent, model: ModelDesc) -> int:
    """Position of an event in the operation bar.

    Norms and residual adds happen twice per layer; the tensor tells which.
    """
    op, layer = ev.point.op, ev.point.layer
    if op == OpType.LAYERNORM:
        if layer >= model.n_layers:
            return 14
        return 1 if ev.tensor == model.layers[layer].attn_norm else 8
    if op == OpType.POST_NORM:       # part of adding: the box lights up a step early
        return 7 if ev.tensor == model.layers[layer].attn_post_norm else 13
    if op == OpType.RESIDUAL_ADD:
        return 7 if ev.tensor == model.layers[layer].attn_o else 13
    return _BY_OP[op]


class OperationBar:
    """The operations of one layer in order, with the current one lit."""

    def __init__(self, model: ModelDesc) -> None:
        self.model = model
        self.current = -1
        self.widget = QWidget()
        layout = QHBoxLayout(self.widget)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(3)
        self._labels = []
        for text in _STEPS:
            label = QLabel(text)
            layout.addWidget(label)
            self._labels.append(label)
        layout.addStretch(1)
        self.clear()

    def clear(self) -> None:
        self._light(-1)

    def show_event(self, ev: StepEvent) -> None:
        self._light(step_index(ev, self.model))

    def _light(self, index: int) -> None:
        self.current = index
        for i, label in enumerate(self._labels):
            style = ("background: #ffd24a; color: black; font-weight: bold;" if i == index
                     else "background: rgba(128, 128, 128, 50);")
            label.setStyleSheet(f"padding: 2px 6px; border-radius: 3px; {style}")


class PredictionPanel:
    """The model's top choices for the token after the latest one."""

    def __init__(self, count: int = 5) -> None:
        self.top: list[tuple[int, float]] = []
        self.widget = QWidget()
        layout = QVBoxLayout(self.widget)
        layout.setContentsMargins(8, 4, 8, 8)
        layout.setSpacing(3)
        self.title = QLabel()
        layout.addWidget(self.title)
        self._bars = []
        for _ in range(count):
            bar = QProgressBar()
            bar.setRange(0, 1000)
            bar.setMaximumHeight(20)
            layout.addWidget(bar)
            self._bars.append(bar)
        self.clear()

    def clear(self) -> None:
        self.top = []
        self.title.setText("Predictions appear when a token finishes")
        for bar in self._bars:
            bar.setValue(0)
            bar.setFormat("")

    def show_logits(self, logits: np.ndarray, position: int, decode) -> None:
        scores = np.asarray(logits, dtype=np.float64)
        probs = np.exp(scores - scores.max())
        probs /= probs.sum()
        best = np.argsort(-probs)[:len(self._bars)]
        self.top = [(int(i), float(probs[i])) for i in best]
        self.title.setText(f"Likely next, after token {position + 1}:")
        for bar, (token_id, prob) in zip(self._bars, self.top):
            bar.setValue(round(prob * 1000))
            text = chip_text(decode([token_id])).replace("%", "%\u200b")  # not a %p code
            bar.setFormat(f"{text}   {prob:.1%}")
