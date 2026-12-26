"""What moved a token's vector, layer by layer: its path as a sum of small pushes.

A layer adds one vector to the stream, and that vector is the sum of what each
head and neuron wrote (plus biases and edits). So a step of the path can be
drawn as those pushes, joined end to end. A push says what a part added, not
that the prediction depends on it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable

import numpy as np

from tensortrace.exec.experts import onto
from tensortrace.exec.ops import as_added

from .latent import path

if TYPE_CHECKING:
    from tensortrace.exec import ExecutionStepper, Recording

#: The most pushes that are kept by themselves for each layer.
MOST = 16


@dataclass
class Push:
    """What one part added. ``share`` is how much of the layer's step it makes
    up, measured along the step; below zero it pulls the other way."""

    kind: str               # "head" | "ffn" | "sequence" (Qwen 4's table)
    index: int
    share: float
    vector: np.ndarray


@dataclass
class Trail:
    """One layer's step of a path, with its strongest pushes first."""

    layer: int
    start: np.ndarray
    end: np.ndarray
    pushes: list[Push]

    def points(self, count: int) -> np.ndarray:
        """``(pushes + 2, channels)``: the start, the stream after each of the
        first ``count`` pushes, and the end. The last hop is all that is left."""
        added = [push.vector for push in self.pushes[:count]]
        return np.concatenate([np.cumsum([self.start, *added], axis=0), self.end[None]])

    def rest(self, count: int) -> float:
        """The share of everything that is not among the first ``count``."""
        return 1.0 - sum(push.share for push in self.pushes[:count])


def trails(stepper: "ExecutionStepper", recording: "Recording", position: int,
           most: int = MOST, stop: Callable[[], bool] = lambda: False,
           progress: Callable[[str], None] = lambda text: None) -> list[Trail] | None:
    """Each layer's step for one finished token, or ``None`` if stopped.

    ``stepper`` must have the weights that the recording was made with.
    """
    model, read = stepper.model, stepper.read
    points, passes = path(recording, position), recording.passes(position)
    out = []
    for layer, roles in enumerate(model.layers):
        if stop():
            return None
        progress(f"layer {layer} of {len(model.layers) - 1}")
        run, step = passes[layer], points[layer + 1] - points[layer]
        size = max(float(step @ step), 1e-30)
        found: list[Push] = []
        extra = run.before - points[layer]
        if extra.any():
            found.append(Push("sequence", 0, float(extra @ step) / size, extra))

        gain = np.float32(run.gain(model, roles, "head"))
        weights = read(roles.attn_o)
        by_head = ((as_added(read, roles.attn_post_norm, step) * gain @ weights
                    ).reshape(run.mixed.shape) * run.mixed).sum(axis=1) / size
        for i in _strongest(by_head, most):
            columns = slice(i * roles.head_dim, (i + 1) * roles.head_dim)
            found.append(Push("head", i, float(by_head[i]), gain * as_added(
                read, roles.attn_post_norm, weights[:, columns] @ run.mixed[i])))

        if run.neurons is not None:         # older recordings of experts lack them
            gain = np.float32(run.gain(model, roles, "ffn"))
            by_neuron = run.neurons * onto(
                read, roles, as_added(read, roles.ffn_post_norm, step) * gain, run.neurons) / size
            for i in _strongest(by_neuron, most):
                column = read(roles.down, (slice(None), slice(i, i + 1))).reshape(-1)
                found.append(Push("ffn", i, float(by_neuron[i]), gain * run.neurons[i]
                                  * as_added(read, roles.ffn_post_norm, column)))
        found.sort(key=lambda push: -abs(push.share))
        out.append(Trail(layer, points[layer], points[layer + 1], found[:most]))
    return out


def _strongest(shares: np.ndarray, count: int) -> list[int]:
    order = np.argsort(-np.abs(shares), kind="stable")[:count]
    return [int(i) for i in order if shares[i] != 0]
