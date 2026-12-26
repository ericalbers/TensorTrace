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

from tensortrace.exec.batch import Stopped
from tensortrace.exec.experts import onto
from tensortrace.exec.ops import as_added
from tensortrace.exec.stepper import ExecutionStepper

from .activity import UsualActivity, WordActivity, word_activity
from .latent import path

if TYPE_CHECKING:
    from tensortrace.edits import PatchTable
    from tensortrace.exec import Recording
    from tensortrace.gguf import GGUFFile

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


def trails(stepper: ExecutionStepper, recording: "Recording", position: int,
           most: int = MOST, stop: Callable[[], bool] = lambda: False,
           progress: Callable[[str], None] = lambda text: None) -> list[Trail] | None:
    """Each layer's step for one finished token, or ``None`` if stopped.

    ``stepper`` must have the weights that the recording was made with.
    """
    model = stepper.model
    points, passes = path(recording, position), recording.passes(position)
    out = []
    for layer, roles in enumerate(model.layers):
        if stop():
            return None
        progress(f"layer {layer} of {len(model.layers) - 1}")
        run = passes[layer]
        neurons = run.neurons               # older recordings of experts lack them
        if neurons is not None:
            neurons = neurons * np.float32(run.gain(model, roles, "ffn"))
        out.append(_trail(stepper.read, roles, points[layer], points[layer + 1],
                          run.mixed * np.float32(run.gain(model, roles, "head")), neurons,
                          run.before - points[layer], most))
    return out


def word_trails(stepper: ExecutionStepper, found: WordActivity, most: int = MOST,
                stop: Callable[[], bool] = lambda: False,
                progress: Callable[[str], None] = lambda text: None) -> list[Trail]:
    """Each layer's step of a word's vector, as it differs from the average word's.

    A push is what a part writes for this word beyond what it writes for the
    average word. ``stepper`` must have the weights that ``found`` was read with.
    """
    out = []
    for layer, roles in enumerate(stepper.model.layers):
        if stop():
            raise Stopped
        progress(f"“{found.word}”: layer {layer} of {stepper.model.n_layers - 1}")
        out.append(_trail(stepper.read, roles, found.path[layer], found.path[layer + 1],
                          found.written[layer][:roles.heads, :roles.head_dim],
                          found.excess[layer], None, most))
    return out


class WordPaths:
    """Typed words in the place of a run's tokens, for the Vectors tab."""

    def __init__(self, words: list[WordActivity]) -> None:
        self.words = words
        self.starts = range(len(words))
        self.tokens = [(-1, found.word) for found in words]
        self.top: dict = {}                     # nothing is predicted after them
        self.model = {"layers": [None] * len(words[0].vectors)}

    def complete(self, position: int) -> bool:
        return True

    def word_path(self, position: int) -> np.ndarray:
        return self.words[position].path


def read_word_paths(gguf: "GGUFFile", tokenizer, words: list[str],
                    table: "PatchTable | None" = None,
                    stop: Callable[[], bool] = lambda: False,
                    progress: Callable[[str], None] = lambda text: None,
                    usual: UsualActivity | None = None
                    ) -> tuple[WordPaths, dict[int, list[Trail]]]:
    """Read words, each after the same few words, and split up their paths."""
    stepper = ExecutionStepper(gguf, tokenizer, patch_table=table, max_kv=1)
    found: list[WordActivity] = []
    for word in words:
        found.append(word_activity(gguf, tokenizer, word, table, stop, progress, usual))
        usual = found[0].usual
    return WordPaths(found), {i: word_trails(stepper, one, stop=stop, progress=progress)
                              for i, one in enumerate(found)}


def _trail(read, roles, start: np.ndarray, end: np.ndarray, mixed: np.ndarray,
           neurons: np.ndarray | None, extra: np.ndarray | None, most: int) -> Trail:
    """Split one layer's step. ``mixed`` ``(heads, head_dim)`` and ``neurons`` are
    what its parts put out, times the gain it is added with."""
    step = end - start
    size = max(float(step @ step), 1e-30)
    found: list[Push] = []
    if extra is not None and extra.any():
        found.append(Push("sequence", 0, float(extra @ step) / size, extra))

    weights = read(roles.attn_o)
    by_head = ((as_added(read, roles.attn_post_norm, step) @ weights
                ).reshape(mixed.shape) * mixed).sum(axis=1) / size
    for i in _strongest(by_head, most):
        columns = slice(i * roles.head_dim, (i + 1) * roles.head_dim)
        found.append(Push("head", i, float(by_head[i]), as_added(
            read, roles.attn_post_norm, weights[:, columns] @ mixed[i])))

    if neurons is not None:
        by_neuron = neurons * onto(
            read, roles, as_added(read, roles.ffn_post_norm, step), neurons) / size
        for i in _strongest(by_neuron, most):
            column = read(roles.down, (slice(None), slice(i, i + 1))).reshape(-1)
            found.append(Push("ffn", i, float(by_neuron[i]),
                              neurons[i] * as_added(read, roles.ffn_post_norm, column)))
    found.sort(key=lambda push: -abs(push.share))
    return Trail(roles.index, start, end, found[:most])


def _strongest(shares: np.ndarray, count: int) -> list[int]:
    order = np.argsort(-np.abs(shares), kind="stable")[:count]
    return [int(i) for i in order if shares[i] != 0]
