"""Finding what separates two sets of prompts, and testing a repair.

:func:`study` runs both sets and compares the stream after every layer at each
prompt's last token, where the model has read everything and is about to
answer. The difference between the two averages is a direction; removing it
from the weights (:func:`tensortrace.edits.remove_direction`) is the
operation known as abliteration.

With one prompt per side the direction holds everything that differs between
the two, wording and topic included. Only several prompts per side let that
average out, and only then can the direction be checked on prompts it was not
made from.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable

import numpy as np

from tensortrace.exec.batch import BatchRunner, generate
from tensortrace.exec.experts import onto
from tensortrace.exec.ops import as_added

if TYPE_CHECKING:
    from tensortrace.edits import PatchTable
    from tensortrace.gguf import GGUFFile

#: Prompts per side needed before the direction can be checked on held-out ones.
ENOUGH = 3


def split_prompts(text: str) -> list[str]:
    """One prompt per line, blank lines ignored."""
    return [line.strip() for line in text.splitlines() if line.strip()]


@dataclass
class Group:
    """The state of one set of prompts at their last tokens."""

    prompts: list[str]
    streams: np.ndarray       # (prompts, layers, channels), leaving each layer
    neurons: np.ndarray       # (prompts, layers, neurons), with the post-norm's gain
    heads: np.ndarray         # (prompts, layers, heads, head_dim), likewise


@dataclass(frozen=True)
class Writer:
    """How much of the difference one head or neuron writes."""

    kind: str                 # "head" | "ffn"
    layer: int
    index: int
    a: float                  # written along the direction, average over set A
    b: float
    share: float              # of the whole gap between the sets


@dataclass
class Study:
    a: Group
    b: Group
    directions: np.ndarray    # (layers, channels), unit length, from A to B
    gaps: np.ndarray          # distance between the averages / size of the stream
    held_out: np.ndarray | None   # share of prompts recognized when left out
    suggested: int = 0

    @property
    def n_layers(self) -> int:
        return len(self.gaps)

    def gap(self, layer: int) -> np.ndarray:
        """The whole step from A's average state to B's, for steering."""
        return (self.b.streams[:, layer].mean(axis=0)
                - self.a.streams[:, layer].mean(axis=0))

    def removable(self, layer: int, keep_shared: bool = True) -> np.ndarray:
        """The direction to take out of the weights.

        The averages also differ in how strongly they point where every prompt
        points. The model cannot do without that part: removing it silences
        Qwen3-0.6B completely. ``keep_shared`` leaves out what the direction
        has in common with set A's average.
        """
        direction = self.directions[layer].astype(np.float64)
        if keep_shared:
            shared = self.a.streams[:, layer].mean(axis=0).astype(np.float64)
            shared /= max(float(np.linalg.norm(shared)), 1e-12)
            direction = direction - shared * (shared @ direction)
        size = float(np.linalg.norm(direction))
        return direction / size if size > 1e-6 else np.zeros_like(direction)


def _directions(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    gap = b.mean(axis=0) - a.mean(axis=0)
    return gap / np.maximum(np.linalg.norm(gap, axis=-1, keepdims=True), 1e-12)


def _held_out(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Leave each prompt out in turn; how often does the rest place it right?"""
    right = np.zeros(a.shape[1])
    for own, other in ((a, b), (b, a)):
        far = other.mean(axis=0)
        for i in range(len(own)):
            rest = np.delete(own, i, axis=0).mean(axis=0)
            right += ((own[i] - (rest + far) / 2) * (rest - far)).sum(axis=-1) > 0
    return right / (len(a) + len(b))


def compare_groups(a: Group, b: Group) -> Study:
    size = np.linalg.norm(np.concatenate([a.streams, b.streams]), axis=-1).mean(axis=0)
    distance = np.linalg.norm(b.streams.mean(axis=0) - a.streams.mean(axis=0), axis=-1)
    gaps = distance / np.maximum(size, 1e-12)
    held_out = None
    if min(len(a.prompts), len(b.prompts)) >= ENOUGH:
        held_out = _held_out(a.streams, b.streams)
    # The last layers turn the stream into the next word, so the sets differ
    # there by what they are about to say rather than by why.
    usable = max(1, int(np.ceil(0.8 * len(gaps))))
    score = gaps[:usable] + (0 if held_out is None else 10 * held_out[:usable])
    return Study(a, b, _directions(a.streams, b.streams), gaps, held_out,
                 int(np.argmax(score)))


def run_group(gguf: "GGUFFile", tokenizer, prompts: list[str],
              table: "PatchTable | None" = None,
              stop: Callable[[], bool] = lambda: False, base=None) -> Group:
    runner = BatchRunner(gguf, tokenizer, patch_table=table, stop=stop, base=base)
    streams, neurons, heads = [], [], []

    def keep(layer, active, mixed, stream):
        attention, feed_forward = runner.gains
        neurons.append(active * feed_forward)
        heads.append(runner.model.pad_heads(mixed * np.asarray(attention).reshape(-1, 1, 1)))
        streams.append(stream)

    runner.begin([tokenizer.encode(p) for p in prompts], keep)
    return Group(prompts, *(np.stack(x, axis=1) for x in (streams, neurons, heads)))


def study(gguf: "GGUFFile", tokenizer, a: list[str], b: list[str],
          table: "PatchTable | None" = None,
          stop: Callable[[], bool] = lambda: False, base=None) -> Study:
    if not a or not b:
        raise ValueError("both sets need at least one prompt")
    return compare_groups(run_group(gguf, tokenizer, a, table, stop, base),
                          run_group(gguf, tokenizer, b, table, stop, base))


def find_writers(found: Study, read, model, layer: int, count: int = 30) -> list[Writer]:
    """The heads and neurons, up to ``layer``, that write the gap at ``layer``.

    Shares are exact: together with the embeddings, all writers' shares add up
    to 1. Negative ones work against the difference.
    """
    direction = found.directions[layer]
    gap = float(direction @ (found.b.streams[:, layer].mean(axis=0)
                             - found.a.streams[:, layer].mean(axis=0)))
    if gap <= 0:
        return []
    writers: list[Writer] = []
    for n in range(layer + 1):
        roles = model.layers[n]
        reads = as_added(read, roles.attn_post_norm, direction) @ read(roles.attn_o)
        reads = model.pad_heads(reads.reshape(roles.heads, roles.head_dim))
        heads = [(g.heads[:, n].mean(axis=0) * reads).sum(axis=1) for g in (found.a, found.b)]
        means = np.stack([g.neurons[:, n].mean(axis=0) for g in (found.a, found.b)])
        neurons = means * onto(read, roles, as_added(read, roles.ffn_post_norm, direction), means)
        for kind, (one, two) in (("head", heads), ("ffn", neurons)):
            share = (two - one) / gap
            writers += [Writer(kind, n, int(i), float(one[i]), float(two[i]), float(share[i]))
                        for i in np.argsort(-np.abs(share))[:count] if share[i] != 0]
    return sorted(writers, key=lambda w: -abs(w.share))[:count]


@dataclass
class Trial:
    """One prompt's continuation with the original and the edited weights."""

    side: str                 # "A" | "B"
    prompt: str
    before: str = ""
    after: str = ""
    shift: float = 0.0        # KL divergence of the next-token prediction, in bits


@dataclass
class TrialReport:
    trials: list[Trial] = field(default_factory=list)

    def shift(self, side: str) -> float:
        found = [t.shift for t in self.trials if t.side == side]
        return float(np.mean(found)) if found else 0.0


def _shift(before: np.ndarray, after: np.ndarray) -> np.ndarray:
    def logs(scores):
        scores = scores.astype(np.float64)
        scores = scores - scores.max(axis=1, keepdims=True)
        return scores - np.log(np.exp(scores).sum(axis=1, keepdims=True))

    p, q = logs(before), logs(after)
    return np.maximum((np.exp(p) * (p - q)).sum(axis=1), 0.0) / np.log(2)


def try_out(gguf: "GGUFFile", tokenizer, prompts: list[tuple[str, str]], count: int,
            table: "PatchTable", stop: Callable[[], bool] = lambda: False,
            progress: Callable[[str], None] = lambda text: None) -> TrialReport:
    """Continue (side, prompt) pairs with the original and the edited weights."""
    if not prompts:
        raise ValueError("no prompts to test")
    ids = [tokenizer.encode(p) for _, p in prompts]
    texts, scores = [], []
    for name, edits in (("original", None), ("edited", table)):
        runner = BatchRunner(gguf, tokenizer, patch_table=edits, stop=stop, keep_weights=True)
        written, first = generate(runner, ids, count, lambda w, name=name: progress(
            f"{name} weights: {max(map(len, w))}/{count} tokens"))
        texts.append([tokenizer.decode(w) for w in written])
        scores.append(first)
    shifts = _shift(*scores)
    return TrialReport([Trial(side, prompt, texts[0][i], texts[1][i], float(shifts[i]))
                        for i, (side, prompt) in enumerate(prompts)])
