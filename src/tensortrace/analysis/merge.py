"""Making a child of two models, and finding out whether it was worth it.

Sample texts serve twice: most passages set the few numbers of the gate, or
the map of a stitch; every third passage is only used to compare the child
with both parents. All are measured in bits per word, as their tokens differ:
how surprised a model is by the text. Lower is better.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from tensortrace.exec.batch import Stopped
from tensortrace.exec.child import (
    Blend, Gate, Parent, Stitch, Track, Translation, chances, gather, track,
)
from tensortrace.exec.vocabulary import Interpreter

_WORDS = 75             # per passage
PASSAGES = 45           # of each text, by default
_RESTRAINT = 1e-3


@dataclass
class Row:
    """One text's result, in bits per word of the passages held back."""

    name: str
    words: int
    first: float
    second: float
    child: float

    @property
    def gain(self) -> float:
        """Over the better parent, as a share of its bits."""
        return 1 - self.child / min(self.first, self.second)


def split_text(text: str, most: int = PASSAGES) -> list[str]:
    """Passages of about 75 words, spread evenly over a text; its layout is kept."""
    starts = [m.start() for m in re.finditer(r"\S+", text)][::_WORDS]
    parts = [text[a:b].strip() for a, b in zip(starts, [*starts[1:], len(text)])]
    if len(parts) > 1 and len(parts[-1].split()) < _WORDS // 2:
        parts.pop()
    if len(parts) > most:
        parts = [parts[i] for i in np.linspace(0, len(parts) - 1, most).astype(int)]
    return parts


def _split(texts: dict[str, str], most: int) -> tuple[list, list]:
    """``(name, passage)`` to learn from, and to test on."""
    learn, test = [], []
    for name, text in texts.items():
        parts = split_text(text, most)
        if len(parts) < 6:
            raise ValueError(f"{name} is too short: {6 * _WORDS} words or more are needed")
        for i, part in enumerate(parts):
            (test if i % 3 == 2 else learn).append((name, part))
    return learn, test


def _bits(p) -> float:
    return float(-np.log2(np.maximum(p, 1e-9)).sum())


def _own(reading: tuple) -> float:
    ids, _, p, _ = reading
    return _bits(p[np.arange(len(ids) - 1), ids[1:]])


def bits_per_word(parent: Parent, texts: dict[str, str], most: int = PASSAGES,
                  stop=lambda: False) -> dict[str, float]:
    """How surprised one model is by each text; lower is better."""
    out = {}
    for name, text in texts.items():
        parts = split_text(text, most)
        total = 0.0
        for reading in parent.read(parts):
            if stop():
                raise Stopped
            total += _own(reading)
        out[name] = total / sum(len(part.split()) for part in parts)
    return out


def _rows(test: list, first: list[float], second: list[float], child: list[float]) -> list[Row]:
    out = []
    for name in dict.fromkeys(n for n, _ in test):
        mine = [i for i, (n, _) in enumerate(test) if n == name]
        words = sum(len(test[i][1].split()) for i in mine)
        out.append(Row(name, words, *(sum(v[i] for i in mine) / words
                                      for v in (first, second, child))))
    return out


def make_blend(first: Parent, second: Parent, texts: dict[str, str], most: int = PASSAGES,
               writer: int | None = None, stop=lambda: False, progress=lambda text: None,
               ) -> tuple[Blend, int, list[Row], dict]:
    """Fit the gate; without ``writer``, try both ways round and keep the better."""
    learn, test = _split(texts, most)
    both = learn + test
    parents = (first, second)
    ways = [0, 1] if writer is None else [writer]
    bridges = {w: Interpreter(parents[1 - w].vocabulary, parents[w].vocabulary) for w in ways}
    tracks: dict[int, list[Track]] = {w: [] for w in ways}
    alone: list[list[float]] = [[], []]
    passages = [text for _, text in both]
    for n, readings in enumerate(zip(first.read(passages), second.read(passages))):
        if stop():
            raise Stopped
        if n % 8 == 0:
            progress(f"reading passage {n + 1} of {len(both)}")
        for w in ways:
            tracks[w].append(track(bridges[w], readings[w], readings[1 - w], passages[n]))
        for p in (0, 1):
            alone[p].append(_own(readings[p]))
    gates, cost = {}, {}
    for w in ways:
        mine = tracks[w][:len(learn)]
        gates[w] = Gate.fit(*(np.concatenate([getattr(t, part) for t in mine])
                              for part in ("inputs", "own", "other")))
        cost[w] = sum(_bits(t.child(gates[w])) for t in mine)
    best = min(ways, key=cost.get)
    held = tracks[best][len(learn):]
    rows = _rows(test, alone[0][len(learn):], alone[1][len(learn):],
                 [_bits(t.child(gates[best])) for t in held])
    shares = {name: float(np.mean(np.concatenate(
        [gates[best](t.inputs) for t, (n, _) in zip(held, test) if n == name])))
        for name in texts}
    return (Blend(parents[best], parents[1 - best], gates[best], bridges[best]), best, rows,
            {"listener_share": shares})


def make_stitch(first: Parent, second: Parent, texts: dict[str, str], most: int = PASSAGES,
                join: tuple[int, int] | None = None, stop=lambda: False,
                progress=lambda text: None) -> tuple[Stitch, list[Row], dict]:
    """Fit the map from the first parent's middle to the second's.

    ``join`` gives the depths (layers passed) of the first parent that is read
    and of the second that goes on. The map also reads the first parent
    halfway there, and the second's embedding of the current token: without
    that, which token it was gets blurred.
    """
    a, b = first.runner.model.n_layers, second.runner.model.n_layers
    deep, depth = join or (round(0.75 * a), round(0.56 * b))
    if not (1 <= deep <= a and 1 <= depth < b):
        raise ValueError(f"join after 1-{a} layers of the first model and 1-{b - 1} "
                         "of the second")
    sources = [(0, d) for d in sorted({max(1, round(deep * 0.57)), deep})] + [(1, 0)]
    depths = tuple(d for p, d in sources if p == 0)
    learn, test = _split(texts, most)

    def collect(passages, scores):
        inputs, goals, exact, counts, readings = [], [], [], [], []
        for n, (one, two) in enumerate(zip(first.read(passages, depths, scores),
                                           second.read(passages, (0, depth), scores))):
            if stop():
                raise Stopped
            if n % 8 == 0:
                progress(f"reading passage {n + 1} of {len(passages)}")
            inputs.append(gather(sources, one, two).astype(np.float32))
            goals.append(two[3][depth].copy())
            good = np.isin(two[1], one[1])
            good[0] = False                     # a first token's state is like no other
            exact.append(good)
            counts.append(len(two[0]))
            readings.append((two[0], _own(one), _own(two)) if scores else None)
        return np.concatenate(inputs), np.concatenate(goals), np.concatenate(exact), counts, readings

    x, y, good, counts, _ = collect([t for _, t in learn], False)
    starts = np.r_[0, np.cumsum(counts)[:-1]]
    usual_first = y[starts].mean(axis=0)
    progress("fitting the map")

    def fit(x, sources):
        middle, scale = x[good].mean(axis=0), x[good].std(axis=0) + 1e-6
        z, goal = (x[good] - middle) / scale, y[good].mean(axis=0)
        square = (z.T @ z).astype(np.float64)
        square[np.diag_indices_from(square)] += _RESTRAINT * np.trace(square) / len(square)
        weights = np.linalg.solve(square, z.T @ (y[good] - goal)).astype(np.float32)
        return Translation(sources, depth, middle, scale, weights, goal, usual_first)
    plan = fit(x, sources)
    width = second.runner.model.hidden_dim
    blind = fit(x[:, -width:], [(1, 0)])        # the same without the first parent
    x, y, _, counts, readings = collect([t for _, t in test], True)

    def surprise(moved: np.ndarray) -> list[float]:
        out, at, run = [], 0, second.runner
        for count, (ids, _, _) in zip(counts, readings):
            part = moved[at:at + count].copy()
            part[0] = usual_first
            at += count
            run.reset(1)
            p = chances(run.next_scores(run.through(part, [0], [count], first=depth)))
            out.append(_own((ids, None, p, None)))
        return out
    progress("testing")
    rows = _rows(test, [r[1] for r in readings], [r[2] for r in readings], surprise(plan(x)))
    without = _rows(test, *[surprise(blind(x[:, -width:]))] * 3)
    return Stitch(first, second, plan), rows, {
        "learned_from_tokens": int(good.sum()),
        "without_first": {row.name: row.child for row in without}}
