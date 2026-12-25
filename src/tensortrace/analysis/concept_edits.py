"""Turning concepts into weight edits.

Concepts are not in the weights: a layer's neurons produce them together. To
change one for good, :func:`fit_change` looks for the mix of the layer's neurons
that follows the concept's activity, and adds a small matrix to what these
neurons write: ``(factor - 1) x mix x what the concept writes``. The other
neurons' work and everything else the layer writes stay as they are.

The mix is learned from examples (ridge regression), so the prompts given must
be ones where the concept is active. It is checked on prompts left out. Where
it saw no example it changes little: it errs toward doing nothing.

:func:`separating` finds the concepts that tell two sets of prompts apart.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable

import numpy as np

from tensortrace.edits.surgery import LowRank, Surgery
from tensortrace.exec.batch import BatchRunner, Stopped

from .concepts import TOO_MANY, ConceptSet, Triggers, Turn, concept_name
from .roles import TEXTS
from .words import SENTENCE

if TYPE_CHECKING:
    from tensortrace.edits import PatchTable
    from tensortrace.gguf import GGUFFile

FEW = 5                     # active examples; with fewer the mix is a guess
_RIDGE = 0.1
_COMMON = 300               # common words that show when a concept is not active
_FOLDS = 5
_AT_ONCE = 1.5e9            # bytes of neuron activity held at a time
_BATCH = 64


@dataclass(frozen=True)
class Separating:
    """A concept that one set of prompts activates more than the other."""

    layer: int
    index: int
    a: float                # share of set A's prompts that activate it at any token
    b: float
    size: float             # how much more it writes in B than in A, on average

    @property
    def name(self) -> str:
        return concept_name(self.layer, self.index)


def separating(gguf: "GGUFFile", tokenizer, concepts: ConceptSet, a: list[str], b: list[str],
               count: int = 40, apart: float = 0.5, table: "PatchTable | None" = None,
               stop: Callable[[], bool] = lambda: False,
               progress: Callable[[str], None] = lambda text: None, base=None) -> list[Separating]:
    """Concepts active in a share of B that differs from A's by ``apart`` or more,
    those that write the most first. The first token is left out: it activates
    thousands."""
    if not a or not b:
        raise ValueError("both sets need at least one prompt")
    runner = BatchRunner(gguf, tokenizer, patch_table=table, stop=stop, base=base)
    concepts.check(runner.model)
    prompts = [tokenizer.encode(p) for p in (*a, *b)]
    reads: list[np.ndarray] = []

    def keep(_layer, before, after):
        reads.append(before)
        return after
    runner.mlp = keep
    runner.begin(prompts, scores=False)
    owner, first = _owners(prompts)
    found: list[Separating] = []
    for layer, before in enumerate(reads):
        progress(f"comparing concepts, layer {layer}")
        if stop():
            raise Stopped
        rows, index, values, counts = concepts.active(layer, before[~first])
        fine = counts[rows] <= TOO_MANY
        rows, index, values = rows[fine], index[fine], values[fine]
        used, at = np.unique(index, return_inverse=True)
        if not len(used):
            continue
        most = np.zeros((len(prompts), len(used)), dtype=np.float32)
        np.maximum.at(most, (owner[~first][rows], at), values)
        one, two = most[:len(a)], most[len(a):]
        shares = (one > 0).mean(axis=0), (two > 0).mean(axis=0)
        passing = np.flatnonzero(np.abs(shares[1] - shares[0]) >= apart)
        if len(passing):
            size = np.linalg.norm(concepts.writes(layer, used[passing]), axis=1)
            more = (two.mean(axis=0) - one.mean(axis=0))[passing] * size
            found += [Separating(layer, int(used[n]), float(shares[0][n]), float(shares[1][n]),
                                 float(m)) for n, m in zip(passing, more)]
    return sorted(found, key=lambda s: -abs(s.size))[:count]


def _owners(prompts: list[list[int]]) -> tuple[np.ndarray, np.ndarray]:
    """For every token, its prompt's number and whether it is the first one."""
    lengths = [len(ids) for ids in prompts]
    first = np.zeros(sum(lengths), dtype=bool)
    first[np.cumsum([0, *lengths[:-1]])] = True
    return np.repeat(np.arange(len(prompts)), lengths), first


@dataclass(frozen=True)
class Fit:
    """How well a mix of neurons follows one concept."""

    layer: int
    index: int
    examples: int           # tokens where it was active
    follows: float          # share of its activity reproduced in prompts left out;
                            # nan without enough examples

    @property
    def name(self) -> str:
        return concept_name(self.layer, self.index)

    @property
    def weak(self) -> bool:
        return self.examples < FEW or not self.follows >= 0.5


def change_label(turns: list[Turn]) -> str:
    names = ", ".join(concept_name(t.layer, t.index) for t in turns[:3])
    more = f" and {len(turns) - 3} more" if len(turns) > 3 else ""
    factors = {t.factor for t in turns}
    if factors == {0}:
        return f"switch off concept{'s' if len(turns) > 1 else ''} {names}{more}"
    by = f"{factors.pop():g}" if len(factors) == 1 else "different factors"
    return f"multiply concept{'s' if len(turns) > 1 else ''} {names}{more} by {by}"


def fit_change(gguf: "GGUFFile", tokenizer, plain, concepts: ConceptSet, triggers: Triggers,
               turns: list[Turn], prompts: list[str], table: "PatchTable | None" = None,
               stop: Callable[[], bool] = lambda: False,
               progress: Callable[[str], None] = lambda text: None,
               base=None) -> tuple[Surgery, list[Fit]]:
    """The weight change that multiplies concepts, and how well it follows them.

    ``prompts`` go through ``tokenizer``, which may add the chat format; the
    built-in examples go through ``plain``.
    """
    turns = list({(t.layer, t.index): t for t in turns}.values())
    if not turns:
        raise ValueError("choose at least one concept to change")
    runner = BatchRunner(gguf, tokenizer, patch_table=table, stop=stop, keep_weights=True,
                         base=base)
    concepts.check(runner.model)
    words = dict.fromkeys(w for t in turns for w, _ in triggers.of(t.layer, t.index))
    words |= dict.fromkeys(triggers.words[::max(1, len(triggers.words) // _COMMON)])
    encoded = [tokenizer.encode(p) for p in prompts]
    known = (plain.encode(text) for text in (*TEXTS, *(f"{SENTENCE} {w}" for w in words)))
    encoded += [ids for ids in known if len(ids) <= runner.model.context_length]
    encoded = [ids for ids in encoded if len(ids) > 1]
    owner, first = _owners(encoded)
    owner = owner[~first]
    layers = sorted({t.layer for t in turns})
    size = 4 * len(owner) * (runner.model.intermediate_dim + runner.model.hidden_dim)
    each = max(1, int(_AT_ONCE // size))
    changes: list[LowRank] = []
    fits: dict[tuple[int, int], Fit] = {}
    for start in range(0, len(layers), each):
        some = layers[start:start + each]
        progress(f"reading {len(encoded)} examples")
        neurons, reads = _capture(runner, encoded, some, ~first)
        for layer in some:
            progress(f"fitting layer {layer}")
            if stop():
                raise Stopped
            mine = [t for t in turns if t.layer == layer]
            index = [t.index for t in mine]
            wanted = concepts.activity(layer, reads.pop(layer), index).astype(np.float64)
            mix, follows = _mix(neurons.pop(layer).astype(np.float64), wanted, owner)
            for t, y, f in zip(mine, wanted.T, follows):
                fits[t.layer, t.index] = Fit(t.layer, t.index, int((y > 0).sum()), float(f))
            more = np.array([t.factor - 1 for t in mine], dtype=np.float32)
            changes.append(LowRank(runner.model.layers[layer].ffn_down,
                                   (concepts.writes(layer, index) * more[:, None]).T,
                                   mix.T.astype(np.float32)))
    if not any(f.examples for f in fits.values()):
        raise ValueError("none of these concepts was active in the prompts given; give prompts "
                         "in which they are, such as those where you noticed them")
    return (Surgery(change_label(turns), tuple(changes)),
            [fits[t.layer, t.index] for t in turns])


def _capture(runner: BatchRunner, encoded: list[list[int]], layers: list[int], kept: np.ndarray):
    """What the neurons of ``layers`` do and read, one row per token that is kept."""
    neurons: dict[int, list] = {n: [] for n in layers}
    reads: dict[int, list] = {n: [] for n in layers}
    at = 0

    def look(kind, layer, values):
        if kind == "ffn" and layer in neurons:
            neurons[layer].append(values[here])
        return values

    def keep(layer, before, after):
        if layer in reads:
            reads[layer].append(before[here])
        return after
    runner.change, runner.mlp = look, keep
    for start in range(0, len(encoded), _BATCH):
        some = encoded[start:start + _BATCH]
        count = sum(map(len, some))
        here = kept[at:at + count]
        at += count
        runner.begin(some, scores=False)
    runner.change = runner.mlp = None
    return ({n: np.concatenate(v) for n, v in neurons.items()},
            {n: np.concatenate(v) for n, v in reads.items()})


def _mix(neurons: np.ndarray, wanted: np.ndarray, owner: np.ndarray):
    """Weights of the neurons that add up to each column of ``wanted``, and the
    share of it that they reproduce in examples left out."""
    active = (wanted > 0).any(axis=1)
    # the few tokens with an active concept count as much as all the others
    weight = np.sqrt(1 + active * ((~active).sum() / max(active.sum(), 1)))[:, None]
    scaled = neurons * weight
    alike = scaled @ scaled.T
    ridge = _RIDGE * np.trace(alike) / len(alike) + 1e-12

    def solve(rows):
        part = alike[np.ix_(rows, rows)]
        part[np.diag_indices(len(part))] += ridge
        return np.linalg.solve(part, wanted[rows] * weight[rows])
    guess = np.zeros_like(wanted)
    # neighbors in the list are alike (A's prompts, B's prompts, words): deal them out
    fold = owner % _FOLDS
    for n in range(_FOLDS):
        out, rest = np.flatnonzero(fold == n), np.flatnonzero(fold != n)
        if len(out) and len(rest) and active[out].any():
            guess[out] = alike[np.ix_(out, rest)] @ solve(rest) / weight[out]
    total = (wanted ** 2).sum(axis=0)
    missed = ((guess - wanted) ** 2).sum(axis=0)
    enough = (wanted > 0).sum(axis=0) >= FEW
    follows = np.where(enough, 1 - missed / np.maximum(total, 1e-30), np.nan)
    return scaled.T @ solve(np.arange(len(wanted))), follows
