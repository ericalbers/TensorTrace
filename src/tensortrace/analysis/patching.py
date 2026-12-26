"""Activation patching: which parts cause a different answer?

Two prompts that end in different predictions are run. Then the second is run
again and again, each time with one piece of activity copied over from the
first: the stream of one token after one layer, the output of one head or one
layer's neurons, or a single neuron. The effect says how far that moves the
answer: 0 changes nothing, 1 gives the first prompt's full preference for its
own answer over the other's, and negative values push the other way.

Unlike a contribution (:mod:`tensortrace.exec.explain`), this includes what
later layers do with the change. Effects do not add up: parts can back each
other up, or do the same job twice.

In a model with parallel streams (Qwen 4), copying "the stream" copies all of
them. Its table of token sequences goes by the words themselves, so it still
sees the second prompt's, also when a word's vector is copied.

A copy has to be run from its layer to the end. All copies go through the model
together, each joining at its own layer, so that every weight is decoded for
all of them at once.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable

import numpy as np

from tensortrace.exec import ops
from tensortrace.exec.batch import BatchRunner
from tensortrace.exec.experts import write_sizes

from .compare import align

if TYPE_CHECKING:
    from tensortrace.edits import PatchTable
    from tensortrace.gguf import GGUFFile

_ROWS = 1024                # tokens sent through a layer at once
_HELD = 1 << 29             # bytes of streams held for the copies that run together
_NEURON_LAYERS = 4          # layers whose neurons are also tried one by one
_NEURONS = 32               # neurons tried in each of them


@dataclass(frozen=True)
class Effect:
    """What copying one part over, at every token that differs, does."""

    kind: str                   # "head" | "ffn" (one neuron)
    layer: int
    index: int
    effect: float
    chance: float               # of the first prompt's answer, afterwards


@dataclass
class Patching:
    source: list[str]           # token texts of the prompt copied from
    target: list[str]           # and of the one copied into
    pairs: list[tuple[int, int]]    # positions tried: (in source, in target)
    wanted: int                 # the source's answer
    other: int                  # the target's
    chances: tuple[float, float]    # of the wanted answer: source, target
    stream: np.ndarray          # effects (layers + 1, pairs); row 0 is the embedding
    heads: np.ndarray           # (layers, heads)
    mlps: np.ndarray            # (layers,), all neurons of a layer together
    parts: list[Effect] = field(default_factory=list)   # heads and neurons, strongest first
    unpaired: int = 0           # differing target tokens without a counterpart


@dataclass
class _Seen:
    """One prompt's activity: lists by layer, one row per token."""

    ids: list[int]
    scores: np.ndarray
    streams: list[np.ndarray]           # from the embedding on: layers + 1; every row has
                                        # all streams of a model with several
    heads: list[np.ndarray]
    neurons: list[np.ndarray]
    cache: dict


def _watch(runner: BatchRunner, ids: list[int]) -> _Seen:
    first = runner.embed(ids)
    if runner.model.streams:
        first = np.repeat(first[:, None], runner.model.streams, axis=1)
    kept: dict[str, list[np.ndarray]] = {"head": [], "ffn": [], "stream": [first]}

    def change(where, _layer, values):
        if where != "stream":
            kept[where].append(values.copy())
        return values
    runner.change = change
    scores = runner.begin([ids], on_pass=lambda *_: kept["stream"].append(
        runner.states.copy()))[0]
    runner.change = None
    return _Seen(ids, scores, kept["stream"], kept["head"], kept["ffn"], runner._cache[0])


@dataclass(frozen=True)
class _Copy:
    """One run of the target with one thing copied over in ``layer``.

    ``what`` is "stream" (as it enters the layer, for one pair of tokens),
    "head" or "ffn" (at all pairs); ``index`` is the pair, head or neuron, or a
    slice for all neurons.
    """

    layer: int
    what: str
    index: int | slice


def _layer_of(key, model) -> int:
    """Which layer an entry of a runner's cache belongs to."""
    if key == "sequence":
        return model.ngram.layer
    return key[1] if isinstance(key, tuple) else key


def _chances(scores: np.ndarray, token: int) -> np.ndarray:
    scores = scores.astype(np.float64)
    odds = np.exp(scores - scores.max(axis=-1, keepdims=True))
    return odds[..., token] / odds.sum(axis=-1)


def patch_activity(gguf: "GGUFFile", tokenizer, source: str, target: str,
                   wanted: int | None = None, other: int | None = None,
                   table: "PatchTable | None" = None, count: int = 20,
                   stop: Callable[[], bool] = lambda: False,
                   progress: Callable[[str], None] = lambda text: None,
                   base=None) -> Patching:
    """Copy activity from the run of ``source`` into the run of ``target``.

    ``wanted`` and ``other`` are the answers to weigh against each other, by
    default the likeliest next token after each prompt.
    """
    runner = BatchRunner(gguf, tokenizer, patch_table=table, stop=stop, keep_weights=True,
                         base=base)
    model = runner.model
    a, b = (_watch(runner, tokenizer.encode(p)) for p in (source, target))
    wanted = int(np.argmax(a.scores)) if wanted is None else wanted
    other = int(np.argmax(b.scores)) if other is None else other
    if wanted == other:
        raise ValueError(
            f"both prompts lead to {tokenizer.decode([wanted])!r}; use prompts with "
            "different answers, or name the two words to compare")
    goal, start = (float(s.scores[wanted] - s.scores[other]) for s in (a, b))
    if goal - start < 1e-3:
        raise ValueError(
            f"the first prompt does not favor {tokenizer.decode([wanted])!r} over "
            f"{tokenizer.decode([other])!r} any more than the second does")
    # up to the first difference both runs are identical
    same = 0
    while same < min(len(a.ids), len(b.ids)) and a.ids[same] == b.ids[same]:
        same += 1
    pairs = [(p, q) for p, q in align(a.ids, b.ids) if p >= same and q >= same]
    if not pairs or pairs[-1] != (len(a.ids) - 1, len(b.ids) - 1):
        raise ValueError("the prompts have no matching last word: let them differ earlier, "
                         "as in 'The capital of France is' and 'The capital of Germany is'")
    from_, into = (np.array(x) for x in zip(*pairs))
    into = into - same
    length = len(b.ids) - same          # only tokens from the first difference are run
    ends = np.stack([runner.stepper.read(model.output or model.token_embd, (t,)).reshape(-1)
                     for t in (wanted, other)])
    bias = runner.stepper._bias(model.output or model.token_embd)
    bias = np.float32(0.0) if bias is None else bias[[wanted, other]]

    def effects(states: np.ndarray) -> np.ndarray:
        h, _ = runner._enter(states, model.output_norm, model.out_mix)
        scores = ops.soft_cap((h @ ends.T + bias) * np.float32(model.logit_scale), model.final_cap)
        return (scores[:, 0] - scores[:, 1] - start) / (goal - start)

    def sweep(copies: list[_Copy], what: str) -> np.ndarray:
        """The target's final streams, one row per copy. ``copies`` are in layer order."""
        shape = b.streams[0].shape[1:]
        x = np.empty((len(copies), length, *shape), dtype=np.float32)
        joined = 0
        for layer in range(copies[0].layer, model.n_layers + 1):
            while joined < len(copies) and copies[joined].layer == layer:
                copy = copies[joined]
                x[joined] = b.streams[layer][same:]
                if copy.what == "stream":
                    x[joined, into[copy.index]] = a.streams[layer][from_[copy.index]]
                joined += 1
            if layer == model.n_layers:
                break
            progress(f"{what}: layer {layer + 1} of {model.n_layers}")
            before = {key: tuple(array[:, :same] for array in arrays)
                      for key, arrays in b.cache.items()
                      if same and _layer_of(key, model) == layer}
            step = max(1, _ROWS // length)
            for start_at in range(0, joined, step):
                rows = slice(start_at, min(start_at + step, joined))
                here, some = copies[rows], x[rows]
                runner.reset(len(here))
                runner.lengths = [same] * len(here)
                runner._cache = [dict(before) for _ in here]
                if model.ngram is not None:
                    for n in range(len(here)):
                        runner.saw(b.ids, n)
                now = [(n, c) for n, c in enumerate(here)
                       if c.layer == layer and c.what != "stream"]

                def change(where, _layer, values, now=now, layer=layer, count=len(here)):
                    shaped = values.reshape(count, length, *values.shape[1:])
                    for n, copy in now:
                        if copy.what == where:
                            theirs = (a.heads if where == "head" else a.neurons)[layer]
                            shaped[n, into, copy.index] = theirs[from_, copy.index]
                    return values
                runner.change = change if now else None
                x[rows] = runner.through(
                    some.reshape(-1, *shape), list(range(len(here))), [length] * len(here),
                    first=layer, end=layer + 1).reshape(some.shape)
        runner.change = None
        return x[:, -1].copy()

    def finals_of(copies: list[_Copy], what: str) -> np.ndarray:
        """:func:`sweep`, in as many rounds as memory asks for."""
        together = max(1, _HELD // (b.streams[0][0].nbytes * length))
        return np.concatenate([sweep(copies[n:n + together], what)
                               for n in range(0, len(copies), together)])

    # the stream, one token and one depth at a time; every head, and all neurons
    # of a layer together, at all these tokens
    copies = []
    for layer in range(model.n_layers + 1):
        copies += [_Copy(layer, "stream", n) for n in range(len(pairs))]
        if layer < model.n_layers:
            copies += [_Copy(layer, "head", h) for h in range(model.layers[layer].heads)]
            copies.append(_Copy(layer, "ffn", slice(None)))
    ends_here = finals_of(copies, "copying streams and heads")
    stream = np.zeros((model.n_layers + 1, len(pairs)))
    heads = np.full((model.n_layers, model.most_heads), np.nan)     # where there is none
    mlps = np.zeros(model.n_layers)
    finals: dict[tuple[str, int, int], np.ndarray] = {}
    for copy, effect, final in zip(copies, effects(ends_here), ends_here):
        if copy.what == "stream":
            stream[copy.layer, copy.index] = effect
        elif copy.what == "ffn":
            mlps[copy.layer] = effect
        else:
            heads[copy.layer, copy.index] = effect
            finals["head", copy.layer, copy.index] = final

    # single neurons, where a layer's neurons matter most
    copies = []
    for layer in sorted(int(n) for n in np.argsort(-np.abs(mlps))[:_NEURON_LAYERS]):
        change_in = np.abs(a.neurons[layer][from_] - b.neurons[layer][into + same]).max(axis=0)
        roles, read = model.layers[layer], runner.stepper.read
        size = (write_sizes(read, roles, change_in) if roles.blocks else np.linalg.norm(
            ops.as_added(read, roles.ffn_post_norm, read(roles.ffn_down).T), axis=1))
        copies += [_Copy(layer, "ffn", int(i)) for i in np.argsort(-change_in * size)[:_NEURONS]]
    ends_here = finals_of(copies, "copying single neurons")
    found_neurons = {}
    for copy, effect, final in zip(copies, effects(ends_here), ends_here):
        found_neurons["ffn", copy.layer, copy.index] = float(effect)
        finals["ffn", copy.layer, copy.index] = final

    every = {("head", n, h): float(heads[n, h]) for n in range(model.n_layers)
             for h in range(model.layers[n].heads)} | found_neurons
    best = sorted(every, key=lambda key: -abs(every[key]))[:count]
    chances = _chances(runner.next_scores(np.stack([finals[key] for key in best])), wanted)
    decode = tokenizer.decode
    return Patching(
        [decode([i]) for i in a.ids], [decode([i]) for i in b.ids], pairs, wanted, other,
        (float(_chances(a.scores, wanted)), float(_chances(b.scores, wanted))),
        stream, heads, mlps,
        [Effect(*key, every[key], float(c)) for key, c in zip(best, chances)],
        length - len(pairs))
