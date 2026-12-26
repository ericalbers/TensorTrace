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
    streams: list[np.ndarray]           # from the embedding on: layers + 1
    heads: list[np.ndarray]
    neurons: list[np.ndarray]
    cache: dict


def _watch(runner: BatchRunner, ids: list[int]) -> _Seen:
    kept: dict[str, list[np.ndarray]] = {"head": [], "ffn": [], "stream": [runner.embed(ids)]}

    def change(where, _layer, values):
        kept[where].append(values.copy())
        return values
    runner.change = change
    scores = runner.begin([ids])[0]
    runner.change = None
    return _Seen(ids, scores, kept["stream"], kept["head"], kept["ffn"], runner._cache[0])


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
    model.needs_one_stream("copying activity between prompts")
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
    norm = runner.stepper.read(model.output_norm)

    def effects(streams: np.ndarray) -> np.ndarray:
        h = ops.rms_norm(streams, norm, model.norm_eps, axis=-1)
        scores = ops.soft_cap((h @ ends.T + bias) * np.float32(model.logit_scale), model.final_cap)
        return (scores[:, 0] - scores[:, 1] - start) / (goal - start)

    def rerun(first: int, copies: int, prepare) -> np.ndarray:
        """Final streams of ``copies`` runs of the target from layer ``first`` on.

        ``prepare(x, numbers)`` changes the streams (copies, tokens, channels)
        of these copies and returns a ``BatchRunner.change`` or ``None``."""
        out, step = [], max(1, _ROWS // length)
        for begin in range(0, copies, step):
            numbers = range(begin, min(begin + step, copies))
            x = np.repeat(b.streams[first][None, same:], len(numbers), axis=0)
            runner.reset(len(numbers))
            runner.lengths = [same] * len(numbers)
            if same:
                runner._cache = [{n: tuple(a[:, :same] for a in arrays) for n, arrays in b.cache.items()
                                  if n >= first} for _ in numbers]
            runner.change = prepare(x, numbers)
            x = runner.through(x.reshape(-1, x.shape[-1]), list(range(len(numbers))),
                               [length] * len(numbers), first=first)
            out.append(x[length - 1::length])
        runner.change = None
        return np.concatenate(out)

    # the stream, one token and one depth at a time
    stream = np.zeros((model.n_layers + 1, len(pairs)))
    for depth in range(model.n_layers + 1):
        progress(f"stream after layer {depth - 1}" if depth else "word vectors")

        def one_token(x, numbers, depth=depth):
            for row, n in enumerate(numbers):
                x[row, into[n]] = a.streams[depth][from_[n]]
        stream[depth] = effects(rerun(depth, len(pairs), one_token))

    # every head, and all neurons of a layer together, at all these tokens
    heads = np.full((model.n_layers, model.most_heads), np.nan)     # where there is none
    mlps = np.zeros(model.n_layers)
    finals: dict[tuple[str, int, int], np.ndarray] = {}

    def swap(layer: int, choose):
        """Copy ``choose(copy)`` (an index, or a slice for all) in one layer."""
        def prepare(_x, numbers):
            def change(where, at, values):
                if at == layer:
                    shaped = values.reshape(len(numbers), length, *values.shape[1:])
                    for row, n in enumerate(numbers):
                        name, index = choose(n)
                        if name == where:
                            theirs = (a.heads if name == "head" else a.neurons)[layer]
                            shaped[row, into, index] = theirs[from_, index]
                return values
            return change
        return prepare
    for layer in range(model.n_layers):
        progress(f"heads of layer {layer}")
        many = model.layers[layer].heads
        ends_here = rerun(layer, many + 1, swap(
            layer, lambda n, many=many: ("head", n) if n < many else ("ffn", slice(None))))
        found = effects(ends_here)
        heads[layer, :many], mlps[layer] = found[:-1], found[-1]
        finals |= {("head", layer, h): ends_here[h] for h in range(many)}

    # single neurons, where a layer's neurons matter most
    found_neurons = {}
    for layer in np.argsort(-np.abs(mlps))[:_NEURON_LAYERS]:
        layer = int(layer)
        progress(f"neurons of layer {layer}")
        change_in = np.abs(a.neurons[layer][from_] - b.neurons[layer][into + same]).max(axis=0)
        roles, read = model.layers[layer], runner.stepper.read
        size = (write_sizes(read, roles, change_in) if roles.blocks else np.linalg.norm(
            ops.as_added(read, roles.ffn_post_norm, read(roles.ffn_down).T), axis=1))
        tried = [int(i) for i in np.argsort(-change_in * size)[:_NEURONS]]
        ends_here = rerun(layer, len(tried), swap(layer, lambda n: ("ffn", tried[n])))
        for index, effect, final in zip(tried, effects(ends_here), ends_here):
            found_neurons["ffn", layer, index] = float(effect)
            finals["ffn", layer, index] = final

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
