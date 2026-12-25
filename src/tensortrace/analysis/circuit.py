"""A circuit: how a prompt's words lead to its answer, through concepts.

For one run, the attention patterns and the norms' gains are held at the values
they had. Everything between two feed-forward layers is then linear, so what a
concept receives is an exact sum over all that was written before it: word
vectors, concepts of earlier layers at any token, and, for every feed-forward
output, the part that no concept explains. The answer's score is taken apart in
the same way. Going back from the answer, the parts that matter most are
followed first (as in Ameisen et al. 2025, "Circuit Tracing").

What this does not show: why attention looked where it did, and what happens
when a change is large enough to alter norms or attention. So the prompt is also
run without each listed concept, which is the number to trust.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import TYPE_CHECKING, Callable

import numpy as np

from tensortrace.exec.batch import BatchRunner, Stopped

from .concepts import TOO_MANY, ConceptSet, concept_name, softmax

if TYPE_CHECKING:
    from tensortrace.edits import PatchTable
    from tensortrace.gguf import GGUFFile

MOST_TOKENS = 64            # of a prompt; the work grows with its square
FOLLOWED = 256              # concepts whose own inputs are worked out
_BATCH = 32
_EDGES = 0.02               # weaker shares of a node's input are not listed
_EACH = 8                   # nor more edges than this into one node


@dataclass(frozen=True)
class Node:
    """``kind``: "word" (a token's vector), "concept", "unexplained" (what the
    concepts of a layer leave out at a token) or "answer"."""

    kind: str
    layer: int                  # -1 for words, the number of layers for the answer
    token: int
    index: int                  # of the concept or token id; -1 for "unexplained"
    activity: float
    influence: float            # share of the answer's score that passes through it
    push: float                 # what it adds directly to the answer's score
    real: float | None = None   # what the score loses in a run without this concept (at
                                # this token), and the answer's chance then; None: not a
    without: float | None = None    # concept

    @property
    def name(self) -> str:
        return concept_name(self.layer, self.index) if self.kind == "concept" else self.kind


@dataclass(frozen=True)
class Edge:
    source: int                 # numbers in Circuit.nodes
    target: int
    weight: float               # what the source adds to what the target receives
    share: float                # of all that the target receives, signs aside


@dataclass
class Circuit:
    tokens: list[str]
    answer: int                 # token id
    other: int | None           # the answer it is weighed against, or None: the average token
    chance: float
    score: float                # of the answer, over the other or the average token
    nodes: list[Node]           # the answer first, then by influence
    edges: list[Edge]
    ends: dict[str, float]      # where the influence comes from in the end: "words",
                                # "first token" and "unexplained" (what concepts leave
                                # out there and elsewhere), "not followed"; adds up to 1

    def into(self, node: int) -> list[Edge]:
        return sorted((e for e in self.edges if e.target == node), key=lambda e: -e.share)

    def out_of(self, node: int) -> list[Edge]:
        return sorted((e for e in self.edges if e.source == node), key=lambda e: -e.share)

    def as_data(self) -> dict:
        """For JSON: everything, with concept names."""
        return {"tokens": self.tokens, "answer": self.answer, "against": self.other,
                "p": self.chance, "score": self.score, "ends": self.ends,
                "nodes": [{"name": n.name, **asdict(n)} for n in self.nodes],
                "edges": [asdict(e) for e in self.edges]}


class Tracer:
    """One prompt's run, ready to be taken apart."""

    def __init__(self, gguf: "GGUFFile", tokenizer, concepts: ConceptSet, prompt: str,
                 table: "PatchTable | None" = None, stop: Callable[[], bool] = lambda: False,
                 progress: Callable[[str], None] = lambda text: None, base=None) -> None:
        self.ids = tokenizer.encode(prompt)
        if not self.ids:
            raise ValueError("the prompt is empty")
        if len(self.ids) > MOST_TOKENS:
            raise ValueError(f"the prompt has {len(self.ids)} tokens; a circuit can be drawn "
                             f"for at most {MOST_TOKENS}")
        self.concepts, self.stop = concepts, stop
        self.runner = runner = BatchRunner(gguf, tokenizer, patch_table=table, stop=stop,
                                           keep_weights=True, base=base)
        self.model = model = runner.model
        concepts.check(model)
        eps, read = model.norm_eps, runner.stepper.read

        def gain(x: np.ndarray) -> np.ndarray:
            return 1 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)

        self.embedded = runner.embed(self.ids)
        self.attention: list[np.ndarray] = []       # by layer: (heads, reading, read)
        self.attn_gain: list[np.ndarray] = []       # by layer: (tokens, channels)
        self.ffn_gain: list[np.ndarray] = []
        wrote: list[tuple[np.ndarray, np.ndarray]] = []
        stream = [self.embedded]

        def keep(_layer, before, after):
            wrote.append((before, after))
            return after

        def finish(layer, attention, x):
            roles = model.layers[layer]
            self.attention.append(attention[0])
            self.attn_gain.append(gain(stream[-1]) * read(roles.attn_norm))
            self.ffn_gain.append(gain(x - wrote[layer][1]) * read(roles.ffn_norm))
            stream.append(x)
        runner.mlp = keep
        self.scores = runner.begin([self.ids], on_pass=finish)[0]
        runner.mlp = None
        self.final = stream[-1]
        self.final_gain = gain(self.final[-1]) * read(model.output_norm)
        self.inputs = [before for before, _ in wrote]

        # the sources: concepts one after another, and what they leave out
        self.first = [0]                            # number of each layer's first concept
        rows, indices, values = [], [], []
        self.written: list[np.ndarray] = []         # by layer: activity x what it writes
        self.left_out: list[np.ndarray] = []        # by layer: (tokens, channels)
        self.rests: list[np.ndarray] = []           # by layer: what is always added
        for layer, (before, after) in enumerate(wrote):
            if stop():
                raise Stopped
            progress(f"concepts of layer {layer}")
            r, c, v, counts = concepts.active(layer, before)
            readable = counts <= TOO_MANY           # the others count as unexplained
            keep_these = readable[r]
            r, c, v = r[keep_these], c[keep_these], v[keep_these]
            used, at = np.unique(c, return_inverse=True)
            writes = concepts.writes(layer, used)[at] * v[:, None]
            rest = concepts.rest(layer) * readable[:, None]
            told = rest.copy()
            np.add.at(told, r, writes)
            rows.append(r)
            indices.append(c)
            values.append(v)
            self.written.append(writes)
            self.left_out.append(after - told)
            self.rests.append(rest)
            self.first.append(self.first[-1] + len(r))
        self.token, self.index, self.activity = (
            np.concatenate(x) for x in (rows, indices, values))
        self.layer = np.repeat(np.arange(model.n_layers), np.diff(self.first))

    def back(self, layers: np.ndarray, start: np.ndarray):
        """What each source adds to several targets.

        ``start`` (targets, tokens, channels) says how each target reads the
        stream just before the feed-forward part of its layer; the number of
        layers stands for the end of the model. Returns arrays with one row per
        target: for concepts, for what they leave out (layers x tokens), for the
        words' vectors, and for the constants."""
        read, model = self.runner.stepper.read, self.model
        count, length = start.shape[:2]
        from_concepts = np.zeros((count, self.first[-1]), dtype=np.float32)
        from_left = np.zeros((count, model.n_layers, length), dtype=np.float32)
        constant = np.zeros(count, dtype=np.float32)
        grad = np.zeros_like(start)
        for layer in range(int(layers.max()), -1, -1):
            if self.stop():
                raise Stopped
            if layer < model.n_layers:
                # the feed-forward part of this layer is read by later targets only
                if len(self.written[layer]):
                    span = slice(self.first[layer], self.first[layer + 1])
                    tokens = self.token[span]
                    for t in np.unique(tokens):
                        mine = np.flatnonzero(tokens == t)
                        from_concepts[:, span.start + mine] = grad[:, t] @ self.written[layer][mine].T
                from_left[:, layer] = np.einsum("btc,tc->bt", grad, self.left_out[layer])
                constant += np.einsum("btc,tc->b", grad, self.rests[layer])
            grad += start * (layers == layer)[:, None, None]
            if layer == model.n_layers:
                continue
            roles = model.layers[layer]
            heads, size = model.n_heads, model.head_dim
            asked = (grad @ read(roles.attn_o)).reshape(count, length, heads, size)
            bias = self.runner.stepper._bias(roles.attn_o)
            if bias is not None:
                constant += (grad @ bias).sum(axis=1)
            moved = np.einsum("bqhd,hqp->bphd", asked, self.attention[layer], optimize=True)
            # heads of a group share their values
            moved = moved.reshape(count, length, model.n_kv_heads, -1, size).sum(axis=3)
            moved = moved.reshape(count, length, -1)
            bias = self.runner.stepper._bias(roles.attn_v)
            if bias is not None:
                constant += (moved @ bias).sum(axis=1)
            grad = grad + moved @ read(roles.attn_v) * self.attn_gain[layer]
        from_words = np.einsum("btc,tc->bt", grad, self.embedded)
        return from_concepts, from_left, from_words, constant

    def into_concepts(self, which: np.ndarray):
        """:meth:`back` for concepts, by their numbers."""
        start = np.zeros((len(which), len(self.ids), self.model.hidden_dim), dtype=np.float32)
        for row, n in enumerate(which):
            layer, token = int(self.layer[n]), int(self.token[n])
            start[row, token] = (self.concepts.reads(layer, [int(self.index[n])])[0]
                                 * self.ffn_gain[layer][token])
        return self.back(self.layer[which], start)

    def reading(self, answer: int, other: int | None) -> np.ndarray:
        """How the last stream is read for the score of ``answer``."""
        model, stepper = self.model, self.runner.stepper
        tensor = model.output or model.token_embd
        wanted = stepper.read(tensor, (answer,)).reshape(-1)
        if other is not None:
            return (wanted - stepper.read(tensor, (other,)).reshape(-1)) * self.final_gain
        total, sums = stepper.gguf.tensor_infos[tensor].shape[0], 0.0
        step = stepper.logits_chunk or stepper.chunk_size
        for at in range(0, total, step):
            sums = sums + stepper.read(tensor, (slice(at, min(at + step, total)),)).sum(axis=0)
        return (wanted - sums / total) * self.final_gain

    def into_answer(self, answer: int, other: int | None):
        start = np.zeros((1, len(self.ids), self.model.hidden_dim), dtype=np.float32)
        start[0, -1] = self.reading(answer, other)
        return self.back(np.array([self.model.n_layers]), start)


def _influences(order, inputs, count: int):
    """Hand the answer's influence down through every node that was followed.

    ``inputs[n]`` holds the shares of node ``n``'s sources; ``order`` lists the
    followed nodes from the last layer to the first."""
    influence = np.zeros(count)
    influence += inputs[-1]
    for n in order:
        influence += influence[n] * inputs[n]
    return influence


def _measure(tracer: Tracer, answer: int, other: int | None, numbers: list[int]):
    """Run the prompt again without each concept; ``(score lost, chance)`` for each.

    The whole model reacts here: later layers often make up for what is missing,
    which the graph, with attention and gains held still, cannot show."""
    runner, length = tracer.runner, len(tracer.ids)

    def score(scores):
        return scores[answer] - (scores.mean() if other is None else scores[other])
    whole, found = score(tracer.scores), []
    for at in range(0, len(numbers), _BATCH):
        part = numbers[at:at + _BATCH]

        def change(layer, before, after):
            for row, n in enumerate(part):
                if tracer.layer[n] == layer:
                    index, place = [int(tracer.index[n])], row * length + int(tracer.token[n])
                    after[place] -= (tracer.concepts.activity(layer, before[place:place + 1], index)
                                     @ tracer.concepts.writes(layer, index))[0]
            return after
        runner.mlp = change
        try:
            scores = runner.begin([tracer.ids] * len(part))
        finally:
            runner.mlp = None
        chances = softmax(scores)[:, answer]
        found += [(float(whole - score(x)), float(c)) for x, c in zip(scores, chances)]
    return found


def trace_circuit(gguf: "GGUFFile", tokenizer, concepts: ConceptSet, prompt: str,
                  answer: int | None = None, other: int | None = None, count: int = 40,
                  table: "PatchTable | None" = None, stop: Callable[[], bool] = lambda: False,
                  progress: Callable[[str], None] = lambda text: None, base=None,
                  leave_out: Callable[[int, int], bool] = lambda layer, index: False,
                  measure: bool = True) -> Circuit:
    """The ``count`` most influential nodes behind an answer, and their edges.

    With ``measure``, the prompt also runs without each listed concept.

    ``leave_out(layer, index)`` keeps concepts out of the list, such as those
    that are always active; influence still passes through them.
    """
    tracer = Tracer(gguf, tokenizer, concepts, prompt, table, stop, progress, base)
    answer = int(np.argmax(tracer.scores)) if answer is None else answer
    if answer == other:
        raise ValueError("the two answers are the same token")
    n_concepts, length = tracer.first[-1], len(tracer.ids)
    n_left = tracer.model.n_layers * length
    everything = n_concepts + n_left + length       # concepts, left out, words

    def rows(found):
        """Amounts per target over all sources, and their shares."""
        amounts = np.concatenate([found[0], found[1].reshape(len(found[1]), -1), found[2]], axis=1)
        total = np.abs(amounts).sum(axis=1, keepdims=True, dtype=np.float64)
        return amounts, np.abs(amounts) / np.maximum(total, 1e-30)
    amounts, shares = rows(tracer.into_answer(answer, other))
    into, inputs = {-1: amounts[0]}, {-1: shares[0]}
    influence = inputs[-1].copy()
    while len(inputs) - 1 < min(FOLLOWED, n_concepts):
        waiting = influence[:n_concepts].copy()
        waiting[[n for n in inputs if n >= 0]] = 0
        chosen = np.argsort(-waiting)[:_BATCH]
        chosen = chosen[waiting[chosen] > 1e-5]
        if not len(chosen):
            break
        progress(f"following {len(inputs) - 1 + len(chosen)} concepts back")
        amounts, shares = rows(tracer.into_concepts(chosen))
        for n, a, s in zip(chosen.tolist(), amounts, shares):
            into[n], inputs[n] = a, s
        order = sorted((n for n in inputs if n >= 0), key=lambda n: -tracer.layer[n])
        influence = _influences(order, inputs, everything)

    left = influence[n_concepts:n_concepts + n_left].reshape(-1, length)
    followed = np.zeros(n_concepts, dtype=bool)
    followed[[n for n in inputs if n >= 0]] = True
    ends = {"words": float(influence[n_concepts + n_left:].sum()),
            "first token": float(left[:, 0].sum()),
            "unexplained": float(left[:, 1:].sum()),
            "not followed": float(influence[:n_concepts][~followed].sum())}

    def node(n: int) -> Node:
        numbers = float(influence[n]), float(into[-1][n])
        if n < n_concepts:
            return Node("concept", int(tracer.layer[n]), int(tracer.token[n]),
                        int(tracer.index[n]), float(tracer.activity[n]), *numbers)
        if n < n_concepts + n_left:
            layer, token = divmod(n - n_concepts, length)
            return Node("unexplained", layer, token, -1, 1.0, *numbers)
        token = n - n_concepts - n_left
        return Node("word", -1, token, tracer.ids[token], 1.0, *numbers)
    listed = []
    for n in np.argsort(-influence).tolist():
        if len(listed) >= count or influence[n] <= 0:
            break
        if n >= n_concepts or not leave_out(int(tracer.layer[n]), int(tracer.index[n])):
            listed.append(n)
    score = float(tracer.reading(answer, other) @ tracer.final[-1])
    nodes = [Node("answer", tracer.model.n_layers, length - 1, answer, 1.0, 1.0, score),
             *map(node, listed)]
    if measure:
        places = [i for i, n in enumerate(nodes) if n.kind == "concept"]
        progress(f"running without each of {len(places)} concepts")
        for i, (real, chance) in zip(places, _measure(tracer, answer, other,
                                                      [listed[i - 1] for i in places])):
            nodes[i] = replace(nodes[i], real=real, without=chance)
    edges, number = [], {n: i + 1 for i, n in enumerate(listed)}
    for target, place in [(-1, 0), *number.items()]:
        if target not in inputs:
            continue
        share = inputs[target]
        best = sorted((n for n in number if share[n] >= _EDGES), key=lambda n: -share[n])[:_EACH]
        edges += [Edge(number[n], place, float(into[target][n]), float(share[n])) for n in best]
    return Circuit([tokenizer.decode([i]) for i in tracer.ids], answer, other,
                   float(softmax(tracer.scores)[answer]), score, nodes, edges, ends)
