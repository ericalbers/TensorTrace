"""One head, neuron or expert: what is measured about it, and a run without it."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable

import numpy as np

from tensortrace.edits.recipe import part_name
from tensortrace.exec.batch import BatchRunner, Stopped
from tensortrace.exec.experts import find_block, write_sizes
from tensortrace.exec.ops import as_added, attention_shares

from .roles import LOOKS

if TYPE_CHECKING:
    from tensortrace.edits import PatchTable
    from tensortrace.exec import ExecutionStepper, Recording
    from tensortrace.gguf import GGUFFile

    from .roles import Roles

#: The most tokens, over all copies of a prompt, that are run at once.
_ROWS = 2048


def describe_part(stepper: "ExecutionStepper", found: "Roles | None", kind: str, layer: int,
                  index: int, run: "Recording | None" = None, position: int | None = None,
                  top: int = 8) -> dict:
    """What a part responds to, writes, and does in a prompt; ready for JSON.

    Without a survey (``found``) what it responds to is left out. ``position``
    is the last token of ``run`` to look at; every token up to it must be done.
    """
    model = stepper.model
    roles = model.layers[layer]
    row: dict = {"part": part_name(kind, layer, index)}
    texts, passes = [], []
    if run is not None:
        position = len(run.starts) - 1 if position is None else position
        texts = [text for _, text in run.tokens[:position + 1]]
        passes = [run.passes(t) for t in range(position + 1)]
    if kind == "expert":
        return row | _expert(roles.blocks[index], found, layer, passes, texts, top)
    if kind == "ffn":
        if roles.blocks:
            row["in"] = part_name("expert", layer, roles.blocks.index(find_block(roles, index)))
        sign = 1.0
        if found is not None:
            values = found.activity[:, layer, index].astype(np.float64)
            usual = float(np.median(values))    # one extreme word would pull the mean
            order = np.argsort(-np.abs(values - usual), kind="stable")
            row["words"] = {found.words[i]: round(float(values[i]), 2) for i in order[:top]}
            row["usual"] = round(usual, 2)
            special = [n for n in found.neurons if (n.layer, n.index) == (layer, index)]
            if special:
                row["prefers"] = {"group": special[0].group, "apart": round(special[0].apart, 3)}
            # many neurons answer to a word by going far below zero
            sign = -1.0 if values[order[0]] < 0 else 1.0
        column = as_added(stepper.read, roles.ffn_post_norm,
                          stepper.read(roles.down, (slice(None), slice(index, index + 1))
                                       ).reshape(-1))
        row["when"] = "negative" if sign < 0 else "positive"
        row |= _pushes(stepper, sign * column, top)
        if passes and passes[-1][layer].neurons is not None:
            active = [float(p[layer].neurons[index]) for p in passes]
            row["in_prompt"] = [{"at": t, "text": texts[t], "activation": round(active[t], 3)}
                                for t in np.argsort(-np.abs(active))[:top].tolist()]
        return row
    if found is not None:
        row["looks_at"] = {key: round(float(share), 3)
                           for key, share in zip(LOOKS, found.looks[layer, index])}
        order = np.argsort(-found.tells[layer, index])
        row["tells_apart"] = {found.groups[g]: round(float(found.tells[layer, index, g]), 3)
                              for g in order[:3]
                              if found.tells[layer, index, g] > found.tells_bar}
    if passes:
        here = passes[-1][layer]
        share = attention_shares(here.attention[index])
        row["in_prompt"] = {
            "at": len(texts) - 1, "attends_to": [
                {"at": t, "text": texts[t], "share": round(float(share[t]), 3)}
                for t in np.argsort(-share)[:5].tolist() if share[t] >= 0.01]}
        size = roles.head_dim
        columns = stepper.read(roles.attn_o)[:, index * size:(index + 1) * size]
        written = as_added(stepper.read, roles.attn_post_norm, columns @ here.mixed[index])
        row["in_prompt"] |= _pushes(stepper, written, top)
    return row


def _expert(block, found, layer: int, passes, texts, top: int) -> dict:
    """What makes the router pick an expert: words, and tokens of the prompt."""
    row = {"expert": block.name(), "neurons": [block.start, block.start + block.width - 1]}
    if found is not None:
        size = np.abs(found.activity[:, layer, block.span].astype(np.float32)).sum(axis=1)
        order = np.argsort(-size, kind="stable")
        row |= {"picked_for": f"{np.count_nonzero(size)} of {len(size)} words",
                "words": [found.words[i] for i in order[:top] if size[i] > 0]}
    if passes:
        row["in_prompt"] = [{"at": t, "text": texts[t]} for t, p in enumerate(passes)
                            if p[layer].neurons[block.span].any()]
    return row


def _pushes(stepper: "ExecutionStepper", vector: np.ndarray, top: int) -> dict:
    """The next words that adding a vector to the last stream favors directly."""
    model = stepper.model
    if model.streams:       # what the last mixing does with it depends on the other streams
        return {}
    scores = stepper.read(model.output or model.token_embd) @ (
        vector * stepper.read(model.output_norm))
    decode, order = stepper.tokenizer.decode, np.argsort(-scores)
    return {"raises": [decode([int(i)]) for i in order[:top]],
            "lowers": [decode([int(i)]) for i in order[::-1][:top]]}


@dataclass
class Silenced:
    """A prediction with one part silent in every token of the prompt, beside
    the same prediction without each of some similar parts."""

    part: str
    position: int
    text: str                       # the likeliest next word of the whole model
    before: float
    after: float
    now: list[tuple[str, float]]    # the likeliest next words without the part
    others: list[tuple[str, float]] = field(default_factory=list)   # part, chance of ``text``

    @property
    def change(self) -> float:
        return self.after - self.before

    @property
    def beaten(self) -> int:
        """How many of the similar parts changed the prediction less."""
        return sum(abs(p - self.before) < abs(self.change) for _, p in self.others)

    def to_dict(self) -> dict:
        return {"at": self.position, "next": self.text, "p": round(self.before, 4),
                "p_without": round(self.after, 4),
                "without": [{"text": text, "p": round(p, 4)} for text, p in self.now],
                "similar_parts": [{"part": name, "p_without": round(p, 4)}
                                  for name, p in self.others],
                "changed_more_than": f"{self.beaten} of {len(self.others)}"}


def silence(gguf: "GGUFFile", tokenizer, run: "Recording", position: int, kind: str,
            layer: int, index: int, table: "PatchTable | None" = None, others: int = 8,
            base=None, stop: Callable[[], bool] = lambda: False) -> Silenced | None:
    """Predict again after ``position`` with a head or neuron silent (``None``: stopped).

    One part often matters little, as others make up for it, so the same is done
    with ``others`` of the same layer: heads at random, and neurons drawn from
    those whose strongest push in this prompt is nearest in size. The run must
    have been made with the weights of ``table``, and without edits to activity.
    """
    runner = BatchRunner(gguf, tokenizer, table, stop=stop, base=base)
    model, read = runner.model, runner.stepper.read
    roles, count = model.layers[layer], position + 1
    passes = [run.passes(t)[layer] for t in range(count)]
    if kind == "ffn" and any(p.neurons is None for p in passes):
        raise ValueError("this recording does not hold the neurons of its experts")
    rng = np.random.default_rng(0)
    if kind == "head":
        pool = [i for i in range(roles.heads) if i != index]
    else:
        peak = np.max([np.abs(p.neurons) for p in passes], axis=0)
        size = peak * (write_sizes(read, roles, peak) if roles.blocks
                       else np.linalg.norm(read(roles.down), axis=0))
        pool = [int(i) for i in np.argsort(np.abs(size - size[index]), kind="stable")
                if i != index and size[i] > 0][:4 * others]
    drawn = sorted(rng.choice(pool, min(others, len(pool)), replace=False).tolist()) if pool else []

    ids = [i for i, _ in run.tokens[:count]]
    if model.streams:
        wide = run.streams(runner.stepper)
        entering = np.stack([wide.entering(t, layer) for t in range(count)])
    else:
        entering = np.stack([p.before for p in passes])
    variants, together, scores = [None, index, *drawn], max(_ROWS // count, 1), []
    try:
        for start in range(0, len(variants), together):
            here = variants[start:start + together]
            scores.append(_without(runner, kind, layer, here, ids, entering, passes))
    except Stopped:
        return None
    scores = np.concatenate(scores).astype(np.float64)
    chances = np.exp(scores - scores.max(axis=1, keepdims=True))
    chances /= chances.sum(axis=1, keepdims=True)
    best = int(np.argmax(chances[0]))
    decode = tokenizer.decode
    return Silenced(
        part_name(kind, layer, index), position, decode([best]), float(chances[0, best]),
        float(chances[1, best]),
        [(decode([int(i)]), float(chances[1, i])) for i in np.argsort(-chances[1])[:3]],
        [(part_name(kind, layer, i), float(p)) for i, p in zip(drawn, chances[2:, best])])


def _without(runner: BatchRunner, kind: str, layer: int, silent: list[int | None],
             ids: list[int], entering: np.ndarray, passes) -> np.ndarray:
    """Next-token scores of copies of one prompt, each without one part."""
    count, copies, read = len(ids), len(silent), runner.stepper.read
    rows = {i: slice(c * count, (c + 1) * count) for c, i in enumerate(silent) if i is not None}
    runner.reset(copies)
    for c in range(copies):
        runner.saw(ids, c)

    def no_head(where: str, _layer: int, values: np.ndarray) -> np.ndarray:
        if where == "head":
            for i, span in rows.items():
                values[span, i] = 0.0
        return values

    def no_neuron(_layer: int, _before: np.ndarray, after: np.ndarray) -> np.ndarray:
        after = after.copy()        # taking it out of the sum needs no table of all neurons
        for i, span in rows.items():
            column = read(runner.model.layers[layer].down, (slice(None), slice(i, i + 1)))
            active = np.array([p.neurons[i] for p in passes], dtype=np.float32)
            after[span] -= active[:, None] * column.reshape(-1)
        return after
    which, counts = list(range(copies)), [count] * copies
    if kind == "head":
        runner.change = no_head
    else:
        runner.mlp = no_neuron
    try:
        x = runner.through(np.concatenate([entering] * copies), which, counts,
                           first=layer, end=layer + 1)
    finally:
        runner.change = runner.mlp = None
    x = runner.through(x, which, counts, first=layer + 1)
    return runner.next_scores(x[count - 1::count])
