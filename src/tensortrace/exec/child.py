"""Models made of two parents, run side by side.

Both kinds of child write in the tokens of one parent, the *writer*, and pass
text to the other, which reads it in its own tokens:

- :class:`Blend` lets both predict the next piece of text and mixes the two
  predictions. A small gate decides how much the listener counts, from how well
  each has predicted the text so far and how sure each is now.
- :class:`Stitch` sends the first parent's thoughts, translated by a linear
  map, through the last layers of the second.

Neither is a new set of weights. A child file holds the gate or the map, and
where its parents are.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from .batch import BatchRunner
from .vocabulary import Interpreter, Vocabulary

if TYPE_CHECKING:
    from tensortrace.gguf import GGUFFile

_BATCH = 8
_FAST, _SLOW = 0.8, 0.97        # how long the gate remembers, per token
_LEAST = 1e-9


def chances(scores: np.ndarray) -> np.ndarray:
    scores = scores - scores.max(axis=-1, keepdims=True)
    np.exp(scores, out=scores)
    return scores / scores.sum(axis=-1, keepdims=True)


def _unsure(p: np.ndarray) -> float:
    """Entropy, in bits."""
    p = p[p > 1e-12]
    return float(-(p * np.log2(p)).sum())


class Parent:
    """An open model that reads text."""

    def __init__(self, gguf: "GGUFFile", tokenizer, chat=None, stop=lambda: False,
                 base=None) -> None:
        self.gguf, self.tokenizer, self.chat = gguf, tokenizer, chat
        self.runner = BatchRunner(gguf, tokenizer, stop=stop, keep_weights=True, base=base)
        self._vocabulary: Vocabulary | None = None

    @property
    def vocabulary(self) -> Vocabulary:
        self._vocabulary = self._vocabulary or Vocabulary(self.gguf, self.tokenizer)
        return self._vocabulary

    def locate(self, text: str) -> tuple[list[int], np.ndarray]:
        """The text's tokens, and how many characters are read after each."""
        ids = self.tokenizer.encode(text)
        reach = np.array([len(self.tokenizer.decode(ids[:i + 1])) for i in range(len(ids))])
        return ids, reach - (reach[-1] - len(text))     # a start token, a leading space

    def read(self, texts: list[str], depths: tuple[int, ...] = (), scores: bool = True):
        """Yields ``(ids, reach, chances after each token, states at the depths)``."""
        run = self.runner
        for start in range(0, len(texts), _BATCH):
            found = [self.locate(t) for t in texts[start:start + _BATCH]]
            counts = [len(ids) for ids, _ in found]
            kept: dict[int, np.ndarray] = {}

            def keep(layer, _attention, x, kept=kept):
                if layer + 1 in depths:
                    kept[layer + 1] = x
            run.reset(len(found))
            x = run.embed([i for ids, _ in found for i in ids])
            if 0 in depths:
                kept[0] = x
            x = run.through(x, list(range(len(found))), counts, None, keep,
                            end=None if scores else max(depths, default=0))
            at = 0
            for (ids, reach), count in zip(found, counts):
                rows = slice(at, at + count)
                at += count
                yield (ids, reach, chances(run.next_scores(x[rows])) if scores else None,
                       {d: kept[d][rows] for d in depths})


class Reader:
    """One parent following a text while it is being written."""

    def __init__(self, parent: Parent, prompt: str, chat: bool, depths=()) -> None:
        self.parent, self.prompt, self.chat = parent, prompt, chat
        self.depths = depths
        self.start = (parent.chat if chat else parent.tokenizer).encode(prompt)
        self.ids: list[int] = []
        self.states: dict[int, np.ndarray] = {}     # of the last token
        parent.runner.reset(1)

    def push(self, ids: list[int], again: int = 0) -> np.ndarray:
        """Read on; returns the chances after the last ``again + 1`` tokens."""
        run = self.parent.runner
        if len(self.ids) + len(ids) > run.model.context_length:
            raise ValueError(f"{self.parent.gguf.name} can read only "
                             f"{run.model.context_length} tokens")

        def keep(layer, _attention, x):
            if layer + 1 in self.depths:
                self.states[layer + 1] = x[-1]
        x = run.through(run.embed(ids), [0], [len(ids)], None, keep)
        run.lengths[0] += len(ids)
        self.ids += ids
        return chances(run.next_scores(x[-again - 1:]))

    def follow(self, written: str) -> tuple[np.ndarray, np.ndarray | None, int]:
        """Read the text as it is now, in this parent's own tokens.

        Returns the chances at its end, those one token earlier, and the token
        in between; the last two only where that token can still become longer.
        """
        if self.chat:
            ids = [*self.start, *self.parent.chat.inner.encode_special(written)]
        else:
            ids = self.parent.tokenizer.encode(self.prompt + written)
        same = 0
        while same < min(len(ids), len(self.ids)) and ids[same] == self.ids[same]:
            same += 1
        same = max(min(same, len(ids) - 2), 0)      # also once more what came before
        self.parent.runner.trim(0, same)
        self.ids = self.ids[:same]
        found = self.push(ids[same:], again=min(1, len(ids) - 1))
        if len(found) < 2 or (self.chat and len(ids) <= len(self.start)):
            return found[-1], None, -1
        return found[1], found[0], ids[-1]


# --------------------------------------------------------------------- the gate

@dataclass
class Gate:
    """How much the listener counts: a logistic function of five numbers."""

    weights: np.ndarray = field(default_factory=lambda: np.zeros(5))

    @staticmethod
    def inputs(gains: np.ndarray, own_unsure: np.ndarray, other_unsure: np.ndarray) -> np.ndarray:
        """One row per token of a text. ``gains[i]`` says by how many bits the
        listener predicted token i better; it only counts from the next row on."""
        rows, fast, slow = [], 0.0, 0.0
        for gain, own, other in zip(np.clip(gains, -6, 6), own_unsure, other_unsure):
            rows.append((1.0, fast, slow, own / 5, other / 5))
            fast = _FAST * fast + (1 - _FAST) * gain
            slow = _SLOW * slow + (1 - _SLOW) * gain
        return np.array(rows).reshape(-1, 5)

    def __call__(self, inputs: np.ndarray) -> np.ndarray:
        return 1 / (1 + np.exp(-np.clip(inputs @ self.weights, -30, 30)))

    @classmethod
    def fit(cls, inputs: np.ndarray, own: np.ndarray, other: np.ndarray) -> "Gate":
        """The gate under which the mixture predicts the tokens best."""
        gate = cls()
        for _ in range(80):
            share = gate(inputs)
            credit = share * other / np.maximum(share * other + (1 - share) * own, 1e-30)
            for _ in range(3):          # towards what each deserved the credit for
                share = gate(inputs)
                bend = (inputs * (share * (1 - share))[:, None]).T @ inputs + np.eye(5)
                gate.weights = gate.weights + np.linalg.solve(
                    bend, inputs.T @ (credit - share) - gate.weights)
        return gate


@dataclass
class Track:
    """What two parents thought of every next token of one text, the writer's."""

    own: np.ndarray             # chance the writer gave the token that came
    other: np.ndarray           # chance the listener gave it; equal to own if it cannot say
    inputs: np.ndarray          # for the gate

    def child(self, gate: Gate) -> np.ndarray:
        share = gate(self.inputs)
        return share * self.other + (1 - share) * self.own


def track(interpreter: Interpreter, writer: tuple, listener: tuple, text: str) -> Track:
    """Compare two readings (from :meth:`Parent.read`) of the same text."""
    ids, reach, own_all, _ = writer
    heard, ends, other_all, _ = listener
    rows = []
    for n in range(len(ids) - 1):
        own, token = own_all[n], ids[n + 1]
        q = int(np.searchsorted(ends, reach[n], side="right")) - 1
        groups = None
        if q >= 0 and ends[q] == reach[n]:
            groups = interpreter.groups(other_all[q], other_all[q - 1] if q else None, heard[q])
        elif q >= 0:
            groups = interpreter.groups(None, other_all[q],
                                        begun=text[ends[q]:reach[n]].encode())
        mine = float(own[token])
        theirs = mine
        if groups is not None:
            group = interpreter.of_writer[token]
            within = float(own[interpreter.of_writer == group].sum())
            theirs = float(groups[group]) * mine / max(within, 1e-30)
        rows.append((mine, theirs, _unsure(own), 0.0 if groups is None else _unsure(groups)))
    own, other, sure, other_sure = np.array(rows).reshape(-1, 4).T
    gains = np.log2(np.maximum(other, _LEAST)) - np.log2(np.maximum(own, _LEAST))
    return Track(own, other, Gate.inputs(gains, sure, other_sure))


# ------------------------------------------------------------------ the children

class Blend:
    """Both parents predict; the gate mixes. As big and slow as both together."""

    def __init__(self, writer: Parent, listener: Parent, gate: Gate,
                 interpreter: Interpreter | None = None) -> None:
        self.writer, self.listener, self.gate = writer, listener, gate
        self.interpreter = interpreter or Interpreter(listener.vocabulary, writer.vocabulary)

    def write(self, prompt: str, count: int, chat: bool = False) -> dict:
        """The likeliest continuation, token by token."""
        gains: list[float] = []
        unsure: list[tuple[float, float]] = []
        if not chat:        # who has been right about the prompt so far?
            mine, theirs = (next(p.read([prompt])) for p in (self.writer, self.listener))
            past = track(self.interpreter, mine, theirs, prompt)
            gains = list(np.log2(np.maximum(past.other, _LEAST))
                         - np.log2(np.maximum(past.own, _LEAST)))
            unsure = [(0.0, 0.0)] * len(gains)
        writer = Reader(self.writer, prompt, chat)
        listener = Reader(self.listener, prompt, chat)
        own = writer.push(writer.start)[-1]
        made, shares, end, first = b"", [], False, None
        for _ in range(count):
            groups = None
            text = made.decode("utf-8", errors="ignore")
            if text.encode() == made:           # else a letter is only half written
                groups = self.interpreter.groups(*listener.follow(text))
            other = own if groups is None else self.interpreter.interpret(groups, own)
            unsure.append((_unsure(own), 0.0 if groups is None else _unsure(groups)))
            share = float(self.gate(Gate.inputs(np.array([*gains, 0.0]),
                                                *np.array(unsure).T)[-1:])[0])
            mixed = share * other + (1 - share) * own
            token = int(np.argmax(mixed))
            first = mixed if first is None else first
            if token == self.writer.vocabulary.eos:
                end = True
                break
            shares.append(share)
            gains.append(float(np.log2(max(other[token], _LEAST))
                               - np.log2(max(own[token], _LEAST))))
            made += self.writer.vocabulary.texts[token] or b""
            if len(shares) < count:
                own = writer.push([token])[-1]
        return {"text": made.decode("utf-8", errors="replace"), "ended": end, "first": first,
                "listener_share": float(np.mean(shares)) if shares else 0.0}


@dataclass
class Translation:
    """The linear map of a stitch: what it reads, and the depth it leads to."""

    sources: list[tuple[int, int]]      # (parent 0 or 1, depth)
    depth: int                          # of the second parent
    middle: np.ndarray
    scale: np.ndarray
    weights: np.ndarray
    goal: np.ndarray
    first: np.ndarray                   # the second parent's usual first state there

    def __call__(self, inputs: np.ndarray) -> np.ndarray:
        return ((inputs - self.middle) / self.scale @ self.weights + self.goal).astype(np.float32)


class Stitch:
    """The first parent's early layers, a translation, the second's late layers."""

    def __init__(self, first: Parent, second: Parent, translation: Translation) -> None:
        self.first, self.second, self.translation = first, second, translation

    def write(self, prompt: str, count: int, chat: bool = False) -> dict:
        if chat:
            raise ValueError("a stitched child reads plain text only, not chat messages")
        plan, run = self.translation, self.second.runner
        depths = tuple(d for p, d in plan.sources if p == 0)
        ids, reach = self.second.locate(prompt)
        heard = next(self.first.read([prompt], depths, scores=False))
        x = plan(gather(plan.sources, heard, (ids, reach, None, {0: run.embed(ids)})))
        x[0] = plan.first
        reader = Reader(self.first, prompt, False, depths)
        reader.push(reader.start)
        run.reset(1)
        made, end, first = b"", False, None
        for n in range(count):
            out = run.through(x, [0], [len(x)], first=plan.depth)
            run.lengths[0] += len(x)
            own = chances(run.next_scores(out[-1:]))[0]
            first = own if first is None else first
            token = int(np.argmax(own))
            if token == self.second.vocabulary.eos:
                end = True
                break
            made += self.second.vocabulary.texts[token] or b""
            if n + 1 < count:
                reader.follow(made.decode("utf-8", errors="ignore"))
                states = {0: reader.states, 1: {0: run.embed([token])[0]}}
                x = plan(np.concatenate([states[p][d] for p, d in plan.sources])[None])
        return {"text": made.decode("utf-8", errors="replace"), "ended": end, "first": first}


def gather(sources, first: tuple, second: tuple) -> np.ndarray:
    """The translation's inputs at every token of the second parent: the first
    parent's states come from its last token that ends no later."""
    at = np.maximum(np.searchsorted(first[1], second[1], side="right") - 1, 0)
    return np.concatenate([first[3][d][at] if p == 0 else second[3][d]
                           for p, d in sources], axis=1)


# --------------------------------------------------------------------- the file

@dataclass
class ChildFile:
    """What is saved: how the parents work together, and which they are."""

    method: str                         # "blend" | "stitch"
    parents: list[dict]                 # name, file (relative to this one), fingerprint
    writer: int                         # whose tokens the child writes
    arrays: dict[str, np.ndarray]
    sources: list = field(default_factory=list)
    depth: int = 0
    report: dict = field(default_factory=dict)

    @staticmethod
    def describe(gguf: "GGUFFile", path: str | Path) -> dict:
        from tensortrace.edits.recipe import Patch, fingerprint
        return {"name": gguf.name, "file": Patch.new(gguf, path).model_file,
                "fingerprint": fingerprint(gguf)}

    def save(self, path: str | Path) -> None:
        about = {"format": "tensortrace-child", "version": 1, "method": self.method,
                 "parents": self.parents, "writer": self.writer, "sources": self.sources,
                 "depth": self.depth, "report": self.report}
        partial = Path(f"{path}.part")
        with open(partial, "wb") as file:
            np.savez(file, about=json.dumps(about), **self.arrays)
        os.replace(partial, path)

    @classmethod
    def load(cls, path: str | Path) -> "ChildFile":
        try:
            with np.load(path, allow_pickle=False) as data:
                about = json.loads(str(data["about"]))
                arrays = {k: data[k] for k in data.files if k != "about"}
            if about["format"] != "tensortrace-child":
                raise KeyError("format")
        except (KeyError, ValueError, EOFError, TypeError) as exc:
            raise ValueError(f"{path} was not made by tensortrace merge") from exc
        if about["version"] != 1:
            raise ValueError(f"{path} was made by a newer TensorTrace")
        return cls(about["method"], about["parents"], about["writer"], arrays,
                   [tuple(s) for s in about["sources"]], about["depth"], about["report"])

    def find_parents(self, path: str | Path) -> list[Path]:
        found = [Path(path).resolve().parent / p["file"] for p in self.parents]
        for file in found:
            if not file.exists():
                raise ValueError(f"the parent {file.name} is not at {file} any more")
        return found

    def build(self, parents: list[Parent]) -> "Blend | Stitch":
        from tensortrace.edits.recipe import fingerprint
        for parent, mine in zip(parents, self.parents):
            if fingerprint(parent.gguf) != mine["fingerprint"]:
                raise ValueError(f"{parent.gguf.path.name} is not the {mine['name']} that this "
                                 "child was made with")
        if self.method == "blend":
            return Blend(parents[self.writer], parents[1 - self.writer],
                         Gate(self.arrays["gate"]))
        return Stitch(parents[0], parents[1], Translation(
            self.sources, self.depth, **{k: self.arrays[k] for k in (
                "middle", "scale", "weights", "goal", "first")}))
