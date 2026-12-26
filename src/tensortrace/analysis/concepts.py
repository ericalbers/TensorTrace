"""Concepts: a layer's feed-forward work, written as a few readable parts.

One neuron serves many words. A *transcoder* describes the same layer with
many more units, few of which are active at once, so each tends to stand for
one thing. For what the layer reads, ``x``::

    activity = relu(encoder @ x + encoder bias)      one number per concept
    output  ~= activity @ decoder + decoder bias

The match is not exact, and the difference is reported, never hidden. The sets
are trained by others for one model; :class:`ConceptSet` reads the format of
circuit-tracer (``layer_0.safetensors``, ...), one matrix at a time from disk,
because all of them together are far larger than the model.
"""

from __future__ import annotations

import json
import re
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Iterator

import numpy as np

from tensortrace.exec.batch import BatchRunner, Stopped, generate

from .words import SENTENCE, STARTER_WORDS, parse_words

if TYPE_CHECKING:
    from tensortrace.edits import PatchTable
    from tensortrace.gguf import GGUFFile

_CHUNK = 16384              # concepts decoded at once
_KEPT = 60                  # concepts kept per token and layer
TOO_MANY = 2000                # more active than this: the set does not describe the token
_LOOKED_AT = 500            # of such a token, only its most active concepts are read
WORDS_EACH = 6              # trigger words remembered per concept
WORD_COUNT = 1500           # words tried to find them
_NAME = re.compile(r"L(\d+)\.C(\d+)", re.IGNORECASE)


def concept_name(layer: int, index: int) -> str:
    return f"L{layer}.C{index}"


# ---------------------------------------------------------------- the files

class _Tensors:
    """One ``.safetensors`` file, mapped and not loaded."""

    def __init__(self, path: Path) -> None:
        self.path = path
        try:
            with open(path, "rb") as file:
                size = struct.unpack("<Q", file.read(8))[0]
                if size > min(path.stat().st_size, 100_000_000):
                    raise ValueError
                self._header = json.loads(file.read(size))
        except (struct.error, ValueError) as exc:
            raise ValueError(f"{path} is not a complete .safetensors file") from exc
        self._start = 8 + size
        end = max((e["data_offsets"][1] for n, e in self._header.items()
                   if n != "__metadata__"), default=0)
        if self._start + end > path.stat().st_size:
            raise ValueError(f"{path} is incomplete: download it again")
        self._bytes = np.memmap(path, np.uint8, "r")

    def shape(self, name: str) -> tuple[int, ...]:
        if name not in self._header:
            raise ValueError(f"{self.path} has no {name}: not a set of transcoders")
        return tuple(self._header[name]["shape"])

    def has(self, name: str) -> bool:
        return name in self._header

    def read(self, name: str, rows=slice(None)) -> np.ndarray:
        """Rows of a tensor as float32."""
        shape, entry = self.shape(name), self._header[name]
        kinds = {"BF16": np.uint16, "F16": np.float16, "F32": np.float32}
        if entry["dtype"] not in kinds:
            raise ValueError(f"{self.path}: {name} is stored as {entry['dtype']}, "
                             "which is not supported")
        begin, end = (self._start + o for o in entry["data_offsets"])
        raw = np.ndarray(shape, kinds[entry["dtype"]], self._bytes[begin:end])[rows]
        if entry["dtype"] == "BF16":        # the upper half of a float32
            return (raw.astype(np.uint32) << 16).view(np.float32)
        return raw.astype(np.float32)


class ConceptSet:
    """The concepts of every layer of one model."""

    def __init__(self, folder: str | Path) -> None:
        self.folder = Path(folder)
        files = {int(m[1]): p for p in self.folder.glob("layer_*.safetensors")
                 if (m := re.fullmatch(r"layer_(\d+)\.safetensors", p.name))}
        if not files:
            raise ValueError(f"{folder} holds no layer_0.safetensors, ...: not a concept set")
        if sorted(files) != list(range(len(files))):
            missing = next(n for n in range(len(files)) if n not in files)
            raise ValueError(f"{folder} has no layer_{missing}.safetensors: download it again")
        self._layers = [_Tensors(files[n]) for n in range(len(files))]
        self.count, self.channels = self._layers[0].shape("W_enc")
        for layer in self._layers:
            if (layer.shape("W_enc") != (self.count, self.channels)
                    or layer.shape("W_dec") != (self.count, self.channels)
                    or layer.shape("b_enc") != (self.count,)
                    or layer.shape("b_dec") != (self.channels,)):
                raise ValueError(f"{layer.path} has an unexpected shape")
            if any(map(layer.has, ("W_skip", "threshold", "activation_function.threshold"))):
                raise ValueError(f"{layer.path} uses a kind of transcoder that is not supported")
        self._bias = [(t.read("b_enc"), t.read("b_dec")) for t in self._layers]

    @property
    def n_layers(self) -> int:
        return len(self._layers)

    def check(self, model) -> None:
        if (self.n_layers, self.channels) != (model.n_layers, model.hidden_dim):
            raise ValueError(
                f"the concept set {self.folder.name} has {self.n_layers} layers of "
                f"{self.channels} channels, the model {model.n_layers} of {model.hidden_dim}: "
                "it was made for another model")
        if model.is_moe or model.residual_scale != 1.0:
            raise ValueError("concepts are not supported yet for mixture-of-experts models or "
                             "models that scale what each layer adds, such as Granite")
        if any(roles.is_linear or roles.gated for roles in model.layers):
            raise ValueError("concepts are not supported yet for models with linear attention "
                             "layers, such as Qwen3.5")
        if any(roles.ffn_post_norm for roles in model.layers):
            raise ValueError("concepts are not supported yet for models that norm each layer's "
                             "output, such as Gemma 2 and 3")

    def parse(self, name: str) -> tuple[int, int]:
        found = _NAME.fullmatch(name.strip())
        if not found:
            raise ValueError(f"{name!r} is not a concept; write it like L20.C1234")
        layer, index = int(found[1]), int(found[2])
        if layer >= self.n_layers or index >= self.count:
            raise ValueError(f"{name} does not exist; use L0-L{self.n_layers - 1} and "
                             f"C0-C{self.count - 1}")
        return layer, index

    def blocks(self, layer: int, x: np.ndarray) -> Iterator[tuple[int, np.ndarray]]:
        """Activity on ``x`` (rows x channels), a range of concepts at a time."""
        bias = self._bias[layer][0]
        for start in range(0, self.count, _CHUNK):
            rows = slice(start, min(start + _CHUNK, self.count))
            active = x @ self._layers[layer].read("W_enc", rows).T + bias[rows]
            yield start, np.maximum(active, 0.0, out=active)

    def activity(self, layer: int, x: np.ndarray, index) -> np.ndarray:
        """Activity of chosen concepts only: rows x len(index)."""
        index = np.asarray(index)
        active = x @ self._layers[layer].read("W_enc", index).T + self._bias[layer][0][index]
        return np.maximum(active, 0.0)

    def active(self, layer: int, x: np.ndarray):
        """Every active concept as ``(row of x, concept, activity)`` arrays, and
        how many each row has."""
        rows, columns, values = [], [], []
        for start, block in self.blocks(layer, x):
            r, c = np.nonzero(block)
            rows.append(r)
            columns.append(c + start)
            values.append(block[r, c])
        r, c, v = (np.concatenate(part) for part in (rows, columns, values))
        return r, c, v, np.bincount(r, minlength=len(x))

    def reads(self, layer: int, index) -> np.ndarray:
        """What concepts look for in the layer's (normed) input."""
        return self._layers[layer].read("W_enc", np.asarray(index))

    def writes(self, layer: int, index) -> np.ndarray:
        """What concepts add to the layer's output at activity 1."""
        return self._layers[layer].read("W_dec", np.asarray(index))

    def rest(self, layer: int) -> np.ndarray:
        """What the description adds whatever is active."""
        return self._bias[layer][1]


def find_set(model_path: str | Path, model) -> Path | None:
    """A concept set beside the model file that has the model's shape."""
    for config in sorted(Path(model_path).resolve().parent.glob("*/layer_0.safetensors")):
        try:
            ConceptSet(config.parent).check(model)
        except (ValueError, OSError):
            continue
        return config.parent
    return None


# ------------------------------------------------------------ a prompt's run

@dataclass(frozen=True)
class Active:
    """A concept at one token."""

    layer: int
    index: int
    activity: float
    size: float                 # length of what it writes there
    push: float                 # what that adds directly to the answer's score

    @property
    def name(self) -> str:
        return concept_name(self.layer, self.index)


@dataclass
class ConceptRun:
    tokens: list[str]
    answer: int                 # the likeliest next token
    chance: float
    active: list[list[list[Active]]]    # [token][layer], largest first
    counts: np.ndarray          # (tokens, layers): how many concepts were active
    misses: np.ndarray          # (tokens, layers): squared length of what is unexplained;
                                # nan where far too many are active to describe anything
    sizes: np.ndarray           # (tokens, layers): the same of the layer's output

    def fit(self, layer: int) -> float:
        """Share of a layer's output that its concepts explain, over all tokens
        but the first, whose states are unlike all others. Below 0: worse than
        nothing; nan: no token could be judged."""
        rows = np.isfinite(self.misses[:, layer])
        if len(rows) > 1:
            rows[0] = False
        if not rows.any():
            return float("nan")
        return 1.0 - float(self.misses[rows, layer].sum() / self.sizes[rows, layer].sum())

    def strongest(self, token: int, count: int, layers=None) -> list[Active]:
        found = [a for n, layer in enumerate(self.active[token])
                 if layers is None or n in layers for a in layer]
        return sorted(found, key=lambda a: -a.size)[:count]


def softmax(scores: np.ndarray) -> np.ndarray:
    scores = scores.astype(np.float64)
    odds = np.exp(scores - scores.max(axis=-1, keepdims=True))
    return odds / odds.sum(axis=-1, keepdims=True)


def _reads(runner: BatchRunner, prompts: list[list[int]]):
    """What every feed-forward layer reads and writes, and the last scores."""
    kept: list[tuple[np.ndarray, np.ndarray]] = []

    def keep(_layer, before, after):
        kept.append((before, after))
        return after
    runner.mlp = keep
    final = []
    try:
        scores = runner.begin(prompts, on_pass=lambda _n, _a, x: final.append(x)
                              if len(kept) == runner.model.n_layers else None)
    finally:
        runner.mlp = None
    return kept, final[-1], scores


def read_concepts(gguf: "GGUFFile", tokenizer, concepts: ConceptSet, prompt: str,
                  table: "PatchTable | None" = None, stop: Callable[[], bool] = lambda: False,
                  progress: Callable[[str], None] = lambda text: None, base=None) -> ConceptRun:
    """Which concepts are active at every token of a prompt."""
    ids = tokenizer.encode(prompt)
    if not ids:
        raise ValueError("the prompt is empty")
    runner = BatchRunner(gguf, tokenizer, patch_table=table, stop=stop, keep_weights=True,
                         base=base)
    model, read = runner.model, runner.stepper.read
    concepts.check(model)
    kept, final, scores = _reads(runner, [ids])
    answer = int(np.argmax(scores[0]))
    # what a change of the stream adds to the answer's score, the last norm held
    toward = (read(model.output or model.token_embd, (answer,)).reshape(-1)
              * read(model.output_norm))
    toward = toward / np.sqrt(np.mean(final ** 2, axis=-1, keepdims=True) + model.norm_eps)
    shape = len(ids), model.n_layers
    counts, misses, sizes = np.zeros(shape, int), np.zeros(shape), np.zeros(shape)
    active: list[list[list[Active]]] = [[] for _ in ids]
    for layer, (before, after) in enumerate(kept):
        if stop():
            raise Stopped
        progress(f"layer {layer} of {model.n_layers}")
        r, c, v, counts[:, layer] = concepts.active(layer, before)
        for token in np.flatnonzero(counts[:, layer] > TOO_MANY):
            mine = np.flatnonzero(r == token)
            keep = np.ones(len(r), dtype=bool)
            keep[mine[np.argsort(-v[mine])[_LOOKED_AT:]]] = False
            r, c, v = r[keep], c[keep], v[keep]
        used, at = np.unique(c, return_inverse=True)
        writes = concepts.writes(layer, used)
        lengths = np.linalg.norm(writes, axis=1)
        for token in range(len(ids)):
            mine = np.flatnonzero(r == token)
            told = v[mine] @ writes[at[mine]] + concepts.rest(layer)
            misses[token, layer] = (np.sum((after[token] - told) ** 2)
                                    if counts[token, layer] <= TOO_MANY else np.nan)
            sizes[token, layer] = np.sum(after[token] ** 2)
            size = v[mine] * lengths[at[mine]]
            best = np.argsort(-size)[:_KEPT]
            push = v[mine[best]] * (writes[at[mine[best]]] @ toward[token])
            active[token].append([Active(layer, int(c[mine[b]]), float(v[mine[b]]),
                                         float(size[b]), float(p)) for b, p in zip(best, push)])
    return ConceptRun([tokenizer.decode([i]) for i in ids], answer,
                      float(softmax(scores[0])[answer]), active, counts, misses, sizes)


# ------------------------------------------------------------ changing them

@dataclass(frozen=True)
class Turn:
    """Multiply a concept's activity; 0 switches it off."""

    layer: int
    index: int
    factor: float


def turning(concepts: ConceptSet, turns: list[Turn]):
    """A ``BatchRunner.mlp`` that changes concepts and leaves the rest of the
    layer's output alone, also the part that no concept explains."""
    layers: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for layer in {t.layer for t in turns}:
        mine = {t.index: t.factor for t in turns if t.layer == layer}
        index = np.array(list(mine))
        layers[layer] = (index, np.array(list(mine.values()), dtype=np.float32) - 1,
                         concepts.writes(layer, index))

    def change(layer: int, before: np.ndarray, after: np.ndarray) -> np.ndarray:
        if layer not in layers:
            return after
        index, more, writes = layers[layer]
        return after + concepts.activity(layer, before, index) * more @ writes
    return change


@dataclass(frozen=True)
class Outcome:
    prompt: str
    texts: tuple[str, str]      # before and after
    likely: tuple[list[tuple[str, float]], list[tuple[str, float]]]
    answer: str                 # the likeliest next token before
    chances: tuple[float, float]    # of that token


def try_turns(gguf: "GGUFFile", tokenizer, concepts: ConceptSet, prompts: list[str],
              turns: list[Turn], count: int = 12, table: "PatchTable | None" = None,
              stop: Callable[[], bool] = lambda: False, base=None, top: int = 5) -> list[Outcome]:
    """What the model says with and without the changes to its concepts."""
    if not prompts or not all(prompts):
        raise ValueError("enter a prompt to test")
    if not turns:
        raise ValueError("choose at least one concept to change")
    ids = [tokenizer.encode(p) for p in prompts]
    runner = BatchRunner(gguf, tokenizer, patch_table=table, stop=stop, keep_weights=True,
                         base=base)
    concepts.check(runner.model)
    runs = []
    for change in (None, turning(concepts, turns)):
        runner.mlp = change
        written, scores = generate(runner, ids, max(count, 1))
        runs.append((written, softmax(scores)))
    decode, out = tokenizer.decode, []

    def likely(chances):
        return [(decode([int(i)]), float(chances[i])) for i in np.argsort(-chances)[:top]]
    for p, prompt in enumerate(prompts):
        answer = int(np.argmax(runs[0][1][p]))
        out.append(Outcome(prompt, tuple(decode(w[p]) for w, _ in runs),
                           tuple(likely(c[p]) for _, c in runs), decode([answer]),
                           tuple(float(c[p, answer]) for _, c in runs)))
    return out


# -------------------------------------------------------------- naming them

@dataclass
class Triggers:
    """The words that activate each concept most, of a list of common words."""

    words: list[str]
    best: np.ndarray            # (layers, concepts, WORDS_EACH) numbers of words
    values: np.ndarray          # the same shape; 0: no (further) word activates it
    share: np.ndarray           # (layers, concepts): of the words that activate it

    def always_on(self, layer: int, index: int) -> bool:
        """Active for most words, so its activity says little about any of them."""
        return bool(self.share[layer, index] > 0.5)

    def of(self, layer: int, index: int) -> list[tuple[str, float]]:
        return [(self.words[w], float(v)) for w, v in
                zip(self.best[layer, index], self.values[layer, index]) if v > 0]

    def save(self, path: Path) -> None:
        part = path.with_suffix(".part")
        with open(part, "wb") as file:
            np.savez(file, words=np.array(self.words), best=self.best, values=self.values,
                     share=self.share)
        part.replace(path)

    @classmethod
    def load(cls, path: Path) -> "Triggers":
        with np.load(path, allow_pickle=False) as data:
            return cls([str(w) for w in data["words"]], data["best"], data["values"],
                       data["share"])


def common_words(gguf: "GGUFFile", count: int = WORD_COUNT) -> list[str]:
    """The starter words, then the model's most common whole words."""
    found = dict.fromkeys(w for w, _ in parse_words(STARTER_WORDS))
    for token in gguf.metadata.get("tokenizer.ggml.tokens") or []:
        if len(found) >= count:
            break
        if re.fullmatch("[Ġ▁][A-Za-z]{3,}", token):
            found.setdefault(token[1:])
    return list(found)


def find_triggers(gguf: "GGUFFile", tokenizer, concepts: ConceptSet, words: list[str],
                  stop: Callable[[], bool] = lambda: False,
                  progress: Callable[[str], None] = lambda text: None, base=None) -> Triggers:
    """Read every word at the end of a short sentence and note what it activates."""
    runner = BatchRunner(gguf, tokenizer, stop=stop, keep_weights=True, base=base)
    concepts.check(runner.model)
    prompts = [tokenizer.encode(f"{SENTENCE} {w}") for w in words]
    seen: list[list[np.ndarray]] = [[] for _ in range(concepts.n_layers)]
    for start in range(0, len(words), 128):
        progress(f"reading {start} of {len(words)} words")
        some = prompts[start:start + 128]
        last = np.cumsum([len(ids) for ids in some]) - 1

        def keep(layer, before, after, last=last):
            seen[layer].append(before[last])
            return after
        runner.mlp = keep
        runner.begin(some, scores=False)
    each = min(WORDS_EACH, len(words))
    shape = concepts.n_layers, concepts.count
    best = np.zeros((*shape, each), dtype=np.uint16)
    values = np.zeros((*shape, each), dtype=np.float16)
    share = np.zeros(shape, dtype=np.float16)
    for layer, parts in enumerate(seen):
        progress(f"naming the concepts of layer {layer}")
        for start, block in concepts.blocks(layer, np.concatenate(parts)):
            if stop():
                raise Stopped
            word, concept = np.nonzero(block)       # few of them are active
            value = block[word, concept]
            order = np.lexsort((word, -value, concept))
            word, concept, value = word[order], concept[order], value[order]
            total = np.bincount(concept, minlength=block.shape[1])
            share[layer, start:start + len(total)] = total / len(words)
            place = np.arange(len(concept)) - (np.cumsum(total) - total)[concept]
            top = place < each
            where = layer, concept[top] + start, place[top]
            best[where], values[where] = word[top], value[top]
    return Triggers(list(words), best, values, share)


def known_triggers(gguf: "GGUFFile", tokenizer, concepts: ConceptSet, stop=lambda: False,
                   progress=lambda text: None, base=None) -> Triggers:
    """The triggers for this model, worked out once and kept beside the set."""
    from tensortrace.edits.recipe import fingerprint

    path = concepts.folder / f"triggers-{fingerprint(gguf)[:12]}.npz"
    if path.exists():
        try:
            return Triggers.load(path)
        except (ValueError, KeyError, OSError, EOFError):
            pass                    # damaged: work it out again
    found = find_triggers(gguf, tokenizer, concepts, common_words(gguf), stop, progress, base)
    try:
        found.save(path)
    except OSError:
        pass                        # a read-only folder only costs time
    return found


def favored(stepper, writes: np.ndarray, count: int = 6) -> list[list[str]]:
    """The next words that each row of ``writes`` makes likelier directly."""
    model, read = stepper.model, stepper.read
    tensor = model.output or model.token_embd
    total = stepper.gguf.tensor_infos[tensor].shape[0]
    step = stepper.logits_chunk or stepper.chunk_size      # as kept weights are cut
    h = writes * read(model.output_norm)
    scores = np.concatenate([h @ read(tensor, (slice(at, min(at + step, total)),)).T
                             for at in range(0, total, step)], axis=1)
    return [[stepper.tokenizer.decode([int(i)]) for i in np.argsort(-row)[:count]]
            for row in scores]
