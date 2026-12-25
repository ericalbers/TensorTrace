"""Where words lie in latent space, and how close they are to each other."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable

import numpy as np

from tensortrace.exec.batch import BatchRunner, Stopped
from tensortrace.exec.stepper import ExecutionStepper

from .latent import project, unit

if TYPE_CHECKING:
    from tensortrace.edits import PatchTable
    from tensortrace.gguf import GGUFFile

#: What the Latent space tab starts with: ``group: words``.
STARTER_WORDS = """\
animals: dog, cat, horse, cow, lion, tiger, wolf, rabbit, sheep, elephant, monkey, eagle, shark, snake
food: food, bread, cheese, rice, soup, pizza, apple, banana, meat, cake, salad, butter, sugar, egg
sizes: wide, narrow, tall, short, big, small, huge, tiny, long, thick, thin, deep, broad, large
colors: red, blue, green, yellow, purple, orange, black, white, brown, pink, gray, violet
feelings: happy, sad, angry, afraid, proud, jealous, lonely, calm, nervous, excited, bored, ashamed
body: hand, foot, arm, leg, head, eye, ear, nose, mouth, heart, knee, shoulder
countries: France, Germany, Italy, Spain, China, Japan, India, Brazil, Canada, Egypt, Mexico, Russia
jobs: doctor, teacher, lawyer, nurse, farmer, engineer, chef, pilot, soldier, artist, judge, plumber
numbers: one, two, three, four, five, six, seven, eight, nine, ten, hundred, thousand
actions: run, walk, jump, swim, climb, throw, eat, drink, sleep, write, read, sing
weather: rain, snow, wind, storm, cloud, thunder, fog, sunshine, hail, frost
tools: hammer, saw, drill, wrench, screwdriver, shovel, axe, pliers, ladder, chisel
"""

#: A word is read at the end of this. On its own it would be the first token,
#: whose state is much the same for every word.
SENTENCE = "This is about"
#: More words than this are cut off: the map compares every pair.
MOST_WORDS = 2000
_BATCH = 128


def parse_words(text: str) -> list[tuple[str, str]]:
    """``(word, group)`` pairs, without repeats, from a typed or loaded list.

    Words are separated by lines, commas, semicolons or tabs; phrases may hold
    spaces. A line can start with a group name and a colon.
    """
    found: dict[str, str] = {}
    for line in text.lstrip("\ufeff").splitlines():
        group, colon, rest = line.partition(":")
        if not colon:
            group, rest = "", line
        for part in re.split(r"[,;\t]", rest):
            word = " ".join(part.strip().strip("\"'").split())
            if word:
                found.setdefault(word, " ".join(group.split()))
    return list(found.items())


@dataclass
class WordVectors:
    """Directions of words at every depth, relative to the average word.

    All hidden states share a large common part that makes any two words look
    alike. The average of the starter words is taken as that part and removed,
    so 0 means "no more alike than any two words", whatever the list.
    """

    words: list[str]
    directions: np.ndarray      # (words, layers + 1, channels), length 1; float16
    average: np.ndarray         # (layers + 1, channels)

    @property
    def n_layers(self) -> int:
        return self.directions.shape[1] - 1

    def at(self, depth: int) -> np.ndarray:
        """All words after ``depth`` layers (0: the embedding), length 1."""
        return self.directions[:, depth].astype(np.float32)

    def similarities(self, word: str, depth: int) -> np.ndarray:
        """Of one word to every word, from -1 to 1."""
        vectors = self.at(depth)
        return np.clip(vectors @ vectors[self.words.index(word)], -1.0, 1.0)

    def closest(self, word: str, depth: int) -> list[tuple[str, float]]:
        """Every other word, most similar first."""
        likeness = self.similarities(word, depth)
        return [(self.words[i], float(likeness[i]))
                for i in np.argsort(-likeness, kind="stable") if self.words[i] != word]


def word_vectors(gguf: "GGUFFile", tokenizer, words: list[str],
                 table: "PatchTable | None" = None,
                 stop: Callable[[], bool] = lambda: False,
                 progress: Callable[[str], None] = lambda text: None,
                 known: WordVectors | None = None) -> WordVectors:
    """Read every word's vectors; those in ``known`` are not read again.

    ``known`` must come from the same model and weights. Mixture-of-experts
    models only give the embedding, as :class:`BatchRunner` cannot run them.
    """
    if not words:
        raise ValueError("enter at least one word")
    have = {} if known is None else {w: i for i, w in enumerate(known.words)}
    starters = [] if known is not None else [w for w, _ in parse_words(STARTER_WORDS)]
    new = [w for w in dict.fromkeys([*starters, *words]) if w not in have]
    states = np.zeros((0, 0, 0), dtype=np.float32)
    if new:
        states = read_states(gguf, tokenizer, new, table, stop, progress)
    average = known.average if known is not None else states[:len(starters)].mean(axis=0)
    fresh = {w: i for i, w in enumerate(new)}
    out = np.empty((len(words), *average.shape), dtype=np.float16)
    for row, word in enumerate(words):
        out[row] = (known.directions[have[word]] if word in have
                    else unit(states[fresh[word]] - average))
    return WordVectors(list(words), out, average)


def read_states(gguf, tokenizer, words, table=None, stop=lambda: False,
                progress=lambda text: None, base=None) -> np.ndarray:
    """Hidden states ``(words, layers + 1, channels)`` at each word's last token.

    ``base`` shares the decoded weights of an open model."""
    stepper = ExecutionStepper(gguf, tokenizer, patch_table=table, max_kv=1)
    model = stepper.model
    runner = None
    if not any(roles.is_moe for roles in model.layers):
        runner = BatchRunner(gguf, tokenizer, patch_table=table, stop=stop, keep_weights=True,
                             base=base)
    depths = len(model.layers) + 1 if runner is not None else 1
    states = np.empty((len(words), depths, model.hidden_dim), dtype=np.float32)
    lead = tokenizer.encode(SENTENCE)
    for start in range(0, len(words), _BATCH):
        if stop():
            raise Stopped
        progress(f"{start} of {len(words)} words")
        prompts = [tokenizer.encode(f"{SENTENCE} {w}") for w in words[start:start + _BATCH]]
        for row, ids in enumerate(prompts, start):
            own = ids[len(lead):] if ids[:len(lead)] == lead else ids[-1:]
            states[row, 0] = np.mean([stepper.read(model.token_embd, (int(i),)).reshape(-1)
                                      for i in own or ids[-1:]], axis=0)
        if runner is not None:
            def keep(layer, _neurons, _heads, stream, rows=slice(start, start + len(prompts))):
                states[rows, layer + 1] = stream
            runner.begin(prompts, keep, scores=False)
    return states


def neighbor_map(vectors: np.ndarray, start: np.ndarray | None = None,
                 stop: Callable[[], bool] = lambda: False, steps: int = 500) -> np.ndarray:
    """A flat map ``(n, 2)`` that keeps similar vectors together (t-SNE).

    Neighbors on the map are neighbors in latent space; how far apart distant
    groups land means little. ``vectors`` have length 1. The result is always
    the same for the same input; ``start`` (an earlier map) keeps it familiar.
    """
    vectors = np.asarray(vectors, dtype=np.float32)
    n = len(vectors)
    if start is None:
        start = project(vectors)(vectors)[:, :2]
    if n < 5:
        return np.asarray(start, dtype=np.float32)
    far = np.maximum(2.0 - 2.0 * vectors @ vectors.T, 0.0)
    np.fill_diagonal(far, np.inf)
    # each word's reach is set so that it has about this many neighbors
    target = np.log(min(12.0, (n - 1) / 3))
    nearest = far.min(axis=1, keepdims=True)
    finite = np.where(np.isfinite(far), far - nearest, 0.0)
    low, high = np.full((n, 1), -10.0), np.full((n, 1), 20.0)     # log of the sharpness
    for _ in range(40):
        middle = (low + high) / 2
        near = np.exp(-np.exp(middle) * finite)
        np.fill_diagonal(near, 0.0)
        total = near.sum(axis=1, keepdims=True)
        spread = np.log(total) + np.exp(middle) * (near * finite).sum(axis=1, keepdims=True) / total
        low, high = np.where(spread > target, middle, low), np.where(spread > target, high, middle)
    near = (near / total).astype(np.float32)
    near = np.maximum((near + near.T) / (2 * n), 1e-12)

    at = np.asarray(start, dtype=np.float32)
    at = (at - at.mean(axis=0)) / max(float(at.std()), 1e-9) * 0.01
    # identical points would never separate
    at = at + np.random.default_rng(0).normal(0, 1e-4, at.shape).astype(np.float32)
    speed, gain = np.zeros_like(at), np.ones_like(at)
    rate = max(n / 12.0, 20.0)
    for step in range(steps):
        if stop():
            raise Stopped
        early = step < steps // 4
        square = (at * at).sum(axis=1)
        close = 1.0 / (1.0 + np.maximum(square[:, None] + square - 2 * at @ at.T, 0.0))
        np.fill_diagonal(close, 0.0)
        pull = ((12.0 if early else 1.0) * near - close / close.sum()) * close
        slope = 4.0 * (pull.sum(axis=1, keepdims=True) * at - pull @ at)
        gain = np.maximum(np.where(slope * speed < 0, gain + 0.2, gain * 0.8), 0.01)
        speed = (0.5 if early else 0.8) * speed - rate * gain * slope
        at = at + speed
        at -= at.mean(axis=0)
    return at


def find_groups(vectors: np.ndarray, count: int, rounds: int = 50) -> tuple[np.ndarray, list[int]]:
    """Split vectors of length 1 into ``count`` groups of similar ones (k-means).

    Returns each vector's group and, for each group, its most typical member.
    """
    vectors = np.asarray(vectors, dtype=np.float32)
    count = min(count, len(vectors))
    first = int(np.argmax(vectors @ vectors.mean(axis=0)))
    chosen = [first]
    best = vectors @ vectors[first]
    while len(chosen) < count:                      # start from words unlike each other
        chosen.append(int(np.argmin(best)))
        best = np.maximum(best, vectors @ vectors[chosen[-1]])
    centers = vectors[chosen]
    group = np.full(len(vectors), -1)
    for _ in range(rounds):
        now = np.argmax(vectors @ centers.T, axis=1)
        if np.array_equal(now, group):
            break
        group = now
        centers = np.stack([unit(vectors[group == g].mean(axis=0)) if (group == g).any()
                            else centers[g] for g in range(len(centers))])
    kept = [g for g in range(len(centers)) if (group == g).any()]
    typical = [int(np.flatnonzero(group == g)[np.argmax(vectors[group == g] @ centers[g])])
               for g in kept]
    return np.searchsorted(kept, group), typical
