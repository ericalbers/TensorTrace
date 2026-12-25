"""Common ground of two models: how far one's latent space maps onto the other's.

Two models have different channels, layers and tokens, so their vectors cannot
be compared directly. Both can read the same text, though. That gives pairs of
vectors that mean the same, and two questions about them:

- *Relations*: do both models find the same words alike? This needs no map, so
  it shows which layers correspond, whatever their size.
- *Matches*: after fitting a linear map on some words, does a word that was
  not used land nearest to itself in the other model?

A high match rate alone can mislead: it may come from spelling, which every
model encodes. The same test is therefore run with a map from spelling alone,
and with pairs that were mixed up.
"""

from __future__ import annotations

import re
import zlib
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable

import numpy as np

from tensortrace.exec.batch import BatchRunner, Stopped

from .latent import unit
from .words import STARTER_WORDS, parse_words, read_states

if TYPE_CHECKING:
    from tensortrace.gguf import GGUFFile

#: Words read by default. Fewer than FEWEST cannot fit a map worth testing.
COUNT, FEWEST = 1500, 60
#: Directions of the first model that the map uses, and how strongly it is held back.
_DIRECTIONS, _RESTRAINT = 256, 0.1
_FOLDS = 5
_PASSAGE = 60           # words of running text that are read together
_SKIPPED = 2            # first words of a passage: their states are unlike all others


# --------------------------------------------------------- the same text in both

def shared_words(a: "GGUFFile", b: "GGUFFile", count: int = COUNT,
                 own: str = "") -> list[tuple[str, str]]:
    """``(word, group)``: your words, the starter words, then common words that
    are a single token in both models."""
    found = dict(parse_words(own))
    for word, group in parse_words(STARTER_WORDS):
        found.setdefault(word, group)
    vocabularies = [{t: i for i, t in enumerate(g.metadata.get("tokenizer.ggml.tokens") or [])}
                    for g in (a, b)]
    first, second = vocabularies
    # tokenizers number their tokens from common to rare
    ranked = sorted((max(i / len(first), second[t] / len(second)), t[1:])
                    for t, i in first.items()
                    if t in second and re.fullmatch("[Ġ▁][A-Za-z]{4,}", t))
    for _, word in ranked:
        if len(found) >= count:
            break
        found.setdefault(word, "")
    return list(found.items())


def split_passages(text: str, most: int = 4000) -> list[list[str]]:
    """Running text as passages of words, at most ``most`` words in all."""
    words = text.split()[:most]
    return [words[i:i + _PASSAGE] for i in range(0, len(words), _PASSAGE)]


def _word_ends(tokenizer, words: list[str]) -> tuple[list[int], list[int]]:
    """The passage's token ids, and the token that ends each word (-1: none does)."""
    text = " ".join(words)
    ids = tokenizer.encode(text)
    reach = [len(tokenizer.decode(ids[:i + 1])) for i in range(len(ids))]
    extra = reach[-1] - len(text)           # a start token or a leading space
    at = {n - extra: i for i, n in reversed(list(enumerate(reach)))}
    ends, end = [], -1
    for word in words:
        end += len(word) + 1
        ends.append(at.get(end, -1))
    return ids, ends


def read_text(gguf, tokenizer, passages: list[list[str]], stop=lambda: False,
              progress=lambda text: None, base=None) -> tuple[np.ndarray, np.ndarray]:
    """States ``(words, layers + 1, channels)`` where each word of the passages
    ends, and which words have one: tokens need not end where words do."""
    runner = BatchRunner(gguf, tokenizer, stop=stop, keep_weights=True, base=base)
    model = runner.model
    states = np.zeros((sum(map(len, passages)), len(model.layers) + 1, model.hidden_dim),
                      dtype=np.float32)
    known = np.zeros(len(states), dtype=bool)
    row = 0
    for start in range(0, len(passages), 16):
        progress(f"{row} of {len(states)} words")
        part = passages[start:start + 16]
        prompts, rows, tokens, offset = [], [], [], 0
        for words in part:
            ids, ends = _word_ends(tokenizer, words)
            for i, end in enumerate(ends):
                if end >= 0 and i >= _SKIPPED:
                    rows.append(row + i)
                    tokens.append(offset + end)
            prompts.append(ids)
            row += len(words)
            offset += len(ids)
        every = [i for ids in prompts for i in ids]
        for r, t in zip(rows, tokens):
            states[r, 0] = runner.stepper.read(model.token_embd, (int(every[t]),)).reshape(-1)

        def keep(layer, _attention, stream, rows=rows, tokens=tokens):
            states[rows, layer + 1] = stream[tokens]
        runner.begin(prompts, scores=False, on_pass=keep)
        known[rows] = True
    return states, known


def read_both(a: "GGUFFile", b: "GGUFFile", tokenizer_a, tokenizer_b, own: str = "",
              text: str = "", count: int = COUNT, stop=lambda: False,
              progress=lambda text: None, base=None) -> tuple:
    """The same words, or running text, read by both models.

    Returns what :func:`compare_models` takes: the states of each, the words,
    their groups and their passages. ``base`` is an open stepper of A.
    """
    from tensortrace.exec import ModelDesc

    for gguf in (a, b):
        if any(roles.is_moe for roles in ModelDesc.from_gguf(gguf).layers):
            raise ValueError(f"{gguf.name}: mixture-of-experts models cannot be compared yet")

    def saying(name):
        return lambda what: progress(f"{name}: {what}")
    if text:
        passages = split_passages(text)
        if len(passages) < _FOLDS:
            raise ValueError(f"the text is too short: {_FOLDS * _PASSAGE} words or more "
                             "are needed")
        first, known_a = read_text(a, tokenizer_a, passages, stop, saying(a.name), base)
        second, known_b = read_text(b, tokenizer_b, passages, stop, saying(b.name))
        both = known_a & known_b
        words = [w for passage in passages for w in passage]
        numbers = np.repeat(np.arange(len(passages)), [len(p) for p in passages])
        return (first[both], second[both], [w for w, ok in zip(words, both) if ok],
                [""] * int(both.sum()), numbers[both])
    listed = shared_words(a, b, count, own)
    words = [w for w, _ in listed]
    return (read_states(a, tokenizer_a, words, None, stop, saying(a.name), base),
            read_states(b, tokenizer_b, words, None, stop, saying(b.name)),
            words, [g for _, g in listed], None)


# ------------------------------------------------------------------- comparing

@dataclass
class Match:
    """How well one pair of depths translates; every word was left out once."""

    depths: tuple[int, int]
    ranks: np.ndarray       # of each A word's own B word; 0 is the nearest
    back: np.ndarray        # the other way round
    placed: np.ndarray      # A's words moved to B's space, length 1
    target: np.ndarray      # the same words in B, length 1

    @property
    def rate(self) -> float:
        return float(((self.ranks == 0).mean() + (self.back == 0).mean()) / 2)


@dataclass
class CommonGround:
    words: list[str]
    groups: list[str]               # of each word, or ""
    relations: np.ndarray           # (A's depths, B's depths), -1 to 1
    path: list[int]                 # for each of A's depths, the one of B it is most like
    best: Match
    path_rates: list[float]         # match rate along the path
    path_spelling: list[float]      # the same for a map from spelling to B
    shuffled: float                 # match rate at the best pair, with the pairs mixed up
    spelling: float                 # and with a map from spelling
    occurrence: tuple[float, float] | None = None   # for running text; see same_word

    def by_group(self) -> list[tuple[str, int, float]]:
        """``(group, words, match rate)``, best first."""
        names = [g for g in dict.fromkeys(self.groups) if g]
        rows = []
        for name in names:
            mine = np.array([g == name for g in self.groups])
            rows.append((name, int(mine.sum()), float(
                ((self.best.ranks[mine] == 0).mean() + (self.best.back[mine] == 0).mean()) / 2)))
        return sorted(rows, key=lambda row: -row[2])

    def hardest(self, count: int) -> list[tuple[str, int, str]]:
        """The words that translate worst: ``(word, rank, what it lands on)``."""
        near = np.argmax(self.best.placed @ self.best.target.T, axis=1)
        order = np.argsort(-self.best.ranks, kind="stable")[:count]
        return [(self.words[i], int(self.best.ranks[i]) + 1, self.words[near[i]])
                for i in order if self.best.ranks[i] > 0]


def directions(states: np.ndarray) -> np.ndarray:
    """States relative to their average, at length 1: what the models are compared by."""
    states = states.astype(np.float32)
    return unit(states - states.mean(axis=0))


def compare_relations(a: np.ndarray, b: np.ndarray, most: int = 700) -> np.ndarray:
    """For every pair of depths: do both find the same words alike? (correlation
    of all word-to-word similarities; 1 is the same picture, 0 unrelated)"""
    chosen = np.linspace(0, len(a) - 1, min(most, len(a))).astype(int)
    above = np.triu_indices(len(chosen), 1)

    def pictures(states):
        rows = []
        for depth in range(states.shape[1]):
            v = directions(states[chosen, depth])
            alike = (v @ v.T)[above]
            alike -= alike.mean()
            rows.append(alike / max(float(np.linalg.norm(alike)), 1e-12))
        return np.stack(rows)
    return pictures(a) @ pictures(b).T


def layer_path(relations: np.ndarray) -> list[int]:
    """The best partner of each of A's depths, never going back in B."""
    total = np.zeros_like(relations)
    came = np.zeros(relations.shape, dtype=int)
    for i, row in enumerate(relations):
        if i:
            lead = np.maximum.accumulate(total[i - 1])
            came[i] = np.maximum.accumulate(
                np.where(total[i - 1] >= lead, np.arange(len(row)), 0))
            row = row + lead
        total[i] = row
    out = [int(np.argmax(total[-1]))]
    for i in range(len(relations) - 1, 0, -1):
        out.append(int(came[i][out[-1]]))
    return out[::-1]


def _fit(x: np.ndarray, y: np.ndarray) -> Callable[[np.ndarray], np.ndarray]:
    """The linear map from x to y, held back a little so that it generalizes."""
    middle, goal = x.mean(axis=0), y.mean(axis=0)
    offset = x - middle
    sizes, right = np.linalg.eigh(offset.T @ offset)
    keep = min(_DIRECTIONS, len(x) // 2, len(sizes))
    sizes, right = np.maximum(sizes[-keep:], 0.0), right[:, -keep:]
    push = right / (sizes + _RESTRAINT * max(sizes.mean(), 1e-12))
    weights = push @ (right.T @ (offset.T @ (y - goal)))
    return lambda new: (new - middle) @ weights + goal


def match(a: np.ndarray, b: np.ndarray, depths: tuple[int, int],
          parts: np.ndarray, folds: int = _FOLDS) -> Match:
    """Translate every word with maps fitted without it.

    ``parts`` numbers what must stay together (the passage of each word), so
    that a word's own neighbors never help to fit its map. ``folds=1`` tests
    on a fifth of the words only.
    """
    x, y = directions(a), directions(b)
    placed, returned = np.zeros_like(y), np.zeros_like(x)
    fold = np.random.default_rng(0).permutation(int(parts.max()) + 1)[parts] % _FOLDS
    for k in range(folds):
        out = fold == k
        placed[out] = _fit(x[~out], y[~out])(x[out])
        returned[out] = _fit(y[~out], x[~out])(y[out])
    tested = np.flatnonzero(fold < folds)
    placed, returned = unit(placed), unit(returned)

    def ranks(moved, goal):
        near = moved[tested] @ goal.T
        own = near[np.arange(len(tested)), tested]
        return (near > own[:, None]).sum(axis=1)
    return Match(depths, ranks(placed, y), ranks(returned, x), placed, y)


def spelling_vectors(words: list[str]) -> np.ndarray:
    """Vectors that hold nothing but which letters a word has, and in what order."""
    out = np.zeros((len(words), 1024), dtype=np.float32)
    for row, word in enumerate(words):
        text = f"<{word.lower()}>"
        for size in (1, 2, 3, 4):
            for i in range(len(text) - size + 1):
                out[row, zlib.crc32(text[i:i + size].encode()) % 1024] += 1
    return out


def same_word(found: Match, words: list[str]) -> tuple[float, float] | None:
    """Of words that occur several times: how often a translated one is nearest to
    the right occurrence, and how often by chance. Only context tells them apart."""
    near = found.placed @ found.target.T
    names, group = np.unique([w.lower().strip(".,;:!?\"'()") for w in words], return_inverse=True)
    right, chance = [], []
    for g in range(len(names)):
        rows = np.flatnonzero(group == g)
        if len(rows) > 1:
            right += list(rows[np.argmax(near[np.ix_(rows, rows)], axis=1)] == rows)
            chance += [1 / len(rows)] * len(rows)
    return (float(np.mean(right)), float(np.mean(chance))) if right else None


def compare_models(a: np.ndarray, b: np.ndarray, words: list[str], groups: list[str] | None = None,
                   passages: np.ndarray | None = None, stop=lambda: False,
                   progress=lambda text: None) -> CommonGround:
    """Compare states ``(words, depths, channels)`` of the same words in both models."""
    if len(words) < FEWEST:
        raise ValueError(f"at least {FEWEST} words are needed to fit and test a map; "
                         f"there are {len(words)}")
    parts = np.arange(len(words)) if passages is None else np.unique(
        passages, return_inverse=True)[1]
    if parts.max() < _FOLDS:
        raise ValueError(f"the text is too short: {_FOLDS * _PASSAGE} words or more are needed")
    progress("comparing the layers")
    relations = compare_relations(a, b)
    path = layer_path(relations)
    spelled = spelling_vectors(words)
    rates, by_spelling = [], []
    for depth, other in enumerate(path):
        if stop():
            raise Stopped
        progress(f"translating layer {depth} of {len(path) - 1}")
        rates.append(match(a[:, depth], b[:, other], (depth, other), parts, 1).rate)
        by_spelling.append(match(spelled, b[:, other], (0, other), parts, 1).rate)
    # the depth where the models share most beyond spelling; not the embeddings,
    # which are not yet the models at work
    gain = np.subtract(rates, by_spelling)[1:]
    depth = int(np.argmax(gain)) + 1
    depths = depth, path[depth]
    best = match(a[:, depths[0]], b[:, depths[1]], depths, parts)
    mixed = np.random.default_rng(1).permutation(len(words))
    target = b[:, depths[1]]
    return CommonGround(
        list(words), list(groups or [""] * len(words)), relations, path, best, rates,
        by_spelling,
        match(a[mixed, depths[0]], target, depths, parts).rate,
        match(spelled, target, depths, parts).rate,
        None if passages is None else same_word(best, words))
