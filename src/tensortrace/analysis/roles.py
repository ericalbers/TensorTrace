"""What each layer, head and neuron mostly does, measured on sample words and text."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable

import numpy as np

from tensortrace.exec import ops
from tensortrace.exec.batch import BatchRunner

from .words import SENTENCE, STARTER_WORDS, parse_words

if TYPE_CHECKING:
    from tensortrace.edits import PatchTable
    from tensortrace.gguf import GGUFFile

#: Ordinary text, to see where heads look and when the next word is settled.
TEXTS = (
    "The old lighthouse stood at the edge of the cliff. Every evening the keeper climbed "
    "the stairs, lit the lamp and watched the ships pass until morning.",
    "Water boils at a lower temperature in the mountains because the air pressure is lower "
    "there. That is why food takes longer to cook in a high village.",
    "Maria opened the letter and read it twice. Her brother was coming home after six years "
    "abroad, and he wanted her to meet him at the station.",
    "To make the soup, chop two onions and fry them in butter. Add the carrots, pour in the "
    "stock and let everything simmer for half an hour.",
    "The city council voted on Tuesday to build a new bridge across the river. Work should "
    "begin in the spring and take about three years to finish.",
)

#: What a head can mostly look at, in the order of ``Roles.looks``.
LOOKS = ("previous", "first", "itself", "same", "followed")

#: Attention that makes one kind of look a head's main one.
MAIN_LOOK = 0.4
#: How far above chance a neuron must tell a group apart, in standard deviations.
#: Among a million neuron and group pairs, chance alone would pass about once in ten.
SURE = 5.2
_FEWEST = 8                 # words that must share a first letter for it to be tested
_SHUFFLES = 5
FEWEST_OWN = 12             # words in a group of the user's


@dataclass
class NeuronRole:
    """A neuron more active for one group of words than for the others."""

    layer: int
    index: int
    group: str              # a word group, or "words with s-" for a first letter
    apart: float            # chance that a word of the group moves it more than another word
    words: list[str]        # the starter words that move it most


@dataclass
class Roles:
    """The survey of one model. Depth 0 of ``spelling`` and so on is the embedding."""

    groups: list[str]
    letters: list[str]
    spelling: np.ndarray    # (layers + 1,), how often the first letter can be told
    meaning: np.ndarray     # (layers + 1,), how often the word group can be told
    settled: np.ndarray     # (layers + 1,), how often the final next word already leads
    chance: tuple[float, float]     # of guessing the letter and the group right
    looks: np.ndarray       # (layers, heads, LOOKS), share of attention
    tells: np.ndarray       # (layers, heads, groups), as ``NeuronRole.apart``
    tells_bar: float        # what shuffled groups reach in 1 head of 100
    neurons: list[NeuronRole]       # surest first
    words: list[str] = field(default_factory=list)      # the sample words
    activity: np.ndarray | None = None      # (words, layers, neurons); float16
    heads: list[int] = field(default_factory=list)      # of each layer; the tables fit the most

    def heads_of(self, layer: int) -> range:
        return range(self.heads[layer] if self.heads else self.looks.shape[1])

    def main_look(self, layer: int, head: int) -> str:
        """The key in ``LOOKS`` that describes this head best, or "".

        Finding repeats comes first: on ordinary text, with nothing to find,
        such heads rest on the first token like most others.
        """
        share = dict(zip(LOOKS, self.looks[layer, head]))
        if share["itself"] >= MAIN_LOOK:
            share["same"] = 0.0                 # it matches itself, so also its repeat
        for keys in (("followed", "same"), ("previous", "first", "itself")):
            best = max(keys, key=share.get)
            if share[best] >= MAIN_LOOK:
                return best
        return ""

    def main_group(self, layer: int, head: int) -> str:
        """The word group this head's output tells apart best, or ""."""
        best = int(np.argmax(self.tells[layer, head]))
        return self.groups[best] if self.tells[layer, head, best] > self.tells_bar else ""

    def neurons_of(self, layer: int | None = None, group: str = "") -> list[NeuronRole]:
        return [n for n in self.neurons if layer in (None, n.layer) and group in ("", n.group)]

    def counts(self) -> np.ndarray:
        """``(layers, 2)``: neurons for a first letter, and for a word group."""
        out = np.zeros((len(self.looks), 2), dtype=int)
        for neuron in self.neurons:
            out[neuron.layer, int(neuron.group in self.groups)] += 1
        return out


def _likeness_to_groups(vectors: np.ndarray, labels: np.ndarray, count: int) -> np.ndarray:
    """How alike each word is to every group's average, itself left out.

    ``vectors`` is ``(..., words, channels)``; the result ``(..., words, groups)``.
    """
    vectors = vectors - vectors.mean(axis=-2, keepdims=True)
    vectors = vectors / np.maximum(np.linalg.norm(vectors, axis=-1, keepdims=True), 1e-9)
    member = np.eye(count, dtype=np.float32)[labels]            # (words, groups)
    alike = vectors @ np.swapaxes(vectors, -1, -2)              # word to word
    own = np.arange(len(labels))
    alike[..., own, own] = 0.0
    return alike @ member / np.maximum(member.sum(axis=0) - member, 1.0)


def _told(vectors: np.ndarray, labels: np.ndarray, count: int) -> np.ndarray:
    """The share of words whose group is the one they are most alike to, with
    every group counting the same."""
    right = np.argmax(_likeness_to_groups(vectors, labels, count), axis=-1) == labels
    return np.mean([right[..., labels == g].mean(axis=-1) for g in range(count)], axis=0)


def _apart(values: np.ndarray, member: np.ndarray) -> np.ndarray:
    """The chance that a member's value is above a non-member's (AUC).

    ``values`` is ``(words, ...)`` and ``member`` ``(words, groups)``; the
    result ``(..., groups)``. Equal values share their ranks: where an expert
    did not run, all its neurons are zero.
    """
    flat = values.reshape(len(values), -1)
    inside = member.sum(axis=0)
    pairs = inside * (len(values) - inside)
    out = np.full((flat.shape[1], member.shape[1]), 0.5, dtype=np.float32)
    differ = np.flatnonzero((flat != flat[0]).any(axis=0))      # the rest tell nothing apart
    for start in range(0, len(differ), 4096):                   # what fits in a core's cache
        some = differ[start:start + 4096]
        total = _ranks(flat[:, some].T) @ member.astype(np.float32)
        out[some] = (total - inside * (inside + 1) / 2) / pairs
    return out.reshape(*values.shape[1:], -1)


def _ranks(rows: np.ndarray) -> np.ndarray:
    """Each value's place in its row, from 1; equal values share the average."""
    size = rows.shape[1]
    order = np.argsort(rows, axis=1, kind="stable")
    ordered = np.take_along_axis(rows, order, axis=1)
    places = np.arange(1, size + 1, dtype=np.float32)
    new = np.ones(rows.shape, dtype=bool)
    new[:, 1:] = ordered[:, 1:] != ordered[:, :-1]
    first = np.maximum.accumulate(np.where(new, places, np.float32(0)), axis=1)
    ends = np.ones(rows.shape, dtype=bool)
    ends[:, :-1] = new[:, 1:]
    last = np.minimum.accumulate(np.where(ends, places, np.float32(size))[:, ::-1],
                                 axis=1)[:, ::-1]
    ranks = np.empty(rows.shape, dtype=np.float32)
    np.put_along_axis(ranks, order, (first + last) / 2, axis=1)
    return ranks


def _heads_apart(outputs: np.ndarray, labels: np.ndarray, count: int) -> np.ndarray:
    """``(heads, groups)`` for head outputs ``(heads, words, head_dim)``."""
    likeness = _likeness_to_groups(outputs, labels, count)      # (heads, words, groups)
    member = np.eye(count, dtype=bool)[labels]
    return np.stack([_apart(likeness[..., g].T, member[:, g:g + 1])[:, 0]
                     for g in range(count)], axis=-1)


def _looks(runner: BatchRunner, singles: list[int]):
    """Where every head looks, and when the next word is settled."""
    model, encode = runner.model, runner.stepper.tokenizer.encode
    limit = model.context_length
    texts = [encode(text)[:limit] for text in TEXTS]
    # The same tokens in the same meaningless order, twice: only there can a
    # head that finds repeats be told from one that follows the grammar.
    order = np.random.default_rng(0).permutation(singles)[:min(40, limit // 2)]
    n = len(order)
    prompts = [*texts, [*map(int, order)] * 2]
    looks = np.zeros((model.n_layers, model.most_heads, len(LOOKS)), dtype=np.float32)
    lengths = [len(ids) for ids in texts]
    ends = np.cumsum(lengths)
    rows = np.concatenate([np.arange(end - size + 3, end) for end, size in zip(ends, lengths)])
    rows = rows[::max(1, len(rows) // 100)]
    states = []

    def keep(layer, attention, _stream):
        states.append(runner.states[rows])
        parts = []
        attention = [ops.attention_shares(weights) for weights in attention]
        many = len(attention[0])
        for weights in attention[:-1]:
            at = np.arange(3, weights.shape[1])         # the first tokens have little choice
            parts.append(np.stack([weights[:, at, at - 1], weights[:, at, 0],
                                   weights[:, at, at]], axis=-1))
        looks[layer, :many, :3] = np.concatenate(parts, axis=1).mean(axis=1)
        at = np.arange(n + 1, 2 * n)
        looks[layer, :many, 3] = attention[-1][:, at, at - n].mean(axis=1)
        looks[layer, :many, 4] = attention[-1][:, at, at - n + 1].mean(axis=1)
    runner.begin(prompts, scores=False, on_pass=keep)
    embedded = runner.embed(np.concatenate(texts)[rows])
    if model.streams:
        embedded = np.repeat(embedded[:, None], model.streams, axis=1)
    every = np.concatenate([embedded, *states])                 # one pass over the vocabulary
    words = runner.likeliest(every).reshape(model.n_layers + 1, -1)
    return looks, (words == words[-1]).mean(axis=1)


def _check_groups(pairs: list[tuple[str, str]], own: list[tuple[str, str]]) -> None:
    """Too few words could never stand out surely enough to be reported."""
    for name in dict.fromkeys(group for _, group in own):
        if not name:
            raise ValueError("give each group of words a name, as in: birds: owl, crow, ...")
        size = sum(group == name for _, group in pairs)
        if size < FEWEST_OWN:
            raise ValueError(f"the group {name!r} has {size} words; "
                             f"it needs at least {FEWEST_OWN} to be measured")


def survey(gguf: "GGUFFile", tokenizer, table: "PatchTable | None" = None,
           stop: Callable[[], bool] = lambda: False,
           progress: Callable[[str], None] = lambda text: None,
           own_words: str = "", base=None) -> Roles:
    """Measure what every layer, head and neuron does with the sample words and text.

    ``own_words`` adds groups, one ``name: word, word, ...`` per line. ``base``
    shares decoded weights (:class:`~tensortrace.exec.KeepingStepper`).
    """
    pairs = parse_words(own_words + "\n" + STARTER_WORDS)
    _check_groups(pairs, parse_words(own_words))
    runner = BatchRunner(gguf, tokenizer, patch_table=table, stop=stop, keep_weights=True,
                         base=base)
    model = runner.model
    words = [word for word, _ in pairs]
    groups = list(dict.fromkeys(group for _, group in pairs))
    labels = np.array([groups.index(group) for _, group in pairs])
    firsts = [word[0].lower() for word in words]
    letters = sorted(c for c in set(firsts) if firsts.count(c) >= _FEWEST)
    spelled = np.array([i for i, c in enumerate(firsts) if c in letters])
    letter_labels = np.array([letters.index(firsts[i]) for i in spelled])
    member = np.concatenate([np.eye(len(groups), dtype=bool)[labels],
                             np.array([[c == x for x in letters] for c in firsts])], axis=1)
    names = [*groups, *(f"words with {c}-" for c in letters)]
    size = member.sum(axis=0)
    spread = np.sqrt((len(words) + 1) / (12.0 * size * (len(words) - size)))
    rng = np.random.default_rng(0)
    mixed_up = [rng.permutation(labels) for _ in range(_SHUFFLES)]
    # Countries are the only words with a capital. To count as telling them apart,
    # a head or neuron must also do it when all the other words have one too.
    proper = [g for g in range(len(groups))
              if all(words[w][0].isupper() for w in np.flatnonzero(labels == g))]
    plain = np.flatnonzero(~np.isin(labels, proper))
    capitals = np.arange(len(words))
    capitals[plain] = len(words) + np.arange(len(plain))    # rows of the capitalized copies

    prompts = [tokenizer.encode(f"{SENTENCE} {word}") for word in words]
    copies = [tokenizer.encode(f"{SENTENCE} {words[w].capitalize()}") for w in plain]
    lead = len(tokenizer.encode(SENTENCE))
    states = np.empty((model.n_layers + 1, len(words), model.hidden_dim), dtype=np.float32)
    states[0] = np.stack([np.mean(runner.embed(ids[lead:] or ids[-1:]), axis=0)
                          for ids in prompts])
    tells = np.zeros((model.n_layers, model.most_heads, len(groups)), dtype=np.float32)
    by_chance, neurons = [], []
    activity = np.empty((len(words), model.n_layers, model.intermediate_dim), dtype=np.float16)

    def keep(layer, active, heads, stream):
        progress(f"layer {layer + 1} of {model.n_layers}")
        states[layer + 1] = stream[:len(words)]
        activity[:, layer] = active[:len(words)]
        outputs = heads[:len(words)].transpose(1, 0, 2)
        here = tells[layer, :len(outputs)]
        here[:] = _heads_apart(outputs, labels, len(groups))
        capital = _heads_apart(heads[capitals].transpose(1, 0, 2), labels, len(groups))
        here[:, proper] = np.minimum(here, capital)[:, proper]
        by_chance.extend(_heads_apart(outputs, wrong, len(groups)).max(axis=1)
                         for wrong in mixed_up)
        apart = _apart(active[:len(words)], member)
        apart[:, proper] = np.minimum(apart[:, proper],
                                      _apart(active[capitals], member[:, proper]))
        sure = (apart - 0.5) / spread
        best = np.argmax(sure, axis=1)
        for i in np.flatnonzero(sure.max(axis=1) >= SURE):
            top = np.argsort(-active[:len(words), i], kind="stable")[:6]
            neurons.append((float(sure[i, best[i]]), NeuronRole(
                layer, int(i), names[best[i]], float(apart[i, best[i]]),
                [words[w] for w in top])))
    runner.begin([*prompts, *copies], keep, scores=False)
    progress("reading sample text")
    singles = [ids[-1] for ids in prompts if len(ids) == lead + 1]
    if len(singles) < 2:                        # a tokenizer that knows no whole words
        singles = sorted({i for ids in prompts for i in ids})
    looks, settled = _looks(runner, singles)
    neurons.sort(key=lambda found: -found[0])
    return Roles(
        groups, letters,
        spelling=_told(states[:, spelled], letter_labels, len(letters)),
        meaning=_told(states, labels, len(groups)), settled=settled,
        chance=(1 / len(letters), 1 / len(groups)), looks=looks, tells=tells,
        tells_bar=float(np.quantile(np.concatenate(by_chance), 0.99)),
        neurons=[neuron for _, neuron in neurons], words=words, activity=activity,
        heads=[roles.heads for roles in model.layers])
