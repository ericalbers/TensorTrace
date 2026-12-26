"""Which neurons, heads and channels make up a word's vector, layer by layer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable

import numpy as np

from tensortrace.exec.batch import BatchRunner
from tensortrace.exec.experts import onto
from tensortrace.exec.ops import as_added

from .compare import LayerDiff
from .words import SENTENCE, STARTER_WORDS, parse_words

if TYPE_CHECKING:
    from tensortrace.edits import PatchTable
    from tensortrace.gguf import GGUFFile

#: How many neurons, heads and channels are fully bright in each layer.
BRIGHT_NEURONS, BRIGHT_HEADS, BRIGHT_CHANNELS = 10, 2, 5


@dataclass
class UsualActivity:
    """What the starter words do, to tell what is special about another word."""

    words: list[str]
    neurons: np.ndarray         # (words, layers, neurons); float16
    average: np.ndarray         # (layers, neurons)
    heads: np.ndarray           # (layers, heads, head_dim), the average
    streams: np.ndarray         # (layers, channels), the average
    embedded: np.ndarray        # (channels,), the average vector that enters layer 0


@dataclass
class Source:
    """A neuron or head, and how much of the word's vector it writes."""

    kind: str                   # "ffn" | "head"
    layer: int
    index: int
    share: float                # of the vector as it leaves that layer


@dataclass
class WordActivity:
    """One word against the average word.

    The word's vector at a layer is the state leaving it, less the average
    word's, as in the Latent space tab. A share is the part of its length that
    a neuron or head of that same layer adds; negative ones work against it.
    What earlier layers wrote is carried along and not counted again.
    """

    word: str
    vectors: np.ndarray         # (layers, channels), length 1
    neurons: np.ndarray         # (layers, neurons), shares
    heads: np.ndarray           # (layers, heads), shares
    excess: np.ndarray          # (layers, neurons), activation less the average
    written: np.ndarray         # (layers, heads, head_dim), head outputs less the average
    path: np.ndarray            # (layers + 1, channels), the state less the average, from layer 0's input
    usual: UsualActivity

    def strongest(self, count: int = 40, per_layer: int = 4) -> list[Source]:
        """The largest shares, with at most ``per_layer`` from one layer."""
        found = []
        for layer in range(len(self.neurons)):
            here = [Source(kind, layer, int(i), float(shares[layer, i]))
                    for kind, shares in (("ffn", self.neurons), ("head", self.heads))
                    for i in np.argsort(-shares[layer])[:per_layer] if shares[layer, i] > 0]
            found += sorted(here, key=lambda s: -s.share)[:per_layer]
        return sorted(found, key=lambda s: -s.share)[:count]

    def alike(self, layer: int, neuron: int, count: int = 3) -> list[str]:
        """The starter words that move this neuron the same way, and at least
        half as far as this word does; strongest first."""
        mine = float(self.excess[layer, neuron])
        theirs = (self.usual.neurons[:, layer, neuron].astype(np.float32)
                  - self.usual.average[layer, neuron]) * np.sign(mine)
        return [self.usual.words[i] for i in np.argsort(-theirs)
                if theirs[i] > abs(mine) / 2
                and self.usual.words[i].lower() != self.word.lower()][:count]

    def colors(self) -> dict[int, LayerDiff]:
        """For ``SceneGraph.set_word``: how bright everything is, by layer."""
        def bright(values: np.ndarray, count: int) -> float:
            count = min(count, len(values))
            return max(float(np.partition(values, -count)[-count]), 1e-9)

        out = {}
        for layer in range(len(self.neurons)):
            # squares of a vector of length 1 add up to 1: each channel's part of it
            rows = (self.vectors[layer] ** 2, np.maximum(self.neurons[layer], 0.0),
                    np.maximum(self.heads[layer], 0.0))
            out[layer] = LayerDiff(*rows, scales=tuple(
                bright(row, count) for row, count in zip(
                    rows, (BRIGHT_CHANNELS, BRIGHT_NEURONS, BRIGHT_HEADS))))
        return out


def _run(runner: BatchRunner, words: list[str]):
    """The words' neurons as float16, which halves what a large model needs, and the
    neurons' averages, heads, streams and what enters layer 0."""
    model, layers = runner.model, runner.model.n_layers
    neurons = np.empty((len(words), layers, model.intermediate_dim), dtype=np.float16)
    average = np.empty(neurons.shape[1:], dtype=np.float32)
    heads = np.empty((len(words), layers, model.most_heads, model.largest_head), dtype=np.float32)
    streams = np.empty((len(words), layers, model.hidden_dim), dtype=np.float32)

    def keep(layer, n, h, s):
        attention, feed_forward = runner.gains
        n = n * feed_forward
        neurons[:, layer], average[layer], streams[:, layer] = n, n.mean(axis=0), s
        heads[:, layer] = model.pad_heads(h * np.asarray(attention).reshape(-1, 1, 1))
    prompts = [runner.stepper.tokenizer.encode(f"{SENTENCE} {w}") for w in words]
    runner.begin(prompts, keep, scores=False)
    embedded = np.stack([runner.stepper.embed(ids[-1]) for ids in prompts])
    return neurons, average, heads, streams, embedded


def word_activity(gguf: "GGUFFile", tokenizer, word: str,
                  table: "PatchTable | None" = None,
                  stop: Callable[[], bool] = lambda: False,
                  progress: Callable[[str], None] = lambda text: None,
                  usual: UsualActivity | None = None) -> WordActivity:
    """Read a word and find what writes its vector.

    ``usual``, from an earlier result with the same model and weights, saves
    reading the starter words again.
    """
    runner = BatchRunner(gguf, tokenizer, patch_table=table, stop=stop,
                         keep_weights=usual is None)
    if usual is None:
        progress("reading the starter words, to compare with")
        words = [w for w, _ in parse_words(STARTER_WORDS)]
        neurons, average, heads, streams, embedded = _run(runner, words)
        usual = UsualActivity(words, neurons, average,
                              heads.mean(axis=0), streams.mean(axis=0), embedded.mean(axis=0))
    progress(f"reading “{word}”")
    _, neurons, heads, streams, embedded = _run(runner, [word])       # the average of one is exact
    heads, streams = heads[0], streams[0]
    excess, heads, gap = neurons - usual.average, heads - usual.heads, streams - usual.streams
    length = np.maximum(np.linalg.norm(gap, axis=1, keepdims=True), 1e-9)
    vectors = gap / length
    by_neuron = np.empty_like(excess)
    by_head = np.empty(heads.shape[:2], dtype=np.float32)
    for layer, roles in enumerate(runner.model.layers):
        read = runner.stepper.read
        by_neuron[layer] = excess[layer] * (
            onto(read, roles, as_added(read, roles.ffn_post_norm, vectors[layer]), excess[layer]))
        reads = as_added(read, roles.attn_post_norm, vectors[layer]) @ read(roles.attn_o)
        by_head[layer] = (heads[layer] * runner.model.pad_heads(
            reads.reshape(roles.heads, roles.head_dim))).sum(axis=1)
    return WordActivity(word, vectors, by_neuron / length, by_head / length, excess, heads,
                        np.concatenate([embedded - usual.embedded, gap]), usual)
