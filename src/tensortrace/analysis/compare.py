"""Comparing two recordings: where, and in what, two runs differ.

Tokens are lined up first (shared tokens match; a replaced word is compared
with its replacement), then each pair's internal state is compared layer by
layer. The model file is not needed, and the recordings may come from
different quantizations of one model.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from tensortrace.exec.recording import Recording
    from tensortrace.exec.trace import LayerPass


@dataclass
class LayerDiff:
    """One layer's state against a reference; ``None`` where not computed."""

    stream: np.ndarray | None = None     # |difference| per channel, leaving the layer
    neurons: np.ndarray | None = None    # |difference| per neuron
    heads: np.ndarray | None = None      # size of the difference in each head's output
    scales: tuple[float, float, float] = (1.0, 1.0, 1.0)  # a large value of each
    change: float = 0.0   # difference in what the layer added, relative to the stream


def layer_diff(run: "LayerPass", ref: "LayerPass") -> LayerDiff:
    def large(values: np.ndarray) -> float:
        return max(float(np.percentile(np.abs(values), 99)), 1e-6)

    diff = LayerDiff()
    stream = neurons = heads = 1.0
    if run.after is not None and ref.after is not None:
        diff.stream, stream = np.abs(run.after - ref.after), large(ref.after)
        added = (run.after - run.before) - (ref.after - ref.before)
        diff.change = float(np.linalg.norm(added)
                            / max(np.linalg.norm(ref.after), 1e-6))
    if run.neurons is not None and ref.neurons is not None:
        diff.neurons, neurons = np.abs(run.neurons - ref.neurons), large(ref.neurons)
    if run.mixed is not None and ref.mixed is not None:
        diff.heads = np.linalg.norm(run.mixed - ref.mixed, axis=1)
        heads = max(float(np.linalg.norm(ref.mixed, axis=1).max()), 1e-6)
    diff.scales = (stream, neurons, heads)
    return diff


def align(a: list[int], b: list[int]) -> list[tuple[int, int]]:
    """Pairs of token positions to compare, in order.

    Unequal stretches are paired from their end, next to the text they share.
    """
    pairs: list[tuple[int, int]] = []
    for _, a0, a1, b0, b1 in SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        n = min(a1 - a0, b1 - b0)
        pairs += zip(range(a1 - n, a1), range(b1 - n, b1))
    return pairs


@dataclass
class TokenComparison:
    a: int
    b: int
    same_token: bool
    layers: dict[int, LayerDiff]
    neurons: list[tuple[int, int, float, float]] = field(default_factory=list)
    heads: list[tuple[int, int, float]] = field(default_factory=list)

    @property
    def identical(self) -> bool:
        return all(d is None or not d.any() for layer in self.layers.values()
                   for d in (layer.stream, layer.neurons, layer.heads))

    @property
    def peak(self) -> int:
        """The layer where most of the difference is made.

        Layer 0 is left out if there are others: it turns the small embedding
        into the stream, so any change there looks huge.
        """
        layers = [n for n in self.layers if n > 0] or list(self.layers)
        return max(layers, key=lambda n: self.layers[n].change) if layers else 0


class RecordingDiff:
    """Recording ``b`` against recording ``a``."""

    def __init__(self, a: "Recording", b: "Recording") -> None:
        if a.model["shape"] != b.model["shape"]:
            raise ValueError("these recordings come from models of different sizes")
        self.a, self.b = a, b
        ids = [[i for i, _ in r.tokens[:len(r.starts)]] for r in (a, b)]
        self.pairs = align(*ids)
        self.a_of = {q: p for p, q in self.pairs}
        self.only_a = sorted(set(range(len(ids[0]))) - {p for p, _ in self.pairs})
        self.only_b = sorted(set(range(len(ids[1]))) - {q for _, q in self.pairs})

    def compare(self, p: int, q: int, count: int = 6) -> TokenComparison:
        """Compare token ``p`` of a with token ``q`` of b."""
        old, new = self.a.passes(p), self.b.passes(q)
        found = TokenComparison(p, q, self.a.tokens[p][0] == self.b.tokens[q][0], {
            n: layer_diff(new[n], old[n]) for n in sorted(set(old) & set(new))})
        neurons, heads = [], []
        for n, diff in found.layers.items():
            for values, scale, into in ((diff.neurons, diff.scales[1], neurons),
                                        (diff.heads, diff.scales[2], heads)):
                if values is not None:
                    into += [(float(values[i]) / scale, n, int(i))
                             for i in np.argsort(-values)[:count] if values[i] > 0]
        found.neurons = [(n, i, float(old[n].neurons[i]), float(new[n].neurons[i]))
                         for _, n, i in sorted(neurons, reverse=True)[:count]]
        found.heads = [(n, i, share) for share, n, i in sorted(heads, reverse=True)[:count]]
        return found

    def report(self) -> str:
        """The whole comparison as text."""
        from tensortrace.exec.explain import chain_text, part_name

        a, b = self.a, self.b
        lines = [f"A: {a.title}", f"B: {b.title}"]
        for name, recording, extra in (("A", a, self.only_a), ("B", b, self.only_b)):
            if recording.edits:
                lines.append(f"edits in {name}: " + "; ".join(recording.edits))
            if extra:
                lines.append(f"only in {name}: " + ", ".join(
                    f"token {t + 1} {recording.tokens[t][1]!r}" for t in extra))
        if a.model["fingerprint"] != b.model["fingerprint"]:
            lines.append(f"different models: {a.model['name']} / {b.model['name']}")
        for p, q in self.pairs:
            found = self.compare(p, q)
            names = [repr(r.tokens[t][1]) for r, t in ((a, p), (b, q))]
            head = f"token {p + 1}" + (f" / {q + 1}" if p != q else "")
            lines += ["", f"{head}: {names[0]}" + (
                "" if found.same_token else f" -> {names[1]}")]
            if found.identical:
                lines.append("  identical")
                continue
            tops = [r.top.get(t) for r, t in ((a, p), (b, q))]
            if all(tops):
                one, two = [f"{top[0][1]!r} {top[0][2]:.0%}" for top in tops]
                same = tops[0][0][0] == tops[1][0][0]
                lines.append(f"  predicts {one} -> {two}" + ("" if same else "   CHANGED"))
            peak = found.peak
            if found.layers:
                lines.append(f"  differs most in layer {peak} "
                             f"({found.layers[peak].change:.0%} of the stream)")
            if found.heads:
                lines.append("  heads:   " + ", ".join(
                    f"L{n} h{i} {share:.0%}" for n, i, share in found.heads))
            if found.neurons:
                lines.append("  neurons: " + ", ".join(
                    f"L{n} n{i} {x:+.2f}->{y:+.2f}" for n, i, x, y in found.neurons))
            why = [r.explanations.get(t) for r, t in ((a, p), (b, q))]
            if all(why):
                parts = [{part_name(part) for part in e.parts} for e in why]
                lines += [f"  A chain: {chain_text(why[0], a.tokens)}",
                          f"  B chain: {chain_text(why[1], b.tokens)}",
                          f"  parts in both: {', '.join(sorted(parts[0] & parts[1])) or '-'}",
                          f"  only in A: {', '.join(sorted(parts[0] - parts[1])) or '-'}",
                          f"  only in B: {', '.join(sorted(parts[1] - parts[0])) or '-'}"]
        return "\n".join(lines)
