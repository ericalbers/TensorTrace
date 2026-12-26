"""Explaining a prediction: which heads and neurons produced it.

A token's score is a linear read-out of the final stream, and the stream is a
sum of what every head and neuron wrote. So, with the final normalization held
at its recorded value, the score splits *exactly* into one amount per head and
neuron (plus the token's own embedding). Scores are taken relative to the
average token, so parts that raise every token equally do not count.

The **chain** then follows the strongest part backwards. A head is followed to
the token it copied from; a neuron to what switched it on. Each hop repeats the
same split for the stream that part read, with attention, normalization and the
neuron's gate held at their recorded values. That makes the hops a first-order
account of the path, while the ranking of direct parts is exact.

Qwen 4 passes on several streams and mixes them before every read-out. A
direction then has a row for each stream, and what a part wrote counts in each
by the share that stream took (:mod:`.replay`). The split stays exact.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Callable

import numpy as np

from . import experts, linear, ops
from .flow import _top
from .ops import activation_slope, as_added
from .trace import LayerPass

if TYPE_CHECKING:
    from .recording import Recording
    from .replay import StreamReplay
    from .stepper import ExecutionStepper


@dataclass(frozen=True)
class Part:
    """One contributor; ``amount`` is in units of the predicted token's score."""

    kind: str          # "head" | "ffn" | "embedding" | "sequence" (Qwen 4's table of
                       # token sequences) | "experts" (a whole MoE layer, for
                       # recordings that lack its neurons)
    layer: int
    index: int
    token: int         # the token whose stream it wrote to
    amount: float
    source: int = -1   # for heads in a chain: the token it copied from


@dataclass
class Explanation:
    position: int                   # the token after which this was predicted
    token_id: int
    text: str
    probability: float
    score: float                    # above the average token's
    parts: list[Part] = field(default_factory=list)   # strongest direct parts
    chain: list[Part] = field(default_factory=list)   # from the prediction back
    other: float = 0.0              # biases, edits to the stream, rounding


def explanation_to_dict(explanation: Explanation) -> dict:
    return asdict(explanation)


def explanation_from_dict(data: dict) -> Explanation:
    data = dict(data)
    for key in ("parts", "chain"):
        data[key] = [Part(**part) for part in data[key]]
    return Explanation(**data)


def part_name(part: Part) -> str:
    return {"head": f"layer {part.layer} head {part.index}",
            "ffn": f"layer {part.layer} neuron {part.index}",
            "experts": f"layer {part.layer} experts",
            "sequence": f"word sequence ending at token {part.token + 1}",
            "embedding": f"embedding of token {part.token + 1}"}[part.kind]


def chain_text(explanation: Explanation, tokens: list[tuple[int, str]]) -> str:
    """The chain on one line, from the prediction back to its origin."""
    steps = [f"{explanation.text!r} ({explanation.probability:.0%})"]
    for part in explanation.chain:
        name = part_name(part)
        if part.source >= 0:
            name += f" reading token {part.source + 1} {tokens[part.source][1]!r}"
        elif part.kind in ("embedding", "sequence"):
            name += f" {tokens[part.token][1]!r}"
        steps.append(name)
    return " <- ".join(steps)


def explanation_log(recording: "Recording") -> str:
    """Every traced prediction of a run, with its strongest parts, as text."""
    lines = [f"prompt: {recording.prompt!r}"]
    if recording.edits:
        lines.append("edits: " + "; ".join(recording.edits))
    for position, found in sorted(recording.explanations.items()):
        lines += ["", f"after token {position + 1} {recording.tokens[position][1]!r}: "
                      + chain_text(found, recording.tokens),
                  f"  score {found.score:+.2f} over the average token, of which:"]
        lines += [f"  {part.amount:+7.2f}  {part_name(part)}" for part in found.parts]
    return "\n".join(lines) + "\n"


class Explainer:
    """Explains the predictions of recorded runs of one model."""

    def __init__(self, stepper: "ExecutionStepper") -> None:
        self.stepper = stepper
        self.model = stepper.model
        self._mean_row: np.ndarray | None = None
        self._streams: StreamReplay | None = None       # of the run being explained

    def explain(self, recording: "Recording", position: int, *, parts: int = 12,
                hops: int = 8, stop: Callable[[], bool] = lambda: False,
                token: int | None = None, against: int | None = None
                ) -> Explanation | None:
        """Explain the top prediction after ``position`` (``None``: stopped).

        ``token`` asks about another one instead. With ``against``, scores are
        taken relative to that token rather than to the average one, which
        shows why the first was preferred to the second.
        """
        if not recording.complete(position):
            raise ValueError(f"token {position + 1} has no prediction yet")
        passes = [recording.passes(t) for t in range(position + 1)]
        token_id, text, probability = recording.top[position][0]
        if token is not None and token != token_id:
            scores = recording.logits(position).astype(np.float64)
            chances = np.exp(scores - scores.max())
            token_id, text = token, self.stepper.tokenizer.decode([token])
            probability = float(chances[token] / chances.sum())
        self._streams = recording.streams(self.stepper) if self.model.streams else None
        end = self.model.n_layers
        toward = self._output_row(token_id)
        if against is not None:
            toward = toward - self._output_row(against)
        toward = self._behind_norm(toward, position, end, "head", passes[position])
        score = self._amount(toward, position, end, "head", passes[position])
        found, other = self._split(toward, passes[position], self.model.n_layers,
                                   False, position, stop)
        if found is None:
            return None
        result = Explanation(position, token_id, text, probability, score,
                             found[:parts], [], other)
        while found and found[0].amount > 0 and len(result.chain) < hops:
            part = found[0]
            if part.kind in ("embedding", "sequence", "experts"):
                result.chain.append(part)
                break
            here = passes[part.token][part.layer]
            if part.kind == "head":
                source, toward = self._behind_head(part, toward, passes)
                result.chain.append(Part(part.kind, part.layer, part.index, part.token,
                                         part.amount, source))
                found, _ = self._split(toward, passes[source], part.layer, False,
                                       source, stop)
            else:
                result.chain.append(part)
                toward = self._behind_neuron(part, toward, here)
                found, _ = self._split(toward, passes[part.token], part.layer, True,
                                       part.token, stop)
            if found is None:
                return None
        return result

    # ------------------------------------------------------------ the split

    def _split(self, toward: np.ndarray, layers: dict[int, LayerPass], below: int,
               with_attention: bool, token: int, stop
               ) -> tuple[list[Part] | None, float]:
        """Split ``toward @ stream`` over everything written before a point.

        The point is the input of layer ``below``, or (``with_attention``) its
        stream between attention and feed-forward.
        """
        wide, table = self._streams, self.model.ngram
        if wide is None:
            found = [Part("embedding", -1, 0, token, float(toward @ layers[0].before))]
        else:
            found = [Part("embedding", -1, 0, token,
                          float(toward.sum(axis=0) @ wide.embedded[token]))]
            if table is not None and table.layer <= below:
                found.append(Part("sequence", table.layer, 0, token,
                                  float((toward * wide.sequence[token]).sum())))
        total = sum(part.amount for part in found)
        for layer in range(below + with_attention):
            if stop():
                return None, 0.0
            run, roles = layers[layer], self.model.layers[layer]
            by_head = ((self._onto(toward, layer, "head", run) @ self.stepper.read(roles.attn_o)
                        ).reshape(run.mixed.shape) * run.mixed).sum(axis=1)
            total += float(by_head.sum())
            found += [Part("head", layer, int(i), token, float(by_head[i]))
                      for i in range(len(by_head))]
            if layer == below:
                break
            if run.neurons is None:
                amount = (float(toward @ (run.after - run.mid)) if wide is None else
                          float(wide.shared(toward, token, layer, "ffn") @ run.ffn_out))
                total += amount
                found.append(Part("experts", layer, 0, token, amount))
                continue
            by_neuron = run.neurons * experts.onto(
                self.stepper.read, roles, self._onto(toward, layer, "ffn", run), run.neurons)
            total += float(by_neuron.sum())
            found += [Part("ffn", layer, int(i), token, float(by_neuron[i]))
                      for i in _top(by_neuron, 16)]
        whole = self._amount(toward, token, below, "ffn" if with_attention else "head", layers)
        # strongest supporters first, then by how strongly they oppose
        found.sort(key=lambda part: -abs(part.amount))
        supporters = [part for part in found if part.amount > 0]
        ranked = supporters[:1] + [part for part in found if part not in supporters[:1]]
        return ranked, whole - total

    # ------------------------------------------------------------- the hops

    def _behind_head(self, part: Part, toward: np.ndarray, passes
                     ) -> tuple[int, np.ndarray]:
        """The token a head copied from, and the direction it read there."""
        roles = self.model.layers[part.layer]
        size = roles.head_dim
        columns = slice(part.index * size, (part.index + 1) * size)
        output = (self._onto(toward, part.layer, "head", passes[part.token][part.layer])
                  @ self.stepper.read(roles.attn_o, (slice(None), columns)))
        share = passes[part.token][part.layer].attention[part.index]
        seen = np.stack([passes[t][part.layer].attn_in for t in range(len(share))])
        read = self.stepper.read

        def project(name, x):
            bias = self.stepper._bias(name)
            return x @ read(name).T + (0 if bias is None else bias)
        if roles.is_linear:
            back = linear.origins(read, project, roles, self.model.norm_eps, part.index,
                                  output, share, seen)
        else:
            if roles.gated:
                rows = roles.query_rows(part.index)
                gate = read(roles.attn_q, (slice(rows.stop, rows.stop + size),)) @ seen[-1]
                output = output * ops.sigmoid(gate)
            values = output @ read(roles.attn_v, (roles.value_rows(part.index),))
            back = share[:, None] * values
        source = int(np.argmax((back * seen).sum(axis=1)))
        return source, self._behind_norm(back[source], source, part.layer, "head",
                                         passes[source])

    def _behind_neuron(self, part: Part, toward: np.ndarray, run: LayerPass) -> np.ndarray:
        """The direction in the stream that raises a neuron's contribution."""
        roles = self.model.layers[part.layer]

        def row(name: str) -> np.ndarray:
            return self.stepper.read(name, (slice(part.index, part.index + 1),)).reshape(-1)

        writes = float(self._onto(toward, part.layer, "ffn", run) @ self.stepper.read(
            roles.down, (slice(None), slice(part.index, part.index + 1))).reshape(-1))
        up = row(roles.up)
        if roles.gate:
            gate = row(roles.gate)
            opened, slope = activation_slope(self.model.activation, float(gate @ run.ffn_in))
            slopes = slope * float(up @ run.ffn_in) * gate + opened * up
            if roles.blocks:        # what the router gave its expert, taken as fixed
                alone = opened * float(up @ run.ffn_in)
                slopes = slopes * (float(run.neurons[part.index]) / alone if alone else 0.0)
        else:
            slopes = activation_slope(self.model.activation, float(up @ run.ffn_in))[1] * up
        return self._behind_norm(writes * slopes, run.token_pos, part.layer, "ffn",
                                 {part.layer: run})

    # -------------------------------------------------------------- weights

    def _onto(self, toward: np.ndarray, layer: int, kind: str, run: LayerPass) -> np.ndarray:
        """A direction in the stream, for what "head" or "ffn" weights produce."""
        roles = self.model.layers[layer]
        norm = roles.attn_post_norm if kind == "head" else roles.ffn_post_norm
        if self._streams is not None:       # the shares are the gain
            return self._streams.shared(toward, run.token_pos, layer, kind)
        return as_added(self.stepper.read, norm, toward) * np.float32(
            run.gain(self.model, roles, kind))

    def _stream(self, layer: int, kind: str, layers: dict[int, LayerPass]) -> np.ndarray:
        """The stream that a part of a layer (or, after the last, the output) reads."""
        if layer == self.model.n_layers:
            return layers[layer - 1].after
        return layers[layer].before if kind == "head" else layers[layer].mid

    def _amount(self, toward: np.ndarray, token: int, layer: int, kind: str,
                layers: dict[int, LayerPass]) -> float:
        """How far what is read at a point goes in a direction."""
        if self._streams is not None:
            return float((toward * self._streams.at(token, layer, kind)).sum())
        return float(toward @ self._stream(layer, kind, layers))

    def _behind_norm(self, toward: np.ndarray, token: int, layer: int, kind: str,
                     layers: dict[int, LayerPass]) -> np.ndarray:
        """A direction in what a part of a layer reads, as one in the stream."""
        if self._streams is not None:
            return self._streams.behind(toward, token, layer, kind)
        stream = self._stream(layer, kind, layers)
        if layer == self.model.n_layers:
            norm = self.model.output_norm
        else:
            roles = self.model.layers[layer]
            norm = roles.attn_norm if kind == "head" else roles.ffn_norm
        return toward * self.stepper.read(norm) / np.sqrt(
            np.mean(stream * stream) + self.model.norm_eps)

    def _output_row(self, token_id: int) -> np.ndarray:
        """A token's output weights, less those of the average token."""
        name = self.model.output or self.model.token_embd
        if self._mean_row is None:
            total, count = 0.0, self.stepper.gguf.tensor_infos[name].shape[0]
            for start in range(0, count, 8192):
                total = total + self.stepper.read(
                    name, (slice(start, min(start + 8192, count)),)).sum(
                        axis=0, dtype=np.float64)
            self._mean_row = (total / count).astype(np.float32)
        return (self.stepper.row(name, token_id) - self._mean_row
                ) * np.float32(self.model.logit_scale)
