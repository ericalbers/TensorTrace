"""Object tracing: everything that feeds one neuron, channel or head, and
everything it feeds.

Where the forward pass has run, amounts are real terms of the computation
(``weight * input``); before that, the largest weights stand in for them.

What is traced (layer L):

- **neuron**: in, the gate row times the normalized stream; out, its column of
  ``ffn_down`` times its activation.
- **residual channel**: in, what it held in layer L-1 plus what each head and
  neuron of L added; out, the neurons of L and heads of L+1 that read it, and
  what is carried up to L+1.
- **head**: in, the channels its query reads and the tokens it attends to;
  out, the channels it writes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from . import ops
from .events import ATTENDED, OpType, StepEvent
from .flow import _top

if TYPE_CHECKING:
    from .model import ModelDesc
    from .stepper import ExecutionStepper

#: How a link's amount is to be read. Only amounts of one kind are comparable.
ADDS = "adds"          # signed term added to the target (or to its gate)
READS = "reads"        # strength with which a head's query reads a channel
ATTENDS = "attends"    # share of a head's attention
WEIGHT = "weight"      # just the weight: nothing has run yet


@dataclass(frozen=True)
class Link:
    """One thing feeding, or fed by, the traced object."""

    kind: str                     # "residual" | "ffn" | "head" | "token" | "embedding"
    layer: int
    index: int
    amount: float
    how: str = ADDS
    weight: float | None = None   # amount = weight * input, where one weight did it


@dataclass(frozen=True)
class ObjectTrace:
    kind: str                     # "residual" | "ffn" | "head"
    layer: int
    index: int
    measured: bool                # False: only weights, nothing has run here yet
    inputs: tuple[Link, ...] = ()
    outputs: tuple[Link, ...] = ()


@dataclass
class LayerPass:
    """What one layer computed for one token (fields fill in as it runs)."""

    token_pos: int
    attn_in: np.ndarray | None = None      # normalized stream the attention read
    attention: np.ndarray | None = None    # (heads, positions)
    mixed: np.ndarray | None = None        # (heads, head_dim)
    ffn_in: np.ndarray | None = None       # normalized stream the FFN read
    neurons: np.ndarray | None = None
    before: np.ndarray | None = None       # the stream entering the layer
    mid: np.ndarray | None = None          # the stream between attention and FFN
    after: np.ndarray | None = None        # the stream leaving it
    attn_out: np.ndarray | None = None     # what attention and the FFN produced,
    ffn_out: np.ndarray | None = None      # before any post-norm

    def gain(self, model: "ModelDesc", roles, kind: str) -> float:
        """What "head" or "ffn" output was multiplied by, before the weights of
        its post-norm, if it has one."""
        norm, out = ((roles.attn_post_norm, self.attn_out) if kind == "head"
                     else (roles.ffn_post_norm, self.ffn_out))
        if model.streams:       # on average over the streams, each of which took its own share
            before, after = ((self.before, self.mid) if kind == "head"
                             else (self.mid, self.after))
            size = float(out @ out)
            return float((after - before) @ out) / size if size and after is not None else 1.0
        return model.residual_scale * (
            1.0 if norm is None else float(ops.rms_gain(out, model.norm_eps)[0]))


class PassRecorder:
    """Keeps each layer's latest pass; feed it every event in order."""

    def __init__(self, model: "ModelDesc") -> None:
        self.model = model
        self.layers: dict[int, LayerPass] = {}
        self._stream: np.ndarray | None = None

    def clear(self) -> None:
        self.layers.clear()
        self._stream = None

    def on_event(self, ev: StepEvent) -> None:
        layer, op = ev.point.layer, ev.point.op
        if op == OpType.EMBED_LOOKUP:
            self._stream = ev.values
        elif op == OpType.SEQUENCE_ADD and self._stream is not None:
            self._stream = self._stream + ev.values
        if not 0 <= layer < self.model.n_layers:
            return
        roles = self.model.layers[layer]
        if op == OpType.LAYERNORM and ev.tensor == roles.attn_norm:
            self.layers[layer] = LayerPass(ev.point.token_pos, attn_in=ev.values,
                                           before=self._stream)
            return
        run = self.layers.get(layer)
        if run is None or run.token_pos != ev.point.token_pos:
            return
        if op == OpType.LAYERNORM:
            run.ffn_in = ev.values
        elif op in ATTENDED:
            run.attention = ev.attention_weights
        elif op == OpType.ATTN_VALUE_AGG:
            run.mixed = ev.values
        elif op == OpType.ATTN_OUT_PROJ:
            run.attn_out = ev.values
        elif op == OpType.FFN_DOWN:
            run.ffn_out = ev.values
        elif op == OpType.ACTIVATION:
            # older recordings hold only the chosen experts' neurons
            if not roles.is_moe or len(ev.values) == self.model.intermediate_dim:
                run.neurons = ev.values
        elif op == OpType.RESIDUAL_ADD:
            self._stream = ev.values
            if ev.tensor == roles.ffn_norm:
                run.after = ev.values
            else:
                run.mid = ev.values


def trace_object(stepper: "ExecutionStepper", record: PassRecorder, kind: str,
                 layer: int, index: int, k: int = 6, floor: float = 1e-4) -> ObjectTrace:
    """The ``k`` strongest links of each sort on each side of one object.

    Links weaker than ``floor`` times the strongest are left out. What a
    channel carries from the layer below and to the one above is always listed.
    """
    return _Trace(stepper, record, layer, index, k, floor).build(kind)


@dataclass
class _Trace:
    stepper: "ExecutionStepper"
    record: PassRecorder
    layer: int
    index: int
    k: int
    floor: float
    inputs: list[Link] = field(default_factory=list)
    outputs: list[Link] = field(default_factory=list)

    def build(self, kind: str) -> ObjectTrace:
        self.kind = kind
        self.model = self.stepper.model
        self.roles = self.model.layers[self.layer]
        self.run = self.record.layers.get(self.layer)
        done = self.run is not None and {
            "ffn": self.run.neurons, "head": self.run.mixed,
            "residual": self.run.after}[kind] is not None
        if not done:
            self.run = None
        self.gain = {part: self.run.gain(self.model, self.roles, part)
                     if self.run is not None and (self.run.attn_out if part == "head"
                                                  else self.run.ffn_out) is not None else self.model.residual_scale
                     for part in ("head", "ffn")}
        {"ffn": self._neuron, "head": self._head, "residual": self._residual}[kind]()
        return ObjectTrace(kind, self.layer, self.index, done,
                           self._strongest(self.inputs), self._strongest(self.outputs))

    def _strongest(self, links: list[Link]) -> tuple[Link, ...]:
        """The k largest of each kind of amount, strongest first."""
        kept: list[Link] = []
        for how in dict.fromkeys(link.how for link in links):
            same = sorted((link for link in links if link.how == how),
                          key=lambda link: -abs(link.amount))
            least = self.floor * abs(same[0].amount)
            carried = [link for link in same if self._is_carry(link)]
            others = [link for link in same if not self._is_carry(link)]
            kept += carried + [link for link in others[:self.k] if abs(link.amount) >= least]
        return tuple(kept)

    def _is_carry(self, link: Link) -> bool:
        return (self.kind == "residual" and link.kind in ("residual", "embedding")
                and link.index == self.index)

    # ---------------------------------------------------------- weight reads

    def _row(self, tensor: str, row: int, active: np.ndarray | None = None) -> np.ndarray:
        return self.stepper.row(tensor, row, active)

    def _column(self, tensor: str, column: int, active: np.ndarray | None = None) -> np.ndarray:
        """``active``, the layer's neurons, saves reading experts that did not run."""
        index = (slice(None), slice(column, column + 1))
        if active is not None and tensor in self.model.joined:
            return self.stepper.join(tensor, index, active).reshape(-1)
        return self.stepper.read(tensor, index).reshape(-1)

    def _added(self, part: str, values: np.ndarray) -> np.ndarray:
        """What a layer's output vectors amount to in the stream."""
        norm = self.roles.attn_post_norm if part == "head" else self.roles.ffn_post_norm
        return ops.as_added(self.stepper.read, norm, values) * np.float32(self.gain[part])

    def _share(self, part: str, channel: int) -> float:
        """The same factor for one channel."""
        return float(self._added(part, np.ones(self.model.hidden_dim, np.float32))[channel])

    def _products(self, into: list[Link], kind: str, layer: int, weights: np.ndarray,
                  factor) -> None:
        """Links for ``weights * factor`` (or bare weights when there is none)."""
        terms = weights if factor is None else weights * factor
        for i in _top(terms, self.k):
            into.append(Link(kind, layer, int(i), float(terms[i]),
                             WEIGHT if factor is None else ADDS, float(weights[i])))

    # --------------------------------------------------------------- objects

    def _neuron(self) -> None:
        run, layer = self.run, self.layer
        self._products(self.inputs, "residual", layer,
                       self._row(self.roles.gate or self.roles.up, self.index),
                       run and run.ffn_in)
        self._products(self.outputs, "residual", layer,
                       self._added("ffn", self._column(self.roles.down, self.index)),
                       run and run.neurons[self.index])

    def _query_strength(self, layer: int, channel: int) -> np.ndarray:
        """How strongly each head's query weights read one channel."""
        roles = self.model.layers[layer]
        column = self._column(roles.query, channel)
        return np.array([np.linalg.norm(column[roles.query_rows(head)])
                         for head in range(roles.heads)])

    def _head(self) -> None:
        run, layer, head = self.run, self.layer, self.index
        size = self.roles.head_dim
        rows = self.stepper.read(self.roles.query, (self.roles.query_rows(head),))
        strength = np.linalg.norm(rows, axis=0)
        if run is not None:
            strength = strength * np.abs(run.attn_in)
        source = "residual" if layer > 0 else "embedding"
        how = WEIGHT if run is None else READS
        for channel in _top(strength, self.k):
            self.inputs.append(Link(source, layer - 1, int(channel),
                                    float(strength[channel]), how))
        if run is not None and run.attention is not None:
            shares = ops.attention_shares(run.attention[head])
            for token in _top(shares, self.k):
                share = float(shares[token])
                if share >= 0.01:
                    self.inputs.append(Link("token", layer, int(token), share, ATTENDS))

        columns = self.stepper.read(
            self.roles.attn_o, (slice(None), slice(head * size, (head + 1) * size)))
        columns = self._added("head", columns.T).T
        written = (np.linalg.norm(columns, axis=1) if run is None
                   else columns @ run.mixed[head])
        for channel in _top(written, self.k):
            self.outputs.append(Link("residual", layer, int(channel),
                                     float(written[channel]),
                                     WEIGHT if run is None else ADDS))

    def _residual(self) -> None:
        run, layer, channel = self.run, self.layer, self.index
        by_head = self._row(self.roles.attn_o, channel).reshape(
            self.roles.heads, self.roles.head_dim)
        by_head = by_head * self._share("head", channel)
        if run is not None:
            below = "residual" if layer > 0 else "embedding"
            self.inputs.append(Link(below, layer - 1, channel, float(run.before[channel])))
            heads = (by_head * run.mixed).sum(axis=1)
        else:
            heads = np.linalg.norm(by_head, axis=1)
        for head in _top(heads, self.k):
            self.inputs.append(Link("head", layer, int(head), float(heads[head]),
                                    WEIGHT if run is None else ADDS))
        neurons = run and run.neurons
        if run is None or neurons is not None:
            self._products(self.inputs, "ffn", layer,
                           self._row(self.roles.down, channel, neurons)
                           * self._share("ffn", channel), neurons)
            self._products(self.outputs, "ffn", layer,
                           self._column(self.roles.gate or self.roles.up, channel, neurons),
                           run and run.ffn_in[channel])

        if layer + 1 >= self.model.n_layers:
            return
        above = self.record.layers.get(layer + 1)
        if run is None:
            strength = self._query_strength(layer + 1, channel)
        elif above is not None and above.token_pos == run.token_pos:
            self.outputs.append(Link("residual", layer + 1, channel,
                                     float(run.after[channel])))
            strength = (self._query_strength(layer + 1, channel)
                        * abs(float(above.attn_in[channel])))
        else:
            return   # the next layer has not read this token's stream yet
        for head in _top(strength, self.k):
            self.outputs.append(Link("head", layer + 1, int(head), float(strength[head]),
                                     WEIGHT if run is None else READS))
