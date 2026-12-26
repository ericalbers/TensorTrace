"""Flow tracing: which inputs contributed most to each layer's output.

Every matrix product is a sum of ``weight * input`` terms. For the strongest
outputs of an operation, the tracer re-reads just those weight rows and keeps
the largest terms, so each edge is an actual term of the computation (or, for
heads, the sum of that head's terms), not an estimate. Inputs are the
normalized values the operation really multiplied.

Traced per layer:

- ``carry``   residual(L-1) -> residual(L): the channels passed straight up
- ``query``   residual(L-1) -> head: what the busiest heads' queries read
- ``attend``  head -> residual(L): what each head wrote
- ``ffn_in``  residual(L) -> neuron: what switched the top neurons on
- ``ffn_out`` neuron -> residual(L): what those neurons wrote
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from .events import OpType, StepEvent
from .ops import as_added, rms_gain

if TYPE_CHECKING:
    from .stepper import ExecutionStepper


@dataclass(frozen=True)
class FlowEdges:
    """Edges of one stage; ``src``/``dst`` are channel, head or neuron ids."""

    stage: str
    layer: int
    src_kind: str        # "residual" | "head" | "ffn"
    src_layer: int
    dst_kind: str
    src: NDArray[np.int64]
    dst: NDArray[np.int64]
    weight: NDArray[np.float32]   # signed contribution


def _top(values: np.ndarray, k: int) -> np.ndarray:
    """Indices of the ``k`` largest magnitudes, strongest first."""
    mag = np.abs(values)
    k = min(k, mag.size)
    part = np.argpartition(-mag, k - 1)[:k]
    return part[np.argsort(-mag[part])]


class FlowTracer:
    """Attaches :class:`FlowEdges` to events; feed it every event in order."""

    def __init__(self, stepper: "ExecutionStepper", *, outputs: int = 6,
                 inputs: int = 3) -> None:
        self.stepper = stepper
        self.outputs = outputs
        self.inputs = inputs
        self._residual: np.ndarray | None = None   # stream entering the next op
        self._normed: np.ndarray | None = None     # last LAYERNORM output
        self._mixed: np.ndarray | None = None      # per-head attention output
        self._neurons: np.ndarray | None = None

    def trace(self, ev: StepEvent) -> StepEvent:
        """Set ``ev.flow`` where the operation completes a stage."""
        layer, op, values = ev.point.layer, ev.point.op, ev.values
        layers = self.stepper.model.layers
        if values is None or not 0 <= layer < len(layers):
            if op == OpType.EMBED_LOOKUP:
                self._residual = values
            return ev
        roles = layers[layer]
        edges: list[FlowEdges] = []
        if op == OpType.LAYERNORM:
            self._normed = values
            if ev.tensor == roles.attn_norm and layer > 0 and self._residual is not None:
                top = _top(self._residual, 2 * self.outputs)
                edges.append(FlowEdges("carry", layer, "residual", layer - 1, "residual",
                                       top, top, self._residual[top]))
        elif op == OpType.ATTN_VALUE_AGG:
            self._mixed = values
        elif op == OpType.ATTN_OUT_PROJ and self._mixed is not None:
            edges += self._attention(layer, roles, values)
        elif op == OpType.SEQUENCE_ADD and self._residual is not None:
            self._residual = self._residual + values
        elif op == OpType.RESIDUAL_ADD:
            self._residual = values
        elif op == OpType.ACTIVATION:
            # older recordings hold only the chosen experts' neurons
            self._neurons = values if len(values) == (roles.width or len(values)) else None
            if self._neurons is not None:
                edges += self._products("ffn_in", layer, "residual", "ffn",
                                        roles.gate or roles.up,
                                        _top(values, self.outputs), None, self._normed)
        elif op == OpType.FFN_DOWN:
            edges += self._products("ffn_out", layer, "ffn", "residual", roles.down,
                                    *self._added(roles.ffn_post_norm, values), self._neurons)
        ev.flow = tuple(edges)
        return ev

    def _added(self, norm: str | None, output: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The channels that a layer's output changes most, and the factor of
        each between that output and what is added to the stream."""
        factors = np.full(len(output), self.stepper.model.residual_scale, dtype=np.float32)
        if norm is not None:
            factors = (as_added(self.stepper.read, norm, factors)
                       * rms_gain(output, self.stepper.model.norm_eps))
        return _top(output * factors, self.outputs), factors

    def _products(self, stage: str, layer: int, src_kind: str, dst_kind: str,
                  tensor: str, outputs: np.ndarray,
                  factors: np.ndarray | None, inputs: np.ndarray | None) -> list[FlowEdges]:
        if inputs is None:
            return []
        src, dst, weight = [], [], []
        for out in outputs:
            terms = self.stepper.row(tensor, int(out), inputs if src_kind == "ffn" else None) * inputs
            if factors is not None:
                terms = terms * factors[out]
            for i in _top(terms, self.inputs):
                src.append(i)
                dst.append(out)
                weight.append(terms[i])
        return [_edges(stage, layer, src_kind, layer, dst_kind, src, dst, weight)]

    def _attention(self, layer: int, roles, output: np.ndarray) -> list[FlowEdges]:
        n_heads, head_dim = self._mixed.shape
        src, dst, weight = [], [], []
        busy = np.zeros(n_heads, dtype=np.float32)
        channels, factors = self._added(roles.attn_post_norm, output)
        for channel in channels:
            terms = self.stepper.row(roles.attn_o, int(channel)).reshape(n_heads, head_dim)
            per_head = (terms * self._mixed).sum(axis=1) * factors[channel]
            busy += np.abs(per_head)
            for head in _top(per_head, self.inputs):
                src.append(head)
                dst.append(channel)
                weight.append(per_head[head])
        found = [_edges("attend", layer, "head", layer, "residual", src, dst, weight)]

        if layer > 0 and self._normed is not None:
            src, dst, weight = [], [], []
            for head in _top(busy, self.inputs):
                rows = self.stepper.read(roles.query, (roles.query_rows(int(head)),))
                # a head reads each channel into head_dim outputs: use their norm
                strength = np.linalg.norm(rows, axis=0) * np.abs(self._normed)
                for channel in _top(strength, self.inputs):
                    src.append(channel)
                    dst.append(head)
                    weight.append(strength[channel])
            found.append(_edges("query", layer, "residual", layer - 1, "head",
                                src, dst, weight))
        return found


def _edges(stage, layer, src_kind, src_layer, dst_kind, src, dst, weight) -> FlowEdges:
    return FlowEdges(stage, layer, src_kind, src_layer, dst_kind,
                     np.asarray(src, dtype=np.int64), np.asarray(dst, dtype=np.int64),
                     np.asarray(weight, dtype=np.float32))
