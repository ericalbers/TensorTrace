"""Flow tracing: edges are real terms of the computation."""

from __future__ import annotations

import numpy as np

from tensortrace.exec import CharTokenizer, ExecutionStepper, FlowTracer, OpType
from tensortrace.gguf import GGUFFile
from tensortrace.scene import RowKind, SceneGraph

VOCAB = 64


def _trace(path, prompt="abc"):
    gguf = GGUFFile(path)
    stepper = ExecutionStepper(gguf, CharTokenizer(VOCAB))
    tracer = FlowTracer(stepper)
    return gguf, stepper, [tracer.trace(ev) for ev in stepper.run(prompt)]


def _last(events, layer, op, tensor=None):
    return [ev for ev in events if ev.point.layer == layer and ev.point.op == op
            and (tensor is None or ev.tensor == tensor)][-1]


def _stages(events):
    return {edges.stage: edges for ev in events for edges in ev.flow if edges.layer == 1}


def test_edges_equal_weight_times_input(llama_model_path) -> None:
    gguf, stepper, events = _trace(llama_model_path)
    roles = stepper.model.layers[1]
    stages = _stages(events)
    assert set(stages) == {"carry", "query", "attend", "ffn_in", "ffn_out"}

    def weights(name):
        return gguf.tensor(name).dequantize()

    normed = _last(events, 1, OpType.LAYERNORM, roles.ffn_norm).values
    e = stages["ffn_in"]
    np.testing.assert_allclose(e.weight, weights(roles.ffn_gate)[e.dst, e.src] * normed[e.src],
                               rtol=1e-6)
    neurons = _last(events, 1, OpType.ACTIVATION).values
    e = stages["ffn_out"]
    np.testing.assert_allclose(e.weight, weights(roles.ffn_down)[e.dst, e.src] * neurons[e.src],
                               rtol=1e-6)
    # the top output channel is traced to its three largest terms
    out = _last(events, 1, OpType.FFN_DOWN).values
    channel = int(np.argmax(np.abs(out)))
    terms = weights(roles.ffn_down)[channel] * neurons
    np.testing.assert_array_equal(e.src[e.dst == channel], np.argsort(-np.abs(terms))[:3])

    mixed = _last(events, 1, OpType.ATTN_VALUE_AGG).values
    e = stages["attend"]
    per_head = np.einsum("chd,hd->ch",
                         weights(roles.attn_o).reshape(-1, *mixed.shape), mixed)
    np.testing.assert_allclose(e.weight, per_head[e.dst, e.src], rtol=1e-4, atol=1e-6)

    below = _last(events, 0, OpType.RESIDUAL_ADD, stepper.model.layers[0].ffn_norm).values
    e = stages["carry"]
    np.testing.assert_array_equal(e.src, e.dst)
    np.testing.assert_array_equal(e.weight, below[e.src])
    gguf.close()


def test_tracing_does_not_change_results(llama_model_path) -> None:
    gguf, _, traced = _trace(llama_model_path)
    plain = list(ExecutionStepper(gguf, CharTokenizer(VOCAB)).run("abc"))
    assert len(plain) == len(traced)
    np.testing.assert_array_equal(plain[-1].values, traced[-1].values)
    gguf.close()


def test_moe_layers_trace_attention_only(qwen2_moe_model_path) -> None:
    gguf, stepper, events = _trace(qwen2_moe_model_path, "a")
    stages = {edges.stage for ev in events for edges in ev.flow}
    assert "attend" in stages and not stages & {"ffn_in", "ffn_out"}
    gguf.close()


def test_scene_lines_end_on_spheres_showing_those_channels(llama_model_path) -> None:
    gguf, stepper, events = _trace(llama_model_path)
    graph = SceneGraph(stepper.model, max_per_row=16, max_tokens=8)
    for ev in events:
        graph.on_event(ev)
    points, rgba = graph.flow_segments()
    assert len(points) == 2 * len(rgba) > 0
    only, _ = graph.flow_segments(layer=1)
    assert 0 < len(only) < len(points)

    edges = graph.flows[(1, "ffn_out")]
    strongest = int(edges.src[np.argmax(np.abs(edges.weight))])
    row = graph.rows[(RowKind.FFN, 1)]
    hit = graph.lookup(RowKind.FFN, 1, graph.sphere_of(row, strongest))
    neurons = _last(events, 1, OpType.ACTIVATION).values
    assert hit.index == (strongest,) and hit.value == neurons[strongest]

    # the lines stay up when the next token begins, until it computes a layer
    graph.on_event(events[0])
    assert graph.flows and graph.highlights()
    graph.on_event(events[1])
    assert (1, "ffn_out") not in graph.flows
    gguf.close()


def test_highlights_find_a_planted_spike(llama_model_path) -> None:
    gguf, stepper, events = _trace(llama_model_path)
    graph = SceneGraph(stepper.model, max_tokens=8)
    for ev in events:
        if ev.point.op == OpType.ACTIVATION and ev.point.layer == 1:
            ev.values = ev.values.copy()
            ev.values[7] = -1000.0
        graph.on_event(ev)
    titles = [h.title for h in graph.highlights()]
    assert any("Layer 1, neuron 7: fires at -1000.0" in t for t in titles)
    assert any("token 3 back to token 2" in t for t in titles)  # skips the first token
    gguf.close()
