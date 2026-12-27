"""Object tracing: links are real terms, and the focus view centers on them."""

from __future__ import annotations

import numpy as np
import pytest

from tensortrace.exec import (
    CharTokenizer, ExecutionStepper, PassRecorder, trace_object,
)
from tensortrace.gguf import GGUFFile
from tensortrace.scene import RowKind, SceneGraph

VOCAB = 64


@pytest.fixture()
def ran(llama_model_path):
    with GGUFFile(llama_model_path) as gguf:
        stepper = ExecutionStepper(gguf, CharTokenizer(VOCAB))
        record = PassRecorder(stepper.model)
        graph = SceneGraph(stepper.model, max_per_row=16, max_tokens=8)
        for ev in stepper.run("abc"):
            record.on_event(ev)
            graph.on_event(ev)
        yield stepper, record, graph


def _amounts(links, kind, how="adds"):
    return {link.index: link.amount for link in links
            if link.kind == kind and link.how == how}


def test_channel_inputs_add_up_to_its_value(ran) -> None:
    stepper, record, _ = ran
    # with every link kept, the terms must reproduce the stream exactly
    trace = trace_object(stepper, record, "residual", 1, 5, k=10_000, floor=0.0)
    total = sum(link.amount for link in trace.inputs)
    assert total == pytest.approx(float(record.layers[1].after[5]), rel=1e-4, abs=1e-5)
    assert not trace.outputs or all(link.kind == "ffn" for link in trace.outputs)


def test_neuron_links_match_the_matrices(ran) -> None:
    stepper, record, _ = ran
    run, roles = record.layers[1], stepper.model.layers[1]
    trace = trace_object(stepper, record, "ffn", 1, 7)
    gate = stepper.read(roles.ffn_gate)[7] * run.ffn_in
    down = stepper.read(roles.ffn_down)[:, 7] * run.neurons[7]
    for links, terms in ((trace.inputs, gate), (trace.outputs, down)):
        assert [link.index for link in links] == np.argsort(-np.abs(terms))[:6].tolist()
        np.testing.assert_allclose([link.amount for link in links],
                                   [terms[link.index] for link in links], rtol=1e-6)


def test_head_links_match_the_matrices(ran) -> None:
    stepper, record, _ = ran
    run, roles, size = record.layers[1], stepper.model.layers[1], stepper.model.head_dim
    trace = trace_object(stepper, record, "head", 1, 2, k=3)
    written = stepper.read(roles.attn_o)[:, 2 * size:3 * size] @ run.mixed[2]
    for channel, amount in _amounts(trace.outputs, "residual").items():
        assert amount == pytest.approx(float(written[channel]), rel=1e-4)
    for token, share in _amounts(trace.inputs, "token", "attends").items():
        assert share == pytest.approx(float(run.attention[2, token]))
    assert len(_amounts(trace.inputs, "residual", "reads")) == 3


def test_unfinished_layers_are_not_mixed_with_the_previous_token(ran) -> None:
    stepper, record, _ = ran
    for ev in ExecutionStepper(stepper.gguf, stepper.tokenizer).run("xyz"):
        record.on_event(ev)
        if (ev.point.token_pos, ev.point.layer) == (2, 1):
            break   # layer 1 has only normalized its input for token 3
    assert not trace_object(stepper, record, "ffn", 1, 7).measured
    below = trace_object(stepper, record, "residual", 0, 5)
    assert below.measured and _amounts(below.outputs, "head", "reads")


def test_moe_layers_trace_their_neurons(qwen2_moe_model_path) -> None:
    with GGUFFile(qwen2_moe_model_path) as gguf:
        stepper = ExecutionStepper(gguf, CharTokenizer(VOCAB))
        record = PassRecorder(stepper.model)
        for ev in stepper.run("a"):
            record.on_event(ev)
        ran = int(np.argmax(np.abs(record.layers[0].neurons)))
        assert trace_object(stepper, record, "ffn", 0, ran).outputs
        assert _amounts(trace_object(stepper, record, "residual", 0, 3).inputs, "ffn")
        assert trace_object(stepper, PassRecorder(stepper.model), "residual", 0, 3).outputs


def test_focus_shows_the_linked_channels(ran) -> None:
    stepper, record, graph = ran
    trace = trace_object(stepper, record, "ffn", 1, 7)
    graph.select(RowKind.FFN, 1, 7)
    graph.set_focus(trace)
    hit = graph.hit_of(RowKind.FFN, 1, 7)      # 16 spheres stand for all neurons
    assert hit.index == (7,) and hit.value == record.layers[1].neurons[7]
    strongest = trace.outputs[0].index
    assert graph.hit_of(RowKind.RESIDUAL, 1, strongest).index == (strongest,)
    points, rgba = graph.focus_segments()
    assert len(rgba) == len(trace.inputs) + len(trace.outputs)
    center = graph.position_of("ffn", 1, 7)
    np.testing.assert_array_equal(points[1::2], np.tile(center, (len(rgba), 1)))


def test_every_neuron_can_be_asked_for_though_spheres_are_fewer(ran) -> None:
    _, record, graph = ran
    row, neurons = graph.rows[(RowKind.FFN, 1)], record.layers[1].neurons
    assert len(row.centers) < len(neurons)
    graph.deselect()
    shown = set(row.source_indices.tolist())
    for index in range(len(neurons)):
        hit = graph.hit_of(RowKind.FFN, 1, index)
        assert hit.index == (index,) and hit.value == neurons[index]
        assert hit.point_id == graph.sphere_of(row, index)
    assert set(row.source_indices.tolist()) == shown        # asking changes nothing
    hidden = next(i for i in range(len(neurons)) if i not in shown)
    graph.select(RowKind.FFN, 1, hidden)
    assert graph.lookup(RowKind.FFN, 1, graph.sphere_of(row, hidden)).index == (hidden,)


@pytest.mark.parametrize("kind, name, index", [
    (RowKind.FFN, "ffn", 7), (RowKind.HEAD, "head", 0), (RowKind.RESIDUAL, "residual", 3)])
def test_focus_centers_the_object_with_every_link_in_view(ran, kind, name, index) -> None:
    pytest.importorskip("pyvista")
    from tensortrace.scene import SceneRenderer
    stepper, record, graph = ran
    renderer = SceneRenderer(graph, off_screen=True, window_size=(800, 500))
    try:
        graph.select(kind, 1, index)
        trace = trace_object(stepper, record, name, 1, index)
        renderer.focus(graph.hit_of(kind, 1, index), trace)
        renderer.update()
        cam = renderer.plotter.camera
        position, focal = np.array(cam.position), np.array(cam.focal_point)
        center = graph.position_of(name, 1, index)
        np.testing.assert_allclose(focal, center, atol=1e-5)

        forward = (focal - position) / np.linalg.norm(focal - position)
        right = np.cross(forward, cam.up)
        right /= np.linalg.norm(right)
        up = np.cross(right, forward)
        offsets = graph.focus_segments()[0] - position
        depth = offsets @ forward
        tan = np.tan(np.radians(cam.view_angle) / 2)
        assert (depth > 0).all()
        assert (np.abs(offsets @ up) < depth * tan).all()
        assert (np.abs(offsets @ right) < depth * tan * 1.6).all()

        renderer.view("overview")   # any view leaves the focus
        assert graph.focus is None and graph.focus_lit == {}
        assert all(actor.GetVisibility() for actor in renderer._row_actors.values())
    finally:
        renderer.close()


def test_glide_reaches_the_target_and_yields_to_the_pilot(ran) -> None:
    pytest.importorskip("pyvista")
    from tensortrace.scene import SceneRenderer
    renderer = SceneRenderer(ran[2], off_screen=True, window_size=(320, 240))
    try:
        fly = renderer.enable_fly_controls()
        start = fly.camera_pose()
        renderer.view("side")
        end = fly.camera_pose()
        fly.glide_from(start, seconds=10.0)
        np.testing.assert_allclose(fly.camera_pose(), start)
        fly._advance_glide(fly._glide[0] + 5.0)
        np.testing.assert_allclose(fly.camera_pose(), (start + end) / 2)
        fly._advance_glide(fly._glide[0] + 10.0)
        np.testing.assert_allclose(fly.camera_pose(), end)
        assert fly._glide is None

        fly.glide_from(start, seconds=10.0)
        fly.pressed.add("w")
        fly._tick()
        assert fly._glide is None
    finally:
        renderer.close()
