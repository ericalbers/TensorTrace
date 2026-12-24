"""Off-screen rendering smoke tests (phase 6).

Skipped automatically when pyvista is not installed (the viz extra).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pv = pytest.importorskip("pyvista")

from tensortrace.exec import CharTokenizer, ExecutionStepper, ModelDesc, OpType
from tensortrace.gguf import GGUFFile
from tensortrace.scene import RowKind, SceneGraph, SceneRenderer

VOCAB = 64


@pytest.fixture()
def graph_and_stepper(llama_model_path: Path):
    with GGUFFile(llama_model_path) as gguf:
        desc = ModelDesc.from_gguf(gguf)
        graph = SceneGraph(desc, max_tokens=32)
        stepper = ExecutionStepper(gguf, CharTokenizer(VOCAB))
        yield graph, stepper


def test_offscreen_screenshot(graph_and_stepper, tmp_path: Path) -> None:
    graph, stepper = graph_and_stepper
    renderer = SceneRenderer(graph, off_screen=True, window_size=(480, 300))
    try:
        for ev in stepper.run("ab"):
            graph.on_event(ev)
        path = tmp_path / "frame.png"
        renderer.screenshot(path)
        assert path.exists() and path.stat().st_size > 500
    finally:
        renderer.close()


def test_in_place_mesh_updates(graph_and_stepper) -> None:
    graph, stepper = graph_and_stepper
    renderer = SceneRenderer(graph, off_screen=True, window_size=(320, 240))
    try:
        events = iter(stepper.run("a"))
        ev = next(events)
        graph.on_event(ev)               # embed
        renderer.update()
        mesh = renderer._meshes[(RowKind.RESIDUAL, 0)]
        before = np.array(mesh["radius"])   # spheres at their idle size

        for ev in events:                # run through the first layer's residual add
            graph.on_event(ev)
            if ev.point.op == OpType.RESIDUAL_ADD and ev.point.layer == 0:
                renderer.update()
                after = np.array(mesh["radius"])
                assert not np.array_equal(before, after)
                break
    finally:
        renderer.close()


def test_arcs_actor_rebuilds_only_when_dirty(graph_and_stepper) -> None:
    graph, stepper = graph_and_stepper
    renderer = SceneRenderer(graph, off_screen=True, window_size=(320, 240))
    try:
        events = list(stepper.run("ab"))
        for ev in events:
            graph.on_event(ev)
        renderer.update()
        actor_before = renderer._arcs_actor
        assert actor_before is not None          # arcs exist for 2 tokens

        # no new attention events -> update() must not rebuild the actor
        renderer.update()
        assert renderer._arcs_actor is actor_before
    finally:
        renderer.close()


@pytest.mark.parametrize("size", [(950, 500), (400, 900)])
def test_views_keep_their_subject_on_screen(graph_and_stepper, size) -> None:
    from tensortrace.scene import VIEWS

    graph, stepper = graph_and_stepper
    renderer = SceneRenderer(graph, off_screen=True, window_size=size)
    try:
        for ev in stepper.run("abc"):
            graph.on_event(ev)
        last = graph.model.n_layers - 1
        whole = np.vstack([graph.layer_corners(0), graph.layer_corners(last)])
        subject = {"layer": graph.layer_corners(1), "output": graph.layer_corners(last),
                   "tokens": graph.rows[(RowKind.TOKEN, -1)].centers[:3]}
        for name in VIEWS:
            renderer.view(name, layer=1)
            renderer.update()
            camera = renderer.plotter.renderer.GetActiveCamera()
            matrix = camera.GetCompositeProjectionTransformMatrix(size[0] / size[1], -1, 1)
            for point in subject.get(name, whole):
                x, y, _, w = matrix.MultiplyPoint([*map(float, point), 1.0])
                assert w > 0 and abs(x / w) <= 1 and abs(y / w) <= 1, (name, point)
        with pytest.raises(ValueError):
            renderer.view("nowhere")
    finally:
        renderer.close()


def test_layer_view_hides_other_layers(graph_and_stepper) -> None:
    graph, _ = graph_and_stepper
    renderer = SceneRenderer(graph, off_screen=True, window_size=(320, 240))
    try:
        def visible():
            return {key for key, actor in renderer._row_actors.items() if actor.GetVisibility()}

        everything = visible()
        renderer.view("layer", layer=1)
        assert visible() == {(RowKind.RESIDUAL, 0), (RowKind.RESIDUAL, 1),
                             (RowKind.HEAD, 1), (RowKind.FFN, 1)}
        renderer.view("overview")
        assert visible() == everything
    finally:
        renderer.close()
