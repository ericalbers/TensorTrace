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
        before = mesh.points.copy()      # sphere glyphs at their initial radii

        for ev in events:                # run through the first layer's residual add
            graph.on_event(ev)
            if ev.point.op == OpType.RESIDUAL_ADD and ev.point.layer == 0:
                renderer.update()
                after = mesh.points.copy()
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
