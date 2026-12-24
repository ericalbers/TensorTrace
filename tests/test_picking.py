"""Mouse input through real VTK events: clicks select, drags only orbit."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("pyvista")

from tensortrace.exec import ModelDesc
from tensortrace.gguf import GGUFFile
from tensortrace.scene import Arc, RowKind, SceneGraph, SceneRenderer, SpherePicker

SIZE = (640, 480)
KEY = (RowKind.RESIDUAL, 1)


@pytest.fixture()
def scene(llama_model_path):
    with GGUFFile(llama_model_path) as gguf:
        graph = SceneGraph(ModelDesc.from_gguf(gguf), max_tokens=16)
    row = graph.rows[KEY]
    row.values[:] = np.arange(len(row.values))
    renderer = SceneRenderer(graph, off_screen=True, window_size=SIZE)
    hits: list = []
    SpherePicker(renderer, on_pick=hits.append).enable()
    renderer.update()
    yield graph, renderer, hits
    renderer.close()


def _look_at(renderer, center, distance=0.8) -> None:
    """From between two layer planes, so no other row is in front."""
    cam = renderer.plotter.camera
    cam.focal_point = center
    cam.position = center + np.array([0.0, 0.0, distance])
    cam.up = (0.0, 1.0, 0.0)
    renderer.plotter.reset_camera_clipping_range()
    renderer.plotter.render()


def _on_screen(renderer, point) -> np.ndarray:
    """VTK's own projection, to check ours against."""
    vtk_renderer = renderer.plotter.renderer
    vtk_renderer.SetWorldPoint(*np.asarray(point, dtype=float), 1.0)
    vtk_renderer.WorldToDisplay()
    return np.array(vtk_renderer.GetDisplayPoint()[:2])


def _mouse(renderer, *path) -> None:
    iren = renderer.plotter.iren.interactor
    for i, (x, y) in enumerate(path):
        iren.SetEventInformation(int(round(x)), int(round(y)), 0, 0, "\0", 0, None)
        iren.InvokeEvent("LeftButtonPressEvent" if i == 0 else "MouseMoveEvent")
    iren.InvokeEvent("LeftButtonReleaseEvent")


def _pose(renderer) -> np.ndarray:
    cam = renderer.plotter.camera
    return np.array([cam.position, cam.focal_point, cam.up])


@pytest.mark.parametrize("sphere", [0, 5, 20])
def test_click_selects_the_sphere_under_it(scene, sphere) -> None:
    graph, renderer, hits = scene
    row = graph.rows[KEY]
    # off the window centre: checks the projection too
    _look_at(renderer, row.centers[sphere] + [0.1, 0.03, 0.0])
    before = _pose(renderer)
    _mouse(renderer, _on_screen(renderer, row.centers[sphere]))
    assert [(h.kind, h.layer, h.index, h.value) for h in hits] == [
        (*KEY, (int(row.source_indices[sphere]),), sphere)]
    np.testing.assert_array_equal(_pose(renderer), before)


def test_click_beside_a_sphere_selects_nothing(scene) -> None:
    graph, renderer, hits = scene
    center = graph.rows[KEY].centers[5].astype(float)
    _look_at(renderer, center)
    at = _on_screen(renderer, center)
    radius = np.abs(_on_screen(renderer, center + [graph.rows[KEY].radii[5], 0, 0]) - at)[0]
    _mouse(renderer, at + [radius - 2, 0])
    _mouse(renderer, at + [radius + 6, 0])
    assert hits[0].point_id == 5 and hits[1] is None


def test_hidden_spheres_cannot_be_clicked(scene) -> None:
    graph, renderer, hits = scene
    _look_at(renderer, graph.rows[KEY].centers[5].astype(float))
    renderer._row_actors[KEY].SetVisibility(False)
    _mouse(renderer, (320, 240))
    assert hits[0] is None or (hits[0].kind, hits[0].layer) != KEY


def test_drag_from_a_sphere_orbits_the_selection_without_picking(scene) -> None:
    graph, renderer, hits = scene
    graph.select(*KEY, 20)
    pivot = graph.rows[KEY].centers[20].astype(float)
    renderer.view("overview")
    before, at = _pose(renderer), _on_screen(renderer, pivot)
    _mouse(renderer, at, at + [30, 10], at + [90, 40])
    after = _pose(renderer)
    assert hits == [] and graph.selected == (*KEY, 20)
    assert np.linalg.norm(after[0] - before[0]) > 1.0
    # it turned around the selection, which kept its place on screen
    np.testing.assert_allclose(np.linalg.norm(after[:2] - pivot, axis=1),
                               np.linalg.norm(before[:2] - pivot, axis=1))
    np.testing.assert_allclose(_on_screen(renderer, pivot), at, atol=0.01)
    np.testing.assert_array_equal(after[2], before[2])   # and stayed level


def test_scene_follows_the_mouse(scene) -> None:
    _, renderer, _ = scene
    renderer.view("front")
    pivot = renderer.pivot()
    toward_camera = _pose(renderer)[0] - pivot
    near = pivot + 0.1 * toward_camera   # a point on the camera's side
    start = _on_screen(renderer, near)
    _mouse(renderer, (300, 200), (340, 200))
    assert _on_screen(renderer, near)[0] > start[0] + 1
    start = _on_screen(renderer, near)
    _mouse(renderer, (300, 200), (300, 240))
    assert _on_screen(renderer, near)[1] > start[1] + 1


def test_pivot_without_a_selection(scene) -> None:
    graph, renderer, _ = scene
    renderer.view("overview")
    middle = (graph.model.n_layers - 1) / 2 * graph.layer_gap
    assert renderer.pivot()[2] == pytest.approx(middle)
    renderer.view("layer", 1)
    assert renderer.pivot()[2] == pytest.approx(graph.layer_gap)


def test_orbit_never_flips_over_the_top(scene) -> None:
    _, renderer, _ = scene
    renderer.view("front")
    for _ in range(20):
        renderer.orbit(0.0, -30.0)
    position, focal, up = _pose(renderer)
    forward = (focal - position) / np.linalg.norm(focal - position)
    assert forward @ up == pytest.approx(-np.sin(np.radians(89)), abs=1e-6)


def test_click_on_an_arc(scene) -> None:
    graph, renderer, hits = scene
    arcs = [Arc(0, 0, 6, 0.9, 0), Arc(0, 0, 6, 0.4, 1)]
    graph.arcs, graph.arcs_dirty = list(arcs), True
    renderer.update()
    for arc in arcs:
        line = graph.arc_points(arc)
        # from behind the stack, where nothing stands in front of the arcs
        renderer.frame(line, (0.0, -1.0, -0.3), margin=1.6)
        renderer.update()
        x, y = _on_screen(renderer, line[12])
        _mouse(renderer, (x, y + 2))
        assert hits.pop() is arc
        _mouse(renderer, (x, y + 60))
        assert hits.pop() is None
    graph.select_arc(arcs[1])
    renderer.update()
    np.testing.assert_allclose(renderer.pivot(), graph.arc_points(arcs[1])[12], atol=1e-6)
    graph.show_arcs, graph.arcs_dirty = False, True
    renderer.update()
    _mouse(renderer, (x, y))
    assert hits.pop() is None         # hidden arcs cannot be clicked
