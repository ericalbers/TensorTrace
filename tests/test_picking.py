"""Click-to-inspect: a real VTK pick resolves to the sphere under the cursor."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("pyvista")

from tensortrace.exec import ModelDesc
from tensortrace.gguf import GGUFFile
from tensortrace.scene import RowKind, SceneGraph, SceneRenderer, SpherePicker


@pytest.mark.parametrize("sphere", [0, 5, 20])
def test_click_resolves_to_clicked_sphere(llama_model_path, sphere) -> None:
    with GGUFFile(llama_model_path) as gguf:
        graph = SceneGraph(ModelDesc.from_gguf(gguf), max_tokens=16)
    row = graph.rows[(RowKind.RESIDUAL, 1)]
    row.values[:] = np.arange(len(row.values))
    row.radii[:] = 0.05
    renderer = SceneRenderer(graph, off_screen=True, window_size=(640, 480))
    try:
        hits: list = []
        SpherePicker(renderer, on_pick=hits.append).enable()
        renderer.update()
        plotter = renderer.plotter
        # Look down at the sphere from between two layer planes, so it sits at
        # the window centre with no other row in front of it.
        center = row.centers[sphere].astype(float)
        plotter.camera.focal_point = center
        plotter.camera.position = center + [0.0, 0.0, 1.0]
        plotter.camera.up = (0.0, 1.0, 0.0)
        plotter.reset_camera_clipping_range()
        plotter.render()

        plotter.iren.picker.Pick(320, 240, 0, plotter.renderer)

        assert len(hits) == 1
        assert (hits[0].kind, hits[0].layer) == (RowKind.RESIDUAL, 1)
        assert hits[0].index == (int(row.source_indices[sphere]),)
        assert hits[0].value == sphere
    finally:
        renderer.close()
