"""PyVista rendering and camera management (phase 6).

One actor per sphere row; geometry updates happen **in place** — each step
writes new glyph points and RGBA into the existing meshes, so stepping never
rebuilds actors. The only rebuilt geometry is the attention-arc mesh, and only
when the scene graph marks it dirty (an attention event happened). Rendering
is conservative: unlit, flat colors favor correctness and clarity over
frame-rate tricks (spec section 6).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .scene_graph import RowKind, SceneGraph, SphereRow


class SceneRenderer:
    """Maps a :class:`SceneGraph` onto PyVista actors."""

    def __init__(
        self,
        graph: SceneGraph,
        *,
        off_screen: bool = True,
        window_size: tuple[int, int] = (1600, 1000),
        background: str = "black",
    ) -> None:
        try:
            import pyvista as pv
        except ImportError as exc:
            raise ImportError(
                "pyvista is required for rendering; install it with: "
                "pip install 'tensortrace[viz]'"
            ) from exc
        self.pv = pv
        self.graph = graph
        self.plotter = pv.Plotter(off_screen=off_screen, window_size=window_size)
        self.plotter.set_background(background)

        self._meshes: dict[tuple[RowKind, int], object] = {}
        self._actor_rows: dict[int, tuple[RowKind, int]] = {}
        for (kind, layer), row in graph.rows.items():
            self._add_row(kind, layer, row)

        self._arcs_actor = None
        self._column_mesh = pv.PolyData(np.zeros((2, 3), dtype=np.float32))
        self.plotter.add_mesh(self._column_mesh, color="white", opacity=0.2,
                              line_width=2, lighting=False)

        self._set_camera()

    # ------------------------------------------------------------- building

    def _add_row(self, kind: RowKind, layer: int, row: SphereRow) -> None:
        n_points = len(row.centers) * self.graph.template_size
        mesh = self.pv.PolyData(np.zeros((n_points, 3), dtype=np.float32))
        mesh.point_data["RGBA"] = np.zeros((n_points, 4), dtype=np.uint8)
        mesh.set_active_scalars("RGBA")
        actor = self.plotter.add_mesh(mesh, scalars="RGBA", rgba=True, lighting=False)
        self._meshes[(kind, layer)] = mesh
        self._actor_rows[id(actor)] = (kind, layer)

    def _set_camera(self) -> None:
        zmax = self.graph.model.n_layers * self.graph.layer_gap
        distance = max(8.0, 1.9 * zmax)
        self.plotter.camera.position = (0.0, -distance, 0.5 * zmax)
        self.plotter.camera.focal_point = (0.0, 0.0, 0.5 * zmax)
        self.plotter.camera.up = (0.0, 0.0, 1.0)
        self.plotter.camera.roll = 0.0
        self.plotter.reset_camera_clipping_range()

    # -------------------------------------------------------------- updates

    def update(self) -> None:
        """Push the scene graph's current state into the VTK actors (in place)."""
        for (kind, layer), row in self.graph.rows.items():
            mesh = self._meshes[(kind, layer)]
            mesh.points = self.graph.glyph_points(row)
            mesh.point_data["RGBA"][:] = self.graph.glyph_colors(row)

        if self.graph.arcs_dirty:
            self._rebuild_arcs()
            self.graph.arcs_dirty = False

        if self.graph.column_dirty:
            self._column_mesh.points = self.graph.column_points()
            self.graph.column_dirty = False

        self.plotter.render()

    def _rebuild_arcs(self) -> None:
        if self._arcs_actor is not None:
            self.plotter.remove_actor(self._arcs_actor)
            self._arcs_actor = None
        segments = self.graph.arc_polylines()
        if not segments:
            return
        per = len(segments[0][0])
        points = np.vstack([seg[0] for seg in segments])
        lines = np.column_stack([
            np.full(len(segments), 2, dtype=np.int64),
            np.arange(len(segments), dtype=np.int64) * per,
            np.arange(len(segments), dtype=np.int64) * per + (per - 1),
        ])  # (n_cells, 3) vtk/pyvista line-cell format
        rgba = np.zeros((len(segments), 4), dtype=np.uint8)
        for i, (_, alpha, color) in enumerate(segments):
            rgba[i, :3] = color
            rgba[i, 3] = int(round(alpha * 255))
        mesh = self.pv.PolyData(points, lines=lines)
        mesh.cell_data["RGBA"] = rgba
        mesh.set_active_scalars("RGBA", preference="cell")
        self._arcs_actor = self.plotter.add_mesh(
            mesh, scalars="RGBA", rgba=True, preference="cell",
            line_width=4, lighting=False)

    # -------------------------------------------------------------- output

    def screenshot(self, path: str | Path) -> None:
        self.update()
        self.plotter.screenshot(str(path))

    def show(self) -> None:
        """Open an interactive window (blocks until closed)."""
        self.plotter.off_screen = False
        self.update()
        self.plotter.show()

    def close(self) -> None:
        self.plotter.close()
