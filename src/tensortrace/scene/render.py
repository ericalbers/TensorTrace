"""PyVista rendering and camera management (phase 6).

One actor per sphere row; geometry updates happen **in place** — each step
writes new glyph points and RGBA into the existing meshes, so stepping never
rebuilds actors. The only rebuilt geometry is the attention-arc mesh, and only
when the scene graph marks it dirty (an attention event happened). Rendering
is conservative: unlit, flat colors favor correctness and clarity over
frame-rate tricks (spec section 6).
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

from .scene_graph import RowKind, SceneGraph, SphereRow

#: Keys that move the camera (game-style fly controls).
_FLY_KEYS = ("w", "a", "s", "d", "e", "q")


def _is_qt_plotter(plotter) -> bool:
    """True for plotters that are Qt widgets (pyvistaqt.QtInteractor)."""
    try:
        from PySide6.QtWidgets import QWidget
    except ImportError:
        return False
    return isinstance(plotter, QWidget)


def _qt_key_name(key) -> str:
    """Map a Qt key code to the fly-control key name."""
    from PySide6.QtCore import Qt

    mapping = {
        Qt.Key.Key_W: "w",
        Qt.Key.Key_A: "a",
        Qt.Key.Key_S: "s",
        Qt.Key.Key_D: "d",
        Qt.Key.Key_E: "e",
        Qt.Key.Key_Q: "q",
        Qt.Key.Key_Minus: "minus",
        Qt.Key.Key_Plus: "plus",
        Qt.Key.Key_Equal: "plus",
    }
    name = mapping.get(key)
    if name is not None:
        return name
    if key in (Qt.Key.Key_Shift,):
        return "shift"
    return ""


try:
    from PySide6.QtCore import QObject as _QObject
except ImportError:  # pragma: no cover - Qt optional
    _QObject = None


class _QtKeyFilter(_QObject if _QObject is not None else object):
    """Application-level key filter for the fly controls.

    Installed on the QApplication and matched by widget ancestry, so it works
    whether the viewport or one of its children has focus. Fly keys are
    consumed: VTK and PyVista bind some of the same keys (wireframe, quit,
    line width). Parented to the viewport so it dies with it.
    """

    def __init__(self, owner, viewport) -> None:
        super().__init__(viewport)
        self.owner = owner
        self.viewport = viewport

    def eventFilter(self, obj, event):  # noqa: N802
        from PySide6.QtCore import QEvent, Qt
        from PySide6.QtWidgets import QWidget

        etype = event.type()
        if etype not in (QEvent.Type.KeyPress, QEvent.Type.KeyRelease,
                         QEvent.Type.FocusOut):
            return False
        # The application also delivers events to QWindow objects, which
        # isAncestorOf() rejects with a TypeError.
        if not isinstance(obj, QWidget):
            return False
        if obj is not self.viewport and not self.viewport.isAncestorOf(obj):
            return False
        if etype == QEvent.Type.FocusOut:
            self.owner.release_all()  # the key releases will go elsewhere
            return False
        if not _qt_key_name(event.key()):
            return False
        pressed = etype == QEvent.Type.KeyPress
        command = (Qt.KeyboardModifier.ControlModifier
                   | Qt.KeyboardModifier.AltModifier
                   | Qt.KeyboardModifier.MetaModifier)
        if pressed and event.modifiers() & command:
            return False  # leave Ctrl/Alt shortcuts alone
        # X11 auto-repeat sends release/press pairs while a key is held.
        if not event.isAutoRepeat():
            self.owner._qt_key(event, pressed=pressed)
        return True


def focus_qt_viewport(viewport) -> None:
    """Give the viewport keyboard focus so the fly keys reach it."""
    viewport.setFocus()


def fly_move(
    position: np.ndarray,
    focal_point: np.ndarray,
    up: np.ndarray,
    pressed: set[str],
    dt: float,
    speed: float,
) -> tuple[np.ndarray, np.ndarray]:
    """One first-person flight step.

    W/S move along the camera's look direction, A/D strafe along the view
    plane, E/Q move up/down along the world `up` axis (the layer stack).
    Returns the new `(position, focal_point)`; movement is scaled by
    ``speed * dt``. Pure NumPy — unit-testable without a display.
    """
    position = np.asarray(position, dtype=np.float64)
    focal_point = np.asarray(focal_point, dtype=np.float64)
    up = np.asarray(up, dtype=np.float64)

    forward = focal_point - position
    norm = np.linalg.norm(forward)
    if norm < 1e-9:
        return position.copy(), focal_point.copy()
    forward = forward / norm

    right = np.cross(forward, up)
    rnorm = np.linalg.norm(right)
    if rnorm < 1e-9:
        right = np.array([1.0, 0.0, 0.0])
    else:
        right = right / rnorm
    world_up = up / (np.linalg.norm(up) or 1.0)

    move = np.zeros(3)
    if "w" in pressed:
        move += forward
    if "s" in pressed:
        move -= forward
    if "d" in pressed:
        move += right
    if "a" in pressed:
        move -= right
    if "e" in pressed:
        move += world_up
    if "q" in pressed:
        move -= world_up

    if not np.any(move):
        return position.copy(), focal_point.copy()
    move = move / np.linalg.norm(move) * speed * dt
    return position + move, focal_point + move


class FlyControls:
    """Game-style WASD/EQ camera flight for an interactive plotter.

    - **W / S** — fly forward / back along the look direction
    - **A / D** — strafe left / right
    - **E / Q** — move up / down the layer stack (world z)
    - **Shift** — 3x speed while held
    - **-** / **+** (or **=**) — halve / double the fly speed
    - Mouse — left-drag to look around (PyVista's default trackball)

    Motion is applied by a 33 ms timer, so holding a key flies smoothly and
    frame-rate independently. In a Qt window, keys come from an application
    event filter and motion from a QTimer; in a plain PyVista window both
    come from VTK interactor events.
    """

    def __init__(self, renderer: "SceneRenderer", speed: float | None = None) -> None:
        self.renderer = renderer
        self.plotter = renderer.plotter
        zmax = renderer.graph.model.n_layers * renderer.graph.layer_gap
        self.speed = speed if speed is not None else max(1.0, 0.5 * zmax)
        self._max_speed = max(64.0, 8.0 * self.speed)
        self.pressed: set[str] = set()
        self._shift = False
        self._last = time.monotonic()
        self._wire()

    # -------------------------------------------------------------- wiring

    def _wire(self) -> None:
        self._qt_filter = None
        self._qt_timer = None
        if _is_qt_plotter(self.plotter):
            self._wire_qt()
            return
        for key in _FLY_KEYS:
            # With Shift held, VTK reports the upper-case key symbol.
            self._bind_key(key, lambda k=key: self.pressed.add(k))
            self._bind_key(key.upper(), lambda k=key: self.pressed.add(k))
        self._bind_key("Shift_L", self._on_shift_down)
        self._bind_key("Shift_R", self._on_shift_down)
        self._bind_key("minus", lambda: self._scale_speed(0.5))
        self._bind_key("plus", lambda: self._scale_speed(2.0))
        self._bind_key("equal", lambda: self._scale_speed(2.0))
        try:
            self.plotter.iren.add_observer("KeyReleaseEvent", self._on_release)
        except Exception:
            pass  # off-screen/headless interactors may not support observers
        # PyVista compares the step count with max_steps, so None would raise.
        self.plotter.add_timer_event(sys.maxsize, 33, lambda step: self._tick())

    def _bind_key(self, key: str, callback) -> None:
        """Bind a key in a plain PyVista window, replacing built-in actions."""
        iren = self.plotter.iren

        def handler() -> None:
            callback()
            # VTK's own shortcuts (e = exit, w = wireframe) run on the
            # CharEvent that follows; blanking the key code disables them.
            iren.interactor.SetKeyCode("\0")

        iren.clear_events_for_key(key)  # e.g. PyVista's q = close window
        self.plotter.add_key_event(key, handler)

    def _wire_qt(self) -> None:
        from PySide6.QtCore import Qt, QTimer
        from PySide6.QtWidgets import QApplication

        self._qt_filter = _QtKeyFilter(self, self.plotter)
        QApplication.instance().installEventFilter(self._qt_filter)
        self.plotter.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self._qt_timer = QTimer(self.plotter)
        self._qt_timer.timeout.connect(self._tick)
        self._qt_timer.start(33)

    def close(self) -> None:
        """Detach from Qt (a no-op for plain PyVista windows)."""
        self.release_all()
        if self._qt_timer is not None:
            self._qt_timer.stop()
            self._qt_timer = None
        if self._qt_filter is not None:
            from PySide6.QtWidgets import QApplication

            app = QApplication.instance()
            if app is not None:
                app.removeEventFilter(self._qt_filter)
            self._qt_filter = None

    def release_all(self) -> None:
        """Forget every held key (focus loss, shutdown)."""
        self.pressed.clear()
        self._shift = False

    def _qt_key(self, event, pressed: bool) -> None:
        from PySide6.QtCore import Qt

        name = _qt_key_name(event.key())
        if name in _FLY_KEYS:
            self.pressed.add(name) if pressed else self.pressed.discard(name)
        elif name == "shift":
            self._shift = pressed
        elif name in ("minus", "plus"):
            if pressed:
                self._scale_speed(0.5 if name == "minus" else 2.0)

    def _on_shift_down(self) -> None:
        self._shift = True

    def _scale_speed(self, factor: float) -> None:
        self.speed = min(self._max_speed, max(0.05, self.speed * factor))

    def _on_release(self, obj, event) -> None:
        sym = getattr(obj, "GetKeySym", lambda: "")()
        if not sym:
            return
        key = sym.lower()
        if key in _FLY_KEYS:
            self.pressed.discard(key)
        if key in ("shift_l", "shift_r"):
            self._shift = False

    def _tick(self) -> None:
        now = time.monotonic()
        dt = min(now - self._last, 0.1)
        self._last = now
        if not self.pressed:
            return
        speed = self.speed * (3.0 if self._shift else 1.0)
        cam = self.plotter.camera
        position, focal = fly_move(
            np.asarray(cam.position), np.asarray(cam.focal_point),
            np.asarray(cam.up), self.pressed, dt, speed)
        if np.array_equal(position, np.asarray(cam.position)):
            return
        cam.position = position
        cam.focal_point = focal
        self.plotter.reset_camera_clipping_range()
        self.plotter.render()

    # -------------------------------------------------------------- helpers

    def step(self, dt: float) -> tuple[np.ndarray, np.ndarray] | None:
        """One manual movement step (used by tests/headless callers)."""
        speed = self.speed * (3.0 if self._shift else 1.0)
        cam = self.plotter.camera
        position, focal = fly_move(
            np.asarray(cam.position), np.asarray(cam.focal_point),
            np.asarray(cam.up), self.pressed, dt, speed)
        if np.array_equal(position, np.asarray(cam.position)):
            return None
        cam.position = position
        cam.focal_point = focal
        return position, focal


class SceneRenderer:
    """Maps a :class:`SceneGraph` onto PyVista actors."""

    def __init__(
        self,
        graph: SceneGraph,
        *,
        plotter: object | None = None,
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
        if plotter is not None:
            self.plotter = plotter  # e.g. pyvistaqt.QtInteractor for the shell
        else:
            self.plotter = pv.Plotter(off_screen=off_screen, window_size=window_size)
        self.plotter.set_background(background)

        self._meshes: dict[tuple[RowKind, int], object] = {}
        self._actor_rows: dict[int, tuple[RowKind, int]] = {}
        # Keeps the Python actor wrappers alive: _actor_rows is keyed by id(),
        # and VTK hands the picker a new wrapper once the old one is collected.
        self._row_actors: list[object] = []
        for (kind, layer), row in graph.rows.items():
            self._add_row(kind, layer, row)

        self._arcs_actor = None
        self._column_mesh = pv.PolyData(np.zeros((2, 3), dtype=np.float32))
        self.plotter.add_mesh(self._column_mesh, color="white", opacity=0.2,
                              line_width=2, lighting=False, pickable=False)
        self._ghost_meshes: dict[tuple[RowKind, int], object] = {}
        self._tint_meshes: dict[int, object] = {}
        self.hud = None
        self.fly_controls: FlyControls | None = None

        self._set_camera()

    # ------------------------------------------------------------- building

    def _add_row(self, kind: RowKind, layer: int, row: SphereRow) -> None:
        n_points = len(row.centers) * self.graph.template_size
        mesh = self.pv.PolyData(np.zeros((n_points, 3), dtype=np.float32))
        mesh.point_data["RGBA"] = np.zeros((n_points, 4), dtype=np.uint8)
        mesh.set_active_scalars("RGBA")
        actor = self.plotter.add_mesh(mesh, scalars="RGBA", rgba=True, lighting=False)
        self._meshes[(kind, layer)] = mesh
        self._row_actors.append(actor)
        self._actor_rows[id(actor)] = (kind, layer)

    def _ensure_ghost_mesh(self, key: tuple[RowKind, int], n_points: int) -> object:
        mesh = self._ghost_meshes.get(key)
        if mesh is None:
            mesh = self.pv.PolyData(np.zeros((n_points, 3), dtype=np.float32))
            mesh.point_data["RGBA"] = np.zeros((n_points, 4), dtype=np.uint8)
            mesh.set_active_scalars("RGBA")
            self.plotter.add_mesh(mesh, scalars="RGBA", rgba=True,
                                  lighting=False, opacity=0.55,
                                  pickable=False)
            self._ghost_meshes[key] = mesh
        return mesh

    def _sync_tint_planes(self) -> None:
        want = self.graph.tinted_layers
        have = set(self._tint_meshes)
        for layer in have - want:
            self.plotter.remove_actor(self._tint_meshes.pop(layer))
        if want - have:
            zmax = self.graph.model.n_layers * self.graph.layer_gap
            span = max(1.0, len(self.graph.rows[(RowKind.RESIDUAL, 0)].centers)
                       * self.graph.sphere_spacing) * 0.6
            for layer in want - have:
                z = layer * self.graph.layer_gap
                plane = self.pv.Plane(center=(0.0, 0.0, z), direction=(0, 0, 1),
                                      i_size=span, j_size=span)
                actor = self.plotter.add_mesh(plane, color="#3a8bdc",
                                              opacity=0.07, lighting=False,
                                              pickable=False)
                self._tint_meshes[layer] = actor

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

            ghost_radii = self.graph.ghost_radii(row)
            key = (kind, layer)
            if ghost_radii.any() or key in self._ghost_meshes:
                n_points = len(row.centers) * self.graph.template_size
                ghost = self._ensure_ghost_mesh(key, n_points)
                ghost.points = (row.centers[:, None, :]
                                + ghost_radii[:, None, None]
                                * self.graph.unit_sphere[None, :, :]).reshape(-1, 3)
                alpha = np.where(
                    np.repeat(ghost_radii > 0, self.graph.template_size),
                    120, 0).astype(np.uint8)
                ghost.point_data["RGBA"][:] = np.column_stack([
                    np.full(n_points, 235, dtype=np.uint8),
                    np.full(n_points, 235, dtype=np.uint8),
                    np.full(n_points, 235, dtype=np.uint8),
                    alpha,
                ])

        self._sync_tint_planes()

        if self.graph.arcs_dirty:
            self._rebuild_arcs()
            self.graph.arcs_dirty = False

        if self.graph.column_dirty:
            self._column_mesh.points = self.graph.column_points()
            self.graph.column_dirty = False

        if self.hud is not None:
            self.hud.refresh()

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
            line_width=4, lighting=False, pickable=False)

    # -------------------------------------------------------------- output

    def screenshot(self, path: str | Path) -> None:
        self.update()
        self.plotter.screenshot(str(path))

    def show(self) -> None:
        """Open an interactive window (blocks until closed)."""
        self.plotter.off_screen = False
        self.update()
        self.plotter.show()

    def enable_fly_controls(self, speed: float | None = None) -> "FlyControls":
        """Enable game-style WASD/EQ camera flight (see :class:`FlyControls`)."""
        self.fly_controls = FlyControls(self, speed=speed)
        if self.hud is None:  # the HUD already shows the controls hint
            self.plotter.add_text(
                "W A S D move · E up / Q down · Shift fast · - / + speed · "
                "left-drag to look around",
                position="lower_left", font_size=10, color="lightgray")
        return self.fly_controls

    def enable_hud(self, gguf=None) -> "Hud":
        """Attach the heads-up display (state, stats, selection panels)."""
        from .hud import Hud

        self.hud = Hud(self, gguf=gguf)
        self.update()
        return self.hud

    def close(self) -> None:
        if self.fly_controls is not None:
            self.fly_controls.close()
        self.plotter.close()
