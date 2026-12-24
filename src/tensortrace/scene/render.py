"""PyVista rendering and camera management (phase 6).

One actor per sphere row, one mesh point per sphere: the GPU draws each point
as a shaded ball of the right radius. Updates happen **in place** — each step
writes new radii and RGBA into the existing meshes, so stepping never rebuilds
the rows. Only the attention arcs and flow lines are rebuilt, and only when
the scene graph marks them dirty.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from tensortrace.exec.trace import ATTENDS

from .picking import MouseControls, orbit
from .scene_graph import RowKind, SceneGraph, SphereRow, head_color

if TYPE_CHECKING:
    from .hud import Hud

#: Ball shading for sphere sprites: discard outside the disc, darken the rim.
_BALL_SHADER = """//VTK::Color::Impl
float dist = dot(offsetVCVSOutput.xy, offsetVCVSOutput.xy);
if (dist > 1.0) { discard; }
float shade = 0.35 + 0.65 * (1.0 - dist);
ambientColor *= shade;
diffuseColor *= shade;
"""

#: The selection ring: only the outer edge of the disc.
_RING_SHADER = """//VTK::Color::Impl
float dist = dot(offsetVCVSOutput.xy, offsetVCVSOutput.xy);
if (dist > 1.0 || dist < 0.74) { discard; }
"""

#: Camera presets offered by :meth:`SceneRenderer.view`.
VIEWS = ("overview", "front", "side", "layer", "tokens", "output")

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
    - Mouse — left-drag to orbit (see :class:`~.picking.MouseControls`)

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
        self._glide: tuple | None = None   # start time, seconds, start pose, end pose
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

    # -------------------------------------------------------------- gliding

    def camera_pose(self) -> np.ndarray:
        """Position, focal point and up vector, one per row."""
        cam = self.plotter.camera
        return np.array([cam.position, cam.focal_point, cam.up], dtype=np.float64)

    def _pose_camera(self, pose: np.ndarray) -> None:
        cam = self.plotter.camera
        cam.position, cam.focal_point, cam.up = pose
        self.plotter.reset_camera_clipping_range()

    def glide_from(self, start: np.ndarray, seconds: float = 0.45) -> None:
        """Move smoothly from ``start`` to where the camera is now."""
        end = self.camera_pose()
        self._pose_camera(start)
        self._glide = (time.monotonic(), seconds, start, end)
        self._glide_pose = self.camera_pose()

    def stop_glide(self) -> None:
        self._glide = None

    def _advance_glide(self, now: float) -> None:
        if not np.allclose(self.camera_pose(), self._glide_pose):
            self._glide = None   # the mouse moved the camera
            return
        began, seconds, start, end = self._glide
        t = min(1.0, (now - began) / seconds)
        t = t * t * (3 - 2 * t)
        self._pose_camera(start + (end - start) * t)
        self._glide_pose = self.camera_pose()
        if t >= 1.0:
            self._glide = None
        self.plotter.render()

    def _tick(self) -> None:
        now = time.monotonic()
        dt = min(now - self._last, 0.1)
        self._last = now
        if self.pressed:
            self._glide = None   # the pilot takes over
        elif self._glide is not None:
            self._advance_glide(now)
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
        self.paused = False      # while the scene is hidden, updates do nothing

        self._meshes: dict[tuple[RowKind, int], object] = {}
        self._row_actors: dict[tuple[RowKind, int], object] = {}
        self._shown_layer: int | None = None   # None shows the whole model
        self.show_flow = True
        self._hide_flow = False                # while a token is centered
        self._chain_whole = True               # the chain needs the whole stack
        for (kind, layer), row in graph.rows.items():
            self._add_row(kind, layer, row)

        self._arc_actors: list = []
        self.drawn_arcs: list = []       # the arcs on screen, and their curves
        self.arc_lines = np.zeros((0, 25, 3), dtype=np.float32)
        self._flow_actor = None
        self._label_actor = None
        self._focus_labels: list = []
        self._chain_actors: list = []
        self._marker_mesh, self._marker_actor = self._add_balls(
            np.zeros((1, 3)), _RING_SHADER, pickable=False)
        self._marker_mesh.point_data["RGBA"][:] = (255, 255, 255, 255)
        self._outline_mesh = pv.PolyData(np.zeros((4, 3), dtype=np.float32),
                                         lines=[5, 0, 1, 2, 3, 0])
        self._outline_actor = self.plotter.add_mesh(
            self._outline_mesh, color="#ffd24a", line_width=2, lighting=False,
            pickable=False)
        self._outline_actor.SetVisibility(False)
        self._column_mesh = pv.PolyData(np.zeros((2, 3), dtype=np.float32),
                                        lines=[2, 0, 1])
        self._column_actor = self.plotter.add_mesh(self._column_mesh, color="white", opacity=0.2,
                              line_width=2, lighting=False, pickable=False)
        self._ghost_meshes: dict[tuple[RowKind, int], object] = {}
        self._tint_meshes: dict[int, object] = {}
        self.hud = None
        self.fly_controls: FlyControls | None = None
        self.mouse: MouseControls | None = None

        self._set_camera()

    # ------------------------------------------------------------- building

    def _add_balls(self, centers: np.ndarray, shader: str = _BALL_SHADER,
                   **kwargs) -> tuple[object, object]:
        """Mesh and actor for sprites whose size comes from a "radius" array."""
        mesh = self.pv.PolyData(np.asarray(centers, dtype=np.float32))
        mesh.point_data["radius"] = np.zeros(len(centers), dtype=np.float32)
        mesh.point_data["RGBA"] = np.zeros((len(centers), 4), dtype=np.uint8)
        mesh.set_active_scalars("RGBA")
        actor = self.plotter.add_mesh(
            mesh, scalars="RGBA", rgba=True, style="points_gaussian",
            emissive=False, render_points_as_spheres=True, lighting=False, **kwargs)
        actor.mapper.SetScaleFactor(1.0)
        actor.mapper.SetScaleArray("radius")
        actor.mapper.SetSplatShaderCode(shader)
        return mesh, actor

    def _add_row(self, kind: RowKind, layer: int, row: SphereRow) -> None:
        mesh, actor = self._add_balls(row.centers)
        self._meshes[(kind, layer)] = mesh
        self._row_actors[(kind, layer)] = actor

    def _ensure_ghost_mesh(self, key: tuple[RowKind, int], row: SphereRow) -> object:
        mesh = self._ghost_meshes.get(key)
        if mesh is None:
            mesh, _ = self._add_balls(row.centers, opacity=0.55, pickable=False)
            self._ghost_meshes[key] = mesh
        return mesh

    def _sync_outline(self) -> None:
        """Frame the layer being computed."""
        layer = self.graph.active_layer
        visible = 0 <= layer < self.graph.model.n_layers
        self._outline_actor.SetVisibility(visible)
        if visible:
            self._outline_mesh.points = self.graph.layer_corners(layer)

    def _rebuild_flow(self) -> None:
        if self._flow_actor is not None:
            self.plotter.remove_actor(self._flow_actor, render=False)
            self._flow_actor = None
        if self.graph.focus is not None:
            points, rgba = self.graph.focus_segments()
        elif self.show_flow and not self._hide_flow and not self.graph.showing_changes:
            points, rgba = self.graph.flow_segments(self._shown_layer)
        else:
            return
        n = len(rgba)
        if n == 0:
            return
        ids = np.arange(2 * n, dtype=np.int64).reshape(n, 2)
        mesh = self.pv.PolyData(points, lines=np.hstack([np.full((n, 1), 2), ids]))
        mesh.cell_data["RGBA"] = rgba
        self._flow_actor = self.plotter.add_mesh(
            mesh, scalars="RGBA", rgba=True, preference="cell",
            line_width=2 if self.graph.focus is None else 3,
            lighting=False, pickable=False, reset_camera=False, render=False)

    def _sync_tint_planes(self) -> None:
        want = self.graph.tinted_layers
        have = set(self._tint_meshes)
        for layer in have - want:
            self.plotter.remove_actor(self._tint_meshes.pop(layer))
        if want - have:
            corners = self.graph.layer_corners(0)
            width, depth, _ = np.ptp(corners, axis=0)
            y = float(corners[:, 1].mean())
            for layer in want - have:
                z = layer * self.graph.layer_gap
                plane = self.pv.Plane(center=(0.0, y, z), direction=(0, 0, 1),
                                      i_size=width, j_size=depth)
                actor = self.plotter.add_mesh(plane, color="#3a8bdc",
                                              opacity=0.07, lighting=False,
                                              pickable=False)
                self._tint_meshes[layer] = actor

    def _set_camera(self) -> None:
        self.plotter.camera.view_angle = 30.0
        self.view("overview")

    # --------------------------------------------------------------- views

    def frame(self, points: np.ndarray, toward: tuple[float, float, float],
              up: tuple[float, float, float] = (0.0, 0.0, 1.0),
              margin: float = 1.12, center: np.ndarray | None = None) -> None:
        """Aim along ``toward`` from where every point is in view.

        ``center`` is the point to put in the middle of the picture (by
        default, whatever fits the points best).
        """
        if self.fly_controls is not None:
            self.fly_controls.stop_glide()
        points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        forward = np.asarray(toward, dtype=np.float64)
        forward /= np.linalg.norm(forward)
        right = np.cross(forward, np.asarray(up, dtype=np.float64))
        right /= np.linalg.norm(right)
        true_up = np.cross(right, forward)

        basis = np.stack([right, true_up, forward])
        local = points @ basis.T
        middle = ((local.min(axis=0) + local.max(axis=0)) / 2 if center is None
                  else basis @ np.asarray(center, dtype=np.float64))
        x, y, depth = np.abs(local - middle).T * [[1], [1], [0]] + [[0], [0], [1]] * (
            local - middle).T
        width, height = self.plotter.window_size
        aspect = width / height if height >= 10 else 1.6
        tan = np.tan(np.radians(self.plotter.camera.view_angle) / 2)
        # every point must fit where it is, nearer points needing more room
        distance = float(np.max(np.maximum(y, x / aspect) * margin / tan - depth))
        distance = max(distance, 2.5 - float(depth.min()))

        focal = middle @ basis
        self.plotter.camera.focal_point = focal
        self.plotter.camera.position = focal - forward * distance
        # world up, not the tilted screen up: the fly controls climb along it
        self.plotter.camera.up = up
        self.plotter.reset_camera_clipping_range()

    def show_layer(self, layer: int | None) -> None:
        """Show one layer and the residual stream it reads (``None``: everything)."""
        self.clear_focus()
        self._shown_layer = layer
        self._hide_flow = False
        for (kind, row_layer), actor in self._row_actors.items():
            actor.SetVisibility(
                layer is None or row_layer == layer
                or (kind == RowKind.RESIDUAL and row_layer == layer - 1))
        self._column_actor.SetVisibility(layer is None)
        self.graph.flows_dirty = self.graph.arcs_dirty = True

    def view(self, name: str, layer: int | None = None) -> None:
        """Jump to a preset from :data:`VIEWS`; the caller redraws.

        ``layer`` applies to the "layer" view and defaults to the active one.
        """
        graph = self.graph
        last = graph.model.n_layers - 1
        self.clear_label()
        if name == "layer":
            if layer is None:
                layer = graph.active_layer
            layer = min(max(layer, 0), last)
            self.show_layer(layer)
            self.frame(graph.layer_corners(layer), (0.0, 0.62, -0.78), margin=1.05)
            return
        self.show_layer(None)
        stack = np.vstack([graph.layer_corners(0), graph.layer_corners(last)])
        if name == "overview":
            self.frame(stack, (-0.55, 0.80, -0.22))
        elif name == "front":
            self.frame(stack, (0.0, 1.0, -0.06))
        elif name == "side":
            self.frame(stack, (-1.0, 0.0, -0.04))
        elif name == "tokens":
            n = max(graph.active_token + 1, 12)
            strip = graph.rows[(RowKind.TOKEN, -1)].centers[:n]
            above = strip + [0.0, 0.0, 1.2 * graph.layer_gap]
            self.frame(np.vstack([strip, above]), (0.0, 1.0, -0.12), margin=1.3)
        elif name == "output":
            self.frame(np.vstack([graph.layer_corners(last),
                                  graph.layer_corners(max(0, last - 2))]),
                       (-0.35, 0.80, -0.48))
        else:
            raise ValueError(f"unknown view {name!r}; choose from {VIEWS}")

    def show_highlight(self, highlight) -> None:
        """Bring a :class:`~.scene_graph.Highlight` into view and label it."""
        layer = highlight.layer
        self.show_layer(layer)
        points = np.vstack([highlight.points, highlight.anchor[None]])
        self.frame(points, (0.0, 0.62, -0.78), margin=1.25)
        self.clear_label()
        self._label_actor = self.plotter.add_point_labels(
            highlight.anchor[None].astype(float), [highlight.title.split(":")[0]],
            font_size=15, text_color="#ffd24a", shape_color="black", shape_opacity=0.7,
            show_points=False, always_visible=True, pickable=False,
            reset_camera=False, render=False)

    def visible_rows(self) -> list[tuple[RowKind, int]]:
        return [key for key, actor in self._row_actors.items() if actor.GetVisibility()]

    def pivot(self) -> np.ndarray:
        """What dragging turns the camera around.

        The selected sphere or arc if it is on show; otherwise the middle of the
        layer stack, or of the one layer that is on show.
        """
        graph = self.graph
        if graph.selected is not None:
            kind, layer, index = graph.selected
            if self._row_actors[(kind, layer)].GetVisibility():
                row = graph.rows[(kind, layer)]
                return row.centers[graph.sphere_of(row, index)].astype(np.float64)
        for arc, line in zip(self.drawn_arcs, self.arc_lines):
            if arc.key == graph.selected_arc:
                return line[len(line) // 2].astype(np.float64)
        layers = ((0, graph.model.n_layers - 1) if self._shown_layer is None
                  else (self._shown_layer,))
        return np.vstack([graph.layer_corners(n) for n in layers]).mean(
            axis=0, dtype=np.float64)

    def orbit(self, turn: float, tilt: float) -> None:
        """Turn the camera around :meth:`pivot`, in degrees, and redraw."""
        cam = self.plotter.camera
        cam.position, cam.focal_point, cam.up = orbit(
            np.array([cam.position, cam.focal_point, cam.up]), self.pivot(), turn, tilt)
        self.plotter.reset_camera_clipping_range()
        self.plotter.render()

    def focus(self, hit, trace) -> None:
        """Center one object with everything that flows in and out of it.

        ``trace`` is its :class:`~tensortrace.exec.trace.ObjectTrace`; without
        one (tokens) only the camera moves.
        """
        graph = self.graph
        center = graph.rows[(hit.kind, hit.layer)].centers[hit.point_id]
        self.clear_label()
        self.show_layer(None)
        if trace is None:
            # only the strip and layer 0's attention: the rest stands in front
            self.show_layer(0)
            self._hide_flow = True
            for (kind, _), actor in self._row_actors.items():
                actor.SetVisibility(kind == RowKind.TOKEN)
            near = center + np.array([[-3.0, 0, -1.0], [3.0, 0, graph.layer_gap]])
            self.frame(near, (0.0, 0.9, -0.44), center=center)
            return
        self.set_focus_trace(trace)
        points, _ = graph.focus_segments()
        # at least a few spheres' width around it, however near its links are
        around = center + np.array([[-1.0, 0, -0.5], [1.0, 0, 0.5]])
        self.frame(np.vstack([around, points]), (0.0, 0.80, -0.60), margin=1.1,
                   center=center)

    def set_focus_trace(self, trace) -> None:
        """Update what the focused object is linked to; the camera stays."""
        graph = self.graph
        graph.set_focus(trace)
        for key, actor in self._row_actors.items():
            actor.SetVisibility(key in graph.focus_lit)
        self._column_actor.SetVisibility(False)

    def clear_focus(self) -> None:
        if self.graph.focus is not None:
            self.graph.set_focus(None)

    def _sync_focus_labels(self) -> None:
        for actor in self._focus_labels:
            self.plotter.remove_actor(actor, render=False)
        self._focus_labels = []
        trace = self.graph.focus
        if trace is None:
            return
        nouns = {"residual": "ch", "ffn": "neuron", "head": "head", "token": "token"}

        def label(places, texts, color, size) -> None:
            self._focus_labels.append(self.plotter.add_point_labels(
                np.asarray(places, dtype=float), texts, font_size=size, text_color=color,
                shape_color="black", shape_opacity=0.6, show_points=False,
                always_visible=True, pickable=False, reset_camera=False, render=False))

        for links, color in ((trace.inputs, "#9fd0ff"), (trace.outputs, "#ffc48a")):
            places, texts, count = [], [], {}
            for link in links:
                place = self.graph.position_of(link.kind, link.layer, link.index)
                count[link.how] = count.get(link.how, 0) + 1
                if place is None or count[link.how] > 3:
                    continue
                number = link.index + (link.kind == "token")
                amount = (f"{link.amount:.0%}" if link.how == ATTENDS
                          else f"{link.amount:+.3g}")
                places.append(place)
                texts.append(f"{nouns[link.kind]} {number}  {amount}")
            if places:
                label(places, texts, color, 12)
        center = self.graph.position_of(trace.kind, trace.layer, trace.index)
        label([center], [f"layer {trace.layer} {nouns[trace.kind]} {trace.index}"],
              "#ffd24a", 15)

    def _rebuild_chain(self, visible: bool) -> None:
        for actor in self._chain_actors:
            self.plotter.remove_actor(actor, render=False)
        self._chain_actors = []
        if not self.graph.chain or not visible:
            return
        points = self.graph.chain_points()
        line = self.pv.PolyData(points, lines=[len(points), *range(len(points))])
        nouns = {RowKind.RESIDUAL: "channel", RowKind.FFN: "neuron",
                 RowKind.HEAD: "head", RowKind.TOKEN: "token"}
        texts = [f"{step}. " + (f"token {index + 1}" if kind == RowKind.TOKEN
                                else f"L{layer} {nouns[kind]} {index}")
                 for step, (kind, layer, index) in enumerate(self.graph.chain, 1)]
        self._chain_actors = [
            self.plotter.add_mesh(line, color="#ff5fd2", line_width=5, lighting=False,
                                  pickable=False, reset_camera=False, render=False),
            self.plotter.add_point_labels(
                points[1:].astype(float), texts, font_size=13, text_color="#ff9fe5",
                shape_color="black", shape_opacity=0.6, show_points=False,
                always_visible=True, pickable=False, reset_camera=False, render=False)]

    def _sync_marker(self) -> None:
        """A ring around the selected sphere."""
        radius = 0.0
        if self.graph.selected is not None:
            kind, layer, index = self.graph.selected
            row = self.graph.rows[(kind, layer)]
            sphere = self.graph.sphere_of(row, index)
            self._marker_mesh.points = row.centers[sphere][None]
            if self._row_actors[(kind, layer)].GetVisibility():
                radius = 1.25 * float(self.graph.shown_radii(row)[sphere]) + 0.04
        self._marker_mesh.point_data["radius"][:] = radius
        self._marker_mesh.Modified()

    def clear_label(self) -> None:
        if self._label_actor is not None:
            self.plotter.remove_actor(self._label_actor, render=False)
            self._label_actor = None

    # -------------------------------------------------------------- updates

    def update(self) -> None:
        """Push the scene graph's current state into the VTK actors (in place)."""
        if self.paused:
            return
        for (kind, layer), row in self.graph.rows.items():
            key = (kind, layer)
            mesh = self._meshes[key]
            stride = self.graph.template_size
            mesh.point_data["radius"][:] = self.graph.shown_radii(row)
            mesh.point_data["RGBA"][:] = self.graph.glyph_colors(row)[::stride]
            mesh.Modified()

            ghost_radii = self.graph.ghost_radii(row)
            if ghost_radii.any() or key in self._ghost_meshes:
                ghost = self._ensure_ghost_mesh(key, row)
                ghost.point_data["radius"][:] = ghost_radii
                ghost.point_data["RGBA"][:] = np.where(
                    ghost_radii[:, None] > 0, [235, 235, 235, 120], 0).astype(np.uint8)
                ghost.Modified()

        self._sync_tint_planes()
        self._sync_outline()
        self._sync_marker()
        whole = self._shown_layer is None and self.graph.focus is None
        if self.graph.chain_dirty or whole != self._chain_whole:
            self._rebuild_chain(whole)
            self.graph.chain_dirty, self._chain_whole = False, whole
        if self.graph.focus_dirty:
            self._sync_focus_labels()
            self.graph.focus_dirty = False
        if self.graph.flows_dirty:
            self._rebuild_flow()
            self.graph.flows_dirty = False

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
        for actor in self._arc_actors:
            self.plotter.remove_actor(actor, render=False)
        self._arc_actors = []
        self.drawn_arcs, self.arc_lines = [], np.zeros((0, 25, 3), dtype=np.float32)
        if self.graph.focus is not None:
            return   # the focused object's own lines replace them
        drawn = self.graph.drawn_arcs(self._shown_layer)
        if not drawn:
            return
        self.drawn_arcs = [arc for arc, _ in drawn]
        self.arc_lines = np.stack([self.graph.arc_points(arc) for arc in self.drawn_arcs])
        rgba = np.array([(*head_color(arc.head), round(alpha * 255))
                         for arc, alpha in drawn], dtype=np.uint8)
        if self.drawn_arcs[0].key == self.graph.selected_arc:
            self._draw_arcs(self.arc_lines[:1], np.full((1, 4), 255, np.uint8), 8)
        self._draw_arcs(self.arc_lines, rgba, 3)

    def _draw_arcs(self, lines: np.ndarray, rgba: np.ndarray, width: int) -> None:
        count, per = lines.shape[:2]
        starts = np.arange(count, dtype=np.int64)[:, None] * per
        mesh = self.pv.PolyData(lines.reshape(-1, 3), lines=np.hstack(
            [np.full((count, 1), per, dtype=np.int64), starts + np.arange(per)]))
        mesh.cell_data["RGBA"] = rgba
        self._arc_actors.append(self.plotter.add_mesh(
            mesh, scalars="RGBA", rgba=True, preference="cell", line_width=width,
            lighting=False, pickable=False, reset_camera=False, render=False))

    def show_arc(self, arc, labels: tuple[str, str] | None = None) -> None:
        """Bring one attention arc into view, with its layer.

        ``labels`` name its ends: the token read, then the token reading it.
        """
        self.clear_label()
        self.show_layer(arc.layer if arc.query_token == self.graph._pass_token else None)
        line = self.graph.arc_points(arc)
        self.frame(line, (0.0, 0.62, -0.78), margin=1.8)
        self._label_actor = self.plotter.add_point_labels(
            line[[0, -1]].astype(float),
            list(labels or (f"token {arc.key_token + 1}", f"token {arc.query_token + 1}")),
            font_size=15, text_color="#ffd24a", shape_color="black", shape_opacity=0.7,
            show_points=False, always_visible=True, pickable=False,
            reset_camera=False, render=False)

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
        self.enable_mouse()
        if self.hud is None:  # the HUD already shows the controls hint
            self.plotter.add_text(
                "W A S D move · E up / Q down · Shift fast · - / + speed · "
                "left-drag to rotate",
                position="lower_left", font_size=10, color="lightgray")
        return self.fly_controls

    def enable_mouse(self) -> MouseControls:
        """Left-drag to orbit, click to select (see :class:`MouseControls`)."""
        if self.mouse is None:
            self.mouse = MouseControls(self)
        return self.mouse

    def enable_hud(self, gguf=None, show_selection: bool = True) -> "Hud":
        """Attach the heads-up display (state, stats, selection panels)."""
        from .hud import Hud

        self.hud = Hud(self, gguf=gguf, show_selection=show_selection)
        self.update()
        return self.hud

    def close(self) -> None:
        if self.fly_controls is not None:
            self.fly_controls.close()
        self.plotter.close()
