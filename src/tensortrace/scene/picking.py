"""Mouse input: click a sphere to select it, drag to orbit.

A press that moves is a drag and only turns the camera; a press that does not
is a click, and selects a sphere only if it lands on one. The hit test is plain
NumPy over the scene graph's spheres, so it sees the balls exactly as drawn.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from .scene_graph import SphereHit

#: Pixels the mouse may wander during a click before it counts as a drag.
CLICK_SLOP = 4
#: How close, in pixels, a click must come to a sphere too small to hit.
PICK_SLOP = 3
#: Degrees the camera turns for a drag across the whole window.
DEGREES_PER_WINDOW = 200.0


def orbit(pose: np.ndarray, pivot: np.ndarray, turn: float, tilt: float) -> np.ndarray:
    """Turn a camera pose (position, focal point, up) around ``pivot``.

    ``turn`` goes around the up axis and ``tilt`` pitches the view up; both in
    degrees. The pivot keeps its place on screen, so nothing jumps. The view
    stops short of straight up or down, where left and right would flip.
    """
    position, focal, up = np.asarray(pose, dtype=np.float64)
    axis = up / np.linalg.norm(up)
    forward = (focal - position) / np.linalg.norm(focal - position)
    right = np.cross(forward, axis)
    if np.linalg.norm(right) < 1e-6:   # already looking along the axis
        right, tilt = np.array([1.0, 0.0, 0.0]), 0.0
    right /= np.linalg.norm(right)
    pitch = np.degrees(np.arcsin(np.clip(forward @ axis, -1.0, 1.0)))
    limit = max(89.0, abs(pitch))
    tilt = np.clip(pitch + tilt, -limit, limit) - pitch
    rotation = _rotation(axis, turn) @ _rotation(right, tilt)
    return np.array([pivot + rotation @ (position - pivot),
                     pivot + rotation @ (focal - pivot), up])


def _rotation(axis: np.ndarray, degrees: float) -> np.ndarray:
    """Right-handed rotation matrix about a unit axis."""
    angle = np.radians(degrees)
    x, y, z = axis
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(angle) * cross + (1 - np.cos(angle)) * cross @ cross


class MouseControls:
    """Left-drag orbits the selection; a still left click calls ``on_click``.

    Other buttons, and Shift or Ctrl with the left one, keep VTK's trackball
    actions (zoom, pan, roll).
    """

    def __init__(self, renderer) -> None:
        self.renderer = renderer
        self.on_click: Callable[[int, int], None] | None = None
        self._press: tuple[int, int] | None = None   # where the button went down
        self._last = (0, 0)
        self._dragging = False
        # An observer on the style replaces the style's own handling.
        self.style = renderer.plotter.iren.style
        self.style.remove_observers()
        self.style.add_observer("LeftButtonPressEvent", self._on_press)
        self.style.add_observer("LeftButtonReleaseEvent", self._on_release)
        self.style.add_observer("MouseMoveEvent", self._on_move)

    @property
    def _interactor(self):
        return self.renderer.plotter.iren.interactor

    def _on_press(self, *_) -> None:
        interactor = self._interactor
        if interactor.GetControlKey() or interactor.GetShiftKey():
            self.style.OnLeftButtonDown()
            return
        self._press = self._last = interactor.GetEventPosition()
        self._dragging = False

    def _on_move(self, *_) -> None:
        if self._press is None:
            self.style.OnMouseMove()
            return
        x, y = self._interactor.GetEventPosition()
        if not self._dragging:
            if max(abs(x - self._press[0]), abs(y - self._press[1])) <= CLICK_SLOP:
                return
            self._dragging = True
        dx, dy = x - self._last[0], y - self._last[1]
        self._last = (x, y)
        width, height = self.renderer.plotter.render_window.GetSize()
        self.renderer.orbit(-DEGREES_PER_WINDOW * dx / max(width, 1),
                            DEGREES_PER_WINDOW * dy / max(height, 1))

    def _on_release(self, *_) -> None:
        if self._press is None:
            self.style.OnLeftButtonUp()
            return
        press, self._press = self._press, None
        if not self._dragging and self.on_click is not None:
            self.on_click(*press)


class SpherePicker:
    """Selects the sphere under a click.

    ``on_pick`` receives its :class:`SphereHit`, or ``None`` for a click on
    empty space.
    """

    def __init__(self, renderer,
                 on_pick: Callable[[SphereHit | None], None] | None = None) -> None:
        self.renderer = renderer
        self.graph = renderer.graph
        if on_pick is None and getattr(renderer, "hud", None) is not None:
            on_pick = renderer.hud.set_picked
        self.on_pick = on_pick
        self.last_hit: SphereHit | None = None

    def enable(self) -> None:
        self.renderer.enable_mouse().on_click = self._clicked

    def _clicked(self, x: int, y: int) -> None:
        self.last_hit = self.pick(x, y)
        if self.on_pick is not None:
            self.on_pick(self.last_hit)

    def pick(self, x: float, y: float) -> SphereHit | None:
        """The sphere drawn at a window position (origin at the bottom left)."""
        plotter = self.renderer.plotter
        cam = plotter.camera
        # device pixels, like the mouse events (a scaled display has more of them)
        width, height = plotter.render_window.GetSize()
        position = np.asarray(cam.position, dtype=np.float64)
        forward = np.asarray(cam.focal_point, dtype=np.float64) - position
        forward /= np.linalg.norm(forward)
        right = np.cross(forward, cam.up)
        right /= np.linalg.norm(right)
        up = np.cross(right, forward)
        scale = height / 2 / np.tan(np.radians(cam.view_angle) / 2)  # pixels at depth 1

        best: tuple[int, float] | None = None   # (0 on the ball, 1 near it), distance
        found = None
        for key in self.renderer.visible_rows():
            row = self.graph.rows[key]
            radii = self.graph.shown_radii(row)
            offset = row.centers - position
            depth = offset @ forward
            with np.errstate(divide="ignore", invalid="ignore"):
                miss = np.hypot(offset @ right / depth * scale - (x - width / 2),
                                offset @ up / depth * scale - (y - height / 2))
                size = radii / depth * scale
            drawn = (depth > 0) & (radii > 0)
            for rank, touched, distance in ((0, miss <= size, depth),
                                            (1, miss <= PICK_SLOP, miss)):
                candidates = np.flatnonzero(drawn & touched)
                if len(candidates):
                    sphere = candidates[np.argmin(distance[candidates])]
                    score = (rank, float(distance[sphere]))
                    if best is None or score < best:
                        best, found = score, (*key, int(sphere))
                    break
        return None if found is None else self.graph.lookup(*found)
