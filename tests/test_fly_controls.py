"""Fly-control tests: movement math (numpy) + off-screen wiring smoke."""

from __future__ import annotations

import numpy as np
import pytest

from tensortrace.scene import FlyControls, fly_move

POS = np.array([0.0, -100.0, 28.0])
FOCAL = np.array([0.0, 0.0, 28.0])
UP = np.array([0.0, 0.0, 1.0])


def test_no_keys_no_motion() -> None:
    p, f = fly_move(POS, FOCAL, UP, set(), 0.1, 2.0)
    np.testing.assert_array_equal(p, POS)
    np.testing.assert_array_equal(f, FOCAL)


def test_w_moves_toward_focal_point() -> None:
    p, f = fly_move(POS, FOCAL, UP, {"w"}, 1.0, 2.0)
    # movement is exactly speed * dt along the look direction (focal rides along)
    expected = POS + np.array([0.0, 2.0, 0.0])
    np.testing.assert_allclose(p, expected, atol=1e-9)
    np.testing.assert_allclose(f, FOCAL + np.array([0.0, 2.0, 0.0]), atol=1e-9)


def test_s_moves_back_along_look_direction() -> None:
    p, f = fly_move(POS, FOCAL, UP, {"s"}, 1.0, 2.0)
    # S translates the camera back along -forward (the focal point rides along)
    np.testing.assert_allclose(p, POS - np.array([0.0, 2.0, 0.0]), atol=1e-9)
    np.testing.assert_allclose(f, FOCAL - np.array([0.0, 2.0, 0.0]), atol=1e-9)


def test_e_q_move_along_world_z() -> None:
    p, f = fly_move(POS, FOCAL, UP, {"e"}, 1.0, 2.0)
    np.testing.assert_allclose(p, POS + [0, 0, 2.0], atol=1e-9)
    np.testing.assert_allclose(f, FOCAL + [0, 0, 2.0], atol=1e-9)

    p, f = fly_move(POS, FOCAL, UP, {"q"}, 1.0, 2.0)
    np.testing.assert_allclose(p, POS - [0, 0, 2.0], atol=1e-9)


def test_a_d_strafe_perpendicular_to_view() -> None:
    for key, sign in (("d", 1.0), ("a", -1.0)):
        p, f = fly_move(POS, FOCAL, UP, {key}, 1.0, 2.0)
        delta = p - POS
        forward = FOCAL - POS
        assert abs(np.dot(delta, forward)) < 1e-9
        assert abs(np.linalg.norm(delta) - 2.0) < 1e-9
        # camera moved right (positive x) for d, left for a
        assert np.sign(delta[0]) == sign


def test_combined_keys_move_diagonally_at_speed() -> None:
    p, f = fly_move(POS, FOCAL, UP, {"w", "d"}, 0.5, 4.0)
    delta = p - POS
    assert abs(np.linalg.norm(delta) - 0.5 * 4.0) < 1e-9


def test_degenerate_forward_is_safe() -> None:
    p, f = fly_move(POS, POS.copy(), UP, {"w"}, 0.1, 2.0)
    np.testing.assert_array_equal(p, POS)
    np.testing.assert_array_equal(f, POS)


@pytest.fixture()
def offscreen_renderer(llama_model_path):
    pv = pytest.importorskip("pyvista")
    from tensortrace.exec import ModelDesc
    from tensortrace.gguf import GGUFFile
    from tensortrace.scene import SceneGraph, SceneRenderer

    with GGUFFile(llama_model_path) as gguf:
        graph = SceneGraph(ModelDesc.from_gguf(gguf), max_tokens=16)
        renderer = SceneRenderer(graph, off_screen=True, window_size=(320, 240))
        yield renderer
        renderer.close()


def test_fly_controls_wire_up_and_move_camera(offscreen_renderer) -> None:
    renderer = offscreen_renderer
    controls = FlyControls(renderer, speed=2.0)
    cam = renderer.plotter.camera
    before = np.asarray(cam.position).copy()
    focal_before = np.asarray(cam.focal_point).copy()

    controls.pressed.add("e")
    controls.step(0.25)
    after = np.asarray(cam.position)
    assert after[2] > before[2]
    assert np.isclose(after[2] - before[2], 0.5, atol=1e-9)
    # straight up, with the focal point riding along
    np.testing.assert_allclose(after - before, [0, 0, 0.5], atol=1e-9)
    np.testing.assert_allclose(np.asarray(cam.focal_point) - focal_before, [0, 0, 0.5],
                               atol=1e-9)

    # release handling removes the key
    controls.pressed.discard("e")
    again = np.asarray(cam.position).copy()
    assert controls.step(0.25) is None
    np.testing.assert_array_equal(cam.position, again)


def test_speed_scale_keys(offscreen_renderer) -> None:
    renderer = offscreen_renderer
    controls = FlyControls(renderer, speed=2.0)
    controls._scale_speed(2.0)
    assert controls.speed == 4.0
    controls._scale_speed(0.5)
    assert controls.speed == 2.0
    assert controls.speed <= 64.0
    controls._scale_speed(100.0)
    assert controls.speed == 64.0


def test_qt_key_name_mapping() -> None:
    pytest.importorskip("PySide6")
    from PySide6.QtCore import Qt

    from tensortrace.scene.render import _qt_key_name

    assert _qt_key_name(Qt.Key.Key_W) == "w"
    assert _qt_key_name(Qt.Key.Key_S) == "s"
    assert _qt_key_name(Qt.Key.Key_E) == "e"
    assert _qt_key_name(Qt.Key.Key_Q) == "q"
    assert _qt_key_name(Qt.Key.Key_Minus) == "minus"
    assert _qt_key_name(Qt.Key.Key_Equal) == "plus"
    assert _qt_key_name(Qt.Key.Key_Shift) == "shift"
    assert _qt_key_name(Qt.Key.Key_Space) == ""


def test_qt_key_filter_sees_child_widget_events() -> None:
    pytest.importorskip("PySide6")
    from PySide6.QtCore import QEvent, Qt
    from PySide6.QtGui import QKeyEvent
    from PySide6.QtWidgets import QApplication, QWidget

    from tensortrace.scene.render import _QtKeyFilter

    class FakeOwner:
        def __init__(self) -> None:
            self.events: list = []

        def _qt_key(self, event, pressed: bool) -> None:
            self.events.append((event.key(), pressed))

    app = QApplication.instance() or QApplication([])
    viewport = QWidget()
    child = QWidget(viewport)   # the interactor's inner native widget
    owner = FakeOwner()
    filt = _QtKeyFilter(owner, viewport)
    app.installEventFilter(filt)
    try:
        QApplication.sendEvent(child, QKeyEvent(QEvent.Type.KeyPress,
                                                Qt.Key.Key_W,
                                                Qt.KeyboardModifier.NoModifier))
        QApplication.sendEvent(child, QKeyEvent(QEvent.Type.KeyRelease,
                                                Qt.Key.Key_W,
                                                Qt.KeyboardModifier.NoModifier))
        # (events can be delivered twice - child and parent - which is fine
        # because FlyControls tracks keys in a set)
        assert (Qt.Key.Key_W, True) in owner.events
        assert (Qt.Key.Key_W, False) in owner.events
        before = len(owner.events)
        # events to unrelated widgets are ignored
        other = QWidget()
        QApplication.sendEvent(other, QKeyEvent(QEvent.Type.KeyPress,
                                                Qt.Key.Key_E,
                                                Qt.KeyboardModifier.NoModifier))
        assert len(owner.events) == before
    finally:
        app.removeEventFilter(filt)


def test_plain_window_timer_and_shortcuts(offscreen_renderer) -> None:
    renderer = offscreen_renderer
    controls = FlyControls(renderer, speed=2.0)
    iren = renderer.plotter.iren
    timer = iren._timer
    assert timer.step < timer.max_steps  # None here raised on every tick

    # Shift+E arrives as "E"; VTK must not see the key as its exit shortcut
    iren.interactor.SetKeyCode("E")
    iren.interactor.SetKeySym("E")
    iren.interactor.InvokeEvent("KeyPressEvent")
    assert controls.pressed == {"e"}
    assert iren.interactor.GetKeyCode() == "\0"
    # PyVista's own q = close-window callback is replaced, not kept alongside
    assert len(iren._key_press_event_callbacks["q"]) == 1


_QT_FLY_SCRIPT = """
import os, sys
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QLineEdit, QMainWindow, QVBoxLayout, QWidget
from pyvistaqt import QtInteractor
from tensortrace.exec import ModelDesc
from tensortrace.gguf import GGUFFile
from tensortrace.scene import SceneGraph, SceneRenderer
from tensortrace.scene.render import focus_qt_viewport

app = QApplication([])
window = QMainWindow()
body = QWidget()
layout = QVBoxLayout(body)
view = QtInteractor(body)
edit = QLineEdit()
layout.addWidget(view)
layout.addWidget(edit)
window.setCentralWidget(body)
with GGUFFile(sys.argv[1]) as gguf:
    graph = SceneGraph(ModelDesc.from_gguf(gguf), max_tokens=16)
renderer = SceneRenderer(graph, plotter=view, off_screen=False)
fly = renderer.enable_fly_controls()
window.show()
focus_qt_viewport(view)
QTest.qWait(100)
view.camera.position = (0, -20, 3)   # level, so each key moves along one axis
view.camera.focal_point = (0, 0, 3)
handle = window.windowHandle()  # real key events enter through the QWindow

axes = {"W": (1, 1), "S": (1, -1), "D": (0, 1), "A": (0, -1), "E": (2, 1), "Q": (2, -1)}
for name, (axis, sign) in axes.items():
    key = getattr(Qt.Key, "Key_" + name)
    before = np.array(view.camera.position)
    QTest.keyPress(handle, key)
    QTest.qWait(150)
    QTest.keyRelease(handle, key)
    delta = np.array(view.camera.position) - before
    assert delta[axis] * sign > 0.01, (name, delta)
    assert np.allclose(np.delete(delta, axis), 0, atol=1e-6), (name, delta)
    assert not fly.pressed, name
    after = np.array(view.camera.position)
    QTest.qWait(80)
    assert np.array_equal(after, view.camera.position), name

# moving focus mid-press releases the key, and typing does not fly
QTest.keyPress(handle, Qt.Key.Key_W)
assert fly.pressed == {"w"}
edit.setFocus()
assert not fly.pressed
before = np.array(view.camera.position)
QTest.keyClicks(edit, "wasdeq")
QTest.qWait(80)
assert edit.text() == "wasdeq"
assert np.array_equal(before, view.camera.position)
print("FLY-OK", flush=True)
os._exit(0)  # skip GL teardown, which is unreliable without a real display
"""


def test_qt_keys_move_the_camera(llama_model_path) -> None:
    """Real key events, a real QtInteractor, and the real timer."""
    import os
    import subprocess
    import sys

    pytest.importorskip("pyvistaqt")
    pytest.importorskip("PySide6")
    result = subprocess.run(
        [sys.executable, "-c", _QT_FLY_SCRIPT, str(llama_model_path)],
        env={**os.environ, "QT_QPA_PLATFORM": "offscreen"},
        capture_output=True, text=True, timeout=60)
    assert "FLY-OK" in result.stdout, result.stderr[-3000:]
    assert "Traceback" not in result.stderr, result.stderr[-3000:]
