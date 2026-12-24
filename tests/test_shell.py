"""Shell smoke tests (Qt off-screen).

Skipped automatically when PySide6 is not installed. Set QT_QPA_PLATFORM to
offscreen in this file so the tests run headless.
"""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PySide6")

from tensortrace.edits import EditOp
from tensortrace.exec import CharTokenizer, OpType
from tensortrace.gguf import GGUFFile
from tensortrace.ui.shell import ExecutionController, TensorTraceShell

VOCAB = 64


def test_controller_drives_stepper_one_event_at_a_time(llama_model_path: Path) -> None:
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    gguf = GGUFFile(llama_model_path)
    controller = ExecutionController(gguf, CharTokenizer(VOCAB))
    events: list = []
    finished: list = []
    controller.event_ready.connect(events.append)
    controller.stream_finished.connect(lambda: finished.append(True))

    controller._dispatch("start", ("ab", 0))
    assert len(events) == 1 and events[0].point.op == OpType.EMBED_LOOKUP
    controller._dispatch("step_over")
    assert len(events) == 2 and events[1].point.op == OpType.LAYERNORM
    controller._dispatch("step_into")  # ATTN_QKV_PROJ expands into sub-events
    assert len(events) > 3
    assert all(ev.point.op == OpType.ATTN_QKV_PROJ for ev in events[2:])
    controller._dispatch("step_out")   # lands on layer 1
    assert events[-1].point.layer == 1
    gguf.close()


def test_controller_breakpoint_and_continue(llama_model_path: Path) -> None:
    from PySide6.QtWidgets import QApplication

    QApplication.instance() or QApplication([])
    gguf = GGUFFile(llama_model_path)
    controller = ExecutionController(gguf, CharTokenizer(VOCAB))
    events: list = []
    controller.event_ready.connect(events.append)

    controller._dispatch("start", ("ab", 0))
    controller._dispatch("add_breakpoint", {"layer": 1})
    controller._dispatch("continue_until")
    assert events and events[-1].point.layer == 1
    gguf.close()


def test_shell_constructs_offscreen(llama_model_path: Path) -> None:
    """Construction smoke test: catches missing imports (e.g. QComboBox)."""
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    shell = TensorTraceShell(str(llama_model_path), prompt="a",
                             tokenizer_choice="char")
    try:
        assert shell.desc.n_layers == 2
        assert shell.over_button.text() == "Step Over (F10)"
        assert shell.inspector is not None
        assert shell.bp_list.count() == 0
        # the rule row's combo box exists (the QComboBox import bug)
        assert shell.rule_op.count() == len(EditOp)
    finally:
        shell.close()


def _controller(path: Path):
    from PySide6.QtWidgets import QApplication

    QApplication.instance() or QApplication([])
    gguf = GGUFFile(path)
    controller = ExecutionController(gguf, CharTokenizer(VOCAB))
    events: list = []
    idles: list = []
    controller.event_ready.connect(events.append)
    controller.idle.connect(idles.append)
    return gguf, controller, events, idles


def test_run_commands_emit_every_event(llama_model_path: Path) -> None:
    gguf, controller, events, idles = _controller(llama_model_path)
    controller._dispatch("start", ("abc", 0))
    controller._dispatch("step_out")
    controller._dispatch("run_to_token", 2)
    assert events[-1].point.token_pos == 2
    assert events[-1].point.op == OpType.EMBED_LOOKUP
    controller._dispatch("continue_until")
    assert idles == ["", "", "", ""]  # exactly one per command

    from tensortrace.exec import ExecutionStepper
    expected = [ev.point for ev in
                ExecutionStepper(gguf, CharTokenizer(VOCAB)).run("abc")]
    assert [ev.point for ev in events] == expected
    gguf.close()


def test_play_stops_once_on_entering_a_breakpoint(llama_model_path: Path) -> None:
    gguf, controller, events, idles = _controller(llama_model_path)
    controller._dispatch("add_breakpoint", {"layer": 1})
    controller._dispatch("start", ("ab", 0))
    while events[-1].point.layer != 1:
        controller._dispatch("play_step")
    assert "layer=1" in idles[-1]
    controller._dispatch("play_step")  # still in layer 1: keeps playing
    assert events[-1].point.layer == 1 and idles[-1] == ""
    gguf.close()


def test_interrupt_stops_a_long_run(llama_model_path: Path) -> None:
    gguf, controller, events, idles = _controller(llama_model_path)
    controller._dispatch("start", ("ab", 0))
    controller.event_ready.connect(
        lambda ev: controller.interrupt.set() if len(events) == 5 else None)
    controller._dispatch("continue_until")
    assert len(events) == 5 and len(idles) == 2
    gguf.close()


_SHELL_SCRIPT = """
import os, sys, time
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication
from tensortrace.ui.shell import TensorTraceShell

app = QApplication([])
shell = TensorTraceShell(sys.argv[1], prompt="a", tokenizer_choice="char")
shell.show()
# scene updates must happen on the UI thread, never the worker
import threading
on_event = shell.graph.on_event
threads = set()
shell.graph.on_event = lambda ev: (threads.add(threading.current_thread()), on_event(ev))
draws = []
update = shell.renderer.update
shell.renderer.update = lambda: (draws.append(shell.step_count), update())

def wait(done, what):
    end = time.monotonic() + 10
    while not done():
        assert time.monotonic() < end, what
        QTest.qWait(5)

def settle():
    wait(lambda: not shell._pending, "command never went idle")

def click(button):
    QTest.mouseClick(button, Qt.MouseButton.LeftButton)

# text entry -> chips, nothing executed yet
shell.prompt_edit.setText("ab&c")
click(shell.tokenize_button)
assert len(shell.tokens) == 4 and shell.step_count == 0
assert shell.tokens._chips[2].text().startswith("&&\\n")

# single steps
shell.generate_spin.setValue(2)
click(shell.start_button); settle()
assert shell.step_count == 1 and shell.tokens.current == 0
click(shell.over_button); settle()
assert shell.step_count == 2
click(shell.out_button); settle()
assert shell.last_point.layer == 1
click(shell.token_button); settle()
assert (shell.tokens.current, shell.last_point.layer) == (1, -1)

assert shell.operations.current == 0                 # Embed
assert len(shell.predictions.top) == 5
assert shell.predictions.top[0][1] >= shell.predictions.top[4][1]

# views, follow, flow lines and highlights
for action in shell.view_actions.values():
    action.trigger()
shell.follow_action.trigger()
click(shell.out_button); settle()
assert shell.renderer._shown_layer == 0
click(shell.out_button); settle()
assert shell.renderer._shown_layer == 1
assert shell.renderer._flow_actor is not None
shell.flow_action.trigger()
assert shell.renderer._flow_actor is None
shell.flow_action.trigger()
click(shell.token_button); settle()   # a finished pass has several highlights
shell.interesting_action.trigger()
first = shell.highlight_label.text()
assert "1/" in first and not shell.follow_action.isChecked()
shell.interesting_action.trigger()
assert "2/" in shell.highlight_label.text()
shell.view_actions["overview"].trigger()
assert shell.renderer._shown_layer is None

# select a neuron, fly to it with the F key, then edit it
from tensortrace.edits import EditOp
from tensortrace.scene import RowKind
shell._on_pick(shell.graph.hit_of(RowKind.FFN, 0, 7))
assert "neuron 7" in shell.inspector._title.text()
before = shell.renderer.fly_controls.camera_pose()
shell._focus_viewport()
QTest.keyClick(shell.viewport, Qt.Key.Key_F)
assert shell.graph.focus is not None and shell.renderer._focus_labels
wait(lambda: shell.renderer.fly_controls._glide is None, "glide did not end")
center = shell.graph.position_of("ffn", 0, 7)
assert abs(shell.renderer.fly_controls.camera_pose()[1] - center).max() < 1e-4
shell.prompt_edit.setFocus()
QTest.keyClick(shell.prompt_edit, Qt.Key.Key_F)
assert shell.prompt_edit.text().endswith("f")          # typing still types
shell.prompt_edit.setText("ab&c")
shell.inspector.op_combo.setCurrentText("Set")
shell.inspector.value_edit.setText("4.5")
click(shell.inspector.apply_button)
click(shell.out_button); settle()
click(shell.out_button); settle()
assert shell.last_point.layer == 1
assert shell.inspector.current_hit.value == 4.5         # refreshed while stepping
assert shell.graph.focus.measured
shell._undo_edit()
shell.view_actions["overview"].trigger()
assert shell.graph.focus is None

# the real mouse: a drag keeps the selection and turns the camera; a click on
# empty space clears it
from PySide6.QtCore import QPoint
def corner(x, y):
    return QPoint(x, shell.viewport.height() - y)
selected = shell.graph.selected
before = shell.renderer.fly_controls.camera_pose()
QTest.mousePress(shell.viewport, Qt.MouseButton.LeftButton, pos=corner(4, 4))
QTest.mouseMove(shell.viewport, corner(60, 30))
QTest.mouseRelease(shell.viewport, Qt.MouseButton.LeftButton, pos=corner(60, 30))
assert shell.graph.selected == selected is not None
assert abs(shell.renderer.fly_controls.camera_pose() - before).max() > 0.1
shell.view_actions["overview"].trigger()
QTest.mouseClick(shell.viewport, Qt.MouseButton.LeftButton, pos=corner(4, 4))
assert shell.graph.selected is None and shell.inspector.current_hit is None

# clicks land on the right sphere, on scaled displays too
import numpy as np
row = shell.graph.rows[(RowKind.HEAD, 0)]
shell.renderer.frame(row.centers[1] + np.array([[-1.0, 0, 0], [1.0, 0, 0.5]]), (0, 0.6, -0.8))
shell.renderer.update()
vtk_renderer = shell.viewport.renderer
vtk_renderer.SetWorldPoint(*row.centers[1].astype(float), 1.0)
vtk_renderer.WorldToDisplay()
x, y = (v / shell.viewport.devicePixelRatioF() for v in vtk_renderer.GetDisplayPoint()[:2])
QTest.mouseClick(shell.viewport, Qt.MouseButton.LeftButton, pos=corner(round(x), round(y)))
assert shell.graph.selected == (RowKind.HEAD, 0, 1), (shell.graph.selected, x, y)
shell.view_actions["overview"].trigger()

# a chip runs forward to its token; an earlier one does nothing
click(shell.tokens._chips[3]); settle()
assert shell.tokens.current == 3
steps = shell.step_count
click(shell.tokens._chips[0]); settle()
assert shell.step_count == steps

# play draws every step, and pause really pauses
shell.speed_slider.setValue(30)
draws.clear()
click(shell.play_button)
wait(lambda: shell.step_count >= steps + 5, "play did not advance")
assert "Pause" in shell.play_button.text()
click(shell.play_button); settle()
assert draws == list(range(steps + 1, shell.step_count + 1)), draws
paused = shell.step_count
QTest.qWait(150)
assert shell.step_count == paused and "Play" in shell.play_button.text()

# continue to the end: generated tokens get chips too
click(shell.continue_button)
wait(lambda: shell._finished, "run did not finish"); settle()
assert len(shell.tokens) in (4, 5, 6)  # fewer if the toy model emits EOS
assert shell.tokens.current == len(shell.tokens) - 1
total = shell.step_count
click(shell.over_button); settle()
assert shell.step_count == total

# Tokenize during a run abandons it; its late events are ignored
click(shell.start_button)
click(shell.continue_button)
shell.prompt_edit.setText("xy")
click(shell.tokenize_button)
settle(); QTest.qWait(50)
assert len(shell.tokens) == 2 and shell.tokens.current == -1

# Play from there starts the new prompt from a clean scene
click(shell.play_button)
wait(lambda: shell.step_count >= 3 and shell.tokens.current == 0, "play did not start")
shell._stop_play(); settle()
assert len(shell.graph.token_ids) == 1
assert threads == {threading.main_thread()}, threads
print("SHELL-OK", flush=True)
os._exit(0)  # skip GL teardown, which is unreliable without a real display
"""


@pytest.mark.parametrize("scale", ["1", "2"])
def test_shell_end_to_end(llama_model_path: Path, scale: str) -> None:
    """Drive the real window with mouse clicks, worker thread included."""
    import subprocess
    import sys

    result = subprocess.run(
        [sys.executable, "-c", _SHELL_SCRIPT, str(llama_model_path)],
        env={**os.environ, "QT_QPA_PLATFORM": "offscreen",
             "QT_SCALE_FACTOR": scale},
        capture_output=True, text=True, timeout=60)
    assert "SHELL-OK" in result.stdout, result.stderr[-3000:]
    assert "Traceback" not in result.stderr, result.stderr[-3000:]
