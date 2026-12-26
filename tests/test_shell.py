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
from tensortrace.ui.controller import ExecutionController
from tensortrace.ui.shell import TensorTraceShell

VOCAB = 64


def test_controller_drives_stepper_one_event_at_a_time(llama_model_path: Path) -> None:
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])  # noqa: F841 - kept alive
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

    app = QApplication.instance() or QApplication([])  # noqa: F841 - kept alive
    shell = TensorTraceShell(str(llama_model_path), prompt="a",
                             tokenizer_choice="char")
    try:
        assert shell.desc.n_layers == 2
        assert shell.over_button.text() == "Step Over (F10)"
        assert shell.inspector is not None
        assert shell.edit_tools.bp_list.count() == 0
        # the rule row's combo box exists (the QComboBox import bug)
        assert shell.edit_tools.rule_op.count() == len(EditOp) - 1   # all but Mask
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
    end = time.monotonic() + 40      # tiny steps take turns with the window: often 7 s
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

# arcs: the legend filters them, a click reports one and offers to mask it
shell._drop_arc()
click(shell.tokens._chips[2]); settle()
arc = max(shell.graph.arcs, key=lambda a: a.weight)
click(shell.head_buttons[arc.head])
assert {a.head for a in shell.renderer.drawn_arcs} == {arc.head}
line = shell.graph.arc_points(arc)
shell.renderer.frame(line, (0.0, -1.0, -0.3), margin=1.6)
shell.renderer.update()
vtk_renderer.SetWorldPoint(*line[12].astype(float), 1.0)
vtk_renderer.WorldToDisplay()
x, y = (v / shell.viewport.devicePixelRatioF() for v in vtk_renderer.GetDisplayPoint()[:2])
QTest.mouseClick(shell.viewport, Qt.MouseButton.LeftButton, pos=corner(round(x), round(y)))
picked = shell.inspector.current_arc
assert picked is not None and picked.key == shell.graph.selected_arc
assert picked.head == arc.head
report = shell.inspector._body.toPlainText()
assert "this arc" in report and "Other heads" in report, report
assert shell.inspector.op_combo.currentText() == "Mask"
assert shell.inspector.value_edit.text() == str(picked.key_token + 1)
click(shell.inspector.apply_button)
assert f"Mask token {picked.key_token + 1}" in shell.ledger.active()[-1].label
shell._undo_edit()
shell._fly_to_selection()
click(shell.head_buttons[arc.head])
assert shell.graph.arc_head is None
shell.arcs_action.trigger()
assert not shell.renderer.drawn_arcs and shell.inspector.current_arc is None
shell.arcs_action.trigger()
assert shell.renderer.drawn_arcs
shell.view_actions["overview"].trigger()
shell.playback.seek_to(0, 0)

# a chip runs forward to its token; an earlier one shows that token again
click(shell.tokens._chips[3]); settle()
assert shell.tokens.current == 3
steps = shell.step_count
click(shell.tokens._chips[0]); settle()
assert shell.step_count == steps
assert shell.tokens.current == 0 and not shell.playback.at_live_end   # back in time
click(shell.tokens._chips[3]); settle()
assert shell.tokens.current == 3 and shell.playback.at_live_end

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
# Activation patching: a measured part opens in the scene
idle = lambda: not shell.job_running and not shell._pending
patching, steering = shell.patching, shell.steering
shell.tabs.setCurrentWidget(patching.widget)
patching.source.setText("abc"); patching.target.setText("abc")
click(patching.measure_button); wait(idle, "patching did not end")
assert "different answers" in patching.message.text()
from tensortrace.exec import BatchRunner
import itertools
words = ["".join(w) + "d" for w in itertools.product("abcxyz", repeat=2)]
best = BatchRunner(shell.gguf, shell.tokenizer).begin(
    [shell.tokenizer.encode(w) for w in words]).argmax(axis=1)
other = next(i for i in range(len(words)) if best[i] != best[0])
patching.source.setText(words[0]); patching.target.setText(words[other])
click(patching.measure_button); wait(idle, "patching did not end")
found = patching.found
assert found is not None and patching.list.count() == len(found.parts), patching.message.text()
patching.widget.grab()                       # paints the canvas
at = patching._heads.center()
assert "layer" in patching.describe(at) and patching._at(at)[0] == "head"
assert "given the state of" in patching.describe(patching._streams.center())
patching.list.itemClicked.emit(patching.list.item(0))
assert shell.tabs.currentWidget() is shell.viewport
assert shell.graph.selected[1:] == (found.parts[0].layer, found.parts[0].index)

# Steering: find, write at a strength, use it in runs, take it back
shell.tabs.setCurrentWidget(steering.widget)
assert not steering.slider.isEnabled()
steering.chat.setChecked(False)
click(steering.find_button); wait(idle, "finding did not end")
assert steering.found is not None and steering.slider.isEnabled(), steering.message.text()
steering.slider.setValue(20)
steering.slider.sliderReleased.emit(); wait(idle, "writing did not end")
assert steering.answers.rowCount() == 1 and steering.answers.item(0, 0).text() == "+200%"
count = len(shell.ledger)
click(steering.use_button)
assert len(shell.ledger) == count + 1 and "in use" in steering.used.text()
steering.slider.setValue(-10); click(steering.use_button)
assert len(shell.ledger) == count + 1 and "-100%" in steering.used.text()   # replaced
shell._undo_edit()
assert steering.edit is None and not steering.end_button.isEnabled()
click(steering.use_button); click(steering.end_button)
assert len(shell.ledger) == count and not steering.used.text()
print("SHELL-OK", flush=True)
os._exit(0)  # skip GL teardown, which is unreliable without a real display
"""


_RECORDING_SCRIPT = """
import os, sys, time
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication
from tensortrace.ui.shell import TensorTraceShell

app = QApplication([])
shell = TensorTraceShell(sys.argv[1], prompt="a", tokenizer_choice="char")
shell.show()
def wait(done, what):
    end = time.monotonic() + 40      # tiny steps take turns with the window: often 7 s
    while not done():
        assert time.monotonic() < end, what
        QTest.qWait(5)

def settle():
    wait(lambda: not shell._pending, "command never went idle")

def click(button):
    QTest.mouseClick(button, Qt.MouseButton.LeftButton)

import numpy as np
from tensortrace.edits import EditOp
from tensortrace.exec import Recording
from tensortrace.scene import RowKind

def look():
    rows = shell.graph.rows
    return {key: (row.source_indices.copy(), row.values.copy()) for key, row in rows.items()}

def same(a, b):
    return all(np.array_equal(x, y) for key in a for x, y in zip(a[key], b[key]))

def run(prompt):
    shell.prompt_edit.setText(prompt)
    click(shell.start_button); settle()
    click(shell.continue_button)
    wait(lambda: shell._finished, "run did not finish"); settle()
    return shell.playback.live

# a run is recorded as it happens
shell.generate_spin.setValue(0)
shell.prompt_edit.setText("abc")
click(shell.start_button); settle()
click(shell.token_button); settle()
for _ in range(5):
    click(shell.over_button); settle()
live = look()
assert shell.playback.at_live_end and len(shell.playback.live) == shell.step_count

# scrubbing back and forth restores exactly the same scene; stepping goes on
shell.playback.timeline.slider.setValue(3); QTest.qWait(60)
assert shell.playback.cursor == 3 and shell.last_point == shell.playback.live.events[3].point
assert not same(look(), live)
shell.playback.go_live()
assert same(look(), live)
shell.playback.timeline.slider.setValue(3); QTest.qWait(60)
steps = shell.step_count
click(shell.over_button); settle()
assert shell.step_count == steps + 1 and shell.playback.at_live_end

# replay by token goes through all of them without running anything
first = run("abc")
steps = shell.step_count
shell.playback.timeline.unit_combo.setCurrentIndex(0)
shell.speed_slider.setValue(30)
click(shell.playback.timeline.replay_button)
assert shell.playback.replaying and shell.playback.cursor == 0
wait(lambda: not shell.playback.replaying, "replay did not end")
assert shell.playback.cursor == len(first) - 1 and shell.step_count == steps

# color and camera follow the changes between tokens
shell.color_combo.setCurrentIndex(shell.color_combo.findData("previous"))
assert shell.graph.showing_changes and shell.renderer._flow_actor is None
diff = shell.graph.diff_values[(RowKind.RESIDUAL, 1)]
expected = abs(first.passes(2)[1].after - first.passes(1)[1].after)
assert np.array_equal(diff, expected)
shell.changes_action.trigger()
assert shell.renderer._shown_layer == 1      # layer 0 never counts
shell.view_actions["overview"].trigger()
assert not shell.changes_action.isChecked()
shell.color_combo.setCurrentIndex(0)
assert not shell.graph.diff_mode and shell.renderer._flow_actor is not None

# trace the prediction, visit an object of the chain
shell._trace_prediction()
wait(lambda: 2 in first.explanations, "no explanation")
# Partway through a token, F4 traces the prediction that is on screen, and shows it.
here = shell.playback.cursor
shell.playback.seek_to(1, 0)
assert shell.playback.cursor < first.end_of(1) and 0 not in first.explanations
shell._trace_prediction()
wait(lambda: 0 in first.explanations, "no explanation midway")
assert shell.chains.shown is first.explanations[0], shell.chains.title.text()
shell.playback.seek(here)
# The recordings list follows a run's length, not only its start.
assert f"{len(first.starts)} tokens" in shell.playback.recordings.list.item(
    shell.playback.recordings.recordings.index(first)).text()
assert shell.graph.chain and shell.renderer._chain_actors
part = next(p for p in first.explanations[2].parts if p.kind == "ffn")
shell._visit(2, "ffn", part.layer, part.index)
assert shell.graph.selected == (RowKind.FFN, part.layer, part.index)
assert shell.graph.focus is not None
shell._save_chain_log(sys.argv[2] + "/chain.txt")
assert "after token 3" in open(sys.argv[2] + "/chain.txt").read()

# save, open, compare with a second run
shell.playback.save(sys.argv[2] + "/one.ttrec")
second = run("axc")
shell.playback.open(sys.argv[2] + "/one.ttrec")
opened = shell.playback.shown
assert opened is not second and shell.playback.cursor == 0 and not shell.playback.at_live_end
assert 2 in opened.explanations
shell.playback.show(second); shell.playback.seek(len(second) - 1)
shell.playback.recordings.list.setCurrentRow(shell.playback.recordings.recordings.index(opened))
click(shell.playback.recordings.compare_button)
assert shell.playback.diff.a is opened and shell.graph.showing_changes
texts = [shell.playback.recordings.diff_list.item(i).text()
         for i in range(shell.playback.recordings.diff_list.count())]
assert texts[0].endswith("identical") and " → " in texts[1], texts
shell.playback.seek(second.end_of(0))                 # the shared first token
assert not any(d.any() for d in shell.graph.diff_values.values())

# an edit is noted in the recording, and going on after a comparison works
shell._on_pick(shell.graph.hit_of(RowKind.FFN, 0, 7))
shell.inspector.op_combo.setCurrentText("Zero")
click(shell.inspector.apply_button)
third = run("axc")
assert third.edits == ["Zero layer 0 neuron 7"] and shell.playback.diff is None
assert third.passes(1)[0].neurons[7] == 0.0
assert len(shell.playback.recordings.recordings) == 5, len(shell.playback.recordings.recordings)
print("SHELL-OK", flush=True)
os._exit(0)
"""


_TABS_SCRIPT = _RECORDING_SCRIPT.split("# a run is recorded")[0] + """
from PySide6.QtCore import QPointF
from tensortrace.gguf import GGUFFile

def tab(name):
    index = next(i for i in range(shell.tabs.count()) if shell.tabs.tabText(i) == name)
    QTest.mouseClick(shell.tabs.tabBar(), Qt.MouseButton.LeftButton,
                     pos=shell.tabs.tabBar().tabRect(index).center())
    assert shell.tabs.currentIndex() == index
    QTest.qWait(20)

def job():
    # a real event loop: qWait keeps the GIL from the worker's many short steps
    from PySide6.QtCore import QEventLoop, QTimer
    loop, timer, end = QEventLoop(), QTimer(), time.monotonic() + 20
    timer.timeout.connect(lambda: loop.quit() if not shell.job_running
                          or time.monotonic() > end else None)
    timer.start(5); loop.exec(); timer.stop()
    assert not shell.job_running, "job did not end"

assert [shell.tabs.tabText(i) for i in range(10)] == [
    "Model", "Vectors", "Words by layer", "Attention", "Latent space",
    "Layers && heads", "Concepts", "Circuit", "Common ground", "Tensor Surgeon"]
for name in ("Vectors", "Words by layer", "Attention", "Model"):
    tab(name)                                   # nothing has run yet

# typed words: their paths and trails, without a run
tab("Vectors"); view = shell.vectors
view.word_edit.setText("zebra, dog, zebra"); QTest.keyClick(view.word_edit, Qt.Key.Key_Return)
assert shell.job_running; job()
assert [w.word for w in view.typed.words] == ["zebra", "dog"] and len(view._lines) == 2
assert len(view._drawn) == 2 and "average word" in view.note.text()
view.canvas.grab()
assert shell.word_light.found.word == "zebra" and shell.word_light.list.count()
spot = next(s for s, line, i in view._spots if line["position"] == 1 and i == 2)
assert view.describe(spot).startswith("“dog”, after layer 1"), view.describe(spot)
view._seek(1, 1); assert shell.word_light.found.word == "dog" and view.moment.position == 1
view.mode.setCurrentText("one layer's step"); view.slider.setValue(0); view.canvas.grab()
assert view._drawn[0][0].layer == 0 and "“dog”" in view.note.text()
a, b, trail, i = max(view._pieces[:-1], key=lambda p: (p[1] - p[0]).manhattanLength())
QTest.mouseClick(view.canvas, Qt.MouseButton.LeftButton, pos=((a + b) / 2).toPoint())
job(); text = shell.dossier.text.toPlainText()
assert shell.dossier.part == view._picked and "“dog”, against the average word" in text, text
view.mode.setCurrentText("vectors at one layer"); view.canvas.grab(); assert len(view._lines) == 2
view.mode.setCurrentIndex(0); view.word_edit.clear()
assert view.typed is None and view.moment is None
shell.generate_spin.setValue(0)
first = run("abc")

# vectors: both pictures, turning them, and going to a clicked point
tab("Vectors")
assert shell.renderer.paused and not shell.view_bar.isEnabled()
view = shell.vectors
assert len(view._lines) == 3 and len(view._lines[2]["points"]) == 3
view.canvas.grab()
spot, line, i = next(s for s in view._spots if s[1]["position"] == 1 and s[2] == 1)
assert "token 2" in view.describe(spot) and "similar" in view.describe(spot)
# trails: what moved the vector, on the path and one layer by itself
drawn_trails = lambda: view._drawn
wait(lambda: len(drawn_trails()) == 2 and not shell.job_running, "no trails")
view.canvas.grab()
assert len(view._pieces) == 2 * 9                       # 8 parts and the rest, twice
view.mode.setCurrentText("one layer's step"); view.canvas.grab()
assert len(view._drawn) == 1 and not view.scale.isEnabled() and "make up" in view.note.text()

a, b, trail, i = max(view._pieces[:-1], key=lambda p: (p[1] - p[0]).manhattanLength())
middle = (a + b) / 2
assert "of the layer's step" in view.describe(middle), view.describe(middle)
QTest.mouseClick(view.canvas, Qt.MouseButton.LeftButton, pos=middle.toPoint())
kind, layer, index = view._picked
assert (shell.graph.selected[1], shell.graph.selected[2]) == (layer, index)
assert shell.tabs.currentWidget() is view.widget and shell.inspector.current_hit is not None

# the dossier of the clicked part: looks at once, measures on request, tests by silencing
file = shell.dossier
assert file.part == (kind, layer, index) and file.in_front
job(); text = file.text.toPlainText()
assert "In “abc”" in text and "of what the layer did" in text and "Sample words" not in text, text
assert not file.measure_button.isHidden()
click(file.measure_button); job(); wait(lambda: not file._waiting, "not looked again"); job()
text = file.text.toPlainText()
assert file.measure_button.isHidden() and shell.roles.current() is not None
assert ("Sample words" if kind == "ffn" else "attention rests") in text, text
click(file.silence_button); job()
assert file.test.position == 2 and "If it is silent" in file.text.toPlainText()
assert not first.edits and not shell.patch_table.surgeries           # nothing was edited
other = (kind, 1 - layer, index)
shell._on_pick(shell.graph.hit_of(RowKind.FFN if kind == "ffn" else RowKind.HEAD, *other[1:]))
assert file.part == other and file.test is None
job(); assert file.row is not None
shell._on_pick(None); assert file.part == other                       # it stays readable
view.count.setValue(0); view.canvas.grab(); assert not view._pieces and view.missing is None
view.count.setValue(8)

# a token that has only begun: the step shown is the last finished token's
at = lambda: (shell.last_point.token_pos, shell.last_point.layer)
shell.prompt_edit.setText("abc"); click(shell.start_button); settle()
shell._run_to_token(2); wait(lambda: at() == (2, -1) and not shell._pending, "not at token 3")
tab("Vectors"); wait(lambda: view._drawn and not shell.job_running, "no step shown")
live = shell.playback.live
assert not live.complete(2) and view.moment.position == 1 and "last finished" in view.note.text()
assert view.slider.value() == 1 and view.layer_label.text() == "1"
assert view.slider.width() == 280
view.say("layer 1 of 2"); assert view._empty() == "layer 1 of 2"; view.say("")
view.canvas.grab(); view.slider.setValue(0)
assert at() == (1, 0) and view._drawn[0][0].layer == 0 and view.layer_label.text() == "0"
shell.playback.seek(len(live) - 1)
view.mode.setCurrentIndex(0)                        # the paths follow the timeline itself
assert view.moment.position == 2 and view.slider.value() == 0
view.slider.setValue(1)
assert at() == (1, 1) and view.slider.value() == 1
shell.playback.go_live(); shell._next_token(); wait(lambda: not shell._pending, "did not go on")
shell.playback.show(first); shell.playback.seek(len(first) - 1)
view.canvas.grab()
spot, line, i = next(s for s in view._spots if s[1]["position"] == 1 and s[2] == 1)
view._seek(1, 0)
assert (shell.last_point.token_pos, shell.last_point.layer) == (1, 0)
assert len(view._lines) == 2 and len(view._lines[1]["points"]) == 2
view.slider.setValue(1)
assert shell.last_point.layer == 1
shell.playback.seek(len(first) - 1)
view.mode.setCurrentText("vectors at one layer")
assert sum(l["layers"] is None for l in view._lines) == 3      # word directions
turn = view._turn
QTest.mousePress(view.canvas, Qt.MouseButton.LeftButton, pos=view.canvas.rect().center())
QTest.mouseMove(view.canvas, view.canvas.rect().center() + QPointF(40, 9).toPoint())
QTest.mouseRelease(view.canvas, Qt.MouseButton.LeftButton)
view.canvas.grab()

# words by layer are worked out when the tab is opened; a click goes there
tab("Words by layer"); job()
table = shell.words.table
assert (table.rowCount(), table.columnCount()) == (2, 3) and sorted(first.words) == [0, 1, 2]
assert first.words[2][-1][0][0] == first.top[2][0][1]
shell.words.table.cellClicked.emit(1, 0)
assert (shell.last_point.token_pos, shell.last_point.layer) == (0, 0)
shell.playback.seek(len(first) - 1)

# attention: all heads, then one
tab("Attention")
view = shell.attention
view.canvas.grab()
assert view.maps.shape == (4, 3, 3) and len(view._boxes) == 4
assert np.allclose(np.nansum(view.maps, axis=2), 1, atol=1e-5)
view.clicked(view._boxes[2].center()); view.canvas.grab()
assert view.head == 2 and "head 2" in view.describe(view._boxes[0].center())
view.clicked(QPointF(2, 2)); assert view.head is None

# latent space: opens with the starter list; own lists, files, comparing
tab("Latent space")
space = shell.latent
def drawn():
    # a real event loop: qWait keeps the GIL from the worker's many short steps
    from PySide6.QtCore import QEventLoop, QTimer
    loop, timer, end = QEventLoop(), QTimer(), time.monotonic() + 20
    timer.timeout.connect(lambda: loop.quit() if not shell.job_running
                          or time.monotonic() > end else None)
    timer.start(5); loop.exec(); timer.stop()
    assert not shell.job_running and len(space._points) == len(space.found.words)
    space.canvas.grab()
drawn()
assert "wide" in space.found.words and "food" in space.found.words
space.edit_a.setText("wide"); space.edit_b.setText("food")
click(space.compare_button)
assert "closeness" in space.result.text() and space.table.rowCount() == 50
import pathlib
listed = pathlib.Path(sys.argv[2]) / "mine.txt"
listed.write_text("x: ab, ba, aab\\ny: cd, dc, ccd, hot dog\\n", encoding="utf-8")
space.load(str(listed)); drawn()
assert space.found.words == ["ab", "ba", "aab", "cd", "dc", "ccd", "hot dog"]
assert space.groups.count() == 2 and space.word_a == ""
spot = QPointF(*space._spots[3])
space.clicked(spot)
assert space.word_a == "cd" and "similar" not in space.describe(QPointF(-99, -99))
assert space.describe(spot).startswith("cd  (y)")
space.table.cellClicked.emit(0, 0)
assert space.word_b == space.table.item(0, 0).text() and "similar" in space.result.text()
space.edit_a.setText("ab"); space.edit_b.setText("new")      # not in the list yet
click(space.compare_button); drawn()
assert space.found.words[-1] == "new" and (space.word_a, space.word_b) == ("ab", "new")
assert "added: new" in space.words.toPlainText()
space.layer.setValue(0); space.refresh(); drawn()
assert 0 in space._maps
space.color.setCurrentIndex(1); space.mode.setCurrentIndex(1); drawn()
assert space._points.shape == (8, 3)
space.dragged(QPointF(9, 9)); space.zoomed(120); space.canvas.grab()
space.words.setPlainText(" , "); click(space.show_button)
assert "empty" in space.message.text() and not shell.job_running

# layers & heads: measured on opening; layers, heads, kinds of words
tab("Layers && heads")
roles = shell.roles
def measured():
    from PySide6.QtCore import QEventLoop, QTimer
    loop, timer, end = QEventLoop(), QTimer(), time.monotonic() + 20
    timer.timeout.connect(lambda: loop.quit() if not shell.job_running
                          or time.monotonic() > end else None)
    timer.start(5); loop.exec(); timer.stop()
    assert not shell.job_running and roles.found is not None, roles.message.text()
measured()
roles.canvas.grab()
assert roles.group.count() == 13 and "whole model" in roles.text.text()
roles.clicked(roles._heads[1, 2].center())
assert (roles.layer, roles.head) == (1, 2) and "Layer 1 head 2" in roles.text.text()
assert "layer 1 head 2" in roles.describe(roles._heads[1, 2].center())
roles.group.setCurrentIndex(roles.group.findData("animals")); roles.canvas.grab()
assert "animals" in roles.describe(roles._heads[1, 2].center())
click(roles.fly_button)
assert shell.tabs.currentWidget() is shell.viewport
assert (shell.inspector.current_hit.layer, shell.inspector.current_hit.index[0]) == (1, 2)
tab("Layers && heads")
assert not shell.job_running                    # not measured again
roles.clicked(roles._rows[0].topLeft() + QPointF(5, 1))
assert (roles.layer, roles.head) == (0, None) and "Layer 0" in roles.text.text()
from tensortrace.analysis.roles import NeuronRole
roles.found.neurons.insert(0, NeuronRole(1, 3, "animals", 1.0, ["dog"]))
roles.choose(None)
roles._clicked(roles.list.item(0))
assert (shell.inspector.current_hit.layer, shell.inspector.current_hit.index[0]) == (1, 3)
tab("Latent space")

# a word lit up in the 3-D scene, from the tab or the box above the scene
light, graph = shell.word_light, shell.graph
space.edit_a.setText("ab"); click(space.model_button); drawn()
assert shell.tabs.currentWidget() is shell.viewport and light.on and graph.word_shown
assert light.found.word == "ab" and light.list.count() and graph.drawn_arcs() == []
assert "ab" in shell.color_combo.currentText()
kind, layer, index = light.list.item(0).data(Qt.ItemDataRole.UserRole)
light._clicked(light.list.item(0))
assert shell.inspector.current_hit.layer == layer
assert shell.inspector.current_hit.index[0] == index
usual = light.found.usual
light.edit.setText(" cd "); light.edit.returnPressed.emit(); drawn()
assert light.found.word == "cd" and light.found.usual is usual
shown = {k: v.copy() for k, v in graph.diff_values.items()}
shell.playback.seek(3); shell.playback.seek(9); shell._clear_scene()     # it outlives moments and runs
assert graph.word_shown and all(np.array_equal(v, shown[k])
                                for k, v in graph.diff_values.items())
light.clear_action.trigger()
assert not light.on and not graph.word_shown and not graph.diff_mode
shell.color_combo.setCurrentIndex(shell.color_combo.findData("word"))
assert light.on and graph.word_shown

# anything that moves the camera comes back to the model
shell._visit(1, "ffn", 0, 3)
assert shell.tabs.currentIndex() == 0 and not shell.renderer.paused

# surgeon: compare two sets, look at the parts, map the first pair
tab("Tensor Surgeon")
desk, panel = shell.surgeon, shell.surgeon.panel
assert not panel.chat.isEnabled() and not panel.remove_button.isEnabled()
click(panel.study_button); assert "at least one" in panel.message.text()
panel.prompts["A"].setPlainText("abc\\ndea\\nbca")
panel.prompts["B"].setPlainText("xyz\\nzyw\\nwxx")
click(panel.study_button); assert shell.job_running
click(shell.start_button); assert shell.playback.live is live            # refused while busy
wait(lambda: panel.writers.rowCount(), "no writers"); job()
panel.chart.canvas.grab()
panel.chart.clicked(QPointF(panel.chart.canvas.width() - 10, 50)); job()
assert panel.layer.value() == 1 and panel.writers.rowCount()
click(panel.map_button); job()
assert shell.playback.diff is panel.map.diff and panel.map.values.shape == (2, 3)
panel.map.canvas.grab()
tab("Vectors"); shell.vectors.mode.setCurrentIndex(0)
assert any(l["a_side"] for l in shell.vectors._lines)
shell.vectors.canvas.grab()
tab("Tensor Surgeon")
panel.map.clicked(panel.map._box().center())
assert shell.tabs.currentIndex() == 0 and shell.playback.diff is not None
tab("Tensor Surgeon")

# search for the best settings by itself
from tensortrace.exec import BatchRunner, generate
ids = generate(BatchRunner(shell.gguf, shell.tokenizer), [shell.tokenizer.encode("xyz")], 3)[0][0]
ask, before = desk.dialog, panel.done.count()
click(panel.search_button); assert ask.dialog.isVisible()
click(ask.start_button); assert "must not say" in ask.message.text()
ask.avoid.setText("not there"); click(ask.start_button); job()
assert "already are" in panel.message.text() and not ask.dialog.isVisible()
ask.avoid.setText(shell.tokenizer.decode(ids[:1])); ask.keep.setValue(0); ask.trials.setValue(6)
ask.guard.setPlainText("cab"); panel.count.setValue(3)
click(panel.search_button); click(ask.start_button); job()
assert panel.tries.rowCount() == 6 and "best of 6" in panel.message.text(), panel.message.text()
at = desk._tries[3].setting
panel.tries.cellClicked.emit(3, 0); job()
assert (panel.layer.value(), panel.strength.value()) == (at.layer, round(at.strength * 100))
assert panel.done.count() == before                             # nothing is changed yet
panel.first.setValue(0); panel.last.setValue(shell.desc.n_layers - 1)
tab("Tensor Surgeon")

# operate, test, run with it, save it, undo it
panel.strength.setValue(300)
click(panel.remove_button); job()
assert len(shell.patch_table.surgeries) == 1 and panel.done.count() == 1
panel.pages.setCurrentIndex(0)
panel.writers.selectRow(0)
click(panel.scale_button); job()
assert len(shell.patch_table.surgeries) == 2
panel.count.setValue(3)
click(panel.test_button); job()
assert panel.trials.rowCount() == 6, panel.message.text()
edited = run("abc")
assert len(edited.edits) == 2 and edited.edits[0].startswith("Surgery: ")
assert not np.allclose(edited.logits(2), first.logits(2))
shell.playback.show(first); shell.playback.seek(len(first) - 1)
shell._trace_prediction()                       # made with other weights
assert not first.explanations and "same surgeries" in shell._status_text()
desk.export(sys.argv[2] + "/new.gguf"); job()
assert "wrote" in panel.message.text(), panel.message.text()
with GGUFFile(sys.argv[2] + "/new.gguf") as copy:
    assert len(copy.tensor_infos) == len(shell.gguf.tensor_infos)
desk.export(sys.argv[1]); job()
assert "never overwritten" in panel.message.text()
click(panel.undo_button); assert len(shell.patch_table.surgeries) == 1
click(panel.clear_button); assert shell.patch_table.is_clean()
assert np.array_equal(run("abc").logits(2), first.logits(2))
shell.generate_spin.setValue(4)
shell.temperature_spin.setValue(2.0)            # new tokens are drawn, and drawn anew
drawn = {tuple(t for _, t in run("abc").tokens) for _ in range(4)}
shell.temperature_spin.setValue(0); shell.generate_spin.setValue(0)
assert len(drawn) > 1, drawn

# replay & diff works on the worker; its button stops it meanwhile
from tensortrace.edits import EditOp, EditRecord, EditScope, Lifetime
shell.playback.show(first)
def zero(stream): return EditRecord(stream, (0,), EditOp.SET, 50.0, EditScope.ACTIVATION,
                                    Lifetime.SESSION, "x", shell.last_point)
shell.ledger.commit(zero("residual"))
click(shell.edit_tools.replay_diff_button)
wait(lambda: shell.job_running, "the comparison to start")
assert "Stop" in shell.edit_tools.replay_diff_button.text()
job()
assert "Replay" in shell.edit_tools.replay_diff_button.text() and shell.graph.diff_mode, shell._status_text()
click(shell.edit_tools.replay_diff_button); wait(lambda: shell.job_running, "a second comparison")
shell.controller.stop_job.set(); job()
assert "Replay" in shell.edit_tools.replay_diff_button.text()
shell._undo_edit()
shell.edit_tools.rule_condition.setText("True"); shell.edit_tools.rule_op.setCurrentText("Scale")
shell.edit_tools.rule_value.setText("abc"); shell.edit_tools.add_rule()      # was taken as 0
assert not shell.rule_engine.rules and "enter a value" in shell._status_text()

# another model, compared layer by layer and drawn in one space
shell.tabs.setCurrentWidget(shell.common.widget)
assert not shell.common.words_button.isEnabled()
def compared():        # as in drawn(): a long job needs an event loop
    from PySide6.QtCore import QEventLoop, QTimer
    loop, timer = QEventLoop(), QTimer()
    timer.timeout.connect(lambda: shell.job_running or loop.quit())
    timer.start(20); QTimer.singleShot(30000, loop.quit); loop.exec()
    assert not shell.job_running, "the comparison did not end"
shell.common.open(sys.argv[3]); compared()
common = shell.common
assert common.found.relations.shape == (3, 2), common.message.text()
assert common.points.shape == (2 * len(common.drawn), 2) and "translated" in common.report.text()
settle(); common.grid.canvas.grab()             # drawn, so that its area is known
area = common.grid._area
common.grid.clicked(area.bottomLeft() + QPointF(2, -2)); compared()
assert common.shown.depths == (0, 0), common.message.text()
assert common.grid.describe(area.center()) and common.shared.describe(QPointF(*common.shared._spots[0]))
common.open(sys.argv[2] + "/none.gguf"); compared()
assert "none.gguf" in common.message.text() and common.found is not None

# a job can be stopped, and closing during one is safe
panel.count.setValue(40)
desk._job("sleeping", lambda progress, stop: [time.sleep(.01) for _ in iter(stop, True)],
          lambda result: desk.say("ended"))
click(panel.stop_button); job(); assert panel.message.text() == "ended"
print("SHELL-OK", flush=True)
os._exit(0)
"""


def _run_script(script: str, *args, scale: str = "1") -> None:
    import subprocess
    import sys

    result = subprocess.run(
        [sys.executable, "-c", script, *map(str, args)],
        env={**os.environ, "QT_QPA_PLATFORM": "offscreen",
             "QT_SCALE_FACTOR": scale},
        capture_output=True, text=True, timeout=60)
    assert "SHELL-OK" in result.stdout, result.stderr[-3000:]
    assert "Traceback" not in result.stderr, result.stderr[-3000:]


@pytest.mark.parametrize("scale", ["1", "2"])
def test_shell_end_to_end(llama_model_path: Path, scale: str) -> None:
    """Drive the real window with mouse clicks, worker thread included."""
    _run_script(_SHELL_SCRIPT, llama_model_path, scale=scale)


def test_recordings_end_to_end(llama_model_path: Path, tmp_path: Path) -> None:
    """Record, scrub, replay, trace, save, open and compare in the real window."""
    _run_script(_RECORDING_SCRIPT, llama_model_path, tmp_path)


def test_tabs_end_to_end(llama_model_path: Path, qwen3_style_model_path: Path,
                         tmp_path: Path) -> None:
    """Every tab above the scene, and a whole operation in the Tensor Surgeon."""
    _run_script(_TABS_SCRIPT, llama_model_path, tmp_path, qwen3_style_model_path)


_CONCEPTS_SCRIPT = _TABS_SCRIPT.split("assert [shell.tabs.tabText")[0] + """
desk = shell.concepts
shell.generate_spin.setValue(0)
tab("Concepts")                                 # nothing lies beside the model
assert "none lies beside" in desk.message.text() and not desk.read_button.isEnabled()
desk.open_set(sys.argv[2] + "/nothing")
assert "not a concept set" in desk.message.text()
desk.open_set(sys.argv[2] + "/set")
desk.prompt.setText("abcd")
click(desk.read_button); job(); job()
fewer = len(desk.rows)
assert not any(desk.triggers.always_on(a.layer, a.index) for a in desk.rows)
click(desk.common); job()
assert len(desk.rows) > fewer
assert desk.run is not None and desk.tokens.count() == 4, desk.message.text()
assert desk.table.rowCount() == len(desk.rows) > 3 and "next word" in desk.message.text()
assert all(desk.table.item(n, 5).text() for n in range(desk.table.rowCount()))
sizes = [a.size for a in desk.rows]
assert sizes == sorted(sizes, reverse=True)
desk.order.setCurrentIndex(1); job()
pushes = [abs(a.push) for a in desk.rows]
assert pushes == sorted(pushes, reverse=True)
desk.layer.setCurrentIndex(2); job()
assert {a.layer for a in desk.rows} == {1} and "this layer" in desk.fit.text()
desk.tokens.setCurrentRow(1); job()
assert desk.rows == sorted(desk.run.active[1][1], key=lambda a: -abs(a.push))
desk.tokens.setCurrentRow(3); job()

# a change and its result, then the layer in the scene
assert not desk.test_button.isEnabled()
desk.table.selectRow(0)
name = desk.rows[0].name
click(desk.test_button); job()
assert desk.answers.rowCount() == 1 and desk.answers.item(0, 0).text() == name + " off"
desk.factor.setValue(1); click(desk.test_button); job()
before, after = desk.answers.item(0, 2).text().split(" → ")
assert before == after and desk.answers.item(0, 4).text() == desk.answers.item(0, 5).text()
click(desk.fly_button)
assert shell.tabs.currentWidget() is shell.viewport
print("SHELL-OK", flush=True)
os._exit(0)
"""


def test_concepts_end_to_end(llama_model_path: Path, tmp_path: Path) -> None:
    """Open a set, read a prompt, change a concept and see the layer."""
    from test_concepts import make_set
    from tensortrace.exec import ModelDesc

    folder = tmp_path / "own"               # not beside the model
    folder.mkdir()
    with GGUFFile(llama_model_path) as gguf:
        make_set(folder / "set", ModelDesc.from_gguf(gguf))
    (folder / "nothing").mkdir()
    _run_script(_CONCEPTS_SCRIPT, llama_model_path, folder)


_CIRCUIT_SCRIPT = _TABS_SCRIPT.split("assert [shell.tabs.tabText")[0] + """
desk = shell.circuit
shell.generate_spin.setValue(0)
tab("Circuit")
assert "Concepts" in desk.message.text() and not desk.trace_button.isEnabled()
shell.concepts.open_set(sys.argv[2] + "/set")
desk.sync()
assert desk.message.text() == "Press Trace"
desk.prompt.setText("abcd")
desk.count.setValue(12)
click(desk.trace_button); job()
found = desk.found
assert found is not None, desk.message.text()
assert "no concept explains" in desk.message.text() and shell.concepts.triggers is not None
desk.canvas.repaint()

# every part has a place, inside the drawing, and later layers lie higher
assert len(desk.places) == len(found.nodes) == 13
room = desk.canvas.rect()
assert all(room.contains(p.toRect()) for p in desk.places)
for e in found.edges:
    assert desk.places[e.source].center().y() > desk.places[e.target].center().y()

# a click describes a part; its test agrees with the concept's own token being everywhere
which = [i for i, n in enumerate(found.nodes) if n.kind == "concept"]
def press(i):
    QTest.mouseClick(desk.canvas, Qt.MouseButton.LeftButton, pos=desk.places[i].center().toPoint())
press(which[0])
assert desk.chosen == [which[0]] and found.nodes[which[0]].name in desk.text.text()
assert "without it" in desk.describe(desk.places[which[0]].center())
click(desk.test_button); job()
assert "Without this concept" in desk.text.text()
desk.add.setChecked(True)
press(which[1])
assert desk.chosen == which[:2] and "Selected" in desk.text.text()
press(0)
assert not desk.fly_button.isEnabled()          # the answer lies in no layer
press(0)
click(desk.fly_button)
assert shell.tabs.currentWidget() is shell.viewport
tab("Circuit")
desk.add.setChecked(False)
desk.text.linkActivated.emit(str(which[1]))
assert desk.chosen == [which[1]]

# the chosen concept goes to the Tensor Surgeon and becomes an edit of the weights
name = found.nodes[which[1]].name
click(desk.edit_button)
surgeon, panel = shell.surgeon, shell.surgeon.panel
assert shell.tabs.currentWidget() is panel.widget and panel.prompts["B"].toPlainText() == "abcd"
assert panel.concepts.rowCount() == 1 and panel.concepts.item(0, 0).text() == name
click(panel.scale_button); job()
assert panel.done.count() == 1 and name in panel.done.item(0).text(), panel.message.text()
click(panel.undo_button)

# comparing two sets lists concepts, and several change together
panel.prompts["A"].setPlainText("abab\\nabba\\nbaab")
panel.prompts["B"].setPlainText("cdcd\\ncddc\\ndccd")
click(panel.concepts_button); job()
assert panel.concepts.rowCount() > 2 and "separate the sets" in panel.message.text()
panel.concepts.selectRow(0)
panel.factor.setValue(2)
click(panel.scale_button); job()
assert "by 2" in panel.done.item(0).text(), panel.message.text()
click(panel.test_button); job()
assert panel.trials.rowCount() == 6
tab("Circuit")

desk.against.setText("a")
click(desk.trace_button); job()
assert "instead of" in desk.message.text() or "same token" in desk.message.text()
print("SHELL-OK", flush=True)
os._exit(0)
"""


def test_circuit_end_to_end(llama_model_path: Path, tmp_path: Path) -> None:
    """Trace a prompt, look at its parts, switch one off and see its layer."""
    from test_concepts import make_set
    from tensortrace.exec import ModelDesc

    with GGUFFile(llama_model_path) as gguf:
        make_set(tmp_path / "set", ModelDesc.from_gguf(gguf))
    _run_script(_CIRCUIT_SCRIPT, llama_model_path, tmp_path)


_EDIT_TOOLS_SCRIPT = _SHELL_SCRIPT.split("# text entry -> chips")[0] + """
from PySide6.QtWidgets import QPushButton
from tensortrace.scene import RowKind
tools = shell.edit_tools
buttons = {b.text(): b for b in tools.widget.findChildren(QPushButton)}
clears = [b for b in tools.widget.findChildren(QPushButton) if b.text() == "Clear"]

# a breakpoint stops a long run, until it is cleared
click(buttons["Add"]); assert "at least one field" in shell._status_text()
shell.prompt_edit.setText("abc"); shell.generate_spin.setValue(0)
click(shell.start_button); settle()
tools.bp_layer.setText("1"); click(buttons["Add"])
assert tools.bp_list.count() == 1
click(shell.continue_button); settle()
assert "stopped at" in shell._status_text() and shell.last_point.layer == 1
for clear in clears:
    click(clear)
assert tools.bp_list.count() == 0
click(shell.continue_button); settle()
assert shell._finished

# mark, apply and forget a chain
click(buttons["Mark selection"]); assert "click a sphere" in shell._status_text()
shell._on_pick(shell.graph.hit_of(RowKind.FFN, 0, 7))
shell.inspector.value_edit.setText("0"); click(buttons["Mark selection"])
assert tools.chain_list.count() == 1 == len(tools.chain.links)
click(buttons["Apply chain"])
assert "chain applied: 1" in shell._status_text() and len(shell.ledger) == 1
for clear in clears:
    click(clear)
assert tools.chain_list.count() == 0 and not tools.chain.links and len(shell.ledger) == 1

# both branches are replayed from a job that the window's thread starts
asked, replay_both = [], tools.replay_both
tools.replay_both = lambda point: (asked.append(threading.current_thread()), replay_both(point))
click(tools.replay_diff_button); wait(lambda: asked, "no checkpoint")
wait(lambda: not shell.job_running, "the comparison did not end")
assert asked == [threading.main_thread()] and shell.graph.diff_mode, shell._status_text()
shell.intervention_log = []             # nothing to write on closing
shell.close(); print("SHELL-OK", flush=True)
"""


def test_edit_tools_end_to_end(llama_model_path: Path) -> None:
    """Breakpoints, an edit chain and Replay & diff, by their buttons."""
    _run_script(_EDIT_TOOLS_SCRIPT, llama_model_path)


def test_garbage_is_collected_only_by_the_window(llama_model_path: Path) -> None:
    """The worker once deleted a VTK object during a drawing, and both waited forever."""
    import gc
    import threading

    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

    QApplication.instance() or QApplication([])
    shell = TensorTraceShell(str(llama_model_path), tokenizer_choice="char")
    where: list[int] = []

    def note(phase, info):
        where.append(threading.get_ident())
    gc.callbacks.append(note)
    try:
        def litter():
            for _ in range(20000):
                loop: list = []
                loop.append(loop)
        worker = threading.Thread(target=litter)
        worker.start()
        worker.join()
        assert not where
        QTest.qWait(300)
        assert where and set(where) == {threading.get_ident()}
    finally:
        gc.callbacks.remove(note)
        shell.close()
    assert gc.isenabled()
