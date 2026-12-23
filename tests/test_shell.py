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

from tensortrace.exec import CharTokenizer, OpType
from tensortrace.gguf import GGUFFile
from tensortrace.ui.shell import ExecutionController, TensorTraceShell

VOCAB = 64


def test_controller_drives_stepper_one_event_at_a_time(llama_model_path: Path) -> None:
    from PySide6.QtCore import QCoreApplication

    app = QCoreApplication.instance() or QCoreApplication([])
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
    from PySide6.QtCore import QCoreApplication

    QCoreApplication.instance() or QCoreApplication([])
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
    if os.environ.get("QT_QPA_PLATFORM") == "offscreen":
        pytest.skip("offscreen platform has no OpenGL widget; run this test "
                    "on a desktop session")
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    shell = TensorTraceShell(str(llama_model_path), prompt="a",
                             tokenizer_choice="char")
    try:
        assert shell.desc.n_layers == 2
        assert shell.over_button.text() == "Step Over (F10)"
        assert shell.inspector is not None
        assert shell.bp_list.count() == 0
        # step a few events through the real signal path
        shell.prompt_edit.setText("a")
        shell._send("start", ("a", 0))
        for _ in range(20):
            app.processEvents()
        shell._send("step_over")
        for _ in range(20):
            app.processEvents()
        assert shell.step_count >= 1
    finally:
        shell.close()
