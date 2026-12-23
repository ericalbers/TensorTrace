"""Interactive shell (phase 7): Qt window, worker-thread executor, docks.

The shell embeds the phase-6 PyVista scene via ``pyvistaqt.QtInteractor`` and
wraps it in a desktop-debugger layout:

- central viewport (scene + HUD + fly controls + click-to-inspect)
- right dock: the inspector panel (tensor, quant layout, values, raw bytes)
- bottom dock: prompt box, step controls (over/into/out/continue), breakpoint
  editor/list, and the token strip
- an :class:`ExecutionController` living in a worker QThread — the UI sends
  commands through a queued signal and receives one ``StepEvent`` at a time,
  at the user's pace (spec section 6: the UI pulls, never the executor)

Keyboard: **F10** step over, **F11** step into, **Shift+F11** step out,
**F5** continue, plus the WASD/EQ fly keys in the viewport.
"""

from __future__ import annotations

from tensortrace.exec import (
    Breakpoint,
    BreakpointManager,
    CharTokenizer,
    ExecutionStepper,
    LlamaCppTokenizer,
)
from tensortrace.exec.events import ExecPoint, OpType, StepEvent
from tensortrace.edits import EditLedger, PatchTable
from tensortrace.gguf import GGUFFile
from tensortrace.scene import SceneGraph, SceneRenderer, SpherePicker

from .inspector import InspectorPanel, build_edit

try:
    from PySide6.QtCore import QObject, Qt, QThread, Signal, Slot
    from PySide6.QtWidgets import (
        QApplication, QDockWidget, QHBoxLayout, QLabel, QLineEdit, QListWidget,
        QMainWindow, QPushButton, QVBoxLayout, QWidget,
    )
    _QT_AVAILABLE = True
except ImportError:  # pragma: no cover - Qt is optional at import time
    _QT_AVAILABLE = False


class ExecutionController(QObject):
    """Worker-thread side of the executor.

    Move it to a ``QThread`` and send commands via :attr:`command`; it pulls
    exactly the events the UI asked for — the stepper never runs ahead of the
    viewer.
    """

    event_ready = Signal(object)
    stream_finished = Signal()
    error = Signal(str)
    command = Signal(str, object)

    def __init__(self, gguf: GGUFFile, tokenizer,
                 patch_table: PatchTable | None = None) -> None:
        super().__init__()
        self.stepper = ExecutionStepper(gguf, tokenizer, patch_table=patch_table)
        self.breakpoints = BreakpointManager()
        self.command.connect(self._dispatch)

    # ------------------------------------------------------------ commands

    @Slot(str, object)
    def _dispatch(self, name: str, payload=None) -> None:
        try:
            if name == "start":
                prompt, max_new_tokens = payload
                self.stepper.start(str(prompt), max_new_tokens=int(max_new_tokens))
                self._emit_next()
            elif name == "step_over":
                self._emit_next()
            elif name == "step_into":
                events = self.stepper.step_into()
                if not events:
                    self.stream_finished.emit()
                for ev in events:
                    self.event_ready.emit(ev)
            elif name == "step_out":
                ev = self.stepper.step_out()
                self.event_ready.emit(ev) if ev is not None else self.stream_finished.emit()
            elif name == "continue_until":
                ev = self.stepper.continue_until(self.breakpoints)
                self.event_ready.emit(ev) if ev is not None else self.stream_finished.emit()
            elif name == "add_breakpoint":
                self.breakpoints.add(Breakpoint(
                    layer=payload.get("layer"),
                    tensor_pattern=payload.get("tensor_pattern") or None,
                    token_pos=payload.get("token_pos"),
                    condition=payload.get("condition") or None,
                    label=payload.get("label", ""),
                ))
            elif name == "clear_breakpoints":
                self.breakpoints.clear()
            else:
                self.error.emit(f"unknown command {name!r}")
        except Exception as exc:
            self.error.emit(str(exc))

    def _emit_next(self) -> None:
        ev = self.stepper.step_over()
        self.event_ready.emit(ev) if ev is not None else self.stream_finished.emit()


class TensorTraceShell:
    """The main Qt window."""

    def __init__(self, model_path: str, prompt: str = "",
                 tokenizer_choice: str = "auto") -> None:
        if not _QT_AVAILABLE:
            raise ImportError("PySide6 is required for the shell; install it with "
                              "pip install 'tensortrace[viz]'")

        self.app = QApplication.instance() or QApplication([])
        self.gguf = GGUFFile(model_path)
        from tensortrace.exec import ModelDesc
        self.desc = ModelDesc.from_gguf(self.gguf)
        self.graph = SceneGraph(self.desc)

        # -- central viewport ------------------------------------------------
        self._window = QMainWindow()
        from pyvistaqt import QtInteractor
        self.viewport = QtInteractor(self._window)
        self.renderer = SceneRenderer(self.graph, plotter=self.viewport,
                                      off_screen=False)
        self.renderer.enable_hud(self.gguf)
        self.renderer.enable_fly_controls()
        self.picker = SpherePicker(self.renderer, on_pick=self._on_pick)
        self.picker.enable()
        self._window.setCentralWidget(self.viewport)

        # -- edit layer (Part II): patch table + ledger ----------------------
        self.patch_table = PatchTable()
        self.ledger = EditLedger(self.patch_table)
        self.shapes = {name: info.shape
                       for name, info in self.gguf.tensor_infos.items()}
        self.last_point = ExecPoint(-1, OpType.EMBED_LOOKUP, 0)

        # -- tokenizer ---------------------------------------------------------
        self.tokenizer = self._make_tokenizer(model_path, tokenizer_choice)

        # -- inspector dock -----------------------------------------------------
        self.inspector = InspectorPanel(self.gguf)
        self.inspector.on_apply = self._apply_edit
        self.inspector.on_undo = self._undo_edit
        self.inspector.on_redo = self._redo_edit
        self.inspector.on_revert = self._revert_edits
        inspector_dock = QDockWidget("Inspector", self._window)
        inspector_dock.setWidget(self.inspector.widget)
        inspector_dock.setFeatures(QDockWidget.DockWidgetFeature.DockWidgetMovable |
                                   QDockWidget.DockWidgetFeature.DockWidgetFloatable)
        self._window.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, inspector_dock)

        # -- control dock ---------------------------------------------------------
        controls = QWidget()
        layout = QVBoxLayout(controls)

        prompt_row = QHBoxLayout()
        prompt_row.addWidget(QLabel("Prompt:"))
        self.prompt_edit = QLineEdit(prompt)
        self.prompt_edit.setPlaceholderText("enter text, then press Start")
        prompt_row.addWidget(self.prompt_edit)
        self.start_button = QPushButton("Start")
        self.start_button.clicked.connect(self._start)
        prompt_row.addWidget(self.start_button)
        layout.addLayout(prompt_row)

        step_row = QHBoxLayout()
        self.over_button = QPushButton("Step Over (F10)")
        self.into_button = QPushButton("Step Into (F11)")
        self.out_button = QPushButton("Step Out (Shift+F11)")
        self.continue_button = QPushButton("Continue (F5)")
        for button in (self.over_button, self.into_button,
                       self.out_button, self.continue_button):
            step_row.addWidget(button)
        self.over_button.clicked.connect(self._step_over)
        self.into_button.clicked.connect(self._step_into)
        self.out_button.clicked.connect(self._step_out)
        self.continue_button.clicked.connect(self._continue)
        layout.addLayout(step_row)

        bp_row = QHBoxLayout()
        self.bp_layer = QLineEdit(); self.bp_layer.setPlaceholderText("layer")
        self.bp_tensor = QLineEdit(); self.bp_tensor.setPlaceholderText("tensor regex")
        self.bp_token = QLineEdit(); self.bp_token.setPlaceholderText("token")
        self.bp_condition = QLineEdit()
        self.bp_condition.setPlaceholderText("condition, e.g. values.max() > 0.3")
        for widget in (self.bp_layer, self.bp_tensor, self.bp_token, self.bp_condition):
            widget.setMaximumWidth(190)
            bp_row.addWidget(widget)
        add_bp = QPushButton("Add")
        add_bp.clicked.connect(self._add_breakpoint)
        bp_row.addWidget(add_bp)
        clear_bp = QPushButton("Clear")
        clear_bp.clicked.connect(self._clear_breakpoints)
        bp_row.addWidget(clear_bp)
        layout.addLayout(bp_row)

        self.bp_list = QListWidget()
        self.bp_list.setMaximumHeight(72)
        layout.addWidget(self.bp_list)

        self.token_strip = QLabel("token strip: —")
        self.token_strip.setStyleSheet("font-family: monospace;")
        layout.addWidget(self.token_strip)

        controls_dock = QDockWidget("Controls", self._window)
        controls_dock.setWidget(controls)
        self._window.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, controls_dock)

        # -- worker thread --------------------------------------------------------
        self.thread = QThread()
        self.controller = ExecutionController(self.gguf, self.tokenizer,
                                              patch_table=self.patch_table)
        self.controller.moveToThread(self.thread)
        self.controller.event_ready.connect(self._on_event, Qt.ConnectionType.QueuedConnection)
        self.controller.stream_finished.connect(self._on_finished, Qt.ConnectionType.QueuedConnection)
        self.controller.error.connect(self._on_error, Qt.ConnectionType.QueuedConnection)
        self.thread.start()

        self._window.setWindowTitle(f"TensorTrace — {self.gguf.name}")
        self._window.resize(1500, 950)
        self._window.statusBar().showMessage(
            f"loaded {model_path} · {self.desc.n_layers} layers · "
            f"{self.desc.n_heads} heads ({self.desc.n_kv_heads} kv)")
        self.step_count = 0
        self.token_count = 0
        self._wire_shortcuts()

    # ------------------------------------------------------------ setup

    def _make_tokenizer(self, model_path: str, choice: str):
        if choice == "char":
            vocab = self.gguf.tensor_infos["token_embd.weight"].shape[0] \
                if "token_embd.weight" in self.gguf.tensor_infos else 256
            return CharTokenizer(vocab)
        if choice == "llamacpp":
            return LlamaCppTokenizer(model_path)
        try:
            return LlamaCppTokenizer(model_path)
        except Exception:
            vocab = self.gguf.tensor_infos["token_embd.weight"].shape[0] \
                if "token_embd.weight" in self.gguf.tensor_infos else 256
            self._status("warning: llama.cpp tokenizer unavailable; using the "
                         "char fallback (synthetic models only)")
            return CharTokenizer(vocab)

    def _wire_shortcuts(self) -> None:
        from PySide6.QtGui import QKeySequence, QShortcut

        QShortcut(QKeySequence("F10"), self._window, activated=self._step_over)
        QShortcut(QKeySequence("F11"), self._window, activated=self._step_into)
        QShortcut(QKeySequence("Shift+F11"), self._window, activated=self._step_out)
        QShortcut(QKeySequence("F5"), self._window, activated=self._continue)
        QShortcut(QKeySequence("Ctrl+Z"), self._window, activated=self._undo_edit)
        QShortcut(QKeySequence("Ctrl+Y"), self._window, activated=self._redo_edit)

    # ------------------------------------------------------------ actions

    def _send(self, name: str, payload=None) -> None:
        self.controller.command.emit(name, payload)

    def _start(self) -> None:
        prompt = self.prompt_edit.text()
        if not prompt.strip():
            self._status("enter a prompt first")
            return
        self.step_count = 0
        self.token_count = 0
        self._send("start", (prompt, 0))

    def _step_over(self) -> None:
        self._send("step_over")

    def _step_into(self) -> None:
        self._send("step_into")

    def _step_out(self) -> None:
        self._send("step_out")

    def _continue(self) -> None:
        self._send("continue_until")

    def _add_breakpoint(self) -> None:
        spec: dict = {}
        if self.bp_layer.text().strip():
            spec["layer"] = int(self.bp_layer.text().strip())
        if self.bp_tensor.text().strip():
            spec["tensor_pattern"] = self.bp_tensor.text().strip()
        if self.bp_token.text().strip():
            spec["token_pos"] = int(self.bp_token.text().strip())
        if self.bp_condition.text().strip():
            spec["condition"] = self.bp_condition.text().strip()
        if not spec:
            self._status("breakpoint needs at least one field")
            return
        self._send("add_breakpoint", spec)
        self.bp_list.addItem(Breakpoint(
            layer=spec.get("layer"),
            tensor_pattern=spec.get("tensor_pattern"),
            token_pos=spec.get("token_pos"),
            condition=spec.get("condition"),
        ).describe())

    def _clear_breakpoints(self) -> None:
        self.bp_list.clear()
        self._send("clear_breakpoints")

    # ------------------------------------------------------------ edits

    def _apply_edit(self, hit, op, value, lifetime) -> None:
        record = build_edit(self.gguf, hit, op, value, lifetime, self.last_point,
                            label=f"{op.name} {hit.tensor}[{hit.index[0]}]")
        self.ledger.commit(record)
        self._refresh_edits()
        self._status(f"edit applied: {record.label} ({lifetime.name})")

    def _undo_edit(self) -> None:
        record = self.ledger.undo()
        self._refresh_edits()
        if record is not None:
            self._status(f"undid: {record.label}")

    def _redo_edit(self) -> None:
        record = self.ledger.redo()
        self._refresh_edits()
        if record is not None:
            self._status(f"redid: {record.label}")

    def _revert_edits(self) -> None:
        n = len(self.ledger)
        self.ledger.revert_all()
        self._refresh_edits()
        self._status(f"reverted {n} edit(s) — pristine model state")

    def _refresh_edits(self) -> None:
        self.graph.set_edits(self.ledger.active(), shapes=self.shapes)
        self.renderer.update()

    # ------------------------------------------------------------ events

    def _on_pick(self, hit) -> None:
        self.inspector.show_hit(hit)

    def _on_event(self, ev: StepEvent) -> None:
        self.step_count += 1
        self.token_count = max(self.token_count, ev.point.token_pos + 1)
        self.last_point = ev.point
        self.graph.on_event(ev)
        self.renderer.hud.on_event(ev)
        self.renderer.update()
        self.token_strip.setText(
            f"token {ev.point.token_pos + 1}/{self.token_count} · "
            f"layer {ev.point.layer} · {ev.point.op.name} · {ev.tensor}")
        self._status(f"step {self.step_count} · [tok {ev.point.token_pos}] "
                     f"layer={ev.point.layer} op={ev.point.op.name}")

    def _on_finished(self) -> None:
        self._status("stream complete")

    def _on_error(self, message: str) -> None:
        self._status(f"error: {message}")

    def _status(self, text: str) -> None:
        self._window.statusBar().showMessage(text)

    # ------------------------------------------------------------ lifecycle

    def show(self) -> None:
        self._window.show()

    def close(self) -> None:
        self.thread.quit()
        self.thread.wait(2000)
        self.renderer.close()
        self.gguf.close()


def run_shell(model_path: str, prompt: str = "", tokenizer: str = "auto") -> int:
    """Entry point used by ``tensortrace ui``; returns the Qt exit code."""
    app = QApplication.instance() or QApplication([])
    shell = TensorTraceShell(model_path, prompt=prompt, tokenizer_choice=tokenizer)
    shell.show()
    code = app.exec()
    shell.close()
    return code
