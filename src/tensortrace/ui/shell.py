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
from tensortrace.edits import (
    Chain,
    ChainLink,
    EditLedger,
    EditOp,
    Lifetime,
    PatchTable,
    RuleEngine,
    TampRule,
    apply_chain,
)
from tensortrace.analysis import InterventionLog
from tensortrace.gguf import GGUFFile
from tensortrace.scene import SceneGraph, SceneRenderer, SpherePicker

from .inspector import InspectorPanel, build_edit

try:
    from PySide6.QtCore import QObject, Qt, QThread, Signal, Slot
    from PySide6.QtWidgets import (
        QApplication, QComboBox, QDockWidget, QHBoxLayout, QLabel, QLineEdit,
        QListWidget,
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
    checkpoint_ready = Signal(object)
    command = Signal(str, object)

    def __init__(self, gguf: GGUFFile, tokenizer,
                 patch_table: PatchTable | None = None,
                 rule_engine=None) -> None:
        super().__init__()
        self.stepper = ExecutionStepper(gguf, tokenizer, patch_table=patch_table,
                                        rule_engine=rule_engine)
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
            elif name == "snapshot":
                self.checkpoint_ready.emit(self.stepper.snapshot(
                    created_at=self.stepper.current_event.point
                    if self.stepper.current_event is not None else None,
                    note="shell"))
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
        self.chain = Chain("tamp")
        self.rule_engine = RuleEngine()
        self.intervention_log = InterventionLog()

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

        # chain tray (Part II §13): mark -> apply -> replay -> diff
        chain_row = QHBoxLayout()
        mark_button = QPushButton("Mark selection")
        mark_button.clicked.connect(self._mark_chain)
        chain_row.addWidget(mark_button)
        apply_chain_button = QPushButton("Apply chain")
        apply_chain_button.clicked.connect(self._apply_chain)
        chain_row.addWidget(apply_chain_button)
        clear_chain_button = QPushButton("Clear")
        clear_chain_button.clicked.connect(self._clear_chain)
        chain_row.addWidget(clear_chain_button)
        replay_button = QPushButton("Replay & diff")
        replay_button.clicked.connect(self._replay_diff)
        chain_row.addWidget(replay_button)
        layout.addLayout(chain_row)
        self.chain_list = QListWidget()
        self.chain_list.setMaximumHeight(56)
        layout.addWidget(self.chain_list)

        # conditional tamp rules (Part II §14)
        rule_row = QHBoxLayout()
        self.rule_condition = QLineEdit()
        self.rule_condition.setPlaceholderText(
            'condition, e.g. point.op.name == "ATTN_SCORES"')
        self.rule_condition.setMaximumWidth(260)
        self.rule_op = QComboBox()
        for op in EditOp:
            self.rule_op.addItem(op.name.title(), op)
        self.rule_value = QLineEdit()
        self.rule_value.setPlaceholderText("value")
        self.rule_value.setMaximumWidth(80)
        from .scope_selector import LifetimeSelector
        self.rule_lifetime = LifetimeSelector(default=Lifetime.TOKEN)
        add_rule = QPushButton("Add rule")
        add_rule.clicked.connect(self._add_rule)
        for widget in (self.rule_condition, self.rule_op, self.rule_value,
                       self.rule_lifetime.widget):
            rule_row.addWidget(widget)
        rule_row.addWidget(add_rule)
        layout.addLayout(rule_row)

        self.token_strip = QLabel("token strip: —")
        self.token_strip.setStyleSheet("font-family: monospace;")
        layout.addWidget(self.token_strip)

        controls_dock = QDockWidget("Controls", self._window)
        controls_dock.setWidget(controls)
        self._window.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, controls_dock)

        # -- worker thread --------------------------------------------------------
        self.thread = QThread()
        self.controller = ExecutionController(self.gguf, self.tokenizer,
                                              patch_table=self.patch_table,
                                              rule_engine=self.rule_engine)
        self.controller.moveToThread(self.thread)
        self.controller.event_ready.connect(self._on_event, Qt.ConnectionType.QueuedConnection)
        self.controller.stream_finished.connect(self._on_finished, Qt.ConnectionType.QueuedConnection)
        self.controller.error.connect(self._on_error, Qt.ConnectionType.QueuedConnection)
        self.controller.checkpoint_ready.connect(self._on_checkpoint, Qt.ConnectionType.QueuedConnection)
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
        QShortcut(QKeySequence("Esc"), self._window, activated=self._focus_viewport)
        QShortcut(QKeySequence("Ctrl+Z"), self._window, activated=self._undo_edit)
        QShortcut(QKeySequence("Ctrl+Y"), self._window, activated=self._redo_edit)

    def _focus_viewport(self) -> None:
        from tensortrace.scene.render import focus_qt_viewport
        focus_qt_viewport(self.viewport)  # fly keys go to the viewport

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
        self.intervention_log.record_edit(record)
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

    # --------------------------------------------------- chains, rules, diff

    def _mark_chain(self) -> None:
        hit = self.inspector.current_hit
        if hit is None:
            self._status("click a sphere first")
            return
        op = self.inspector.op_combo.currentData()
        from .inspector import parse_edit_value
        try:
            value = parse_edit_value(self.inspector.value_edit.text(), op)
        except ValueError:
            self._status("enter a value for the link")
            return
        record = build_edit(self.gguf, hit, op, value, Lifetime.SESSION,
                            self.last_point)
        self.chain.add(ChainLink(tensor=record.tensor, index=record.index,
                                 op=record.op, value=record.value,
                                 scope=record.scope,
                                 label=f"{op.name} {hit.tensor}[{hit.index[0]}]"))
        self.chain_list.addItem(self.chain.links[-1].describe())

    def _apply_chain(self) -> None:
        records = apply_chain(self.chain, self.last_point)
        for record in records:
            self.ledger.commit(record)
            self.intervention_log.record_edit(record, source="chain")
        self.intervention_log.record_chain(self.chain.name, len(records))
        self._refresh_edits()
        self._status(f"chain applied: {len(records)} edit(s)")

    def _clear_chain(self) -> None:
        self.chain.clear()
        self.chain_list.clear()

    def _add_rule(self) -> None:
        condition = self.rule_condition.text().strip()
        if not condition:
            self._status("rule needs a condition")
            return
        op = self.rule_op.currentData()
        from .inspector import parse_edit_value
        try:
            value = parse_edit_value(self.rule_value.text(), op)
        except ValueError:
            value = 0.0
        rule = TampRule(
            condition=condition, tensor="residual", index=(slice(None),),
            op=op, value=value, lifetime=self.rule_lifetime.lifetime,
            label=f"rule: {condition}", max_fires=1 << 30)
        self.rule_engine.add(rule)
        self._status(f"rule added: {condition}")

    def _replay_diff(self) -> None:
        self._send("snapshot")

    def _on_checkpoint(self, checkpoint) -> None:
        from tensortrace.exec import Branch, run_branch
        from tensortrace.scene import compute_diff

        try:
            self.rule_engine.reset()
            clean = run_branch(self.gguf, self.tokenizer,
                               Branch("clean", checkpoint), max_new_tokens=3)
            edited = run_branch(
                self.gguf, self.tokenizer,
                Branch("edited", checkpoint,
                       patch_table=self.patch_table.copy(),
                       rules=self.rule_engine),
                max_new_tokens=3)
            diff = compute_diff(clean, edited, self.desc,
                                decode=self.tokenizer.decode)
            self.intervention_log.record_replay("edited", checkpoint.kv_len, 3)
            self.intervention_log.record_diff(
                diff.summarize(),
                flips=sum(1 for td in diff.token_diffs if td.flipped),
                tokens=len(diff.token_diffs))
            self.graph.set_diff(diff.residual_diffs)
            self.renderer.update()
            summary = diff.summarize().replace("\n", " | ")
            self._status(summary[:600])
            if diff.clean_text or diff.edited_text:
                self.token_strip.setText(
                    f"clean {diff.clean_text!r}  ->  edited {diff.edited_text!r}")
        except Exception as exc:
            self._on_error(str(exc))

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
        self._focus_viewport()

    def close(self) -> None:
        self.thread.quit()
        self.thread.wait(2000)
        if len(self.intervention_log):
            self.intervention_log.write("tensortrace-interventions.json")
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


def run_fly(model_path: str, prompt: str = "", max_tokens: int = 0,
            tokenizer: str = "auto", max_per_row: int = 512) -> int:
    """Bare 3D flight viewport used by ``tensortrace fly``.

    A minimal QMainWindow with nothing but the PyVista viewport, the HUD,
    and game-style fly controls (W A S D + E/Q, Shift fast, -/+ speed). The
    prompt's forward pass (if any) runs before the window appears, so the
    scene is already populated when you start flying. Returns the Qt exit
    code.
    """
    from PySide6.QtWidgets import QApplication, QMainWindow

    app = QApplication.instance() or QApplication([])
    gguf = GGUFFile(model_path)
    from tensortrace.exec import ModelDesc
    desc = ModelDesc.from_gguf(gguf)
    graph = SceneGraph(desc, max_per_row=max_per_row)

    window = QMainWindow()
    from pyvistaqt import QtInteractor
    viewport = QtInteractor(window)
    renderer = SceneRenderer(graph, plotter=viewport, off_screen=False)
    renderer.enable_hud(gguf)
    renderer.enable_fly_controls()
    window.setCentralWidget(viewport)
    window.setWindowTitle(f"TensorTrace fly — {gguf.name}")
    window.resize(1400, 900)

    tok = _make_fly_tokenizer(gguf, model_path, tokenizer)
    stepper = ExecutionStepper(gguf, tok)
    for ev in stepper.run(prompt, max_new_tokens=max_tokens):
        graph.on_event(ev)
        renderer.hud.on_event(ev)
    renderer.update()

    window.show()
    from tensortrace.scene.render import focus_qt_viewport
    focus_qt_viewport(viewport)  # fly keys go to the viewport
    code = app.exec()
    renderer.close()
    gguf.close()
    return code


def _make_fly_tokenizer(gguf, model_path: str, choice: str):
    if choice == "char":
        vocab = gguf.tensor_infos["token_embd.weight"].shape[0] \
            if "token_embd.weight" in gguf.tensor_infos else 256
        return CharTokenizer(vocab)
    return LlamaCppTokenizer(model_path)
