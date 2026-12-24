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

Keyboard: **F10** step over, **F11** step into, **Shift+F11** next layer,
**F8** next token, **F6** play/pause, **F5** continue, **F7** interesting bits,
**F** fly to the selected object, plus the WASD/EQ fly keys in the viewport.
"""

from __future__ import annotations

import threading
import time

import numpy as np

from tensortrace.exec import (
    Breakpoint,
    BreakpointManager,
    CharTokenizer,
    ExecutionStepper,
    FlowTracer,
    LlamaCppTokenizer,
    PassRecorder,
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
from tensortrace.scene import VIEWS, RowKind, SceneGraph, SceneRenderer, SpherePicker

from .inspector import InspectorPanel, build_edit

try:
    from PySide6.QtCore import QObject, Qt, QThread, QTimer, Signal, Slot
    from PySide6.QtWidgets import (
        QApplication, QComboBox, QDockWidget, QHBoxLayout, QLabel, QLineEdit,
        QListWidget, QMainWindow, QPushButton, QSlider, QSpinBox, QToolBar,
        QVBoxLayout, QWidget,
    )

    from .flow_panels import OperationBar, PredictionPanel
    from .token_strip import TokenStrip
    _QT_AVAILABLE = True
except ImportError:  # pragma: no cover - Qt is optional at import time
    _QT_AVAILABLE = False


class ExecutionController(QObject):
    """Worker-thread side of the executor.

    Move it to a ``QThread`` and send commands via :attr:`command`. Commands
    in :data:`ADVANCING` move execution: each emits every event it passes, in
    order, and then exactly one :attr:`idle`. Set :attr:`interrupt` from any
    thread to stop a long one between two operations.
    """

    ADVANCING = frozenset({"start", "step_over", "play_step", "step_into", "step_out",
                           "run_to_token", "continue_until"})

    event_ready = Signal(object)
    stream_finished = Signal()
    error = Signal(str)
    checkpoint_ready = Signal(object)
    run_started = Signal(int)   # the run id passed with "start"
    idle = Signal(str)          # why it stopped early: a breakpoint, or ""
    command = Signal(str, object)

    def __init__(self, gguf: GGUFFile, tokenizer,
                 patch_table: PatchTable | None = None,
                 rule_engine=None) -> None:
        super().__init__()
        self.stepper = ExecutionStepper(gguf, tokenizer, patch_table=patch_table,
                                        rule_engine=rule_engine)
        self.tracer = FlowTracer(self.stepper)
        self.trace_flow = True      # attach flow edges to events
        self.breakpoints = BreakpointManager()
        self.interrupt = threading.Event()
        self._matched: Breakpoint | None = None  # breakpoint the last event matched
        self.command.connect(self._dispatch)

    # ------------------------------------------------------------ commands

    @Slot(str, object)
    def _dispatch(self, name: str, payload=None) -> None:
        reason = ""
        try:
            if name in self.ADVANCING:
                reason = self._advance(name, payload)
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
        if name in self.ADVANCING:
            self.idle.emit(reason)

    def _advance(self, name: str, payload) -> str:
        """Run one advancing command; returns the breakpoint hit, or ""."""
        if name == "start":
            prompt, max_new_tokens, *run_id = payload
            self.interrupt.clear()
            self._matched = None
            self.stepper.start(str(prompt), max_new_tokens=int(max_new_tokens))
            self.run_started.emit(run_id[0] if run_id else 0)
            self._emit_next()
        elif name == "step_over":
            self._emit_next()
        elif name == "play_step":
            return self._run_until(lambda ev: True)
        elif name == "step_into":
            events = self.stepper.step_into()
            if not events:
                self.stream_finished.emit()
                return ""
            whole = self.stepper.current_event
            self._matched = self.breakpoints.check(whole)
            if self.trace_flow:
                self.tracer.trace(whole)
            if events[0] is not whole:
                self.event_ready.emit(whole)  # the full result, then its chunks
            for ev in events:
                self.event_ready.emit(ev)
        elif name == "step_out":
            current = self.stepper.current_event
            layer = current.point.layer if current is not None else None
            return self._run_until(lambda ev: ev.point.layer != layer)
        elif name == "run_to_token":
            return self._run_until(lambda ev: ev.point.token_pos >= payload)
        elif name == "continue_until":
            return self._run_until(lambda ev: False, every_match=True)
        return ""

    def _emit_next(self) -> StepEvent | None:
        ev = self.stepper.step_over()
        if ev is None:
            self.stream_finished.emit()
            return None
        self._matched = self.breakpoints.check(ev)
        if self.trace_flow:
            self.tracer.trace(ev)
        self.event_ready.emit(ev)
        return ev

    def _run_until(self, done, every_match: bool = False) -> str:
        """Emit events until ``done(event)``, a breakpoint, or an interrupt.

        A layer breakpoint matches every operation in that layer. Continue
        stops at each of them (``every_match``); the other commands stop only
        on entering a match, so they can move on through the layer.
        """
        while not self.interrupt.is_set():
            previous = self._matched
            ev = self._emit_next()
            if ev is None:
                return ""
            hit = self._matched
            if hit is not None and (every_match or hit is not previous):
                return hit.describe()
            if done(ev):
                return ""
        return ""


_PLAY_TEXT = "▶ Play (F6)"
_PAUSE_TEXT = "❚❚ Pause (F6)"


class TensorTraceShell(QObject):
    """The main Qt window.

    A QObject so that Qt delivers the worker's signals on the UI thread. For
    a plain Python receiver, PySide runs the handler on the sender's thread,
    even with a queued connection.
    """

    def __init__(self, model_path: str, prompt: str = "",
                 tokenizer_choice: str = "auto") -> None:
        if not _QT_AVAILABLE:
            raise ImportError("PySide6 is required for the shell; install it with "
                              "pip install 'tensortrace[viz]'")

        self.app = QApplication.instance() or QApplication([])
        super().__init__()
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
        # the inspector dock already describes the selection
        self.renderer.enable_hud(self.gguf, show_selection=False)
        self.renderer.enable_fly_controls()
        self.picker = SpherePicker(self.renderer, on_pick=self._on_pick)
        self.picker.enable()
        self._window.setCentralWidget(self.viewport)
        self._build_view_bar()

        # -- edit layer (Part II): patch table + ledger ----------------------
        self.patch_table = PatchTable()
        self.ledger = EditLedger(self.patch_table)
        self.last_point = ExecPoint(-1, OpType.EMBED_LOOKUP, 0)
        self.chain = Chain("tamp")
        self.rule_engine = RuleEngine()
        self.intervention_log = InterventionLog()

        # -- tokenizer ---------------------------------------------------------
        self.tokenizer = self._make_tokenizer(model_path, tokenizer_choice)

        # -- inspector dock -----------------------------------------------------
        self.inspector = InspectorPanel(self.gguf)
        self.inspector.on_apply = self._apply_edit
        self.inspector.on_fly = self._fly_to_selection
        self.inspector.on_undo = self._undo_edit
        self.inspector.on_redo = self._redo_edit
        self.inspector.on_revert = self._revert_edits
        inspector_dock = QDockWidget("Inspector", self._window)
        inspector_dock.setWidget(self.inspector.widget)
        inspector_dock.setFeatures(QDockWidget.DockWidgetFeature.DockWidgetMovable |
                                   QDockWidget.DockWidgetFeature.DockWidgetFloatable)
        self._window.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, inspector_dock)

        self.predictions = PredictionPanel()
        predictions_dock = QDockWidget("Next token", self._window)
        predictions_dock.setWidget(self.predictions.widget)
        self._window.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, predictions_dock)

        # -- control dock ---------------------------------------------------------
        controls = QWidget()
        layout = QVBoxLayout(controls)

        prompt_row = QHBoxLayout()
        prompt_row.addWidget(QLabel("Prompt:"))
        self.prompt_edit = QLineEdit(prompt)
        self.prompt_edit.setPlaceholderText("enter text, then press Tokenize or Start")
        self.prompt_edit.returnPressed.connect(self._tokenize)
        prompt_row.addWidget(self.prompt_edit)
        self.tokenize_button = QPushButton("Tokenize")
        self.tokenize_button.clicked.connect(self._tokenize)
        prompt_row.addWidget(self.tokenize_button)
        prompt_row.addWidget(QLabel("then generate:"))
        self.generate_spin = QSpinBox()
        self.generate_spin.setRange(0, 999)
        self.generate_spin.setValue(5)
        self.generate_spin.setToolTip("tokens to generate after the prompt")
        prompt_row.addWidget(self.generate_spin)
        self.start_button = QPushButton("Start")
        self.start_button.clicked.connect(self._start)
        prompt_row.addWidget(self.start_button)
        layout.addLayout(prompt_row)
        self.tokens = TokenStrip(self._run_to_token)
        layout.addWidget(self.tokens.widget)

        step_row = QHBoxLayout()
        self.over_button = QPushButton("Step Over (F10)")
        self.into_button = QPushButton("Step Into (F11)")
        self.out_button = QPushButton("Next Layer (Shift+F11)")
        self.token_button = QPushButton("Next Token (F8)")
        self.play_button = QPushButton(_PLAY_TEXT)
        self.continue_button = QPushButton("Continue (F5)")
        for button in (self.over_button, self.into_button,
                       self.out_button, self.token_button,
                       self.continue_button, self.play_button):
            step_row.addWidget(button)
        for button in (self.tokenize_button, self.start_button, self.over_button,
                       self.into_button, self.out_button, self.token_button,
                       self.continue_button, self.play_button):
            # clicking a control must not take the fly keys from the viewport
            button.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        step_row.addWidget(QLabel("speed:"))
        self.speed_slider = QSlider(Qt.Orientation.Horizontal)
        self.speed_slider.setRange(1, 30)
        self.speed_slider.setValue(8)
        self.speed_slider.setMaximumWidth(140)
        self.speed_slider.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.speed_label = QLabel("8 steps/s")
        self.speed_slider.valueChanged.connect(
            lambda v: self.speed_label.setText(f"{v} steps/s"))
        step_row.addWidget(self.speed_slider)
        step_row.addWidget(self.speed_label)
        self.token_button.clicked.connect(self._next_token)
        self.play_button.clicked.connect(self._toggle_play)
        self.over_button.clicked.connect(self._step_over)
        self.into_button.clicked.connect(self._step_into)
        self.out_button.clicked.connect(self._step_out)
        self.continue_button.clicked.connect(self._continue)
        layout.addLayout(step_row)
        self.operations = OperationBar(self.desc)
        layout.addWidget(self.operations.widget)
        self.position_label = QLabel("enter a prompt to begin")
        self.position_label.setStyleSheet("font-family: monospace;")
        layout.addWidget(self.position_label)
        controls_dock = QDockWidget("Controls", self._window)
        controls_dock.setWidget(controls)
        self._window.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, controls_dock)

        # -- tools dock, a tab behind the inspector -------------------------------
        tools = QWidget()
        layout = QVBoxLayout(tools)
        layout.addWidget(QLabel("<b>Breakpoints</b>"))
        bp_row = QHBoxLayout()
        self.bp_layer = QLineEdit(); self.bp_layer.setPlaceholderText("layer")
        self.bp_tensor = QLineEdit(); self.bp_tensor.setPlaceholderText("tensor regex")
        self.bp_token = QLineEdit(); self.bp_token.setPlaceholderText("token")
        self.bp_condition = QLineEdit()
        self.bp_condition.setPlaceholderText("condition, e.g. values.max() > 0.3")
        for widget in (self.bp_layer, self.bp_tensor, self.bp_token, self.bp_condition):
            widget.setMaximumWidth(190)
            bp_row.addWidget(widget)
        layout.addLayout(bp_row)
        bp_row = QHBoxLayout()
        add_bp = QPushButton("Add")
        add_bp.clicked.connect(self._add_breakpoint)
        bp_row.addWidget(add_bp)
        clear_bp = QPushButton("Clear")
        clear_bp.clicked.connect(self._clear_breakpoints)
        bp_row.addWidget(clear_bp)
        layout.addLayout(bp_row)
        self.bp_list = QListWidget()
        layout.addWidget(self.bp_list)

        # chain tray (Part II §13): mark -> apply -> replay -> diff
        layout.addWidget(QLabel("<b>Edit chain</b>"))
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
        replay_button = QPushButton("Replay && diff")
        replay_button.clicked.connect(self._replay_diff)
        chain_row.addWidget(replay_button)
        layout.addLayout(chain_row)
        self.chain_list = QListWidget()
        layout.addWidget(self.chain_list)

        # conditional tamp rules (Part II §14)
        layout.addWidget(QLabel("<b>Conditional rules</b>"))
        rule_row = QHBoxLayout()
        self.rule_condition = QLineEdit()
        self.rule_condition.setPlaceholderText(
            'condition, e.g. point.op.name == "ATTN_SCORES"')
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
        layout.addWidget(self.rule_condition)
        for widget in (self.rule_op, self.rule_value,
                       self.rule_lifetime.widget):
            rule_row.addWidget(widget)
        rule_row.addWidget(add_rule)
        layout.addLayout(rule_row)
        tools_dock = QDockWidget("Breakpoints && edits", self._window)
        tools_dock.setWidget(tools)
        self._window.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, tools_dock)
        self._window.tabifyDockWidget(inspector_dock, tools_dock)
        inspector_dock.raise_()

        # -- worker thread --------------------------------------------------------
        self.worker_thread = QThread()
        self.controller = ExecutionController(self.gguf, self.tokenizer,
                                              patch_table=self.patch_table,
                                              rule_engine=self.rule_engine)
        # what each layer computed, for tracing the selected object
        self.record = PassRecorder(self.desc)
        self.inspector.set_stepper(self.controller.stepper, self.record)
        self._focused = None        # (kind, layer, index) the camera flew to
        self._trace_stale = False
        self.controller.moveToThread(self.worker_thread)
        self.controller.event_ready.connect(self._on_event, Qt.ConnectionType.QueuedConnection)
        self.controller.stream_finished.connect(self._on_finished, Qt.ConnectionType.QueuedConnection)
        self.controller.error.connect(self._on_error, Qt.ConnectionType.QueuedConnection)
        self.controller.run_started.connect(self._on_run_started, Qt.ConnectionType.QueuedConnection)
        self.controller.idle.connect(self._on_idle, Qt.ConnectionType.QueuedConnection)
        self.controller.checkpoint_ready.connect(self._on_checkpoint, Qt.ConnectionType.QueuedConnection)
        self.worker_thread.start()

        self._window.setWindowTitle(f"TensorTrace — {self.gguf.name}")
        self._window.resize(1500, 950)
        # start with the scene as large as the panels allow
        self._window.resizeDocks([controls_dock], [1], Qt.Orientation.Vertical)
        self._window.resizeDocks([inspector_dock], [430], Qt.Orientation.Horizontal)
        self._window.statusBar().showMessage(
            f"loaded {model_path} · {self.desc.n_layers} layers · "
            f"{self.desc.n_heads} heads ({self.desc.n_kv_heads} kv)")
        self.step_count = 0

        # -- run state (UI thread only) -------------------------------------------
        self._run_id = 0
        self._active = False     # events of the current run are being shown
        self._finished = False
        self._pending = 0        # advancing commands sent but not yet idle
        self._long_run = False   # one of them may pass many operations
        self._playing = False
        self._last_step = 0.0
        self._last_event: StepEvent | None = None
        self._next_id: int | None = None  # greedy choice from the last logits
        self._play_timer = QTimer(self._window)
        self._play_timer.setSingleShot(True)
        self._play_timer.timeout.connect(self._play_step)
        # Long runs deliver events faster than the scene draws: coalesce them.
        self._redraw_timer = QTimer(self._window)
        self._redraw_timer.setSingleShot(True)
        self._redraw_timer.setInterval(30)
        self._redraw_timer.timeout.connect(self._redraw)

        self._wire_shortcuts()
        if prompt.strip():
            self._tokenize()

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
        QShortcut(QKeySequence("F8"), self._window, activated=self._next_token)
        QShortcut(QKeySequence("F6"), self._window, activated=self._toggle_play)
        QShortcut(QKeySequence("F7"), self._window, activated=self._show_interesting)
        QShortcut(QKeySequence("F"), self._window, activated=self._fly_to_selection)
        QShortcut(QKeySequence("F5"), self._window, activated=self._continue)
        QShortcut(QKeySequence("Esc"), self._window, activated=self._focus_viewport)
        QShortcut(QKeySequence("Ctrl+Z"), self._window, activated=self._undo_edit)
        QShortcut(QKeySequence("Ctrl+Y"), self._window, activated=self._redo_edit)

    def _build_view_bar(self) -> None:
        """Toolbar with camera presets, highlights, and scene toggles."""
        self._highlight_titles: list[str] = []
        self._highlight_index = -1
        self._followed_layer: int | None = None
        bar = QToolBar("Views", self._window)
        bar.setMovable(False)
        self._window.addToolBar(bar)
        bar.addWidget(QLabel(" View: "))
        tips = {
            "overview": "the whole model at an angle",
            "front": "the whole model, straight on",
            "side": "from the end: attention on one side, feed-forward on the other",
            "layer": "only the current layer and the stream it reads",
            "tokens": "the token strip under the first layer",
            "output": "the last layers, where the prediction forms",
        }
        self.view_actions = {}
        for name in VIEWS:
            action = bar.addAction(name.title())
            action.setToolTip(tips[name])
            action.triggered.connect(lambda _=False, n=name: self._set_view(n))
            self.view_actions[name] = action
        bar.addSeparator()
        self.follow_action = bar.addAction("Follow layer")
        self.follow_action.setCheckable(True)
        self.follow_action.setToolTip("keep the camera on the layer being computed")
        self.follow_action.toggled.connect(self._toggle_follow)
        self.flow_action = bar.addAction("Flow lines")
        self.flow_action.setCheckable(True)
        self.flow_action.setChecked(True)
        self.flow_action.setToolTip(
            "lines for the largest weight x input products: orange adds to its "
            "target, blue subtracts, gray is carried from the layer below")
        self.flow_action.toggled.connect(self._toggle_flow)
        bar.addSeparator()
        self.interesting_action = bar.addAction("★ Interesting bits (F7)")
        self.interesting_action.setToolTip(
            "go to the strongest attention, neurons and changes for this token; "
            "press again for the next one")
        self.interesting_action.triggered.connect(self._show_interesting)
        self.highlight_label = QLabel()
        bar.addWidget(self.highlight_label)

    def _set_view(self, name: str) -> None:
        self.follow_action.setChecked(False)
        self.highlight_label.clear()
        self._focused = None
        self.renderer.view(name)
        self.renderer.update()

    def _toggle_follow(self, on: bool) -> None:
        self._followed_layer = None
        if on:
            self.highlight_label.clear()
            self._follow()
            self.renderer.update()

    def _follow(self) -> None:
        layer = self.graph.active_layer
        if (self.follow_action.isChecked() and layer != self._followed_layer
                and 0 <= layer < self.desc.n_layers):
            self._followed_layer = layer
            self._focused = None
            self.renderer.view("layer")

    def _toggle_flow(self, on: bool) -> None:
        self.renderer.show_flow = on
        self.graph.flows_dirty = True
        self.renderer.update()

    def _show_interesting(self) -> None:
        """Visit the current token's highlights, one per press."""
        found = self.graph.highlights()
        if not found:
            self._status("nothing to show yet: run at least one layer first")
            return
        self._stop_play()
        self.follow_action.setChecked(False)
        self._focused = None
        titles = [h.title for h in found]
        fresh = titles != self._highlight_titles
        self._highlight_index = 0 if fresh else (self._highlight_index + 1) % len(found)
        self._highlight_titles = titles
        self.renderer.show_highlight(found[self._highlight_index])
        self.renderer.update()
        self.highlight_label.setText(
            f"  {self._highlight_index + 1}/{len(found)}  {titles[self._highlight_index]}")

    def _fly_to_selection(self) -> None:
        """Center the selected object and show what flows in and out of it."""
        hit = self.inspector.current_hit
        if hit is None:
            self._status("click a sphere first")
            return
        self.follow_action.setChecked(False)
        self.highlight_label.clear()
        fly = self.renderer.fly_controls
        start = fly.camera_pose()
        trace = self.inspector.trace(hit)
        self._focused = None if trace is None else (hit.kind, hit.layer, hit.index[0])
        self.renderer.focus(hit, trace)
        fly.glide_from(start)
        self.renderer.update()
        self._focus_viewport()
        if trace is not None:
            self._status(f"{hit.name}: blue labels flow in, orange labels flow out. "
                         "Click another sphere and press F to follow the flow; "
                         "any View button goes back")

    def _refresh_selection(self) -> None:
        """Bring the Inspector and the focused object's lines up to date."""
        self._trace_stale = False
        hit = self.inspector.current_hit
        if hit is not None:
            self.inspector.show_hit(self.graph.hit_of(hit.kind, hit.layer, hit.index[0]))
        if self._focused is not None:
            self.renderer.set_focus_trace(
                self.inspector.trace(self.graph.hit_of(*self._focused)))

    def _focus_viewport(self) -> None:
        from tensortrace.scene.render import focus_qt_viewport
        focus_qt_viewport(self.viewport)  # fly keys go to the viewport

    # ------------------------------------------------------------ actions

    def _send(self, name: str, payload=None) -> None:
        self.controller.command.emit(name, payload)

    def _tokenize(self) -> bool:
        """Show the prompt's tokens without running anything."""
        text = self.prompt_edit.text()
        if not text.strip():
            self._status("enter a prompt first")
            return False
        try:
            ids = self.tokenizer.encode(text)
            tokens = [(i, self.tokenizer.decode([i])) for i in ids]
        except Exception as exc:
            self._on_error(str(exc))
            return False
        # The strip now describes a new prompt, so leave the old run behind.
        self._stop_play()
        self._active = False
        self._run_id += 1  # a start still in flight must not come back to life
        self._redraw_timer.stop()
        if self._pending:
            self.controller.interrupt.set()
        self.tokens.set_tokens(tokens)
        self.position_label.setText(f"{len(tokens)} tokens, not started")
        self._status(f"{len(tokens)} tokens: press Start, Play, or click a token")
        return True

    def _start(self) -> bool:
        """Begin a new run and stop at its first operation."""
        if not self._tokenize():
            return False
        needed = len(self.tokens) + self.generate_spin.value()
        capacity = self.controller.stepper.kv_capacity
        if needed > capacity:
            self._status(f"error: {needed} tokens needed, but a run holds at most {capacity}")
            return False
        self._run_id += 1
        self._advance("start", (self.prompt_edit.text(), self.generate_spin.value(),
                                self._run_id))
        self._focus_viewport()
        return True

    def _advance(self, name: str, payload=None, long: bool = False) -> None:
        self._pending += 1
        self._long_run = long
        self._sync_play_button()
        self._send(name, payload)

    def _request(self, name: str, payload=None, long: bool = False) -> None:
        """A step control was used: start a run if needed, then advance."""
        self._stop_play()
        if self._pending:
            self._status("still running: press F6 to pause")
            return
        if self._active and self._finished:
            self._status("this run is finished: press Start to run it again")
            return
        if not self._active:
            if not self._start() or name in ("step_over", "step_into"):
                return  # starting already shows the first operation
        else:
            self.controller.interrupt.clear()
        self._advance(name, payload, long)

    def _step_over(self) -> None:
        self._request("step_over")

    def _step_into(self) -> None:
        self._request("step_into")

    def _step_out(self) -> None:
        self._request("step_out", long=True)

    def _next_token(self) -> None:
        self._request("run_to_token", max(0, self.tokens.current) + 1, long=True)

    def _continue(self) -> None:
        self._request("continue_until", long=True)

    def _run_to_token(self, position: int) -> None:
        if self._active and position <= self.tokens.current:
            self._status("already at or past that token: press Start to run it again")
            return
        self._request("run_to_token", position, long=True)

    # ------------------------------------------------------------ playing

    def _toggle_play(self) -> None:
        if self._playing or self._long_run:
            self._stop_play()
            self.controller.interrupt.set()
            self._status("paused")
            return
        if self._active and self._finished:
            self._status("this run is finished: press Start to run it again")
            return
        if not self._active and not self._start():
            return
        self._playing = True
        self._sync_play_button()
        if not self._pending:
            self._play_step()  # otherwise _on_idle schedules it

    def _play_step(self) -> None:
        if self._playing and self._active and not self._pending:
            self._last_step = time.monotonic()
            self.controller.interrupt.clear()
            self._advance("play_step")

    def _stop_play(self) -> None:
        self._playing = False
        self._play_timer.stop()
        self._sync_play_button()

    def _sync_play_button(self) -> None:
        text = _PAUSE_TEXT if self._playing or self._long_run else _PLAY_TEXT
        if self.play_button.text() != text:
            self.play_button.setText(text)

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
        record = build_edit(hit, op, value, lifetime, self.last_point)
        self.ledger.commit(record)
        self.intervention_log.record_edit(record)
        self._refresh_edits()
        self._status(f"edit applied: {record.label} ({lifetime.name})"
                     + self._edit_timing(hit, op, lifetime))

    def _edit_timing(self, hit, op, lifetime) -> str:
        """Say so when the operation an edit changes has already run."""
        if self._active and self._finished:
            return ". This run is finished: press Start to see the effect"
        if not self._active or op == EditOp.FREEZE:
            return ""
        run = self.record.layers.get(hit.layer)
        done = run is not None and run.token_pos == self.last_point.token_pos and {
            RowKind.FFN: run.neurons, RowKind.HEAD: run.mixed,
            RowKind.RESIDUAL: run.after}[hit.kind] is not None
        if not done:
            return ""
        if lifetime == Lifetime.SESSION:
            return f". Layer {hit.layer} has run for this token: it applies from the next"
        return (f". Layer {hit.layer} has already run for this token, so a "
                f"{lifetime.name.title()} edit expires unused: choose Session")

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
        self.graph.set_edits(self.ledger.active())
        self.renderer.update()

    # --------------------------------------------------- chains, rules, diff

    def _mark_chain(self) -> None:
        hit = self.inspector.current_hit
        if hit is None:
            self._status("click a sphere first")
            return
        op = self.inspector.op_combo.currentData()
        if op is None:
            self._status(f"{hit.name} cannot be edited")
            return
        from .inspector import parse_edit_value
        try:
            value = parse_edit_value(self.inspector.value_edit.text(), op)
        except ValueError:
            self._status("enter a value for the link")
            return
        record = build_edit(hit, op, value, Lifetime.SESSION, self.last_point)
        self.chain.add(ChainLink(tensor=record.tensor, index=record.index,
                                 op=record.op, value=record.value,
                                 scope=record.scope,
                                 label=record.label))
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
        self._stop_play()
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
                       patch_table=self.patch_table.copy(replay_from=ExecPoint(
                           -1, OpType.EMBED_LOOKUP, checkpoint.kv_len)),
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
                self.position_label.setText(
                    f"clean {diff.clean_text!r}  ->  edited {diff.edited_text!r}")
        except Exception as exc:
            self._on_error(str(exc))

    # ------------------------------------------------------------ events

    def _on_pick(self, hit) -> None:
        """A sphere was clicked, or empty space (``None``)."""
        if hit is None:
            if self.graph.selected is None:
                return
            self.graph.deselect()
            self.inspector.clear()
        else:
            self.graph.select(hit.kind, hit.layer, hit.index[0])
            self.inspector.show_hit(hit)
        self.renderer.update()

    def _on_run_started(self, run_id: int) -> None:
        if run_id != self._run_id:
            return  # superseded before it began
        self._active = True
        self._finished = False
        self._next_id = None
        self.step_count = 0
        self.graph.reset()
        self.record.clear()
        self._trace_stale = True
        self.renderer.hud.reset()
        self.predictions.clear()
        self.operations.clear()
        self._followed_layer = None

    def _on_event(self, ev: StepEvent) -> None:
        if not self._active:
            return  # left over from a run that was replaced
        self.step_count += 1
        self.last_point = ev.point
        self._last_event = ev
        self.graph.on_event(ev)
        self.record.on_event(ev)
        self.renderer.hud.on_event(ev)
        for item in (self.graph.selected, self._focused):
            if item is not None and ev.point.layer - item[1] in (0, 1):
                self._trace_stale = True   # its layer, or the one reading it

        position = ev.point.token_pos
        if ev.point.op == OpType.LOGITS and ev.values.size == self.desc.vocab_size:
            self._next_id = int(np.argmax(ev.values))
            self.predictions.show_logits(ev.values, position, self.tokenizer.decode)
        if position == len(self.tokens) and self._next_id is not None:
            self.tokens.append(self._next_id, self.tokenizer.decode([self._next_id]),
                               generated=True)
        self.tokens.set_current(position)
        if not self._redraw_timer.isActive():
            self._redraw_timer.start()

    def _redraw(self) -> None:
        """Draw the scene and the progress text for the latest event."""
        if self._last_event is None:
            return
        began = time.monotonic()
        self._follow()
        if self._trace_stale:
            self._refresh_selection()
        self.renderer.update()
        self.operations.show_event(self._last_event)
        point = self.last_point
        self.position_label.setText(
            f"token {point.token_pos + 1}/{len(self.tokens)} · "
            f"layer {point.layer} · {point.op.name} · {self._last_event.tensor}")
        self._status(f"step {self.step_count} · [tok {point.token_pos}] "
                     f"layer={point.layer} op={point.op.name}")
        # Drawing holds the GIL, which stalls the worker: during long runs,
        # leave it most of the time however slow this machine draws.
        cost_ms = (time.monotonic() - began) * 1000
        self._redraw_timer.setInterval(int(min(1000, max(30, 6 * cost_ms))))

    def _on_idle(self, reason: str) -> None:
        """An advancing command ended (see ExecutionController.idle)."""
        self._pending -= 1
        if self._pending:
            return
        self._long_run = False
        if self._redraw_timer.isActive():
            self._redraw_timer.stop()
            self._redraw()
        if reason and self._active:
            self._stop_play()
            self._status(f"stopped at {reason}")
        elif self._playing and self._active:
            # The next step is requested only now that this one is on screen.
            wait = 1.0 / self.speed_slider.value() - (time.monotonic() - self._last_step)
            self._play_timer.start(max(0, int(wait * 1000)))
        self._sync_play_button()

    def _on_finished(self) -> None:
        if not self._active:
            return
        self._finished = True
        self._stop_play()
        if self._redraw_timer.isActive():
            self._redraw_timer.stop()
            self._redraw()
        self._status(f"finished: {len(self.tokens)} tokens, {self.step_count} steps")

    def _on_error(self, message: str) -> None:
        self._stop_play()
        self._status(f"error: {message}")

    def _status(self, text: str) -> None:
        self._window.statusBar().showMessage(text)

    # ------------------------------------------------------------ lifecycle

    def show(self) -> None:
        self._window.show()
        self._focus_viewport()

    def close(self) -> None:
        self._stop_play()
        self._redraw_timer.stop()
        self.controller.interrupt.set()
        self.worker_thread.quit()
        self.worker_thread.wait(2000)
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
    tracer = FlowTracer(stepper)
    for ev in stepper.run(prompt, max_new_tokens=max_tokens):
        tracer.trace(ev)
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
