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
**F** fly to the selected object, **F9** replay, **F4** trace the prediction, plus the WASD/EQ fly keys in the viewport.
"""

from __future__ import annotations

import threading
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from tensortrace.exec import (
    Breakpoint,
    BreakpointManager,
    CharTokenizer,
    ExecutionStepper,
    Explainer,
    FlowTracer,
    LlamaCppTokenizer,
    PassRecorder,
    Recording,
    WeightCache,
    chain_text,
    explanation_log,
    model_info,
)
from tensortrace.exec.events import ExecPoint, OpType, StepEvent
from tensortrace.exec.ops import attention_shares
from tensortrace.edits import (
    Chain,
    ChainLink,
    EditLedger,
    EditOp,
    EditRecord,
    Lifetime,
    PatchTable,
    RuleEngine,
    TampRule,
    apply_chain,
)
from tensortrace.edits.surgery import PREFIX
from tensortrace.analysis import InterventionLog, RecordingDiff, layer_diff, path
from tensortrace.exec import Sampler, Stopped, read_as_words
from tensortrace.gguf import GGUFFile
from tensortrace.scene import (
    VIEWS, Arc, RowKind, SceneGraph, SceneRenderer, SpherePicker, head_color,
)

from .inspector import InspectorPanel, arc_sections, build_edit

try:
    from PySide6.QtCore import QObject, Qt, QThread, QTimer, Signal, Slot
    from PySide6.QtWidgets import (
        QApplication, QComboBox, QDockWidget, QFileDialog, QHBoxLayout, QLabel, QLineEdit,
        QListWidget, QMainWindow, QMessageBox, QPushButton, QSlider, QDoubleSpinBox, QSpinBox, QTabWidget, QToolBar,
        QToolButton, QVBoxLayout, QWidget,
    )

    from .common_ground import CommonGroundTab
    from .circuit import CircuitTab
    from .concepts import ConceptsTab
    from .flow_panels import OperationBar, PredictionPanel
    from .garbage import WindowCollector
    from .latent_space import LatentSpace
    from .layer_roles import LayerRoles
    from .recordings import ChainPanel, RecordingsPanel, Timeline
    from .model_picker import ModelPicker, ask_for_model, starting_folder
    from .patching import PatchingTab
    from .steering import SteeringTab
    from .surgeon import SurgeonDesk
    from .token_strip import TokenStrip, chip_text
    from .views import AttentionView, Moment, VectorView, WordsView
    from .word_light import WordLight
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
    explained = Signal(object, object)   # recording, Explanation
    run_started = Signal(int)   # the run id passed with "start"
    job_progress = Signal(str)
    job_done = Signal(object, str)       # result, or what went wrong
    idle = Signal(str)          # why it stopped early: a breakpoint, or ""
    command = Signal(str, object)

    def __init__(self, gguf: GGUFFile, tokenizer,
                 patch_table: PatchTable | None = None,
                 rule_engine=None) -> None:
        super().__init__()
        self.stepper = ExecutionStepper(gguf, tokenizer, patch_table=patch_table,
                                        rule_engine=rule_engine,
                                        weights=WeightCache(gguf))
        self.tracer = FlowTracer(self.stepper)
        self.trace_flow = True      # attach flow edges to events
        self.breakpoints = BreakpointManager()
        self.interrupt = threading.Event()
        self.explainer = Explainer(self.stepper)
        self.stop_explaining = threading.Event()
        self.stop_job = threading.Event()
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
            elif name == "explain":
                recording, positions = payload
                for position in positions:
                    found = self.explainer.explain(recording, position,
                                                   stop=self.stop_explaining.is_set)
                    if found is None:
                        break
                    self.explained.emit(recording, found)
            elif name == "job":
                self._run_job(payload)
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

    def _run_job(self, work) -> None:
        """Run ``work(progress, stop)`` and emit exactly one ``job_done``."""
        result, error = None, ""
        try:
            result = work(self.job_progress.emit, self.stop_job.is_set)
        except Stopped:
            error = "stopped"
        except Exception as exc:
            error = f"error: {exc}"
        self.job_done.emit(result, error)

    def _advance(self, name: str, payload) -> str:
        """Run one advancing command; returns the breakpoint hit, or ""."""
        if name == "start":
            prompt, max_new_tokens, *more = payload
            run_id = more[0] if more else 0
            temperature = more[1] if len(more) > 1 else 0.0
            self.interrupt.clear()
            self._matched = None
            self.stepper.sampler = (Sampler(temperature, seed=int(run_id)) if temperature
                                    else None)
            self.stepper.start(str(prompt), max_new_tokens=int(max_new_tokens))
            self.run_started.emit(run_id)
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


#: Recorded bytes after which a run is no longer recorded, and after which the
#: session forgets its oldest recordings.
RUN_LIMIT = 1_000_000_000
SESSION_LIMIT = 2_000_000_000

_ROWS = {"residual": RowKind.RESIDUAL, "ffn": RowKind.FFN, "head": RowKind.HEAD}

_PLAY_TEXT = "▶ Play (F6)"
_PAUSE_TEXT = "❚❚ Pause (F6)"
_BRANCH_TEXT = "Replay && diff"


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
        self.next_model: str | None = None      # opened once this window has closed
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
        self.tabs = QTabWidget()
        self.tabs.addTab(self.viewport, "Model")
        self._window.setCentralWidget(self.tabs)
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
        prompt_row.addWidget(QLabel("temperature:"))
        self.temperature_spin = QDoubleSpinBox()
        self.temperature_spin.setRange(0, 2)
        self.temperature_spin.setSingleStep(0.1)
        self.temperature_spin.setDecimals(1)
        self.temperature_spin.setToolTip(
            "0 always takes the likeliest next token; above 0 tokens are drawn at random, 1 with "
            "the model's own probabilities. Every Start draws anew")
        prompt_row.addWidget(self.temperature_spin)
        self.start_button = QPushButton("Start")
        self.start_button.clicked.connect(self._start)
        prompt_row.addWidget(self.start_button)
        layout.addLayout(prompt_row)
        self.tokens = TokenStrip(self._go_to_token)
        layout.addWidget(self.tokens.widget)
        self.timeline = Timeline()
        self.timeline.replay_button.clicked.connect(self._toggle_replay)
        self.timeline.slider.valueChanged.connect(self._scrub)
        layout.addWidget(self.timeline.widget)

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
        self.bp_layer = QLineEdit()
        self.bp_layer.setPlaceholderText("layer")
        self.bp_tensor = QLineEdit()
        self.bp_tensor.setPlaceholderText("tensor regex")
        self.bp_token = QLineEdit()
        self.bp_token.setPlaceholderText("token")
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
        self.replay_diff_button = QPushButton(_BRANCH_TEXT)
        self.replay_diff_button.clicked.connect(self._replay_diff)
        self._comparing_branches = False
        chain_row.addWidget(self.replay_diff_button)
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
            if op == EditOp.MASK:
                continue        # rules act on the stream; masks on attention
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
        self.recordings = RecordingsPanel()
        self.recordings.on_object = self._visit
        self.recordings.show_button.clicked.connect(self._show_selected_recording)
        self.recordings.compare_button.clicked.connect(self._compare_with_selected)
        self.recordings.save_button.clicked.connect(lambda: self._save_recording())
        self.recordings.open_button.clicked.connect(lambda: self._open_recording())
        self.chains = ChainPanel()
        self.chains.on_object = self._visit
        self.chains.trace_button.clicked.connect(self._trace_prediction)
        self.chains.trace_all_button.clicked.connect(self._trace_all)
        self.chains.log_button.clicked.connect(lambda: self._save_chain_log())
        self._window.tabifyDockWidget(inspector_dock, tools_dock)
        for title, panel in (("Chain", self.chains), ("Recordings", self.recordings),
                             ("Word", self.word_light)):
            dock = QDockWidget(title, self._window)
            dock.setWidget(panel.widget)
            self._window.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, dock)
            self._window.tabifyDockWidget(inspector_dock, dock)
        self.word_light.dock = dock
        inspector_dock.raise_()

        # -- the other tabs ---------------------------------------------------------
        self._job_done = None        # callback of the job on the worker, if any
        self._job_title = ""
        self.vectors, self.words = VectorView(), WordsView()
        self.attention = AttentionView()
        self.vectors.words = self._word_directions
        self.surgeon = SurgeonDesk(self)
        self.latent = LatentSpace(self)
        self.roles = LayerRoles(self)
        self.common = CommonGroundTab(self)
        self.patching = PatchingTab(self)
        self.steering = SteeringTab(self)
        self.concepts = ConceptsTab(self)
        self.circuit = CircuitTab(self)
        for title, view, tip in (
                ("Vectors", self.vectors, "each token's hidden state as a vector"),
                ("Words by layer", self.words, "what each layer would predict"),
                ("Attention", self.attention, "which tokens every head reads")):
            view.on_seek = self._seek_to
            self.tabs.setTabToolTip(self.tabs.addTab(view.widget, title), tip)
        self.tabs.setTabToolTip(
            self.tabs.addTab(self.latent.widget, "Latent space"),
            "lists of words as vectors: which are close, and how they group")
        self.tabs.setTabToolTip(
            self.tabs.addTab(self.roles.widget, "Layers && heads"),
            "what every layer, head and neuron mostly does")
        self.tabs.setTabToolTip(
            self.tabs.addTab(self.concepts.widget, "Concepts"),
            "what a prompt activates, in parts more readable than neurons")
        self.tabs.setTabToolTip(
            self.tabs.addTab(self.circuit.widget, "Circuit"),
            "how a prompt's words lead to its answer, through concepts")
        self.tabs.setTabToolTip(
            self.tabs.addTab(self.common.widget, "Common ground"),
            "how far another model's latent space maps onto this one's")
        self.tabs.setTabToolTip(
            self.tabs.addTab(self.surgeon.panel.widget, "Tensor Surgeon"),
            "compare two sets of prompts and edit the weights behind the difference")
        self.tabs.setTabToolTip(
            self.tabs.addTab(self.patching.widget, "Activation patching"),
            "copy activity from one prompt into another to see which parts cause the answer")
        self.tabs.setTabToolTip(
            self.tabs.addTab(self.steering.widget, "Steering"),
            "push the model toward a behavior while it writes, without changing its weights")

        # -- worker thread --------------------------------------------------------
        self.collector = WindowCollector(self)      # before a second thread exists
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
        self.controller.explained.connect(self._on_explained, Qt.ConnectionType.QueuedConnection)
        self.controller.checkpoint_ready.connect(self._on_checkpoint, Qt.ConnectionType.QueuedConnection)
        self.controller.job_progress.connect(self._on_job_progress, Qt.ConnectionType.QueuedConnection)
        self.controller.job_done.connect(self._on_job_done, Qt.ConnectionType.QueuedConnection)
        self.worker_thread.start()

        self._window.setWindowTitle(f"TensorTrace — {self.gguf.name}")
        self._window.resize(1500, 950)
        # start with the scene as large as the panels allow
        self._window.resizeDocks([controls_dock], [1], Qt.Orientation.Vertical)
        self._window.resizeDocks([inspector_dock], [430], Qt.Orientation.Horizontal)
        linear = sum(roles.is_linear for roles in self.desc.layers)
        self._window.statusBar().showMessage(
            f"loaded {model_path} · {self.desc.n_layers} layers · "
            f"{self.desc.n_heads} heads ({self.desc.n_kv_heads} kv)"
            + (f" · {linear} layers with linear attention" if linear else ""))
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
        # -- recordings: `shown` is on screen, up to event `_cursor`. While the
        # -- live run is shown at its end, new events are drawn as they come.
        self._model_info = model_info(self.gguf, self.desc)
        self.live: Recording | None = None
        self.shown: Recording | None = None
        self._cursor = -1
        self.diff: RecordingDiff | None = None   # B is shown while comparing
        self._replaying = False
        self._replay_timer = QTimer(self._window)
        self._replay_timer.setSingleShot(True)
        self._replay_timer.timeout.connect(self._replay_step)
        self._scrub_timer = QTimer(self._window)   # draws only the latest position
        self._scrub_timer.setSingleShot(True)
        self._scrub_timer.setInterval(15)
        self._scrub_timer.timeout.connect(
            lambda: self._seek(self.timeline.slider.value()))
        self._changed_layer: int | None = None     # where Follow changes looks
        self._play_timer = QTimer(self._window)
        self._play_timer.setSingleShot(True)
        self._play_timer.timeout.connect(self._play_step)
        # Long runs deliver events faster than the scene draws: coalesce them.
        self._redraw_timer = QTimer(self._window)
        self._redraw_timer.setSingleShot(True)
        self._redraw_timer.setInterval(30)
        self._redraw_timer.timeout.connect(self._redraw)

        self._wire_shortcuts()
        self.tabs.currentChanged.connect(self._tab_changed)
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

    def tokenizer_for(self, gguf: GGUFFile):
        """A tokenizer for another model, of the kind this one uses."""
        if isinstance(self.tokenizer, CharTokenizer):
            return CharTokenizer(gguf.tensor_infos["token_embd.weight"].shape[0])
        return LlamaCppTokenizer(str(gguf.path))

    def _wire_shortcuts(self) -> None:
        from PySide6.QtGui import QKeySequence, QShortcut

        QShortcut(QKeySequence("F10"), self._window, activated=self._step_over)
        QShortcut(QKeySequence("F11"), self._window, activated=self._step_into)
        QShortcut(QKeySequence("Shift+F11"), self._window, activated=self._step_out)
        QShortcut(QKeySequence("F8"), self._window, activated=self._next_token)
        QShortcut(QKeySequence("F6"), self._window, activated=self._toggle_play)
        QShortcut(QKeySequence("F7"), self._window, activated=self._show_interesting)
        QShortcut(QKeySequence("F"), self._window, activated=self._fly_to_selection)
        QShortcut(QKeySequence("F9"), self._window, activated=self._toggle_replay)
        QShortcut(QKeySequence("F4"), self._window, activated=self._trace_prediction)
        QShortcut(QKeySequence("F5"), self._window, activated=self._continue)
        QShortcut(QKeySequence("Esc"), self._window, activated=self._focus_viewport)
        QShortcut(QKeySequence("Ctrl+Z"), self._window, activated=self._undo_edit)
        QShortcut(QKeySequence("Ctrl+Y"), self._window, activated=self._redo_edit)

    def _build_view_bar(self) -> None:
        """Toolbar with camera presets, highlights, and scene toggles."""
        self._highlight_titles: list[str] = []
        self._highlight_index = -1
        self._followed_layer: int | None = None
        models = QToolBar("Model", self._window)
        models.setMovable(False)
        self._window.addToolBar(models)
        self.models = ModelPicker(self.gguf.path, self.open_model)
        self.models.add_to(models)
        self._window.addToolBarBreak()
        bar = QToolBar("Views", self._window)
        bar.setMovable(False)
        self._window.addToolBar(bar)
        self.view_bar = bar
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
        self.changes_action = bar.addAction("Follow changes")
        self.changes_action.setCheckable(True)
        self.changes_action.setToolTip(
            "move the camera to the layer that differs most from the previous "
            "token, or from recording A while comparing")
        self.changes_action.toggled.connect(self._toggle_follow_changes)
        bar.addWidget(QLabel(" Color: "))
        self.color_combo = QComboBox()
        self.color_combo.addItem("values", "values")
        self.color_combo.addItem("change from previous token", "previous")
        self.color_combo.addItem("difference from A", "difference")
        self.color_combo.addItem("a word", "word")
        self.color_combo.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.color_combo.currentIndexChanged.connect(self._recolor)
        bar.addWidget(self.color_combo)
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
        self._build_arc_bar()

    def _build_arc_bar(self) -> None:
        """The word box, and the legend of the attention arcs, which filters them."""
        self._window.addToolBarBreak()
        self.word_bar = QToolBar("Word", self._window)
        self.word_bar.setMovable(False)
        self._window.addToolBar(self.word_bar)
        self.word_light = WordLight(self)
        self.word_light.add_to(self.word_bar)
        bar = QToolBar("Attention arcs", self._window)
        bar.setMovable(False)
        self._window.addToolBar(bar)
        self.arc_bar = bar
        self.arcs_action = bar.addAction("Attention arcs")
        self.arcs_action.setCheckable(True)
        self.arcs_action.setChecked(True)
        self.arcs_action.setToolTip(
            "curves from each token to the earlier tokens it read, in every layer: "
            "brighter means more attention; click one for details")
        self.arcs_action.toggled.connect(self._toggle_arcs)
        bar.addWidget(QLabel(" Head: "))
        self.head_buttons = []
        for head in range(self.desc.most_heads):
            button = QToolButton()
            button.setText(str(head))
            button.setCheckable(True)
            button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            button.setToolTip(f"show only head {head}'s arcs; press again for all")
            color = "#%02x%02x%02x" % head_color(head)
            button.setStyleSheet(
                f"QToolButton {{ background: {color}; color: black; min-width: 18px;"
                " border: 2px solid transparent; border-radius: 3px; }"
                "QToolButton:checked { border-color: white; font-weight: bold; }"
                "QToolButton:disabled { background: #555; }")
            button.clicked.connect(lambda on, h=head: self._show_head(h if on else None))
            bar.addWidget(button)
            self.head_buttons.append(button)

    def _toggle_arcs(self, on: bool) -> None:
        self.graph.show_arcs = on
        for button in self.head_buttons:
            button.setEnabled(on)
        if not on and self.inspector.current_arc is not None:
            self._drop_arc()
        self.graph.arcs_dirty = True
        self.renderer.update()

    def _show_head(self, head: int | None) -> None:
        """Show one head's arcs, or every head's (``None``)."""
        for number, button in enumerate(self.head_buttons):
            button.setChecked(number == head)
        self.graph.arc_head = head
        self.graph.arcs_dirty = True
        self.renderer.update()

    def _drop_arc(self) -> None:
        """Forget the selected arc, if one is selected."""
        if self.inspector.current_arc is not None:
            self.graph.select_arc(None)
            self.inspector.clear()

    # --------------------------------------------------------------- tabs

    def _show_model(self) -> None:
        """Bring the 3-D scene to the front, for anything that moves its camera."""
        self.tabs.setCurrentWidget(self.viewport)

    def _tab_changed(self, _index: int) -> None:
        model = self.tabs.currentWidget() is self.viewport
        self.view_bar.setEnabled(model)
        self.arc_bar.setEnabled(model)
        self.word_bar.setEnabled(model)
        self.renderer.paused = not model     # drawing a hidden scene is wasted
        if model:
            self._followed_layer = self._changed_layer = None
            self._trace_stale = True
            if self._last_event is not None:
                self._redraw()
            else:
                self.renderer.update()
            self._focus_viewport()
        elif self.tabs.currentWidget() is self.latent.widget:
            self.latent.opened()
        elif self.tabs.currentWidget() is self.roles.widget:
            self.roles.opened()
        elif self.tabs.currentWidget() is self.common.widget:
            self.common.sync()
        elif self.tabs.currentWidget() is self.concepts.widget:
            self.concepts.opened()
        elif self.tabs.currentWidget() is self.circuit.widget:
            self.concepts.opened()              # finds the set that both tabs use
            self.circuit.sync()
        elif self.tabs.currentWidget() in (self.patching.widget, self.steering.widget):
            self.patching.sync()
            self.steering.sync()
        else:
            self._sync_views()

    def _moment(self) -> "Moment | None":
        if self.shown is None or self._last_event is None or self._cursor < 0:
            return None
        return Moment(self.shown, self.last_point.token_pos, self.last_point.layer,
                      self.diff)

    def _sync_views(self) -> None:
        """Update the tab in front, if it is one of the flat views."""
        for view in (self.vectors, self.words, self.attention):
            if self.tabs.currentWidget() is view.widget:
                view.show_moment(self._moment())
        if self.tabs.currentWidget() is self.words.widget:
            self._work_out_words()

    def _seek_to(self, position: int, layer: int) -> None:
        if self.shown is not None and position < len(self.shown.starts):
            self._stop_replay()
            self._stop_play()
            self._seek(self.shown.index_of(position, layer))

    def _same_weights(self, recording: Recording) -> bool:
        """Whether the weights in use are those the recording was made with."""
        made = [label for label in recording.edits if label.startswith(PREFIX)]
        return (recording.model["fingerprint"] == self._model_info["fingerprint"]
                and made == self._surgery_labels())

    def _surgery_labels(self) -> list[str]:
        return [PREFIX + s.label for s in self.patch_table.surgeries]

    def _word_directions(self, ids: list[int]):
        """Where the stream must point to make these tokens likely."""
        if self.desc.streams or not self._same_weights(self.shown):
            return None
        read, desc = self.controller.stepper.read, self.desc
        scale = read(desc.output_norm)
        return np.stack([read(desc.output or desc.token_embd, (i,)).reshape(-1) * scale
                         for i in ids])

    def _work_out_words(self) -> None:
        """Fill in the Words tab, when the worker has nothing else to do."""
        recording, positions = self.shown, self.words.missing
        if not positions or self._pending or self.job_running:
            return
        if self.desc.streams:
            self._status("reading layers as words is not supported yet for Qwen 4")
            return
        if not self._same_weights(recording):
            self._status("reading layers as words needs the weights this was recorded with")
            return
        stepper, decode = self.controller.stepper, self.tokenizer.decode

        def work(progress, stop):
            streams = np.concatenate([path(recording, p)[1:] for p in positions])
            ids, chances = read_as_words(stepper, streams)
            rows = [[(decode([int(i)]), float(c)) for i, c in zip(*row)]
                    for row in zip(ids, chances)]
            n = len(rows) // len(positions)
            return {p: rows[k * n:(k + 1) * n] for k, p in enumerate(positions)}

        def done(words, error: str) -> None:
            if error:
                self._status(error)
                return
            recording.words.update(words)
            self._sync_views()
        self.run_job("reading the layers as words", work, done)

    # --------------------------------------------------------------- jobs

    @property
    def job_running(self) -> bool:
        return self._job_done is not None

    def run_job(self, title: str, work, done) -> bool:
        """Run ``work(progress, stop)`` on the worker, then ``done(result, error)``
        here. One at a time, and not while a run advances: ``False`` if refused."""
        if self.job_running or self._pending or self._playing:
            return False
        self._job_done, self._job_title = done, title
        self.controller.stop_explaining.set()
        self.controller.stop_job.clear()
        self._send("job", work)
        self._status(title + "...")
        return True

    def stop_job(self) -> None:
        self.controller.stop_job.set()

    def _on_job_progress(self, text: str) -> None:
        self._status(f"{self._job_title}: {text}")
        if self.tabs.currentWidget() is self.surgeon.panel.widget:
            self.surgeon.say(text)
        elif self.tabs.currentWidget() is self.latent.widget:
            self.latent.say(f"{self._job_title}: {text}")
        elif self.tabs.currentWidget() is self.roles.widget:
            self.roles.say(f"{self._job_title}: {text}")
        elif self.tabs.currentWidget() is self.common.widget:
            self.common.say(f"{self._job_title}: {text}")
        for tab in (self.patching, self.steering, self.concepts, self.circuit):
            if self.tabs.currentWidget() is tab.widget:
                tab.say(f"{self._job_title}: {text}")

    def _on_job_done(self, result, error: str) -> None:
        done, self._job_done = self._job_done, None
        if self._status_text().startswith(self._job_title):
            self._status(error or "ready")
        done(result, error)
        self.surgeon.sync()
        self.latent.sync()
        self.roles.sync()
        self.common.sync()
        self.patching.sync()
        self.steering.sync()
        self.concepts.sync()
        self.circuit.sync()

    def _busy_with_job(self) -> bool:
        if self.job_running:
            self._status(f"still {self._job_title}: wait, or press Stop in the tab that started it")
        return self.job_running

    def show_comparison(self, diff: RecordingDiff) -> None:
        """Put both recordings on the list and show B against A."""
        self._stop_play()
        for recording in (diff.a, diff.b):
            if not any(recording is r for r in self.recordings.recordings):
                self.recordings.recordings.append(recording)
        self._show_recording(diff.b)
        self._seek(len(diff.b) - 1)
        self._begin_comparison(diff)

    def open_object(self, kind: str, layer: int, index: int) -> None:
        """Select a head or neuron in the scene and fly to it."""
        self._show_model()
        self._on_pick(self.graph.hit_of(_ROWS[kind], layer, index))
        self._fly_to_selection()

    def surgeries_changed(self, made: str = "") -> None:
        """The weights differ now: say so wherever old results are shown."""
        if made:
            self._note_edit(PREFIX + made)
        self._refresh_selection()
        self.word_light.weights_changed()
        self.surgeon.sync()
        self._status("weights changed: press Start to run a prompt with them")

    # ------------------------------------------------------------- camera

    def _set_view(self, name: str, layer: int | None = None) -> None:
        self._show_model()
        self.follow_action.setChecked(False)
        self.changes_action.setChecked(False)
        self.highlight_label.clear()
        self._focused = None
        self.renderer.view(name, layer)
        self.renderer.update()
        self._focus_viewport()

    def _show_layer(self, layer: int) -> None:
        self._set_view("layer", layer)

    def _toggle_follow(self, on: bool) -> None:
        self._followed_layer = None
        if on:
            self.changes_action.setChecked(False)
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
        self._show_model()
        self._stop_play()
        self.follow_action.setChecked(False)
        self.changes_action.setChecked(False)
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
            self._status("click a sphere or an arc first")
            return
        self._show_model()
        self.follow_action.setChecked(False)
        self.changes_action.setChecked(False)
        self.highlight_label.clear()
        fly = self.renderer.fly_controls
        start = fly.camera_pose()
        arc = self.inspector.current_arc
        trace = None if arc is not None else self.inspector.trace(hit)
        self._focused = None if trace is None else (hit.kind, hit.layer, hit.index[0])
        if arc is not None:
            tokens = self.shown.tokens if self.shown is not None else []
            self.renderer.show_arc(arc, tuple(
                f"{p + 1} {chip_text(tokens[p][1]) if p < len(tokens) else ''}"
                for p in (arc.key_token, arc.query_token)))
        else:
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
        if hit is not None and self.inspector.current_arc is None:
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
            self._prompt_tokens = tokens
        except Exception as exc:
            self._on_error(str(exc))
            return False
        # The strip now describes a new prompt, so leave the old run behind.
        self._stop_play()
        self._active = False
        self.live = None
        self._leave_recording()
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
        if self._busy_with_job():
            return False
        if not self._tokenize():
            return False
        needed = len(self.tokens) + self.generate_spin.value()
        capacity = self.controller.stepper.kv_capacity
        if needed > capacity:
            self._status(f"error: {needed} tokens needed, but a run holds at most {capacity}")
            return False
        self._run_id += 1
        self._advance("start", (self.prompt_edit.text(), self.generate_spin.value(),
                                self._run_id, self.temperature_spin.value()))
        self._focus_viewport()
        return True

    def _advance(self, name: str, payload=None, long: bool = False) -> None:
        self.controller.stop_explaining.set()   # stepping comes first
        self._pending += 1
        self._long_run = long
        self._sync_play_button()
        self._send(name, payload)

    def _request(self, name: str, payload=None, long: bool = False) -> None:
        """A step control was used: start a run if needed, then advance."""
        if self._busy_with_job():
            return
        self._stop_play()
        self._go_live()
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
        self._go_live()
        self._request("run_to_token", max(0, self.tokens.current) + 1, long=True)

    def _continue(self) -> None:
        self._request("continue_until", long=True)

    def _go_to_token(self, position: int) -> None:
        """A chip was clicked: show that token's result, or run up to it."""
        if self.shown is not None and position < len(self.shown.starts):
            self._stop_replay()
            self._stop_play()
            self._seek(self.shown.end_of(position))
        elif self.shown is not None and self.shown is not self.live:
            self._status("this recording ends before that token")
        else:
            self._run_to_token(position)

    def _run_to_token(self, position: int) -> None:
        self._request("run_to_token", position, long=True)

    # ------------------------------------------------------------ playing

    def _toggle_play(self) -> None:
        self._go_live()
        if not self._playing and self._busy_with_job():
            return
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

    # ---------------------------------------------------------- recordings

    @property
    def _at_live_end(self) -> bool:
        return (self._active and self.shown is self.live
                and self._cursor == len(self.live) - 1)

    def _go_live(self) -> None:
        """Return from a replay to where the live run is."""
        self._stop_replay()
        if self._active and not self._at_live_end:
            self._show_recording(self.live)
            self._seek(len(self.live) - 1)

    def _leave_recording(self) -> None:
        self._stop_replay()
        self._drop_arc()
        self.shown = None
        self._cursor = -1
        self._end_comparison()
        self.graph.set_chain([])
        self.chains.show_explanation(None, None)
        self._sync_timeline()
        self._sync_views()

    def _end_comparison(self) -> None:
        self.diff = None
        if self.color_combo.currentData() == "difference":
            self.color_combo.setCurrentIndex(0)

    def _clear_scene(self) -> None:
        self.graph.reset()
        self.word_light.color()     # it is not part of any run
        self.record.clear()
        self._trace_stale = True
        self.renderer.hud.reset()
        self.predictions.clear()
        self.operations.clear()
        self._followed_layer = None

    def _show_recording(self, recording: Recording) -> None:
        """Put a recording on the timeline; :meth:`_seek` then draws it."""
        if recording is self.shown:
            return
        self._stop_replay()
        if self.diff is not None and recording is not self.diff.b:
            self._end_comparison()
        self._drop_arc()     # it belongs to the run it was clicked in
        self.shown = recording
        self._cursor = -1
        self.tokens.set_tokens(recording.tokens[:recording.n_prompt])
        for token in recording.tokens[recording.n_prompt:]:
            self.tokens.append(*token, generated=True)
        self._forget_old_recordings()
        self.recordings.refresh(self.shown)

    def _forget_old_recordings(self) -> None:
        kept = self.recordings.recordings
        in_use = [self.shown, self.live] + ([self.diff.a] if self.diff else [])
        for recording in list(kept):
            if sum(r.n_bytes for r in kept) <= SESSION_LIMIT:
                break
            if not any(recording is r for r in in_use):
                kept.remove(recording)

    def _seek(self, index: int) -> None:
        """Show the recording as it was right after event ``index``."""
        recording = self.shown
        if recording is None or not len(recording):
            return
        index = min(max(index, 0), len(recording) - 1)
        if index == self._cursor:
            self._sync_timeline()
            return
        here = self._cursor
        near = 0 <= here < index and (
            recording.events[index].point.token_pos
            - recording.events[here].point.token_pos <= 1)
        if near:
            events = recording.events[here + 1:index + 1]
        else:
            self._clear_scene()
            events = recording.rebuild(index)
        for ev in events:
            self._show_event(ev)
        self.renderer.hud.step_index = index + 1
        self._cursor = index
        self._trace_stale = True
        self._redraw_timer.stop()
        self._redraw()

    def _sync_timeline(self) -> None:
        self.timeline.show_position(
            self._cursor, 0 if self.shown is None else len(self.shown),
            live=self._active and self.shown is self.live)

    def _scrub(self, _value: int) -> None:
        self._stop_replay()
        self._stop_play()
        if not self._scrub_timer.isActive():
            self._scrub_timer.start()

    def _toggle_replay(self) -> None:
        if self._replaying:
            self._stop_replay()
            return
        if self.shown is None or not len(self.shown):
            self._status("nothing recorded yet: run a prompt, or open a recording")
            return
        self._stop_play()
        if self._long_run:
            self.controller.interrupt.set()
        if self._cursor >= len(self.shown) - 1:
            self._seek(0)
        self._replaying = True
        self.timeline.set_playing(True)
        self._replay_timer.start(0)

    def _replay_step(self) -> None:
        if not self._replaying:
            return
        began = time.monotonic()
        unit = self.timeline.unit_combo.currentData()
        self._seek(self.shown.advance(self._cursor, unit))
        if self._cursor >= len(self.shown) - 1:
            self._stop_replay()
            return
        rate = self.speed_slider.value() * Timeline.RATES[unit]
        wait = 1.0 / rate - (time.monotonic() - began)
        self._replay_timer.start(max(1, int(wait * 1000)))

    def _stop_replay(self) -> None:
        self._replaying = False
        self._replay_timer.stop()
        self.timeline.set_playing(False)

    def _show_selected_recording(self) -> None:
        recording = self.recordings.selected
        if recording is None:
            self._status("select a recording first")
        elif not len(recording):
            self._status("that recording is empty")
        else:
            self._stop_play()
            self._show_recording(recording)
            self._seek(0 if self._cursor < 0 else self._cursor)

    def _save_recording(self, path: str = "") -> None:
        recording = self.recordings.selected or self.shown
        if recording is None:
            self._status("nothing recorded yet")
            return
        path = path or QFileDialog.getSaveFileName(
            self._window, "Save recording", "run.ttrec", "Recordings (*.ttrec)")[0]
        if not path:
            return
        try:
            recording.save(path)
        except OSError as exc:
            self._on_error(str(exc))
            return
        self._status(f"saved {path}")

    def _open_recording(self, path: str = "") -> None:
        path = path or QFileDialog.getOpenFileName(
            self._window, "Open recording", "", "Recordings (*.ttrec)")[0]
        if not path:
            return
        try:
            recording = Recording.load(path)
            if recording.model["shape"] != self._model_info["shape"]:
                raise ValueError(f"this recording is of {recording.model['name']}, "
                                 "which has a different size than the open model")
            if not len(recording):
                raise ValueError("this recording is empty")
        except (ValueError, OSError) as exc:
            self._on_error(str(exc))
            return
        self._stop_play()
        self.recordings.recordings.append(recording)
        self._show_recording(recording)
        self._seek(0)
        self._status(f"opened {path}: press F9 to replay it")

    # ---------------------------------------------------------- comparing

    def _compare_with_selected(self) -> None:
        a, b = self.recordings.selected, self.shown
        if a is None or b is None or a is b or not len(a) or not len(b):
            self._status("show one recording, select a different one, then compare")
            return
        self._stop_play()
        if self._long_run:
            self._status("still running: press F6 to pause, then compare")
            return
        self._begin_comparison(RecordingDiff(a, b))

    def _begin_comparison(self, diff: RecordingDiff) -> None:
        self.diff = diff
        self.recordings.show_diff(self.diff)
        self.color_combo.setCurrentIndex(self.color_combo.findData("difference"))
        self._recolor()
        self._sync_views()
        self._status("colors show the difference from A; click a line to go there")

    def _reference_passes(self) -> dict:
        """The layers the shown token is compared with."""
        if self.shown is None or self._last_event is None:
            return {}
        position = self.last_point.token_pos
        if self.diff is not None and self.color_combo.currentData() != "previous":
            match = self.diff.a_of.get(position)
            return {} if match is None else self.diff.a.passes(match)
        return self.shown.passes(position - 1) if position > 0 else {}

    def _sync_changes(self) -> None:
        """Update the difference colors, and where Follow changes looks."""
        colored = self.color_combo.currentData() in ("previous", "difference")
        if not colored and not self.changes_action.isChecked():
            return
        position = self.last_point.token_pos
        reference = self._reference_passes()
        diffs = {layer: layer_diff(run, reference[layer])
                 for layer, run in self.record.layers.items()
                 if run.token_pos == position and layer in reference}
        if colored:
            self.graph.set_changes(diffs)
        if self.changes_action.isChecked():
            changes = {layer: diff.change for layer, diff in diffs.items()
                       if layer > 0 and diff.change > 0}   # layer 0 always dwarfs the rest
            layer = max(changes, key=changes.get) if changes else None
            if layer is not None and layer != self._changed_layer:
                self._changed_layer = layer
                self._focused = None
                fly = self.renderer.fly_controls
                start = fly.camera_pose()
                self.renderer.view("layer", layer)
                fly.glide_from(start)
                self.highlight_label.setText(f"  layer {layer} changed most")

    def _toggle_follow_changes(self, on: bool) -> None:
        self._changed_layer = None
        self.highlight_label.clear()
        if on:
            self.follow_action.setChecked(False)
            self._sync_changes()
            self.renderer.update()

    def _recolor(self) -> None:
        mode = self.color_combo.currentData()
        if mode == "difference" and self.diff is None:
            self._status("nothing to compare yet: pick a recording in the Recordings tab")
            self.color_combo.setCurrentIndex(0)
            return
        if mode == "word" and self.word_light.found is None:
            self.color_combo.setCurrentIndex(0)
            self._status("type a word in the box above the scene and press Light up")
            self.word_light.edit.setFocus()
            return
        self.word_light.clear_action.setEnabled(mode == "word")
        self.graph.clear_diff()
        self.word_light.color()
        if self._last_event is not None:
            self._sync_changes()
        self.renderer.update()

    def _visit(self, position: int, kind: str | None, layer: int, index: int) -> None:
        """Go to an object listed in a panel, at the token it was listed for."""
        self._stop_replay()
        self._stop_play()
        if self.shown is None or position >= len(self.shown.starts):
            return
        self._show_model()
        self._seek(self.shown.end_of(position))
        if kind is None:
            self.follow_action.setChecked(False)
            self.changes_action.setChecked(False)
            self._focused = None
            self.renderer.view("layer", layer)
            self.renderer.update()
            return
        self._on_pick(self.graph.hit_of(_ROWS[kind], layer, index))
        self._fly_to_selection()

    # ------------------------------------------------------- explanations

    def _trace_prediction(self) -> None:
        """Trace the shown token's prediction, or the last finished one's."""
        if self.shown is None or not self.shown.top:
            self._status("run at least one token to its prediction first")
            return
        position = self._predicted_from()
        if position < 0:
            self._status("go to the end of a token first: nothing is predicted yet")
            return
        self._request_traces([position])

    def _predicted_from(self) -> int:
        """The token whose prediction is on screen: the shown one once it is finished,
        and until then the one before it."""
        position = self.last_point.token_pos
        if not self.shown.complete(position) or self._cursor < self.shown.end_of(position):
            position -= 1
        return position

    def _trace_all(self) -> None:
        if self.shown is None or not self.shown.top:
            self._status("run at least one token to its prediction first")
            return
        self._request_traces(sorted(self.shown.top))

    def _request_traces(self, positions: list[int]) -> None:
        recording = self.shown
        if self.desc.streams:
            self._status("tracing a prediction is not supported yet for Qwen 4")
            return
        if not self._same_weights(recording):
            self._status("tracing needs the weights this was recorded with: "
                         f"{recording.model['name']}, with the same surgeries")
            return
        if self._busy_with_job():
            return
        if self._pending:
            self._status("still running: pause first, then trace")
            return
        wanted = [p for p in positions if p not in recording.explanations]
        if not wanted:
            self._show_chain()
            self.renderer.update()
            return
        self.controller.stop_explaining.clear()
        self._send("explain", (recording, wanted))
        self._status(f"tracing {len(wanted)} prediction(s), a few seconds each...")

    def _on_explained(self, recording: Recording, found) -> None:
        recording.explanations[found.position] = found
        self._show_chain()
        self.renderer.update()
        self._status(f"traced token {found.position + 1}: "
                     + chain_text(found, recording.tokens)[:300])

    def _show_chain(self) -> None:
        """Show the shown token's chain in the panel and in the scene."""
        found = None
        if self.shown is not None and self._last_event is not None:
            found = self.shown.explanations.get(self._predicted_from())
        self.chains.show_explanation(found, self.shown)
        self.graph.set_chain([] if found is None else [
            (_ROWS[part.kind], part.layer, part.index) if part.kind in _ROWS
            else (RowKind.TOKEN, -1, part.token)
            for part in found.chain if part.kind != "experts"])

    def _save_chain_log(self, path: str = "") -> None:
        """Write the traced predictions as text."""
        if self.shown is None or not self.shown.explanations:
            self._status("trace a prediction first")
            return
        path = path or QFileDialog.getSaveFileName(
            self._window, "Save chain log", "chains.txt", "Text (*.txt)")[0]
        if not path:
            return
        try:
            with open(path, "w", encoding="utf-8") as out:
                out.write(explanation_log(self.shown))
        except OSError as exc:
            self._on_error(str(exc))
            return
        self._status(f"saved {path}")

    def _note_edit(self, label: str) -> None:
        if self._active and not self._finished and self.live is not None:
            self.live.edits.append(label)
            self.recordings.refresh(self.shown)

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
        self._go_live()   # edits act on the run, not on its recording
        record = build_edit(hit, op, value, lifetime, self.last_point)
        try:
            self.ledger.commit(record)
        except ValueError as exc:
            self._status(str(exc))
            return
        self._note_edit(record.label)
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
        if self.patch_table.surgeries and not self.job_running:
            n += len(self.patch_table.surgeries)
            self.surgeon.undo_all()
        self._status(f"reverted {n} edit(s) — pristine model state")

    def _refresh_edits(self) -> None:
        self.steering.edits_changed()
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
        self._go_live()
        records = apply_chain(self.chain, self.last_point)
        try:
            for record in records:
                self.patch_table.check(record)
        except ValueError as exc:
            self._status(f"chain not applied: {exc}")
            return
        for record in records:
            self.ledger.commit(record)
            self._note_edit(record.label)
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
            self._status("enter a value for the rule" + (
                ": low,high" if op == EditOp.CLAMP else ""))
            return
        rule = TampRule(
            condition=condition, tensor="residual", index=(slice(None),),
            op=op, value=value, lifetime=self.rule_lifetime.lifetime,
            label=f"rule: {condition}", max_fires=1 << 30)
        try:
            self.patch_table.check(EditRecord(
                rule.tensor, rule.index, op, value, rule.scope, rule.lifetime, rule.label,
                self.last_point))
        except ValueError as exc:
            self._status(str(exc))
            return
        self.rule_engine.add(rule)
        self._note_edit(rule.label)
        self._status(f"rule added: {condition}")

    def _replay_diff(self) -> None:
        if self._comparing_branches:
            self.stop_job()
            return
        if self._busy_with_job():
            return
        self._stop_play()
        self._go_live()
        self._send("snapshot")

    def _on_checkpoint(self, checkpoint) -> None:
        """Replay it with and without the edits, on the worker."""
        from tensortrace.exec import Branch, run_branch
        from tensortrace.scene import compute_diff

        # as they are now: both may change while the job runs
        table = self.patch_table.copy(replay_from=ExecPoint(
            -1, OpType.EMBED_LOOKUP, checkpoint.kv_len))
        rules = RuleEngine([replace(rule, _fires=0) for rule in self.rule_engine.rules])
        weights = self.controller.stepper.weights

        def work(progress, stop):
            progress("without the edits")
            clean = run_branch(self.gguf, self.tokenizer, Branch("clean", checkpoint),
                               max_new_tokens=3, weights=weights, stop=stop)
            progress("with the edits")
            edited = run_branch(self.gguf, self.tokenizer,
                                Branch("edited", checkpoint, patch_table=table, rules=rules),
                                max_new_tokens=3, weights=weights, stop=stop)
            return compute_diff(clean, edited, self.desc, decode=self.tokenizer.decode)

        def done(diff, error: str) -> None:
            self._comparing_branches = False
            self.replay_diff_button.setText(_BRANCH_TEXT)
            if diff is None:
                self._status(f"Replay & diff: {error}")
                return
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

        if self.run_job("replaying both branches", work, done):
            self._comparing_branches = True
            self.replay_diff_button.setText("Stop comparing")
        else:
            self._status("wait until the run pauses, then press Replay & diff")

    # ------------------------------------------------------------ events

    def _on_pick(self, hit) -> None:
        """A sphere or an arc was clicked, or empty space (``None``)."""
        if isinstance(hit, Arc):
            self.graph.select_arc(hit)
            self._report_arc(hit)
        elif hit is None:
            if self.graph.selected is None and self.graph.selected_arc is None:
                return
            self.graph.deselect()
            self.inspector.clear()
        else:
            self.graph.select(hit.kind, hit.layer, hit.index[0])
            self.inspector.show_hit(hit)
            if self.word_light.on and hit.kind in (RowKind.FFN, RowKind.HEAD):
                self._status(f"“{self.word_light.found.word}”: " + self.word_light.describe(
                    "ffn" if hit.kind == RowKind.FFN else "head", hit.layer, hit.index[0]))
        self.renderer.update()

    def _report_arc(self, arc: Arc) -> None:
        run = None
        if self.shown is not None and arc.query_token < len(self.shown.starts):
            run = self.shown.passes(arc.query_token).get(arc.layer)
        self.inspector.show_arc(
            arc, self.graph.hit_of(RowKind.HEAD, arc.layer, arc.head),
            arc_sections(arc, self.shown.tokens if self.shown is not None else [],
                         None if run is None else attention_shares(run.attention)))

    def _on_run_started(self, run_id: int) -> None:
        if run_id != self._run_id:
            return  # superseded before it began
        self._active = True
        self._finished = False
        self.step_count = 0
        self.live = Recording(self._model_info, self.prompt_edit.text(),
                              self._prompt_tokens, self.tokenizer.decode)
        self.live.edits = ([record.label for record in self.ledger.active()]
                           + [rule.label for rule in self.rule_engine.rules]
                           + self._surgery_labels())
        self.recordings.recordings.append(self.live)
        self._show_recording(self.live)
        self._clear_scene()

    def _on_event(self, ev: StepEvent) -> None:
        if not self._active:
            return  # left over from a run that was replaced
        self.step_count += 1
        at_end = self.shown is self.live and self._cursor == len(self.live) - 1
        generated = len(self.live.tokens)
        kept = self.live.n_bytes < RUN_LIMIT and self.live.append(ev)
        if len(self.live.tokens) > generated and self.shown is self.live:
            self.tokens.append(*self.live.tokens[-1], generated=True)
        if kept and ev.point.op in (OpType.EMBED_LOOKUP, OpType.LOGITS):
            self.recordings.refresh(self.shown)   # its length and title grow
        if at_end:   # otherwise an earlier moment is on screen
            if kept:
                self._cursor = len(self.live) - 1
            self._show_event(ev)
            if not self._redraw_timer.isActive():
                self._redraw_timer.start()
        elif self.shown is self.live:
            self._sync_timeline()

    def _show_event(self, ev: StepEvent) -> None:
        """Fold an event, live or recorded, into everything on screen."""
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
            self.predictions.show_logits(ev.values, position, self.tokenizer.decode)
        self.tokens.set_current(position)

    def _redraw(self) -> None:
        """Draw the scene and the progress text for the latest event."""
        if self._last_event is None:
            return
        began = time.monotonic()
        self._sync_changes()
        self._show_chain()
        self._follow()
        if self._trace_stale:
            self._refresh_selection()
        self.renderer.update()
        self._sync_views()
        self.operations.show_event(self._last_event)
        point = self.last_point
        self.position_label.setText(
            f"token {point.token_pos + 1}/{len(self.tokens)} · "
            f"layer {point.layer} · {point.op.name} · {self._last_event.tensor}")
        self._sync_timeline()
        what = f"step {self.step_count}" if self._at_live_end else "replay"
        self._status(f"{what} · [tok {point.token_pos}] "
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
        self._sync_views()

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

    def _status_text(self) -> str:
        return self._window.statusBar().currentMessage()

    # ------------------------------------------------------------ lifecycle

    def open_model(self, path: str) -> None:
        """Close this window and open another model (see :func:`run_shell`)."""
        if self.live is not None or len(self.ledger):
            answer = QMessageBox.question(
                self._window, "Open another model?",
                f"Open {Path(path).name}? The current run, its edits, and recordings that you "
                "have not saved will be closed.")
            if answer != QMessageBox.StandardButton.Yes:
                return
        self.next_model = path
        self._window.close()
        self.app.quit()

    def show(self) -> None:
        self._window.show()
        self._focus_viewport()

    def close(self) -> None:
        self._stop_play()
        self._stop_replay()
        self._scrub_timer.stop()
        self._redraw_timer.stop()
        self.controller.stop_explaining.set()
        self.controller.interrupt.set()
        self.controller.stop_job.set()
        self.worker_thread.quit()
        self.worker_thread.wait(2000)
        self.collector.stop()
        if len(self.intervention_log):
            self.intervention_log.write("tensortrace-interventions.json")
        self.renderer.close()
        self.gguf.close()


def run_shell(model_path: str | None, prompt: str = "", tokenizer: str = "auto") -> int:
    """Entry point used by ``tensortrace ui``; returns the Qt exit code.

    Without a model it asks for one. Choosing another model in the window opens
    a new window for it, with the same prompt.
    """
    app = QApplication.instance() or QApplication([])
    path = model_path or ask_for_model(folder=starting_folder())
    code, place = 0, None
    while path is not None:
        shell = TensorTraceShell(path, prompt=prompt, tokenizer_choice=tokenizer)
        if place is not None:
            shell._window.restoreGeometry(place)
        shell.show()
        code = app.exec()
        path, prompt = shell.next_model, shell.prompt_edit.text()
        place = shell._window.saveGeometry()
        shell.close()
        shell._window.deleteLater()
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
