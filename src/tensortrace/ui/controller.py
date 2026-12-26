"""The worker thread's side of the window: it runs the model, one command at a time."""

from __future__ import annotations

import threading

from PySide6.QtCore import QObject, Signal, Slot

from tensortrace.edits import PatchTable
from tensortrace.exec import (
    Breakpoint, BreakpointManager, ExecutionStepper, Explainer, FlowTracer, Sampler, Stopped,
    WeightCache,
)
from tensortrace.exec.events import StepEvent
from tensortrace.gguf import GGUFFile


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
