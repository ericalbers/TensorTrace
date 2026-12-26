"""Recordings in the window: the timeline, replaying, saving and comparing.

`shown` is the recording on screen, up to event `cursor`. While the live run is
shown at its end, the shell draws new events as they come.
"""

from __future__ import annotations

import time

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QFileDialog

from tensortrace.analysis import RecordingDiff
from tensortrace.exec import Recording, model_info
from tensortrace.exec.events import OpType, StepEvent

from .recordings import RecordingsPanel, Timeline

#: Recorded bytes after which a run is no longer recorded, and after which the
#: session forgets its oldest recordings.
RUN_LIMIT = 1_000_000_000
SESSION_LIMIT = 2_000_000_000


class Playback:
    """Which recording is on screen, and at which moment."""

    def __init__(self, shell) -> None:
        self.shell = shell
        self.timeline = Timeline()
        self.timeline.replay_button.clicked.connect(self.toggle_replay)
        self.timeline.slider.valueChanged.connect(self._scrub)
        self.recordings = RecordingsPanel()
        self.recordings.on_object = self.shell._visit
        self.recordings.show_button.clicked.connect(self._show_selected)
        self.recordings.compare_button.clicked.connect(self._compare_with_selected)
        self.recordings.save_button.clicked.connect(lambda: self.save())
        self.recordings.open_button.clicked.connect(lambda: self.open())
        self.model_info = model_info(self.shell.gguf, self.shell.desc)
        self.live: Recording | None = None
        self.shown: Recording | None = None
        self.cursor = -1
        self.diff: RecordingDiff | None = None   # B is shown while comparing
        self.replaying = False
        self._replay_timer = QTimer(self.shell._window)
        self._replay_timer.setSingleShot(True)
        self._replay_timer.timeout.connect(self._replay_step)
        self._scrub_timer = QTimer(self.shell._window)   # draws only the latest position
        self._scrub_timer.setSingleShot(True)
        self._scrub_timer.setInterval(15)
        self._scrub_timer.timeout.connect(
            lambda: self.seek(self.timeline.slider.value()))

    def begin(self, prompt: str, tokens: list, edits: list[str]) -> None:
        """Record a new live run, and show it."""
        self.live = Recording(self.model_info, prompt, tokens, self.shell.tokenizer.decode)
        self.live.edits = edits
        self.recordings.recordings.append(self.live)
        self.show(self.live)

    def record(self, ev: StepEvent) -> bool:
        """Add an event to the live run; whether it is the next one to draw."""
        live, on_screen = self.live, self.shown is self.live
        at_end = on_screen and self.cursor == len(live) - 1
        generated = len(live.tokens)
        kept = live.n_bytes < RUN_LIMIT and live.append(ev)
        if on_screen and len(live.tokens) > generated:
            self.shell.tokens.append(*live.tokens[-1], generated=True)
        if kept and ev.point.op in (OpType.EMBED_LOOKUP, OpType.LOGITS):
            self.recordings.refresh(self.shown)   # its length and title grow
        if at_end and kept:
            self.cursor = len(live) - 1
        elif on_screen and not at_end:
            self.sync_timeline()
        return at_end

    def close(self) -> None:
        self.stop_replay()
        self._scrub_timer.stop()

    def seek_to(self, position: int, layer: int) -> None:
        if self.shown is not None and position < len(self.shown.starts):
            self.stop_replay()
            self.shell._stop_play()
            self.seek(self.shown.index_of(position, layer))

    @property
    def at_live_end(self) -> bool:
        return (self.shell._active and self.shown is self.live
                and self.cursor == len(self.live) - 1)

    def go_live(self) -> None:
        """Return from a replay to where the live run is."""
        self.stop_replay()
        if self.shell._active and not self.at_live_end:
            self.show(self.live)
            self.seek(len(self.live) - 1)

    def leave(self) -> None:
        self.stop_replay()
        self.shell._drop_arc()
        self.shown = None
        self.cursor = -1
        self._end_comparison()
        self.shell.graph.set_chain([])
        self.shell.chains.show_explanation(None, None)
        self.sync_timeline()
        self.shell._sync_views()

    def show(self, recording: Recording) -> None:
        """Put a recording on the timeline; :meth:`seek` then draws it."""
        if recording is self.shown:
            return
        self.stop_replay()
        if self.diff is not None and recording is not self.diff.b:
            self._end_comparison()
        self.shell._drop_arc()     # it belongs to the run it was clicked in
        self.shown = recording
        self.cursor = -1
        self.shell.tokens.set_tokens(recording.tokens[:recording.n_prompt])
        for token in recording.tokens[recording.n_prompt:]:
            self.shell.tokens.append(*token, generated=True)
        self._forget_old()
        self.recordings.refresh(self.shown)

    def _forget_old(self) -> None:
        kept = self.recordings.recordings
        in_use = [self.shown, self.live] + ([self.diff.a] if self.diff else [])
        for recording in list(kept):
            if sum(r.n_bytes for r in kept) <= SESSION_LIMIT:
                break
            if not any(recording is r for r in in_use):
                kept.remove(recording)

    def seek(self, index: int) -> None:
        """Show the recording as it was right after event ``index``."""
        recording = self.shown
        if recording is None or not len(recording):
            return
        index = min(max(index, 0), len(recording) - 1)
        if index == self.cursor:
            self.sync_timeline()
            return
        here = self.cursor
        near = 0 <= here < index and (
            recording.events[index].point.token_pos
            - recording.events[here].point.token_pos <= 1)
        if near:
            events = recording.events[here + 1:index + 1]
        else:
            self.shell._clear_scene()
            events = recording.rebuild(index)
        for ev in events:
            self.shell._show_event(ev)
        self.shell.renderer.hud.step_index = index + 1
        self.cursor = index
        self.shell._trace_stale = True
        self.shell._redraw_timer.stop()
        self.shell._redraw()

    def sync_timeline(self) -> None:
        self.timeline.show_position(
            self.cursor, 0 if self.shown is None else len(self.shown),
            live=self.shell._active and self.shown is self.live)

    def _scrub(self, _value: int) -> None:
        self.stop_replay()
        self.shell._stop_play()
        if not self._scrub_timer.isActive():
            self._scrub_timer.start()

    def toggle_replay(self) -> None:
        if self.replaying:
            self.stop_replay()
            return
        if self.shown is None or not len(self.shown):
            self.shell._status("nothing recorded yet: run a prompt, or open a recording")
            return
        self.shell._stop_play()
        if self.shell._long_run:
            self.shell.controller.interrupt.set()
        if self.cursor >= len(self.shown) - 1:
            self.seek(0)
        self.replaying = True
        self.timeline.set_playing(True)
        self._replay_timer.start(0)

    def _replay_step(self) -> None:
        if not self.replaying:
            return
        began = time.monotonic()
        unit = self.timeline.unit_combo.currentData()
        self.seek(self.shown.advance(self.cursor, unit))
        if self.cursor >= len(self.shown) - 1:
            self.stop_replay()
            return
        rate = self.shell.speed_slider.value() * Timeline.RATES[unit]
        wait = 1.0 / rate - (time.monotonic() - began)
        self._replay_timer.start(max(1, int(wait * 1000)))

    def stop_replay(self) -> None:
        self.replaying = False
        self._replay_timer.stop()
        self.timeline.set_playing(False)

    def _show_selected(self) -> None:
        recording = self.recordings.selected
        if recording is None:
            self.shell._status("select a recording first")
        elif not len(recording):
            self.shell._status("that recording is empty")
        else:
            self.shell._stop_play()
            self.show(recording)
            self.seek(0 if self.cursor < 0 else self.cursor)

    def save(self, path: str = "") -> None:
        recording = self.recordings.selected or self.shown
        if recording is None:
            self.shell._status("nothing recorded yet")
            return
        path = path or QFileDialog.getSaveFileName(
            self.shell._window, "Save recording", "run.ttrec", "Recordings (*.ttrec)")[0]
        if not path:
            return
        try:
            recording.save(path)
        except OSError as exc:
            self.shell._on_error(str(exc))
            return
        self.shell._status(f"saved {path}")

    def open(self, path: str = "") -> None:
        path = path or QFileDialog.getOpenFileName(
            self.shell._window, "Open recording", "", "Recordings (*.ttrec)")[0]
        if not path:
            return
        try:
            recording = Recording.load(path)
            if recording.model["shape"] != self.model_info["shape"]:
                raise ValueError(f"this recording is of {recording.model['name']}, "
                                 "which has a different size than the open model")
            if not len(recording):
                raise ValueError("this recording is empty")
        except (ValueError, OSError) as exc:
            self.shell._on_error(str(exc))
            return
        self.shell._stop_play()
        self.recordings.recordings.append(recording)
        self.show(recording)
        self.seek(0)
        self.shell._status(f"opened {path}: press F9 to replay it")

    def _compare_with_selected(self) -> None:
        a, b = self.recordings.selected, self.shown
        if a is None or b is None or a is b or not len(a) or not len(b):
            self.shell._status("show one recording, select a different one, then compare")
            return
        self.shell._stop_play()
        if self.shell._long_run:
            self.shell._status("still running: press F6 to pause, then compare")
            return
        self._begin_comparison(RecordingDiff(a, b))

    def show_comparison(self, diff: RecordingDiff) -> None:
        """Put both recordings on the list and show B against A."""
        self.shell._stop_play()
        for recording in (diff.a, diff.b):
            if not any(recording is r for r in self.recordings.recordings):
                self.recordings.recordings.append(recording)
        self.show(diff.b)
        self.seek(len(diff.b) - 1)
        self._begin_comparison(diff)

    def _begin_comparison(self, diff: RecordingDiff) -> None:
        self.diff = diff
        self.recordings.show_diff(self.diff)
        self.shell.color_combo.setCurrentIndex(self.shell.color_combo.findData("difference"))
        self.shell._recolor()
        self.shell._sync_views()
        self.shell._status("colors show the difference from A; click a line to go there")

    def _end_comparison(self) -> None:
        self.diff = None
        if self.shell.color_combo.currentData() == "difference":
            self.shell.color_combo.setCurrentIndex(0)

    def reference_passes(self) -> dict:
        """The layers the shown token is compared with."""
        if self.shown is None or self.shell._last_event is None:
            return {}
        position = self.shell.last_point.token_pos
        if self.diff is not None and self.shell.color_combo.currentData() != "previous":
            match = self.diff.a_of.get(position)
            return {} if match is None else self.diff.a.passes(match)
        return self.shown.passes(position - 1) if position > 0 else {}
