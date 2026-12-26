"""The Dossier panel: all that is measured about one neuron or head."""

from __future__ import annotations

from html import escape
from typing import TYPE_CHECKING

from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QTextBrowser, QVBoxLayout, QWidget

from tensortrace.analysis.parts import Silenced, describe_part, silence

from .layer_roles import LOOK_STYLE
from .token_strip import chip_text

if TYPE_CHECKING:
    from .shell import TensorTraceShell

_HINT = ("Click a neuron or an attention head: in the 3-D model, on a trail in Vectors, or in the "
         "Word, Chain and Layers &amp; heads lists. What is measured about it appears here.")


def _words(texts) -> str:
    return ", ".join(f"“{escape(chip_text(text))}”" for text in texts)


def dossier_html(kind: str, row: dict, test: Silenced | None, where: str, extra: list[str],
                 streams: bool = False) -> str:
    """The panel's text. ``where`` names the prompt and token that were looked at."""
    out: list[str] = []

    def section(title: str, *lines: str) -> None:
        out.append(f"<p><b>{title}</b><br>" + "<br>".join(lines) + "</p>")
    if kind == "ffn":
        if "words" in row:
            lines = [", ".join(f"{escape(word)} ({value:+.1f})"
                               for word, value in row["words"].items()),
                     f"Its usual activation is {row['usual']:+.1f}."]
            if "prefers" in row:
                lines.append(f"It prefers <b>{escape(row['prefers']['group'])}</b>: such a word "
                             f"raises it more than another {row['prefers']['apart']:.0%} of the "
                             "time (50% is chance).")
            else:
                lines.append("No group of words tested raises it clearly more than the others do; "
                             "a negative value means the word lowers it.")
            section("Sample words that move it most", *lines)
        if "raises" in row:
            sign = "" if "words" not in row else f", when {row['when']}"
            section(f"Next words it favors directly{sign}", _words(row["raises"]),
                    f"and disfavors: {_words(row['lowers'])}")
        if where and "in_prompt" in row:
            section(f"In {where}", *(
                f"{one['activation']:+.2f} at {one['at'] + 1} “{escape(chip_text(one['text']))}”"
                for one in row["in_prompt"][:5]))
    else:
        if "looks_at" in row:
            looks = [f"{LOOK_STYLE[key][1]}: {row['looks_at'][key]:.0%}" for key in LOOK_STYLE
                     if key in row["looks_at"]]
            told = [f"{escape(group)} {share:.0%}" for group, share in row["tells_apart"].items()]
            section("What its attention rests on, in sample text", *looks)
            section("Kinds of word its output tells apart",
                    f"{', '.join(told)} (50% is chance)" if told else "none of those tested")
        if where and "in_prompt" in row:
            here = row["in_prompt"]
            lines = ["It reads " + ", ".join(
                f"{one['at'] + 1} “{escape(chip_text(one['text']))}” {one['share']:.0%}"
                for one in here["attends_to"]) + "."]
            if "raises" in here:
                lines += [f"What it writes favors directly: {_words(here['raises'])}",
                          f"and disfavors: {_words(here['lowers'])}"]
            section(f"In {where}", *lines)
    if extra:
        section("How much it adds to its layer", *extra)
    if test is not None:
        lines = [f"“{escape(chip_text(test.text))}” after token {test.position + 1}: "
                 f"<b>{test.before:.0%} → {test.after:.0%}</b>",
                 "Likeliest without it: " + ", ".join(
                     f"“{escape(chip_text(text))}” {p:.0%}" for text, p in test.now)]
        if test.others:
            low, high = min(p for _, p in test.others), max(p for _, p in test.others)
            alike = "other heads" if kind == "head" else "neurons that push about as hard here"
            lines += [f"Without one of {len(test.others)} {alike} instead: "
                      f"{low:.0%} to {high:.0%}.",
                      f"This one changed it more than {test.beaten} of the {len(test.others)}."]
        section("If it is silent", *lines)
    limits = ["Only the sample words, the word groups and this prompt were tested, so it may do "
              "more than is listed."]
    here = row.get("in_prompt")
    if "raises" in row or (isinstance(here, dict) and "raises" in here):
        limits.append("“Directly” leaves out what it does through later layers.")
    if streams:
        limits.append("Which next words it favors cannot be told for this model.")
    out.append(f"<p><i>{' '.join(limits)}</i></p>")
    return "".join(out)


class Dossier:
    """Owns the panel; it follows the selection while it is in front."""

    def __init__(self, shell: "TensorTraceShell") -> None:
        self.shell = shell
        self.dock = None                        # set by the shell
        self.part: tuple[str, int, int] | None = None
        self.row: dict | None = None
        self.test: Silenced | None = None
        self._run, self._position, self._where = None, -1, ""    # what ``row`` looked at
        self._waiting = False                   # for the worker, to look
        self.widget = QWidget()
        layout = QVBoxLayout(self.widget)
        self.title = QLabel()
        self.title.setWordWrap(True)
        self.title.setStyleSheet("font-weight: bold;")
        layout.addWidget(self.title)
        self.text = QTextBrowser()
        layout.addWidget(self.text, 1)
        self.message = QLabel()
        self.message.setWordWrap(True)
        layout.addWidget(self.message)
        rows = QHBoxLayout(), QHBoxLayout()
        self.silence_button = QPushButton("Silence test")
        self.silence_button.setToolTip(
            "predict the next word again with this part silent, and with similar ones silent;\n"
            "nothing is edited")
        self.silence_button.clicked.connect(self.run_test)
        self.measure_button = QPushButton("Measure what it responds to")
        self.measure_button.setToolTip(
            "run the sample words once for the whole model, as Layers && heads does:\n"
            "10 to 20 seconds for a small model, minutes for a large one")
        self.measure_button.clicked.connect(self.measure)
        self.update_button = QPushButton("Update")
        self.update_button.setToolTip("look again, at the token that is shown now")
        self.update_button.clicked.connect(self.look)
        self.fly_button = QPushButton("Fly to it (F)")
        self.fly_button.clicked.connect(lambda: self.shell.open_object(*self.part))
        self.stop_button = QPushButton("Stop")
        self.stop_button.clicked.connect(shell.stop_job)
        for line, buttons in zip(rows, ((self.silence_button, self.measure_button),
                                        (self.update_button, self.fly_button, self.stop_button))):
            for button in buttons:
                line.addWidget(button)
            layout.addLayout(line)
        self._fill()

    # ------------------------------------------------------------- choosing

    @property
    def in_front(self) -> bool:
        return self.text.isVisible() and not self.text.visibleRegion().isEmpty()

    def open(self) -> None:
        self.dock.show()
        self.dock.raise_()
        self.follow()

    def follow(self) -> None:
        """Show the selected part, if it is a neuron or a head and not shown yet."""
        part = self.shell.selected_part()
        if part is not None and part != self.part:
            self.part, self.row, self.test = part, None, None
            self.look()

    def weights_changed(self) -> None:
        self.row = self.test = None
        self._waiting = self.part is not None
        self._fill()

    def sync(self) -> None:
        """The worker may be free again."""
        if self._waiting and self.in_front:
            self.look()
        self._fill_buttons()

    # -------------------------------------------------------------- looking

    def _moment(self):
        """The run on screen and its last finished token, or why there is none."""
        shell, run = self.shell, self.shell.playback.shown
        if run is None or shell.last_point is None:
            return None, -1, "Run a prompt first."
        position = min(shell.last_point.token_pos, len(run.starts) - 1)
        while position >= 0 and not run.complete(position):
            position -= 1
        if position < 0:
            return None, -1, "Finish a token first (F8)."
        if not shell.same_weights(run):
            return None, -1, "This run was recorded with other weights: run the prompt again."
        return run, position, ""

    def look(self) -> None:
        """Gather what is known, on the worker."""
        if self.part is None:
            return
        shell, part = self.shell, self.part
        run, position, _ = self._moment()
        survey = shell.roles.current()
        stepper = shell.controller.stepper
        where = "" if run is None else (
            f"“{escape(run.prompt[:40])}{'…' if len(run.prompt) > 40 else ''}”, up to token "
            f"{position + 1} “{escape(chip_text(run.tokens[position][1]))}”")

        def done(row: dict | None, error: str) -> None:
            if part == self.part:
                if self.test is not None and (run is not self._run or position != self.test.position):
                    self.test = None
                self.row, self._where, self._run, self._position = row, where, run, position
                self.message.setText(error)
                self._fill()
        self._waiting = not shell.run_job(
            "looking at " + shell.part_title(*part),
            lambda _progress, _stop: describe_part(stepper, survey, *part, run, position), done)
        self._fill()

    def measure(self) -> None:
        self.shell.roles.measure()
        self.message.setText("Measuring; the line at the bottom shows how far it is."
                             if self.shell.job_running else
                             "Something is still running: pause or stop it first.")
        self._fill_buttons()

    def measured(self) -> None:
        """Layers & heads has a new survey."""
        self.message.clear()
        self._waiting = self.part is not None

    def run_test(self) -> None:
        shell, part = self.shell, self.part
        run, position, problem = self._moment()
        if not problem and shell.has_other_edits(run):
            problem = ("This run has edits to activity, which the test cannot repeat. "
                       "Revert them and run the prompt again.")
        if problem:
            self.message.setText(problem)
            return
        table = shell.patch_table.surgeries_only()

        def done(test: Silenced | None, error: str) -> None:
            if part != self.part:
                return
            self.message.setText(error or ("" if test is not None else "Stopped."))
            if test is not None:
                self.test = test
                if run is not self._run or position != self._position:
                    self._waiting = True        # the rest is about another token
            self._fill()
            if test is not None:
                self.text.verticalScrollBar().setValue(self.text.verticalScrollBar().maximum())
        started = shell.run_job(
            "running the prompt without " + shell.part_title(*part),
            lambda _progress, stop: silence(shell.gguf, shell.tokenizer, run, position, *part,
                                            table, stop=stop), done)
        self.message.setText("" if started else
                             "Something is still running: pause or stop it first.")
        self._fill_buttons()

    # -------------------------------------------------------------- showing

    def refresh(self) -> None:
        """Other panels show something else now."""
        if self.row is not None:
            self._fill()

    def _extra(self) -> list[str]:
        """What other panels have already worked out about it."""
        kind, layer, index = self.part
        lines, shell = [], self.shell
        known = shell.vectors.trails.get(self._run, {}) if self._run is not None else {}
        for trail in known.get(self._position, ())[layer:layer + 1]:
            for push in trail.pushes:
                if (push.kind, push.index) == (kind, index):
                    lines.append(f"{push.share:+.0%} of what the layer did to "
                                 f"token {self._position + 1}'s vector")
        typed = shell.vectors.typed
        if typed is not None:
            number = shell.vectors.moment.position
            for push in shell.vectors.trails[typed][number][layer].pushes:
                if (push.kind, push.index) == (kind, index):
                    lines.append(f"{push.share:+.0%} of what the layer adds to "
                                 f"“{escape(typed.words[number].word)}”, against the average word")
        light = shell.word_light
        if light.found is not None and not light.stale:
            shares = light.found.neurons if kind == "ffn" else light.found.heads
            lines.append(f"{shares[layer, index]:+.1%} of the vector of "
                         f"“{escape(light.found.word)}”")
        return lines

    def _fill(self) -> None:
        self._fill_buttons()
        if self.part is None:
            self.title.setText("Dossier")
            self.text.setHtml(_HINT)
            return
        title = self.shell.part_title(*self.part)
        self.title.setText(title[0].upper() + title[1:])
        if self.row is None:
            self.text.setHtml("Looking..." if not self._waiting else
                              "Waiting until the model is free.")
            return
        self.text.setHtml(dossier_html(self.part[0], self.row, self.test, self._where,
                                       self._extra(), bool(self.shell.desc.streams)))

    def _fill_buttons(self) -> None:
        free = self.part is not None and not self.shell.job_running
        for button in (self.silence_button, self.update_button, self.fly_button):
            button.setEnabled(free)
        self.measure_button.setVisible(self.shell.roles.current() is None)
        self.measure_button.setEnabled(not self.shell.job_running)
        self.stop_button.setEnabled(self.shell.job_running)
