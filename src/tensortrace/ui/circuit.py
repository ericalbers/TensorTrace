"""The Circuit tab: how a prompt's words lead to its answer, drawn as a graph."""

from __future__ import annotations

from html import escape
from typing import TYPE_CHECKING

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QCheckBox, QHBoxLayout, QLabel, QLineEdit, QScrollArea, QSizePolicy, QSpinBox, QSplitter,
    QVBoxLayout, QWidget,
)

from tensortrace.analysis.circuit import Circuit, trace_circuit
from tensortrace.analysis.concepts import Turn, favored, known_triggers, try_turns
from tensortrace.exec import BatchRunner

from .recordings import _button
from .token_strip import chip_text
from .views import INK, MUTED, OTHER, SHOWN, Canvas

if TYPE_CHECKING:
    from .shell import TensorTraceShell

_QUIET = QColor("#4a4a4a")
_FAINT = 26                 # how visible edges are beside the chosen node's
_WIDE, _HIGH = 96.0, 17.0   # of a concept's box, at most


def _mixed(color: QColor, share: float) -> QColor:
    share = min(max(share, 0.0), 1.0)
    return QColor(*(int(q + (c - q) * share) for q, c in zip(
        (_QUIET.red(), _QUIET.green(), _QUIET.blue()),
        (color.red(), color.green(), color.blue()))))


class CircuitTab:
    """Owns the tab; tracing and testing happen on the shell's worker. The
    concept set and the concepts' names are those of the Concepts tab."""

    def __init__(self, shell: "TensorTraceShell") -> None:
        self.shell = shell
        self.found: Circuit | None = None
        self.chosen: list[int] = []             # nodes, the last one is described
        self.places: list[QRectF] = []
        self._favors: dict[int, list[str]] = {}
        self._asked = ("", False)               # what the drawing is of
        self._tested = ""
        self._build()

    def _build(self) -> None:
        self.widget = QWidget()
        outer = QVBoxLayout(self.widget)
        outer.setContentsMargins(6, 4, 6, 4)
        row = QHBoxLayout()
        outer.addLayout(row)
        row.addWidget(QLabel("Prompt:"))
        self.prompt = QLineEdit("The capital of France is")
        self.prompt.returnPressed.connect(self.trace)
        row.addWidget(self.prompt, 1)
        self.chat = QCheckBox("as a chat message")
        self.chat.setEnabled(self.shell.concepts._chat is not None)
        row.addWidget(self.chat)
        row.addWidget(QLabel("instead of"))
        self.against = QLineEdit()
        self.against.setPlaceholderText("any other word")
        self.against.setToolTip("explain why the answer is not this word; empty: why it stands "
                                "out from the average word")
        self.against.setMaximumWidth(130)
        self.against.returnPressed.connect(self.trace)
        row.addWidget(self.against)
        self.count = QSpinBox()
        self.count.setRange(5, 80)
        self.count.setValue(35)
        self.count.setSuffix(" parts")
        self.count.setToolTip("how many of the most influential parts to draw")
        row.addWidget(self.count)
        self.trace_button = _button("Trace", "run the prompt and draw how its answer comes about",
                                    row)
        self.trace_button.clicked.connect(self.trace)
        self.stop_button = _button("Stop", "end what is running", row)
        self.stop_button.clicked.connect(self.shell.stop_job)
        self.message = QLabel()
        self.message.setWordWrap(True)
        self.message.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        outer.addWidget(self.message)

        split = QSplitter(Qt.Orientation.Horizontal)
        outer.addWidget(split, 1)
        self.canvas = Canvas(self)
        split.addWidget(self.canvas)
        side = QWidget()
        column = QVBoxLayout(side)
        column.setContentsMargins(4, 0, 0, 0)
        self.text = QLabel()
        self.text.setWordWrap(True)
        self.text.setTextFormat(Qt.TextFormat.RichText)
        self.text.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.text.linkActivated.connect(lambda link: self.choose(int(link)))
        area = QScrollArea()
        area.setWidgetResizable(True)
        area.setWidget(self.text)
        column.addWidget(area, 1)
        self.add = QCheckBox("clicks add to the selection")
        self.add.setToolTip("choose several concepts to switch off together")
        column.addWidget(self.add)
        row = QHBoxLayout()
        column.addLayout(row)
        self.test_button = _button("Switch off and answer", "answer the prompt without the "
                                   "selected concepts, at every token", row)
        self.test_button.clicked.connect(self.test)
        self.fly_button = _button("Show the layer in 3D", "fly to the layer of the selected part "
                                  "in the Model tab", row)
        self.fly_button.clicked.connect(self.fly)
        self.edit_button = _button("Edit in Tensor Surgeon", "turn the selected concepts down in "
                                   "the weights, which can be saved in a model file", column)
        self.edit_button.clicked.connect(self.edit)
        split.addWidget(side)
        split.setStretchFactor(0, 1)
        split.setSizes([780, 330])
        self._describe()
        self.sync()

    # -------------------------------------------------------------- helpers

    def say(self, text: str) -> None:
        self.message.setText(text)

    def sync(self) -> None:
        busy, ready = self.shell.job_running, self.shell.concepts.concepts is not None
        self.trace_button.setEnabled(ready and not busy)
        self.stop_button.setEnabled(busy)
        self.test_button.setEnabled(bool(self._turns()) and not busy)
        self.edit_button.setEnabled(self.test_button.isEnabled())
        self.fly_button.setEnabled(bool(self.chosen) and self._layer() is not None)
        if self.found is None and not busy:
            self.say("Press Trace" if ready else "Circuits are drawn with a concept set for this "
                     "model. Open one in the <b>Concepts</b> tab first")

    def _layer(self) -> int | None:
        layer = self.found.nodes[self.chosen[-1]].layer
        return layer if 0 <= layer < self.shell.desc.n_layers else None

    def _turns(self) -> list[Turn]:
        nodes = [self.found.nodes[n] for n in self.chosen]
        return [Turn(layer, index, 0) for layer, index in dict.fromkeys(
            (n.layer, n.index) for n in nodes if n.kind == "concept")]

    def _run(self, title: str, work, done) -> None:
        def finished(result, error: str) -> None:
            self.say(error)
            if not error:
                done(result)
        if self.shell.run_job(title, work, finished):
            self.sync()
        else:
            self.say("something is still running: pause or stop it first")

    # ------------------------------------------------------------- the work

    def trace(self) -> None:
        shell, desk = self.shell, self.shell.concepts
        prompt, against = self.prompt.text().strip(), self.against.text().strip()
        if desk.concepts is None or shell.job_running:
            return
        if not prompt:
            self.say("enter a prompt")
            return
        chat = self.chat.isChecked()
        gguf, plain, concepts, names = shell.gguf, shell.tokenizer, desk.concepts, desk.triggers
        tokenizer, count = desk._chat if chat else plain, self.count.value()
        table = shell.patch_table.surgeries_only()

        def work(progress, stop):
            triggers = names or known_triggers(
                gguf, plain, concepts, stop,
                lambda text: progress(f"naming concepts, only this first time: {text}"))
            other = None
            if against:
                scores = BatchRunner(gguf, tokenizer, table, stop).begin(
                    [tokenizer.encode(prompt)])[0]
                forms = [plain.encode(f) for f in (" " + against, against)]
                other = int(max((f[0] for f in forms if f), key=lambda i: scores[i]))
            found = trace_circuit(gguf, tokenizer, concepts, prompt, None, other, count, table,
                                  stop, progress, leave_out=triggers.always_on)
            parts = [i for i, n in enumerate(found.nodes) if n.kind == "concept"]
            words = favored(BatchRunner(gguf, plain, table).stepper, np.concatenate(
                [concepts.writes(found.nodes[i].layer, [found.nodes[i].index])
                 for i in parts])) if parts else []
            return triggers, found, dict(zip(parts, words))

        def done(result) -> None:
            triggers, self.found, self._favors = result
            if desk.concepts is concepts:
                desk.triggers = triggers
            self._triggers, self._asked, self._tested = triggers, (prompt, chat), ""
            self.chosen = []
            found, ends = self.found, self.found.ends
            other = "" if found.other is None else (
                f" instead of <b>{escape(self._word(found.other))}</b>")
            self.say(
                f"The model's next word: <b>{escape(self._word(found.answer))}</b> "
                f"({found.chance:.0%}){other}. Followed back, its score comes {ends['words']:.0%} "
                f"from the prompt's words; <b>{ends['first token'] + ends['unexplained']:.0%} from "
                f"parts no concept explains</b> ({ends['first token']:.0%} at the first "
                f"token); {ends['not followed']:.0%} was too scattered to follow")
            self._describe()
            self.canvas.update()
        self._run("tracing the circuit", work, done)

    def test(self) -> None:
        turns = self._turns()
        if not turns or self.shell.job_running:
            return
        shell, (prompt, chat) = self.shell, self._asked
        tokenizer = shell.concepts._chat if chat else shell.tokenizer
        concepts, table = shell.concepts.concepts, shell.patch_table.surgeries_only()
        said, count = self.message.text(), len(turns)

        def done(outcomes) -> None:
            self.say(said)
            found = outcomes[0]
            now, chance = found.likely[1][0]
            self._tested = (
                f"<b>Without {'this concept' if count == 1 else f'these {count} concepts'}, at "
                f"every token:</b><br>{escape(chip_text(found.answer))} goes from "
                f"{found.chances[0]:.1%} to <b>{found.chances[1]:.1%}</b>; likeliest is now "
                f"{escape(chip_text(now))} ({chance:.0%}).<br>Before: "
                f"<i>{escape(found.texts[0])}</i><br>Now: <i>{escape(found.texts[1])}</i>")
            self._describe()
        self._run("testing", lambda progress, stop: try_turns(
            shell.gguf, tokenizer, concepts, [prompt], turns, 12, table, stop), done)

    def edit(self) -> None:
        parts = {}
        for i in self.chosen:
            n = self.found.nodes[i]
            if n.kind == "concept":
                parts[n.layer, n.index] = (
                    n.layer, n.index, ", ".join(w for w, _ in self._triggers.of(n.layer, n.index)),
                    ", ".join(chip_text(w) for w in self._favors.get(i, [])))
        if parts:
            self.shell.surgeon.panel.factor.setValue(0)
            self.shell.surgeon.take(list(parts.values()), *self._asked)

    def fly(self) -> None:
        if self.chosen and self._layer() is not None:
            self.shell._show_layer(self._layer())

    # ------------------------------------------------------------ describing

    def _word(self, token: int) -> str:
        return chip_text(self.shell.tokenizer.decode([token]))

    def label(self, number: int) -> str:
        """The shortest useful name: a word that activates it, or one it favors."""
        n = self.found.nodes[number]
        if n.kind == "answer":
            return f"{self._word(n.index)} {self.found.chance:.0%}"
        if n.kind == "word":
            return chip_text(self.found.tokens[n.token])
        if n.kind == "unexplained":
            return "?"
        words = self._triggers.of(n.layer, n.index)
        if words:
            return words[0][0]
        raised = self._favors.get(number)
        return f"→ {chip_text(raised[0])}" if raised else n.name

    def title(self, number: int) -> str:
        n = self.found.nodes[number]
        where = f"at {chip_text(self.found.tokens[n.token])}"
        return {"answer": f"the answer: {self.label(number)}",
                "word": f"the word {self.label(number)}",
                "unexplained": f"layer {n.layer}, unexplained, {where}",
                "concept": f"{n.name} ({self.label(number)}) {where}"}[n.kind]

    def choose(self, number: int) -> None:
        if self.add.isChecked() and number in self.chosen:
            self.chosen.remove(number)
        elif self.add.isChecked():
            self.chosen.append(number)
        else:
            self.chosen = [number]
        self._tested = ""
        self._describe()
        self.sync()
        self.canvas.update()

    def _describe(self) -> None:
        found = self.found
        if found is None or not self.chosen:
            self.text.setText(
                "Read the drawing from the bottom, the prompt's words, up to the answer. Each box "
                "is a <b>concept</b> that is active at the token below it, named by a word that "
                "activates it, or after an arrow by a word it makes likelier. Names are guesses."
                "<br><br><b>A box's color is measured</b>: the prompt was run again without that "
                "concept. Orange: the answer gets less likely, so the concept helps it. Blue: it "
                "works against the answer. Gray: little changes, because other parts make up "
                "for it.<br><br><b>Lines</b> show what adds to (orange) or takes from (blue) "
                "the next part, with attention held as it was. A <b>?</b> is what no concept "
                "explains.<br><br>Click a part for its details.")
            return
        if len(self.chosen) > 1:
            lines = ["<b>Selected:</b>", *(escape(self.title(n)) for n in self.chosen)]
        else:
            lines = self._details(self.chosen[-1])
        if self._tested:
            lines += ["", self._tested]
        self.text.setText("<br>".join(lines))

    def _details(self, number: int) -> list[str]:
        found, n = self.found, self.found.nodes[number]
        lines = [f"<b>{escape(self.title(number))}</b>"]
        if n.kind == "concept":
            words = ", ".join(w for w, _ in self._triggers.of(n.layer, n.index))
            lines += [f"activated by: {escape(words) or '(none of the sample words)'}",
                      "makes likelier: " + escape(", ".join(
                          chip_text(w) for w in self._favors.get(number, []))),
                      f"<b>without it at this token: {found.chance:.1%} → {n.without:.1%}</b>"]
        elif n.kind == "unexplained":
            lines.append("What this layer wrote here that no concept accounts for. The circuit "
                         "cannot be followed further back from it")
        if n.kind != "answer":
            lines += [f"adds directly to the answer's score: {n.push:+.2f} of {found.score:.2f}",
                      f"influence: {n.influence:.1%} of the score passes through it"]
        for name, edges, end in (("Fed by", found.into(number), "source"),
                                 ("Feeds", found.out_of(number), "target")):
            if edges:
                lines += ["", f"<b>{name}</b> (share of what "
                              f"{'it' if end == 'source' else 'that part'} receives)"]
                for e in edges:
                    other = getattr(e, end)
                    sign = "+" if e.weight >= 0 else "−"
                    lines.append(f"{sign}{e.share:.0%} <a href='{other}'>"
                                 f"{escape(self.title(other))}</a>")
        return lines

    # -------------------------------------------------------------- drawing

    def _place(self, width: int, height: int, line: int) -> list[tuple[float, int]]:
        """Fill ``places``; returns the rows' heights and layers."""
        nodes, left, top = self.found.nodes, 66.0, 6.0
        cells: dict[tuple[int, int], list[int]] = {}
        for i, n in enumerate(nodes):
            cells.setdefault((n.layer, n.token), []).append(i)
        for t in range(len(self.found.tokens)):     # every word gets a column
            cells.setdefault((-1, t), [])
        layers = sorted({layer for layer, _ in cells})
        most = np.ones(len(self.found.tokens))
        for (_, token), members in cells.items():
            most[token] = max(most[token], len(members))
        wide = (width - left - 8) * most / most.sum()
        starts = left + np.concatenate([[0], np.cumsum(wide)])
        step = (height - top - line - 10) / len(layers)
        self.places = [QRectF()] * len(nodes)
        self._columns = [(float(a), float(w)) for a, w in zip(starts, wide)]
        rows = []
        for r, layer in enumerate(layers):
            middle = height - line - 10 - (r + 0.5) * step
            rows.append((middle, layer))
            for token in range(len(most)):
                members = cells.get((layer, token), [])
                for k, i in enumerate(members):
                    room = wide[token] / len(members)
                    size = 15.0 if nodes[i].kind == "unexplained" else min(room - 6, _WIDE)
                    high = min(step - 3, _HIGH if nodes[i].kind != "answer" else _HIGH + 4)
                    x = starts[token] + (k + 0.5) * room
                    self.places[i] = QRectF(x - max(size, 6) / 2, middle - high / 2,
                                            max(size, 6), max(high, 4))
        return rows

    def paint(self, painter: QPainter, width: int, height: int) -> None:
        found = self.found
        if found is None:
            painter.setPen(MUTED)
            painter.drawText(QRectF(0, 0, width, height), Qt.AlignmentFlag.AlignCenter,
                             "press Trace to see how the answer comes about")
            return
        font = painter.font()
        font.setPointSizeF(max(font.pointSizeF() - 1.5, 6.5))
        painter.setFont(font)
        metrics = painter.fontMetrics()
        line = metrics.height()
        rows = self._place(width, height, line)
        painter.setPen(MUTED)
        for middle, layer in rows:
            name = ("prompt" if layer < 0 else "answer" if layer == self.shell.desc.n_layers
                    else f"layer {layer}")
            painter.drawText(QRectF(0, middle - line, 58, 2 * line),
                             int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight), name)
        painter.setPen(QPen(QColor("#303030"), 1))
        for start, _ in self._columns[1:]:
            painter.drawLine(QPointF(start, 4), QPointF(start, height - line - 10))
        chosen = set(self.chosen)
        edges = sorted(found.edges, key=lambda e: ({e.source, e.target} & chosen != set(), e.share))
        for e in edges:
            ours = bool({e.source, e.target} & chosen)
            color = QColor(OTHER if e.weight >= 0 else SHOWN)
            color.setAlpha(230 if ours else _FAINT if chosen else int(50 + 170 * min(e.share * 4, 1)))
            start, end = self.places[e.source], self.places[e.target]
            a, b = QPointF(start.center().x(), start.top()), QPointF(end.center().x(), end.bottom())
            bend = (a.y() - b.y()) * 0.45
            path = QPainterPath(a)
            path.cubicTo(a - QPointF(0, bend), b + QPointF(0, bend), b)
            painter.setPen(QPen(color, 0.8 + 7 * min(e.share, 0.4)))
            painter.drawPath(path)
        largest = max((abs(n.real) for n in found.nodes if n.real is not None), default=1) or 1
        for i, (n, box) in enumerate(zip(found.nodes, self.places)):
            strength = 0 if n.real is None else (abs(n.real) / largest) ** 0.6
            color = _mixed(OTHER if (n.real or 0) >= 0 else SHOWN, strength)
            painter.setBrush(QColor("#232323") if n.real is None else color)
            painter.setPen(QPen(INK if i in chosen else MUTED, 2.2 if i in chosen else 0.8,
                                Qt.PenStyle.DashLine if n.kind == "unexplained"
                                else Qt.PenStyle.SolidLine))
            painter.drawRoundedRect(box, 4, 4)
            painter.setPen(INK)
            painter.drawText(box, Qt.AlignmentFlag.AlignCenter, metrics.elidedText(
                self.label(i), Qt.TextElideMode.ElideRight, int(box.width()) - 4))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        drawn = {n.token for n in found.nodes if n.kind == "word"}
        painter.setPen(MUTED)
        for t, (start, wide) in enumerate(self._columns):
            if t not in drawn and wide > 14:        # a word of too little influence to be a node
                painter.drawText(QRectF(start, rows[0][0] - line, wide, 2 * line),
                                 Qt.AlignmentFlag.AlignCenter, metrics.elidedText(
                                     chip_text(found.tokens[t]), Qt.TextElideMode.ElideRight,
                                     int(wide) - 4))
        x, y = 66.0, height - line - 2.0
        for color, text in ((OTHER, "helps the answer"), (SHOWN, "works against it"),
                            (_QUIET, "little changes without it")):
            painter.fillRect(QRectF(x, y + 2, line - 4, line - 4), color)
            painter.drawText(QPointF(x + line + 2, y + line - 4), text)
            x += metrics.horizontalAdvance(text) + line + 22
        if x + metrics.horizontalAdvance("?  not explained by concepts") < width:
            painter.drawText(QPointF(x, y + line - 4), "?  not explained by concepts")

    def _at(self, at: QPointF) -> int | None:
        if self.found is not None:
            for i, box in enumerate(self.places):
                if box.adjusted(-2, -2, 2, 2).contains(at):
                    return i
        return None

    def describe(self, at: QPointF) -> str:
        i = self._at(at)
        if i is None:
            return ""
        n, text = self.found.nodes[i], self.title(i)
        if n.kind == "concept":
            words = ", ".join(w for w, _ in self._triggers.of(n.layer, n.index)[:5])
            raised = ", ".join(chip_text(w) for w in self._favors.get(i, [])[:5])
            text += (f"\nactivated by: {words or '(none of the sample words)'}"
                     f"\nmakes likelier: {raised}"
                     f"\nwithout it: {self.found.chance:.1%} → {n.without:.1%}")
        return text

    def clicked(self, at: QPointF) -> None:
        i = self._at(at)
        if i is not None:
            self.choose(i)
        elif self.chosen:
            self.chosen, self._tested = [], ""
            self._describe()
            self.sync()
            self.canvas.update()
