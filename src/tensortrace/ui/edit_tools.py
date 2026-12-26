"""The "Breakpoints & edits" panel: breakpoints, edit chains and conditional rules."""

from __future__ import annotations

from dataclasses import replace

from PySide6.QtWidgets import (
    QComboBox, QHBoxLayout, QLabel, QLineEdit, QListWidget, QPushButton, QVBoxLayout, QWidget,
)

from tensortrace.edits import (
    Chain, ChainLink, EditOp, EditRecord, Lifetime, RuleEngine, TampRule, apply_chain,
)
from tensortrace.exec import Breakpoint
from tensortrace.exec.events import ExecPoint, OpType

from .inspector import build_edit, parse_edit_value
from .scope_selector import LifetimeSelector

_BRANCH_TEXT = "Replay && diff"


class EditTools:
    """The panel's widgets and what its buttons do."""

    def __init__(self, shell) -> None:
        self.shell = shell
        self.chain = Chain("tamp")
        self.widget = QWidget()
        layout = QVBoxLayout(self.widget)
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
        self.rule_lifetime = LifetimeSelector(default=Lifetime.TOKEN)
        add_rule = QPushButton("Add rule")
        add_rule.clicked.connect(self.add_rule)
        layout.addWidget(self.rule_condition)
        for widget in (self.rule_op, self.rule_value,
                       self.rule_lifetime.widget):
            rule_row.addWidget(widget)
        rule_row.addWidget(add_rule)
        layout.addLayout(rule_row)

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
            self.shell._status("breakpoint needs at least one field")
            return
        self.shell._send("add_breakpoint", spec)
        self.bp_list.addItem(Breakpoint(
            layer=spec.get("layer"),
            tensor_pattern=spec.get("tensor_pattern"),
            token_pos=spec.get("token_pos"),
            condition=spec.get("condition"),
        ).describe())

    def _clear_breakpoints(self) -> None:
        self.bp_list.clear()
        self.shell._send("clear_breakpoints")

    def _mark_chain(self) -> None:
        hit = self.shell.inspector.current_hit
        if hit is None:
            self.shell._status("click a sphere first")
            return
        op = self.shell.inspector.op_combo.currentData()
        if op is None:
            self.shell._status(f"{hit.name} cannot be edited")
            return
        try:
            value = parse_edit_value(self.shell.inspector.value_edit.text(), op)
        except ValueError:
            self.shell._status("enter a value for the link")
            return
        record = build_edit(hit, op, value, Lifetime.SESSION, self.shell.last_point)
        self.chain.add(ChainLink(tensor=record.tensor, index=record.index,
                                 op=record.op, value=record.value,
                                 scope=record.scope,
                                 label=record.label))
        self.chain_list.addItem(self.chain.links[-1].describe())

    def _apply_chain(self) -> None:
        self.shell.playback.go_live()
        records = apply_chain(self.chain, self.shell.last_point)
        try:
            for record in records:
                self.shell.patch_table.check(record)
        except ValueError as exc:
            self.shell._status(f"chain not applied: {exc}")
            return
        for record in records:
            self.shell.ledger.commit(record)
            self.shell._note_edit(record.label)
            self.shell.intervention_log.record_edit(record, source="chain")
        self.shell.intervention_log.record_chain(self.chain.name, len(records))
        self.shell._refresh_edits()
        self.shell._status(f"chain applied: {len(records)} edit(s)")

    def _clear_chain(self) -> None:
        self.chain.clear()
        self.chain_list.clear()

    def add_rule(self) -> None:
        condition = self.rule_condition.text().strip()
        if not condition:
            self.shell._status("rule needs a condition")
            return
        op = self.rule_op.currentData()
        try:
            value = parse_edit_value(self.rule_value.text(), op)
        except ValueError:
            self.shell._status("enter a value for the rule" + (
                ": low,high" if op == EditOp.CLAMP else ""))
            return
        rule = TampRule(
            condition=condition, tensor="residual", index=(slice(None),),
            op=op, value=value, lifetime=self.rule_lifetime.lifetime,
            label=f"rule: {condition}", max_fires=1 << 30)
        try:
            self.shell.patch_table.check(EditRecord(
                rule.tensor, rule.index, op, value, rule.scope, rule.lifetime, rule.label,
                self.shell.last_point))
        except ValueError as exc:
            self.shell._status(str(exc))
            return
        self.shell.rule_engine.add(rule)
        self.shell._note_edit(rule.label)
        self.shell._status(f"rule added: {condition}")

    def _replay_diff(self) -> None:
        if self._comparing_branches:
            self.shell.stop_job()
            return
        if self.shell._busy_with_job():
            return
        self.shell._stop_play()
        self.shell.playback.go_live()
        self.shell._send("snapshot")

    def replay_both(self, checkpoint) -> None:
        """Replay it with and without the edits, on the worker."""
        from tensortrace.exec import Branch, run_branch
        from tensortrace.scene import compute_diff

        # as they are now: both may change while the job runs
        table = self.shell.patch_table.copy(replay_from=ExecPoint(
            -1, OpType.EMBED_LOOKUP, checkpoint.kv_len))
        rules = RuleEngine([replace(rule, _fires=0) for rule in self.shell.rule_engine.rules])
        weights = self.shell.controller.stepper.weights

        def work(progress, stop):
            progress("without the edits")
            clean = run_branch(self.shell.gguf, self.shell.tokenizer, Branch("clean", checkpoint),
                               max_new_tokens=3, weights=weights, stop=stop)
            progress("with the edits")
            edited = run_branch(self.shell.gguf, self.shell.tokenizer,
                                Branch("edited", checkpoint, patch_table=table, rules=rules),
                                max_new_tokens=3, weights=weights, stop=stop)
            return compute_diff(clean, edited, self.shell.desc, decode=self.shell.tokenizer.decode)

        def done(diff, error: str) -> None:
            self._comparing_branches = False
            self.replay_diff_button.setText(_BRANCH_TEXT)
            if diff is None:
                self.shell._status(f"Replay & diff: {error}")
                return
            self.shell.intervention_log.record_replay("edited", checkpoint.kv_len, 3)
            self.shell.intervention_log.record_diff(
                diff.summarize(),
                flips=sum(1 for td in diff.token_diffs if td.flipped),
                tokens=len(diff.token_diffs))
            self.shell.graph.set_diff(diff.residual_diffs)
            self.shell.renderer.update()
            summary = diff.summarize().replace("\n", " | ")
            self.shell._status(summary[:600])
            if diff.clean_text or diff.edited_text:
                self.shell.position_label.setText(
                    f"clean {diff.clean_text!r}  ->  edited {diff.edited_text!r}")

        if self.shell.run_job("replaying both branches", work, done):
            self._comparing_branches = True
            self.replay_diff_button.setText("Stop comparing")
        else:
            self.shell._status("wait until the run pauses, then press Replay & diff")
