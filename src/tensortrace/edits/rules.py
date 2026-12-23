"""Conditional tamp rules (Part II section 14).

A rule is "whenever *condition* holds for a StepEvent, apply *operation*".
The condition is evaluated exactly like a breakpoint condition (the event's
``values`` / ``attention_weights`` / ``router_logits`` / ``selected_experts``
in scope with a small math namespace), and the action is emitted as one or
more :class:`EditRecord` s that the executor inserts into the patch table
after yielding the triggering event.

``value_fn`` supports vector payloads computed from the triggering event —
this is what makes activation-space abliteration possible: a rule can
subtract the projection of the current residual onto a refusal direction
(see :mod:`tensortrace.analysis.ablation`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable

import numpy as np

from .records import EditOp, EditRecord, EditScope, Lifetime

if TYPE_CHECKING:
    from tensortrace.exec.events import StepEvent

IndexEntry = int | slice

#: Same restricted namespace as breakpoint conditions.
_CONDITION_GLOBALS = {
    "__builtins__": {},
    "np": np,
    "abs": abs,
    "min": min,
    "max": max,
    "sum": sum,
    "any": any,
    "all": all,
}


@dataclass
class TampRule:
    """A conditional side-effect edit."""

    condition: str
    tensor: str
    index: tuple[IndexEntry, ...]
    op: EditOp
    value: float | tuple[float, ...]
    lifetime: Lifetime = Lifetime.TOKEN
    scope: EditScope = EditScope.ACTIVATION
    label: str = ""
    max_fires: int = 1 << 30
    value_fn: Callable[["StepEvent"], float | tuple | None] | None = None
    # Phase-9 extension: evaluated at APPLY time as ``dynamic(values, layer)``
    # (ablation projections need the stream being written, not the trigger).
    dynamic_fn: Callable | None = None
    _fires: int = field(default=0, repr=False)

    def matches(self, ev: "StepEvent") -> bool:
        namespace = {
            "values": ev.values,
            "attention_weights": ev.attention_weights,
            "router_logits": ev.router_logits,
            "selected_experts": ev.selected_experts,
            "point": ev.point,
            "tensor": ev.tensor,
        }
        try:
            return bool(eval(self.condition, _CONDITION_GLOBALS, namespace))  # noqa: S307
        except Exception:
            return False

    def make_record(self, ev: "StepEvent") -> EditRecord | None:
        if self._fires >= self.max_fires:
            return None
        value = self.value
        if self.value_fn is not None:
            computed = self.value_fn(ev)
            if computed is None:
                return None
            value = computed
        self._fires += 1
        return EditRecord(
            tensor=self.tensor, index=self.index, op=self.op, value=value,
            scope=self.scope, lifetime=self.lifetime, label=self.label,
            created_at=ev.point, dynamic=self.dynamic_fn)


class RuleEngine:
    """Checks every rule against each event and returns the side-effect edits."""

    def __init__(self, rules: list[TampRule] | None = None) -> None:
        self.rules: list[TampRule] = list(rules or [])

    def add(self, rule: TampRule) -> None:
        self.rules.append(rule)

    def reset(self) -> None:
        for rule in self.rules:
            rule._fires = 0

    def check(self, ev: "StepEvent") -> list[EditRecord]:
        records: list[EditRecord] = []
        for rule in self.rules:
            if rule.matches(ev):
                record = rule.make_record(ev)
                if record is not None:
                    records.append(record)
        return records
