"""BreakpointManager — layer / tensor pattern / token / condition breakpoints (phase 5).

A :class:`Breakpoint` matches a :class:`~tensortrace.exec.events.StepEvent`
when all of its set fields hold:

- ``layer`` — exact layer index (``-1`` = embedding, ``n_layers`` = logits)
- ``tensor_pattern`` — regular expression over the tensor name
- ``token_pos`` — exact token position in the sequence
- ``condition`` — a Python expression evaluated with the event's arrays in
  scope (``values``, ``attention_weights``, ``router_logits``, ``selected_experts``)
  plus a small math namespace (``np``, ``abs``, ``min``, ``max``, ``sum``).

Conditions are the "data breakpoint" of the tool: ``values.max() > 0.3`` or
``attention_weights[0].max() > 0.5`` pause execution exactly where the
interesting thing happens. Expressions are trusted local input (this is a
debugger), so no sandboxing beyond a restricted builtins table.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from .events import StepEvent

#: Safe-ish namespace for breakpoint conditions.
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


@dataclass(frozen=True)
class Breakpoint:
    """A halt condition evaluated against each StepEvent."""

    layer: int | None = None
    tensor_pattern: str | None = None
    token_pos: int | None = None
    condition: str | None = None
    label: str = ""

    def matches(self, ev: StepEvent) -> bool:
        if self.layer is not None and ev.point.layer != self.layer:
            return False
        if self.token_pos is not None and ev.point.token_pos != self.token_pos:
            return False
        if self.tensor_pattern is not None and re.search(self.tensor_pattern, ev.tensor) is None:
            return False
        if self.condition is not None:
            namespace = {
                "values": ev.values,
                "attention_weights": ev.attention_weights,
                "router_logits": ev.router_logits,
                "selected_experts": ev.selected_experts,
            }
            try:
                result = eval(self.condition, _CONDITION_GLOBALS, namespace)  # noqa: S307
            except Exception:
                return False
            if not bool(result):
                return False
        return True

    def describe(self) -> str:
        parts: list[str] = []
        if self.layer is not None:
            parts.append(f"layer={self.layer}")
        if self.tensor_pattern is not None:
            parts.append(f"tensor~/{self.tensor_pattern}/")
        if self.token_pos is not None:
            parts.append(f"token={self.token_pos}")
        if self.condition is not None:
            parts.append(self.condition)
        if not parts:
            parts.append("(always)")
        return f"{self.label or 'breakpoint'}: " + " AND ".join(parts)


class BreakpointManager:
    """A set of breakpoints; returns the first one that matches an event."""

    def __init__(self, breakpoints: list[Breakpoint] | None = None) -> None:
        self._breakpoints: list[Breakpoint] = list(breakpoints or [])

    def add(self, bp: Breakpoint) -> None:
        self._breakpoints.append(bp)

    def remove(self, bp: Breakpoint) -> None:
        self._breakpoints.remove(bp)

    def clear(self) -> None:
        self._breakpoints.clear()

    def check(self, ev: StepEvent) -> Breakpoint | None:
        for bp in self._breakpoints:
            if bp.matches(ev):
                return bp
        return None

    def describe(self) -> str:
        return "; ".join(bp.describe() for bp in self._breakpoints) or "(no breakpoints)"

    def __len__(self) -> int:
        return len(self._breakpoints)

    def __iter__(self):
        return iter(self._breakpoints)
