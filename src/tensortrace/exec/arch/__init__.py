"""What sets each family of models apart, one module each.

A new family gets a module with a ``rules`` function, an entry here, and one in
:data:`tensortrace.exec.support.FAMILIES`.
"""

from __future__ import annotations

from . import gemma, granite, mistral3, phi3, qwen35, qwen4
from .draft import Draft, lookup

#: Families without an entry need no rules of their own.
RULES = {
    "gemma": gemma.rules, "gemma2": gemma.rules, "gemma3": gemma.rules,
    "granite": granite.rules, "granitemoe": granite.rules,
    "mistral3": mistral3.rules, "phi3": phi3.rules,
    "qwen35": qwen35.rules, "qwen35moe": qwen35.rules, "qwen4exp": qwen4.rules,
}


def rules(draft: Draft) -> dict:
    """The family's own fields of the model description."""
    own = RULES.get(draft.arch)
    return own(draft) if own else {}


__all__ = ["Draft", "RULES", "lookup", "rules"]
