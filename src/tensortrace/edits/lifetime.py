"""Edit lifetime rules (Part II section 10.2).

Lifetimes are evaluated against the execution point:

- **STEP** — the edit dies once execution moves past the operation during
  which it was active. The executor expires after *yielding* each event, so
  an edit created while paused at point P stays alive through the next
  operation (whose event is yielded at Q) and is dropped right after.
- **TOKEN** — survives the rest of the current token's forward pass and is
  dropped when the first event of a later token is yielded.
- **SESSION** — never expires automatically; only revert/undo removes it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from .records import EditRecord, Lifetime

if TYPE_CHECKING:
    from tensortrace.exec.events import ExecPoint


def exec_order(point: "ExecPoint") -> tuple[int, int, int]:
    """Total order over execution points: token first, then layer, then op.

    Op ordinal 0 is EMBED_LOOKUP and LOGITS is last, so within a layer the
    enum order matches stream order.
    """
    return (point.token_pos, point.layer, point.op.value)


def should_expire(record: EditRecord, point: "ExecPoint") -> bool:
    """True if ``record`` must be dropped once execution reaches ``point``."""
    if record.lifetime == Lifetime.SESSION:
        return False
    order = exec_order(point)
    created = exec_order(record.created_at)
    if record.lifetime == Lifetime.STEP:
        return order > created
    # TOKEN: drop when a later token's forward pass begins.
    return point.token_pos > record.created_at.token_pos


def expire_records(records: list[EditRecord], point: "ExecPoint") -> list[EditRecord]:
    """Split ``records`` into (expired, surviving) at ``point``."""
    expired = [r for r in records if should_expire(r, point)]
    surviving = [r for r in records if not should_expire(r, point)]
    return expired, surviving
