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


def should_expire(record: EditRecord, point: "ExecPoint", passed: bool = True) -> bool:
    """True if ``record`` must be dropped once execution reaches ``point``.

    ``passed`` says whether the current token's pass has been at the record's
    ``created_at``. It has for an edit made while paused there. It has not for
    one loaded from a script and dated further on, which waits for its point.
    It cannot be worked out from the two points: norms and residual adds occur
    twice per layer, with equal points.
    """
    created = record.created_at
    if record.lifetime == Lifetime.SESSION:
        return False
    if record.lifetime == Lifetime.STEP:
        if passed:
            return point != created
        return (point.token_pos, point.layer) > (created.token_pos, created.layer)
    # TOKEN: drop when a later token's forward pass begins.
    return point.token_pos > created.token_pos


def expire_records(records: list[EditRecord], point: "ExecPoint") -> list[EditRecord]:
    """Split ``records`` into (expired, surviving) at ``point``."""
    expired = [r for r in records if should_expire(r, point)]
    surviving = [r for r in records if not should_expire(r, point)]
    return expired, surviving
