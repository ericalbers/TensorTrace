"""Branching (Part II section 13): fork execution at a checkpoint.

A branch bundles a checkpoint with its own patch table and rule engine; the
executor replays from the checkpoint with the branch's overlays, so the same
prompt prefix produces comparable outputs under different tamps. Combine
with :mod:`tensortrace.scene.diff` for the "what changed?" view.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable

from tensortrace.edits import PatchTable
from tensortrace.edits.rules import RuleEngine

if TYPE_CHECKING:
    from tensortrace.exec.checkpoint import Checkpoint
    from tensortrace.exec.events import StepEvent
    from tensortrace.exec.weights import WeightCache
    from tensortrace.gguf import GGUFFile


@dataclass
class Branch:
    """One replayable fork of the execution."""

    name: str
    checkpoint: "Checkpoint"
    patch_table: PatchTable = field(default_factory=PatchTable)
    rules: RuleEngine | None = None


def run_branch(gguf: "GGUFFile", tokenizer, branch: Branch,
               max_new_tokens: int = 1, weights: "WeightCache | None" = None,
               stop: Callable[[], bool] = lambda: False) -> list["StepEvent"]:
    """Replay ``branch`` from its checkpoint and return the event stream.

    Raises :class:`~tensortrace.exec.batch.Stopped` once ``stop()`` is true.
    """
    from tensortrace.exec import ExecutionStepper
    from tensortrace.exec.batch import Stopped

    stepper = ExecutionStepper(gguf, tokenizer,
                               patch_table=branch.patch_table,
                               rule_engine=branch.rules, weights=weights)
    events = []
    for event in stepper.replay(branch.checkpoint, max_new_tokens):
        if stop():
            raise Stopped
        events.append(event)
    return events
