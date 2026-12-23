"""Execution package (implementation phases 3-5, 9).

Modules planned in ARCHITECTURE.md Appendix A.1:
  model.py        architecture recognition: Qwen, Llama, MoE, hybrid layers  (done)
  stepper.py      ExecutionStepper — coroutine that yields StepEvent          (done)
  events.py       StepEvent, OpType, ExecPoint                                 (done)
  ops.py          primitive ops: matmul, attention, rmsnorm, softmax, ...      (done)
  tokenizer.py    tokenizer interface + fallbacks                              (done)
  breakpoints.py  BreakpointManager: layer / tensor / token / condition        (phase 5)
  checkpoint.py   Checkpoint snapshots for replay (Part II section 12)         (phase 9)
"""

from . import breakpoints, events, model, ops, stepper, tokenizer
from .breakpoints import Breakpoint, BreakpointManager
from .events import ExecPoint, OpType, StepEvent
from .model import LayerRoles, ModelDesc, Role
from .stepper import ExecutionStepper
from .tokenizer import CharTokenizer, LlamaCppTokenizer, Tokenizer

__all__ = [
    "breakpoints", "events", "model", "ops", "stepper", "tokenizer",
    "Breakpoint", "BreakpointManager",
    "ExecPoint", "OpType", "StepEvent",
    "LayerRoles", "ModelDesc", "Role",
    "ExecutionStepper",
    "CharTokenizer", "LlamaCppTokenizer", "Tokenizer",
]
