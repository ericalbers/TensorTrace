"""Execution package (implementation phases 3-5, 9).

Modules planned in ARCHITECTURE.md Appendix A.1:
  model.py        architecture recognition: Qwen, Llama, MoE, hybrid layers  (done)
  stepper.py      ExecutionStepper — coroutine that yields StepEvent          (done)
  events.py       StepEvent, OpType, ExecPoint                                 (done)
  ops.py          primitive ops: matmul, attention, rmsnorm, softmax, ...      (done)
  tokenizer.py    tokenizer interface + fallbacks                              (done)
  breakpoints.py  BreakpointManager: layer / tensor / token / condition        (done)
  checkpoint.py   Checkpoint snapshots for replay (Part II section 13)        (done)
  branch.py       Branch: checkpoint + patch table + rules, replayable        (done)
"""

from . import breakpoints, branch, checkpoint, events, model, ops, stepper, tokenizer
from .branch import Branch, run_branch
from .breakpoints import Breakpoint, BreakpointManager
from .checkpoint import Checkpoint
from .events import ExecPoint, OpType, StepEvent
from .flow import FlowEdges, FlowTracer
from .trace import Link, ObjectTrace, PassRecorder, trace_object
from .recording import Recording, model_info
from .explain import Explainer, Explanation, Part, chain_text, explanation_log, part_name
from .model import LayerRoles, ModelDesc, Role
from .stepper import ExecutionStepper
from .batch import BatchRunner, KeepingStepper, Stopped, generate
from .chat import ChatTokenizer
from .lens import read_as_words
from .tokenizer import CharTokenizer, LlamaCppTokenizer, Tokenizer

__all__ = [
    "breakpoints", "branch", "checkpoint", "events", "model", "ops",
    "stepper", "tokenizer",
    "Branch", "run_branch", "Checkpoint",
    "Breakpoint", "BreakpointManager",
    "ExecPoint", "OpType", "StepEvent",
    "FlowEdges", "FlowTracer",
    "Link", "ObjectTrace", "PassRecorder", "trace_object",
    "Recording", "model_info",
    "Explainer", "Explanation", "Part", "chain_text", "explanation_log", "part_name",
    "LayerRoles", "ModelDesc", "Role",
    "ExecutionStepper",
    "BatchRunner", "KeepingStepper", "Stopped", "generate", "ChatTokenizer", "read_as_words",
    "CharTokenizer", "LlamaCppTokenizer", "Tokenizer",
]
