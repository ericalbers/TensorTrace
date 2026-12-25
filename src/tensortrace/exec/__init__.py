"""Running a model one operation at a time, and recording and explaining the run.

ARCHITECTURE.md Appendix A.1 lists the modules.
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
from .batch import BatchRunner, KeepingStepper, Stopped, generate, sample
from .sampling import Sampler
from .weights import WeightCache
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
    "BatchRunner", "KeepingStepper", "WeightCache", "Stopped", "generate", "sample", "Sampler", "ChatTokenizer", "read_as_words",
    "CharTokenizer", "LlamaCppTokenizer", "Tokenizer",
]
