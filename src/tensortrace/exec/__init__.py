"""Execution package (implementation phases 3-5, 9).

Modules planned in ARCHITECTURE.md Appendix A.1:
  model.py        architecture recognition: Qwen, Llama, MoE, hybrid layers
  stepper.py      ExecutionStepper — coroutine that yields StepEvent
  events.py       StepEvent, OpType, ExecPoint  (implemented)
  ops.py          primitive ops: matmul, attention, rmsnorm, softmax, ...
  breakpoints.py  BreakpointManager: layer / tensor / token / condition
  checkpoint.py   Checkpoint snapshots for replay (Part II section 12)
"""

from . import events

__all__ = ["events"]
