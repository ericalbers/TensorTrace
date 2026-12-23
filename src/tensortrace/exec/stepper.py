"""ExecutionStepper — coroutine-based executor (phase 4).

Contract (ARCHITECTURE.md Appendix A.4): a generator that yields one
:class:`~tensortrace.exec.events.StepEvent` per primitive operation, and whose
``read()`` method is the single choke point where dequantized values are
overridden by the patch table. Not implemented yet.
"""
