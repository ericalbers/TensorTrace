"""Checkpoint snapshots and replay (phase 9).

Snapshot the residual stream, KV cache, token position, and RNG state at a
breakpoint so edits can be tested by replaying rather than re-running the
whole prompt (Part II section 12). Not implemented yet.
"""
