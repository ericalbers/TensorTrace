"""Breakpoint and head_dim-resolution tests (phase 5)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from tensortrace.exec import (
    Breakpoint,
    BreakpointManager,
    CharTokenizer,
    ExecutionStepper,
    ModelDesc,
    OpType,
)
from tensortrace.gguf import GGUFFile

VOCAB = 64


def _events(llama_model_path: Path, text: str = "a"):
    with GGUFFile(llama_model_path) as gguf:
        stepper = ExecutionStepper(gguf, CharTokenizer(VOCAB))
        return list(stepper.run(text))


def test_breakpoint_field_matching(llama_model_path: Path) -> None:
    events = _events(llama_model_path)

    assert Breakpoint(layer=0).matches(events[1])
    assert not Breakpoint(layer=0).matches(events[0])
    assert Breakpoint(tensor_pattern=r"ffn_down").matches(
        next(ev for ev in events if "ffn_down" in ev.tensor))
    assert not Breakpoint(tensor_pattern=r"ffn_down").matches(events[0])
    assert Breakpoint(token_pos=0).matches(events[0])
    assert not Breakpoint(token_pos=1).matches(events[0])
    assert Breakpoint(condition="values is not None and values.shape == (48,)").matches(
        next(ev for ev in events if ev.point.op == OpType.FFN_GATE))
    assert not Breakpoint(condition="values.max() > 1e9").matches(events[0])
    # A condition that raises never matches.
    assert not Breakpoint(condition="values.max(").matches(events[0])


def test_breakpoint_manager_first_hit(llama_model_path: Path) -> None:
    events = _events(llama_model_path)
    manager = BreakpointManager([
        Breakpoint(layer=1, label="layer-one"),
        Breakpoint(tensor_pattern="ffn_down", label="ffn-down"),
    ])
    # Layer-1 LAYERNORM comes before the layer-0 ffn_down event? No: layer 0
    # ffn_down precedes everything in layer 1, so the ffn_down breakpoint wins.
    hits = [(i, manager.check(ev)) for i, ev in enumerate(events) if manager.check(ev) is not None]
    assert hits and hits[0][1].label == "ffn-down"


def test_continue_until_stops_at_layer(llama_model_path: Path) -> None:
    with GGUFFile(llama_model_path) as gguf:
        stepper = ExecutionStepper(gguf, CharTokenizer(VOCAB))
        stepper.start("a")
        ev = stepper.continue_until(Breakpoint(layer=1))
        assert ev is not None
        assert ev.point.layer == 1
        assert ev.point.op == OpType.LAYERNORM  # first event of layer 1


def test_continue_until_condition_never_hits(llama_model_path: Path) -> None:
    with GGUFFile(llama_model_path) as gguf:
        stepper = ExecutionStepper(gguf, CharTokenizer(VOCAB))
        stepper.start("a")
        ev = stepper.continue_until(Breakpoint(condition="values.max() > 1e9"))
        assert ev is None  # stream exhausted without a hit


def test_qwen3_style_head_dim_from_metadata(qwen3_style_model_path: Path) -> None:
    with GGUFFile(qwen3_style_model_path) as gguf:
        desc = ModelDesc.from_gguf(gguf)
        assert desc.architecture == "qwen3"
        assert desc.hidden_dim == 32
        assert desc.n_heads == 4
        assert desc.n_kv_heads == 2
        # hidden // heads would be 8; the model decouples head_dim (16).
        assert desc.head_dim == 16
        # Qwen3-style per-head Q/K norms resolve.
        assert desc.layers[0].attn_q_norm == "blk.0.attn_q_norm.weight"
        assert desc.layers[0].attn_k_norm == "blk.0.attn_k_norm.weight"

        # The stepper executes the decoupled geometry end to end.
        stepper = ExecutionStepper(gguf, CharTokenizer(64))
        events = list(stepper.run("a"))
        scores = next(ev for ev in events if ev.point.op == OpType.ATTN_SCORES)
        assert scores.values.shape == (4, 1)
        logits = next(ev for ev in events if ev.point.op == OpType.LOGITS)
        assert logits.values.shape == (64,)
        assert np.all(np.isfinite(logits.values))
