"""Qwen3 math regression tests (review follow-up).

The synthetic reference tests miss two Qwen3 bugs because the test
reference shares the same (wrong) layouts and because position 0 makes
RoPE an identity. These tests pin the CORRECT semantics directly:

- Qwen3 Q/K RMSNorm is per head (each head row normalized by its own
  mean square), not averaged over all heads together.
- Qwen2/Qwen3 RoPE uses the split-half (neox) pairing, not adjacent pairs.

A real-model regression (skipped when the GGUF is absent) checks that
"The capital of France is" predicts "Paris" and matches llama.cpp logits
within the parity tolerance.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tensortrace.exec import ops


# ------------------------------------------------------------------ ops


def test_rms_norm_axis_is_per_row() -> None:
    rng = np.random.default_rng(0)
    x = rng.standard_normal((3, 8), dtype=np.float32)
    weight = np.ones(8, dtype=np.float32)
    eps = 1e-6

    per_head = ops.rms_norm(x, weight, eps, axis=-1)
    global_norm = ops.rms_norm(x, weight, eps)
    # per-head output differs from the global-mean output...
    assert not np.allclose(per_head, global_norm)
    # ...and matches the manual per-row formula exactly
    manual = x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True,
                                 dtype=np.float32) + eps)
    np.testing.assert_array_equal(per_head, manual * weight)


def test_rope_neox_split_half_layout() -> None:
    rng = np.random.default_rng(1)
    x = rng.standard_normal((2, 8), dtype=np.float32)
    cos, sin = ops.rope_table(10000.0, 8, 16)

    # neox manual reference: rotate the two halves against each other
    half = 4
    c, s = cos[3], sin[3]
    x0, x1 = x[:, :half], x[:, half:]
    manual = np.concatenate([x0 * c - x1 * s, x0 * s + x1 * c], axis=-1)
    np.testing.assert_allclose(
        ops.rope_apply(x, 3, cos, sin, style="neox"), manual, rtol=1e-6)

    # the two layouts genuinely differ away from position 0
    interleaved = ops.rope_apply(x, 3, cos, sin, style="interleaved")
    assert not np.allclose(interleaved, manual)


def test_rope_is_identity_at_position_zero() -> None:
    # documents why position-0 synthetic tests can't catch layout bugs
    rng = np.random.default_rng(2)
    x = rng.standard_normal((1, 8), dtype=np.float32)
    cos, sin = ops.rope_table(1000000.0, 8, 16)
    for style in ("interleaved", "neox"):
        np.testing.assert_allclose(
            ops.rope_apply(x, 0, cos, sin, style=style), x, rtol=1e-6)


# ------------------------------------------------------------------ real model

QWEN3_MODEL = Path("models/Qwen3-0.6B-Q4_K_M.gguf")
QWEN3_SKIP = pytest.mark.skipif(
    not QWEN3_MODEL.exists(),
    reason="real Qwen3-0.6B GGUF not present (models/Qwen3-0.6B-Q4_K_M.gguf)")


@QWEN3_SKIP
def test_qwen3_capital_of_france_predicts_paris() -> None:
    pytest.importorskip("llama_cpp")
    from tensortrace.exec import ExecutionStepper, LlamaCppTokenizer
    from tensortrace.gguf import GGUFFile

    with GGUFFile(QWEN3_MODEL) as gguf:
        tokenizer = LlamaCppTokenizer(QWEN3_MODEL)
        stepper = ExecutionStepper(gguf, tokenizer)
        events = list(stepper.run("The capital of France is"))
        logits = events[-1].values
        next_id = int(np.argmax(logits))
        text = tokenizer.decode([next_id]).strip().lower()
        assert "paris" in text, (
            f"next token {next_id!r} decoded to {text!r}, expected 'Paris'")


@QWEN3_SKIP
def test_qwen3_logits_match_llamacpp_within_parity_tolerance() -> None:
    pytest.importorskip("llama_cpp")
    from tensortrace.exec import ExecutionStepper, LlamaCppTokenizer
    from tensortrace.gguf import GGUFFile

    with GGUFFile(QWEN3_MODEL) as gguf:
        stepper = ExecutionStepper(gguf, LlamaCppTokenizer(QWEN3_MODEL))
        events = list(stepper.run("The capital of France is"))
        ours = events[-1].values

        import llama_cpp
        llama = llama_cpp.Llama(model_path=str(QWEN3_MODEL), n_ctx=128,
                                verbose=False, logits_all=True)
        ids = llama.tokenize(b"The capital of France is", add_bos=True)
        llama.reset()
        llama.eval(ids)
        theirs = np.asarray(llama.eval_logits[-1], dtype=np.float32)
        del llama

        per_logit = np.abs(ours - theirs)
        assert float(per_logit.max()) < 3.0, (
            f"max per-logit error {float(per_logit.max()):.3f} exceeds "
            f"the parity tolerance 3.0 (mean {float(per_logit.mean()):.3f})")
