"""Stepper tests: event stream structure and numeric parity vs an independent
reference implementation (phase 4)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tensortrace.exec import CharTokenizer, ExecutionStepper, OpType
from tensortrace.gguf import GGUFFile

# Synthetic fixture geometry (see tests/conftest.py::_write_transformer_model).
HIDDEN, HEADS, KV, HEAD_DIM, INTER, VOCAB = 32, 4, 2, 8, 48, 64
THETA, EPS = 10000.0, 1e-5


# ---------------------------------------------------------------- reference

def _rms(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    return x / np.sqrt(np.mean(x * x, dtype=np.float32) + EPS) * w


def _silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x))


def _rot(x: np.ndarray, pos: int, theta: float = THETA) -> np.ndarray:
    freqs = 1.0 / (theta ** (np.arange(0, HEAD_DIM, 2, dtype=np.float32) / HEAD_DIM))
    ang = pos * freqs
    c, s = np.cos(ang), np.sin(ang)
    out = x.copy()
    out[..., 0::2] = x[..., 0::2] * c - x[..., 1::2] * s
    out[..., 1::2] = x[..., 0::2] * s + x[..., 1::2] * c
    return out


def _softmax(x: np.ndarray) -> np.ndarray:
    x = x - x.max(-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(-1, keepdims=True)


def reference_dense_forward(gguf: GGUFFile, ids: list[int], n_layers: int = 2):
    """Independent dense-llama forward pass over the F32 fixture weights."""
    k_caches = [np.zeros((KV, 0, HEAD_DIM), np.float32) for _ in range(n_layers)]
    v_caches = [np.zeros((KV, 0, HEAD_DIM), np.float32) for _ in range(n_layers)]
    logits: list[np.ndarray] = []
    residuals: list[np.ndarray] = []

    for pos, tok in enumerate(ids):
        x = gguf.tensor("token_embd.weight").dequantize()[tok]
        for li in range(n_layers):
            p = f"blk.{li}"
            h = _rms(x, gguf.tensor(f"{p}.attn_norm.weight").dequantize())
            q = (gguf.tensor(f"{p}.attn_q.weight").dequantize() @ h).reshape(HEADS, HEAD_DIM)
            k = (gguf.tensor(f"{p}.attn_k.weight").dequantize() @ h).reshape(KV, HEAD_DIM)
            v = (gguf.tensor(f"{p}.attn_v.weight").dequantize() @ h).reshape(KV, HEAD_DIM)
            q, k = _rot(q, pos), _rot(k, pos)
            k_caches[li] = np.concatenate([k_caches[li], k[:, None, :]], axis=1)
            v_caches[li] = np.concatenate([v_caches[li], v[:, None, :]], axis=1)
            k_rep = np.repeat(k_caches[li], HEADS // KV, axis=0)
            scores = np.einsum("hd,hpd->hp", q, k_rep) / np.sqrt(HEAD_DIM)
            probs = _softmax(scores)
            v_rep = np.repeat(v_caches[li], HEADS // KV, axis=0)
            attn = np.einsum("hp,hpd->hd", probs, v_rep)
            x = x + gguf.tensor(f"{p}.attn_output.weight").dequantize() @ attn.reshape(-1)

            h = _rms(x, gguf.tensor(f"{p}.ffn_norm.weight").dequantize())
            g = gguf.tensor(f"{p}.ffn_gate.weight").dequantize() @ h
            u = gguf.tensor(f"{p}.ffn_up.weight").dequantize() @ h
            a = _silu(g) * u
            x = x + gguf.tensor(f"{p}.ffn_down.weight").dequantize() @ a
            residuals.append(x.copy())

        h = _rms(x, gguf.tensor("output_norm.weight").dequantize())
        logits.append(gguf.tensor("output.weight").dequantize() @ h)
    return logits, residuals


def _run_stepper(path: Path, text: str, patch_table=None, max_new_tokens: int = 0):
    with GGUFFile(path) as gguf:
        tok = CharTokenizer(VOCAB)
        stepper = ExecutionStepper(gguf, tok, patch_table=patch_table)
        events = list(stepper.run(text, max_new_tokens=max_new_tokens))
        return events, stepper


# ------------------------------------------------------------------- tests

def test_logits_match_reference_single_token(llama_model_path: Path) -> None:
    assert CharTokenizer(VOCAB).encode("e") == [ord("e") % (VOCAB - 1)]
    with GGUFFile(llama_model_path) as gguf:
        ref_logits, ref_residuals = reference_dense_forward(gguf, [ord("e") % (VOCAB - 1)])
    events, stepper = _run_stepper(llama_model_path, "e")

    logit_events = [ev for ev in events if ev.point.op == OpType.LOGITS]
    assert len(logit_events) == 1
    np.testing.assert_allclose(logit_events[0].values, ref_logits[0], rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(stepper.residual, ref_residuals[-1], rtol=1e-4, atol=1e-5)


def test_logits_match_reference_two_tokens(llama_model_path: Path) -> None:
    ids = CharTokenizer(VOCAB).encode("ab")
    assert ids == [ord("a") % (VOCAB - 1), ord("b") % (VOCAB - 1)]
    with GGUFFile(llama_model_path) as gguf:
        ref_logits, _ = reference_dense_forward(gguf, ids)
    events, stepper = _run_stepper(llama_model_path, "ab")

    logit_events = [ev for ev in events if ev.point.op == OpType.LOGITS]
    assert [ev.point.token_pos for ev in logit_events] == [0, 1]
    np.testing.assert_allclose(logit_events[1].values, ref_logits[1], rtol=1e-4, atol=1e-5)
    assert stepper.kv_length == 2


def test_event_stream_structure(llama_model_path: Path) -> None:
    events, _ = _run_stepper(llama_model_path, "a")
    per_layer = [
        OpType.LAYERNORM, OpType.ATTN_QKV_PROJ, OpType.ATTN_SCORES, OpType.ATTN_SOFTMAX,
        OpType.ATTN_VALUE_AGG, OpType.ATTN_OUT_PROJ, OpType.RESIDUAL_ADD,
        OpType.LAYERNORM, OpType.FFN_GATE, OpType.FFN_UP, OpType.ACTIVATION,
        OpType.FFN_DOWN, OpType.RESIDUAL_ADD,
    ]
    expected = [OpType.EMBED_LOOKUP] + per_layer * 2 + [OpType.LAYERNORM, OpType.LOGITS]
    assert [ev.point.op for ev in events] == expected
    assert events[0].point.layer == -1
    assert events[-1].point.layer == 2
    assert {ev.point.token_pos for ev in events} == {0}
    # attention scores span the cached positions (one, for the first token)
    scores = next(ev for ev in events if ev.point.op == OpType.ATTN_SCORES)
    assert scores.values.shape == (HEADS, 1)


def test_step_over_into_out(llama_model_path: Path) -> None:
    with GGUFFile(llama_model_path) as gguf:
        stepper = ExecutionStepper(gguf, CharTokenizer(VOCAB))
        stepper.start("a")
        ev = stepper.step_over()
        assert ev is not None and ev.point.op == OpType.EMBED_LOOKUP

        # LAYERNORM is not expandable: step_into returns its single event.
        assert [e.point.op for e in stepper.step_into()] == [OpType.LAYERNORM]

        # ATTN_QKV_PROJ expands into row-chunk sub-events at the same ExecPoint.
        sub = stepper.step_into()
        assert len(sub) > 1
        assert all(e.point.op == OpType.ATTN_QKV_PROJ for e in sub)
        assert all(e.point == sub[0].point for e in sub)

        # step_out: skip the rest of layer 0; land on the first layer-1 event.
        assert stepper.current_event.point.layer == 0
        nxt = stepper.step_out()
        assert nxt is not None and nxt.point.layer == 1


def test_patch_table_hook_overrides_embedding(llama_model_path: Path) -> None:
    class FakePatch:
        def bind(self, shapes): pass

        def __init__(self) -> None:
            self.calls = 0

        def apply(self, tensor, values, index):
            self.calls += 1
            if tensor == "token_embd.weight":
                return np.zeros_like(values)
            return values

        def expire(self, point) -> None:  # part of the phase-8 patch contract
            pass

        def apply_write(self, tensor, values, layer=None):
            return values

        def baked_bytes(self, tensor):
            return {}

        def mask_attention(self, layer, scores):
            return scores

    clean_events, _ = _run_stepper(llama_model_path, "a")
    patch = FakePatch()
    patched_events, _ = _run_stepper(llama_model_path, "a", patch_table=patch)

    assert patch.calls > 0
    clean_logits = next(ev for ev in clean_events if ev.point.op == OpType.LOGITS).values
    patched_logits = next(ev for ev in patched_events if ev.point.op == OpType.LOGITS).values
    assert not np.allclose(clean_logits, patched_logits)


def test_greedy_generation(llama_model_path: Path) -> None:
    events, stepper = _run_stepper(llama_model_path, "ab", max_new_tokens=2)
    logit_events = [ev for ev in events if ev.point.op == OpType.LOGITS]
    assert [ev.point.token_pos for ev in logit_events] == [0, 1, 2, 3]

    ids = CharTokenizer(VOCAB).encode("ab")
    with GGUFFile(llama_model_path) as gguf:
        ref_logits, _ = reference_dense_forward(gguf, ids)
    next_id = int(np.argmax(ref_logits[1]))
    # position 2 continues from the reference token-1 logits
    with GGUFFile(llama_model_path) as gguf:
        ref2, _ = reference_dense_forward(gguf, [*ids, next_id])
    np.testing.assert_allclose(logit_events[2].values, ref2[2], rtol=1e-4, atol=1e-5)
    assert stepper.kv_length == 4


def test_qwen2_moe_aggregate_matches_reference(qwen2_moe_model_path: Path) -> None:
    ids = [3]
    with GGUFFile(qwen2_moe_model_path) as gguf:
        x = gguf.tensor("token_embd.weight").dequantize()[ids[0]]
        h = _rms(x, gguf.tensor("blk.0.attn_norm.weight").dequantize())
        q = (gguf.tensor("blk.0.attn_q.weight").dequantize() @ h).reshape(HEADS, HEAD_DIM)
        k = (gguf.tensor("blk.0.attn_k.weight").dequantize() @ h).reshape(KV, HEAD_DIM)
        v = (gguf.tensor("blk.0.attn_v.weight").dequantize() @ h).reshape(KV, HEAD_DIM)
        q, k = _rot(q, 0, 1000000.0), _rot(k, 0, 1000000.0)  # qwen2 rope base
        k_rep = np.repeat(k, HEADS // KV, axis=0)
        scores = (q * k_rep).sum(-1, keepdims=True) / np.sqrt(HEAD_DIM)  # (HEADS, 1)
        probs = _softmax(scores)
        v_rep = np.repeat(v, HEADS // KV, axis=0)[:, None, :]            # (HEADS, 1, HEAD_DIM)
        attn = np.einsum("hp,hpd->hd", probs, v_rep)
        x = x + gguf.tensor("blk.0.attn_output.weight").dequantize() @ attn.reshape(-1)

        h = _rms(x, gguf.tensor("blk.0.ffn_norm.weight").dequantize())
        router = gguf.tensor("blk.0.ffn_gate.weight").dequantize() @ h  # (4,)
        p = _softmax(router)
        top = np.argsort(-p)[:2]
        w = p[top] / p[top].sum()
        out = np.zeros(HIDDEN, dtype=np.float32)
        gates = gguf.tensor("blk.0.ffn_gate_exps.weight").dequantize()
        ups = gguf.tensor("blk.0.ffn_up_exps.weight").dequantize()
        downs = gguf.tensor("blk.0.ffn_down_exps.weight").dequantize()
        for e, wi in zip(top, w):
            a = _silu(gates[e] @ h) * (ups[e] @ h)
            out = out + wi * (downs[e] @ a)
        x = x + out
        h = _rms(x, gguf.tensor("output_norm.weight").dequantize())
        ref_logits = gguf.tensor("output.weight").dequantize() @ h

    events, _ = _run_stepper(qwen2_moe_model_path, chr(3))
    assert CharTokenizer(VOCAB).encode(chr(3)) == [3]
    logits = next(ev for ev in events if ev.point.op == OpType.LOGITS).values
    np.testing.assert_allclose(logits, ref_logits, rtol=1e-4, atol=1e-5)

    router_ev = next(ev for ev in events if ev.point.op == OpType.ROUTER)
    assert router_ev.selected_experts == tuple(int(e) for e in top)


def test_llama_moe_per_expert_matches_reference(llama_moe_model_path: Path) -> None:
    with GGUFFile(llama_moe_model_path) as gguf:
        x = gguf.tensor("token_embd.weight").dequantize()[7]
        h = _rms(x, gguf.tensor("blk.0.attn_norm.weight").dequantize())
        q = (gguf.tensor("blk.0.attn_q.weight").dequantize() @ h).reshape(HEADS, HEAD_DIM)
        k = (gguf.tensor("blk.0.attn_k.weight").dequantize() @ h).reshape(KV, HEAD_DIM)
        v = (gguf.tensor("blk.0.attn_v.weight").dequantize() @ h).reshape(KV, HEAD_DIM)
        q, k = _rot(q, 0), _rot(k, 0)
        k_rep = np.repeat(k, HEADS // KV, axis=0)
        scores = (q * k_rep).sum(-1, keepdims=True) / np.sqrt(HEAD_DIM)
        probs = _softmax(scores)
        v_rep = np.repeat(v, HEADS // KV, axis=0)[:, None, :]
        attn = np.einsum("hp,hpd->hd", probs, v_rep)
        x = x + gguf.tensor("blk.0.attn_output.weight").dequantize() @ attn.reshape(-1)

        h = _rms(x, gguf.tensor("blk.0.ffn_norm.weight").dequantize())
        router = gguf.tensor("blk.0.ffn_gate_inp.weight").dequantize() @ h
        p = _softmax(router)
        top = np.argsort(-p)[:2]
        w = p[top] / p[top].sum()
        out = np.zeros(HIDDEN, dtype=np.float32)
        for e, wi in zip(top, w):
            g = gguf.tensor(f"blk.0.ffn_gate.{e}.weight").dequantize() @ h
            u = gguf.tensor(f"blk.0.ffn_up.{e}.weight").dequantize() @ h
            d = gguf.tensor(f"blk.0.ffn_down.{e}.weight").dequantize() @ (_silu(g) * u)
            out = out + wi * d
        x = x + out
        h = _rms(x, gguf.tensor("output_norm.weight").dequantize())
        ref_logits = gguf.tensor("output.weight").dequantize() @ h

    events, _ = _run_stepper(llama_moe_model_path, chr(7))  # ord('\x07') % 63 == 7
    logits = next(ev for ev in events if ev.point.op == OpType.LOGITS).values
    np.testing.assert_allclose(logits, ref_logits, rtol=1e-4, atol=1e-5)


def test_token_id_out_of_range_is_rejected(llama_model_path: Path) -> None:
    class BadTok:
        vocab_size = VOCAB
        eos_token_id = VOCAB - 1

        def encode(self, text):
            return [1000]

    with GGUFFile(llama_model_path) as gguf:
        stepper = ExecutionStepper(gguf, BadTok())
        with pytest.raises(ValueError, match="out of range"):
            list(stepper.run("x"))
