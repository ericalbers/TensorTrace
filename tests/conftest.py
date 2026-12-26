"""Shared fixtures: a synthetic tiny GGUF covering every supported format.

The file is written with gguf-py's writer (which quantizes with its reference
implementations), so the same file serves as both a reader test fixture and a
dequantization oracle source.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import gguf.quants as gguf_quants
from gguf import GGUFWriter
from gguf.constants import GGML_QUANT_SIZES, GGMLQuantizationType as Q


def _quantized_tensor(rng: np.random.Generator, shape: tuple[int, ...], qtype: Q) -> np.ndarray:
    """Quantize float data to raw bytes with gguf-py (the reference path)."""
    data = rng.standard_normal(shape).astype(np.float32)
    return gguf_quants.quantize(data, qtype).astype(np.uint8), \
        gguf_quants.quant_shape_to_byte_shape(shape, qtype)


def _k_quant_bytes(rng: np.random.Generator, n_blocks: int, qtype: Q) -> np.ndarray:
    """Raw K-quant block bytes.

    gguf-py 0.19 cannot quantize the K-quants, so the fixture writes arbitrary
    (but well-formed) block bytes directly. Any bytes decode to something, and
    decode parity is what the tests verify. The fp16 d/dmin headers are set to
    1.0 so garbage bytes don't produce inf/NaN noise.
    """
    ts = GGML_QUANT_SIZES[qtype][1]
    blocks = rng.integers(0, 256, size=(n_blocks, ts), dtype=np.uint8)
    one = np.array([1.0], dtype=np.float16).view(np.uint8)  # [0x00, 0x3C]
    blocks[:, 0:2] = one
    if qtype in (Q.Q4_K, Q.Q5_K):
        blocks[:, 2:4] = one
    elif qtype == Q.Q6_K:
        blocks[:, 208:210] = one  # Q6_K: d lives after ql/qh/scales
    return blocks


@pytest.fixture(scope="session")
def tiny_gguf_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("gguf") / "tiny.gguf"
    rng = np.random.default_rng(42)

    writer = GGUFWriter(path, arch="llama")
    writer.add_name("tiny-test")
    writer.add_uint32("test.uint", 7)
    writer.add_bool("test.bool", True)
    writer.add_string("test.string", "hello-tensortrace")
    writer.add_array("test.array", [1.5, -2.5, 3.25])

    # NOTE: gguf-py 0.19's writer does not auto-quantize, so quantized tensors
    # are passed as pre-quantized uint8 bytes together with their byte shape.
    q40_bytes, q40_shape = _quantized_tensor(rng, (64, 64), Q.Q4_0)
    q80_bytes, q80_shape = _quantized_tensor(rng, (256,), Q.Q8_0)
    bf16_bytes, bf16_shape = _quantized_tensor(rng, (64, 64), Q.BF16)

    writer.add_tensor("tok_embd.weight", rng.standard_normal((64, 64), dtype=np.float32).astype(np.float16))
    writer.add_tensor("blk.0.attn_q.weight", q40_bytes, raw_shape=q40_shape, raw_dtype=Q.Q4_0)
    writer.add_tensor("blk.0.attn_k.weight", q80_bytes, raw_shape=q80_shape, raw_dtype=Q.Q8_0)
    writer.add_tensor("blk.0.ffn_gate.weight", _k_quant_bytes(rng, 128, Q.Q4_K),
                      raw_shape=(128, GGML_QUANT_SIZES[Q.Q4_K][1]), raw_dtype=Q.Q4_K)
    writer.add_tensor("blk.0.ffn_up.weight", _k_quant_bytes(rng, 1, Q.Q5_K),
                      raw_shape=(GGML_QUANT_SIZES[Q.Q5_K][1],), raw_dtype=Q.Q5_K)
    writer.add_tensor("blk.0.ffn_down.weight", _k_quant_bytes(rng, 1, Q.Q6_K),
                      raw_shape=(GGML_QUANT_SIZES[Q.Q6_K][1],), raw_dtype=Q.Q6_K)
    writer.add_tensor("out.weight", bf16_bytes, raw_shape=bf16_shape, raw_dtype=Q.BF16)
    writer.add_tensor("scalar.weight", rng.standard_normal((32,), dtype=np.float32))

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return path


@pytest.fixture(scope="session")
def tiny_tensors(tiny_gguf_path: Path) -> dict[str, tuple[Q, np.ndarray]]:
    """Raw stored bytes per tensor, as read by gguf-py's own reader."""
    from gguf.gguf_reader import GGUFReader

    reader = GGUFReader(tiny_gguf_path, mode="r")
    out: dict[str, tuple[Q, np.ndarray]] = {}
    for t in reader.tensors:
        out[t.name] = (Q(t.tensor_type), np.ascontiguousarray(t.data.view(np.uint8).reshape(-1)))
    return out


def _write_transformer_model(
    path: Path, *,
    arch: str = "llama",
    n_layers: int = 2,
    hidden: int = 32,
    heads: int = 4,
    kv_heads: int = 2,
    vocab: int = 64,
    inter: int = 48,
    context: int = 64,
    head_dim: int | None = None,  # None -> hidden // heads (Qwen3 sets its own)
    qk_norm: bool = False,        # Qwen3-style per-head Q/K RMSNorm tensors
    moe: str = "none",       # "none" | "qwen" (shared _exps) | "llama" (per-expert)
    experts: int = 4,
    seed: int = 123,
) -> Path:
    """Write a small, fully-resolvable dense or MoE transformer in GGUF.

    Weights are F32 so the stepper tests can compare against an independent
    reference implementation without dequantization concerns.
    """
    rng = np.random.default_rng(seed)
    head_dim = head_dim if head_dim is not None else hidden // heads
    w = GGUFWriter(path, arch=arch)
    w.add_name(f"synthetic-{arch}")
    w.add_context_length(context)
    w.add_embedding_length(hidden)
    w.add_block_count(n_layers)
    w.add_feed_forward_length(inter)
    w.add_head_count(heads)
    w.add_head_count_kv(kv_heads)
    w.add_rope_dimension_count(head_dim)
    w.add_rope_freq_base(10000.0 if arch == "llama" else 1000000.0)
    w.add_layer_norm_rms_eps(1e-5)
    w.add_vocab_size(vocab)
    w.add_file_type(1)
    if moe != "none":
        w.add_expert_count(experts)
        w.add_expert_used_count(2)

    scale = 0.1
    w.add_tensor("token_embd.weight", rng.standard_normal((vocab, hidden), dtype=np.float32) * scale)
    for i in range(n_layers):
        p = f"blk.{i}"
        w.add_tensor(f"{p}.attn_norm.weight", np.ones(hidden, dtype=np.float32))
        w.add_tensor(f"{p}.attn_q.weight",
                     rng.standard_normal((heads * head_dim, hidden), dtype=np.float32) * scale)
        w.add_tensor(f"{p}.attn_k.weight",
                     rng.standard_normal((kv_heads * head_dim, hidden), dtype=np.float32) * scale)
        w.add_tensor(f"{p}.attn_v.weight",
                     rng.standard_normal((kv_heads * head_dim, hidden), dtype=np.float32) * scale)
        w.add_tensor(f"{p}.attn_output.weight",
                     rng.standard_normal((hidden, heads * head_dim), dtype=np.float32) * scale)
        if qk_norm:
            w.add_tensor(f"{p}.attn_q_norm.weight", np.ones(head_dim, dtype=np.float32))
            w.add_tensor(f"{p}.attn_k_norm.weight", np.ones(head_dim, dtype=np.float32))
        w.add_tensor(f"{p}.ffn_norm.weight", np.ones(hidden, dtype=np.float32))
        if moe == "none":
            w.add_tensor(f"{p}.ffn_gate.weight",
                         rng.standard_normal((inter, hidden), dtype=np.float32) * scale)
            w.add_tensor(f"{p}.ffn_up.weight",
                         rng.standard_normal((inter, hidden), dtype=np.float32) * scale)
            w.add_tensor(f"{p}.ffn_down.weight",
                         rng.standard_normal((hidden, inter), dtype=np.float32) * scale)
        elif moe == "qwen":
            w.add_tensor(f"{p}.ffn_gate.weight",       # router, llama.cpp naming for qwen MoE
                         rng.standard_normal((experts, hidden), dtype=np.float32) * scale)
            w.add_tensor(f"{p}.ffn_gate_exps.weight",
                         rng.standard_normal((experts, inter, hidden), dtype=np.float32) * scale)
            w.add_tensor(f"{p}.ffn_up_exps.weight",
                         rng.standard_normal((experts, inter, hidden), dtype=np.float32) * scale)
            w.add_tensor(f"{p}.ffn_down_exps.weight",
                         rng.standard_normal((experts, hidden, inter), dtype=np.float32) * scale)
        elif moe == "llama":
            w.add_tensor(f"{p}.ffn_gate_inp.weight",
                         rng.standard_normal((experts, hidden), dtype=np.float32) * scale)
            for e in range(experts):
                w.add_tensor(f"{p}.ffn_gate.{e}.weight",
                             rng.standard_normal((inter, hidden), dtype=np.float32) * scale)
                w.add_tensor(f"{p}.ffn_up.{e}.weight",
                             rng.standard_normal((inter, hidden), dtype=np.float32) * scale)
                w.add_tensor(f"{p}.ffn_down.{e}.weight",
                             rng.standard_normal((hidden, inter), dtype=np.float32) * scale)
        else:
            raise ValueError(f"unknown moe style {moe!r}")
    w.add_tensor("output_norm.weight", np.ones(hidden, dtype=np.float32))
    w.add_tensor("output.weight", rng.standard_normal((vocab, hidden), dtype=np.float32) * scale)

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return path


@pytest.fixture(scope="session")
def llama_model_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _write_transformer_model(tmp_path_factory.mktemp("gguf") / "llama.gguf")


@pytest.fixture(scope="session")
def qwen2_moe_model_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _write_transformer_model(tmp_path_factory.mktemp("gguf") / "qwen2-moe.gguf",
                                    arch="qwen3moe", moe="qwen", experts=4, n_layers=1)


@pytest.fixture(scope="session")
def llama_moe_model_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _write_transformer_model(tmp_path_factory.mktemp("gguf") / "llama-moe.gguf",
                                    arch="llama", moe="llama", experts=3, n_layers=1)


@pytest.fixture(scope="session")
def qwen3_style_model_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Qwen3-like geometry: head_dim decoupled from hidden // heads + Q/K norms."""
    return _write_transformer_model(tmp_path_factory.mktemp("gguf") / "qwen3-style.gguf",
                                    arch="qwen3", n_layers=1, hidden=32, heads=4, kv_heads=2,
                                    head_dim=16, vocab=64, inter=48, qk_norm=True)
