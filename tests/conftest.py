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
