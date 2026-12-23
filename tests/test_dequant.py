"""Parity tests for tensortrace.gguf.dequant against the gguf-py oracle."""

from __future__ import annotations

import numpy as np
import pytest
import gguf.quants as gguf_quants
from gguf.constants import GGMLQuantizationType as Q

from tensortrace.gguf import dequant

ORACLE_FORMATS = [Q.Q4_0, Q.Q8_0, Q.Q4_K, Q.Q5_K, Q.Q6_K, Q.F16, Q.BF16, Q.F32]


def _random_blocks(qtype: Q, n_blocks: int = 8, seed: int = 7) -> np.ndarray:
    """Raw block bytes.

    gguf-py 0.19 can quantize Q4_0/Q8_0 (used for realistic blocks) but not the
    K-quants; for those, arbitrary bytes are still valid blocks and decode
    parity is exactly what we are testing.
    """
    rng = np.random.default_rng(seed)
    if qtype in {Q.Q4_0, Q.Q8_0}:
        bs = dequant.block_size(qtype)
        data = rng.standard_normal(n_blocks * bs).astype(np.float32)
        return gguf_quants.quantize(data, qtype).astype(np.uint8)
    raw = rng.integers(0, 256, size=n_blocks * dequant.type_size(qtype), dtype=np.uint8)
    return _sanitize_k_bytes(raw.reshape(n_blocks, -1), qtype).reshape(-1)


def _sanitize_k_bytes(blocks: np.ndarray, qtype: Q) -> np.ndarray:
    """Force fp16 d/dmin to 1.0 so random bytes don't produce inf/NaN noise."""
    one = np.array([1.0], dtype=np.float16).view(np.uint8)
    blocks[:, 0:2] = one
    if qtype in (Q.Q4_K, Q.Q5_K):
        blocks[:, 2:4] = one
    elif qtype == Q.Q6_K:
        blocks[:, 208:210] = one
    return blocks


@pytest.mark.parametrize("qtype", ORACLE_FORMATS)
def test_parity_with_gguf_oracle(qtype: Q) -> None:
    if qtype in dequant.BLOCKED_TYPES:
        raw = _random_blocks(qtype)
    else:
        rng = np.random.default_rng(7)
        es = dequant.element_size(qtype)
        raw = rng.integers(0, 256, size=256 * es, dtype=np.uint8)

    mine = dequant.dequantize(raw, qtype)
    oracle = np.asarray(gguf_quants.dequantize(raw, qtype), dtype=np.float32)

    assert mine.shape == oracle.shape
    np.testing.assert_array_equal(mine, oracle)


def test_q8_k_manual_layout() -> None:
    """Q8_K has no gguf-py oracle: verify against the ggml layout directly."""
    n_blocks = 4
    rng = np.random.default_rng(11)
    d = np.array([0.5, -1.25, 2.0, 0.0], dtype=np.float32)
    qs = rng.integers(-128, 127, size=(n_blocks, 256), dtype=np.int8)

    blocks = np.zeros((n_blocks, 292), dtype=np.uint8)
    blocks[:, :4] = d.view(np.uint8).reshape(n_blocks, 4)
    blocks[:, 4:260] = qs.view(np.uint8).reshape(n_blocks, 256)
    # bsums (bytes 260:292) are matmul-only and must not affect dequantization.

    mine = dequant.dequantize(blocks.reshape(-1), Q.Q8_K).reshape(n_blocks, 256)
    expected = d[:, None] * qs.astype(np.float32)
    np.testing.assert_array_equal(mine, expected)


def test_block_metadata_table() -> None:
    assert dequant.block_size(Q.Q4_0) == 32
    assert dequant.type_size(Q.Q4_0) == 18
    assert dequant.block_size(Q.Q4_K) == 256
    assert dequant.type_size(Q.Q4_K) == 144
    assert dequant.type_size(Q.Q5_K) == 176
    assert dequant.type_size(Q.Q6_K) == 210
    assert dequant.type_size(Q.Q8_K) == 292
    assert dequant.element_size(Q.F16) == 2
    assert dequant.element_size(Q.BF16) == 2
    assert dequant.element_size(Q.F32) == 4


def test_unsupported_and_malformed_inputs() -> None:
    with pytest.raises(NotImplementedError):
        dequant.dequantize(np.zeros(210, dtype=np.uint8), Q.IQ2_XXS)
    with pytest.raises(ValueError):
        dequant.dequantize(np.zeros(17, dtype=np.uint8), Q.Q4_0)  # not a whole block
    with pytest.raises(ValueError):
        dequant.block_size(Q.F16)  # direct format has no block size


def test_q4_k_known_zero_block() -> None:
    """A block of literal zeros dequantizes to exact zeros."""
    raw = np.zeros(144, dtype=np.uint8)
    assert np.all(dequant.dequantize(raw, Q.Q4_K) == 0.0)
