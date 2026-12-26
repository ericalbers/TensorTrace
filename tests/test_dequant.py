"""Parity tests for tensortrace.gguf.dequant against the gguf-py oracle."""

from __future__ import annotations

import ctypes
import pathlib

import numpy as np
import pytest
import gguf.quants as gguf_quants
from gguf.constants import GGMLQuantizationType as Q

from tensortrace.gguf import dequant

BLOCKED_FORMATS = sorted(dequant.BLOCKED_TYPES)
ORACLE_FORMATS = sorted(dequant.SUPPORTED_TYPES - {Q.Q8_K})  # gguf-py cannot decode Q8_K


def _random_blocks(qtype: Q, n_blocks: int = 64, seed: int = 7) -> np.ndarray:
    """Raw block bytes: any bytes are valid blocks, so random ones test the decoding."""
    rng = np.random.default_rng(seed)
    if qtype in {Q.Q4_0, Q.Q8_0}:  # realistic blocks, where gguf-py can make them
        data = rng.standard_normal(n_blocks * dequant.block_size(qtype)).astype(np.float32)
        return gguf_quants.quantize(data, qtype).astype(np.uint8)
    return rng.integers(0, 256, size=n_blocks * dequant.type_size(qtype), dtype=np.uint8)


@pytest.mark.parametrize("qtype", ORACLE_FORMATS)
def test_parity_with_gguf_oracle(qtype: Q) -> None:
    if qtype in dequant.BLOCKED_TYPES:
        raw = _random_blocks(qtype)
    else:
        rng = np.random.default_rng(7)
        es = dequant.element_size(qtype)
        raw = rng.integers(0, 256, size=256 * es, dtype=np.uint8)

    with np.errstate(all="ignore"):  # some random scales are infinite or not a number
        mine = dequant.dequantize(raw, qtype)
        oracle = np.asarray(gguf_quants.dequantize(raw, qtype), dtype=np.float32)

    assert mine.shape == oracle.shape
    np.testing.assert_array_equal(mine, oracle)


@pytest.fixture(scope="module")
def ggml():
    """ggml's compiled decoders, from the llama.cpp that is installed for the parity checks."""
    pytest.importorskip("llama_cpp")
    ggml = pytest.importorskip("llama_cpp._ggml")
    folder = pathlib.Path(getattr(ggml, "libggml_base_path", ""))
    for pattern in ("*ggml-base*.so", "*ggml-base*.dylib", "ggml-base*.dll"):
        for path in folder.glob(pattern):
            return ctypes.CDLL(str(path))
    pytest.skip("this llama-cpp-python does not expose ggml's decoders")


@pytest.mark.parametrize("qtype", BLOCKED_FORMATS)
def test_matches_llama_cpp_bit_for_bit(qtype: Q, ggml) -> None:
    """Arbitrary bytes are valid blocks, so they reach every table entry, sign and scale."""
    decode = getattr(ggml, "dequantize_row_" + qtype.name.lower().replace("_k", "_K"))
    decode.argtypes, decode.restype = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64], None
    n = 2000
    raw = np.random.default_rng(3).integers(0, 256, (n, dequant.type_size(qtype)), dtype=np.uint8)
    theirs = np.empty(n * dequant.block_size(qtype), dtype=np.float32)
    decode(raw.ctypes.data, theirs.ctypes.data, theirs.size)

    with np.errstate(all="ignore"):  # some random scales are infinite or not a number
        mine = dequant.dequantize(raw.reshape(-1), qtype)

    assert mine.dtype == np.float32
    np.testing.assert_array_equal(mine, theirs)


@pytest.mark.filterwarnings("error")     # the threads keep the caller's settings
@pytest.mark.parametrize("qtype", BLOCKED_FORMATS)
def test_large_reads_decoded_in_pieces_are_the_same(qtype: Q) -> None:
    step = dequant._PIECE // dequant.block_size(qtype)
    raw = _random_blocks(qtype, 2 * step + 3)       # the last piece is a short one
    size = dequant.type_size(qtype)
    with np.errstate(all="ignore"):
        whole = dequant.dequantize(raw, qtype)
        parts = [dequant.dequantize(raw[i:i + step * size], qtype)
                 for i in range(0, raw.size, step * size)]
    np.testing.assert_array_equal(whole, np.concatenate(parts))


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
        dequant.dequantize(np.zeros(210, dtype=np.uint8), Q.TQ1_0)
    with pytest.raises(ValueError):
        dequant.dequantize(np.zeros(17, dtype=np.uint8), Q.Q4_0)  # not a whole block
    with pytest.raises(ValueError):
        dequant.block_size(Q.F16)  # direct format has no block size


def test_q4_k_known_zero_block() -> None:
    """A block of literal zeros dequantizes to exact zeros."""
    raw = np.zeros(144, dtype=np.uint8)
    assert np.all(dequant.dequantize(raw, Q.Q4_K) == 0.0)
