"""Block-aware dequantizers for GGUF / ggml quantization formats.

Every decoder is pure NumPy and operates on raw ``uint8`` buffers so the
caller controls exactly which bytes are touched: TensorTrace dequantizes only
the blocks needed for the current step (see :mod:`tensortrace.gguf.tensors`).

The arithmetic mirrors ggml's reference decoders as implemented by gguf-py's
``gguf.quants``; the parity test suite compares this module against
``gguf.quants.dequantize`` block by block.

Supported formats (per the spec's README section 2.1 table):

========= ============= =============
Format     Block (vals)  Bytes / block
========= ============= =============
Q4_0       32            18
Q8_0       32            34
Q4_K       256           144
Q5_K       256           176
Q6_K       256           210
Q8_K       256           292
F16 / F32 / BF16 -- element-wise --
========= ============= =============

Note: gguf-py has no Q8_K decoder, so Q8_K is implemented here directly from
ggml's layout (f32 ``d``, int8 ``qs``, int16 ``bsums`` used only for matmul).
"""

from __future__ import annotations

from typing import Mapping

import numpy as np
from numpy.typing import NDArray

from gguf.constants import GGMLQuantizationType as Q
from gguf.constants import GGML_QUANT_SIZES, QK_K

Float32Array = NDArray[np.float32]
UInt8Array = NDArray[np.uint8]

# Element-wise (non-block) formats.
DIRECT_TYPES: frozenset[Q] = frozenset({Q.F16, Q.F32, Q.BF16})

# Block-quantized formats we can decode.
BLOCKED_TYPES: frozenset[Q] = frozenset({Q.Q4_0, Q.Q8_0, Q.Q4_K, Q.Q5_K, Q.Q6_K, Q.Q8_K})

SUPPORTED_TYPES: frozenset[Q] = DIRECT_TYPES | BLOCKED_TYPES


def block_size(qtype: Q) -> int:
    """Number of values per block for a block-quantized type."""
    qtype = Q(qtype)
    if qtype not in BLOCKED_TYPES:
        raise ValueError(f"{qtype.name} is not a block-quantized format")
    return int(GGML_QUANT_SIZES[qtype][0])


def type_size(qtype: Q) -> int:
    """Stored bytes per block (or per element for direct formats)."""
    return int(GGML_QUANT_SIZES[qtype][1])


def element_size(qtype: Q) -> int:
    """Stored bytes per value for direct (non-block) formats."""
    qtype = Q(qtype)
    if qtype not in DIRECT_TYPES:
        raise ValueError(f"{qtype.name} is not an element-wise format")
    return int(GGML_QUANT_SIZES[qtype][1])


def dequantize(data: UInt8Array, qtype: Q) -> Float32Array:
    """Decode a raw byte buffer to float32.

    For block formats, ``data`` must hold a whole number of blocks. For
    direct formats it may hold any number of elements. The returned array is
    always C-contiguous float32.
    """
    qtype = Q(qtype)
    if qtype == Q.F32:
        out = data.view(np.float32)
        out.flags.writeable = False
        return out
    if qtype == Q.F16:
        return data.view(np.float16).astype(np.float32)
    if qtype == Q.BF16:
        return _dequantize_bf16(data)
    if qtype not in BLOCKED_TYPES:
        raise NotImplementedError(f"dequantization for {qtype.name} is not implemented")

    bs, ts = GGML_QUANT_SIZES[qtype]
    if data.size % ts != 0:
        raise ValueError(f"{qtype.name} buffer size {data.size} is not a multiple of {ts}")
    if not data.flags.c_contiguous:
        data = np.ascontiguousarray(data)
    blocks = data.reshape((-1, ts))
    decoder = _BLOCK_DECODERS[qtype]
    return np.ascontiguousarray(decoder(blocks).reshape(-1))


def _fp16_column(blocks: UInt8Array, col: slice) -> Float32Array:
    """Decode an fp16 column of a block array to float32 (n_blocks, 1)."""
    n = blocks.shape[0]
    return blocks[:, col].reshape(-1).view(np.float16).astype(np.float32).reshape(n, 1)


def _dequantize_bf16(data: UInt8Array) -> Float32Array:
    # Same trick as gguf.quants.BF16: bf16 bits are the top 16 bits of fp32.
    bf = data.reshape(-1).view(np.int16)
    return np.ascontiguousarray((bf.astype(np.int32) << 16).view(np.float32))


def _dequantize_q4_0(blocks: UInt8Array) -> Float32Array:
    n = blocks.shape[0]
    d = _fp16_column(blocks, slice(0, 2))
    qs = blocks[:, 2:]
    qs = qs.reshape((n, -1, 1, 16)) >> np.array([0, 4], dtype=np.uint8).reshape((1, 1, 2, 1))
    qs = (qs & np.uint8(0x0F)).reshape((n, 32)).astype(np.int8) - np.int8(8)
    return d * qs.astype(np.float32)


def _dequantize_q8_0(blocks: UInt8Array) -> Float32Array:
    n = blocks.shape[0]
    d = _fp16_column(blocks, slice(0, 2))
    qs = blocks[:, 2:].view(np.int8).astype(np.float32)
    return qs * d


def _get_scale_min_k4(scales: UInt8Array) -> tuple[Float32Array, Float32Array]:
    """Unpack the 12-byte Q4_K / Q5_K scale field into (scales, mins)."""
    n = scales.shape[0]
    # Layout (each letter is 2 bits; A-H scales, a-h mins):
    #   0 EEAAAAAA  1 FFBBBBBB  2 GGCCCCCC  3 HHDDDDDD
    #   4 eeaaaaaa  5 ffbbbbbb  6 ggcccccc  7 hhdddddd
    #   8 eeeeEEEE  9 ffffFFFF 10 ggggGGGG 11 hhhhHHHH
    scales = scales.reshape((n, 3, 4))
    d, m, m_d = np.split(scales, 3, axis=-2)
    sc = np.concatenate([d & 0x3F, (m_d & 0x0F) | ((d >> 2) & 0x30)], axis=-1)
    mn = np.concatenate([m & 0x3F, (m_d >> 4) | ((m >> 2) & 0x30)], axis=-1)
    return sc.reshape((n, 8)), mn.reshape((n, 8))


def _dequantize_q4_k(blocks: UInt8Array) -> Float32Array:
    n = blocks.shape[0]
    d = _fp16_column(blocks, slice(0, 2))
    dmin = _fp16_column(blocks, slice(2, 4))
    scales, qs = np.hsplit(blocks[:, 4:], [12])

    sc, m = _get_scale_min_k4(scales)
    d = (d * sc.astype(np.float32)).reshape((n, -1, 1))
    dm = (dmin * m.astype(np.float32)).reshape((n, -1, 1))

    qs = qs.reshape((n, -1, 1, 32)) >> np.array([0, 4], dtype=np.uint8).reshape((1, 1, 2, 1))
    qs = (qs & np.uint8(0x0F)).reshape((n, -1, 32)).astype(np.float32)
    return (d * qs - dm).reshape((n, QK_K))


def _dequantize_q5_k(blocks: UInt8Array) -> Float32Array:
    n = blocks.shape[0]
    d = _fp16_column(blocks, slice(0, 2))
    dmin = _fp16_column(blocks, slice(2, 4))
    scales, rest = np.hsplit(blocks[:, 4:], [12])
    qh, qs = np.hsplit(rest, [QK_K // 8])

    sc, m = _get_scale_min_k4(scales)
    d = (d * sc.astype(np.float32)).reshape((n, -1, 1))
    dm = (dmin * m.astype(np.float32)).reshape((n, -1, 1))

    ql = qs.reshape((n, -1, 1, 32)) >> np.array([0, 4], dtype=np.uint8).reshape((1, 1, 2, 1))
    qh = qh.reshape((n, -1, 1, 32)) >> np.array(range(8), dtype=np.uint8).reshape((1, 1, 8, 1))
    ql = (ql & np.uint8(0x0F)).reshape((n, -1, 32))
    qh = (qh & np.uint8(0x01)).reshape((n, -1, 32))
    q = (ql | (qh << np.uint8(4))).astype(np.float32)
    return (d * q - dm).reshape((n, QK_K))


def _dequantize_q6_k(blocks: UInt8Array) -> Float32Array:
    n = blocks.shape[0]
    ql, rest = np.hsplit(blocks, [QK_K // 2])
    qh, rest = np.hsplit(rest, [QK_K // 4])
    scales, d_raw = np.hsplit(rest, [QK_K // 16])

    scales = scales.view(np.int8).astype(np.float32)
    d = _fp16_column(d_raw, slice(None))
    d = (d * scales).reshape((n, QK_K // 16, 1))

    ql = ql.reshape((n, -1, 1, 64)) >> np.array([0, 4], dtype=np.uint8).reshape((1, 1, 2, 1))
    ql = (ql & np.uint8(0x0F)).reshape((n, -1, 32))
    qh = qh.reshape((n, -1, 1, 32)) >> np.array([0, 2, 4, 6], dtype=np.uint8).reshape((1, 1, 4, 1))
    qh = (qh & np.uint8(0x03)).reshape((n, -1, 32))
    q = (ql | (qh << np.uint8(4))).astype(np.int8) - np.int8(32)
    q = q.reshape((n, QK_K // 16, -1)).astype(np.float32)
    return (d * q).reshape((n, QK_K))


def _dequantize_q8_k(blocks: UInt8Array) -> Float32Array:
    # block_q8_K: float d; int8 qs[256]; int16 bsums[16] (matmul-only, ignored here)
    n = blocks.shape[0]
    d = blocks[:, :4].reshape(-1).view(np.float32).reshape(n, 1)
    qs = blocks[:, 4 : 4 + QK_K].view(np.int8).astype(np.float32)
    return qs * d


_BLOCK_DECODERS: Mapping[Q, object] = {
    Q.Q4_0: _dequantize_q4_0,
    Q.Q8_0: _dequantize_q8_0,
    Q.Q4_K: _dequantize_q4_k,
    Q.Q5_K: _dequantize_q5_k,
    Q.Q6_K: _dequantize_q6_k,
    Q.Q8_K: _dequantize_q8_k,
}
