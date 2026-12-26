"""Block-aware dequantizers for GGUF / ggml quantization formats.

Every decoder is pure NumPy and operates on raw ``uint8`` buffers so the
caller controls exactly which bytes are touched: TensorTrace dequantizes only
the blocks needed for the current step (see :mod:`tensortrace.gguf.tensors`).

The arithmetic mirrors ggml's reference decoders as implemented by gguf-py's
``gguf.quants``; the parity test suite compares this module against
``gguf.quants.dequantize`` block by block.

Supported formats:

========= ============= =============
Format     Block (vals)  Bytes / block
========= ============= =============
Q4_0       32            18
Q4_1       32            20
Q5_0       32            22
Q5_1       32            24
Q8_0       32            34
IQ4_NL     32            18
IQ1_S      256           50
IQ1_M      256           56
IQ2_XXS    256           66
IQ2_XS     256           74
IQ2_S      256           82
IQ3_XXS    256           98
IQ3_S      256           110
IQ4_XS     256           136
Q2_K       256           84
Q3_K       256           110
Q4_K       256           144
Q5_K       256           176
Q6_K       256           210
Q8_K       256           292
F16 / F32 / BF16 -- element-wise --
========= ============= =============

Note: gguf-py has no Q8_K decoder, so Q8_K is implemented here directly from
ggml's layout (f32 ``d``, int8 ``qs``, int16 ``bsums`` used only for matmul).

The IQ1 to IQ3 formats store numbers of rows in a fixed table ("grid") of
4 or 8 values each, plus signs. The tables are ggml's, taken from gguf-py.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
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
BLOCKED_TYPES: frozenset[Q] = frozenset({
    Q.Q4_0, Q.Q4_1, Q.Q5_0, Q.Q5_1, Q.Q8_0,
    Q.Q2_K, Q.Q3_K, Q.Q4_K, Q.Q5_K, Q.Q6_K, Q.Q8_K,
    Q.IQ1_S, Q.IQ1_M, Q.IQ2_XXS, Q.IQ2_XS, Q.IQ2_S, Q.IQ3_XXS, Q.IQ3_S, Q.IQ4_NL, Q.IQ4_XS,
})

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
    step = _PIECE // bs
    if len(blocks) < 2 * step:
        return np.ascontiguousarray(decoder(blocks).reshape(-1))
    out = np.empty((len(blocks), bs), dtype=np.float32)

    warnings = np.geterr()      # threads do not take over the caller's settings

    def decode(start: int) -> None:
        with np.errstate(**warnings):
            out[start:start + step] = decoder(blocks[start:start + step])

    list(_workers().map(decode, range(0, len(blocks), step)))
    return out.reshape(-1)


#: Values decoded at a time. Blocks do not depend on each other, so the pieces of
#: a large read go to several cores; small enough that a piece stays in their caches.
_PIECE = 1 << 17


@lru_cache(maxsize=None)
def _workers() -> ThreadPoolExecutor:
    """The threads that decode. More than four gain nothing: Python lets only one
    run between numpy's own loops."""
    return ThreadPoolExecutor(min(4, os.cpu_count() or 1), thread_name_prefix="decode")


if hasattr(os, "register_at_fork"):     # a forked process has none of the threads
    os.register_at_fork(after_in_child=_workers.cache_clear)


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


def _unpack(packed: UInt8Array, bits: int, group: int) -> UInt8Array:
    """Unpack ``bits``-wide fields that ggml interleaves over ``group`` bytes.

    The lowest bits of ``group`` consecutive bytes come first, then the next
    bits of the same bytes, and so on. ``group=1`` is plain low-bits-first.
    """
    n = packed.shape[0]
    shifts = np.arange(0, 8, bits, dtype=np.uint8).reshape((1, 1, -1, 1))
    fields = packed.reshape((n, -1, 1, group)) >> shifts
    return (fields & np.uint8((1 << bits) - 1)).reshape((n, -1))


def _dequantize_q4_1(blocks: UInt8Array) -> Float32Array:
    d = _fp16_column(blocks, slice(0, 2))
    m = _fp16_column(blocks, slice(2, 4))
    return d * _unpack(blocks[:, 4:], 4, 16).astype(np.float32) + m


def _five_bits(high: UInt8Array, low: UInt8Array) -> UInt8Array:
    return _unpack(low, 4, 16) | (_unpack(high, 1, 1) << np.uint8(4))


def _dequantize_q5_0(blocks: UInt8Array) -> Float32Array:
    d = _fp16_column(blocks, slice(0, 2))
    q = _five_bits(blocks[:, 2:6], blocks[:, 6:]).astype(np.int8) - np.int8(16)
    return d * q.astype(np.float32)


def _dequantize_q5_1(blocks: UInt8Array) -> Float32Array:
    d = _fp16_column(blocks, slice(0, 2))
    m = _fp16_column(blocks, slice(2, 4))
    return d * _five_bits(blocks[:, 4:8], blocks[:, 8:]).astype(np.float32) + m


def _dequantize_q2_k(blocks: UInt8Array) -> Float32Array:
    # scales[16] (low 4 bits scale, high 4 bits min), qs[64], d, dmin
    n = blocks.shape[0]
    scales = blocks[:, :16]
    d = _fp16_column(blocks, slice(80, 82)) * (scales & np.uint8(0x0F)).astype(np.float32)
    dm = _fp16_column(blocks, slice(82, 84)) * (scales >> np.uint8(4)).astype(np.float32)
    q = _unpack(blocks[:, 16:80], 2, 32).reshape((n, 16, 16)).astype(np.float32)
    return (d[..., None] * q - dm[..., None]).reshape((n, QK_K))


def _dequantize_q3_k(blocks: UInt8Array) -> Float32Array:
    # hmask[32], qs[64], scales[12] (6 bits each: 8 bytes of low 4, 4 of high 2), d
    n = blocks.shape[0]
    scales = _unpack(blocks[:, 96:104], 4, 8) | (_unpack(blocks[:, 104:108], 2, 4) << np.uint8(4))
    scales = (scales.astype(np.int8) - np.int8(32)).astype(np.float32)
    d = _fp16_column(blocks, slice(108, 110)) * scales
    low = _unpack(blocks[:, 32:96], 2, 32).astype(np.int8)
    high = _unpack(blocks[:, :32], 1, 32).astype(np.int8)
    q = low - np.int8(4) * (np.int8(1) - high)  # a clear high bit means "minus 4"
    return (d[..., None] * q.reshape((n, 16, 16)).astype(np.float32)).reshape((n, QK_K))


@lru_cache(maxsize=None)
def _grid(qtype: Q) -> Float32Array:
    """ggml's lookup table for an IQ format: (entries, values per entry)."""
    from gguf import quants

    table = getattr(quants, qtype.name)
    table.init_grid()
    grid = np.array(table.grid, dtype=np.float32).reshape(table.grid_shape)
    grid.flags.writeable = False
    return grid


@lru_cache(maxsize=None)
def _sign_table() -> Float32Array:
    """(256, 8): the signs that the bits of a byte stand for, lowest bit first."""
    bits = np.arange(256)[:, None] >> np.arange(8) & 1
    signs = np.where(bits == 0, np.float32(1), np.float32(-1))
    signs.flags.writeable = False
    return signs


@lru_cache(maxsize=None)
def _sign_table7() -> Float32Array:
    """(128, 8): eight signs from seven stored bits; the eighth makes the minuses even."""
    signs = _sign_table()[:128].copy()
    signs[:, 7] = signs[:, :7].prod(axis=1)
    signs.flags.writeable = False
    return signs


def _signs_packed(words: np.ndarray) -> Float32Array:
    """The 4 x 8 signs in the low 28 bits of each uint32: (..., 4, 8)."""
    shifts = np.array([0, 7, 14, 21], dtype=np.uint32)
    return _sign_table7()[words[..., None] >> shifts & np.uint32(0x7F)]


def _dequantize_iq2_xxs(blocks: UInt8Array) -> Float32Array:
    # d, then 8 groups of: four grid numbers, uint32 of 4 x 7 sign bits + 4 scale bits
    n = blocks.shape[0]
    groups = np.ascontiguousarray(blocks[:, 2:]).reshape((n, 8, 8))
    words = np.ascontiguousarray(groups[..., 4:]).view(np.uint32).reshape((n, 8))
    scale = (np.float32(0.5) + (words >> 28).astype(np.float32)) * np.float32(0.25)
    d = (_fp16_column(blocks, slice(0, 2)) * scale)[..., None, None]
    values = _grid(Q.IQ2_XXS)[groups[..., :4]] * _signs_packed(words)
    return (d * values).reshape((n, QK_K))


def _nibble_scales(blocks: UInt8Array, scales: UInt8Array) -> Float32Array:
    """The (n, 16, 1, 1) scales of IQ2_XS and IQ2_S."""
    scale = (np.float32(0.5) + _unpack(scales, 4, 1).astype(np.float32)) * np.float32(0.25)
    return (_fp16_column(blocks, slice(0, 2)) * scale)[..., None, None]


def _dequantize_iq2_xs(blocks: UInt8Array) -> Float32Array:
    # d, 32 x uint16 (9 bits grid number, 7 sign bits), scales[8]
    n = blocks.shape[0]
    qs = np.ascontiguousarray(blocks[:, 2:66]).view(np.uint16)
    values = _grid(Q.IQ2_XS)[qs & np.uint16(511)] * _sign_table7()[qs >> np.uint16(9)]
    return (_nibble_scales(blocks, blocks[:, 66:]) * values.reshape((n, 16, 2, 8))).reshape((n, QK_K))


def _dequantize_iq2_s(blocks: UInt8Array) -> Float32Array:
    # d, qs[32], signs[32], qh[8] (2 more bits per grid number), scales[8]
    n = blocks.shape[0]
    qs = blocks[:, 2:34] | _unpack(blocks[:, 66:74], 2, 1).astype(np.uint16) << 8
    values = _grid(Q.IQ2_S)[qs] * _sign_table()[blocks[:, 34:66]]
    return (_nibble_scales(blocks, blocks[:, 74:]) * values.reshape((n, 16, 2, 8))).reshape((n, QK_K))


def _dequantize_iq3_xxs(blocks: UInt8Array) -> Float32Array:
    # d, qs[64], 8 x uint32 of 4 x 7 sign bits + 4 scale bits
    n = blocks.shape[0]
    words = np.ascontiguousarray(blocks[:, 66:]).view(np.uint32)
    scale = (np.float32(0.5) + (words >> 28).astype(np.float32)) * np.float32(0.5)
    d = (_fp16_column(blocks, slice(0, 2)) * scale)[..., None, None]
    values = _grid(Q.IQ3_XXS)[blocks[:, 2:66]].reshape((n, 8, 4, 8))
    return (d * (values * _signs_packed(words))).reshape((n, QK_K))


def _dequantize_iq3_s(blocks: UInt8Array) -> Float32Array:
    # d, qs[64], qh[8] (1 more bit per grid number), signs[32], scales[4]
    n = blocks.shape[0]
    qs = blocks[:, 2:66] | _unpack(blocks[:, 66:74], 1, 1).astype(np.uint16) << 8
    scale = (1 + 2 * _unpack(blocks[:, 106:], 4, 1)).astype(np.float32)
    d = (_fp16_column(blocks, slice(0, 2)) * scale)[..., None]
    values = _grid(Q.IQ3_S)[qs].reshape((n, 32, 8)) * _sign_table()[blocks[:, 74:106]]
    return (d * values.reshape((n, 8, 32))).reshape((n, QK_K))


def _dequantize_iq1_s(blocks: UInt8Array) -> Float32Array:
    # d, qs[32], 8 x uint16: 4 x 3 more grid bits, 3 scale bits, 1 shift bit
    n = blocks.shape[0]
    qh = np.ascontiguousarray(blocks[:, 34:]).view(np.uint16)
    high = (qh[..., None] >> np.array([0, 3, 6, 9], dtype=np.uint16) & np.uint16(7)).reshape((n, 32))
    scale = (2 * (qh >> 12 & 7) + 1).astype(np.float32)
    d = (_fp16_column(blocks, slice(0, 2)) * scale)[..., None]
    shift = np.where(qh >> 15 == 0, np.float32(0.125), np.float32(-0.125))[..., None]
    values = _grid(Q.IQ1_S)[blocks[:, 2:34] | high << 8].reshape((n, 8, 32))
    return (d * (values + shift)).reshape((n, QK_K))


def _dequantize_iq1_m(blocks: UInt8Array) -> Float32Array:
    # qs[32], qh[16] (3 grid bits + 1 shift bit each), 4 x uint16 of 4 x 3 scale
    # bits whose top 4 bits together hold the fp16 d
    n = blocks.shape[0]
    words = np.ascontiguousarray(blocks[:, 48:]).view(np.uint16)
    d16 = np.bitwise_or.reduce(words >> 12 << np.array([0, 4, 8, 12], dtype=np.uint16), axis=1)
    d = d16.astype(np.uint16).view(np.float16).astype(np.float32).reshape((n, 1))
    scale = words[..., None] >> np.array([0, 3, 6, 9], dtype=np.uint16) & np.uint16(7)
    d = (d * (2 * scale + 1).reshape((n, 16)).astype(np.float32))[..., None, None]
    high = _unpack(blocks[:, 32:48], 4, 1)
    shift = np.where(high & 8 == 0, np.float32(0.125), np.float32(-0.125))[..., None]
    values = _grid(Q.IQ1_M)[blocks[:, :32] | (high & 7).astype(np.uint16) << 8]
    return (d * (values + shift).reshape((n, 16, 2, 8))).reshape((n, QK_K))


#: The 16 levels, unevenly spaced, that IQ4 formats choose from.
_IQ4_LEVELS = np.array([-127, -104, -83, -65, -49, -35, -22, -10,
                        1, 13, 25, 38, 53, 69, 89, 113], dtype=np.float32)


def _dequantize_iq4_nl(blocks: UInt8Array) -> Float32Array:
    return _fp16_column(blocks, slice(0, 2)) * _IQ4_LEVELS[_unpack(blocks[:, 2:], 4, 16)]


def _dequantize_iq4_xs(blocks: UInt8Array) -> Float32Array:
    # d, uint16 of 8 x 2 high scale bits, 4 bytes of 8 x 4 low scale bits, qs[128]
    n = blocks.shape[0]
    scales = _unpack(blocks[:, 4:8], 4, 1) | (_unpack(blocks[:, 2:4], 2, 1) << np.uint8(4))
    scales = (scales.astype(np.int8) - np.int8(32)).astype(np.float32)
    d = (_fp16_column(blocks, slice(0, 2)) * scales)[..., None]
    return (d * _IQ4_LEVELS[_unpack(blocks[:, 8:], 4, 16)].reshape((n, 8, 32))).reshape((n, QK_K))


_BLOCK_DECODERS: Mapping[Q, object] = {
    Q.Q4_1: _dequantize_q4_1,
    Q.Q5_0: _dequantize_q5_0,
    Q.Q5_1: _dequantize_q5_1,
    Q.Q2_K: _dequantize_q2_k,
    Q.Q3_K: _dequantize_q3_k,
    Q.IQ1_S: _dequantize_iq1_s,
    Q.IQ1_M: _dequantize_iq1_m,
    Q.IQ2_XXS: _dequantize_iq2_xxs,
    Q.IQ2_XS: _dequantize_iq2_xs,
    Q.IQ2_S: _dequantize_iq2_s,
    Q.IQ3_XXS: _dequantize_iq3_xxs,
    Q.IQ3_S: _dequantize_iq3_s,
    Q.IQ4_NL: _dequantize_iq4_nl,
    Q.IQ4_XS: _dequantize_iq4_xs,
    Q.Q4_0: _dequantize_q4_0,
    Q.Q8_0: _dequantize_q8_0,
    Q.Q4_K: _dequantize_q4_k,
    Q.Q5_K: _dequantize_q5_k,
    Q.Q6_K: _dequantize_q6_k,
    Q.Q8_K: _dequantize_q8_k,
}
