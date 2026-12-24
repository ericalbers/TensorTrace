"""Primitive float32 model operations (phase 4).

Everything here is pure NumPy, operates on float32 arrays, and has no
dependencies on files, tensors, or the stepper. ggml parity notes:

- RMSNorm mean is accumulated in float32 (ggml computes f32 mean + rsqrt);
  ``axis=-1`` gives per-row norms (Qwen3's per-head Q/K RMSNorm).
- RoPE supports both ggml layouts: *interleaved* (adjacent pairs, Llama)
  and *neox* (split-half, Qwen2/Qwen3 family).
- softmax is numerically stabilized (subtract the row max).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

Float32Array = NDArray[np.float32]


def rms_norm(x: Float32Array, weight: Float32Array, eps: float,
             axis: int | None = None) -> Float32Array:
    """ggml RMSNorm: ``x / sqrt(mean(x^2) + eps) * weight``.

    ``axis=None`` averages over the whole array (token norms); ``axis=-1``
    averages per row (Qwen3's per-head Q/K norms, where ``x`` is
    ``(n_heads, head_dim)`` and the weight broadcasts over heads).
    """
    x = np.asarray(x, dtype=np.float32)
    weight = np.asarray(weight, dtype=np.float32)
    if axis is None:
        ms = float(np.mean(x * x, dtype=np.float32))
        return (x / np.sqrt(ms + eps, dtype=np.float32)) * weight
    ms = np.mean(x * x, axis=axis, keepdims=True, dtype=np.float32)
    return (x / np.sqrt(ms + eps, dtype=np.float32)) * weight


def silu(x: NDArray[np.float32]) -> Float32Array:
    """SwiGLU activation: ``x * sigmoid(x)``."""
    x = np.asarray(x, dtype=np.float32)
    # exp overflows float32 above 88.7; there the result is 0 to 36 decimals
    return (x / (1.0 + np.exp(-np.maximum(x, -88.0), dtype=np.float32))).astype(np.float32)


def softmax(x: NDArray[np.float32], axis: int = -1) -> Float32Array:
    """Stabilized float32 softmax."""
    x = np.asarray(x, dtype=np.float32)
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp((x - m).astype(np.float32))
    return (e / np.sum(e, axis=axis, keepdims=True, dtype=np.float32)).astype(np.float32)


def rope_table(theta: float, head_dim: int, n_positions: int) -> tuple[Float32Array, Float32Array]:
    """Precompute RoPE cos/sin tables.

    Returns ``(cos, sin)``, each of shape ``(n_positions, head_dim // 2)``.
    Frequencies are ``theta ** (-2i / head_dim)`` for ``i`` in
    ``[0, head_dim // 2)`` — the ggml/llama.cpp layout (shared by both the
    interleaved and neox pairing styles).
    """
    freqs = 1.0 / (theta ** (np.arange(0, head_dim, 2, dtype=np.float32) / head_dim))
    positions = np.arange(n_positions, dtype=np.float32)
    angles = positions[:, None] * freqs[None, :]  # (n_positions, head_dim // 2)
    return np.cos(angles).astype(np.float32), np.sin(angles).astype(np.float32)


def rope_apply(
    x: NDArray[np.float32], position: int, cos: Float32Array, sin: Float32Array,
    style: str = "interleaved",
) -> Float32Array:
    """Rotate the last axis of ``x`` with precomputed RoPE tables.

    ``x`` must have an even-sized last dimension of ``2 * cos.shape[-1]``.
    ``style`` selects the pairing layout: ``"interleaved"`` rotates adjacent
    element pairs (Llama), ``"neox"`` rotates the split halves (Qwen2/Qwen3).
    """
    x = np.asarray(x, dtype=np.float32)
    half = cos.shape[-1]
    if x.shape[-1] != 2 * half:
        raise ValueError(f"rope expects last dim {2 * half}, got {x.shape[-1]}")
    c = cos[position]
    s = sin[position]
    out = x.copy()
    if style == "neox":
        x0 = x[..., :half]
        x1 = x[..., half:]
        out[..., :half] = x0 * c - x1 * s
        out[..., half:] = x0 * s + x1 * c
        return out
    out[..., 0::2] = x[..., 0::2] * c - x[..., 1::2] * s
    out[..., 1::2] = x[..., 0::2] * s + x[..., 1::2] * c
    return out


def attention_scores(
    queries: Float32Array, keys: Float32Array, head_dim: int
) -> Float32Array:
    """Scaled dot-product attention scores.

    ``queries``: ``(n_heads, head_dim)``; ``keys``: ``(n_heads, n_pos, head_dim)``
    — i.e. GQA head repetition must already be applied by the caller via
    :func:`repeat_kv`. Returns ``(n_heads, n_pos)``.
    """
    scale = 1.0 / np.sqrt(head_dim, dtype=np.float32)
    scores = np.einsum("hd,hpd->hp", queries, keys)
    return (scores * scale).astype(np.float32)


def repeat_kv(x: NDArray[np.float32], n_repeat: int) -> NDArray[np.float32]:
    """Repeat ``(n_kv_heads, ...)`` to ``(n_kv_heads * n_repeat, ...)`` head-major."""
    if n_repeat == 1:
        return np.asarray(x)
    return np.repeat(np.asarray(x), n_repeat, axis=0)
