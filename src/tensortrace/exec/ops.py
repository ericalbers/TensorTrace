"""Primitive float32 model operations (phase 4).

Everything here is pure NumPy, operates on float32 arrays, and has no
dependencies on files, tensors, or the stepper. ggml parity notes:

- RMSNorm mean is accumulated in float32 (ggml computes f32 mean + rsqrt).
- RoPE uses ggml's default *interleaved* layout (pairs of adjacent elements),
  which is what llama.cpp uses for Llama and Qwen2-family models.
- softmax is numerically stabilized (subtract the row max).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

Float32Array = NDArray[np.float32]


def rms_norm(x: Float32Array, weight: Float32Array, eps: float) -> Float32Array:
    """ggml RMSNorm: ``x / sqrt(mean(x^2) + eps) * weight``."""
    x = np.asarray(x, dtype=np.float32)
    weight = np.asarray(weight, dtype=np.float32)
    ms = float(np.mean(x * x, dtype=np.float32))
    return (x / np.sqrt(ms + eps, dtype=np.float32)) * weight


def silu(x: NDArray[np.float32]) -> Float32Array:
    """SwiGLU activation: ``x * sigmoid(x)``."""
    x = np.asarray(x, dtype=np.float32)
    return (x / (1.0 + np.exp(-x, dtype=np.float32))).astype(np.float32)


def softmax(x: NDArray[np.float32], axis: int = -1) -> Float32Array:
    """Stabilized float32 softmax."""
    x = np.asarray(x, dtype=np.float32)
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp((x - m).astype(np.float32))
    return (e / np.sum(e, axis=axis, keepdims=True, dtype=np.float32)).astype(np.float32)


def rope_table(theta: float, head_dim: int, n_positions: int) -> tuple[Float32Array, Float32Array]:
    """Precompute interleaved RoPE cos/sin tables.

    Returns ``(cos, sin)``, each of shape ``(n_positions, head_dim // 2)``.
    Frequencies are ``theta ** (-2i / head_dim)`` for ``i`` in
    ``[0, head_dim // 2)`` — the ggml/llama.cpp default layout.
    """
    freqs = 1.0 / (theta ** (np.arange(0, head_dim, 2, dtype=np.float32) / head_dim))
    positions = np.arange(n_positions, dtype=np.float32)
    angles = positions[:, None] * freqs[None, :]  # (n_positions, head_dim // 2)
    return np.cos(angles).astype(np.float32), np.sin(angles).astype(np.float32)


def rope_apply(
    x: NDArray[np.float32], position: int, cos: Float32Array, sin: Float32Array
) -> Float32Array:
    """Rotate the last axis of ``x`` with precomputed interleaved RoPE tables.

    ``x`` must have an even-sized last dimension of ``2 * cos.shape[-1]``.
    """
    x = np.asarray(x, dtype=np.float32)
    half = cos.shape[-1]
    if x.shape[-1] != 2 * half:
        raise ValueError(f"rope expects last dim {2 * half}, got {x.shape[-1]}")
    c = cos[position]
    s = sin[position]
    out = x.copy()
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
