"""Primitive float32 model operations (phase 4).

Everything here is pure NumPy, operates on float32 arrays, and has no
dependencies on files, tensors, or the stepper. ggml parity notes:

- RMSNorm mean is accumulated in float32 (ggml computes f32 mean + rsqrt);
  ``axis=-1`` gives per-row norms (Qwen3's per-head Q/K RMSNorm).
- RoPE supports both ggml layouts: *interleaved* (adjacent pairs, Llama)
  and *neox* (split-half, Qwen2/Qwen3 family).
- GELU is the tanh approximation, as in ggml (Gemma).
- softmax is numerically stabilized (subtract the row max).
"""

from __future__ import annotations

import math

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


def sigmoid(x: NDArray[np.float32]) -> Float32Array:
    return (1.0 / (1.0 + np.exp(-np.clip(x, -80.0, 80.0)))).astype(np.float32)


def silu(x: NDArray[np.float32]) -> Float32Array:
    """SwiGLU activation: ``x * sigmoid(x)``."""
    x = np.asarray(x, dtype=np.float32)
    # exp overflows float32 above 88.7; there the result is 0 to 36 decimals
    return (x / (1.0 + np.exp(-np.maximum(x, -88.0), dtype=np.float32))).astype(np.float32)


def gelu(x: NDArray[np.float32]) -> Float32Array:
    """The tanh approximation of GELU."""
    x = np.asarray(x, dtype=np.float32)
    inner = np.float32(np.sqrt(2.0 / np.pi)) * x * (1.0 + np.float32(0.044715971) * x * x)
    return (0.5 * x * (1.0 + np.tanh(inner))).astype(np.float32)


ACTIVATIONS = {"silu": silu, "gelu": gelu}


def neurons(activation: str, up: Float32Array, gate: Float32Array | None = None) -> Float32Array:
    """A feed-forward layer's neurons, with or without a gate."""
    if gate is None:
        return ACTIVATIONS[activation](up)
    return ACTIVATIONS[activation](gate) * up


def activation_slope(name: str, x: float) -> tuple[float, float]:
    """An activation at one point, and its slope there."""
    x = float(np.clip(x, -80.0, 80.0)) if x < 0 else float(x)
    if name == "silu":
        gate = 1.0 / (1.0 + np.exp(-min(x, 80.0)))
        return x * gate, gate * (1.0 + x * (1.0 - gate))
    c, k = np.sqrt(2.0 / np.pi), 0.044715971
    t = np.tanh(c * x * (1.0 + k * x * x))
    return 0.5 * x * (1.0 + t), 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * c * (1.0 + 3 * k * x * x)


def soft_cap(x: Float32Array, cap: float) -> Float32Array:
    """Squeeze scores smoothly into ``-cap .. cap``; 0 leaves them alone."""
    return np.tanh(x / np.float32(cap)) * np.float32(cap) if cap else x


def rms_gain(x: NDArray[np.float32], eps: float) -> Float32Array:
    """What an RMS norm multiplies ``x`` by, before its weights: (..., 1)."""
    ms = np.mean(np.asarray(x, dtype=np.float32) ** 2, axis=-1, keepdims=True, dtype=np.float32)
    return 1.0 / np.sqrt(ms + np.float32(eps), dtype=np.float32)


def as_added(read, norm: str | None, vector: Float32Array) -> Float32Array:
    """Bring channel weights of a layer's output into the stream's terms.

    Gemma 2 and 3 normalize what attention and the feed-forward part produce
    before adding it. With the norm's gain held at its recorded value that is
    one factor per channel: these weights, times the gain. A direction in the
    stream is brought into the output's terms by the same factors.
    """
    return vector if norm is None else vector * read(norm)


def head_norm(x: Float32Array, weight: Float32Array, eps: float) -> Float32Array:
    """RMS-normalize queries or keys ``(..., heads, head_dim)``.

    Each head by itself, or all of a token's together where ``weight`` has an
    entry for each of their values.
    """
    if weight.size == x.shape[-1]:
        return rms_norm(x, weight, eps, axis=-1)
    flat = x.reshape(*x.shape[:-2], -1)
    return rms_norm(flat, weight, eps, axis=-1).reshape(x.shape)


def softmax(x: NDArray[np.float32], axis: int = -1) -> Float32Array:
    """Stabilized float32 softmax."""
    x = np.asarray(x, dtype=np.float32)
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp((x - m).astype(np.float32))
    return (e / np.sum(e, axis=axis, keepdims=True, dtype=np.float32)).astype(np.float32)


def rope_table(theta: float, head_dim: int, n_positions: int, stretch: float = 1.0,
               factors: Float32Array | None = None, yarn: tuple[int, float, float] | None = None,
               size: float = 1.0) -> tuple[Float32Array, Float32Array]:
    """Precompute RoPE cos/sin tables.

    Returns ``(cos, sin)``, each of shape ``(n_positions, head_dim // 2)``.
    Frequencies are ``theta ** (-2i / head_dim)`` for ``i`` in
    ``[0, head_dim // 2)`` — the ggml/llama.cpp layout (shared by both the
    interleaved and neox pairing styles). ``stretch`` divides the positions
    (linear context scaling), ``factors`` each frequency (Llama 3.1 and later).
    With ``yarn`` (the original context, and the most and fewest turns in it), only
    slow rotations are stretched. ``size`` makes what is rotated longer.
    """
    freqs = 1.0 / (theta ** (np.arange(0, head_dim, 2, dtype=np.float32) / head_dim))
    if factors is not None:
        freqs = freqs / np.asarray(factors, dtype=np.float32)
    if yarn is not None:
        original, fast, slow = yarn

        def pair(turns: float) -> float:        # the one that turns this often
            return (head_dim * math.log(original / (turns * 2 * math.pi)) / (2 * math.log(theta)))
        low, high = max(0, math.floor(pair(fast))), min(head_dim - 1, math.ceil(pair(slow)))
        kept = 1 - np.clip((np.arange(len(freqs)) - low) / max(0.001, high - low), 0, 1)
        freqs, stretch = (freqs * (kept + (1 - kept) / stretch)).astype(np.float32), 1.0
    positions = np.arange(n_positions, dtype=np.float32) / np.float32(stretch)
    angles = positions[:, None] * freqs[None, :]  # (n_positions, head_dim // 2)
    return ((np.cos(angles) * size).astype(np.float32),
            (np.sin(angles) * size).astype(np.float32))


def rope_apply(
    x: NDArray[np.float32], position: int, cos: Float32Array, sin: Float32Array,
    style: str = "interleaved",
) -> Float32Array:
    """Rotate the last axis of ``x`` with precomputed RoPE tables.

    The last dimension of ``x`` is ``2 * cos.shape[-1]``, or more in models that
    rotate only the first part of a head (Qwen3.5).
    ``style`` selects the pairing layout: ``"interleaved"`` rotates adjacent
    element pairs (Llama), ``"neox"`` rotates the split halves (Qwen2/Qwen3).
    """
    x = np.asarray(x, dtype=np.float32)
    half = cos.shape[-1]
    if x.shape[-1] < 2 * half:
        raise ValueError(f"rope expects last dim {2 * half}, got {x.shape[-1]}")
    c = cos[position]
    s = sin[position]
    out = x.copy()
    if style == "neox":
        x0 = x[..., :half]
        x1 = x[..., half:2 * half]
        out[..., :half] = x0 * c - x1 * s
        out[..., half:2 * half] = x0 * s + x1 * c
        return out
    end = 2 * half
    out[..., 0:end:2] = x[..., 0:end:2] * c - x[..., 1:end:2] * s
    out[..., 1:end:2] = x[..., 0:end:2] * s + x[..., 1:end:2] * c
    return out


def attention_scores(queries: Float32Array, keys: Float32Array, scale: float) -> Float32Array:
    """Scaled dot products ``(heads, queries, tokens)``.

    ``queries`` are ``(heads, queries, head_dim)`` and ``keys`` ``(heads, tokens,
    head_dim)``, already repeated for heads that share them (:func:`repeat_kv`).
    ``scale`` is usually ``1 / sqrt(head_dim)``.
    """
    return queries @ keys.transpose(0, 2, 1) * np.float32(scale)


def attention_shares(weights: Float32Array) -> Float32Array:
    """Each token's share of what a head takes in, from 0 to 1.

    Ordinary attention weights are that already. Those of linear layers can be
    negative and do not add up to 1.
    """
    size = np.abs(weights)
    return size / np.maximum(size.sum(axis=-1, keepdims=True), 1e-12)


def repeat_kv(x: NDArray[np.float32], n_repeat: int) -> NDArray[np.float32]:
    """Repeat ``(n_kv_heads, ...)`` to ``(n_kv_heads * n_repeat, ...)`` head-major."""
    if n_repeat == 1:
        return np.asarray(x)
    return np.repeat(np.asarray(x), n_repeat, axis=0)
