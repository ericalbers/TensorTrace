"""Unit tests for the float32 op primitives (phase 4)."""

from __future__ import annotations

import numpy as np

from tensortrace.exec import ops


def test_rms_norm_matches_formula() -> None:
    rng = np.random.default_rng(0)
    x = rng.standard_normal(16).astype(np.float32)
    w = rng.standard_normal(16).astype(np.float32)
    eps = 1e-5
    expected = x / np.sqrt(np.mean(x * x, dtype=np.float32) + eps) * w
    np.testing.assert_allclose(ops.rms_norm(x, w, eps), expected, rtol=1e-6, atol=1e-6)


def test_rms_norm_identity_weight() -> None:
    x = np.array([3.0, -4.0], dtype=np.float32)
    out = ops.rms_norm(x, np.ones(2, dtype=np.float32), 0.0)
    norm = np.linalg.norm(out)
    assert abs(norm - np.sqrt(2.0)) < 1e-5


def test_silu_matches_formula() -> None:
    x = np.array([-2.0, -0.5, 0.0, 1.0, 3.0], dtype=np.float32)
    expected = x / (1.0 + np.exp(-x))
    np.testing.assert_allclose(ops.silu(x), expected, rtol=1e-6)


def test_softmax_stable_and_normalized() -> None:
    x = np.array([[1000.0, 1000.0, 1000.0], [0.0, 1.0, 2.0]], dtype=np.float32)
    out = ops.softmax(x)
    assert np.all(np.isfinite(out))
    np.testing.assert_allclose(out.sum(axis=1), [1.0, 1.0], rtol=1e-6)
    np.testing.assert_allclose(out[0], [1 / 3, 1 / 3, 1 / 3], rtol=1e-6)


def test_rope_is_rotation_preserving_norm() -> None:
    theta = 10000.0
    head_dim = 8
    cos, sin = ops.rope_table(theta, head_dim, 32)
    x = np.random.default_rng(1).standard_normal(head_dim).astype(np.float32)
    for pos in (0, 1, 7, 31):
        y = ops.rope_apply(x, pos, cos, sin)
        np.testing.assert_allclose(np.linalg.norm(y), np.linalg.norm(x), rtol=1e-5)


def test_rope_known_two_dimensional_rotation() -> None:
    # head_dim=2 -> frequency 1/theta^0 = 1 -> rotation by exactly `position` radians.
    cos, sin = ops.rope_table(theta=1.0, head_dim=2, n_positions=4)
    x = np.array([1.0, 0.0], dtype=np.float32)
    y = ops.rope_apply(x, position=1, cos=cos, sin=sin)
    np.testing.assert_allclose(y, [np.cos(1.0), np.sin(1.0)], rtol=1e-6)


def test_attention_scores_scale() -> None:
    q = np.ones((2, 1, 8), dtype=np.float32)
    k = np.ones((2, 3, 8), dtype=np.float32)  # heads already repeated
    scores = ops.attention_scores(q, k, scale=1 / np.sqrt(8))
    assert scores.shape == (2, 1, 3)
    np.testing.assert_allclose(scores, np.full((2, 1, 3), 8 / np.sqrt(8)), rtol=1e-6)


def test_repeat_kv() -> None:
    x = np.arange(2 * 8, dtype=np.float32).reshape(2, 8)
    out = ops.repeat_kv(x, 2)
    assert out.shape == (4, 8)
    # ggml convention: each KV head is repeated consecutively.
    np.testing.assert_array_equal(out[0], out[1])
    np.testing.assert_array_equal(out[2], out[3])
    np.testing.assert_array_equal(out[0], x[0])
    np.testing.assert_array_equal(out[2], x[1])


def test_silu_is_quiet_and_exact_at_the_extremes() -> None:
    x = np.array([-1e30, -500, -88, -20, -1, 0, 1, 500, 1e30], dtype=np.float32)
    with np.errstate(all="raise", under="ignore"):
        ours = ops.silu(x)
    wide = np.clip(x.astype(np.float64), -700, 700)
    np.testing.assert_allclose(ours[1:-1], (wide / (1 + np.exp(-wide)))[1:-1],
                               rtol=1e-6, atol=1e-30)
    assert abs(ours[0]) < 1e-7 and ours[-1] == x[-1]
