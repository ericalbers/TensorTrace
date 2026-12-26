"""Latent space: hidden states as vectors, and flat pictures of them.

A token's *path* is the stream it carries: its embedding, then what leaves
each layer. Pictures show the three directions along which the vectors vary
most (principal components); :attr:`Projection.kept` says how much of the
variation that is. Similarities are always computed on the full vectors.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from tensortrace.exec.recording import Recording

#: Vectors used to find the directions; more would not change them visibly.
_FIT_LIMIT = 2000


def path(recording: "Recording", position: int) -> np.ndarray:
    """``(layers + 1, channels)``: the embedding, then the stream after each layer.

    Rows of layers that have not run yet are NaN.
    """
    if hasattr(recording, "word_path"):         # typed words, not a run
        return recording.word_path(position)
    layers = recording.passes(position)
    embedding = recording.events[recording.starts[position]].values
    out = np.full((len(recording.model["layers"]) + 1, len(embedding)), np.nan,
                  dtype=np.float32)
    out[0] = embedding
    for layer, run in layers.items():
        if run.after is not None:
            out[layer + 1] = run.after
    return out


def unit(vectors: np.ndarray) -> np.ndarray:
    """Vectors scaled to length 1, keeping only their direction."""
    return vectors / np.maximum(np.linalg.norm(vectors, axis=-1, keepdims=True), 1e-12)


def similarity(vector: np.ndarray, others: np.ndarray) -> np.ndarray:
    """Cosine similarity: 1 the same direction, 0 unrelated, -1 opposite."""
    return unit(others) @ unit(vector)


@dataclass
class Projection:
    """A 3-D picture of a set of vectors."""

    origin: np.ndarray     # the point drawn at the middle
    axes: np.ndarray       # (3, channels), orthonormal
    kept: float            # share of the variation the picture keeps

    def __call__(self, vectors: np.ndarray) -> np.ndarray:
        return (vectors - self.origin) @ self.axes.T


def project(vectors: np.ndarray, *, centered: bool = True,
            like: Projection | None = None) -> Projection:
    """Fit the best 3-D picture of ``vectors`` (``(n, channels)``).

    ``centered=False`` keeps the zero vector in the middle, so that arrows
    from it make sense. ``like`` keeps the axes from flipping over when a
    picture is refitted with a few more vectors.
    """
    vectors = np.asarray(vectors, dtype=np.float64)
    if len(vectors) > _FIT_LIMIT:
        vectors = vectors[np.linspace(0, len(vectors) - 1, _FIT_LIMIT).astype(int)]
    origin = vectors.mean(axis=0) if centered else np.zeros(vectors.shape[1])
    offset = vectors - origin
    if len(offset) < offset.shape[1]:       # the smaller of the two square matrices
        sizes, left = np.linalg.eigh(offset @ offset.T)
        axes = (offset.T @ left[:, ::-1][:, :3]).T
    else:
        sizes, right = np.linalg.eigh(offset.T @ offset)
        axes = right[:, ::-1][:, :3].T
    sizes = np.maximum(sizes[::-1], 0.0)
    axes = axes / np.maximum(np.linalg.norm(axes, axis=1, keepdims=True), 1e-12)
    axes[np.r_[sizes, 0, 0, 0][:3][:len(axes)] <= 1e-12 * max(sizes[0], 1e-300)] = 0.0
    if len(axes) < 3:
        axes = np.vstack([axes, np.zeros((3 - len(axes), axes.shape[1]))])
    if like is not None and like.axes.shape == axes.shape:
        axes *= np.where((axes * like.axes).sum(axis=1) < 0, -1.0, 1.0)[:, None]
    return Projection(origin, axes, float(sizes[:3].sum() / max(sizes.sum(), 1e-300)))
