"""Mixture-of-experts layers, seen as one wide feed-forward layer.

A router picks a few of a layer's experts for every token, and the layer adds
up what they write, each times its share. Put all experts' neurons in one long
row, multiply each neuron by its expert's share, and leave the experts that
were not picked at zero: what the layer writes is then one matrix times that
row, as in any other layer. The analyses and edits work on this view.

The matrices of that view do not exist in the file. :func:`join` puts together
the part that is asked for, from the experts' own weights, so that edits of
those apply. Where a whole matrix would be needed, :func:`onto` goes through
the experts one at a time instead.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable

import numpy as np

from . import ops

if TYPE_CHECKING:
    from .model import LayerRoles, ModelDesc

SHARED = -1     # the number of the expert that runs for every token, if there is one


@dataclass(frozen=True)
class Block:
    """One expert's place in its layer's row of neurons."""

    gate: str
    up: str
    down: str
    at: int | None      # its place in tensors that hold all experts; None: own tensors
    number: int         # as the router counts, or SHARED
    start: int
    width: int

    @property
    def span(self) -> slice:
        return slice(self.start, self.start + self.width)

    def name(self) -> str:
        return "shared expert" if self.number == SHARED else f"expert {self.number}"

    def weights(self, read: Callable[..., np.ndarray], kind: str,
                rows: slice = slice(None), columns: slice = slice(None)) -> np.ndarray:
        """Its "gate", "up" or "down" matrix, or a part of it."""
        index = (rows,) if columns == slice(None) else (rows, columns)
        if self.at is None:
            return read(getattr(self, kind), index)
        return read(getattr(self, kind), (self.at, *index))[0]


def find_block(roles: "LayerRoles", neuron: int) -> Block | None:
    """The expert that a neuron of a layer belongs to."""
    for block in roles.blocks:
        if block.start <= neuron < block.start + block.width:
            return block
    return None


def join(read: Callable[..., np.ndarray], blocks: list[Block], kind: str,
         slices: tuple[slice, ...], active: np.ndarray | None = None) -> np.ndarray:
    """A part of all experts' "gate", "up" or "down" matrices side by side.

    ``slices`` are two, with both ends given. ``active``, a layer's neurons,
    leaves the part of experts without any at zero, unread.
    """
    axis = 1 if kind == "down" else 0
    asked, other = slices[axis], slices[1 - axis]
    parts = []
    for block in blocks:
        lo, hi = (max(asked.start, block.start) - block.start,
                  min(asked.stop, block.start + block.width) - block.start)
        if lo >= hi:
            continue
        if active is not None and not active[block.span].any():
            size = (other.stop - other.start, hi - lo)
            parts.append(np.zeros(size if axis else size[::-1], dtype=np.float32))
            continue
        mine = slice(lo, hi)
        if axis == 0:
            parts.append(block.weights(read, kind, mine, other))
        else:
            columns = slice(None) if hi - lo == block.width else mine
            parts.append(block.weights(read, kind, other, columns))
    return np.concatenate(parts, axis=axis)


def onto(read: Callable[..., np.ndarray], roles: "LayerRoles", vector: np.ndarray,
         active: np.ndarray | None = None) -> np.ndarray:
    """``vector @ down``: how much each neuron of a layer writes along a direction.

    With ``active``, the layer's neurons, experts without any are left at zero.
    """
    if not roles.blocks:
        return vector @ read(roles.down)
    out = np.zeros(roles.width, dtype=np.float32)
    for block in roles.blocks:
        if active is None or active[..., block.span].any():
            out[block.span] = vector @ block.weights(read, "down")
    return out


def write_sizes(read: Callable[..., np.ndarray], roles: "LayerRoles",
                active: np.ndarray) -> np.ndarray:
    """The length of what each neuron of an expert layer writes at an activation
    of 1; zero for experts without any ``active`` neurons."""
    out = np.zeros(roles.width, dtype=np.float32)
    for block in roles.blocks:
        if active[block.span].any():
            out[block.span] = np.linalg.norm(block.weights(read, "down"), axis=0)
    return out


def route(model: "ModelDesc", scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The experts chosen for each row of router scores, and their shares."""
    chances = ops.softmax(scores)
    count = max(1, min(model.n_experts_used or 2, scores.shape[1]))
    chosen = np.argsort(-chances, axis=1, kind="stable")[:, :count]
    shares = np.take_along_axis(chances, chosen, axis=1)
    if model.experts_normed:        # the shares of those chosen add up to 1
        shares = shares / np.maximum(shares.sum(axis=1, keepdims=True), 2.0 ** -14)
    return chosen, (shares * np.float32(model.experts_scale)).astype(np.float32)


def run(read: Callable[..., np.ndarray], model: "ModelDesc", block: Block, h: np.ndarray,
        share: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """An expert's gates, ups and neurons for the rows of ``h``; the neurons times its share."""
    gate = h @ block.weights(read, "gate").T
    up = h @ block.weights(read, "up").T
    return gate, up, ops.neurons(model.activation, up, gate) * share[:, None]


def shares_of(read, model: "ModelDesc", roles: "LayerRoles", block: Block, h: np.ndarray,
              chosen: np.ndarray, shares: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The rows of ``h`` that an expert runs for, and its share in each."""
    if block.number != SHARED:
        hit = chosen == block.number
        rows = np.flatnonzero(hit.any(axis=1))
        return rows, (shares * hit).sum(axis=1)[rows]
    rows = np.arange(len(h))
    if roles.shared_gate is None:
        return rows, np.ones(len(h), dtype=np.float32)
    score = np.clip(h @ read(roles.shared_gate).reshape(-1), -80, 80)
    return rows, (1.0 / (1.0 + np.exp(-score))).astype(np.float32)
