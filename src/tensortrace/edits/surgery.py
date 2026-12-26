"""Weight surgery: whole-matrix edits, kept beside the weights as small recipes.

A :class:`Surgery` changes complete weight matrices without storing them. Each
of its changes is either a product of two thin matrices added to the weights,
or a factor on a block of columns, so any row or column slice can be computed
when it is read. The model file is never touched; writing an edited copy is
the job of :mod:`tensortrace.gguf.export`.

The matrices that matter are the *writers*: the attention output and the
feed-forward down projections are the only ones that add to the stream. Each
of their columns is what one head value or one neuron writes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, Iterable

import numpy as np

if TYPE_CHECKING:
    from tensortrace.exec.model import ModelDesc

#: Recordings list the surgeries they were made with under this prefix.
PREFIX = "Surgery: "


@dataclass(frozen=True, eq=False)
class LowRank:
    """``weights + left @ right``; for a 1-D tensor ``right`` is ``(1, 1)``.

    A tensor that holds all experts' matrices has one ``right`` for each.
    """

    tensor: str
    left: np.ndarray      # (rows, k)
    right: np.ndarray     # (k, columns) or (experts, k, columns)

    def apply(self, values: np.ndarray, index: tuple[slice, ...]) -> np.ndarray:
        if values.ndim == 1:
            return values + (self.left[index[0]] @ self.right)[:, 0]
        if values.ndim == 3:
            return values + self.left[index[1]] @ self.right[index[0]][:, :, index[2]]
        return values + self.left[index[0]] @ self.right[:, index[1]]


@dataclass(frozen=True, eq=False)
class ScaleColumns:
    """Columns ``start:stop`` multiplied by ``factor``."""

    tensor: str
    start: int
    stop: int
    factor: float

    def apply(self, values: np.ndarray, index: tuple[slice, ...]) -> np.ndarray:
        first = index[1].start or 0
        lo = max(self.start - first, 0)
        hi = min(self.stop - first, values.shape[1])
        if lo >= hi:
            return values
        values = values.copy()
        values[:, lo:hi] *= np.float32(self.factor)
        return values


@dataclass(frozen=True, eq=False)
class ChangeBlock:
    """One value set on, added to or multiplied into a block of a tensor."""

    tensor: str
    block: tuple[slice, ...]      # with both ends given, one per dimension
    how: str                      # "set" | "add" | "scale"
    value: float

    def apply(self, values: np.ndarray, index: tuple[slice, ...]) -> np.ndarray:
        window = []
        for mine, asked, size in zip(self.block, index, values.shape):
            first = asked.start or 0
            lo, hi = max(mine.start - first, 0), min(mine.stop - first, size)
            if lo >= hi:
                return values
            window.append(slice(lo, hi))
        values, at, value = values.copy(), tuple(window), np.float32(self.value)
        if self.how == "set":
            values[at] = value
        elif self.how == "add":
            values[at] += value
        else:
            values[at] *= value
        return values


@dataclass(frozen=True, eq=False)
class Surgery:
    label: str
    changes: tuple[LowRank | ScaleColumns | ChangeBlock, ...]

    @property
    def tensors(self) -> set[str]:
        return {change.tensor for change in self.changes}


def _writers(roles) -> list[str]:
    """The tensors through which a layer's neurons write; several in some
    mixture-of-experts layers."""
    return list(dict.fromkeys(b.down for b in roles.blocks)) or [roles.ffn_down]


def remove_direction(read: Callable[..., np.ndarray], model: "ModelDesc",
                     direction: np.ndarray, layers: Iterable[int],
                     strength: float = 1.0, embeddings: bool = False,
                     label: str = "") -> Surgery:
    """Stop ``layers`` from writing along ``direction``.

    Every column of their writers loses ``strength`` times its component along
    the direction: 1 removes it, 2 mirrors it, a negative strength amplifies
    it. ``read(tensor, optional=False)`` must return the weights with the
    surgeries already made, or ``None`` for an optional tensor that is absent. ``embeddings`` treats the token vectors the same way; where the
    model reuses them as output weights, that also changes how it scores words.
    """
    unit = np.asarray(direction, dtype=np.float32).reshape(-1)
    size = float(np.linalg.norm(unit))
    if not np.isfinite(size) or size < 1e-12:
        raise ValueError("this direction is zero: the prompts do not differ there")
    direction = unit / size
    changes: list[LowRank] = []
    for layer in layers:
        roles = model.layers[layer]
        for name, norm in ((roles.attn_o, roles.attn_post_norm),
                           *((name, roles.ffn_post_norm) for name in _writers(roles))):
            weights = read(name)
            unit = direction
            if norm is not None:        # its weights turn what the matrix writes
                unit = direction * read(norm)
                unit = unit / float(np.linalg.norm(unit))
            column = unit[:, None]
            changes.append(LowRank(name, column, -strength * (unit @ weights)[..., None, :]))
            bias_name = name.replace(".weight", ".bias")
            bias = read(bias_name, optional=True) if bias_name != name else None
            if bias is not None:
                amount = np.array([[-strength * float(unit @ bias)]], dtype=np.float32)
                changes.append(LowRank(bias_name, column, amount))
    if embeddings:
        name = model.token_embd
        changes.append(LowRank(name, -strength * (read(name) @ direction)[:, None],
                               direction[None, :]))
    return Surgery(label or f"remove a direction at {strength:.0%}", tuple(changes))


def scale_parts(model: "ModelDesc", parts: Iterable[tuple[str, int, int]],
                factor: float) -> Surgery:
    """Multiply what heads and neurons write: ``parts`` are (kind, layer, index).

    The kind "expert" stands for all neurons of one expert.
    """
    changes, names = [], []
    for kind, layer, index in parts:
        roles = model.layers[layer]
        names.append(f"L{layer} {'neuron' if kind == 'ffn' else kind} {index}")
        if kind != "head" and roles.blocks:
            block = (roles.blocks[index] if kind == "expert"
                     else next(b for b in roles.blocks if index < b.start + b.width))
            columns = (slice(0, block.width) if kind == "expert"
                       else slice(index - block.start, index - block.start + 1))
            if block.at is None:
                changes.append(ScaleColumns(block.down, columns.start, columns.stop, factor))
            else:
                changes.append(ChangeBlock(
                    block.down, (slice(block.at, block.at + 1), slice(0, model.hidden_dim),
                                 columns), "scale", factor))
            continue
        width = roles.head_dim if kind == "head" else 1
        tensor = roles.attn_o if kind == "head" else roles.ffn_down
        changes.append(ScaleColumns(tensor, index * width, (index + 1) * width, factor))
    if not changes:
        raise ValueError("no heads or neurons chosen")
    shown = ", ".join(names[:3]) + (f" and {len(names) - 3} more" if len(names) > 3 else "")
    what = "silence" if factor == 0 else f"scale by {factor:g}:"
    return Surgery(f"{what} {shown}", tuple(changes))
