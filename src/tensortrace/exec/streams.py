"""What sets Qwen 4 apart: parallel streams, a table of word sequences, and a
filter on what attention may read.

**Streams.** Between the layers run several copies of the residual stream, not
one. Before each part of a layer, :func:`mix` normalizes them, gates every
channel and averages the copies into the one vector that the part reads. What
it writes is added to all copies, each time with a different weight. This takes
the place of the norms and the plain addition of other models.

**Table.** One layer looks up the last few token ids (:class:`NGram`): each
sequence is hashed to rows of a very large table, and what those rows hold is
added to the streams.

**Filter.** Ordinary attention reads only the blocks of earlier tokens that a
small extra attention finds most fitting (:func:`left_out`). The number of
blocks is large, so short prompts are read in full.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable

import numpy as np

from . import ops

if TYPE_CHECKING:
    from .model import LayerRoles

Array = np.ndarray


@dataclass(frozen=True)
class Mixer:
    """The tensors that turn the streams into what one part of a layer reads."""

    norm: str
    down: str
    up: str
    inject: str | None = None       # how much of the part's output each stream gets


def mix(read: Callable, project: Callable, mixer: Mixer, wide: Array, eps: float
        ) -> tuple[Array, Array | None]:
    """From streams ``(tokens, streams, channels)``: the vector to read
    ``(tokens, channels)``, and each stream's share of the output ``(tokens, streams)``."""
    tokens, count, channels = wide.shape
    flat = ops.rms_norm(wide, read(mixer.norm).reshape(count, channels), eps,
                        axis=-1).reshape(tokens, -1)
    scale = np.float32(1.0 / count)
    gate = project(mixer.up, ops.silu(project(mixer.down, flat) * scale))
    mixed = (flat * ops.sigmoid(gate)).reshape(wide.shape).mean(axis=1)
    shares = None
    if mixer.inject is not None:
        shares = 2 * ops.sigmoid(project(mixer.inject, flat) * scale)
    return mixed.astype(np.float32), shares


def taken(read: Callable, project: Callable, mixer: Mixer, wide: Array, eps: float) -> Array:
    """What :func:`mix` multiplies the streams' values by, before it adds the streams up."""
    count, channels = wide.shape[1:]
    norm = read(mixer.norm).reshape(count, channels)
    flat = ops.rms_norm(wide, norm, eps, axis=-1).reshape(len(wide), -1)
    gate = project(mixer.up, ops.silu(project(mixer.down, flat) * np.float32(1.0 / count)))
    size = np.sqrt(np.mean(wide * wide, axis=-1, keepdims=True) + eps)
    return norm / size * ops.sigmoid(gate).reshape(wide.shape) / count


def add(wide: Array, out: Array, shares: Array) -> Array:
    """The streams with a part's output ``(tokens, channels)`` added."""
    return (wide + out[:, None] * shares[..., None]).astype(np.float32)


# ------------------------------------------------------------------- table


@dataclass(frozen=True)
class NGram:
    """The table of token sequences, and the tensors that put it to use."""

    layer: int              # before which it is added
    table: str
    dim: int                # values in a row
    longest: int            # tokens in the longest sequence
    per_length: int         # rows for each length
    eos: int                # nothing before this token counts
    factors: tuple[int, ...]
    starts: tuple[int, ...]     # each hash's own part of the table
    sizes: tuple[int, ...]
    kernel: int
    key: str
    value: str
    norm_key: str
    norm_query: str
    norm_conv: str
    conv: str
    scale: str | None = None

    @property
    def reach(self) -> int:
        """How many earlier tokens' :func:`apply` results the next one needs."""
        return (self.kernel - 1) * self.longest

    def rows(self, tokens: list[int], first: int = 0) -> Array:
        """The rows ``(tokens, hashes)`` for the tokens from ``first`` on."""
        out = []
        for at in range(first, len(tokens)):
            seen, cut = [int(tokens[at])], False
            for back in range(1, self.longest):
                token = int(tokens[at - back]) if at >= back else self.eos
                cut = cut or token == self.eos
                seen.append(self.eos if cut else token)
            row = []
            mixed = seen[0] * self.factors[0] % (1 << 64)
            for length in range(2, self.longest + 1):
                mixed ^= seen[length - 1] * self.factors[length - 1] % (1 << 64)
                here = (length - 2) * self.per_length
                row += [mixed % self.sizes[h] + self.starts[h]
                        for h in range(here, here + self.per_length)]
            out.append(row)
        return np.array(out, dtype=np.int64).reshape(-1, len(self.sizes))

    def lookup(self, read: Callable, tokens: list[int], first: int = 0) -> Array:
        """What the table holds for each token, its rows end to end."""
        found = np.stack([np.concatenate([read(self.table, (int(row),)).reshape(-1)
                                          for row in rows])
                          for rows in self.rows(tokens, first)])
        return found if self.scale is None else found * read(self.scale).reshape(-1)[0]

    def apply(self, read: Callable, project: Callable, found: Array, wide: Array,
              eps: float, before: Array | None = None) -> tuple[Array, Array]:
        """What to add to the streams, and what later tokens need of it.

        ``before`` ``(tokens, streams * channels)`` is that of the tokens so far.
        """
        tokens, count, channels = wide.shape

        def normed(x: Array, name: str) -> Array:
            return ops.rms_norm(x.reshape(wide.shape), read(name).reshape(count, channels),
                                eps, axis=-1)
        fit = (normed(project(self.key, found), self.norm_key)
               * normed(wide, self.norm_query)).sum(axis=-1) / np.float32(channels ** 0.5)
        gate = ops.sigmoid(np.sign(fit) * np.sqrt(np.maximum(np.abs(fit), np.float32(1e-6))))
        gated = project(self.value, found)[:, None] * gate[..., None]
        kept = normed(gated, self.norm_conv).reshape(tokens, -1)
        padded = np.zeros((self.reach + tokens, kept.shape[1]), dtype=np.float32)
        padded[self.reach:] = kept
        if before is not None and len(before):
            recent = before[-self.reach:]
            padded[self.reach - len(recent):self.reach] = recent
        kernel = read(self.conv).reshape(-1, self.kernel)       # oldest first
        blurred = sum(padded[k * self.longest:k * self.longest + tokens] * kernel[:, k]
                      for k in range(self.kernel))
        return (gated + ops.silu(blurred).reshape(wide.shape)).astype(np.float32), kept


# ------------------------------------------------------------------ filter


@dataclass(frozen=True)
class Filter:
    """How many blocks of how many tokens attention may read."""

    heads: int
    size: int               # of a head
    block: int
    most: int               # blocks


def left_out(read: Callable, project: Callable, rope: Callable, roles: "LayerRoles",
             picks: Filter, eps: float, h: Array, raw: Array) -> Array | None:
    """Which tokens ``(queries, tokens)`` the last ones may not read; None: they may all.

    ``raw`` ``(tokens, size)`` are the filter's keys of all tokens so far, and
    ``h`` what the layer reads for the last ones. A query sees the best of the
    blocks that are complete by then, and all tokens of the unfinished one.
    """
    seen, first = len(raw), len(raw) - len(h)
    blocks = seen // picks.block
    if blocks <= picks.most:
        return None
    keys = raw[:blocks * picks.block].reshape(blocks, picks.block, -1).mean(axis=1)
    keys = ops.rms_norm(keys, read(roles.pick_k_norm), eps, axis=-1)
    keys = rope(keys[None], np.arange(blocks) * picks.block)[0]
    queries = project(roles.pick_q, h).reshape(len(h), picks.heads, picks.size)
    queries = ops.rms_norm(queries, read(roles.pick_q_norm), eps, axis=-1).transpose(1, 0, 2)
    queries = rope(queries, np.arange(first, seen))
    fit = np.maximum(queries @ keys.T, 0).sum(axis=0)       # (queries, blocks)
    hidden = np.zeros((len(h), seen), dtype=bool)
    for i, row in enumerate(fit):
        ready = (first + i + 1) // picks.block
        if ready > picks.most:
            drop = np.argsort(-row[:ready], kind="stable")[picks.most:]
            for block in drop:
                hidden[i, block * picks.block:(block + 1) * picks.block] = True
    return hidden
