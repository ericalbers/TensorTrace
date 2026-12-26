"""Ordinary attention, from the projected queries, keys and values to what heads pass on.

The stepper runs it for one token at a time and shows every stage; the batch
runner sends many tokens through at once. Both keep their own cache of keys and
values, and call these functions in this order::

    parts = split(...)              # into heads, normed and rotated
    match = scores(...)             # every query against every key so far
    match[:, closed(...)] = -inf    # what a token may not read
    out = passed(softmax(match), ...)

Arrays have the heads first and the tokens second. Linear attention is in
:mod:`.linear`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable

import numpy as np

from . import ops, streams

if TYPE_CHECKING:
    from .model import LayerRoles, ModelDesc

Array = np.ndarray


@dataclass
class Parts:
    q: Array            # (heads, tokens, head_dim)
    k: Array            # (kv_heads, tokens, head_dim)
    v: Array            # (kv_heads, tokens, head_dim)
    gate: Array | None  # (heads, tokens, head_dim), before the sigmoid


def split(read: Callable, rope: Callable, model: "ModelDesc", roles: "LayerRoles",
          q: Array, k: Array, v: Array, positions: Array) -> Parts:
    """Projections ``(tokens, channels)`` of the tokens at ``positions``, made ready.

    ``rope(layer, n)`` gives the rotation tables for ``n`` tokens. They pair
    neighbors in Llama, and halves of a head in Qwen, Gemma and Phi.
    """
    count, gate = len(q), None
    if roles.gated:         # half of what is projected gates the head's output
        q, gate = q.reshape(count, roles.heads, 2, roles.head_dim).transpose(2, 0, 1, 3)
        gate = gate.transpose(1, 0, 2)
    q = q.reshape(count, roles.heads, roles.head_dim)
    k = k.reshape(count, roles.kv_heads, roles.head_dim)
    v = v.reshape(count, roles.kv_heads, roles.head_dim)
    # before the rotation; per head in Qwen3, over all heads in OLMoE
    if roles.attn_q_norm is not None:
        q = ops.head_norm(q, read(roles.attn_q_norm), model.norm_eps)
    if roles.attn_k_norm is not None:
        k = ops.head_norm(k, read(roles.attn_k_norm), model.norm_eps)
    q, k, v = (a.transpose(1, 0, 2) for a in (q, k, v))
    cos, sin = rope(roles.index, int(positions.max()) + 1)
    q = ops.rope_apply(q, positions, cos, sin, style=model.rope_style)
    q = q * model.sharpness(positions)[..., None]
    k = ops.rope_apply(k, positions, cos, sin, style=model.rope_style)
    return Parts(q, k, v, gate)


def scores(model: "ModelDesc", q: Array, keys: Array) -> Array:
    """``(heads, queries, tokens)``: how well each query fits the keys so far."""
    match = ops.attention_scores(q, ops.repeat_kv(keys, model.n_kv_repeat), model.attn_scale)
    return ops.soft_cap(match, model.attn_cap)


def closed(read: Callable, project: Callable, rope: Callable, model: "ModelDesc",
           roles: "LayerRoles", h: Array, seen: int, raw: Array | None = None) -> Array:
    """``(queries, tokens)``: which of the ``seen`` tokens the last ones may not read.

    Those are later tokens, those behind a sliding window, and those that Qwen
    4's filter leaves out. It needs what the layer reads for the last tokens,
    ``h``, and the filter's keys of all tokens, ``raw``.
    """
    queries = len(h)
    out = np.triu(np.ones((queries, seen), dtype=bool), seen - queries + 1)
    if model.is_windowed(roles.index):
        out |= np.tri(queries, seen, seen - queries - model.window, dtype=bool)
    if raw is not None:
        hidden = streams.left_out(
            read, project, lambda x, at: ops.rope_apply(
                x, at, *rope(roles.index, seen), style=model.rope_style),
            roles, model.picks, model.norm_eps, h, raw)
        if hidden is not None:
            out |= hidden
    return out


def passed(model: "ModelDesc", weights: Array, values: Array, gate: Array | None) -> Array:
    """``(heads, queries, head_dim)``: the values that each head reads, mixed and gated."""
    mixed = weights @ ops.repeat_kv(values, model.n_kv_repeat)
    return mixed if gate is None else mixed * ops.sigmoid(gate)
