"""Linear attention: the gated delta net of Qwen3.5's layers.

Such a layer does not look back at its tokens. Each head carries a memory, a
matrix ``S`` from keys to values, which every token fades and corrects::

    S = decay * S
    S = S + beta * (v - S k) k'      # what S got wrong about this token
    out = S q / sqrt(head_dim)

Written out, that is a weighted sum of the earlier tokens' values, as in
ordinary attention. :func:`weights` works out those weights, exactly. They can
be negative and do not add up to 1. The keys and values are first mixed over
the last few tokens (:func:`split`), so a token's value also holds a little of
the ones just before it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable

import numpy as np

from . import ops

if TYPE_CHECKING:
    from .model import LayerRoles

Array = np.ndarray


@dataclass
class Parts:
    """What a linear layer makes of its input, heads first."""

    q: Array            # (heads, tokens, head_dim)
    keys: Array         # (heads, tokens, head_dim + 2): the key, beta, decay
    values: Array       # (heads, tokens, head_dim)
    raw: Array          # (1, tokens, channels), for the mixing of later tokens
    gate: Array         # (tokens, heads, head_dim), before the activation

    @property
    def cache(self) -> tuple[Array, Array, Array]:
        """What later tokens need; every array has the tokens second."""
        return self.keys, self.values, self.raw


def split(read: Callable, project: Callable, roles: "LayerRoles", eps: float, h: Array,
          before: Array | None = None) -> Parts:
    """Project the normed stream ``(tokens, channels)``; ``before`` is the ``raw`` so far."""
    heads, size = roles.heads, roles.head_dim
    raw = project(roles.attn_qkv, h)
    kernel = read(roles.ssm_conv)                       # (channels, tokens back), oldest first
    span = kernel.shape[1]
    past = np.zeros((span - 1, raw.shape[1]), dtype=np.float32)
    if before is not None and before.shape[1] and span > 1:
        recent = before[0, -(span - 1):]
        past[-len(recent):] = recent
    padded = np.concatenate([past, raw])
    mixed = ops.silu(sum(padded[j:j + len(raw)] * kernel[:, j] for j in range(span)))

    width = (raw.shape[1] - heads * size) // 2          # of all queries, and of all keys
    q, k = (_unit(part.reshape(len(h), -1, size), eps)
            for part in (mixed[:, :width], mixed[:, width:2 * width]))
    use = np.arange(heads) % q.shape[1]                 # fewer key heads serve in turn
    beta = ops.sigmoid(project(roles.ssm_beta, h))
    rate = project(roles.ssm_alpha, h) + read(roles.ssm_dt)
    decay = np.exp(np.logaddexp(0, rate) * read(roles.ssm_a))
    keys = np.concatenate([k[:, use], beta[..., None], decay[..., None]], axis=-1)
    return Parts(q[:, use].transpose(1, 0, 2), keys.transpose(1, 0, 2).astype(np.float32),
                 mixed[:, 2 * width:].reshape(len(h), heads, size).transpose(1, 0, 2),
                 raw[None], project(roles.attn_gate, h).reshape(len(h), heads, size))


def weights(q: Array, keys: Array) -> Array:
    """``(heads, queries, tokens)``: what each query takes of each token's value.

    The queries are those of the last tokens. Walks back from each query: what
    a token adds to the memory is seen through all that later tokens did to it.
    """
    heads, queries, size = q.shape
    seen = keys.shape[1]
    first = seen - queries
    out = np.zeros((heads, queries, seen), dtype=np.float32)
    look = q.copy()
    for s in range(seen - 1, -1, -1):
        late = slice(max(0, s - first), None)           # the queries at or after token s
        k, beta, decay = keys[:, s, :size], keys[:, s, size], keys[:, s, size + 1]
        match = (look[:, late] @ k[..., None])[..., 0] * beta[:, None]
        out[:, late, s] = match
        look[:, late] = (look[:, late] - match[..., None] * k[:, None]) * decay[:, None, None]
    return out / np.float32(np.sqrt(size))


def outputs(q: Array, keys: Array, values: Array) -> Array:
    """``weights(q, keys) @ values`` by carrying the memory forward, as the model does.

    Its time grows with the tokens and not with their square.
    """
    heads, queries, size = q.shape
    seen = keys.shape[1]
    memory = np.zeros((heads, size, size), dtype=np.float32)
    out = np.empty((heads, queries, size), dtype=np.float32)
    for s in range(seen):
        k, beta, decay = keys[:, s, :size], keys[:, s, size], keys[:, s, size + 1]
        memory *= decay[:, None, None]
        wrong = values[:, s] - (memory @ k[..., None])[..., 0]
        memory += (wrong * beta[:, None])[..., None] * k[:, None]
        t = s - (seen - queries)
        if t >= 0:
            out[:, t] = (memory @ q[:, t, :, None])[..., 0]
    return out / np.float32(np.sqrt(size))


def finish(read: Callable, roles: "LayerRoles", eps: float, mixed: Array, gate: Array) -> Array:
    """Head outputs ``(..., heads, head_dim)``, normed and gated for the output projection."""
    return ops.rms_norm(mixed, read(roles.ssm_norm), eps, axis=-1) * _opened(roles, gate)


def origins(read: Callable, project: Callable, roles: "LayerRoles", eps: float, head: int,
            toward: Array, share: Array, h: Array) -> Array:
    """What one head's output owes to each token, as directions in the normed stream.

    ``toward`` is a direction in the output of ``head`` at the last token of
    ``h`` ``(tokens, channels)``, and ``share`` that token's :func:`weights`.
    The result ``(tokens, channels)``, times ``h``, adds up to what ``toward``
    makes of the output. As with attention, everything that only scales the
    values (norm, gates, activation) is taken as it was.
    """
    size, rows = roles.head_dim, roles.value_rows(head)
    matrix = read(roles.attn_qkv, (rows,))
    raw = h @ matrix.T
    kernel = read(roles.ssm_conv, (rows,))
    span = kernel.shape[1]
    padded = np.concatenate([np.zeros((span - 1, size), dtype=np.float32), raw])
    mixed = sum(padded[j:j + len(raw)] * kernel[:, j] for j in range(span))
    opened = ops.sigmoid(mixed)                         # silu(x) = x * sigmoid(x)
    passed = share @ (mixed * opened)
    gate = project(roles.attn_gate, h[-1:]).reshape(roles.heads, size)[head]
    toward = (toward * read(roles.ssm_norm) * _opened(roles, gate)
              / np.sqrt(np.mean(passed * passed) + eps))
    into = share[:, None] * opened * toward             # (tokens, head_dim), before the mixing
    back = np.zeros_like(into)
    for j in range(span):                               # the token ``ago`` places earlier
        ago = span - 1 - j
        back[:len(back) - ago] += into[ago:] * kernel[:, j]
    return back @ matrix


def _opened(roles: "LayerRoles", gate: Array) -> Array:
    return ops.sigmoid(gate) if roles.sigmoid_gate else ops.silu(gate)


def _unit(x: Array, eps: float) -> Array:
    """Scale the last axis to length 1, as ggml does it."""
    return x / np.sqrt(np.sum(x * x, axis=-1, keepdims=True, dtype=np.float32) + np.float32(eps))
