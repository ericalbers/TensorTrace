"""Running many prompts at once, for measurements.

The stepper decodes every weight again for every token, which is what makes
each operation inspectable, and slow. Here all tokens of all prompts go
through a layer together, so each weight is decoded once per pass. The math is
the stepper's (the tests compare them); there are no events, and only edits to
weights apply, not edits to activations. ``BatchRunner.change`` can replace
activity instead.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable

import numpy as np

from . import experts, linear, ops, streams
from .stepper import ExecutionStepper
from .weights import free_memory

if TYPE_CHECKING:
    from tensortrace.edits import PatchTable
    from tensortrace.gguf import GGUFFile

    from .sampling import Sampler

_TOGETHER = 64              # sampled continuations written at once; each holds its own cache


class KeepingStepper(ExecutionStepper):
    """A stepper that holds on to decoded weights, for repeated passes.

    It uses at most a third of the memory that was free when it was made; what
    does not fit is decoded each time. The edits must not change meanwhile.

    With ``base``, a keeping stepper of the same model without edits, only the
    matrices that the edits change are held here; the rest are shared.
    """

    def __init__(self, *args, base: "KeepingStepper | None" = None, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._base = base
        self._kept: dict[tuple[str, str], np.ndarray] = {}
        self._room = free_memory() // 3

    def read(self, tensor: str, index=None) -> np.ndarray:
        if tensor in self.model.joined:
            return self.join(tensor, index)     # its parts are kept, not the whole
        key = (tensor, repr(index))
        values = self._kept.get(key)
        if values is None:
            table = self.patch_table
            if self._base is not None and (table is None or not table.touches(tensor)):
                return self._base.read(tensor, index)
            if self._base is not None and not table.has_baked(tensor):
                values = self._base.read(tensor, index)
                where = index if isinstance(index, tuple) else () if index is None else (index,)
                values = table.apply(
                    tensor, values, where + (slice(None),) * (values.ndim - len(where)))
            else:
                values = super().read(tensor, index)
            if values.nbytes <= self._room:
                self._room -= values.nbytes
                values.flags.writeable = False      # everyone gets the same array
                self._kept[key] = values
        return values


class Stopped(Exception):
    """The caller's ``stop()`` asked for an early end."""


class BatchRunner:
    """A set of prompts and their attention caches.

    ``on_layer(layer, neurons, heads, stream)`` receives, for the last new
    token of every prompt, its neurons ``(prompts, neurons)``, head outputs
    ``(prompts, heads, head_dim)`` and the stream leaving the layer.

    During ``on_layer``, ``gains`` holds what the layer's post-norms multiplied
    each prompt's attention and feed-forward output by, before their weights
    (1 for models without them; see :func:`~tensortrace.exec.ops.as_added`).

    ``on_pass(layer, attention, stream)`` receives every new token instead:
    each prompt's attention ``(heads, new tokens, tokens so far)`` and the
    stream leaving the layer, the prompts' tokens one after another.

    ``change(where, layer, values)``, if set, receives what is about to be used
    and returns what to use in its place, one row per new token, the prompts'
    tokens one after another. ``where`` is ``"head"`` (rows x heads x head_dim,
    before the output projection), ``"ffn"`` (rows x neurons) or ``"stream"``
    (rows x channels, leaving the layer). It may change ``values`` in place.

    ``mlp(layer, before, after)``, if set, receives what a feed-forward layer
    reads (normed) and what it writes (before any post-norm), one row per new
    token, and returns what it should write.

    ``keep_weights`` makes further passes much faster (:class:`KeepingStepper`);
    ``base`` also shares the weights that the edits leave alone.
    """

    def __init__(self, gguf: "GGUFFile", tokenizer, patch_table: "PatchTable | None" = None,
                 stop: Callable[[], bool] = lambda: False,
                 keep_weights: bool = False, base: KeepingStepper | None = None) -> None:
        if base is not None:
            self.stepper = KeepingStepper(gguf, tokenizer, patch_table=patch_table, max_kv=1,
                                          base=base)
        else:
            kind = KeepingStepper if keep_weights else ExecutionStepper
            self.stepper = kind(gguf, tokenizer, patch_table=patch_table, max_kv=1)
        self.model = self.stepper.model
        self.stop = stop
        self.change: Callable[[str, int, np.ndarray], np.ndarray] | None = None
        self.mlp: Callable[[int, np.ndarray, np.ndarray], np.ndarray] | None = None
        self.lengths: list[int] = []
        self._ids: list[list[int]] = []         # the tokens of every prompt so far
        self.states: np.ndarray | None = None   # after the latest layer, all streams of each row
        self.gains: tuple = (np.float32(1.0), np.float32(1.0))
        self._cache: list[dict[int, tuple[np.ndarray, ...]]] = []

    def begin(self, prompts: list[list[int]], on_layer=None,
              scores: bool = True, on_pass=None) -> np.ndarray | None:
        """Run whole prompts (token ids); returns each one's next-token scores.

        ``scores=False`` skips working those out, for callers of ``on_layer``.
        """
        if not prompts or not all(prompts):
            raise ValueError("every prompt needs at least one token")
        self.reset(len(prompts))
        return self.extend(list(range(len(prompts))), prompts, on_layer, scores, on_pass)

    def reset(self, count: int) -> None:
        """Make room for ``count`` new prompts, with nothing read yet."""
        self.lengths = [0] * count
        self._ids = [[] for _ in range(count)]
        self._cache = [{} for _ in range(count)]

    def trim(self, which: int, length: int) -> None:
        """Forget what a prompt holds after its first ``length`` tokens."""
        self.lengths[which] = length
        if self.model.ngram is not None:
            del self._ids[which][length:]
        self._cache[which] = {layer: tuple(a[:, :length] for a in arrays)
                              for layer, arrays in self._cache[which].items()}

    def saw(self, ids: list[int], which: int = 0) -> None:
        """Say which tokens a prompt has, before their streams go :meth:`through`."""
        self._ids[which] = list(ids)

    def embed(self, ids) -> np.ndarray:
        """The embedding of every token, one per row."""
        return np.stack([self.stepper.embed(i) for i in ids])

    def extend(self, which: list[int], new: list[list[int]], on_layer=None,
               scores: bool = True, on_pass=None) -> np.ndarray | None:
        """Append ``new[i]`` to prompt ``which[i]``; returns their next-token scores."""
        model = self.model
        for p, ids in zip(which, new):
            if self.lengths[p] + len(ids) > model.context_length:
                raise ValueError("a prompt is longer than the model's context "
                                 f"({model.context_length} tokens)")
        x = self.embed([i for ids in new for i in ids])
        counts = [len(ids) for ids in new]
        if model.ngram is not None:
            for p, ids in zip(which, new):
                self._ids[p] += ids
        x = self.through(x, which, counts, on_layer, on_pass)
        for p, count in zip(which, counts):
            self.lengths[p] += count
        return self.next_scores(x[np.cumsum(counts) - 1]) if scores else None

    def through(self, x: np.ndarray, which: list[int], counts: list[int], on_layer=None,
                on_pass=None, first: int = 0, end: int | None = None) -> np.ndarray:
        """Send streams through layers ``first`` to ``end`` (not included).

        ``x`` holds ``counts[i]`` new tokens of prompt ``which[i]``, one prompt
        after another. The caller updates ``lengths``.
        """
        model, project = self.model, self._project
        ends = np.cumsum(counts)
        spans = [slice(stop - count, stop) for count, stop in zip(counts, ends)]
        last = ends - 1
        positions = np.concatenate([np.arange(self.lengths[p], self.lengths[p] + count)
                                    for p, count in zip(which, counts)])
        activate = ops.ACTIVATIONS[model.activation]
        if model.streams and x.ndim == 2:
            x = np.repeat(x[:, None], model.streams, axis=1)

        for roles in model.layers[first:end]:
            if self.stop():
                raise Stopped
            if model.ngram is not None and roles.index == model.ngram.layer:
                x = x + self._sequences(x, which, spans)
            h, shares = self._enter(x, roles.attn_norm, roles.attn_mix)
            mixed, attention = (self._linear_heads if roles.is_linear else self._heads)(
                roles, h, which, spans, positions, on_pass is not None)
            if self.change is not None:
                mixed = self.change("head", roles.index, mixed)
            out, attn_gain = self._normed(roles.attn_post_norm,
                                          project(roles.attn_o, mixed.reshape(len(x), -1)))
            if shares is None:
                x = x + out
            else:
                x, attn_gain = streams.add(x, out, shares), attn_gain * shares.mean(
                    axis=1, keepdims=True)

            h, shares = self._enter(x, roles.ffn_norm, roles.ffn_mix)
            if roles.blocks:
                neurons, written = self._experts(roles, h, last if on_layer is not None else None)
            else:
                neurons = project(roles.ffn_up, h)
                neurons = (activate(project(roles.ffn_gate, h)) * neurons if model.ffn_gated
                           else activate(neurons))
                if self.change is not None:
                    neurons = self.change("ffn", roles.index, neurons)
                written = project(roles.ffn_down, neurons)
                neurons = neurons[last]
            if self.mlp is not None:
                written = self.mlp(roles.index, h, written)
            out, ffn_gain = self._normed(roles.ffn_post_norm, written)
            if shares is None:
                x = x + out
            else:
                x, ffn_gain = streams.add(x, out, shares), ffn_gain * shares.mean(
                    axis=1, keepdims=True)
            one = x.mean(axis=1) if model.streams else x        # what everyone else sees
            if self.change is not None:
                changed = self.change("stream", roles.index, one)
                x = x + (changed - one)[:, None] if model.streams else changed
                one = changed
            self.states = x
            if on_layer is not None:
                self.gains = tuple(g if np.ndim(g) == 0 else g[last]
                                   for g in (attn_gain, ffn_gain))
                on_layer(roles.index, neurons, mixed[last], one[last])
            if on_pass is not None:
                on_pass(roles.index, attention, one)
        return x

    def _enter(self, x: np.ndarray, norm: str, mixer: "streams.Mixer | None"):
        """What a part of a layer reads, and how its output is shared among streams."""
        read, eps = self.stepper.read, self.model.norm_eps
        if mixer is None:
            return ops.rms_norm(x, read(norm), eps, axis=-1), None
        if x.ndim == 2:                         # as after the embedding: all streams alike
            x = np.repeat(x[:, None], self.model.streams, axis=1)
        return streams.mix(read, self._project, mixer, x, eps)

    def _sequences(self, x: np.ndarray, which: list[int], spans: list[slice]) -> np.ndarray:
        """What the table of token sequences adds to every row's streams."""
        table, read, out = self.model.ngram, self.stepper.read, np.empty_like(x)
        for p, span in zip(which, spans):
            count = span.stop - span.start
            found = table.lookup(read, self._ids[p], len(self._ids[p]) - count)
            old = self._cache[p].get("sequence")
            out[span], kept = table.apply(read, self._project, found, x[span],
                                          self.model.norm_eps, None if old is None else old[0][0])
            self._cache[p]["sequence"] = (
                kept[None] if old is None else np.concatenate([old[0], kept[None]], axis=1),)
        return out

    def _filtered(self, roles, h: np.ndarray, p: int, seen: int) -> np.ndarray | None:
        """Which tokens the last ones of a prompt may not read (Qwen 4)."""
        raw = self._project(roles.pick_k, h)[None]
        key = ("picks", roles.index)
        if key in self._cache[p]:
            raw = np.concatenate([self._cache[p][key][0], raw], axis=1)
        self._cache[p][key] = (raw,)
        return streams.left_out(
            self.stepper.read, self._project, lambda x, at: ops.rope_apply(
                x, at, *self.stepper.rope(roles.index, seen), style=self.model.rope_style),
            roles, self.model.picks, self.model.norm_eps, h, raw[0])

    def _heads(self, roles, h: np.ndarray, which: list[int], spans: list[slice],
               positions: np.ndarray, wanted: bool):
        """What every head passes on for every row, and its attention if ``wanted``."""
        read, model, project = self.stepper.read, self.model, self._project
        gate = None
        q = project(roles.attn_q, h)
        if roles.gated:
            q, gate = q.reshape(len(h), roles.heads, 2, -1).transpose(2, 0, 1, 3)
        q = q.reshape(-1, roles.heads, roles.head_dim)
        k = project(roles.attn_k, h).reshape(-1, roles.kv_heads, roles.head_dim)
        v = project(roles.attn_v, h).reshape(-1, roles.kv_heads, roles.head_dim)
        if roles.attn_q_norm is not None:
            q = ops.head_norm(q, read(roles.attn_q_norm), model.norm_eps)
        if roles.attn_k_norm is not None:
            k = ops.head_norm(k, read(roles.attn_k_norm), model.norm_eps)
        q, k, v = (a.transpose(1, 0, 2) for a in (q, k, v))     # heads first
        cos, sin = self.stepper.rope(roles.index, int(positions.max()) + 1)
        q = ops.rope_apply(q, positions, cos, sin, style=model.rope_style)
        q = q * model.sharpness(positions)[..., None]
        k = ops.rope_apply(k, positions, cos, sin, style=model.rope_style)
        mixed = np.empty((len(h), roles.heads, roles.head_dim), dtype=np.float32)
        attention = []
        for p, span in zip(which, spans):
            keys, values = k[:, span], v[:, span]
            if roles.index in self._cache[p]:
                old = self._cache[p][roles.index]
                keys = np.concatenate([old[0], keys], axis=1)
                values = np.concatenate([old[1], values], axis=1)
            self._cache[p][roles.index] = (keys, values)
            keys = ops.repeat_kv(keys, model.n_kv_repeat)
            values = ops.repeat_kv(values, model.n_kv_repeat)
            match = q[:, span] @ keys.transpose(0, 2, 1) * np.float32(model.attn_scale)
            match = ops.soft_cap(match, model.attn_cap)
            queries, seen = match.shape[1:]
            future = np.triu(np.ones((queries, seen), dtype=bool), seen - queries + 1)
            if model.is_windowed(roles.index):
                future |= np.tri(queries, seen, seen - queries - model.window, dtype=bool)
            if roles.pick_k is not None:
                hidden = self._filtered(roles, h[span], p, seen)
                if hidden is not None:
                    future |= hidden
            match[:, future] = -np.inf
            weights = ops.softmax(match)
            mixed[span] = (weights @ values).transpose(1, 0, 2)
            if wanted:
                attention.append(weights)
        if gate is not None:
            mixed *= ops.sigmoid(gate)
        return mixed, attention

    def _linear_heads(self, roles, h: np.ndarray, which: list[int], spans: list[slice],
                      positions: np.ndarray, wanted: bool):
        """:meth:`_heads` for a layer with linear attention (:mod:`.linear`)."""
        read, eps = self.stepper.read, self.model.norm_eps
        mixed = np.empty((len(h), roles.heads, roles.head_dim), dtype=np.float32)
        attention = []
        # all prompts at once: these weights are large, and would be decoded for each
        whole = {name: self._project(name, h) for name in
                 (roles.attn_qkv, roles.ssm_beta, roles.ssm_alpha, roles.attn_gate)}
        for p, span in zip(which, spans):
            old = self._cache[p].get(roles.index)
            parts = linear.split(read, lambda name, _: whole[name][span], roles, eps, h[span],
                                 None if old is None else old[2])
            cache = parts.cache if old is None else tuple(
                np.concatenate(pair, axis=1) for pair in zip(old, parts.cache))
            self._cache[p][roles.index] = cache
            keys, values = cache[:2]
            if wanted or parts.q.shape[1] == 1:
                weights = linear.weights(parts.q, keys)
                passed = weights @ values
                attention.append(weights)
            else:
                passed = linear.outputs(parts.q, keys, values)
            mixed[span] = linear.finish(read, roles, eps, passed.transpose(1, 0, 2), parts.gate)
        return mixed, attention

    def _experts(self, roles, h: np.ndarray, last: np.ndarray | None):
        """An expert layer: the neurons of the rows ``last``, and what every row
        writes. All rows' neurons at once can be large (:mod:`.experts`), so they
        are only put together for ``change``."""
        read, model = self.stepper.read, self.model
        activate = ops.ACTIVATIONS[model.activation]
        chosen, shares = experts.route(model, self._project(roles.router, h))
        written = np.zeros_like(h)
        kept = np.arange(len(h)) if self.change is not None else last
        neurons = (None if kept is None
                   else np.zeros((len(kept), roles.width), dtype=np.float32))
        for block in roles.blocks:
            rows, share = experts.shares_of(read, model, roles, block, h, chosen, shares)
            if not len(rows):
                continue
            x = h[rows]
            active = (activate(x @ block.weights(read, "gate").T)
                      * (x @ block.weights(read, "up").T) * share[:, None])
            if kept is not None:
                _, mine, into = np.intersect1d(rows, kept, assume_unique=True,
                                               return_indices=True)
                neurons[into, block.span] = active[mine]
            if self.change is None:
                written[rows] += active @ block.weights(read, "down").T
        if self.change is not None:
            neurons = self.change("ffn", roles.index, neurons)
            for block in roles.blocks:
                active = neurons[:, block.span]
                rows = np.flatnonzero(active.any(axis=1))
                if len(rows):
                    written[rows] += active[rows] @ block.weights(read, "down").T
            neurons = neurons[last] if last is not None else None
        return neurons, written

    def _normed(self, norm: str | None, out: np.ndarray):
        """What reaches the stream of a layer's output, and the gain in that."""
        scale = np.float32(self.model.residual_scale)
        if norm is None:
            return out * scale, scale
        gain = ops.rms_gain(out, self.model.norm_eps) * scale
        return out * gain * self.stepper.read(norm), gain

    def next_scores(self, states: np.ndarray) -> np.ndarray:
        """Next-token scores if the model ended with these states, one per row."""
        model = self.model
        h, _ = self._enter(states, model.output_norm, model.out_mix)
        scores = self._project(model.output or model.token_embd, h, self.stepper.logits_chunk)
        return ops.soft_cap(scores * np.float32(model.logit_scale), model.final_cap)

    def likeliest(self, states: np.ndarray) -> np.ndarray:
        """The top token of :meth:`next_scores` for each row, without holding all
        scores of many rows at once."""
        model = self.model
        tensor = model.output or model.token_embd
        h, _ = self._enter(states, model.output_norm, model.out_mix)
        bias, chunk = self.stepper._bias(tensor), self.stepper.logits_chunk
        best = np.full(len(h), -np.inf, dtype=np.float32)
        token = np.zeros(len(h), dtype=np.int64)
        for start in range(0, self.stepper.gguf.tensor_infos[tensor].shape[0], chunk):
            scores = h @ self.stepper.read(tensor, (slice(start, start + chunk),)).T
            if bias is not None:
                scores = scores + bias[start:start + chunk]
            top = np.argmax(scores, axis=1)
            values = scores[np.arange(len(h)), top]
            better = values > best
            best[better], token[better] = values[better], start + top[better]
        return token

    def _project(self, tensor: str, x: np.ndarray, chunk: int = 0) -> np.ndarray:
        rows = self.stepper.gguf.tensor_infos[tensor].shape[0]
        chunk = chunk or self.stepper.chunk_size
        out = np.empty((len(x), rows), dtype=np.float32)
        for start in range(0, rows, chunk):
            stop = min(start + chunk, rows)
            out[:, start:stop] = x @ self.stepper.read(tensor, (slice(start, stop),)).T
        bias = self.stepper._bias(tensor)
        return out if bias is None else out + bias


def generate(runner: BatchRunner, prompts: list[list[int]], count: int,
             on_step: Callable[[list[list[int]]], None] = lambda written: None,
             ) -> tuple[list[list[int]], np.ndarray]:
    """Continue every prompt by its likeliest tokens, up to ``count`` each.

    Returns the new ids and the scores after each prompt's last own token.
    """
    first = runner.begin(prompts)
    return _continue(runner, first, count, lambda scores: np.argmax(scores, axis=1),
                     on_step), first


def sample(runner: BatchRunner, prompts: list[list[int]], count: int, sampler: "Sampler",
           samples: int) -> list[list[list[int]]]:
    """Continue every prompt ``samples`` times with tokens that ``sampler`` draws.

    Every prompt is read once; its continuations share what was read.
    """
    first = runner.begin(prompts)
    lengths, caches = runner.lengths, runner._cache
    todo = [p for p in range(len(prompts)) for _ in range(samples)]
    out: list[list[list[int]]] = [[] for _ in prompts]
    for start in range(0, len(todo), _TOGETHER):
        mine = todo[start:start + _TOGETHER]
        runner.lengths = [lengths[p] for p in mine]
        runner._cache = [dict(caches[p]) for p in mine]
        for p, ids in zip(mine, _continue(runner, first[mine], count, sampler.pick)):
            out[p].append(ids)
    return out


def _continue(runner: BatchRunner, scores: np.ndarray, count: int, choose,
              on_step=lambda written: None) -> list[list[int]]:
    written: list[list[int]] = [[] for _ in scores]
    active = list(range(len(scores)))
    for step in range(count):
        going = [(p, int(i)) for p, i in zip(active, choose(scores))
                 if int(i) != runner.stepper.tokenizer.eos_token_id]
        for p, i in going:
            written[p].append(i)
        on_step(written)
        if not going or step == count - 1:
            break
        active = [p for p, _ in going]
        scores = runner.extend(active, [[i] for _, i in going])
    return written
