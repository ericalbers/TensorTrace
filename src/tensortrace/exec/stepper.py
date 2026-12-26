"""ExecutionStepper — coroutine-based executor.

The stepper is a generator that yields one
:class:`~tensortrace.exec.events.StepEvent` per primitive operation of a
token's forward pass. It is deliberately single-threaded and slow: every
matrix-vector product reads its weights in row chunks, and every read goes
through :meth:`ExecutionStepper.read` — the single choke point where
the patch table substitutes edit overrides after dequantization.

Execution model (Llama, Qwen, Gemma and Granite families, dense or with experts):

    embed -> per layer:
        attn: rms_norm -> q/k/v proj (+bias) -> RoPE -> KV cache ->
              scores -> softmax -> value agg -> out proj (+bias) -> residual
        ffn:  rms_norm -> (dense: gate*up -> silu -> down
                           | MoE: router -> the same in the top-k experts) -> residual
    -> output rms_norm -> logits

Gemma 2 and 3 normalize what attention and the FFN produced (POST_NORM) before
adding it to the residual.
"""

from __future__ import annotations

from functools import cached_property
from typing import TYPE_CHECKING, Any, Iterator

import numpy as np
from numpy.typing import NDArray

from tensortrace.gguf import GGUFFile
from tensortrace.gguf.tensors import normalize_index

from . import experts, linear, ops, streams, support
from .events import ExecPoint, OpType, StepEvent
from .model import LayerRoles, ModelDesc
from .tokenizer import Tokenizer

if TYPE_CHECKING:
    from .breakpoints import Breakpoint, BreakpointManager
    from .sampling import Sampler
    from .weights import WeightCache

Float32Array = NDArray[np.float32]

_EXPANDABLE_OPS = {
    OpType.ATTN_QKV_PROJ,
    OpType.ATTN_OUT_PROJ,
    OpType.FFN_GATE,
    OpType.FFN_UP,
    OpType.FFN_DOWN,
    OpType.ROUTER,
    OpType.LOGITS,
}


class ExecutionStepper:
    """Coroutine-based executor: yields after every primitive operation.

    See ARCHITECTURE.md Appendix A.4 for the contract. ``read()`` is the only
    path by which an operation obtains tensor values; it dequantizes and then
    applies the (optional) patch table — the choke point that makes edits
    exact and uniform.
    """

    def __init__(
        self,
        gguf: GGUFFile,
        tokenizer: Tokenizer,
        patch_table: Any | None = None,
        *,
        chunk_size: int = 2048,
        logits_chunk: int = 4096,
        max_kv: int = 8192,
        rule_engine: Any | None = None,
        finite_check: bool = True,
        divergence_threshold: float | None = None,
        weights: "WeightCache | None" = None,
    ) -> None:
        self.gguf = gguf
        self.tokenizer = tokenizer
        self.patch_table = patch_table
        self.weights = weights      # keeps decoded weights; None decodes every time
        self.rule_engine = rule_engine
        self.sampler: "Sampler | None" = None     # draws new tokens; None takes the likeliest
        self.finite_check = finite_check
        self.divergence_threshold = divergence_threshold
        self.divergence_events: list = []
        self.diverged_layers: set[int] = set()
        self.model = ModelDesc.from_gguf(gguf)
        support.check(self.model, gguf)
        if patch_table is not None:
            patch_table.bind(self.edit_targets)
        self.chunk_size = chunk_size
        self.logits_chunk = logits_chunk
        # Preallocating the full context length can be gigabytes (e.g. Qwen3's
        # 40960 * 28 layers); cap the cache at max_kv tokens for the debugger.
        self._kv_capacity = min(int(max_kv), max(1, self.model.context_length))

        self._activate = ops.ACTIVATIONS[self.model.activation]
        self._rope_tables: dict[bool, tuple[Float32Array, Float32Array]] = {}

        self._kv: dict[int, tuple[Float32Array, ...]] = {}
        self._kv_len = 0
        self._reset_kv()

        # Pull-model state (step_over / step_into / step_out).
        self._iter: Iterator[StepEvent] | None = None
        self._current: StepEvent | None = None
        self._token_pos = 0
        self._residual: Float32Array | None = None
        self._logits: Float32Array | None = None
        self.token_ids: list[int] = []
        # Per-op context for step_into: tensor name + input vector + output rows.
        self._proj_ctx: dict[OpType, tuple[str, Float32Array, int]] = {}

    def rope(self, layer: int, n_positions: int) -> tuple[Float32Array, Float32Array]:
        """The rotation tables of a layer, for at least ``n_positions`` tokens."""
        model = self.model
        own = model.is_windowed(layer) and model.window_rope is not None
        table = self._rope_tables.get(own)
        if table is None or len(table[0]) < n_positions:
            theta, stretch = (model.window_rope if own
                              else (model.rope_theta, model.rope_stretch))
            size = max(256, n_positions, 2 * len(table[0]) if table else 0)
            factors = self.read(model.rope_freqs) if model.rope_freqs else None
            table = ops.rope_table(theta, model.rope_dim, size, stretch, factors, model.yarn,
                                   model.rope_size)
            self._rope_tables[own] = table
        return table

    def embed(self, token_id: int) -> Float32Array:
        """A token's vector, as it enters the stream."""
        row = self.read(self.model.token_embd, (int(token_id),)).reshape(-1)
        return row if self.model.embed_scale == 1.0 else row * np.float32(self.model.embed_scale)

    @cached_property
    def edit_targets(self) -> dict[str, tuple[int, ...]]:
        """Everything an edit can name, with its shape: the weights, and the
        streams that :meth:`write` and :meth:`_attend` handle."""
        model, infos = self.model, self.gguf.tensor_infos
        found = {name: tuple(info.shape) for name, info in infos.items()}
        found["residual"] = (model.hidden_dim,)
        for lr in model.layers:
            act = f"act.blk.{lr.index}"
            found[f"{act}.residual"] = (model.hidden_dim,)
            found[f"{act}.head"] = (lr.heads, lr.head_dim)
            found[f"{act}.attention"] = (lr.heads, model.context_length)
            found[f"{act}.ffn"] = (lr.width or infos[lr.ffn_down].shape[1],)
        return found

    # ------------------------------------------------------------------ state

    @property
    def current_event(self) -> StepEvent | None:
        return self._current

    @property
    def residual(self) -> Float32Array | None:
        return None if self._residual is None else self._residual.copy()

    @property
    def logits(self) -> Float32Array | None:
        return None if self._logits is None else self._logits.copy()

    @property
    def kv_length(self) -> int:
        return self._kv_len

    @property
    def kv_capacity(self) -> int:
        """The most tokens one run can hold."""
        return self._kv_capacity

    def _reset_kv(self) -> None:
        n_ctx = self._kv_capacity

        def room(*sizes: tuple[int, int]) -> tuple[Float32Array, ...]:
            return tuple(np.zeros((first, n_ctx, last), dtype=np.float32) for first, last in sizes)

        model = self.model

        def extra(lr: LayerRoles) -> tuple[Float32Array, ...]:
            if model.ngram is not None and lr.index == model.ngram.layer:
                return room((1, model.streams * model.hidden_dim))
            return room((1, model.picks.size)) if lr.pick_k else ()

        self._kv = {
            lr.index: room((lr.heads, lr.head_dim + 2), (lr.heads, lr.head_dim),
                           (1, self.gguf.tensor_infos[lr.attn_qkv].shape[0]))
            + extra(lr)
            if lr.is_linear else room((lr.kv_heads, lr.head_dim), (lr.kv_heads, lr.head_dim))
            + extra(lr)
            for lr in self.model.layers
        }
        self._kv_len = 0
        self.token_ids = []

    # ----------------------------------------------------- checkpoint / replay

    def snapshot(self, created_at=None, note: str = ""):
        """Capture the full executor state (see :mod:`.checkpoint`)."""
        from .checkpoint import snapshot as _snapshot
        return _snapshot(self, created_at=created_at, note=note)

    def restore(self, checkpoint) -> None:
        from .checkpoint import restore as _restore
        _restore(self, checkpoint)

    def resume(self, max_new_tokens: int = 1) -> Iterator[StepEvent]:
        """Greedy generation from the current state, expiring and rule-hooked."""
        from .checkpoint import resume_stream
        for ev in resume_stream(self, max_new_tokens):
            self._before_event(ev)
            yield ev
            self._after_event(ev)

    def replay(self, checkpoint, max_new_tokens: int = 1) -> Iterator[StepEvent]:
        """Restore a checkpoint and resume from it (branch replay)."""
        from .checkpoint import replay as _replay
        for ev in _replay(self, checkpoint, max_new_tokens):
            self._before_event(ev)
            yield ev
            self._after_event(ev)

    def _before_event(self, ev: StepEvent) -> None:
        """Pre-yield safety checks: NaN/Inf halt + divergence tracking."""
        if self.finite_check:
            from tensortrace.util.finite import check_event
            check_event(ev)
        if (self.divergence_threshold is not None
                and ev.point.op == OpType.RESIDUAL_ADD and ev.values is not None):
            from tensortrace.util.finite import DivergenceEvent, residual_norm
            norm = residual_norm(ev.values)
            if norm > self.divergence_threshold:
                self.divergence_events.append(
                    DivergenceEvent(layer=ev.point.layer, norm=norm,
                                    token_pos=ev.point.token_pos))
                self.diverged_layers.add(ev.point.layer)

    def _after_event(self, ev: StepEvent) -> None:
        """Post-yield housekeeping: lifetime expiry, then conditional rules."""
        if self.patch_table is not None:
            self.patch_table.expire(ev.point)
        if self.rule_engine is not None:
            for record in self.rule_engine.check(ev):
                if self.patch_table is not None:
                    self.patch_table.put(record)

    # ------------------------------------------------------------ read path

    def read(self, tensor: str, index=None) -> Float32Array:
        """The single read choke point.

        Dequantizes the requested slice (a no-op slice-wise for full-precision
        tensors), then — if a patch table is attached — applies edit overrides
        via ``patch_table.apply(tensor, values, index)``. Every operation in
        this class obtains its inputs through here.

        The index handed to ``apply`` is padded with trailing full slices to
        the *values* rank: edit records are addressed in full tensor
        coordinates, while reads such as ``(row,)`` return a 2-D array.
        Baked blocks (Part II §10.1) substitute their re-quantized bytes
        before dequantization — the file itself is never modified.
        """
        if tensor in self.model.joined:
            return self.join(tensor, index)
        if self.weights is not None:
            values = self.weights.read(tensor, index)
        else:
            values = self.gguf.tensor(tensor).dequantize(index)
        if self.patch_table is not None:
            baked = self.patch_table.baked_bytes(tensor)
            if baked:
                from tensortrace.gguf.tensors import dequantize_with_blocks
                values = dequantize_with_blocks(self.gguf, tensor, index, baked)
            if not isinstance(index, tuple):
                full: tuple = (index,) if index is not None else ()
            else:
                full = index
            if len(full) < values.ndim:
                full = full + (slice(None),) * (values.ndim - len(full))
            values = self.patch_table.apply(tensor, values, full)
        return values

    def join(self, tensor: str, index=None, active: Float32Array | None = None) -> Float32Array:
        """:meth:`read` for the joined weights of an expert layer (:mod:`.experts`)."""
        roles, kind = self.model.joined[tensor]
        slices = normalize_index(index, self.shape(tensor))[0]
        return experts.join(self.read, roles.blocks, kind, slices, active)

    def shape(self, tensor: str) -> tuple[int, ...]:
        """A tensor's shape, also for the joined weights of an expert layer."""
        if tensor not in self.model.joined:
            return tuple(self.gguf.tensor_infos[tensor].shape)
        roles, kind = self.model.joined[tensor]
        size = (roles.width, self.model.hidden_dim)
        return size[::-1] if kind == "down" else size

    def row(self, tensor: str, row: int, active: Float32Array | None = None) -> Float32Array:
        """One row; ``active`` is what it will be multiplied by, if that is known."""
        index = (slice(row, row + 1),)
        if active is not None and tensor in self.model.joined:
            return self.join(tensor, index, active).reshape(-1)
        return self.read(tensor, index).reshape(-1)

    def write(self, tensor: str, values: Float32Array,
              layer: int | None = None) -> Float32Array:
        """The single activation-write choke point.

        FREEZE records pin channels to their saved value; SET/ZERO/SCALE/
        ADD/CLAMP records on the stream (phase 9 ablation projections,
        tamped activations) are applied here. ``layer`` lets dynamic records
        choose per-layer payloads. All weight edits flow through :meth:`read`.

        Streams: ``residual`` (every write, in every layer) and, for edits of
        one object in one layer, ``act.blk.N.residual`` (the stream leaving
        layer N), ``act.blk.N.ffn`` (its neurons) and
        ``act.blk.N.head`` (heads x head_dim, before the output projection).
        """
        if self.patch_table is not None:
            return self.patch_table.apply_write(tensor, values, layer=layer)
        return values

    def _attend(self, layer: int, scores: Float32Array) -> Float32Array:
        """Attention shares, with masked tokens left out (MASK edits).

        The rest of a head's attention is shared among what it may still read;
        a head with nothing left reads nothing.
        """
        beyond = scores.shape[-1] - self.model.window
        if self.model.is_windowed(layer) and beyond > 0:
            scores = scores.copy()
            scores[:, :beyond] = -np.inf
        if self.patch_table is None:
            return ops.softmax(scores)
        masked = self.patch_table.mask_attention(layer, scores)
        blind = np.isneginf(masked).all(axis=-1)
        if blind.any():
            masked[blind] = 0.0
        probs = ops.softmax(masked)
        probs[blind] = 0.0
        return probs

    def _matvec(self, weight_name: str, x: Float32Array) -> Float32Array:
        """``W @ x`` with W read in row chunks (each through the choke point)."""
        info = self.gguf.tensor_infos[weight_name]
        out_rows = info.shape[0]
        y = np.empty(out_rows, dtype=np.float32)
        for r0 in range(0, out_rows, self.chunk_size):
            r1 = min(r0 + self.chunk_size, out_rows)
            w = self.read(weight_name, (slice(r0, r1),))
            y[r0:r1] = w @ x
        return y

    def _bias(self, weight_name: str) -> Float32Array | None:
        candidate = weight_name.replace(".weight", ".bias")
        if candidate != weight_name and candidate in self.gguf.tensor_infos:
            return self.read(candidate)
        return None

    def _proj(self, weight_name: str, x: Float32Array, op: OpType,
              event_tensor: str | None = None) -> Float32Array:
        """One projection step: chunked matvec + optional bias, with event context."""
        y = self._matvec(weight_name, x)
        bias = self._bias(weight_name)
        if bias is not None:
            y = y + bias
        self._proj_ctx[op] = (weight_name, x, y.shape[0])
        return y

    def _logits_proj(self, h: Float32Array) -> Float32Array:
        """Output projection in vocab-sized row chunks (bounds memory)."""
        out_name = self.model.output or self.model.token_embd
        vocab = self.gguf.tensor_infos[out_name].shape[0]
        logits = np.empty(vocab, dtype=np.float32)
        for r0 in range(0, vocab, self.logits_chunk):
            r1 = min(r0 + self.logits_chunk, vocab)
            w = self.read(out_name, (slice(r0, r1),))
            logits[r0:r1] = w @ h
        return ops.soft_cap(logits * np.float32(self.model.logit_scale), self.model.final_cap)

    # ------------------------------------------------------------ execution

    def run(self, prompt: str, max_new_tokens: int = 0) -> Iterator[StepEvent]:
        """Full forward pass(es) as a stream of StepEvents.

        Yields every primitive operation for every prompt token, then generates
        (by the likeliest token, or as ``sampler`` draws) up to ``max_new_tokens`` more (0 = prompt only), stopping at
        EOS when generation is enabled.
        """
        ids = self.tokenizer.encode(prompt)
        if not ids:
            raise ValueError("tokenizer produced no tokens for the prompt")
        if max(ids) >= self.model.vocab_size:
            raise ValueError(
                f"token id {max(ids)} out of range for vocab size {self.model.vocab_size}"
            )

        for ev in self._run_stream(ids, max_new_tokens):
            self._before_event(ev)
            yield ev
            # Expiry AFTER the yield: an edit created while paused at P stays
            # alive through the next operation (yielded at Q) and dies once
            # execution moves past Q (Part II section 10.2). Conditional
            # tamp rules fire here too (phase 9 side-effect edits).
            self._after_event(ev)

    def _run_stream(self, ids: list[int], max_new_tokens: int) -> Iterator[StepEvent]:
        self._reset_kv()
        for token_idx, token_id in enumerate(ids):
            yield from self._forward_token(token_id, position=token_idx, token_idx=token_idx)

        for _ in range(max_new_tokens):
            assert self._logits is not None
            next_id = self.next_token()
            if next_id == self.tokenizer.eos_token_id:
                break
            position = self._kv_len
            yield from self._forward_token(next_id, position=position, token_idx=position)

    def next_token(self) -> int:
        """The token that follows, from the scores of the last one."""
        if self.sampler is None:
            return int(np.argmax(self._logits))
        return int(self.sampler.pick(self._logits[None])[0])

    def start(self, prompt: str, max_new_tokens: int = 0) -> None:
        """Begin an interactive session; advance with step_over/into/out."""
        self._iter = self.run(prompt, max_new_tokens=max_new_tokens)
        self._current = None

    def step_over(self) -> StepEvent | None:
        """Execute one primitive operation; returns its event, or None at end."""
        if self._iter is None:
            raise RuntimeError("call start(prompt) before stepping")
        try:
            self._current = next(self._iter)
            return self._current
        except StopIteration:
            self._current = None
            return None

    def step_into(self) -> list[StepEvent]:
        """Expand the *next* operation into sub-events where possible.

        Projection-like operations are decomposed into row-chunk sub-events
        (the analogue of stepping into a matmul); non-expandable operations
        return their own event as a single-element list.
        """
        ev = self.step_over()
        if ev is None:
            return []
        sub = self._expand(ev)
        return sub if sub else [ev]

    def step_out(self) -> StepEvent | None:
        """Skip the remainder of the current layer; return the first event of
        the next layer (or None if the stream ends)."""
        if self._current is None:
            ev = self.step_over()
            if ev is None:
                return None
        else:
            ev = self._current
        current_layer = ev.point.layer
        while True:
            nxt = self.step_over()
            if nxt is None:
                return None
            if nxt.point.layer != current_layer:
                return nxt

    def continue_until(self, breakpoints: "BreakpointManager | Breakpoint") -> StepEvent | None:
        """Run until a breakpoint matches; returns the event that hit it.

        ``breakpoints`` is a :class:`~tensortrace.exec.breakpoints.Breakpoint`
        or a :class:`BreakpointManager`. The stream must have been started
        with :meth:`start` first.
        """
        from .breakpoints import Breakpoint, BreakpointManager

        if isinstance(breakpoints, Breakpoint):
            manager = BreakpointManager([breakpoints])
        else:
            manager = breakpoints
        while True:
            ev = self.step_over()
            if ev is None:
                return None
            if manager.check(ev) is not None:
                return ev

    def _expand(self, ev: StepEvent) -> list[StepEvent]:
        if ev.point.op not in _EXPANDABLE_OPS:
            return []
        ctx = self._proj_ctx.get(ev.point.op)
        if ctx is None:
            return []
        tensor_name, x, out_rows = ctx
        rows = 32 if self.gguf.tensor_infos[tensor_name].is_quantized else 16
        if out_rows > 1 and rows >= out_rows:
            rows = max(1, out_rows // 2)  # always decompose when there is room
        sub: list[StepEvent] = []
        for r0 in range(0, out_rows, rows):
            r1 = min(r0 + rows, out_rows)
            w = self.read(tensor_name, (slice(r0, r1),))
            values = (w @ x).astype(np.float32)
            sub.append(StepEvent(point=ev.point, tensor=tensor_name, values=values))
        return sub

    # ------------------------------------------------------ per-token forward

    def _forward_token(self, token_id: int, position: int, token_idx: int) -> Iterator[StepEvent]:
        model = self.model
        if self._kv_len >= self._kv_capacity:
            raise ValueError(f"the text is longer than the {self._kv_capacity} tokens that fit")
        self.token_ids.append(token_id)

        x = self.embed(token_id)
        yield StepEvent(ExecPoint(-1, OpType.EMBED_LOOKUP, token_idx), model.token_embd,
                        values=x.copy())

        if model.streams:
            x = np.repeat(x[None], model.streams, axis=0)
        for lr in model.layers:
            if model.ngram is not None and lr.index == model.ngram.layer:
                more = self._sequence(x)
                x = x + more
                yield StepEvent(ExecPoint(lr.index, OpType.SEQUENCE_ADD, token_idx),
                                model.ngram.table, values=more.mean(axis=0))
            # ---- attention ----
            h, shares = self._enter(x, lr.attn_norm, lr.attn_mix)
            yield StepEvent(ExecPoint(lr.index, OpType.LAYERNORM, token_idx),
                            lr.attn_norm, values=h.copy())

            attn = yield from (self._linear_heads if lr.is_linear else self._heads)(
                lr, h, position, token_idx)
            attn_out = self._proj(lr.attn_o, attn.reshape(-1), OpType.ATTN_OUT_PROJ)
            yield StepEvent(ExecPoint(lr.index, OpType.ATTN_OUT_PROJ, token_idx),
                            lr.attn_o, values=attn_out.copy())
            if lr.attn_post_norm is not None:
                attn_out = ops.rms_norm(attn_out, self.read(lr.attn_post_norm), model.norm_eps)
                yield StepEvent(ExecPoint(lr.index, OpType.POST_NORM, token_idx),
                                lr.attn_post_norm, values=attn_out.copy())

            x = self._write_stream("residual", self._add(x, attn_out, shares), lr.index)
            yield StepEvent(ExecPoint(lr.index, OpType.RESIDUAL_ADD, token_idx),
                            lr.attn_o, values=self._one(x))

            # ---- feed-forward ----
            h, shares = self._enter(x, lr.ffn_norm, lr.ffn_mix)
            yield StepEvent(ExecPoint(lr.index, OpType.LAYERNORM, token_idx),
                            lr.ffn_norm, values=h.copy())

            ffn_out = yield from self._forward_ffn(lr, h, token_idx)
            if lr.ffn_post_norm is not None:
                ffn_out = ops.rms_norm(ffn_out, self.read(lr.ffn_post_norm), model.norm_eps)
                yield StepEvent(ExecPoint(lr.index, OpType.POST_NORM, token_idx),
                                lr.ffn_post_norm, values=ffn_out.copy())
            x = self._write_stream("residual", self._add(x, ffn_out, shares), lr.index)
            x = self._write_stream(f"act.blk.{lr.index}.residual", x, lr.index)
            yield StepEvent(ExecPoint(lr.index, OpType.RESIDUAL_ADD, token_idx),
                            lr.ffn_norm, values=self._one(x))

        self._kv_len += 1
        self._residual = self._one(x)

        # ---- output ----
        h, _ = self._enter(x, model.output_norm, model.out_mix)
        yield StepEvent(ExecPoint(model.n_layers, OpType.LAYERNORM, token_idx),
                        model.output_norm, values=h.copy())

        logits = self._logits_proj(h)
        self._logits = logits
        self._proj_ctx[OpType.LOGITS] = (model.output or model.token_embd, h, logits.shape[0])
        yield StepEvent(ExecPoint(model.n_layers, OpType.LOGITS, token_idx),
                        model.output or model.token_embd, values=logits.copy())

    # The stream between the layers is a vector, or several side by side
    # (:mod:`.streams`). Events and edits see their average; an edit of it moves
    # all of them alike.

    def _enter(self, x: Float32Array, norm: str, mixer: "streams.Mixer | None"
               ) -> tuple[Float32Array, Float32Array | None]:
        """What a part of a layer reads, and how its output is shared out."""
        if mixer is None:
            return ops.rms_norm(x, self.read(norm), self.model.norm_eps), None
        h, shares = streams.mix(self.read, self._rows, mixer, x[None], self.model.norm_eps)
        return h[0], None if shares is None else shares[0]

    def _add(self, x: Float32Array, out: Float32Array, shares: Float32Array | None
             ) -> Float32Array:
        if shares is None:
            return (x + out * np.float32(self.model.residual_scale)).astype(np.float32)
        return streams.add(x[None], out[None], shares[None])[0]

    def _one(self, x: Float32Array) -> Float32Array:
        return x.mean(axis=0) if self.model.streams else x.copy()

    def _write_stream(self, name: str, x: Float32Array, layer: int) -> Float32Array:
        if not self.model.streams:
            return self.write(name, x, layer=layer)
        if self.patch_table is None:
            return x
        one = x.mean(axis=0)
        return x + (self.write(name, one.copy(), layer=layer) - one)

    def _rows(self, name: str, x: Float32Array) -> Float32Array:
        """:meth:`_matvec` for a single row, as :mod:`.streams` wants it."""
        return self._matvec(name, x[0])[None]

    def project(self, name: str, x: Float32Array) -> Float32Array:
        """Many rows times a small matrix, with its bias. Nothing else sees it."""
        bias = self._bias(name)
        out = x @ self.read(name).T
        return out if bias is None else out + bias

    def _sequence(self, x: Float32Array) -> Float32Array:
        """What the table of token sequences adds to the streams."""
        table, seen = self.model.ngram, self._kv_len
        past = self._kv[table.layer][-1][0]
        found = table.lookup(self.read, self.token_ids, len(self.token_ids) - 1)
        more, kept = table.apply(self.read, self._rows, found, x[None], self.model.norm_eps,
                                 past[max(0, seen - table.reach):seen])
        past[seen] = kept[0]
        return more[0]

    def _heads(self, lr: LayerRoles, h: Float32Array, position: int,
               token_idx: int) -> Iterator[StepEvent]:
        """Ordinary attention; returns what each head passes on."""
        model = self.model
        q = self._proj(lr.attn_q, h, OpType.ATTN_QKV_PROJ)
        k = self._proj(lr.attn_k, h, OpType.ATTN_QKV_PROJ)
        v = self._proj(lr.attn_v, h, OpType.ATTN_QKV_PROJ)
        yield StepEvent(ExecPoint(lr.index, OpType.ATTN_QKV_PROJ, token_idx),
                        lr.attn_q, values=q.copy())

        gate = None
        if lr.gated:            # half of what is projected gates the head's output
            q, gate = q.reshape(lr.heads, 2, lr.head_dim).transpose(1, 0, 2)
        q = q.reshape(lr.heads, lr.head_dim)
        k = k.reshape(lr.kv_heads, lr.head_dim)
        # Q/K RMSNorm before RoPE: per head in Qwen3, over all heads in OLMoE.
        if lr.attn_q_norm is not None:
            q = ops.head_norm(q, self.read(lr.attn_q_norm), model.norm_eps)
        if lr.attn_k_norm is not None:
            k = ops.head_norm(k, self.read(lr.attn_k_norm), model.norm_eps)

        # RoPE pairing layout: Llama interleaves adjacent pairs; the Qwen
        # and Gemma families use the split-half (neox) layout.
        cos, sin = self.rope(lr.index, position + 1)
        q = ops.rope_apply(q, position, cos, sin, style=model.rope_style)
        q = q * model.sharpness(position)
        k = ops.rope_apply(k, position, cos, sin, style=model.rope_style)
        v = v.reshape(lr.kv_heads, lr.head_dim)

        k_cache, v_cache = self._kv[lr.index][:2]
        k_cache[:, self._kv_len] = k
        v_cache[:, self._kv_len] = v

        n_pos = self._kv_len + 1
        k_rep = ops.repeat_kv(k_cache[:, :n_pos], model.n_kv_repeat)
        scores = ops.soft_cap(ops.attention_scores(q, k_rep, model.attn_scale),
                              model.attn_cap)
        yield StepEvent(ExecPoint(lr.index, OpType.ATTN_SCORES, token_idx),
                        lr.attn_q, values=scores.copy(), attention_weights=scores.copy())

        if lr.pick_k is not None:
            raw = self._kv[lr.index][2][0]
            raw[self._kv_len] = self._matvec(lr.pick_k, h)
            hidden = streams.left_out(
                self.read, self._rows, lambda x, at: ops.rope_apply(
                    x, at, *self.rope(lr.index, n_pos), style=model.rope_style),
                lr, model.picks, model.norm_eps, h[None], raw[:n_pos])
            if hidden is not None:
                scores = np.where(hidden[0], -np.inf, scores).astype(np.float32)
        probs = self._attend(lr.index, scores)
        yield StepEvent(ExecPoint(lr.index, OpType.ATTN_SOFTMAX, token_idx),
                        lr.attn_q, attention_weights=probs.copy())

        values = ops.repeat_kv(v_cache[:, :n_pos], model.n_kv_repeat)
        attn = np.einsum("hp,hpd->hd", probs, values)
        if gate is not None:
            attn = attn * ops.sigmoid(gate)
        attn = self.write(f"act.blk.{lr.index}.head", attn, layer=lr.index)
        yield StepEvent(ExecPoint(lr.index, OpType.ATTN_VALUE_AGG, token_idx),
                        lr.attn_v, values=attn.copy())
        return attn

    def _linear_heads(self, lr: LayerRoles, h: Float32Array, position: int,
                      token_idx: int) -> Iterator[StepEvent]:
        """Linear attention (:mod:`.linear`), as the weights that it amounts to."""
        model, seen = self.model, self._kv_len
        caches = self._kv[lr.index]
        # stepping into the projection shows the matrix of queries, keys and values
        parts = linear.split(
            self.read, lambda name, x: self._proj(name, x[0], OpType.ATTN_QKV_PROJ)[None],
            lr, model.norm_eps, h[None], caches[2][:, max(0, seen - 8):seen])
        self._proj_ctx[OpType.ATTN_QKV_PROJ] = (lr.attn_qkv, h, parts.raw.shape[-1])
        yield StepEvent(ExecPoint(lr.index, OpType.ATTN_QKV_PROJ, token_idx),
                        lr.attn_qkv, values=parts.raw[0, 0].copy())
        for cache, new in zip(caches, parts.cache):
            cache[:, seen] = new[:, 0]
        weights = linear.weights(parts.q, caches[0][:, :seen + 1])[:, 0]
        if self.patch_table is not None:
            weights[np.isneginf(self.patch_table.mask_attention(lr.index, weights))] = 0.0
        yield StepEvent(ExecPoint(lr.index, OpType.ATTN_LINEAR, token_idx),
                        lr.attn_qkv, attention_weights=weights.copy())
        mixed = np.einsum("hp,hpd->hd", weights, caches[1][:, :seen + 1])
        attn = linear.finish(self.read, lr, model.norm_eps, mixed, parts.gate[0])
        attn = self.write(f"act.blk.{lr.index}.head", attn, layer=lr.index)
        yield StepEvent(ExecPoint(lr.index, OpType.ATTN_VALUE_AGG, token_idx),
                        lr.attn_qkv, values=attn.copy())
        return attn

    def _forward_ffn(self, lr: LayerRoles, h: Float32Array, token_idx: int) -> Iterator[StepEvent]:
        model = self.model
        if lr.is_moe:
            out = yield from self._forward_moe(lr, h, token_idx)
            return out

        if model.ffn_gated:
            g = self._proj(lr.ffn_gate, h, OpType.FFN_GATE)
            yield StepEvent(ExecPoint(lr.index, OpType.FFN_GATE, token_idx),
                            lr.ffn_gate, values=g.copy())
            u = self._proj(lr.ffn_up, h, OpType.FFN_UP)
            yield StepEvent(ExecPoint(lr.index, OpType.FFN_UP, token_idx),
                            lr.ffn_up, values=u.copy())
            a = (self._activate(g) * u).astype(np.float32)
            a = self.write(f"act.blk.{lr.index}.ffn", a, layer=lr.index)
            yield StepEvent(ExecPoint(lr.index, OpType.ACTIVATION, token_idx),
                            lr.ffn_gate, values=a.copy())
        else:
            u = self._proj(lr.ffn_up, h, OpType.FFN_UP)
            yield StepEvent(ExecPoint(lr.index, OpType.FFN_UP, token_idx),
                            lr.ffn_up, values=u.copy())
            a = self.write(f"act.blk.{lr.index}.ffn", self._activate(u), layer=lr.index)
            yield StepEvent(ExecPoint(lr.index, OpType.ACTIVATION, token_idx),
                            lr.ffn_up, values=a.copy())

        d = self._proj(lr.ffn_down, a, OpType.FFN_DOWN)
        yield StepEvent(ExecPoint(lr.index, OpType.FFN_DOWN, token_idx),
                        lr.ffn_down, values=d.copy())
        return d

    def _forward_moe(self, lr: LayerRoles, h: Float32Array, token_idx: int) -> Iterator[StepEvent]:
        """The experts that the router picks, as one row of neurons.

        The row holds every expert's neurons (:mod:`.experts`); those of the
        experts that were not picked are zero. From ``ACTIVATION`` on, each
        neuron is already multiplied by its expert's share.
        """
        for op in (OpType.FFN_GATE, OpType.FFN_UP, OpType.FFN_DOWN):
            self._proj_ctx.pop(op, None)        # nothing single to step into
        scores = self._proj(lr.router, h, OpType.ROUTER)
        chosen, shares = experts.route(self.model, scores[None])
        yield StepEvent(ExecPoint(lr.index, OpType.ROUTER, token_idx),
                        lr.router, values=scores.copy(), router_logits=scores.copy(),
                        selected_experts=tuple(int(e) for e in chosen[0]))

        gates, ups, neurons = (np.zeros(lr.width, dtype=np.float32) for _ in range(3))
        for block in lr.blocks:
            rows, share = experts.shares_of(self.read, self.model, lr, block, h[None],
                                            chosen, shares)
            if not len(rows):
                continue
            gates[block.span] = block.weights(self.read, "gate") @ h
            ups[block.span] = block.weights(self.read, "up") @ h
            neurons[block.span] = (self._activate(gates[block.span]) * ups[block.span]
                                   * share[0])
        first = lr.blocks[0]
        yield StepEvent(ExecPoint(lr.index, OpType.FFN_GATE, token_idx), first.gate, values=gates)
        yield StepEvent(ExecPoint(lr.index, OpType.FFN_UP, token_idx), first.up, values=ups)
        neurons = self.write(f"act.blk.{lr.index}.ffn", neurons, layer=lr.index)
        yield StepEvent(ExecPoint(lr.index, OpType.ACTIVATION, token_idx),
                        first.gate, values=neurons.copy())
        out = np.zeros(self.model.hidden_dim, dtype=np.float32)
        for block in lr.blocks:
            if neurons[block.span].any():
                out += block.weights(self.read, "down") @ neurons[block.span]
        yield StepEvent(ExecPoint(lr.index, OpType.FFN_DOWN, token_idx),
                        first.down, values=out.copy())
        return out
