"""A model as text: ``tensortrace describe``."""

from __future__ import annotations

from dataclasses import fields
from typing import TYPE_CHECKING, Iterator

from .roles import LayerRoles, Role
from .streams import Mixer

if TYPE_CHECKING:
    from .model import ModelDesc


def describe(model: "ModelDesc") -> str:
    linear = [lr for lr in model.layers if lr.is_linear]
    lines = [
        f"architecture:   {model.architecture}",
        f"layers:         {model.n_layers}",
        f"heads:          {model.n_heads} (kv: {model.n_kv_heads}, head_dim: {model.head_dim})",
        *([f"linear layers:  {len(linear)} of {model.n_layers} "
           f"(heads: {linear[0].heads}, head_dim: {linear[0].head_dim})"] if linear else []),
        f"hidden:         {model.hidden_dim}"
        + (f" in {model.streams} parallel streams" if model.streams else ""),
        *([f"sequence table: up to {model.ngram.longest} tokens, before layer "
           f"{model.ngram.layer}"] if model.ngram else []),
        *([f"attention reads: at most {model.picks.most} blocks of {model.picks.block} tokens"]
          if model.picks else []),
        f"ffn:            {model.intermediate_dim}"
        + (" (gated)" if model.ffn_gated else " (non-gated)")
        + (f", experts {model.n_experts_used}/{model.n_experts}" if model.n_experts else ""),
        f"vocab:          {model.vocab_size}",
        f"context:        {model.context_length}",
        f"rope theta:     {model.rope_theta}",
        f"norm eps:       {model.norm_eps}",
        f"activation:     {model.activation}",
        *([f"window:         {model.window} tokens in {sum(model.windowed)} of "
           f"{model.n_layers} layers"] if model.window else []),
        f"tie embeddings:{' yes' if model.tie_embeddings else ' no'}",
        f"token embd:     {model.token_embd}",
        f"output norm:    {model.output_norm}",
        f"output:         {model.output or '<tied to token embd>'}",
        *([f"output mix:     {model.out_mix.down}, {model.out_mix.up}"] if model.out_mix else []),
        *([f"sequences from: {model.ngram.table}"] if model.ngram else []),
    ]
    for lr in model.layers:
        tensors = [f"{part}={name}" for part, name in tensors_of(lr)]
        tensors += sorted(f"sequences={name}" for name, (role, at) in model.roles.items()
                          if at == lr.index and role == Role.STREAMS and ".ple_" in name)
        lines.append(f"blk.{lr.index}: " + ", ".join(tensors))
        if lr.expert_gates:
            lines.append(f"    per-expert gates: {len(lr.expert_gates)} tensors")
        if lr.hybrid:
            lines.append(f"    hybrid (deferred): {lr.hybrid}")
    if model.unrecognized:
        lines.append("unrecognized: " + ", ".join(model.unrecognized))
    if model.skipped:
        lines.append(f"not used:     {len(model.skipped)} tensors of layers that only guess "
                     "ahead, for speed")
    for fault in model.faults:
        lines.append(f"problem:      {fault}")
    if model.deferred:
        lines.append("deferred:     " + ", ".join(model.deferred))
    return "\n".join(lines)


def tensors_of(lr: LayerRoles) -> Iterator[tuple[str, str]]:
    """Every tensor that a layer names and its part, so that a new one cannot be left out."""
    for field in fields(lr):
        value = getattr(lr, field.name)
        if isinstance(value, Mixer):
            yield from ((f"{field.name}_{part.name}", getattr(value, part.name))
                        for part in fields(value) if getattr(value, part.name))
        elif isinstance(value, str):
            yield field.name, value
