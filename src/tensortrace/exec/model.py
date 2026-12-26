"""What a model is made of: its sizes, its settings and the tensors of each layer.

:mod:`.roles` tells what a tensor does from its name, and :mod:`.arch` holds what
sets each family of models apart.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import cached_property
from typing import TYPE_CHECKING

import numpy as np

from . import arch as arch_rules
from . import rotation
from .arch import lookup
from .roles import (
    LAYER_GLOBAL, LayerRoles, Role, assign, expert_blocks, resolve_tensor_name,
)
from .streams import Filter, Mixer, NGram

if TYPE_CHECKING:
    from tensortrace.gguf import GGUFFile

__all__ = ["LayerRoles", "ModelDesc", "Role", "resolve_tensor_name"]


@dataclass
class ModelDesc:
    """Everything the stepper needs to execute one architecture."""

    architecture: str
    n_layers: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    hidden_dim: int
    intermediate_dim: int
    vocab_size: int
    context_length: int
    rope_theta: float
    norm_eps: float
    ffn_gated: bool
    n_experts: int = 0
    n_experts_used: int = 0
    experts_normed: bool = True         # the shares of the chosen experts add up to 1
    experts_scale: float = 1.0          # and are multiplied by this
    activation: str = "silu"            # a key of ops.ACTIVATIONS
    rope_style: str = "interleaved"     # or "neox"
    rope_stretch: float = 1.0           # positions are divided by this
    rope_freqs: str | None = None       # tensor of frequency divisors
    yarn: tuple[int, float, float] | None = None        # see ops.rope_table
    rope_size: float = 1.0              # what is rotated also gets longer by this
    sharpen: tuple[float, int] | None = None    # (how much, every so many tokens): Ministral 3
    rope_dim: int = 0                   # how much of a head is rotated; 0: all of it
    embed_scale: float = 1.0
    residual_scale: float = 1.0         # of what attention and the FFN add (Granite)
    logit_scale: float = 1.0            # of the next-token scores (Granite)
    attn_scale: float = 0.0             # of the scores; set from head_dim when 0
    attn_cap: float = 0.0               # soft limit of the attention scores, 0: none
    final_cap: float = 0.0              # soft limit of the next-token scores, 0: none
    # Gemma 2 and 3: some layers see only the last ``window`` tokens, and may
    # rotate by other frequencies.
    window: int = 0
    windowed: list[bool] = field(default_factory=list)
    window_rope: tuple[float, float] | None = None      # (theta, stretch) of those layers
    # Qwen 4 (:mod:`.streams`)
    streams: int = 0                    # how many run side by side; 0: the usual one
    out_mix: Mixer | None = None        # makes one of them again, for the output
    picks: Filter | None = None
    ngram: NGram | None = None
    token_embd: str | None = None
    output: str | None = None
    output_norm: str | None = None
    layers: list[LayerRoles] = field(default_factory=list)
    roles: dict[str, tuple[Role, int]] = field(default_factory=dict)
    unrecognized: list[str] = field(default_factory=list)
    deferred: list[str] = field(default_factory=list)
    #: Tensors of layers that only guess ahead; nothing here runs them.
    skipped: list[str] = field(default_factory=list)
    #: What is wrong with the file; :func:`.support.check` refuses it for these.
    faults: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.attn_scale and self.head_dim > 0:
            self.attn_scale = 1.0 / self.head_dim ** 0.5
        self.rope_dim = self.rope_dim or self.head_dim
        for lr in self.layers:
            if not lr.heads:
                lr.heads, lr.kv_heads = self.n_heads, self.n_kv_heads
                lr.head_dim = self.head_dim

    @property
    def most_heads(self) -> int:
        """The heads of the layer that has the most."""
        return max((lr.heads for lr in self.layers), default=self.n_heads)

    def needs_one_stream(self, what: str) -> None:
        """Refuse what only makes sense where layers pass on a single stream."""
        if self.streams:
            raise ValueError(f"{what} is not supported yet for Qwen 4, whose layers pass on "
                             f"{self.streams} streams instead of one")

    @property
    def largest_head(self) -> int:
        return max((lr.head_dim for lr in self.layers), default=self.head_dim)

    def pad_heads(self, values: np.ndarray) -> np.ndarray:
        """Head outputs ``(..., heads, head_dim)`` in an array that fits any layer."""
        heads, size = values.shape[-2:]
        if (heads, size) == (self.most_heads, self.largest_head):
            return values
        out = np.zeros((*values.shape[:-2], self.most_heads, self.largest_head), values.dtype)
        out[..., :heads, :size] = values
        return out

    def is_windowed(self, layer: int) -> bool:
        return self.window > 0 and layer < len(self.windowed) and self.windowed[layer]

    def sharpness(self, position) -> np.ndarray:
        """What the queries of tokens are multiplied by, so far into a text."""
        if self.sharpen is None:
            return np.ones(np.shape(position), np.float32)
        much, every = self.sharpen
        return (np.log(np.floor(np.asarray(position) / every) + 1) * much + 1).astype(np.float32)

    @cached_property
    def joined(self) -> dict[str, tuple[LayerRoles, str]]:
        """The matrices that :func:`.experts.join` puts together, by name."""
        return {name: (lr, kind) for lr in self.layers if lr.blocks
                for kind, name in (("gate", lr.gate), ("up", lr.up), ("down", lr.down))}

    @property
    def tie_embeddings(self) -> bool:
        return self.output is None and self.token_embd is not None

    @property
    def is_moe(self) -> bool:
        return any(layer.is_moe for layer in self.layers)

    @property
    def n_kv_repeat(self) -> int:
        return max(1, self.n_heads // max(1, self.n_kv_heads))

    # ------------------------------------------------------------------ build

    @classmethod
    def from_gguf(cls, gguf: "GGUFFile") -> "ModelDesc":
        arch = gguf.architecture
        names = set(gguf.tensor_names())
        weight_names = [n for n in names if not n.endswith(".bias")]

        # Resolve every weight tensor to a role.
        roles: dict[str, tuple[Role, int]] = {}
        per_layer: dict[int, LayerRoles] = {}
        globals_: dict[str, str] = {}
        unrecognized: list[str] = []
        deferred: list[str] = []

        for name in sorted(weight_names):
            role, layer_idx = resolve_tensor_name(name)
            if role == Role.UNRECOGNIZED:
                unrecognized.append(name)
                continue
            if role == Role.HYBRID:
                deferred.append(name)
                layer_idx = max(layer_idx, 0)
                if layer_idx >= 0:
                    per_layer.setdefault(layer_idx, LayerRoles(index=layer_idx)).hybrid.append(name)
                continue
            roles[name] = (role, layer_idx)
            if layer_idx == LAYER_GLOBAL:
                globals_[role.name] = name
                continue
            lr = per_layer.setdefault(layer_idx, LayerRoles(index=layer_idx))
            assign(lr, role, name)

        # Qwen-style MoE names the router "ffn_gate.weight" alongside
        # "ffn_gate_exps"; reassign it from the dense gate role.
        for lr in per_layer.values():
            if lr.ffn_gate is not None and lr.router is None and (
                lr.ffn_gate_exps or lr.ffn_up_exps or lr.ffn_down_exps
            ):
                roles[lr.ffn_gate] = (Role.ROUTER, lr.index)
                lr.router = lr.ffn_gate
                lr.ffn_gate = None

        n_layers = int(lookup(gguf, "block_count", arch, 0) or 0)
        # Layers that only guess ahead, for speed; they are not part of the answer.
        ahead = int(lookup(gguf, "nextn_predict_layers", arch, 0) or 0)
        n_layers -= ahead
        max_layer = max(per_layer, default=-1)
        if n_layers == 0 and max_layer >= 0:
            n_layers = max_layer + 1
        layers = [per_layer.get(i) or LayerRoles(index=i) for i in range(n_layers)]

        token_embd = globals_.get(Role.TOKEN_EMBD.name)
        output = globals_.get(Role.OUTPUT.name)
        output_norm = globals_.get(Role.OUTPUT_NORM.name)

        # Hyperparameters: metadata first, tensor shapes as fallback.
        vocab_size = int(token_embd and gguf.tensor_infos[token_embd].shape[0] or
                         lookup(gguf, "vocab_size", arch, 0) or 0)
        hidden_dim = int(lookup(gguf, "embedding_length", arch, 0)
                         or (token_embd and gguf.tensor_infos[token_embd].shape[1])
                         or 0)
        n_heads = int(lookup(gguf, "attention.head_count", arch, 0) or 0)
        n_kv_heads = int(lookup(gguf, "attention.head_count_kv", arch, n_heads))
        # A head's size need not be hidden // n_heads (Qwen3-0.6B: 1024 hidden,
        # 16 heads of 128). Files that don't state it show it in the query
        # weights. The rotated size comes last: Phi rotates only part of a head.
        queries = next((lr.attn_q for lr in layers if lr.attn_q), None)
        head_dim = int(lookup(gguf, "attention.key_length", arch, 0)
                       or (gguf.tensor_infos[queries].shape[0] // n_heads
                           if n_heads and queries else 0)
                       or lookup(gguf, "rope.dimension_count", arch, 0)
                       or (hidden_dim // n_heads if n_heads else 0))
        if n_heads == 0 and head_dim and layers and layers[0].attn_q:
            n_heads = gguf.tensor_infos[layers[0].attn_q].shape[0] // head_dim
        if n_kv_heads == 0 and head_dim and layers and layers[0].attn_k:
            n_kv_heads = gguf.tensor_infos[layers[0].attn_k].shape[0] // head_dim
        intermediate = int(lookup(gguf, "feed_forward_length", arch, 0) or 0)
        if intermediate == 0 and layers:
            for src in (layers[0].ffn_up, layers[0].ffn_up_exps):
                if src and gguf.tensor_infos[src].shape:
                    intermediate = int(gguf.tensor_infos[src].shape[-2])
                    break
        ffn_gated = bool(layers and layers[0].ffn_gate)

        n_experts = int(lookup(gguf, "expert_count", arch, 0) or 0)
        if n_experts == 0 and layers:
            for src in (layers[0].ffn_up_exps, layers[0].ffn_gate_exps):
                if src and gguf.tensor_infos[src].shape:
                    n_experts = int(gguf.tensor_infos[src].shape[0])
                    break
            if n_experts == 0 and layers[0].expert_ups:
                n_experts = max(layers[0].expert_ups) + 1
        n_experts_used = int(lookup(gguf, "expert_used_count", arch, 0) or 0)

        for lr in layers:
            lr.blocks = expert_blocks(lr, gguf, n_experts)
        widest = max((lr.width for lr in layers), default=0)
        if widest:
            intermediate = max([widest] + [gguf.tensor_infos[lr.ffn_up].shape[0]
                                           for lr in layers if lr.ffn_up])
            ffn_gated = True

        if "rope_freqs.weight" in roles:
            globals_[Role.ROPE_FREQS.name] = "rope_freqs.weight"
        rope_theta = float(lookup(gguf, "rope.freq_base", arch,
                                   1000000.0 if arch.startswith("qwen") or not
                                   arch.startswith(("llama", "gemma", "granite", "olmoe", "phi",
                                                         "mistral"))
                                   else 10000.0))
        context = int(lookup(gguf, "context_length", arch, 2048))
        stretch, stretching = rotation.stretching(gguf, arch, context)
        special = arch_rules.rules(arch_rules.Draft(
            gguf, arch, layers, roles, unrecognized, hidden_dim, n_heads, head_dim,
            rope_theta, stretch))
        output_norm = special.pop("output_norm", output_norm)
        special = stretching | special
        special["faults"] = stretching.get("faults", []) + special.get("faults", [])
        context = special.pop("context_length", context)
        rope_freqs = special.pop("rope_freqs", globals_.get(Role.ROPE_FREQS.name))
        skipped = sorted(n for n in names if ahead and (m := re.match(r"blk\.(\d+)\.", n))
                         and int(m.group(1)) >= n_layers)

        return cls(
            architecture=arch,
            n_layers=n_layers,
            n_heads=n_heads,
            n_kv_heads=n_kv_heads or n_heads,
            head_dim=head_dim,
            hidden_dim=hidden_dim,
            intermediate_dim=intermediate,
            vocab_size=vocab_size,
            context_length=context,
            rope_theta=rope_theta,
            rope_style="neox" if arch.startswith(("qwen", "gemma", "olmoe", "phi")) else "interleaved",
            rope_stretch=stretch,
            rope_freqs=rope_freqs,
            norm_eps=float(lookup(gguf, "attention.layer_norm_rms_epsilon", arch, 1e-5)),
            ffn_gated=ffn_gated,
            n_experts=n_experts,
            n_experts_used=n_experts_used,
            # as llama.cpp does: by design, whatever expert_weights_norm says
            experts_normed=arch not in ("olmoe", "qwen2moe"),
            experts_scale=float(lookup(gguf, "expert_weights_scale", arch, 0) or 1.0),
            token_embd=token_embd,
            output=output,
            output_norm=output_norm,
            layers=layers,
            roles=roles,
            unrecognized=[n for n in unrecognized if n not in skipped],
            deferred=[n for n in deferred if n not in skipped],
            skipped=skipped,
            **special,
        )

    # ------------------------------------------------------------------ utils

    def has_tensor(self, name: str | None) -> bool:
        return name is not None and name in self.roles or (
            name is not None and any(
                n == name for n in [self.token_embd, self.output, self.output_norm]
            )
        )

    def bias_name(self, weight_name: str) -> str | None:
        """Bias tensor name for a weight, if the model has one (e.g. qwen2)."""
        candidate = weight_name.replace(".weight", ".bias")
        return candidate if candidate != weight_name else None

    def describe(self) -> str:
        """The model as text, for reading."""
        from .describe import describe
        return describe(self)
