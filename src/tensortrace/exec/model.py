"""Architecture recognition and tensor-role mapping (phase 3).

Builds a :class:`ModelDesc` from GGUF tensor names + metadata. Two naming
schemes are recognized:

- **llama.cpp style** (what real converted GGUFs use): ``token_embd.weight``,
  ``blk.N.attn_norm.weight``, ``blk.N.attn_q/k/v/output.weight``,
  ``blk.N.ffn_norm.weight``, ``blk.N.ffn_gate/up/down.weight``,
  ``output_norm.weight``, ``output.weight``; MoE adds ``ffn_gate_inp``
  (llama), ``ffn_gate.weight`` (qwen router) + ``ffn_gate_exps`` /
  ``ffn_up_exps`` / ``ffn_down_exps``, or per-expert
  ``ffn_gate.{e}`` / ``ffn_up.{e}`` / ``ffn_down.{e}``.
- **HF style** (unconverted checkpoints): ``model.embed_tokens``,
  ``model.layers.N.self_attn.{q,k,v,o}_proj``, ``mlp.{gate,up,down}_proj``.

Anything else falls back to declaration-order display: the tensor is listed in
``unrecognized`` and the stepper refuses to execute layers it cannot resolve.
Tensors that look like hybrid/linear-attention machinery (Qwen3.5/3.8-style
DeltaNet) are collected in ``deferred``: they are displayed, but execution is
deferred (spec sections 5 and 17).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum, auto
from functools import cached_property
from typing import TYPE_CHECKING, Iterable

import numpy as np

from .experts import SHARED, Block
from .streams import Filter, Mixer, NGram

if TYPE_CHECKING:
    from tensortrace.gguf import GGUFFile


class Role(Enum):
    TOKEN_EMBD = auto()
    OUTPUT_NORM = auto()
    OUTPUT = auto()
    ATTN_NORM = auto()
    ATTN_Q = auto()
    ATTN_K = auto()
    ATTN_V = auto()
    ATTN_O = auto()
    ATTN_Q_NORM = auto()      # per-head Q RMSNorm (Qwen3)
    ATTN_K_NORM = auto()      # per-head K RMSNorm (Qwen3)
    FFN_NORM = auto()
    ATTN_POST_NORM = auto()   # on what attention adds to the stream (Gemma 2, 3)
    FFN_POST_NORM = auto()    # on what the FFN adds
    ROPE_FREQS = auto()       # divides the rotation frequencies (Llama 3.1 and later)
    FFN_GATE = auto()
    FFN_UP = auto()
    FFN_DOWN = auto()
    ROUTER = auto()           # MoE router projection
    FFN_GATE_EXPS = auto()    # shared expert-gate tensor (qwen-style)
    FFN_UP_EXPS = auto()
    FFN_DOWN_EXPS = auto()
    FFN_GATE_EXP = auto()     # per-expert tensors (llama-style)
    FFN_UP_EXP = auto()
    FFN_DOWN_EXP = auto()
    FFN_GATE_SHEXP = auto()   # an expert that runs for every token (Qwen2 MoE)
    FFN_UP_SHEXP = auto()
    FFN_DOWN_SHEXP = auto()
    SHEXP_GATE = auto()       # decides how much of it is added
    ATTN_LINEAR = auto()      # a part of linear attention (Qwen3.5)
    STREAMS = auto()          # mixes parallel streams, or adds the sequence table (Qwen 4)
    PICK = auto()             # the filter on what attention reads (Qwen 4)
    HYBRID = auto()           # recognized-but-deferred (e.g. DeltaNet)
    UNRECOGNIZED = auto()


_LAYER_GLOBAL = -1


@dataclass
class LayerRoles:
    """Resolved tensor names for one transformer layer."""

    index: int
    attn_norm: str | None = None
    attn_q: str | None = None
    attn_k: str | None = None
    attn_v: str | None = None
    attn_o: str | None = None
    attn_q_norm: str | None = None
    attn_k_norm: str | None = None
    ffn_norm: str | None = None
    attn_post_norm: str | None = None
    ffn_post_norm: str | None = None
    ffn_gate: str | None = None
    ffn_up: str | None = None
    ffn_down: str | None = None
    router: str | None = None
    ffn_gate_exps: str | None = None
    ffn_up_exps: str | None = None
    ffn_down_exps: str | None = None
    expert_gates: dict[int, str] = field(default_factory=dict)
    expert_ups: dict[int, str] = field(default_factory=dict)
    expert_downs: dict[int, str] = field(default_factory=dict)
    ffn_gate_shexp: str | None = None
    ffn_up_shexp: str | None = None
    ffn_down_shexp: str | None = None
    shared_gate: str | None = None
    # Linear attention (:mod:`.linear`): queries, keys and values in one matrix.
    attn_qkv: str | None = None
    attn_gate: str | None = None
    ssm_conv: str | None = None
    ssm_alpha: str | None = None
    ssm_beta: str | None = None
    ssm_dt: str | None = None
    ssm_a: str | None = None
    ssm_norm: str | None = None
    sigmoid_gate: bool = False      # opens the linear heads' gates by sigmoid (Qwen 4), not SiLU
    # Parallel streams (:mod:`.streams`): what takes the place of the two norms.
    attn_mix: Mixer | None = None
    ffn_mix: Mixer | None = None
    # The filter on what ordinary attention reads; None where there is none.
    pick_q: str | None = None
    pick_k: str | None = None
    pick_q_norm: str | None = None
    pick_k_norm: str | None = None
    #: The layer's own attention heads; layers of one model can differ.
    heads: int = 0
    kv_heads: int = 0
    head_dim: int = 0
    gated: bool = False             # each head's queries are followed by its output gate
    #: Where each expert's neurons are in the layer's row (:mod:`.experts`).
    blocks: list[Block] = field(default_factory=list)
    hybrid: list[str] = field(default_factory=list)

    # The feed-forward matrices as the analyses see them: the tensors, or in an
    # expert layer the name under which the stepper joins all experts' weights.

    @property
    def gate(self) -> str | None:
        return f"blk.{self.index}.ffn_gate.experts" if self.blocks else self.ffn_gate

    @property
    def up(self) -> str | None:
        return f"blk.{self.index}.ffn_up.experts" if self.blocks else self.ffn_up

    @property
    def down(self) -> str | None:
        return f"blk.{self.index}.ffn_down.experts" if self.blocks else self.ffn_down

    @property
    def is_linear(self) -> bool:
        return self.attn_qkv is not None

    @property
    def query(self) -> str | None:
        """The matrix that makes the queries, first heads first."""
        return self.attn_qkv or self.attn_q

    @property
    def value(self) -> str | None:
        """The matrix that makes the values."""
        return self.attn_qkv or self.attn_v

    def query_rows(self, head: int) -> slice:
        """The rows of ``query`` that make one head's query."""
        size = self.head_dim
        start = (head % max(1, self.kv_heads) if self.is_linear
                 else 2 * head if self.gated else head) * size
        return slice(start, start + size)

    def value_rows(self, head: int) -> slice:
        """The rows of ``value`` that make the values one head passes on."""
        size = self.head_dim
        start = (2 * self.kv_heads + head if self.is_linear
                 else head // max(1, self.heads // max(1, self.kv_heads))) * size
        return slice(start, start + size)

    @property
    def width(self) -> int:
        """The neurons of an expert layer; 0 for others."""
        return sum(block.width for block in self.blocks)

    @property
    def is_moe(self) -> bool:
        return bool(
            self.router
            or self.ffn_gate_exps
            or self.ffn_up_exps
            or self.ffn_down_exps
            or self.expert_gates
            or self.expert_ups
            or self.expert_downs
        )

    @property
    def has_attention(self) -> bool:
        """Whether every tensor that its kind of attention needs is there."""
        attention = ((self.attn_qkv, self.attn_gate, self.ssm_conv, self.ssm_alpha,
                      self.ssm_beta, self.ssm_dt, self.ssm_a, self.ssm_norm)
                     if self.is_linear else (self.attn_q, self.attn_k, self.attn_v))
        return None not in (self.attn_norm, *attention, self.attn_o)

    @property
    def is_complete_dense(self) -> bool:
        return self.has_attention and None not in (self.ffn_norm, self.ffn_up, self.ffn_down)

    @property
    def is_complete_moe(self) -> bool:
        if not self.router:
            return False
        if self.ffn_up_exps and self.ffn_down_exps:
            return True
        return bool(self.expert_ups and self.expert_downs)


# Most-specific patterns first. Each pattern's first group (when present) is
# the layer index; naming style A = llama.cpp blk.N.*, style B = HF model.layers.N.*.
_NAME_PATTERNS: list[tuple[Role, re.Pattern[str]]] = [
    (Role.SHEXP_GATE, re.compile(r"^blk\.(\d+)\.ffn_gate_inp_shexp\.weight$")),
    (Role.FFN_GATE_SHEXP, re.compile(r"^blk\.(\d+)\.ffn_gate_shexp\.weight$")),
    (Role.FFN_UP_SHEXP, re.compile(r"^blk\.(\d+)\.ffn_up_shexp\.weight$")),
    (Role.FFN_DOWN_SHEXP, re.compile(r"^blk\.(\d+)\.ffn_down_shexp\.weight$")),
    (Role.ROUTER, re.compile(r"^blk\.(\d+)\.ffn_gate_inp\.weight$")),
    (Role.ROUTER, re.compile(r"^model\.layers\.(\d+)\.mlp\.gate\.weight$")),
    (Role.FFN_GATE_EXP, re.compile(r"^blk\.(\d+)\.ffn_gate\.(\d+)\.weight$")),
    (Role.FFN_UP_EXP, re.compile(r"^blk\.(\d+)\.ffn_up\.(\d+)\.weight$")),
    (Role.FFN_DOWN_EXP, re.compile(r"^blk\.(\d+)\.ffn_down\.(\d+)\.weight$")),
    (Role.FFN_GATE_EXPS, re.compile(r"^blk\.(\d+)\.ffn_gate_exps\.weight$")),
    (Role.FFN_UP_EXPS, re.compile(r"^blk\.(\d+)\.ffn_up_exps\.weight$")),
    (Role.FFN_DOWN_EXPS, re.compile(r"^blk\.(\d+)\.ffn_down_exps\.weight$")),
    (Role.TOKEN_EMBD, re.compile(r"^(?:token_embd|model\.embed_tokens)\.weight$")),
    (Role.OUTPUT, re.compile(r"^(?:output|lm_head)\.weight$")),
    (Role.OUTPUT_NORM, re.compile(r"^(?:output_norm|model\.norm)\.weight$")),
    (Role.ROPE_FREQS, re.compile(r"^rope_freqs\.weight$")),
    (Role.ATTN_POST_NORM, re.compile(r"^blk\.(\d+)\.post_attention_norm\.weight$")),
    (Role.FFN_POST_NORM, re.compile(r"^blk\.(\d+)\.post_ffw_norm\.weight$")),
    (Role.ATTN_NORM, re.compile(r"^(?:blk\.(\d+)\.attn_norm|model\.layers\.(\d+)\.input_layernorm)\.weight$")),
    (Role.ATTN_Q, re.compile(r"^(?:blk\.(\d+)\.attn_q|model\.layers\.(\d+)\.self_attn\.q_proj)\.weight$")),
    (Role.ATTN_K, re.compile(r"^(?:blk\.(\d+)\.attn_k|model\.layers\.(\d+)\.self_attn\.k_proj)\.weight$")),
    (Role.ATTN_V, re.compile(r"^(?:blk\.(\d+)\.attn_v|model\.layers\.(\d+)\.self_attn\.v_proj)\.weight$")),
    (Role.ATTN_O, re.compile(r"^(?:blk\.(\d+)\.attn_output|model\.layers\.(\d+)\.self_attn\.o_proj)\.weight$")),
    (Role.ATTN_Q_NORM, re.compile(r"^(?:blk\.(\d+)\.attn_q_norm|model\.layers\.(\d+)\.self_attn\.q_norm)\.weight$")),
    (Role.ATTN_K_NORM, re.compile(r"^(?:blk\.(\d+)\.attn_k_norm|model\.layers\.(\d+)\.self_attn\.k_norm)\.weight$")),
    (Role.FFN_NORM, re.compile(r"^(?:blk\.(\d+)\.ffn_norm|model\.layers\.(\d+)\.post_attention_layernorm)\.weight$")),
    (Role.FFN_GATE, re.compile(r"^(?:blk\.(\d+)\.ffn_gate|model\.layers\.(\d+)\.mlp\.gate_proj)\.weight$")),
    (Role.FFN_UP, re.compile(r"^(?:blk\.(\d+)\.ffn_up|model\.layers\.(\d+)\.mlp\.up_proj)\.weight$")),
    (Role.FFN_DOWN, re.compile(r"^(?:blk\.(\d+)\.ffn_down|model\.layers\.(\d+)\.mlp\.down_proj)\.weight$")),
]

_HYBRID_HINTS = ("dt_", "delta", "state_", "mix_", "linear_attn", "gated_linear")


def resolve_tensor_name(name: str) -> tuple[Role, int]:
    """Classify one tensor name into ``(role, layer_index)``.

    ``layer_index`` is ``-1`` for model-global tensors (embeddings, output).
    Unknown names return ``(Role.UNRECOGNIZED, -1)`` unless they carry hybrid
    hints, in which case they return ``(Role.HYBRID, layer)`` when a layer
    index can be read from the name.
    """
    if name.endswith(".bias"):
        # Auxiliary bias vector: classified by its weight's role, handled by
        # the caller via the base name.
        return Role.UNRECOGNIZED, _LAYER_GLOBAL

    for role, pattern in _NAME_PATTERNS:
        m = pattern.match(name)
        if m is None:
            continue
        groups = [g for g in m.groups() if g is not None]
        if not groups:
            return role, _LAYER_GLOBAL
        return role, int(groups[0])

    layer = -1
    m = re.search(r"(?:^blk\.|layers\.)(\d+)", name)
    if m:
        layer = int(m.group(1))
    lowered = name.lower()
    if any(hint in lowered for hint in _HYBRID_HINTS):
        return Role.HYBRID, layer
    return Role.UNRECOGNIZED, _LAYER_GLOBAL


def _lookup(gguf: "GGUFFile", key: str, arch: str, default=None):
    for prefix in (f"{arch}.", "llama.", "qwen2.", ""):
        value = gguf.get(prefix + key)
        if value is not None:
            return value
    return default


_LINEAR = {"attn_qkv": "attn_qkv.weight", "attn_gate": "attn_gate.weight",
           "ssm_conv": "ssm_conv1d.weight", "ssm_alpha": "ssm_alpha.weight",
           "ssm_beta": "ssm_beta.weight", "ssm_dt": "ssm_dt.bias", "ssm_a": "ssm_a",
           "ssm_norm": "ssm_norm.weight", "attn_o": "ssm_out.weight"}


def _qwen35(gguf: "GGUFFile", arch: str, layers: list[LayerRoles], roles: dict,
            unrecognized: list[str], head_dim: int) -> dict:
    """Qwen3.5: most layers have linear attention (:mod:`.linear`), the others a gate."""
    faults: list[str] = []
    for lr in layers:
        # here this name means the norm before the feed-forward part
        lr.ffn_norm, lr.attn_post_norm = lr.attn_post_norm, None
        if lr.ffn_norm:
            roles[lr.ffn_norm] = (Role.FFN_NORM, lr.index)
        for part, tail in _LINEAR.items():
            name = f"blk.{lr.index}.{tail}"
            if name in gguf.tensor_infos:
                setattr(lr, part, name)
                roles[name] = (Role.ATTN_O if part == "attn_o" else Role.ATTN_LINEAR, lr.index)
                if name in unrecognized:
                    unrecognized.remove(name)
        if lr.is_linear:
            lr.heads = int(gguf.get(f"{arch}.ssm.time_step_rank", 0) or 0)
            lr.head_dim = int(gguf.get(f"{arch}.ssm.state_size", 0) or 0)
            # every head has its own values; queries and keys may be fewer and serve in turn
            both = gguf.tensor_infos[lr.attn_qkv].shape[0] - lr.heads * lr.head_dim
            lr.kv_heads = both // max(1, 2 * lr.head_dim)
            stated = (int(gguf.get(f"{arch}.ssm.group_count", lr.kv_heads)),
                      int(gguf.get(f"{arch}.ssm.inner_size", lr.heads * lr.head_dim)))
            if (min(lr.heads, lr.head_dim, lr.kv_heads) < 1 or both != 2 * lr.kv_heads * lr.head_dim
                    or stated != (lr.kv_heads, lr.heads * lr.head_dim)):
                faults.append(f"the heads of layer {lr.index}'s linear attention do not fit "
                              "its matrix")
        else:
            lr.gated = True
    return {"rope_dim": int(gguf.get(f"{arch}.rope.dimension_count", 0) or head_dim),
            "faults": faults}


def _qwen4(gguf: "GGUFFile", arch: str, layers: list[LayerRoles], roles: dict,
           unrecognized: list[str], head_dim: int) -> dict:
    """Qwen 4: Qwen3.5's layers between parallel streams (:mod:`.streams`)."""
    found = _qwen35(gguf, arch, layers, roles, unrecognized, head_dim)
    infos, faults = gguf.tensor_infos, found["faults"]

    def claim(name: str, role: Role, layer: int) -> str | None:
        if name not in infos:
            return None
        roles[name] = (role, layer)
        if name in unrecognized:
            unrecognized.remove(name)
        return name

    def mixer(stem: str, layer: int) -> Mixer | None:
        parts = [claim(f"{stem}_{part}.weight", Role.STREAMS, layer)
                 for part in ("norm", "down", "up", "inject")]
        return Mixer(*parts) if None not in parts[:3] else None

    def number(key: str) -> int:
        return int(gguf.get(f"{arch}.{key}", 0) or 0)

    ratios = gguf.get(f"{arch}.attention.compress_ratios", 0)
    if np.ndim(ratios) and len(ratios) < len(layers):
        faults.append("its attention filter is not described for every layer")
        ratios = 0
    blocks = set()
    for lr in layers:
        i = lr.index
        lr.sigmoid_gate = True
        lr.attn_mix, lr.ffn_mix = (mixer(f"blk.{i}.hc_{part}", i) for part in ("attn", "ffn"))
        # The norms inside the mixers stand for the layer's own, in names and events.
        lr.attn_norm = lr.attn_mix and lr.attn_mix.norm
        lr.ffn_norm = lr.ffn_mix and lr.ffn_mix.norm
        ratio = int(ratios[i] if np.ndim(ratios) else ratios or 0)
        if ratio and not lr.is_linear:
            blocks.add(ratio)
            for part in ("q", "k"):
                setattr(lr, f"pick_{part}",
                        claim(f"blk.{i}.indexer.{part}_proj.weight", Role.PICK, i))
                setattr(lr, f"pick_{part}_norm",
                        claim(f"blk.{i}.indexer.{part}_norm.weight", Role.PICK, i))
            if None in (lr.pick_q, lr.pick_k, lr.pick_q_norm, lr.pick_k_norm):
                faults.append(f"tensors of layer {i}'s attention filter are missing")
    out = mixer("output_hc", _LAYER_GLOBAL)
    found |= {"streams": number("hyper_connection.count"), "out_mix": out,
              "output_norm": out and out.norm}
    if blocks:
        block, most = max(blocks), number("attention.indexer.top_k")
        picks = Filter(number("attention.indexer.head_count"),
                       number("attention.indexer.key_length"), block, most // block)
        # the same limits as in llama.cpp
        if len(blocks) > 1 or block < 2 or most % block or min(
                picks.heads, picks.size, picks.most) < 1:
            faults.append("the settings of its attention filter are not valid")
        else:
            found["picks"] = picks
    where = gguf.get(f"{arch}.ple.layers")
    if where is not None and np.size(where):
        i = int(np.ravel(where)[0])
        if np.size(where) > 1 or not 0 <= i < len(layers) or not layers[i].is_linear:
            faults.append("its table of token sequences belongs to one layer with linear "
                          f"attention, not to {np.ravel(where).tolist()}")
            return found
        names = [claim(f"blk.{i}.ple_{part}.weight", Role.STREAMS, i) for part in
                 ("key", "value", "norm_key", "norm_query", "norm_conv", "conv1d")]
        table = claim("per_layer_token_embd.weight", Role.STREAMS, _LAYER_GLOBAL)

        def numbers(key: str) -> tuple[int, ...]:
            return tuple(int(x) for x in np.ravel(gguf.get(f"{arch}.ple.{key}", ())))
        if table and None not in names:
            longest, each = number("ple.ngram_size"), number("ple.heads_per_ngram")
            hashes = (longest - 1) * each
            starts, sizes = numbers("head_offsets")[:hashes], numbers("head_vocab_sizes")[:hashes]
            if (hashes < 1 or number("ple.conv_kernel") < 1 or len(starts) < hashes
                    or len(sizes) < hashes or len(numbers("layer_multipliers")) < longest
                    or min(sizes) < 1 or max(map(sum, zip(starts, sizes))) > infos[table].shape[0]):
                faults.append("the settings of its table of token sequences are not valid")
                return found
            found["ngram"] = NGram(
                i, table, infos[table].shape[1], longest, each, number("ple.eos_token_id"),
                numbers("layer_multipliers"), starts, sizes, number("ple.conv_kernel"), *names,
                claim("per_layer_token_embd.scale", Role.STREAMS, _LAYER_GLOBAL))
    return found


#: The Gemma generations whose layers this program knows.
GEMMAS = ("gemma", "gemma2", "gemma3")


def _gemma(gguf: "GGUFFile", arch: str, n_layers: int, hidden: int, heads: int,
           theta: float, stretch: float) -> dict:
    """What sets Gemma apart, as llama.cpp reads it (src/models/gemma*.cpp)."""
    found: dict = {"activation": "gelu", "embed_scale": float(hidden) ** 0.5}
    if arch not in ("gemma2", "gemma3"):
        return found
    if n_layers == {"gemma2": 46, "gemma3": 62}[arch] and heads:     # the 27B models
        found["attn_scale"] = (hidden // heads) ** -0.5
    if arch == "gemma2":
        found["attn_cap"] = float(gguf.get(f"{arch}.attn_logit_softcapping", 50.0))
    found["final_cap"] = float(gguf.get(f"{arch}.final_logit_softcapping",
                                        30.0 if arch == "gemma2" else 0.0) or 0.0)
    key = f"{arch}.attention.sliding_window"
    window = int(gguf.get(key, 4096 if arch == "gemma2" else 0) or 0)
    if window:
        pattern = gguf.get(f"{key}_pattern", 2 if arch == "gemma2" else 6)
        if np.ndim(pattern):
            windowed = [bool(x) for x in pattern]
        else:           # every ``pattern``-th layer sees everything
            windowed = [not pattern or i % int(pattern) < int(pattern) - 1
                        for i in range(n_layers)]
        own = gguf.get(f"{arch}.rope.freq_base_swa")
        found |= {"window": window, "windowed": windowed, "window_rope": (
            float(own if own is not None else theta if arch == "gemma2" else 10000.0),
            stretch if arch == "gemma2" else 1.0)}
    return found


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
            if layer_idx == _LAYER_GLOBAL:
                globals_[role.name] = name
                continue
            lr = per_layer.setdefault(layer_idx, LayerRoles(index=layer_idx))
            _assign(lr, role, name)

        # Qwen-style MoE names the router "ffn_gate.weight" alongside
        # "ffn_gate_exps"; reassign it from the dense gate role.
        for lr in per_layer.values():
            if lr.ffn_gate is not None and lr.router is None and (
                lr.ffn_gate_exps or lr.ffn_up_exps or lr.ffn_down_exps
            ):
                roles[lr.ffn_gate] = (Role.ROUTER, lr.index)
                lr.router = lr.ffn_gate
                lr.ffn_gate = None

        n_layers = int(_lookup(gguf, "block_count", arch, 0) or 0)
        # Layers that only guess ahead, for speed; they are not part of the answer.
        ahead = int(_lookup(gguf, "nextn_predict_layers", arch, 0) or 0)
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
                         _lookup(gguf, "vocab_size", arch, 0) or 0)
        hidden_dim = int(_lookup(gguf, "embedding_length", arch, 0)
                         or (token_embd and gguf.tensor_infos[token_embd].shape[1])
                         or 0)
        n_heads = int(_lookup(gguf, "attention.head_count", arch, 0) or 0)
        n_kv_heads = int(_lookup(gguf, "attention.head_count_kv", arch, n_heads))
        # Qwen3-style architectures decouple head_dim from hidden/n_heads (e.g.
        # 1024 hidden, 16 heads, head_dim 128): read it from metadata first,
        # falling back to hidden // n_heads only for older layouts.
        head_dim = int(_lookup(gguf, "attention.key_length", arch, 0)
                       or _lookup(gguf, "rope.dimension_count", arch, 0)
                       or (hidden_dim // n_heads if n_heads else 0))
        if n_heads == 0 and head_dim and layers and layers[0].attn_q:
            n_heads = gguf.tensor_infos[layers[0].attn_q].shape[0] // head_dim
        if n_kv_heads == 0 and head_dim and layers and layers[0].attn_k:
            n_kv_heads = gguf.tensor_infos[layers[0].attn_k].shape[0] // head_dim
        intermediate = int(_lookup(gguf, "feed_forward_length", arch, 0) or 0)
        if intermediate == 0 and layers:
            for src in (layers[0].ffn_up, layers[0].ffn_up_exps):
                if src and gguf.tensor_infos[src].shape:
                    intermediate = int(gguf.tensor_infos[src].shape[-2])
                    break
        ffn_gated = bool(layers and layers[0].ffn_gate)

        n_experts = int(_lookup(gguf, "expert_count", arch, 0) or 0)
        if n_experts == 0 and layers:
            for src in (layers[0].ffn_up_exps, layers[0].ffn_gate_exps):
                if src and gguf.tensor_infos[src].shape:
                    n_experts = int(gguf.tensor_infos[src].shape[0])
                    break
            if n_experts == 0 and layers[0].expert_ups:
                n_experts = max(layers[0].expert_ups) + 1
        n_experts_used = int(_lookup(gguf, "expert_used_count", arch, 0) or 0)

        for lr in layers:
            lr.blocks = _blocks(lr, gguf, n_experts)
        widest = max((lr.width for lr in layers), default=0)
        if widest:
            intermediate = max([widest] + [gguf.tensor_infos[lr.ffn_up].shape[0]
                                           for lr in layers if lr.ffn_up])
            ffn_gated = True

        if "rope_freqs.weight" in roles:
            globals_[Role.ROPE_FREQS.name] = "rope_freqs.weight"
        rope_theta = float(_lookup(gguf, "rope.freq_base", arch,
                                   1000000.0 if arch.startswith("qwen") or not
                                   arch.startswith(("llama", "gemma", "granite", "olmoe"))
                                   else 10000.0))
        stretch = 1.0
        if _lookup(gguf, "rope.scaling.type", arch) in (None, "linear"):
            stretch = float(_lookup(gguf, "rope.scaling.factor", arch, 0)
                            or _lookup(gguf, "rope.scale_linear", arch, 0) or 1.0)
        special = (_gemma(gguf, arch, n_layers, hidden_dim, n_heads, rope_theta, stretch)
                   if arch.startswith("gemma") else _granite(gguf, arch)
                   if arch.startswith("granite")
                   else _qwen35(gguf, arch, layers, roles, unrecognized, head_dim)
                   if arch in ("qwen35", "qwen35moe")
                   else _qwen4(gguf, arch, layers, roles, unrecognized, head_dim)
                   if arch == "qwen4exp" else {})
        output_norm = special.pop("output_norm", output_norm)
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
            context_length=int(_lookup(gguf, "context_length", arch, 2048)),
            rope_theta=rope_theta,
            rope_style="neox" if arch.startswith(("qwen", "gemma", "olmoe")) else "interleaved",
            rope_stretch=stretch,
            rope_freqs=globals_.get(Role.ROPE_FREQS.name),
            norm_eps=float(_lookup(gguf, "attention.layer_norm_rms_epsilon", arch, 1e-5)),
            ffn_gated=ffn_gated,
            n_experts=n_experts,
            n_experts_used=n_experts_used,
            # as llama.cpp does: by design, whatever expert_weights_norm says
            experts_normed=arch not in ("olmoe", "qwen2moe"),
            experts_scale=float(_lookup(gguf, "expert_weights_scale", arch, 0) or 1.0),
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

    def _sequence_tensors(self, layer: int) -> list[str]:
        return sorted(name for name, (role, at) in self.roles.items()
                      if at == layer and role == Role.STREAMS and ".ple_" in name)

    def describe(self) -> str:
        linear = [lr for lr in self.layers if lr.is_linear]
        lines = [
            f"architecture:   {self.architecture}",
            f"layers:         {self.n_layers}",
            f"heads:          {self.n_heads} (kv: {self.n_kv_heads}, head_dim: {self.head_dim})",
            *([f"linear layers:  {len(linear)} of {self.n_layers} "
               f"(heads: {linear[0].heads}, head_dim: {linear[0].head_dim})"] if linear else []),
            f"hidden:         {self.hidden_dim}"
            + (f" in {self.streams} parallel streams" if self.streams else ""),
            *([f"sequence table: up to {self.ngram.longest} tokens, before layer "
               f"{self.ngram.layer}"] if self.ngram else []),
            *([f"attention reads: at most {self.picks.most} blocks of {self.picks.block} tokens"]
              if self.picks else []),
            f"ffn:            {self.intermediate_dim}"
            + (" (gated)" if self.ffn_gated else " (non-gated)")
            + (f", experts {self.n_experts_used}/{self.n_experts}" if self.n_experts else ""),
            f"vocab:          {self.vocab_size}",
            f"context:        {self.context_length}",
            f"rope theta:     {self.rope_theta}",
            f"norm eps:       {self.norm_eps}",
            f"activation:     {self.activation}",
            *([f"window:         {self.window} tokens in {sum(self.windowed)} of "
               f"{self.n_layers} layers"] if self.window else []),
            f"tie embeddings:{' yes' if self.tie_embeddings else ' no'}",
            f"token embd:     {self.token_embd}",
            f"output norm:    {self.output_norm}",
            f"output:         {self.output or '<tied to token embd>'}",
            *([f"output mix:     {self.out_mix.down}, {self.out_mix.up}"] if self.out_mix else []),
            *([f"sequences from: {self.ngram.table}"] if self.ngram else []),
        ]
        for lr in self.layers:
            lines.append(f"blk.{lr.index}: " + ", ".join(
                f"{k}={v}" for k, v in (
                    ("attn_norm", lr.attn_norm), ("q", lr.attn_q), ("k", lr.attn_k),
                    ("v", lr.attn_v), ("o", lr.attn_o),
                    ("q_norm", lr.attn_q_norm), ("k_norm", lr.attn_k_norm),
                    ("attn_post_norm", lr.attn_post_norm), ("ffn_norm", lr.ffn_norm),
                    ("ffn_post_norm", lr.ffn_post_norm),
                    ("gate", lr.ffn_gate), ("up", lr.ffn_up), ("down", lr.ffn_down),
                    ("router", lr.router), ("gate_exps", lr.ffn_gate_exps),
                    ("up_exps", lr.ffn_up_exps), ("down_exps", lr.ffn_down_exps),
                    ("gate_shexp", lr.ffn_gate_shexp), ("up_shexp", lr.ffn_up_shexp),
                    ("down_shexp", lr.ffn_down_shexp), ("shared_gate", lr.shared_gate),
                    ("qkv", lr.attn_qkv), ("out_gate", lr.attn_gate), ("conv", lr.ssm_conv),
                    ("alpha", lr.ssm_alpha), ("beta", lr.ssm_beta), ("dt", lr.ssm_dt),
                    ("a", lr.ssm_a), ("out_norm", lr.ssm_norm),
                    *((f"{part}_mix_{name}", getattr(mixer, name))
                      for part, mixer in (("attn", lr.attn_mix), ("ffn", lr.ffn_mix)) if mixer
                      for name in ("down", "up", "inject")),
                    ("pick_q", lr.pick_q), ("pick_k", lr.pick_k),
                    ("pick_q_norm", lr.pick_q_norm), ("pick_k_norm", lr.pick_k_norm),
                    ("sequences", ", ".join(self._sequence_tensors(lr.index)) or None),
                ) if v is not None
            ))
            if lr.expert_gates:
                lines.append(f"    per-expert gates: {len(lr.expert_gates)} tensors")
            if lr.hybrid:
                lines.append(f"    hybrid (deferred): {lr.hybrid}")
        if self.unrecognized:
            lines.append("unrecognized: " + ", ".join(self.unrecognized))
        if self.skipped:
            lines.append(f"not used:     {len(self.skipped)} tensors of layers that only guess "
                         "ahead, for speed")
        for fault in self.faults:
            lines.append(f"problem:      {fault}")
        if self.deferred:
            lines.append("deferred:     " + ", ".join(self.deferred))
        return "\n".join(lines)


def _blocks(lr: LayerRoles, gguf: "GGUFFile", n_experts: int) -> list[Block]:
    """The experts of a layer in a row, the shared one last; none if it has no
    complete set of gated ones."""
    found: list[Block] = []
    start = 0
    if lr.ffn_gate_exps and lr.ffn_up_exps and lr.ffn_down_exps:
        width = int(gguf.tensor_infos[lr.ffn_up_exps].shape[1])
        for e in range(n_experts):
            found.append(Block(lr.ffn_gate_exps, lr.ffn_up_exps, lr.ffn_down_exps,
                               e, e, start, width))
            start += width
    elif lr.expert_ups and set(lr.expert_ups) == set(lr.expert_gates) == set(lr.expert_downs):
        for e, up in sorted(lr.expert_ups.items()):
            width = int(gguf.tensor_infos[up].shape[0])
            found.append(Block(lr.expert_gates[e], up, lr.expert_downs[e], None, e, start, width))
            start += width
    if found and lr.ffn_gate_shexp and lr.ffn_up_shexp and lr.ffn_down_shexp:
        found.append(Block(lr.ffn_gate_shexp, lr.ffn_up_shexp, lr.ffn_down_shexp, None, SHARED,
                           start, int(gguf.tensor_infos[lr.ffn_up_shexp].shape[0])))
    return found


def _granite(gguf: "GGUFFile", arch: str) -> dict:
    """Granite multiplies what enters the stream and the final scores by constants."""
    def value(key: str) -> float:
        return float(_lookup(gguf, key, arch, 0) or 0)
    return {"embed_scale": value("embedding_scale") or 1.0,
            "residual_scale": value("residual_scale") or 1.0,
            "logit_scale": 1.0 / (value("logit_scale") or 1.0),
            "attn_scale": value("attention.scale")}


def _assign(lr: LayerRoles, role: Role, name: str) -> None:
    if role == Role.ATTN_NORM:
        lr.attn_norm = name
    elif role == Role.ATTN_Q:
        lr.attn_q = name
    elif role == Role.ATTN_K:
        lr.attn_k = name
    elif role == Role.ATTN_V:
        lr.attn_v = name
    elif role == Role.ATTN_O:
        lr.attn_o = name
    elif role == Role.ATTN_Q_NORM:
        lr.attn_q_norm = name
    elif role == Role.ATTN_K_NORM:
        lr.attn_k_norm = name
    elif role == Role.FFN_NORM:
        lr.ffn_norm = name
    elif role == Role.ATTN_POST_NORM:
        lr.attn_post_norm = name
    elif role == Role.FFN_POST_NORM:
        lr.ffn_post_norm = name
    elif role == Role.FFN_GATE:
        lr.ffn_gate = name
    elif role == Role.FFN_UP:
        lr.ffn_up = name
    elif role == Role.FFN_DOWN:
        lr.ffn_down = name
    elif role == Role.ROUTER:
        lr.router = name
    elif role == Role.FFN_GATE_EXPS:
        lr.ffn_gate_exps = name
    elif role == Role.FFN_UP_EXPS:
        lr.ffn_up_exps = name
    elif role == Role.FFN_DOWN_EXPS:
        lr.ffn_down_exps = name
    elif role == Role.FFN_GATE_SHEXP:
        lr.ffn_gate_shexp = name
    elif role == Role.FFN_UP_SHEXP:
        lr.ffn_up_shexp = name
    elif role == Role.FFN_DOWN_SHEXP:
        lr.ffn_down_shexp = name
    elif role == Role.SHEXP_GATE:
        lr.shared_gate = name
    elif role == Role.FFN_GATE_EXP:
        lr.expert_gates[int(re.search(r"\.(\d+)\.weight$", name).group(1))] = name
    elif role == Role.FFN_UP_EXP:
        lr.expert_ups[int(re.search(r"\.(\d+)\.weight$", name).group(1))] = name
    elif role == Role.FFN_DOWN_EXP:
        lr.expert_downs[int(re.search(r"\.(\d+)\.weight$", name).group(1))] = name
    else:
        raise AssertionError(f"unhandled role {role}")


def iter_unrecognized(desc: ModelDesc) -> Iterable[str]:
    return iter(desc.unrecognized)
