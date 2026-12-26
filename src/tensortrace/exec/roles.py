"""What each tensor of a model does, told from its name.

Two naming schemes are recognized:

- **llama.cpp style** (what real converted GGUFs use): ``token_embd.weight``,
  ``blk.N.attn_norm.weight``, ``blk.N.attn_q/k/v/output.weight``,
  ``blk.N.ffn_norm.weight``, ``blk.N.ffn_gate/up/down.weight``,
  ``output_norm.weight``, ``output.weight``; MoE adds ``ffn_gate_inp``
  (llama), ``ffn_gate.weight`` (qwen router) + ``ffn_gate_exps`` /
  ``ffn_up_exps`` / ``ffn_down_exps``, or per-expert
  ``ffn_gate.{e}`` / ``ffn_up.{e}`` / ``ffn_down.{e}``.
- **HF style** (unconverted checkpoints): ``model.embed_tokens``,
  ``model.layers.N.self_attn.{q,k,v,o}_proj``, ``mlp.{gate,up,down}_proj``.

Tensors with other names are listed in ``ModelDesc.unrecognized``, and
:mod:`.support` refuses a model that lacks what a layer needs.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import TYPE_CHECKING

from .experts import SHARED, Block
from .streams import Mixer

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


LAYER_GLOBAL = -1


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
        return Role.UNRECOGNIZED, LAYER_GLOBAL

    for role, pattern in _NAME_PATTERNS:
        m = pattern.match(name)
        if m is None:
            continue
        groups = [g for g in m.groups() if g is not None]
        if not groups:
            return role, LAYER_GLOBAL
        return role, int(groups[0])

    layer = -1
    m = re.search(r"(?:^blk\.|layers\.)(\d+)", name)
    if m:
        layer = int(m.group(1))
    lowered = name.lower()
    if any(hint in lowered for hint in _HYBRID_HINTS):
        return Role.HYBRID, layer
    return Role.UNRECOGNIZED, LAYER_GLOBAL


def assign(lr: LayerRoles, role: Role, name: str) -> None:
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


def expert_blocks(lr: LayerRoles, gguf: "GGUFFile", n_experts: int) -> list[Block]:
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
