"""Qwen3.5, with or without experts."""

from __future__ import annotations

from ..roles import Role
from .draft import Draft

_LINEAR = {"attn_qkv": "attn_qkv.weight", "attn_gate": "attn_gate.weight",
           "ssm_conv": "ssm_conv1d.weight", "ssm_alpha": "ssm_alpha.weight",
           "ssm_beta": "ssm_beta.weight", "ssm_dt": "ssm_dt.bias", "ssm_a": "ssm_a",
           "ssm_norm": "ssm_norm.weight", "attn_o": "ssm_out.weight"}


def rules(draft: Draft) -> dict:
    """Qwen3.5: most layers have linear attention (:mod:`.linear`), the others a gate."""
    gguf, arch, layers = draft.gguf, draft.arch, draft.layers
    roles, unrecognized = draft.roles, draft.unrecognized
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
    return {"rope_dim": int(gguf.get(f"{arch}.rope.dimension_count", 0) or draft.head_dim),
            "faults": faults}
