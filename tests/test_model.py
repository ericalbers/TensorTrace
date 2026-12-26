"""Architecture recognition tests (phase 3)."""

from __future__ import annotations

from pathlib import Path

from tensortrace.gguf import GGUFFile
from tensortrace.exec import ModelDesc, Role
from tensortrace.exec.model import resolve_tensor_name


def test_llama_model_resolution(llama_model_path: Path) -> None:
    with GGUFFile(llama_model_path) as gguf:
        desc = ModelDesc.from_gguf(gguf)

    assert desc.architecture == "llama"
    assert desc.n_layers == 2
    assert desc.n_heads == 4
    assert desc.n_kv_heads == 2
    assert desc.head_dim == 8
    assert desc.hidden_dim == 32
    assert desc.intermediate_dim == 48
    assert desc.vocab_size == 64
    assert desc.ffn_gated
    assert not desc.is_moe
    assert desc.tie_embeddings is False
    assert desc.token_embd == "token_embd.weight"
    assert desc.output == "output.weight"
    assert desc.output_norm == "output_norm.weight"
    assert desc.unrecognized == []

    assert desc.roles["blk.0.attn_q.weight"] == (Role.ATTN_Q, 0)
    assert desc.roles["blk.1.attn_k.weight"] == (Role.ATTN_K, 1)
    assert desc.roles["blk.0.ffn_gate.weight"] == (Role.FFN_GATE, 0)
    assert desc.roles["blk.1.ffn_down.weight"] == (Role.FFN_DOWN, 1)
    assert desc.roles["output_norm.weight"] == (Role.OUTPUT_NORM, -1)

    l0 = desc.layers[0]
    assert l0.is_complete_dense
    assert l0.attn_q == "blk.0.attn_q.weight"
    assert l0.ffn_norm == "blk.0.ffn_norm.weight"


def test_qwen2_moe_resolution(qwen2_moe_model_path: Path) -> None:
    with GGUFFile(qwen2_moe_model_path) as gguf:
        desc = ModelDesc.from_gguf(gguf)

    assert desc.architecture == "qwen3moe"
    assert desc.is_moe
    assert desc.n_experts == 4
    assert desc.n_experts_used == 2
    assert desc.rope_theta == 1000000.0

    l0 = desc.layers[0]
    assert l0.is_moe
    # qwen MoE names the router "ffn_gate.weight" alongside the *_exps tensors.
    assert l0.router == "blk.0.ffn_gate.weight"
    assert l0.ffn_gate is None
    assert l0.ffn_gate_exps == "blk.0.ffn_gate_exps.weight"
    assert l0.ffn_up_exps == "blk.0.ffn_up_exps.weight"
    assert l0.ffn_down_exps == "blk.0.ffn_down_exps.weight"
    assert desc.roles["blk.0.ffn_gate.weight"] == (Role.ROUTER, 0)
    assert desc.unrecognized == []


def test_llama_moe_resolution(llama_moe_model_path: Path) -> None:
    with GGUFFile(llama_moe_model_path) as gguf:
        desc = ModelDesc.from_gguf(gguf)

    assert desc.architecture == "llama"
    assert desc.is_moe
    assert desc.n_experts == 3

    l0 = desc.layers[0]
    assert l0.router == "blk.0.ffn_gate_inp.weight"
    assert l0.ffn_gate is None
    assert l0.expert_gates == {
        0: "blk.0.ffn_gate.0.weight",
        1: "blk.0.ffn_gate.1.weight",
        2: "blk.0.ffn_gate.2.weight",
    }
    assert desc.unrecognized == []


def test_name_resolution_units() -> None:
    assert resolve_tensor_name("token_embd.weight") == (Role.TOKEN_EMBD, -1)
    assert resolve_tensor_name("output.weight") == (Role.OUTPUT, -1)
    assert resolve_tensor_name("model.embed_tokens.weight") == (Role.TOKEN_EMBD, -1)
    assert resolve_tensor_name("lm_head.weight") == (Role.OUTPUT, -1)
    assert resolve_tensor_name("blk.3.attn_q.weight") == (Role.ATTN_Q, 3)
    assert resolve_tensor_name("model.layers.3.self_attn.q_proj.weight") == (Role.ATTN_Q, 3)
    assert resolve_tensor_name("blk.3.attn_output.weight") == (Role.ATTN_O, 3)
    assert resolve_tensor_name("model.layers.3.mlp.down_proj.weight") == (Role.FFN_DOWN, 3)
    assert resolve_tensor_name("blk.3.ffn_gate_inp.weight") == (Role.ROUTER, 3)
    assert resolve_tensor_name("model.layers.3.mlp.gate.weight") == (Role.ROUTER, 3)
    assert resolve_tensor_name("blk.3.ffn_gate.7.weight") == (Role.FFN_GATE_EXP, 3)
    assert resolve_tensor_name("blk.3.ffn_up.7.weight") == (Role.FFN_UP_EXP, 3)
    assert resolve_tensor_name("blk.3.ffn_down_exps.weight") == (Role.FFN_DOWN_EXPS, 3)
    assert resolve_tensor_name("blk.3.dt_proj.weight") == (Role.HYBRID, 3)
    assert resolve_tensor_name("some.weird.tensor") == (Role.UNRECOGNIZED, -1)
    assert resolve_tensor_name("blk.0.attn_q.bias") == (Role.UNRECOGNIZED, -1)  # aux, skipped


def test_custom_arch_still_resolves_via_names_and_own_metadata(tmp_path: Path) -> None:
    from conftest import _write_transformer_model

    path = _write_transformer_model(tmp_path / "custom.gguf", arch="custom")
    with GGUFFile(path) as gguf:
        desc = ModelDesc.from_gguf(gguf)

    assert desc.architecture == "custom"
    # The writer emits custom.* metadata keys and llama.cpp-style tensor names,
    # so even an unknown architecture resolves cleanly.
    assert desc.n_layers == 2
    assert desc.unrecognized == []
    assert desc.n_heads == 4
    assert desc.n_kv_heads == 2
