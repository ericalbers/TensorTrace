"""Mixture-of-experts gating against llama.cpp, on a tiny random model."""

from __future__ import annotations

import numpy as np
import pytest
from gguf import GGUFWriter

from tensortrace.exec import CharTokenizer, ExecutionStepper, OpType
from tensortrace.gguf import GGUFFile

HEADS, KV_HEADS, HEAD_DIM, DIM, VOCAB, INNER, EXPERTS = 4, 2, 16, 64, 64, 96, 4


def _write(path, arch: str, shared_expert: bool = False) -> None:
    rng = np.random.default_rng(3)

    def noise(*shape):
        return (rng.standard_normal(shape) * 0.3).astype(np.float32)

    def ones(n):
        return np.ones(n, dtype=np.float32)

    w = GGUFWriter(path, arch=arch)
    w.add_context_length(64)
    w.add_embedding_length(DIM)
    w.add_block_count(2)
    w.add_feed_forward_length(INNER)
    w.add_head_count(HEADS)
    w.add_head_count_kv(KV_HEADS)
    w.add_key_length(HEAD_DIM)
    w.add_value_length(HEAD_DIM)
    w.add_rope_freq_base(1e6)
    w.add_layer_norm_rms_eps(1e-6)
    w.add_expert_count(EXPERTS)
    w.add_expert_used_count(2)
    w.add_expert_feed_forward_length(INNER)
    w.add_vocab_size(VOCAB)
    w.add_tokenizer_model("no_vocab")
    w.add_tensor("token_embd.weight", noise(VOCAB, DIM))
    w.add_tensor("output_norm.weight", ones(DIM))
    w.add_tensor("output.weight", noise(VOCAB, DIM))
    for i in range(2):
        tensors = {
            "attn_norm": ones(DIM), "ffn_norm": ones(DIM),
            "attn_q": noise(HEADS * HEAD_DIM, DIM), "attn_k": noise(KV_HEADS * HEAD_DIM, DIM),
            "attn_v": noise(KV_HEADS * HEAD_DIM, DIM),
            "attn_output": noise(DIM, HEADS * HEAD_DIM),
            "attn_q_norm": ones(HEAD_DIM), "attn_k_norm": ones(HEAD_DIM),
            "ffn_gate_inp": noise(EXPERTS, DIM),
            "ffn_gate_exps": noise(EXPERTS, INNER, DIM),
            "ffn_up_exps": noise(EXPERTS, INNER, DIM),
            "ffn_down_exps": noise(EXPERTS, DIM, INNER),
        }
        if shared_expert:
            tensors["ffn_gate_shexp"] = noise(INNER, DIM)
        for name, values in tensors.items():
            w.add_tensor(f"blk.{i}.{name}.weight", values)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


class _Ids(CharTokenizer):
    def encode(self, text: str) -> list[int]:
        return [5, 17, 42, 8]


def test_qwen3_moe_matches_llamacpp(tmp_path) -> None:
    llama = pytest.importorskip("llama_cpp")
    path = tmp_path / "moe.gguf"
    _write(path, "qwen3moe")
    with GGUFFile(path) as gguf:
        ours = [ev.values for ev in ExecutionStepper(gguf, _Ids(VOCAB)).run("x")
                if ev.point.op == OpType.LOGITS]
    llama.llama_backend_init()
    model = llama.llama_model_load_from_file(
        str(path).encode(), llama.llama_model_default_params())
    assert model
    params = llama.llama_context_default_params()
    params.n_ctx = 64
    context = llama.llama_init_from_model(model, params)
    try:
        for token, scores in zip(_Ids(VOCAB).encode(""), ours, strict=True):
            batch = llama.llama_batch_get_one((llama.llama_token * 1)(token), 1)
            assert llama.llama_decode(context, batch) == 0
            theirs = np.ctypeslib.as_array(llama.llama_get_logits(context), (VOCAB,))
            np.testing.assert_allclose(scores, theirs, atol=0.03)   # scores reach 7
    finally:
        llama.llama_free(context)
        llama.llama_model_free(model)


def test_a_shared_expert_is_refused(tmp_path) -> None:
    _write(tmp_path / "moe.gguf", "qwen2moe", shared_expert=True)
    with GGUFFile(tmp_path / "moe.gguf") as gguf:
        with pytest.raises(ValueError, match="shared expert"):
            ExecutionStepper(gguf, _Ids(VOCAB))
