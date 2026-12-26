"""Mixture-of-experts models against llama.cpp, on tiny random models of each family."""

from __future__ import annotations

import numpy as np
import pytest
from gguf import GGUFWriter

from tensortrace.exec import CharTokenizer, ExecutionStepper, OpType
from tensortrace.exec.batch import BatchRunner
from tensortrace.gguf import GGUFFile

HEADS, KV_HEADS, HEAD_DIM, DIM, VOCAB, INNER, EXPERTS = 4, 2, 16, 64, 64, 96, 4
SHARED = 40


FAMILIES = ("qwen3moe", "qwen2moe", "olmoe", "granitemoe", "granitemoe+shared", "granite", "llama")


def write_moe(path, family: str) -> None:
    """A random model of a family; "granite" is its ordinary, expert-less kind."""
    arch, _, shared = family.partition("+")
    kv_heads = HEADS if arch == "olmoe" else KV_HEADS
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
    w.add_head_count_kv(kv_heads)
    w.add_key_length(HEAD_DIM)
    w.add_value_length(HEAD_DIM)
    w.add_rope_freq_base(1e6)
    w.add_layer_norm_rms_eps(1e-6)
    if arch != "granite":
        w.add_expert_count(EXPERTS)
        w.add_expert_used_count(2)
        w.add_expert_feed_forward_length(INNER)
    if arch == "qwen2moe" or shared:
        w.add_expert_shared_feed_forward_length(SHARED)
    if arch.startswith("granite"):
        w.add_embedding_scale(12.0)
        w.add_residual_scale(0.22)
        w.add_logit_scale(6.0)
        w.add_attention_scale(0.05)
    w.add_vocab_size(VOCAB)
    w.add_tokenizer_model("no_vocab")
    w.add_tensor("token_embd.weight", noise(VOCAB, DIM))
    w.add_tensor("output_norm.weight", ones(DIM))
    w.add_tensor("output.weight", noise(VOCAB, DIM))
    for i in range(2):
        tensors = {
            "attn_norm": ones(DIM), "ffn_norm": ones(DIM),
            "attn_q": noise(HEADS * HEAD_DIM, DIM), "attn_k": noise(kv_heads * HEAD_DIM, DIM),
            "attn_v": noise(kv_heads * HEAD_DIM, DIM),
            "attn_output": noise(DIM, HEADS * HEAD_DIM),
            "ffn_gate_inp": noise(EXPERTS, DIM),
            "ffn_gate_exps": noise(EXPERTS, INNER, DIM),
            "ffn_up_exps": noise(EXPERTS, INNER, DIM),
            "ffn_down_exps": noise(EXPERTS, DIM, INNER),
        }
        if arch == "granite":
            tensors = {k: v for k, v in tensors.items() if not k.endswith(("_exps", "_inp"))}
            tensors |= {"ffn_gate": noise(INNER, DIM), "ffn_up": noise(INNER, DIM),
                        "ffn_down": noise(DIM, INNER)}
        if arch == "qwen3moe":      # normalizes each head
            tensors |= {"attn_q_norm": ones(HEAD_DIM), "attn_k_norm": ones(HEAD_DIM)}
        if arch == "olmoe":         # normalizes all heads together
            tensors |= {"attn_q_norm": 1 + noise(HEADS * HEAD_DIM),
                        "attn_k_norm": 1 + noise(kv_heads * HEAD_DIM)}
        if arch == "qwen2moe" or shared:
            tensors |= {"ffn_gate_shexp": noise(SHARED, DIM), "ffn_up_shexp": noise(SHARED, DIM),
                        "ffn_down_shexp": noise(DIM, SHARED)}
        if arch == "qwen2moe":
            tensors["ffn_gate_inp_shexp"] = noise(1, DIM)
            for part, heads in (("q", HEADS), ("k", kv_heads), ("v", kv_heads)):
                w.add_tensor(f"blk.{i}.attn_{part}.bias", noise(heads * HEAD_DIM))
        for name, values in tensors.items():
            w.add_tensor(f"blk.{i}.{name}.weight", values)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


class Ids(CharTokenizer):
    def encode(self, text: str) -> list[int]:
        return [5, 17, 42, 8]


def _llama_scores(path) -> list[np.ndarray]:
    llama = pytest.importorskip("llama_cpp")
    llama.llama_backend_init()
    model = llama.llama_model_load_from_file(
        str(path).encode(), llama.llama_model_default_params())
    assert model
    params = llama.llama_context_default_params()
    params.n_ctx = 64
    context = llama.llama_init_from_model(model, params)
    try:
        found = []
        for token in Ids(VOCAB).encode(""):
            batch = llama.llama_batch_get_one((llama.llama_token * 1)(token), 1)
            assert llama.llama_decode(context, batch) == 0
            found.append(np.ctypeslib.as_array(
                llama.llama_get_logits(context), (VOCAB,)).copy())
        return found
    finally:
        llama.llama_free(context)
        llama.llama_model_free(model)


@pytest.mark.parametrize("family", FAMILIES)
def test_scores_match_llamacpp(tmp_path, family: str) -> None:
    path = tmp_path / "moe.gguf"
    write_moe(path, family)
    with GGUFFile(path) as gguf:
        ours = [ev.values for ev in ExecutionStepper(gguf, Ids(VOCAB)).run("x")
                if ev.point.op == OpType.LOGITS]
        together = BatchRunner(gguf, Ids(VOCAB)).begin([Ids(VOCAB).encode("")])[0]
    theirs = _llama_scores(path)
    room = 0.004 * max(np.abs(scores).max() for scores in theirs)
    np.testing.assert_allclose(ours, theirs, atol=room)
    np.testing.assert_allclose(together, ours[-1], atol=room / 20)


def test_unknown_expert_models_are_refused(tmp_path) -> None:
    write_moe(tmp_path / "moe.gguf", "qwen3moe")
    with GGUFFile(tmp_path / "moe.gguf") as gguf:
        gguf.metadata["general.architecture"] = "deepseek2"
        with pytest.raises(ValueError, match="deepseek2"):
            ExecutionStepper(gguf, Ids(VOCAB))
