"""Linear attention layers (Qwen3.5) against llama.cpp, and in every tool."""

from __future__ import annotations

import numpy as np
import pytest
from gguf import GGUFWriter
from test_family_parity import (  # noqa: F401  (they run here with this file's stepper)
    DIM, HEAD_DIM, HEADS, IDS, INNER, KV_HEADS, VOCAB, Ids, _llama_cpp_scores,
    test_a_removed_direction_is_not_written, test_activity_can_be_copied,
    test_an_explanation_adds_up, test_flow_lines_show_what_reaches_the_stream,
    test_lit_up_words_add_up, test_the_writers_of_a_difference_add_up,
    test_what_feeds_a_channel_adds_up_to_it,
)

from tensortrace.analysis.average import Average
from tensortrace.analysis.patching import patch_activity
from tensortrace.analysis.roles import survey
from tensortrace.edits import (
    EditOp, EditRecord, EditScope, Lifetime, PatchTable, scale_parts,
)
from tensortrace.edits.recipe import parse_part
from tensortrace.exec import ExecPoint, ExecutionStepper, ModelDesc, OpType, Recording
from tensortrace.exec.batch import BatchRunner
from tensortrace.exec.explain import Explainer
from tensortrace.exec.linear import outputs, weights
from tensortrace.exec.trace import PassRecorder, trace_object
from tensortrace.gguf import GGUFFile
from tensortrace.gguf.export import export_model
from tensortrace.scene.scene_graph import RowKind, SceneGraph

LINEAR_HEADS, SIZE = 6, 8
EXPERTS, WIDTH = 5, 16           # with the shared one as many neurons as INNER


def write(path, layers: int = 4, every: int = 2, key_heads: int = 3, ahead: int = 0,
          experts: int = 0) -> None:
    """Every ``every``-th layer has ordinary attention, the others linear."""
    rng = np.random.default_rng(3)

    def noise(*shape, size=0.3):
        return (rng.standard_normal(shape) * size).astype(np.float32)

    def near_one(n):
        return (1 + 0.3 * rng.standard_normal(n)).astype(np.float32)

    arch = "qwen35moe" if experts else "qwen35"
    w = GGUFWriter(path, arch=arch)
    w.add_context_length(64)
    w.add_embedding_length(DIM)
    w.add_block_count(layers + ahead)
    w.add_feed_forward_length(INNER)
    w.add_head_count(HEADS)
    w.add_head_count_kv(KV_HEADS)
    w.add_key_length(HEAD_DIM)
    w.add_value_length(HEAD_DIM)
    w.add_rope_dimension_count(HEAD_DIM // 2)
    w.add_array(f"{arch}.rope.dimension_sections", [2, 1, 1, 0])
    w.add_rope_freq_base(10000.0)
    w.add_layer_norm_rms_eps(1e-6)
    w.add_vocab_size(VOCAB)
    w.add_tokenizer_model("no_vocab")
    for key, value in (("ssm.conv_kernel", 4), ("ssm.state_size", SIZE),
                       ("ssm.group_count", key_heads), ("ssm.time_step_rank", LINEAR_HEADS),
                       ("ssm.inner_size", LINEAR_HEADS * SIZE), ("full_attention_interval", every)):
        w.add_uint32(f"{arch}.{key}", value)
    if experts:
        w.add_expert_count(experts)
        w.add_expert_used_count(2)
        w.add_expert_feed_forward_length(WIDTH)
        w.add_expert_shared_feed_forward_length(WIDTH)
    if ahead:
        w.add_uint32(f"{arch}.nextn_predict_layers", ahead)
    w.add_tensor("token_embd.weight", noise(VOCAB, DIM))
    w.add_tensor("output_norm.weight", near_one(DIM))
    for i in range(layers + ahead):
        tensors = {"attn_norm": near_one(DIM), "post_attention_norm": near_one(DIM),
                   "ffn_gate": noise(INNER, DIM), "ffn_up": noise(INNER, DIM),
                   "ffn_down": noise(DIM, INNER)}
        if experts:
            tensors = {k: v for k, v in tensors.items() if "ffn" not in k} | {
                "ffn_gate_inp": noise(experts, DIM), "ffn_gate_inp_shexp": noise(1, DIM),
                **{f"ffn_{p}_exps": noise(experts, WIDTH, DIM) for p in ("gate", "up")},
                **{f"ffn_{p}_shexp": noise(WIDTH, DIM) for p in ("gate", "up")},
                "ffn_down_exps": noise(experts, DIM, WIDTH), "ffn_down_shexp": noise(DIM, WIDTH)}
        if (i + 1) % every == 0 or i >= layers:
            tensors |= {"attn_q": noise(2 * HEADS * HEAD_DIM, DIM),
                        "attn_k": noise(KV_HEADS * HEAD_DIM, DIM),
                        "attn_v": noise(KV_HEADS * HEAD_DIM, DIM),
                        "attn_output": noise(DIM, HEADS * HEAD_DIM),
                        "attn_q_norm": near_one(HEAD_DIM), "attn_k_norm": near_one(HEAD_DIM)}
        else:
            rows = (2 * key_heads + LINEAR_HEADS) * SIZE
            tensors |= {"attn_qkv": noise(rows, DIM), "attn_gate": noise(LINEAR_HEADS * SIZE, DIM),
                        "ssm_conv1d": noise(rows, 4, size=0.6), "ssm_norm": near_one(SIZE),
                        "ssm_alpha": noise(LINEAR_HEADS, DIM), "ssm_beta": noise(LINEAR_HEADS, DIM),
                        "ssm_out": noise(DIM, LINEAR_HEADS * SIZE)}
            w.add_tensor(f"blk.{i}.ssm_dt.bias", noise(LINEAR_HEADS))
            w.add_tensor(f"blk.{i}.ssm_a", -near_one(LINEAR_HEADS))
        for name, values in tensors.items():
            w.add_tensor(f"blk.{i}.{name}.weight", values)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def _scores(stepper) -> np.ndarray:
    return np.array([ev.values for ev in stepper.run("x") if ev.point.op == OpType.LOGITS])


@pytest.fixture(params=[0, EXPERTS])
def stepper(request, tmp_path):
    write(tmp_path / "tiny.gguf", experts=request.param)       # linear, full, linear, full
    with GGUFFile(tmp_path / "tiny.gguf") as gguf:
        yield ExecutionStepper(gguf, Ids(VOCAB))


@pytest.mark.parametrize("case", [dict(), dict(key_heads=6), dict(layers=8, every=4),
                                  dict(experts=EXPERTS), dict(experts=8, layers=8, every=4)])
def test_matches_llama_cpp(case, tmp_path) -> None:
    path = tmp_path / "tiny.gguf"
    write(path, **case)
    theirs = _llama_cpp_scores(path)
    with GGUFFile(path) as gguf:
        ours = _scores(ExecutionStepper(gguf, Ids(VOCAB)))
        runner, streams = BatchRunner(gguf, Ids(VOCAB)), []
        runner.begin([IDS], on_pass=lambda layer, attention, x: streams.append(x))
        together = runner.next_scores(streams[-1])
        runner.stepper.logits_chunk = 5         # its best must be found across pieces
        assert np.array_equal(runner.likeliest(streams[-1]), np.argmax(together, axis=1))
        # in pieces, and with a step back in between
        runner.begin([IDS[:7]])
        runner.trim(0, 5)
        pieces = runner.extend([0], [IDS[5:]])[0]
    np.testing.assert_allclose(ours, theirs, atol=0.02 * np.abs(theirs).max())
    np.testing.assert_allclose(together, ours, atol=1e-3 * np.abs(theirs).max())
    np.testing.assert_allclose(pieces, ours[-1], atol=1e-3 * np.abs(theirs).max())


def test_layers_that_guess_ahead_are_left_out(tmp_path) -> None:
    write(tmp_path / "ahead.gguf", ahead=1)
    with GGUFFile(tmp_path / "ahead.gguf") as gguf:
        assert ModelDesc.from_gguf(gguf).n_layers == 4
        assert np.isfinite(_scores(ExecutionStepper(gguf, Ids(VOCAB)))).all()


def test_the_weights_are_what_the_memory_gives() -> None:
    rng = np.random.default_rng(0)
    q, keys, values = (rng.standard_normal((3, n, d)).astype(np.float32)
                       for n, d in ((4, 5), (9, 7), (9, 5)))
    keys[..., 5:] = 1 / (1 + np.exp(-keys[..., 5:]))
    keys[..., :5] /= np.linalg.norm(keys[..., :5], axis=-1, keepdims=True)
    np.testing.assert_allclose(weights(q, keys) @ values, outputs(q, keys, values), atol=1e-5)


def test_what_a_head_owes_to_each_token_adds_up(stepper) -> None:
    """The hop behind a head finds all of its output, in both kinds of layer."""
    from tensortrace.exec import linear
    recording, last = Recording.of_run(stepper, "x"), len(IDS) - 1
    explainer, passes = Explainer(stepper), [recording.passes(t) for t in range(len(IDS))]
    toward = np.random.default_rng(2).standard_normal(DIM).astype(np.float32)
    parts, _ = explainer._split(toward, passes[last], 4, False, last, lambda: False)
    for layer in (2, 3):
        roles = stepper.model.layers[layer]
        assert roles.is_linear == (layer == 2)
        part = next(p for p in parts if (p.kind, p.layer) == ("head", layer))
        source, back = explainer._behind_head(part, toward, passes)
        assert 0 <= source <= last and np.isfinite(back).all()
        if roles.is_linear:
            rows = slice(part.index * SIZE, (part.index + 1) * SIZE)
            seen = np.stack([p[layer].attn_in for p in passes])
            found = linear.origins(
                stepper.read, lambda name, x: x @ stepper.read(name).T, roles, 1e-6, part.index,
                toward @ stepper.read(roles.attn_o)[:, rows],
                passes[last][layer].attention[part.index], seen)
            assert (found * seen).sum() == pytest.approx(part.amount, rel=1e-3)


def test_a_head_is_named_by_its_own_layer(stepper) -> None:
    assert parse_part("L0.H5", stepper.model) == ("head", 0, 5)
    with pytest.raises(ValueError, match="head 5 does not exist; use 0-3"):
        parse_part("L1.H5", stepper.model)


@pytest.mark.parametrize("layer,head", [(0, 5), (1, 3)])
def test_silencing_a_head_is_the_same_everywhere(stepper, layer, head, tmp_path) -> None:
    gguf, by_edit, by_weights = stepper.gguf, PatchTable(), PatchTable()
    by_edit.put(EditRecord(f"act.blk.{layer}.head", (head, slice(None)), EditOp.ZERO, 0.0,
                           EditScope.ACTIVATION, Lifetime.SESSION, "",
                           ExecPoint(-1, OpType.EMBED_LOOKUP, 0)))
    by_weights.add_surgery(scale_parts(stepper.model, [("head", layer, head)], 0.0))
    wanted = _scores(ExecutionStepper(gguf, Ids(VOCAB), patch_table=by_edit))
    near = 1e-4 * np.abs(wanted).max()
    assert np.abs(wanted - _scores(stepper)).max() > 10 * near
    np.testing.assert_allclose(
        _scores(ExecutionStepper(gguf, Ids(VOCAB), patch_table=by_weights)), wanted, atol=near)
    edited = ExecutionStepper(gguf, Ids(VOCAB), patch_table=by_weights)
    export_model(gguf, tmp_path / "out.gguf", edited.read, by_weights.surgeries[0].tensors)
    np.testing.assert_allclose(_llama_cpp_scores(tmp_path / "out.gguf"), wanted,
                               atol=0.02 * np.abs(wanted).max())


def test_a_masked_token_is_not_read(stepper) -> None:
    table = PatchTable()
    table.put(EditRecord("act.blk.0.attention", (2, 3), EditOp.MASK, 0.0, EditScope.ACTIVATION,
                         Lifetime.SESSION, "", ExecPoint(-1, OpType.EMBED_LOOKUP, 0)))
    record = PassRecorder(stepper.model)
    for ev in ExecutionStepper(stepper.gguf, Ids(VOCAB), patch_table=table).run("x"):
        record.on_event(ev)
    attention = record.layers[0].attention
    assert attention[2, 3] == 0 and np.count_nonzero(attention) == attention.size - 1


def test_copied_heads_fit_every_layer(stepper) -> None:
    class Two(Ids):
        def encode(self, text):
            return [5, 17, ord(text), 8]

    one, two = BatchRunner(stepper.gguf, Two(VOCAB)).begin([Two(VOCAB).encode(t) for t in "01"])
    found = patch_activity(stepper.gguf, Two(VOCAB), "0", "1",
                           int(np.argmax(one - two)), int(np.argmin(one - two)))
    assert found.heads.shape == (4, LINEAR_HEADS)
    assert np.isnan(found.heads[1::2, HEADS:]).all() and np.isfinite(found.heads[::2]).all()


def test_every_head_is_surveyed(stepper) -> None:
    class Spelled(Ids):
        def encode(self, text):
            return [ord(c) % VOCAB for c in text[-6:]]

    found = survey(stepper.gguf, Spelled(VOCAB))
    assert found.heads == [LINEAR_HEADS, HEADS] * 2
    assert (found.looks >= 0).all() and (found.looks <= 1).all()
    assert (found.tells[::2] > 0).all() and not found.tells[1::2, HEADS:].any()


def test_the_scene_shows_each_layers_heads(stepper) -> None:
    graph = SceneGraph(stepper.model)
    for ev in stepper.run("x"):
        graph.on_event(ev)
    assert [graph.rows[RowKind.HEAD, n].n_source for n in range(4)] == [LINEAR_HEADS, HEADS] * 2
    assert {arc.layer for arc in graph.arcs} == {0, 1, 2, 3}
    assert all(0 < arc.weight <= 1 for arc in graph.arcs)
    record = PassRecorder(stepper.model)
    for ev in stepper.run("x"):
        record.on_event(ev)
    trace = trace_object(stepper, record, "head", 2, 5)
    assert trace.inputs and trace.outputs


def test_averaging_is_refused(stepper) -> None:
    with pytest.raises(ValueError, match="linear attention.*cannot be averaged"):
        Average(stepper.gguf, stepper.gguf)


def test_rows_of_mostly_zeros_are_recorded_small(tmp_path, monkeypatch) -> None:
    """Large expert layers would otherwise fill the memory within a few tokens."""
    from tensortrace.exec import recording as module

    write(tmp_path / "tiny.gguf", experts=30)           # 2 of them and the shared one run
    with GGUFFile(tmp_path / "tiny.gguf") as gguf:
        stepper = ExecutionStepper(gguf, Ids(VOCAB))
        whole = Recording.of_run(stepper, "x")
        monkeypatch.setattr(module, "_LARGE", 100)
        small = Recording.of_run(stepper, "x")
    packed = {ev.point.op for ev in small.events if isinstance(ev, module.SparseEvent)}
    assert packed == {OpType.FFN_GATE, OpType.FFN_UP, OpType.ACTIVATION}
    assert small.n_bytes < 0.6 * whole.n_bytes
    small.save(tmp_path / "run.ttrec")
    again = Recording.load(tmp_path / "run.ttrec")
    for one, two, three in zip(whole.events, small.events, again.events, strict=True):
        assert one.point == two.point == three.point
        if one.values is not None:
            np.testing.assert_array_equal(one.values, two.values)
            np.testing.assert_array_equal(one.values, three.values)
