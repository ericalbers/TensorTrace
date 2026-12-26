"""Qwen 4 (parallel streams, the table of token sequences, the filter) against llama.cpp."""

from __future__ import annotations

import numpy as np
import pytest
from gguf import GGUFValueType, GGUFWriter
from test_family_parity import DIM, HEAD_DIM, HEADS, IDS, KV_HEADS, VOCAB, Ids, _llama_cpp_scores

from tensortrace.edits import EditOp, EditRecord, EditScope, Lifetime, PatchTable
from tensortrace.exec import ExecPoint, ExecutionStepper, OpType
from tensortrace.exec.batch import BatchRunner
from tensortrace.exec.support import find_models, identify
from tensortrace.gguf import GGUFFile

STREAMS, RANK = 3, 4
KEY_HEADS, LINEAR_HEADS, SIZE = 3, 6, 8
EXPERTS, WIDTH = 5, 16
PICK_HEADS, PICK_SIZE = 5, HEAD_DIM
LONGEST, EACH = 3, 2
_UINT64S = (GGUFValueType.ARRAY, GGUFValueType.UINT64)


def write(path, layers: int = 4, every: int = 2, stacked: bool = True, most: int = 64,
          table: bool = True, ahead: int = 0, split: int = 0, seed: int = 3) -> None:
    """``most`` tokens pass the filter, in blocks of 2; ``split`` tensors go in a file."""
    rng = np.random.default_rng(seed)

    def noise(*shape, size=0.3):
        return (rng.standard_normal(shape) * size).astype(np.float32)

    def near_one(n):
        return (1 + 0.3 * rng.standard_normal(n)).astype(np.float32)

    arch, wide = "qwen4exp", STREAMS * DIM
    w = GGUFWriter(path, arch=arch, split_max_tensors=split)
    w.add_context_length(64)
    w.add_embedding_length(DIM)
    w.add_block_count(layers + ahead)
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
    w.add_expert_count(EXPERTS)
    w.add_expert_used_count(2)
    w.add_expert_feed_forward_length(WIDTH)
    w.add_expert_shared_feed_forward_length(WIDTH)
    for key, value in (
            ("ssm.conv_kernel", 4), ("ssm.state_size", SIZE), ("ssm.group_count", KEY_HEADS),
            ("ssm.time_step_rank", LINEAR_HEADS), ("ssm.inner_size", LINEAR_HEADS * SIZE),
            ("full_attention_interval", every), ("hyper_connection.count", STREAMS),
            ("hyper_connection.low_rank", RANK), ("attention.indexer.head_count", PICK_HEADS),
            ("attention.indexer.key_length", PICK_SIZE), ("attention.indexer.top_k", most)):
        w.add_uint32(f"{arch}.{key}", value)
    ordinary = [(i + 1) % every == 0 or i >= layers for i in range(layers + ahead)]
    w.add_array(f"{arch}.attention.compress_ratios", [2 * o for o in ordinary])
    if ahead:
        w.add_uint32(f"{arch}.nextn_predict_layers", ahead)
    hashes, row = (LONGEST - 1) * EACH, DIM // ((LONGEST - 1) * EACH)
    if table:
        sizes = [11, 13, 17, 19]
        w.add_array(f"{arch}.ple.layers", [every])
        for key, value in (("ngram_size", LONGEST), ("heads_per_ngram", EACH),
                           ("conv_kernel", 4), ("eos_token_id", IDS[4])):
            w.add_uint32(f"{arch}.ple.{key}", value)
        w.add_uint32(f"{arch}.embedding_length_per_layer_input", row)
        for key, values in (("layer_multipliers", [23703573157769, 20109073645365, 8052911324071]),
                            ("head_offsets", [0, 11, 24, 41]), ("head_vocab_sizes", sizes)):
            w.add_key_value(f"{arch}.ple.{key}", values, *_UINT64S)
        assert len(sizes) == hashes and row * hashes == DIM
        w.add_tensor("per_layer_token_embd.weight", noise(sum(sizes), row))

    def two(first, second, both, a, b):
        return ({both: np.concatenate([a, b])} if stacked else {first: a, second: b})

    w.add_tensor("token_embd.weight", noise(VOCAB, DIM))
    w.add_tensor("output.weight", noise(VOCAB, DIM))
    for part, values in (("norm", near_one(wide)), ("down", noise(RANK, wide)),
                         ("up", noise(wide, RANK, size=1.0))):
        w.add_tensor(f"output_hc_{part}.weight", values)
    for i in range(layers + ahead):
        tensors = {
            "ffn_gate_inp": noise(EXPERTS, DIM), "ffn_gate_inp_shexp": noise(DIM),
            **{f"ffn_{p}_exps": noise(EXPERTS, WIDTH, DIM) for p in ("gate", "up")},
            **{f"ffn_{p}_shexp": noise(WIDTH, DIM) for p in ("gate", "up")},
            "ffn_down_exps": noise(EXPERTS, DIM, WIDTH), "ffn_down_shexp": noise(DIM, WIDTH)}
        for part in ("attn", "ffn"):
            tensors |= {f"hc_{part}_norm": near_one(wide),
                        f"hc_{part}_up": noise(wide, RANK, size=1.0),
                        **two(f"hc_{part}_down", f"hc_{part}_inject", f"hc_{part}_down_inject",
                              noise(RANK, wide), noise(STREAMS, wide))}
        if ordinary[i]:
            tensors |= {"attn_q": noise(2 * HEADS * HEAD_DIM, DIM),
                        "attn_k": noise(KV_HEADS * HEAD_DIM, DIM),
                        "attn_v": noise(KV_HEADS * HEAD_DIM, DIM),
                        "attn_output": noise(DIM, HEADS * HEAD_DIM),
                        "attn_q_norm": near_one(HEAD_DIM), "attn_k_norm": near_one(HEAD_DIM),
                        "indexer.q_proj": noise(PICK_HEADS * PICK_SIZE, DIM),
                        "indexer.k_proj": noise(PICK_SIZE, DIM),
                        "indexer.q_norm": near_one(PICK_SIZE),
                        "indexer.k_norm": near_one(PICK_SIZE)}
        else:
            rows = (2 * KEY_HEADS + LINEAR_HEADS) * SIZE
            tensors |= {**two("attn_qkv", "attn_gate", "attn_qkv_gate",
                              noise(rows, DIM), noise(LINEAR_HEADS * SIZE, DIM)),
                        **two("ssm_beta", "ssm_alpha", "ssm_beta_alpha",
                              noise(LINEAR_HEADS, DIM), noise(LINEAR_HEADS, DIM)),
                        "ssm_conv1d": noise(rows, 4, size=0.6), "ssm_norm": near_one(SIZE),
                        "ssm_out": noise(DIM, LINEAR_HEADS * SIZE)}
            w.add_tensor(f"blk.{i}.ssm_dt.bias", noise(LINEAR_HEADS))
            w.add_tensor(f"blk.{i}.ssm_a", -near_one(LINEAR_HEADS))
        if table and i == every:
            tensors |= {"ple_key": noise(wide, DIM), "ple_value": noise(DIM, DIM),
                        "ple_norm_key": near_one(wide), "ple_norm_query": near_one(wide),
                        "ple_norm_conv": near_one(wide), "ple_conv1d": noise(wide, 4, size=0.6)}
        for part in ("enorm", "hnorm", "hc_head_norm", "hc_head_down", "hc_head_up", "eh_proj"):
            if i >= layers:
                tensors[f"nextn.{part}"] = {
                    "enorm": near_one(DIM), "hnorm": near_one(wide), "hc_head_norm": near_one(wide),
                    "hc_head_down": noise(RANK, wide), "hc_head_up": noise(wide, RANK),
                    "eh_proj": noise(DIM, 2 * DIM)}[part]
        for name, values in tensors.items():
            w.add_tensor(f"blk.{i}.{name}.weight", values)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def _scores(stepper) -> np.ndarray:
    return np.array([ev.values for ev in stepper.run("x") if ev.point.op == OpType.LOGITS])


@pytest.mark.parametrize("case", [
    dict(table=False), dict(), dict(stacked=False), dict(layers=8, every=4), dict(ahead=1),
    dict(most=4), dict(most=2, seed=5)])
def test_matches_llama_cpp(case, tmp_path) -> None:
    path = tmp_path / "tiny.gguf"
    write(path, **case)
    theirs = _llama_cpp_scores(path)
    with GGUFFile(path) as gguf:
        ours = _scores(ExecutionStepper(gguf, Ids(VOCAB)))
        runner = BatchRunner(gguf, Ids(VOCAB))
        whole = runner.begin([IDS])[0]
        other = runner.begin([IDS[:3], IDS])[1]     # prompts do not mix
        runner.begin([IDS[:7]])                     # in pieces, with a step back in between
        runner.trim(0, 5)
        pieces = runner.extend([0], [IDS[5:]])[0]
    np.testing.assert_allclose(ours, theirs, atol=0.02 * np.abs(theirs).max())
    for scores in (whole, other, pieces):
        np.testing.assert_allclose(scores, ours[-1], atol=1e-3 * np.abs(theirs).max())


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    path = tmp_path_factory.mktemp("qwen4") / "tiny.gguf"
    write(path)
    return path


def test_a_model_in_several_files_is_one_model(tiny, tmp_path) -> None:
    write(tmp_path / "part", split=40)
    parts = sorted(tmp_path.glob("*.gguf"))
    assert len(parts) > 2
    found = find_models(tmp_path)
    assert [f.path for f in found] == parts[:1] and found[0].problem is None
    assert found[0].size == sum(p.stat().st_size for p in parts)
    with GGUFFile(tiny) as whole, GGUFFile(parts[1]) as split:      # any part will do
        assert sorted(whole.tensor_infos) == sorted(split.tensor_infos)
        np.testing.assert_array_equal(_scores(ExecutionStepper(whole, Ids(VOCAB))),
                                      _scores(ExecutionStepper(split, Ids(VOCAB))))
    parts[2].unlink()
    assert parts[2].name in identify(parts[0]).problem
    with pytest.raises(FileNotFoundError, match=parts[2].name):
        GGUFFile(parts[0])


def _refusal(path, metadata=None, without=()) -> str:
    """Why a file is refused that has other settings or lacks tensors."""
    from tensortrace.exec import ModelDesc
    from tensortrace.exec.support import check
    with GGUFFile(path) as gguf:
        gguf.metadata |= {f"qwen4exp.{k}": v for k, v in (metadata or {}).items()}
        for name in without:
            del gguf.tensor_infos[name]
        model = ModelDesc.from_gguf(gguf)
        model.describe()        # still works, to see what is wrong
        with pytest.raises(ValueError, match="cannot execute qwen4exp") as refused:
            check(model, gguf)
    return str(refused.value)


@pytest.mark.parametrize("name, words", [
    *((f"blk.1.indexer.{part}.weight", "layer 1's attention filter")
      for part in ("q_proj", "k_proj", "q_norm", "k_norm")),
    ("blk.2.hc_attn_up.weight", "parallel streams"), ("blk.0.hc_ffn_inject.weight", "parallel"),
    ("output_hc_down.weight", "parallel streams"), ("blk.2.ple_key.weight", "token sequences"),
    ("per_layer_token_embd.weight", "token sequences")])
def test_a_missing_tensor_is_not_passed_over(tiny, name, words) -> None:
    assert words in _refusal(tiny, without=[name])


@pytest.mark.parametrize("metadata, words", [
    ({"attention.compress_ratios": [0, 2, 0, 4]}, "attention filter are not valid"),
    ({"attention.compress_ratios": [0, 1, 0, 1]}, "attention filter are not valid"),
    ({"attention.compress_ratios": [0, 2]}, "not described for every layer"),
    ({"attention.indexer.top_k": 3}, "attention filter are not valid"),
    ({"attention.indexer.top_k": 0}, "attention filter are not valid"),
    ({"ple.layers": [0, 2]}, "not to [0, 2]"), ({"ple.layers": [9]}, "not to [9]"),
    ({"ple.layers": [1]}, "one layer with linear attention"),       # as in llama.cpp
    ({"ple.head_offsets": [0, 11]}, "token sequences are not valid"),
    ({"ple.head_vocab_sizes": [11, 13, 17, 99]}, "token sequences are not valid"),
    ({"ssm.group_count": 5}, "linear attention"), ({"ssm.inner_size": 7}, "linear attention"),
    ({"ssm.state_size": 7}, "linear attention")])
def test_settings_that_cannot_be_right_are_refused(tiny, metadata, words) -> None:
    assert words in _refusal(tiny, metadata)


def test_stacked_matrices_that_do_not_divide_are_refused(tiny) -> None:
    from dataclasses import replace
    with GGUFFile(tiny) as gguf:
        info = replace(gguf.tensor_infos["blk.0.ssm_beta.weight"], name="blk.9.ssm_beta_alpha.weight",
                       shape=(2 * LINEAR_HEADS, DIM), n_elements=2 * LINEAR_HEADS * DIM, n_bytes=1001)
        gguf.tensor_infos = {info.name: info}
        with pytest.raises(ValueError, match="cannot take blk.9.ssm_beta_alpha"):
            gguf._unstack()


def test_the_description_names_every_tensor(tmp_path) -> None:
    from tensortrace.exec import ModelDesc
    write(tmp_path / "tiny.gguf", ahead=1)
    with GGUFFile(tmp_path / "tiny.gguf") as gguf:
        model = ModelDesc.from_gguf(gguf)
        text = model.describe()
        assert not model.unrecognized and not model.deferred and "guess ahead" in text
        assert all(n.startswith("blk.4.") for n in model.skipped)
        for name in set(gguf.tensor_infos) - set(model.skipped):
            assert name in text or name.endswith(".bias"), name


def test_the_streams_can_be_rebuilt_from_a_sparse_recording(tmp_path, monkeypatch) -> None:
    from tensortrace.exec import Recording, recording
    monkeypatch.setitem(globals(), "EXPERTS", 32)       # 2 of them run, so most is zero
    write(tmp_path / "tiny.gguf")
    with GGUFFile(tmp_path / "tiny.gguf") as gguf:
        stepper = ExecutionStepper(gguf, Ids(VOCAB))
        whole = Recording.of_run(stepper, "x").streams(stepper)
        monkeypatch.setattr(recording, "_LARGE", 8)
        run = Recording.of_run(stepper, "x")
        assert any(isinstance(ev, recording.SparseEvent) for ev in run.events)
        sparse = run.streams(stepper)
        for t in range(len(IDS)):
            np.testing.assert_allclose(sparse.leaving(t), whole.leaving(t), rtol=1e-5, atol=1e-5)


def test_going_back_leaves_unused_memory_alone(tiny) -> None:
    with GGUFFile(tiny) as gguf:
        stepper = ExecutionStepper(gguf, Ids(VOCAB))
        start = stepper.snapshot()
        _scores(stepper)
        for arrays in stepper._kv.values():
            for cache in arrays:
                cache[:, -1] = 7        # would be 0 if all of it were written
        stepper.restore(start)
        for arrays in stepper._kv.values():
            for cache in arrays:
                assert (cache[:, -1] == 7).all() and not cache[:, :-1].any()


def test_going_back_to_a_checkpoint(tiny) -> None:
    with GGUFFile(tiny) as gguf:
        whole = _scores(ExecutionStepper(gguf, Ids(VOCAB)))
        stepper = ExecutionStepper(gguf, Ids(VOCAB))
        run, seen = stepper.run("x"), 0
        for ev in run:
            seen += ev.point.op == OpType.LOGITS
            if seen == 6:
                break
        kept = stepper.snapshot()
        for ev in run:
            pass
        stepper.restore(kept)
        again = [ev.values for at, token in enumerate(IDS[6:], 6)
                 for ev in stepper._forward_token(token, at, at)
                 if ev.point.op == OpType.LOGITS]
    np.testing.assert_allclose(again, whole[6:], atol=1e-4)


def test_editing_the_stream_agrees_between_the_runners(tiny) -> None:
    push = np.linspace(-1, 1, DIM, dtype=np.float32)
    with GGUFFile(tiny) as gguf:
        table = PatchTable()
        table.put(EditRecord("act.blk.1.residual", (slice(0, DIM),), EditOp.ADD, push,
                             EditScope.ACTIVATION, Lifetime.SESSION, "",
                             ExecPoint(-1, OpType.EMBED_LOOKUP, 0)))
        edited = _scores(ExecutionStepper(gguf, Ids(VOCAB), patch_table=table))
        plain = _scores(ExecutionStepper(gguf, Ids(VOCAB)))
        runner = BatchRunner(gguf, Ids(VOCAB))
        runner.change = lambda where, layer, x: x + push if (where, layer) == ("stream", 1) else x
        batch = runner.begin([IDS])[0]
    assert np.abs(edited - plain).max() > 0.01
    np.testing.assert_allclose(batch, edited[-1], atol=1e-3 * np.abs(plain).max())


def test_heads_and_neurons_add_up_to_what_a_layer_wrote(tiny) -> None:
    """Every stream takes its own share; the average stream takes the average share."""
    seen = {}
    with GGUFFile(tiny) as gguf:
        runner = BatchRunner(gguf, Ids(VOCAB))
        runner.begin([IDS], lambda layer, neurons, heads, stream: seen.update(
            {layer: (neurons * runner.gains[1], heads * np.reshape(runner.gains[0], (-1, 1, 1)),
                     stream)}))
        from tensortrace.exec.experts import onto
        read, roles = runner.stepper.read, runner.model.layers[3]
        neurons, heads, stream = seen[3]
        way = np.linspace(-1, 1, DIM, dtype=np.float32)
        wrote = (float((neurons[0] * onto(read, roles, way, neurons[0])).sum())
                 + float(way @ read(roles.attn_o) @ heads[0].reshape(-1)))
    assert wrote == pytest.approx(float(way @ (stream - seen[2][2])[0]), rel=1e-3)


def test_what_needs_one_stream_says_so(tiny, tmp_path) -> None:
    from tensortrace.exec.lens import read_as_words
    with GGUFFile(tiny) as gguf:
        stepper = ExecutionStepper(gguf, Ids(VOCAB))
        with pytest.raises(ValueError, match="Qwen 4"):
            read_as_words(stepper, np.ones((1, DIM), np.float32))


@pytest.mark.parametrize("case", [dict(), dict(stacked=False), dict(split=30)])
def test_edited_copies_run_in_llama_cpp(case, tmp_path) -> None:
    """The copy is one file, and it does what the edit does in memory."""
    from tensortrace.gguf.export import export_model
    write(tmp_path / "tiny.gguf", **case)
    path = sorted(tmp_path.glob("tiny*.gguf"))[0]
    copy, target = tmp_path / "copy.gguf", "blk.0.attn_gate.weight"
    names = [target, "blk.1.ffn_down_exps.weight", "blk.2.ssm_alpha.weight"]
    with GGUFFile(path) as gguf:
        assert len(gguf.paths) > 1 or "split" not in case
        plain = ExecutionStepper(gguf, Ids(VOCAB))

        def read(name):
            return plain.read(name) * (0.25 if name in names else 1)
        report = export_model(gguf, copy, read, names, "edited")
        assert report.changed == sorted(names) and report.error < 1e-6
        with pytest.raises(ValueError, match="never overwritten|one file"):
            export_model(gguf, gguf.paths[-1], read, names)
        with pytest.raises(ValueError, match="one file"):
            export_model(gguf, tmp_path / "c-00001-of-00002.gguf", read, names)
        before = _scores(plain)
        with GGUFFile(copy) as new:
            assert len(new.paths) == 1 and not any(k.startswith("split.") for k in new.metadata)
            assert new.stacked.keys() == gguf.stacked.keys()
            for name in names:
                np.testing.assert_allclose(new.tensor(name).dequantize(), read(name), rtol=1e-6)
            ours = _scores(ExecutionStepper(new, Ids(VOCAB)))
    theirs = _llama_cpp_scores(copy)
    assert np.abs(ours - theirs).max() < 0.02 * np.abs(theirs).max()
    assert np.abs(ours - before).max() > 0.05 * np.abs(before).max()


def _push(layer: int) -> PatchTable:
    table = PatchTable()
    table.put(EditRecord(f"act.blk.{layer}.residual", (slice(0, DIM),), EditOp.ADD,
                         np.linspace(-1, 1, DIM, dtype=np.float32), EditScope.ACTIVATION,
                         Lifetime.SESSION, "", ExecPoint(-1, OpType.EMBED_LOOKUP, 0)))
    return table


@pytest.mark.parametrize("edited", [False, True])
def test_the_streams_can_be_rebuilt_from_a_recording(tiny, edited) -> None:
    from tensortrace.exec import Recording, read_as_words
    with GGUFFile(tiny) as gguf:
        table = _push(1) if edited else None
        stepper = ExecutionStepper(gguf, Ids(VOCAB), patch_table=table)
        run = Recording.of_run(stepper, "x")
        rebuilt = [run.streams(stepper).leaving(t) for t in range(len(IDS))]
        runner, seen = BatchRunner(gguf, Ids(VOCAB)), []
        push = np.linspace(-1, 1, DIM, dtype=np.float32) * edited
        runner.change = lambda where, layer, x: (
            x + push if (where, layer) == ("stream", 1) else x)
        runner.begin([IDS], on_pass=lambda layer, *_: seen.append(runner.states))
        for layer, wide in enumerate(seen):
            np.testing.assert_allclose([r[layer] for r in rebuilt], wide,
                                       atol=1e-3 * np.abs(wide).max())
        ids, chances = read_as_words(stepper, rebuilt[-1])
    # after the last layer, reading the streams as words is the prediction
    assert [int(i) for i in ids[-1]] == [i for i, _, _ in run.top[len(IDS) - 1][:3]]
    np.testing.assert_allclose(chances[-1], [p for _, _, p in run.top[len(IDS) - 1][:3]],
                               rtol=1e-3)


@pytest.mark.parametrize("case", [dict(), dict(table=False), dict(most=2, seed=5)])
def test_a_score_splits_exactly_over_the_streams(case, tmp_path) -> None:
    from tensortrace.exec import Explainer, Recording
    write(tmp_path / "tiny.gguf", **case)
    with GGUFFile(tmp_path / "tiny.gguf") as gguf:
        stepper = ExecutionStepper(gguf, Ids(VOCAB))
        run, last = Recording.of_run(stepper, "x"), len(IDS) - 1
        found = Explainer(stepper).explain(run, last, parts=10 ** 6, hops=4)
        scores = run.logits(last)
        assert found.score == pytest.approx(scores[found.token_id] - scores.mean(), rel=1e-3)
        assert abs(found.other) < 2e-3 * max(abs(p.amount) for p in found.parts)
        kinds = {p.kind for p in found.parts}
        assert kinds == {"head", "ffn", "embedding"} | ({"sequence"} if case.get(
            "table", True) else set())
        assert found.chain


def test_the_hops_are_the_slope_of_what_they_explain(tiny) -> None:
    """Behind a neuron, and behind the output: a small step agrees with the direction."""
    from tensortrace.exec import Explainer, Recording
    from tensortrace.exec import streams as mixing
    rng = np.random.default_rng(1)
    with GGUFFile(tiny) as gguf:
        stepper = ExecutionStepper(gguf, Ids(VOCAB))
        run = Recording.of_run(stepper, "x")
        wide = run.streams(stepper)
        toward = rng.standard_normal(DIM).astype(np.float32)
        for layer, kind, mixer in ((1, "head", stepper.model.layers[1].attn_mix),
                                   (3, "ffn", stepper.model.layers[3].ffn_mix),
                                   (4, "head", stepper.model.out_mix)):
            here = wide.at(5, layer, kind)
            mixed, _ = mixing.mix(stepper.read, stepper.project, mixer, here[None], 1e-6)
            back = wide.behind(toward, 5, layer, kind)
            assert (back * here).sum() == pytest.approx(float(toward @ mixed[0]), rel=1e-3)
        explainer, last = Explainer(stepper), len(IDS) - 1
        explainer.explain(run, last)
        passes = [run.passes(t) for t in range(len(IDS))]
        direction = wide.behind(toward, last, 4)
        parts, _ = explainer._split(direction, passes[last], 4, False, last, lambda: False)
        for kind in ("head", "ffn"):
            part = next(p for p in parts if p.kind == kind and p.amount)
            if kind == "head":
                source, back = explainer._behind_head(part, direction, passes)
            else:
                source, back = last, explainer._behind_neuron(part, direction,
                                                              passes[last][part.layer])
            assert 0 <= source <= last and back.shape == (STREAMS, DIM)
            assert np.isfinite(back).all() and np.abs(back).max() > 0


def test_what_a_part_does_is_what_silencing_it_shows(tiny) -> None:
    """The numbers without a part come from running on from its layer, streams and all."""
    from tensortrace.edits.recipe import parse_part, scale_parts
    from tensortrace.tools import Session
    from tensortrace.tools.explain import _chance, explain
    with Session(tiny) as session:
        gguf = session.gguf
        session._tokenizers[False] = Ids(VOCAB)
        found = explain(session, "x", top=200)
        rows = {r["part"]: r for r in found["parts"]}
        assert "L2.sequence" in rows and "p_without" not in rows["L2.sequence"]
        layers = {}
        for name, row in rows.items():
            if "p_without" in row:
                layers.setdefault(name.split(".")[0], (name, row))
        assert set(layers) == {"L0", "L1", "L2", "L3"}      # before and after the table
        scores = _scores(ExecutionStepper(gguf, Ids(VOCAB)))[-1]
        token = int(np.argmax(scores))
        for name, row in layers.values():
            table = PatchTable()
            table.add_surgery(scale_parts(session.base.model,
                                          [parse_part(name, session.base.model)], 0.0))
            without = _scores(ExecutionStepper(gguf, Ids(VOCAB), patch_table=table))[-1]
            assert row["p_without"] == pytest.approx(_chance(without, token), abs=2e-4)


class Spelled(Ids):
    """Two prompts that part at the third token."""

    def encode(self, text):
        return [5, 9, ord(text), 17, 8, 21]


@pytest.mark.parametrize("case", [dict(), dict(table=False), dict(most=2, seed=5)])
def test_copying_activity_copies_all_streams(case, tmp_path, monkeypatch) -> None:
    from tensortrace.analysis import patching
    write(tmp_path / "tiny.gguf", **case)
    words = Spelled(VOCAB)
    ids = [words.encode(t) for t in "01"]
    with GGUFFile(tmp_path / "tiny.gguf") as gguf:
        runner = BatchRunner(gguf, words)
        states, heads, neurons, scores = [], [], [], []
        for one in ids:
            states.append([])
            heads.append([])
            neurons.append([])

            def keep(where, _layer, x):
                if where != "stream":
                    (heads if where == "head" else neurons)[-1].append(x.copy())
                return x
            runner.change = keep
            scores.append(runner.begin(
                [one], on_pass=lambda *_: states[-1].append(runner.states.copy()))[0])
        a, b = scores
        wanted, other = int(np.argmax(a - b)), int(np.argmin(a - b))
        found = patching.patch_activity(gguf, words, "0", "1", wanted, other, count=500)
        assert found.pairs == [(t, t) for t in range(2, 6)]

        def effect(now):
            start, goal = b[wanted] - b[other], a[wanted] - a[other]
            return (now[wanted] - now[other] - start) / (goal - start)
        # the whole target again, with one thing replaced on the way
        for layer in range(4):
            def go_on(token=3, at=layer):
                x = states[1][at].copy()
                x[token] = states[0][at][token]
                full = BatchRunner(gguf, words)
                full.begin([ids[1]])            # its caches of later layers are not used
                full.reset(1)
                full.saw(ids[1])
                return full.next_scores(full.through(x, [0], [6], first=at + 1)[-1:])[0]
            assert found.stream[layer + 1, 1] == pytest.approx(effect(go_on()), abs=3e-3)
            head = layer % found.heads.shape[1] if layer % 2 == 0 else layer % HEADS

            def one_head(where, at, x):
                if (where, at) == ("head", layer):
                    x[2:, head] = heads[0][layer][2:, head]
                return x

            def all_neurons(where, at, x):
                if (where, at) == ("ffn", layer):
                    x[2:] = neurons[0][layer][2:]
                return x
            runner.change = one_head
            assert found.heads[layer, head] == pytest.approx(
                effect(runner.begin([ids[1]])[0]), abs=3e-3)
            runner.change = all_neurons
            assert found.mlps[layer] == pytest.approx(
                effect(runner.begin([ids[1]])[0]), abs=3e-3)
        runner.change = None
        assert found.stream[-1, -1] == pytest.approx(1, abs=1e-3)
        # copies that do not fit in one round give the same numbers
        monkeypatch.setattr(patching, "_HELD", 1 << 13)
        monkeypatch.setattr(patching, "_ROWS", 12)
        again = patching.patch_activity(gguf, words, "0", "1", wanted, other, count=500)
    for name in ("stream", "heads", "mlps"):
        np.testing.assert_allclose(getattr(again, name), getattr(found, name), atol=2e-3)
