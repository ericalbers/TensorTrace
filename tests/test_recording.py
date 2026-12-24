"""Recordings, prediction chains and comparisons."""

from __future__ import annotations

import numpy as np
import pytest

from tensortrace.analysis import RecordingDiff, align
from tensortrace.edits import EditOp, Lifetime, PatchTable
from tensortrace.exec import (
    CharTokenizer, ExecutionStepper, Explainer, Recording, chain_text,
)
from tensortrace.gguf import GGUFFile
from tensortrace.scene import RowKind, SceneGraph, SphereHit

VOCAB = 64


def _record(path, prompt="abc", new=0, table=None):
    gguf = GGUFFile(path)
    stepper = ExecutionStepper(gguf, CharTokenizer(VOCAB), patch_table=table)
    return stepper, Recording.of_run(stepper, prompt, new)


def _same_events(a, b) -> None:
    assert len(a) == len(b)
    for x, y in zip(a, b):
        assert (x.point, x.tensor, x.selected_experts) == (
            y.point, y.tensor, y.selected_experts)
        for one, two in ((x.values, y.values), (x.router_logits, y.router_logits),
                         (x.attention_weights, y.attention_weights)):
            assert (one is None) == (two is None)
            if one is not None:
                assert one.dtype == two.dtype
                np.testing.assert_array_equal(one, two)
        for one, two in zip(x.flow, y.flow, strict=True):
            assert (one.stage, one.layer, one.src_kind, one.src_layer, one.dst_kind) == (
                two.stage, two.layer, two.src_kind, two.src_layer, two.dst_kind)
            np.testing.assert_array_equal(one.src, two.src)
            np.testing.assert_array_equal(one.dst, two.dst)
            np.testing.assert_array_equal(one.weight, two.weight)


@pytest.mark.parametrize("fixture", ["llama_model_path", "qwen2_moe_model_path"])
def test_files_keep_everything(request, tmp_path, fixture) -> None:
    stepper, recording = _record(request.getfixturevalue(fixture), new=2)
    recording.edits.append("Zero layer 0 neuron 7")
    recording.explanations[1] = Explainer(stepper).explain(recording, 1)
    recording.save(tmp_path / "run.ttrec")
    loaded = Recording.load(tmp_path / "run.ttrec")
    _same_events(recording.events, loaded.events)
    for name in ("model", "prompt", "tokens", "n_prompt", "edits", "starts", "top",
                 "explanations", "created"):
        assert getattr(recording, name) == getattr(loaded, name), name
    assert [p.name for p in tmp_path.iterdir()] == ["run.ttrec"]
    stepper.gguf.close()


def test_other_files_are_refused(tmp_path) -> None:
    (tmp_path / "x").write_text("hello")
    np.savez(tmp_path / "y.npz", a=np.zeros(3))
    np.save(tmp_path / "z.npy", np.zeros(3))
    for name in ("x", "y.npz", "z.npy"):
        with pytest.raises(ValueError, match="not a TensorTrace recording"):
            Recording.load(tmp_path / name)


def test_partial_results_are_not_recorded(llama_model_path) -> None:
    """Step Into sends the full result and then its chunks."""
    stepper, whole = _record(llama_model_path, "a")
    recording = Recording(whole.model, "a", whole.tokens, stepper.tokenizer.decode)
    stepper.start("a")
    while stepper_events := stepper.step_into():
        full = stepper.current_event
        assert recording.append(full)
        if stepper_events[0] is not full:
            assert not any(recording.append(ev) for ev in stepper_events)
    assert [ev.point for ev in recording.events] == [ev.point for ev in whole.events]
    stepper.gguf.close()


def test_rebuilding_gives_the_same_scene_as_running(llama_model_path) -> None:
    stepper, recording = _record(llama_model_path, "abcd")
    live = SceneGraph(stepper.model, max_per_row=16, max_tokens=8)
    for index, ev in enumerate(recording.events):
        live.on_event(ev)
        if index % 17:
            continue
        rebuilt = SceneGraph(stepper.model, max_per_row=16, max_tokens=8)
        for old in recording.rebuild(index):
            rebuilt.on_event(old)
        for key, row in live.rows.items():
            np.testing.assert_array_equal(row.values, rebuilt.rows[key].values)
            np.testing.assert_array_equal(row.colors, rebuilt.rows[key].colors)
        assert live.arcs == rebuilt.arcs and live.flows.keys() == rebuilt.flows.keys()
    stepper.gguf.close()


def test_advance_by_unit(llama_model_path) -> None:
    stepper, recording = _record(llama_model_path)
    assert recording.advance(0, "operation") == 1
    ends = []
    index = 0
    while index < len(recording) - 1:
        index = recording.advance(index, "token")
        ends.append(index)
    assert ends == [recording.end_of(t) for t in range(3)]
    index = recording.advance(0, "layer")
    assert recording.events[index].point.layer == 0
    assert recording.events[index + 1].point.layer == 1
    stepper.gguf.close()


@pytest.mark.parametrize("fixture", ["llama_model_path", "qwen2_moe_model_path"])
def test_parts_add_up_to_the_score(request, fixture) -> None:
    stepper, recording = _record(request.getfixturevalue(fixture))
    found = Explainer(stepper).explain(recording, 2, parts=10_000)
    logits = recording.logits(2)
    assert found.token_id == int(np.argmax(logits))
    assert found.score == pytest.approx(float(logits.max() - logits.mean()), rel=1e-3)
    assert abs(found.other) < 1e-3 * max(1.0, abs(found.score))
    stepper.gguf.close()


def test_a_neurons_part_is_what_removing_it_costs(llama_model_path) -> None:
    """In the last layer nothing reads a neuron but the final norm, held here."""
    from tensortrace.ui.inspector import build_edit
    stepper, recording = _record(llama_model_path)
    found = Explainer(stepper).explain(recording, 2, parts=10_000)
    last = stepper.model.n_layers - 1
    part = max((p for p in found.parts if (p.kind, p.layer) == ("ffn", last)),
               key=lambda p: abs(p.amount))
    table = PatchTable()
    table.put(build_edit(SphereHit(RowKind.FFN, last, "", (part.index,), 0.0, 0),
                         EditOp.ZERO, 0.0, Lifetime.SESSION, recording.events[0].point))
    _, without = _record(llama_model_path, table=table)

    def score(run):
        # undo the final norm's scale, which the explanation holds fixed
        size = np.sqrt(np.mean(run.passes(2)[last].after ** 2) + stepper.model.norm_eps)
        logits = run.logits(2).astype(np.float64) * size
        return logits[found.token_id] - logits.mean()

    size = np.sqrt(np.mean(recording.passes(2)[last].after ** 2) + stepper.model.norm_eps)
    assert (score(recording) - score(without)) / size == pytest.approx(part.amount, rel=1e-2)
    stepper.gguf.close()


def test_hops_match_a_small_nudge(llama_model_path) -> None:
    """Directions behind a neuron and a head agree with finite differences."""
    stepper, recording = _record(llama_model_path)
    explainer, model = Explainer(stepper), stepper.model
    from tensortrace.exec import Part
    passes = [recording.passes(t) for t in range(3)]
    rng = np.random.default_rng(0)
    toward = rng.standard_normal(model.hidden_dim).astype(np.float32)
    nudge = rng.standard_normal(model.hidden_dim)
    roles, run = model.layers[1], passes[2][1]

    def read(name):
        return stepper.read(name).astype(np.float64)

    # neuron 5 of layer 1, its normalization held
    neuron = int(np.argmax(np.abs(run.neurons)))
    behind = explainer._behind_neuron(Part("ffn", 1, neuron, 2, 1.0), toward, run)
    scale = read(roles.ffn_norm) / np.sqrt(np.mean(run.mid ** 2) + model.norm_eps)
    gate, up, down = (read(n) for n in (roles.ffn_gate, roles.ffn_up, roles.ffn_down))

    def writes(stream):
        g, u = gate[neuron] @ (stream * scale), up[neuron] @ (stream * scale)
        return (toward @ down[:, neuron]) * g / (1 + np.exp(-g)) * u

    step = 1e-4
    slope = (writes(run.mid + step * nudge) - writes(run.mid - step * nudge)) / (2 * step)
    assert behind @ nudge == pytest.approx(slope, rel=1e-3)

    # a head: what it copied from all tokens adds up to what it wrote
    head, size = 1, model.head_dim
    source, direction = explainer._behind_head(Part("head", 1, head, 2, 1.0), toward, passes)
    out = toward @ read(roles.attn_o)[:, head * size:(head + 1) * size]
    group = head // model.n_kv_repeat
    values = read(roles.attn_v)[group * size:(group + 1) * size]
    copied = [run.attention[head, t] * (out @ values @ passes[t][1].attn_in) for t in range(3)]
    assert sum(copied) == pytest.approx(float(out @ run.mixed[head]), rel=1e-4)
    assert source == int(np.argmax(copied))
    assert direction @ passes[source][1].before == pytest.approx(copied[source], rel=1e-4)
    stepper.gguf.close()


def test_chain_starts_with_the_strongest_part(llama_model_path) -> None:
    stepper, recording = _record(llama_model_path)
    found = Explainer(stepper).explain(recording, 2)
    first = found.chain[0]
    strongest = max((p for p in found.parts), key=lambda p: p.amount)
    assert (first.kind, first.layer, first.index) == (
        strongest.kind, strongest.layer, strongest.index)
    layers = [p.layer for p in found.chain]
    assert layers == sorted(layers, reverse=True)
    assert repr(found.text) in chain_text(found, recording.tokens)
    assert Explainer(stepper).explain(recording, 2, stop=lambda: True) is None
    stepper.gguf.close()


def test_align() -> None:
    assert align([1, 2, 3], [1, 2, 3]) == [(0, 0), (1, 1), (2, 2)]
    assert align([1, 2, 3], [1, 9, 3]) == [(0, 0), (1, 1), (2, 2)]
    assert align([1, 2, 3], [1, 8, 9, 3]) == [(0, 0), (1, 2), (2, 3)]   # by its end
    assert align([1, 3], [1, 2, 3]) == [(0, 0), (1, 2)]


def test_comparison_finds_the_planted_difference(llama_model_path) -> None:
    from tensortrace.ui.inspector import build_edit
    stepper, a = _record(llama_model_path)
    table = PatchTable()
    table.put(build_edit(SphereHit(RowKind.FFN, 1, "", (9,), 0.0, 0), EditOp.SET, 40.0,
                         Lifetime.SESSION, a.events[0].point))
    _, b = _record(llama_model_path, table=table)
    diff = RecordingDiff(a, b)
    found = diff.compare(0, 0)
    assert not found.identical and found.peak == 1
    layer, neuron, before, after = found.neurons[0]
    assert (layer, neuron, after) == (1, 9, 40.0)
    assert before == a.passes(0)[1].neurons[9]
    assert not found.layers[0].stream.any() and found.heads == []   # untouched
    assert "L1 n9" in diff.report()
    stepper.gguf.close()


def test_comparing_a_changed_token(llama_model_path) -> None:
    stepper, a = _record(llama_model_path, "abc")
    _, b = _record(llama_model_path, "axc")
    diff = RecordingDiff(a, b)
    assert diff.compare(0, 0).identical
    assert not diff.compare(1, 1).same_token
    assert not diff.compare(2, 2).identical and diff.compare(2, 2).same_token
    report = diff.report()
    assert "identical" in report and f"{a.tokens[1][1]!r} -> {b.tokens[1][1]!r}" in report
    stepper.gguf.close()


def test_command_line(llama_model_path, tmp_path, capsys) -> None:
    from tensortrace.cli import main
    files = [str(tmp_path / name) for name in ("a.ttrec", "b.ttrec")]
    for prompt, out in zip(("abc", "axc"), files):
        assert main(["record", str(llama_model_path), "--prompt", prompt, "--out", out,
                     "--tokenizer", "char", "--trace"]) == 0
    assert "after token 3" in capsys.readouterr().out
    assert main(["compare", *files]) == 0
    assert "A chain:" in capsys.readouterr().out
    assert main(["compare", files[0], str(tmp_path / "missing")]) == 2
