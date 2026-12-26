"""The tools on mixture-of-experts models: what they say must add up, and what
they change must be all that changes."""

from __future__ import annotations

import numpy as np
import pytest
from test_moe_parity import EXPERTS, INNER, VOCAB, Ids, write_moe

from tensortrace.analysis.activity import word_activity
from tensortrace.analysis.patching import patch_activity
from tensortrace.analysis.roles import _apart
from tensortrace.analysis.surgeon import find_writers, study
from tensortrace.edits import EditOp, EditRecord, EditScope, Lifetime, PatchTable, remove_direction
from tensortrace.edits.recipe import Patch, parse_part, part_name
from tensortrace.edits.surgery import scale_parts
from tensortrace.exec import ExecPoint, ExecutionStepper, OpType, Recording
from tensortrace.exec.batch import BatchRunner, KeepingStepper
from tensortrace.exec.experts import find_block
from tensortrace.exec.explain import Explainer
from tensortrace.exec.flow import FlowTracer
from tensortrace.exec.trace import PassRecorder, trace_object
from tensortrace.gguf import GGUFFile
from tensortrace.gguf.export import export_model

IDS = Ids(VOCAB).encode("")


class Spelled(Ids):
    def encode(self, text):
        return [ord(c) % VOCAB for c in text[-6:]]


@pytest.fixture(params=["qwen3moe", "qwen2moe", "granitemoe+shared", "granite", "mixtral"])
def gguf(request, tmp_path, llama_moe_model_path):
    if request.param == "mixtral":      # every expert in tensors of its own
        path = llama_moe_model_path
    else:
        path = tmp_path / "tiny.gguf"
        write_moe(path, request.param)
    with GGUFFile(path) as opened:
        yield opened


@pytest.fixture
def stepper(gguf):
    return ExecutionStepper(gguf, Ids(gguf.tensor_infos["token_embd.weight"].shape[0]))


def _passes(stepper) -> PassRecorder:
    record = PassRecorder(stepper.model)
    for ev in stepper.run("x"):
        record.on_event(ev)
    return record


def _last_scores(stepper) -> np.ndarray:
    return [ev.values for ev in stepper.run("x") if ev.point.op == OpType.LOGITS][-1]


def _all_neurons(stepper) -> int:
    roles = stepper.model.layers[0]
    return roles.width or stepper.gguf.tensor_infos[roles.ffn_down].shape[1]


def test_the_neurons_times_the_joined_matrix_is_the_output(stepper) -> None:
    for layer, run in _passes(stepper).layers.items():
        written = stepper.read(stepper.model.layers[layer].down) @ run.neurons
        np.testing.assert_allclose(written, run.ffn_out, atol=1e-4 * np.abs(run.ffn_out).max())


def test_joined_slices_agree_with_the_whole(stepper) -> None:
    roles = stepper.model.layers[0]
    kept = KeepingStepper(stepper.gguf, stepper.tokenizer, max_kv=1)
    for name in (roles.gate, roles.up, roles.down):
        whole = stepper.read(name)
        assert whole.shape == stepper.shape(name)
        middle = whole.shape[0] // 2, whole.shape[1] // 2
        for index in ((slice(3, 5),), (slice(None), slice(middle[1] - 1, middle[1] + 2)),
                      (slice(middle[0] - 2, middle[0] + 1), slice(1, 4))):
            np.testing.assert_array_equal(stepper.read(name, index), whole[index])
            np.testing.assert_array_equal(kept.read(name, index), whole[index])


def test_an_explanation_adds_up(stepper) -> None:
    found = Explainer(stepper).explain(Recording.of_run(stepper, "x"), len(IDS) - 1, parts=10_000)
    assert abs(found.other) < 1e-3 * max(abs(p.amount) for p in found.parts)
    assert any(p.kind == "ffn" for p in found.parts) and found.chain


def test_the_direction_behind_a_neuron(stepper) -> None:
    """Following it back uses the slope of its contribution, its share held fixed."""
    record = _passes(stepper)
    explainer, run = Explainer(stepper), record.layers[0]
    roles, model = stepper.model.layers[0], stepper.model
    index = int(np.argmax(np.abs(run.neurons)))
    toward = np.random.default_rng(0).standard_normal(model.hidden_dim).astype(np.float32)
    part = type("P", (), dict(kind="ffn", layer=0, index=index))
    behind = explainer._behind_neuron(part, toward, run)
    gate, up = (stepper.row(n, index).astype(np.float64) for n in (roles.gate, roles.up))
    down = stepper.read(roles.down, (slice(None), slice(index, index + 1))).reshape(-1)

    def raw(h):
        g = gate @ h
        return g / (1 + np.exp(-g)) * (up @ h)
    share = run.neurons[index] / raw(run.ffn_in)
    step = 1e-4 * np.random.default_rng(1).standard_normal(model.hidden_dim)
    scale = explainer._behind_norm(np.ones(model.hidden_dim, np.float32), run.token_pos, 0, "ffn",
                                   record.layers)
    slope = (raw(run.ffn_in + step * scale) - raw(run.ffn_in - step * scale)) / 2
    assert behind @ step == pytest.approx(
        model.residual_scale * share * slope * (toward @ down), rel=1e-2)


def test_traces_and_flow_add_up_to_the_stream(stepper) -> None:
    dim, width = stepper.model.hidden_dim, _all_neurons(stepper)
    layer = stepper.model.n_layers - 1
    tracer, record = FlowTracer(stepper, outputs=dim, inputs=width), PassRecorder(stepper.model)
    added = None
    for ev in stepper.run("x"):
        record.on_event(ev)
        for edges in tracer.trace(ev).flow:
            if edges.stage == "ffn_out" and ev.point.layer == layer:
                added = np.bincount(edges.dst, edges.weight, minlength=dim)
    run = record.layers[layer]
    near = 1e-4 * float(np.abs(run.after).max())
    np.testing.assert_allclose(added, run.after - run.mid, atol=near)
    trace = trace_object(stepper, record, "residual", layer, 7, k=width, floor=0.0)
    assert sum(link.amount for link in trace.inputs) == pytest.approx(run.after[7], abs=near)
    link = next(link for link in trace.inputs if link.kind == "ffn")
    out = trace_object(stepper, record, "ffn", layer, link.index, k=dim, floor=0.0).outputs
    assert next(o.amount for o in out if o.index == 7) == pytest.approx(link.amount, rel=1e-3)


def test_changed_neurons_give_the_same_in_both_runners(stepper) -> None:
    """Zeroing one through an activation edit, a batch change and the weights."""
    layer, gguf = stepper.model.n_layers - 1, stepper.gguf
    index = int(np.argmax(np.abs(_passes(stepper).layers[layer].neurons)))
    table = PatchTable()
    table.put(EditRecord(f"act.blk.{layer}.ffn", (index,), EditOp.ZERO, 0.0,
                         EditScope.ACTIVATION, Lifetime.SESSION, "",
                         ExecPoint(-1, OpType.EMBED_LOOKUP, 0)))
    by_edit = _last_scores(ExecutionStepper(gguf, stepper.tokenizer, patch_table=table))
    runner = BatchRunner(gguf, stepper.tokenizer)

    def change(where, at, values):
        if (where, at) == ("ffn", layer):
            values[:, index] = 0
        return values
    runner.change = change
    by_change = runner.begin([IDS])[0]
    silent = PatchTable()
    silent.add_surgery(scale_parts(stepper.model, [("ffn", layer, index)], 0.0))
    by_weights = BatchRunner(gguf, stepper.tokenizer, silent).begin([IDS])[0]
    near = 1e-4 * np.abs(by_edit).max()
    assert np.abs(by_edit - _last_scores(stepper)).max() > 10 * near
    np.testing.assert_allclose(by_change, by_edit, atol=near)
    np.testing.assert_allclose(by_weights, by_edit, atol=near)


def test_the_batch_runner_reports_the_same_neurons(stepper) -> None:
    seen = {}
    BatchRunner(stepper.gguf, stepper.tokenizer).begin(
        [IDS, IDS[:2]], lambda layer, neurons, heads, stream: seen.setdefault(layer, neurons))
    for layer, run in _passes(stepper).layers.items():
        np.testing.assert_allclose(seen[layer][0], run.neurons,
                                   atol=1e-4 * np.abs(run.neurons).max())


def test_the_writers_of_a_difference_add_up(gguf) -> None:
    words = Spelled(gguf.tensor_infos["token_embd.weight"].shape[0])
    stepper = ExecutionStepper(gguf, words)
    layer = stepper.model.n_layers - 1
    found = study(gguf, words, ["abcd", "bcde"], ["wxyz", "vwxy"])
    writers = find_writers(found, stepper.read, stepper.model, layer, count=10_000)
    direction = found.directions[layer]
    ends = [np.mean([stepper.embed(words.encode(t)[-1]) @ direction for t in side])
            for side in (["abcd", "bcde"], ["wxyz", "vwxy"])]
    gap = float(direction @ found.gap(layer))
    assert sum(w.share for w in writers) + (ends[1] - ends[0]) / gap == pytest.approx(1, abs=1e-3)


def test_a_removed_direction_is_not_written_and_can_be_saved(gguf, stepper, tmp_path) -> None:
    model = stepper.model
    direction = np.random.default_rng(1).standard_normal(model.hidden_dim).astype(np.float32)
    direction /= np.linalg.norm(direction)
    table = PatchTable()
    table.add_surgery(remove_direction(
        lambda name, optional=False: None if name not in gguf.tensor_infos else stepper.read(name),
        model, direction, range(model.n_layers)))
    edited = ExecutionStepper(gguf, stepper.tokenizer, patch_table=table)
    before, after = ([float(direction @ (p.after - p.before))
                      for p in _passes(run).layers.values()] for run in (stepper, edited))
    assert np.abs(after).max() < 1e-4 * np.abs(before).max()
    export_model(gguf, tmp_path / "out.gguf", edited.read, table.surgeries[0].tensors)
    with GGUFFile(tmp_path / "out.gguf") as saved:
        again = _last_scores(ExecutionStepper(saved, stepper.tokenizer))
    wanted = _last_scores(edited)
    np.testing.assert_allclose(again, wanted, atol=0.02 * np.abs(wanted).max())


def test_lit_up_words_add_up(gguf) -> None:
    words = Spelled(gguf.tensor_infos["token_embd.weight"].shape[0])
    found, streams = word_activity(gguf, words, "zebra"), []
    BatchRunner(gguf, words).begin([words.encode(" zebra")],
                                   lambda layer, n, h, stream: streams.append(stream[0]))
    gaps = np.stack(streams) - found.usual.streams
    for layer in range(1, len(gaps)):
        moved = found.vectors[layer] @ (gaps[layer] - gaps[layer - 1])
        shares = found.neurons[layer].sum() + found.heads[layer].sum()
        assert shares == pytest.approx(moved / np.linalg.norm(gaps[layer]), abs=1e-2)


def test_activity_can_be_copied(gguf) -> None:
    class Two(Ids):
        def encode(self, text):
            return [5, 17, ord(text), 8]

    words = Two(gguf.tensor_infos["token_embd.weight"].shape[0])
    one, two = BatchRunner(gguf, words).begin([words.encode(t) for t in "01"])
    found = patch_activity(gguf, words, "0", "1",
                           int(np.argmax(one - two)), int(np.argmin(one - two)))
    assert found.stream[-1, -1] == pytest.approx(1, abs=1e-3)


def test_experts_have_names_and_can_be_silenced(tmp_path) -> None:
    write_moe(tmp_path / "tiny.gguf", "qwen2moe")
    with GGUFFile(tmp_path / "tiny.gguf") as gguf:
        stepper = ExecutionStepper(gguf, Ids(VOCAB))
        model, roles = stepper.model, stepper.model.layers[1]
        assert parse_part("L1.E2", model) == ("expert", 1, 2)
        assert part_name("expert", 1, 2) == "L1.E2"
        assert parse_part("l1.e2.n5", model) == ("ffn", 1, 2 * INNER + 5)
        assert find_block(roles, EXPERTS * INNER).name() == "shared expert"
        for wrong in ("L1.E9", f"L1.E0.N{INNER}"):
            with pytest.raises(ValueError):
                parse_part(wrong, model)
        run = _passes(stepper).layers[1]
        ran = [n for n, b in enumerate(roles.blocks) if run.neurons[b.span].any()]
        assert len(ran) == 3 and ran[-1] == EXPERTS     # two that were picked, and the shared one
        patch = Patch.new(gguf, tmp_path / "p.json")
        patch.add_scale(model, [f"L1.E{ran[0]}"], 0.0)
        edited = ExecutionStepper(gguf, Ids(VOCAB), patch_table=patch.table(gguf))
        gone = _passes(edited).layers[1].ffn_out - run.ffn_out
        columns = stepper.read(roles.down)[:, roles.blocks[ran[0]].span]
        np.testing.assert_allclose(gone, -columns @ run.neurons[roles.blocks[ran[0]].span],
                                   atol=1e-3 * np.abs(run.ffn_out).max())


def test_neurons_that_did_not_run_tell_nothing_apart() -> None:
    member = np.arange(12)[:, None] < 4
    values = np.zeros((12, 3), dtype=np.float32)
    values[:4, 1], values[2:6, 2] = 1.0, 1.0
    np.testing.assert_allclose(_apart(values, member)[:, 0], [0.5, 1.0, 0.625])
