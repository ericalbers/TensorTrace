"""Phase-8 UI-side edit tests: record building, scene badges, shell flow."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

from tensortrace.edits import EditLedger, EditOp, EditScope, Lifetime, PatchTable
from tensortrace.exec import CharTokenizer, ModelDesc
from tensortrace.exec.events import ExecPoint, OpType
from tensortrace.gguf import GGUFFile
from tensortrace.scene import RowKind, SceneGraph, SphereHit
from tensortrace.ui.inspector import build_edit, parse_edit_value

VOCAB = 64
P0 = ExecPoint(-1, OpType.EMBED_LOOKUP, 0)


def _graph_and_hit(llama_model_path: Path, prompt="ab"):
    gguf = GGUFFile(llama_model_path)
    graph = SceneGraph(ModelDesc.from_gguf(gguf), max_tokens=16)
    from tensortrace.exec import ExecutionStepper
    stepper = ExecutionStepper(gguf, CharTokenizer(VOCAB))
    for ev in stepper.run(prompt):
        graph.on_event(ev)
    hit = graph.lookup(RowKind.RESIDUAL, 0, 5)
    assert hit is not None
    return gguf, graph, hit


def _run(gguf, *records, prompt="ab"):
    from tensortrace.exec import ExecutionStepper
    table = PatchTable()
    for record in records:
        table.put(record)
    return list(ExecutionStepper(gguf, CharTokenizer(VOCAB), patch_table=table).run(prompt))


def _changed(clean, edited):
    """(position in the stream, event) of every event an edit altered."""
    return [(i, ev) for i, (old, ev) in enumerate(zip(clean, edited))
            if ev.values is not None and not np.array_equal(old.values, ev.values)]


@pytest.mark.parametrize("kind, op, value, index, first_op", [
    (RowKind.FFN, EditOp.SET, 3.5, 7, OpType.ACTIVATION),
    (RowKind.HEAD, EditOp.ZERO, 0.0, 1, OpType.ATTN_VALUE_AGG),
    (RowKind.RESIDUAL, EditOp.ADD, 2.0, 5, OpType.RESIDUAL_ADD),
])
def test_edit_changes_exactly_the_clicked_object(
        llama_model_path: Path, kind, op, value, index, first_op) -> None:
    with GGUFFile(llama_model_path) as gguf:
        clean = _run(gguf, prompt="a")
        hit = SphereHit(kind, 0, "", (index,), 1.0, index)
        record = build_edit(hit, op, value, Lifetime.SESSION, P0)
        assert record.scope == EditScope.ACTIVATION
        edited = _run(gguf, record, prompt="a")

        at, ev = _changed(clean, edited)[0]
        assert (ev.point.layer, ev.point.op) == (0, first_op)
        old, new = clean[at].values, ev.values
        expected = old.copy()
        expected[index] = {EditOp.SET: value, EditOp.ZERO: 0.0,
                           EditOp.ADD: old[index] + np.float32(value)}[op]
        np.testing.assert_array_equal(new, expected)   # once, and nothing else
        if kind == RowKind.RESIDUAL:   # the stream leaving the layer
            assert clean[at + 1].point.layer == 1


def test_editable_ops_and_labels() -> None:
    from tensortrace.ui.inspector import editable_ops
    head = SphereHit(RowKind.HEAD, 3, "", (4,), 0.5, 4)
    neuron = SphereHit(RowKind.FFN, 3, "", (1724,), 0.5, 4)
    assert editable_ops(head) == (EditOp.ZERO, EditOp.SCALE, EditOp.MASK)
    assert EditOp.SET in editable_ops(neuron)
    assert editable_ops(SphereHit(RowKind.TOKEN, -1, "", (0,), 1.0, 0)) == ()
    with pytest.raises(ValueError):
        build_edit(head, EditOp.SET, 1.0, Lifetime.SESSION, P0)
    record = build_edit(neuron, EditOp.SCALE, 2.0, Lifetime.SESSION, P0)
    assert record.label == "Scale layer 3 neuron 1724"


def test_saved_edit_scripts_keep_activation_edits(tmp_path: Path) -> None:
    from tensortrace.edits import load_script, save_script
    head = SphereHit(RowKind.HEAD, 1, "", (2,), 0.5, 2)
    record = build_edit(head, EditOp.SCALE, 0.5, Lifetime.SESSION, P0)
    save_script(tmp_path / "edits.json", [record])
    loaded, = load_script(tmp_path / "edits.json")
    assert (loaded.tensor, loaded.index, loaded.scope) == (
        record.tensor, record.index, record.scope)


def test_token_edits_apply_when_replayed(llama_model_path: Path) -> None:
    """A chain's activation links last for the token they are replayed into."""
    with GGUFFile(llama_model_path) as gguf:
        from tensortrace.exec import Branch, ExecutionStepper, run_branch
        stepper = ExecutionStepper(gguf, CharTokenizer(VOCAB))
        events = list(stepper.run("ab"))
        cp = stepper.snapshot()
        table = PatchTable()
        table.put(build_edit(SphereHit(RowKind.FFN, 1, "", (7,), 1.0, 7),
                             EditOp.SET, 50.0, Lifetime.TOKEN, events[-1].point))
        clean = run_branch(gguf, CharTokenizer(VOCAB), Branch("clean", cp))
        start = ExecPoint(-1, OpType.EMBED_LOOKUP, cp.kv_len)
        edited = run_branch(gguf, CharTokenizer(VOCAB), Branch(
            "edited", cp, patch_table=table.copy(replay_from=start)))
        assert clean and _changed(clean, edited)


def test_weight_edits_badge_what_the_row_computes(llama_model_path: Path) -> None:
    from tensortrace.edits import EditRecord
    gguf, graph, _ = _graph_and_hit(llama_model_path)
    size = graph.model.head_dim
    for tensor, row, kind, sphere in (
            ("blk.1.ffn_gate.weight", 9, RowKind.FFN, 9),
            ("blk.1.ffn_down.weight", 3, RowKind.RESIDUAL, 3),
            ("blk.1.attn_q.weight", 2 * size + 1, RowKind.HEAD, 2)):
        graph.set_edits([EditRecord(tensor, (row, 0), EditOp.ZERO, 0.0, EditScope.WEIGHT,
                                    Lifetime.SESSION, "", P0)])
        flagged = {key: np.flatnonzero(f).tolist()
                   for key, f in graph.edit_flags.items() if f.any()}
        assert flagged == {(kind, 1): [sphere]}
    gguf.close()


def test_build_edit_freeze_targets_residual_write(llama_model_path: Path) -> None:
    gguf, _, hit = _graph_and_hit(llama_model_path)
    try:
        record = build_edit(hit, EditOp.FREEZE, 2.5, Lifetime.TOKEN, P0)
        assert record.tensor == "residual"
        assert record.index == (int(hit.index[0]),)
        assert record.scope == EditScope.ACTIVATION
    finally:
        gguf.close()


def test_parse_edit_value() -> None:
    assert parse_edit_value("2.5", EditOp.SET) == 2.5
    assert parse_edit_value("", EditOp.ZERO) == 0.0
    assert parse_edit_value("-1, 2", EditOp.CLAMP) == (-1.0, 2.0)
    with pytest.raises(ValueError):
        parse_edit_value("x", EditOp.SET)


def test_graph_set_edits_badges_ghosts_and_tints(llama_model_path: Path) -> None:
    gguf, graph, hit = _graph_and_hit(llama_model_path)
    try:
        record = build_edit(hit, EditOp.ZERO, 0.0, Lifetime.SESSION, P0)
        graph.set_edits([record])

        assert graph.edit_count == 1
        assert 0 in graph.tinted_layers
        key = (RowKind.RESIDUAL, 0)
        assert graph.edit_flags[key][5] == EditOp.ZERO.value
        assert graph.edit_flags[key][6] == 0
        assert graph.ghost_radii(graph.rows[key])[5] > 0.0

        colors = graph.glyph_colors(graph.rows[key]).reshape(-1, graph.template_size, 4)
        expected = (240, 81, 74)  # ZERO red badge
        assert tuple(colors[5, 0, :3]) == expected
        assert tuple(colors[6, 0, :3]) != expected

        # undo-equivalent: empty record list clears the badges
        graph.set_edits([])
        assert graph.edit_count == 0 and not graph.tinted_layers
        assert not graph.ghost_radii(graph.rows[key]).any()
    finally:
        gguf.close()


def test_hud_stats_row_shows_edit_count(llama_model_path: Path) -> None:
    pytest.importorskip("pyvista")
    gguf, graph, hit = _graph_and_hit(llama_model_path)
    try:
        from tensortrace.scene import SceneRenderer
        renderer = SceneRenderer(graph, off_screen=True, window_size=(900, 560))
        hud = renderer.enable_hud(gguf)
        assert "edits" in hud._rows["stats_edits"].text
        graph.set_edits([build_edit(hit, EditOp.SET, 0.0,
                                    Lifetime.SESSION, P0)])
        hud.refresh()
        assert "1" in hud._rows["stats_edits"].text
        renderer.close()
    finally:
        gguf.close()


def test_shell_controller_applies_shared_patch_table(llama_model_path: Path) -> None:
    pytest.importorskip("PySide6")
    from tensortrace.ui.controller import ExecutionController

    gguf = GGUFFile(llama_model_path)
    try:
        table = PatchTable()
        ledger = EditLedger(table)
        controller = ExecutionController(gguf, CharTokenizer(VOCAB), patch_table=table)
        events: list = []
        controller.event_ready.connect(events.append)

        ledger.commit(build_edit(
            SphereHit(RowKind.RESIDUAL, 0, "", (0,), 1.0, 0),
            EditOp.SET, 0.0, Lifetime.SESSION, P0))
        controller._dispatch("start", ("a", 0))
        controller._dispatch("step_out")
        controller._dispatch("step_out")  # the first operation of layer 1
        leaving = [ev for ev in events if ev.point.op == OpType.RESIDUAL_ADD][-1]
        assert leaving.point.layer == 0 and leaving.values[0] == 0.0
        ledger.undo()
        assert table.is_clean()
    finally:
        gguf.close()


def test_undo_brings_back_the_edit_it_replaced() -> None:
    hit = SphereHit(RowKind.FFN, 0, "", (7,), 1.0, 7)
    ledger = EditLedger(PatchTable())
    for factor in (2.0, 3.0):
        ledger.commit(build_edit(hit, EditOp.SCALE, factor, Lifetime.SESSION, P0))
    ledger.undo()
    ones = np.ones(8, dtype=np.float32)
    assert ledger.table.apply_write("act.blk.0.ffn", ones.copy())[7] == 2.0
    ledger.undo()
    assert ledger.table.is_clean()
