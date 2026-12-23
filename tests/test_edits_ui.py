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


def test_build_edit_unravels_flat_index_to_full_rank(llama_model_path: Path) -> None:
    gguf, _, hit = _graph_and_hit(llama_model_path)
    try:
        record = build_edit(gguf, hit, EditOp.SET, 3.5, Lifetime.SESSION, P0)
        shape = gguf.tensor_infos[hit.tensor].shape
        assert len(record.index) == len(shape)
        flat = int(np.ravel_multi_index(tuple(int(c) for c in record.index), shape))
        assert flat == hit.index[0]
        assert record.original_value is not None
        # original value equals the pristine dequantized element
        pristine = gguf.tensor(hit.tensor).dequantize(record.index)
        assert record.original_value == float(np.asarray(pristine).reshape(-1)[0])
    finally:
        gguf.close()


def test_build_edit_freeze_targets_residual_write(llama_model_path: Path) -> None:
    gguf, _, hit = _graph_and_hit(llama_model_path)
    try:
        record = build_edit(gguf, hit, EditOp.FREEZE, 2.5, Lifetime.TOKEN, P0)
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
        shapes = {name: info.shape for name, info in gguf.tensor_infos.items()}
        record = build_edit(gguf, hit, EditOp.ZERO, 0.0, Lifetime.SESSION, P0)
        graph.set_edits([record], shapes=shapes)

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
        graph.set_edits([], shapes=shapes)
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
        graph.set_edits([build_edit(gguf, hit, EditOp.SET, 0.0,
                                    Lifetime.SESSION, P0)])
        hud.refresh()
        assert "1" in hud._rows["stats_edits"].text
        renderer.close()
    finally:
        gguf.close()


def test_shell_controller_applies_shared_patch_table(llama_model_path: Path) -> None:
    pytest.importorskip("PySide6")
    from tensortrace.ui.shell import ExecutionController

    gguf = GGUFFile(llama_model_path)
    try:
        table = PatchTable()
        ledger = EditLedger(table)
        controller = ExecutionController(gguf, CharTokenizer(VOCAB), patch_table=table)
        events: list = []
        controller.event_ready.connect(events.append)

        ledger.commit(build_edit(
            gguf, SphereHit(RowKind.RESIDUAL, 0, "blk.0.attn_norm.weight",
                            (0,), 1.0, 0),
            EditOp.SET, 0.0, Lifetime.SESSION, P0))
        controller._dispatch("start", ("a", 0))
        for _ in range(10):
            controller._dispatch("step_over")
        layernorm = next(ev for ev in events if ev.point.op == OpType.LAYERNORM)
        assert layernorm.values[0] == 0.0
        ledger.undo()
        assert table.is_clean()
    finally:
        gguf.close()
