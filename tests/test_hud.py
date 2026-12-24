"""HUD tests: formatting units + off-screen overlay smoke."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tensortrace.exec.events import ExecPoint, OpType, StepEvent
from tensortrace.scene import RowKind
from tensortrace.scene.hud import (
    fmt_quant,
    fmt_shape,
    fmt_tensor_name,
    fmt_value,
    op_color,
    progress_bar,
)


def test_progress_bar() -> None:
    assert progress_bar(0, 10, width=5) == "[-----]"
    assert progress_bar(5, 10, width=5) == "[##---]"
    assert progress_bar(10, 10, width=5) == "[#####]"
    assert progress_bar(20, 10, width=5) == "[#####]"  # clamped
    assert progress_bar(1, 0, width=3) == "[###]"       # degenerate total


def test_value_formatting() -> None:
    assert fmt_value(0.0) == "+0.000000"
    assert fmt_value(-1.5) == "-1.500000"
    assert "nan" in fmt_value(np.nan)
    assert "inf" in fmt_value(np.inf)


def test_tensor_name_ellipsis() -> None:
    assert fmt_tensor_name("blk.0.attn_q.weight", width=34) == \
        "blk.0.attn_q.weight".ljust(34)
    long = "blk.27.ffn_gate_exps.weight"
    out = fmt_tensor_name(long, width=12)
    assert len(out) == 12
    assert "…" in out


def test_shape_and_quant_formatting() -> None:
    assert fmt_shape((2048, 1024)) == "(2048, 1024)"
    assert fmt_shape((151936,)) == "(151936,)"

    class Info:
        block_size = 256
        n_blocks = 8

    class Q:
        name = "Q4_K"

    assert fmt_quant(Q(), Info()) == "Q4_K · block 256 · 8 blocks"

    class QF:
        name = "F16"

    assert fmt_quant(QF(), Info()) == "F16 · full precision"


def test_op_colors_cover_categories() -> None:
    attention = op_color(OpType.ATTN_SOFTMAX)
    ffn = op_color(OpType.ACTIVATION)
    output = op_color(OpType.LOGITS)
    assert attention != ffn != output
    assert all(0.0 <= c <= 1.0 for c in (*attention, *ffn, *output))


def _event(op=OpType.ATTN_SOFTMAX, layer=3, token=1, tensor="blk.3.attn_q.weight"):
    return StepEvent(point=ExecPoint(layer, op, token), tensor=tensor,
                     values=np.zeros(4, dtype=np.float32))


@pytest.fixture()
def hud(llama_model_path: Path):
    pv = pytest.importorskip("pyvista")
    from tensortrace.exec import ModelDesc
    from tensortrace.gguf import GGUFFile
    from tensortrace.scene import SceneGraph, SceneRenderer

    gguf = GGUFFile(llama_model_path)
    graph = SceneGraph(ModelDesc.from_gguf(gguf), max_tokens=16)
    renderer = SceneRenderer(graph, off_screen=True, window_size=(900, 560))
    hud = renderer.enable_hud(gguf)
    yield hud, graph
    renderer.close()


def test_hud_state_updates_with_events(hud) -> None:
    hud_obj, _ = hud
    hud_obj.on_event(_event(op=OpType.FFN_GATE, layer=7, token=2,
                            tensor="blk.7.ffn_gate.weight"))
    hud_obj.refresh()
    assert "2/2" in hud_obj._rows["state_token"].text
    assert "7/2" in hud_obj._rows["state_layer"].text
    assert "FFN_GATE" in hud_obj._rows["state_op"].text
    assert "blk.7.ffn_gate.weight" in hud_obj._rows["state_tensor"].text


def test_hud_selection_from_pick(hud) -> None:
    hud_obj, graph = hud
    hit = graph.lookup(RowKind.RESIDUAL, 0, 5)
    assert hit is not None
    hud_obj.set_picked(hit)
    hud_obj.refresh()
    text = hud_obj._rows["sel_kind"].text
    assert "blk.0.attn_output.weight" in text
    quant = hud_obj._rows["sel_quant"].text
    assert "F32" in quant
    value = hud_obj._rows["sel_value"].text
    assert value.startswith(" value    ")

    hud_obj.clear_selection()
    hud_obj.refresh()
    assert "click a sphere" in hud_obj._rows["sel_hint"].text


def test_hud_renders_offscreen(hud, tmp_path: Path) -> None:
    hud_obj, graph = hud
    hud_obj.on_event(_event())
    hud_obj.refresh()
    path = tmp_path / "hud.png"
    hud_obj.renderer.screenshot(path)
    assert path.exists() and path.stat().st_size > 500


def test_hud_lines_are_upright_and_do_not_overlap(hud) -> None:
    hud_obj, _ = hud
    hud_obj.on_event(_event())
    hud_obj.refresh()
    width, height = hud_obj.plotter.window_size
    y = {key: row.actor.GetPosition()[1] for key, row in hud_obj._rows.items()}
    # display coordinates grow upwards: the title is at the top, then the state
    assert height - 40 < y["title"] < height
    assert y["title"] > y["state_token"] > y["state_layer"] > y["state_op"]
    assert y["controls"] < 40
    columns: dict = {}
    for key, row in hud_obj._rows.items():
        columns.setdefault(row.actor.GetPosition()[0], []).append(y[key])
    for ys in columns.values():
        assert np.diff(sorted(ys)).min() >= hud_obj.font_size + 4
