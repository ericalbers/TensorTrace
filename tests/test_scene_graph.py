"""Scene graph tests: geometry, event folding, arcs, picking (numpy only)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from tensortrace.exec import CharTokenizer, ExecutionStepper, OpType
from tensortrace.gguf import GGUFFile
from tensortrace.scene import RowKind, SceneGraph, SphereHit
from tensortrace.scene import Arc, head_color
from tensortrace.scene.scene_graph import unit_sphere_points

VOCAB = 64


def _build(llama_model_path: Path, **kwargs) -> tuple[SceneGraph, ExecutionStepper]:
    from tensortrace.exec import ModelDesc

    gguf = GGUFFile(llama_model_path)
    desc = ModelDesc.from_gguf(gguf)
    graph = SceneGraph(desc, max_tokens=32, **kwargs)
    stepper = ExecutionStepper(gguf, CharTokenizer(VOCAB))
    return graph, stepper


def test_row_layout(llama_model_path: Path) -> None:
    graph, _ = _build(llama_model_path)
    assert len(graph.rows) == 1 + 2 * 3  # token strip + 3 rows x 2 layers
    assert (RowKind.TOKEN, -1) in graph.rows
    assert (RowKind.RESIDUAL, 0) in graph.rows
    assert (RowKind.HEAD, 1) in graph.rows
    assert (RowKind.FFN, 0) in graph.rows

    residual = graph.rows[(RowKind.RESIDUAL, 0)]
    assert residual.centers.shape == (32, 3)          # hidden=32, no subsampling
    assert np.allclose(residual.centers[:, 1], 0.0)
    head = graph.rows[(RowKind.HEAD, 0)]
    assert head.centers.shape == (4, 3)               # one sphere per head
    ffn = graph.rows[(RowKind.FFN, 0)]
    assert ffn.centers.shape == (48, 3)               # inter=48
    # layer planes are stacked along z
    assert np.allclose(graph.rows[(RowKind.RESIDUAL, 1)].centers[:, 2],
                       graph.layer_gap)


def test_subsampling(llama_model_path: Path) -> None:
    graph, _ = _build(llama_model_path, max_per_row=8)
    assert graph.rows[(RowKind.RESIDUAL, 0)].centers.shape == (8, 3)
    assert graph.rows[(RowKind.FFN, 0)].centers.shape == (8, 3)
    # source indices are unique and in range
    src = graph.rows[(RowKind.FFN, 0)].source_indices
    assert len(np.unique(src)) == 8
    assert src.min() >= 0 and src.max() < 48


def test_event_folding_updates_rows(llama_model_path: Path) -> None:
    graph, stepper = _build(llama_model_path)
    residual = graph.rows[(RowKind.RESIDUAL, 0)]
    ffn = graph.rows[(RowKind.FFN, 0)]
    head = graph.rows[(RowKind.HEAD, 0)]
    assert np.all(residual.values == 0.0)

    for ev in stepper.run("a"):
        graph.on_event(ev)
        if ev.point.op == OpType.RESIDUAL_ADD and ev.point.layer == 0:
            assert np.allclose(residual.values, ev.values)
            assert np.any(residual.values != 0.0)
        if ev.point.op == OpType.ACTIVATION and ev.point.layer == 0:
            assert np.allclose(ffn.values, ev.values)

    # colors follow values (nonzero spheres are not the neutral color)
    assert np.any(residual.colors[:, :3] != residual.colors[0, :3])
    # single token: head "reach" equals its attention weight
    assert np.all(head.values == 1.0)


def test_arcs_accumulate_and_fade(llama_model_path: Path) -> None:
    graph, stepper = _build(llama_model_path, arc_threshold=0.0)
    events = list(stepper.run("ab"))
    for ev in events:
        graph.on_event(ev)
    # two tokens -> the second token's softmax events add arcs from token 0
    assert len(graph.arcs) > 0
    assert all(a.key_token == 0 and a.query_token == 1 for a in graph.arcs)

    polylines = graph.arc_polylines()
    assert len(polylines) == len(graph.arcs)
    pts, alpha, color = polylines[0]
    assert pts.shape == (25, 3)
    assert 0.0 < alpha <= 1.0
    assert all(0 <= c <= 255 for c in color)

    # arcs age on LOGITS events and eventually drop out
    for _ in range(45):
        graph._age_arcs()
    assert graph.arcs == []


def test_heads_reading_the_same_token_draw_separate_arcs(llama_model_path: Path) -> None:
    graph, _ = _build(llama_model_path)
    n = graph.model.n_heads
    arcs = [Arc(0, 0, 3, 0.5, head) for head in range(n)]
    lines = np.stack([graph.arc_points(arc) for arc in arcs])
    np.testing.assert_allclose(lines[:, [0, -1]], np.repeat(lines[:1, [0, -1]], n, axis=0),
                               atol=1e-6)                       # same two tokens
    middles = lines[:, 12]
    gaps = np.linalg.norm(middles[:, None] - middles[None], axis=-1)
    assert gaps[~np.eye(n, dtype=bool)].min() > 0.05
    assert len({head_color(h) for h in range(32)}) == 32


def test_arc_filter_and_selection(llama_model_path: Path) -> None:
    graph, _ = _build(llama_model_path)
    strong, weak = Arc(0, 0, 2, 0.9, 0), Arc(0, 1, 2, 0.1, 1)
    graph.arcs = [weak, strong]
    assert graph.drawn_arcs() == [(strong, 0.9), (weak, 0.1)]
    graph.arc_head = 1
    assert graph.drawn_arcs() == [(weak, 0.1)]
    graph.select(RowKind.HEAD, 0, 0)
    graph.select_arc(strong)          # stays, whatever the filter; one selection
    assert graph.selected is None
    assert [arc for arc, _ in graph.drawn_arcs()] == [strong, weak]
    assert graph.drawn_arcs()[0][1] == 1.0
    graph.show_arcs = False
    assert graph.drawn_arcs() == []
    graph.select(RowKind.HEAD, 0, 0)
    assert graph.selected_arc is None


def test_glyph_geometry(llama_model_path: Path) -> None:
    graph, _ = _build(llama_model_path)
    row = graph.rows[(RowKind.RESIDUAL, 0)]
    template = len(unit_sphere_points())
    pts = graph.glyph_points(row)
    assert pts.shape == (len(row.centers) * template, 3)
    colors = graph.glyph_colors(row)
    assert colors.shape == (len(row.centers) * template, 4)
    # each sphere is centered on its row center
    first = pts[:template]
    assert np.allclose(first.mean(axis=0), row.centers[0], atol=1e-5)


def test_column_and_tokens(llama_model_path: Path) -> None:
    graph, stepper = _build(llama_model_path)
    for ev in stepper.run("ab"):
        graph.on_event(ev)
    assert graph.active_token == 1
    assert len(graph.token_ids) == 2
    column = graph.column_points()
    assert column.shape == (2, 3)
    token_row = graph.rows[(RowKind.TOKEN, -1)]
    assert token_row.values[0] == 1.0 and token_row.values[1] == 1.0
    assert np.isclose(column[0, 0], graph._token_x(1))


def test_lookup_resolves_spheres(llama_model_path: Path) -> None:
    graph, stepper = _build(llama_model_path)
    for ev in stepper.run("a"):
        graph.on_event(ev)

    hit = graph.lookup(RowKind.RESIDUAL, 0, 5)
    assert isinstance(hit, SphereHit)
    assert hit.kind == RowKind.RESIDUAL
    assert hit.layer == 0
    assert hit.tensor == "blk.0.attn_output.weight"
    assert hit.index == (5,)
    assert np.isclose(hit.value, graph.rows[(RowKind.RESIDUAL, 0)].values[5])

    head_hit = graph.lookup(RowKind.HEAD, 1, 2)
    assert head_hit is not None and head_hit.tensor == "blk.1.attn_q.weight"
    assert head_hit.index == (2,)

    assert graph.lookup(RowKind.RESIDUAL, 0, 9999) is None
    assert graph.lookup(RowKind.RESIDUAL, 42, 0) is None


def test_subsampled_rows_show_their_own_channels(llama_model_path) -> None:
    """A sphere labelled channel i must show channel i, not the i-th sphere's."""
    import numpy as np

    from tensortrace.exec import ModelDesc
    from tensortrace.exec.events import ExecPoint, OpType, StepEvent
    from tensortrace.gguf import GGUFFile
    from tensortrace.scene import RowKind, SceneGraph

    with GGUFFile(llama_model_path) as gguf:
        desc = ModelDesc.from_gguf(gguf)
    graph = SceneGraph(desc, max_per_row=7, max_tokens=8)

    def send(op, values):
        graph.on_event(StepEvent(ExecPoint(0, op, 0), "t",
                                 values=np.asarray(values, dtype=np.float32)))

    residual = graph.rows[(RowKind.RESIDUAL, 0)]
    send(OpType.RESIDUAL_ADD, np.arange(desc.hidden_dim))
    np.testing.assert_array_equal(residual.values, residual.source_indices)
    hit = graph.lookup(RowKind.RESIDUAL, 0, 3)
    assert hit.value == hit.index[0]

    ffn = graph.rows[(RowKind.FFN, 0)]
    send(OpType.FFN_UP, np.arange(desc.intermediate_dim))
    send(OpType.FFN_UP, np.full(4, 99.0))  # a Step Into chunk is not a full row
    np.testing.assert_array_equal(ffn.values, ffn.source_indices)

    graph.reset()
    assert not residual.values.any() and not graph.token_ids and not graph.arcs


def test_groups_show_their_strongest_channel(llama_model_path) -> None:
    from tensortrace.exec.events import ExecPoint, StepEvent

    graph, _ = _build(llama_model_path, max_per_row=8)
    values = np.full(32, 0.01, dtype=np.float32)
    values[13] = -5.0   # evenly spaced sampling would miss this one
    graph.on_event(StepEvent(ExecPoint(0, OpType.RESIDUAL_ADD, 0), "t", values=values))
    row = graph.rows[(RowKind.RESIDUAL, 0)]
    hit = graph.lookup(RowKind.RESIDUAL, 0, graph.sphere_of(row, 13))
    assert hit.index == (13,) and hit.value == -5.0


def test_quiet_spheres_are_dark_and_long_rows_wrap(llama_model_path) -> None:
    graph, _ = _build(llama_model_path, lane_size=16)
    row = graph.rows[(RowKind.FFN, 0)]
    assert len(np.unique(row.centers[:, 1])) == 3      # 48 spheres in lanes of 16
    assert len(np.unique(row.centers, axis=0)) == 48
    assert row.colors[:, :3].max() < 80
    graph.reset()
    assert row.colors[:, :3].max() < 80
    assert graph.cmap(np.array([0.5]))[0, :3].max() < 0.3
