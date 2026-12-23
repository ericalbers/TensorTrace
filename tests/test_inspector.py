"""Inspector report tests (pure formatting, no Qt)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from tensortrace.exec import CharTokenizer, ExecutionStepper, ModelDesc
from tensortrace.gguf import GGUFFile
from tensortrace.scene import RowKind, SceneGraph
from tensortrace.ui.inspector import inspector_sections, inspector_text

VOCAB = 64


def _run(model_path: Path):
    gguf = GGUFFile(model_path)
    graph = SceneGraph(ModelDesc.from_gguf(gguf), max_tokens=16)
    stepper = ExecutionStepper(gguf, CharTokenizer(VOCAB))
    for ev in stepper.run("ab"):
        graph.on_event(ev)
    return gguf, graph, stepper


def test_inspector_report_sections(llama_model_path: Path) -> None:
    gguf, graph, stepper = _run(llama_model_path)
    try:
        hit = graph.lookup(RowKind.RESIDUAL, 0, 5)
        assert hit is not None
        sections = inspector_sections(hit, gguf, stepper)
        titles = [t for t, _ in sections]
        assert titles[0] == "Object"
        assert "Tensor" in titles
        assert "Shape" in titles
        assert "Index" in titles
        assert "Value" in titles
        assert any(title.startswith("Weight row") or title.startswith("Elements")
                   for title in titles)
        assert "Residual contribution" in titles

        text = inspector_text(sections)
        assert "blk.0.attn_output.weight" in text
        assert "[Value]" in text
        assert "residual channel" in text
        # neighbor list marks the picked element
        assert "> [" in text
    finally:
        gguf.close()


def test_inspector_neighbors_match_tensor_values(llama_model_path: Path) -> None:
    gguf, graph, stepper = _run(llama_model_path)
    try:
        hit = graph.lookup(RowKind.RESIDUAL, 1, 20)
        assert hit is not None
        sections = inspector_sections(hit, gguf, stepper)
        neighbors = next(lines for title, lines in sections
                         if title.startswith("Weight row") or title.startswith("Elements"))
        # the picked value line must equal the tensor's own dequantized value
        full = gguf.tensor(hit.tensor).dequantize()
        shape = gguf.tensor_infos[hit.tensor].shape
        row, col = np.unravel_index(20, shape)[0], np.unravel_index(20, shape)[-1]
        lo = max(0, col - 4)
        picked_line = next(line for line in neighbors if line.startswith("  >"))
        assert f"{full[row, col]:+.6f}" in picked_line
    finally:
        gguf.close()


def test_inspector_head_hit_has_attention_section(llama_model_path: Path) -> None:
    gguf, graph, stepper = _run(llama_model_path)
    try:
        hit = graph.lookup(RowKind.HEAD, 0, 2)
        assert hit is not None
        sections = inspector_sections(hit, gguf, stepper)
        titles = [t for t, _ in sections]
        assert "Attention" in titles
        assert "reach-back weight" in inspector_text(sections)
    finally:
        gguf.close()


def test_inspector_raw_block_bytes(llama_model_path: Path) -> None:
    gguf, graph, stepper = _run(llama_model_path)
    try:
        hit = graph.lookup(RowKind.RESIDUAL, 0, 0)
        assert hit is not None
        sections = inspector_sections(hit, gguf, stepper)
        titles = [t for t, _ in sections]
        assert "Raw block" not in titles  # fixture weights are F32 (no blocks)
    finally:
        gguf.close()
