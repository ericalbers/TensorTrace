"""Inspector report tests (pure formatting, no Qt)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from tensortrace.exec import (
    CharTokenizer, ExecutionStepper, ModelDesc, PassRecorder, trace_object,
)
from tensortrace.gguf import GGUFFile
from tensortrace.scene import Arc, RowKind, SceneGraph
from tensortrace.ui.inspector import arc_sections, inspector_sections, inspector_text

VOCAB = 64


def _report(path: Path, kind: RowKind, layer: int, index: int, prompt: str = "ab"):
    with GGUFFile(path) as gguf:
        graph = SceneGraph(ModelDesc.from_gguf(gguf), max_tokens=16)
        stepper = ExecutionStepper(gguf, CharTokenizer(VOCAB))
        record = PassRecorder(stepper.model)
        for ev in stepper.run(prompt) if prompt else ():
            graph.on_event(ev)
            record.on_event(ev)
        hit = graph.lookup(kind, layer, index)
        name = {RowKind.RESIDUAL: "residual", RowKind.HEAD: "head",
                RowKind.FFN: "ffn"}[kind]
        trace = trace_object(stepper, record, name, layer, index)
        sections = dict(inspector_sections(hit, gguf, stepper, trace, record))
        return sections, trace, hit, gguf.tensor(
            "blk.1.ffn_gate.weight").dequantize().copy()


def _find(sections, start):
    return next(lines for title, lines in sections.items() if title.startswith(start))


def test_channel_report(llama_model_path: Path) -> None:
    sections, _, hit, _ = _report(llama_model_path, RowKind.RESIDUAL, 0, 5)
    text = inspector_text(list(sections.items()))
    assert "layer 0 channel 5 (residual channel)" in text
    assert f"{hit.value:+.6f}" in sections["Value"][0]
    assert any("embedding channel 5" in line for line in _find(sections, "Feeds in"))
    assert any("layer 1 head" in line for line in _find(sections, "Flows out"))
    assert "Share of the stream leaving layer 0" in sections
    # both matrices that write the channel, at its own row
    assert "row 5 of" in _find(sections, "Weights: blk.0.attn_output.weight")[0]
    assert "row 5 of" in _find(sections, "Weights: blk.0.ffn_down.weight")[0]
    assert "block" not in text  # fixture weights are F32 (no blocks)


def test_neuron_report_lists_the_weights_that_feed_it(llama_model_path: Path) -> None:
    sections, trace, _, gate = _report(llama_model_path, RowKind.FFN, 1, 20)
    lines = _find(sections, "Feeds in")
    for line, link in zip(lines, trace.inputs, strict=True):
        assert f"channel {link.index} " in line
        assert f"(weight {gate[20, link.index]:+.4f})" in line


def test_head_report_shows_attention(llama_model_path: Path) -> None:
    sections, *_ = _report(llama_model_path, RowKind.HEAD, 0, 2)
    assert "reach-back weight" in sections["Attention"][0]
    lines = _find(sections, "Feeds in")
    assert any("query strength" in line for line in lines)
    assert any("of its attention" in line for line in lines)


def test_report_before_running_shows_weights_only(llama_model_path: Path) -> None:
    sections, trace, _, gate = _report(llama_model_path, RowKind.FFN, 1, 20, prompt="")
    assert not trace.measured
    assert any("largest weights" in title for title in sections)
    strongest = int(np.argmax(np.abs(gate[20])))
    assert f"channel {strongest} " in _find(sections, "Feeds in")[0]


def test_arc_report() -> None:
    tokens = [(1, "The"), (2, " cat"), (3, " sat")]
    attention = np.array([[0.1, 0.7, 0.2], [0.5, 0.3, 0.2]])
    text = inspector_text(arc_sections(Arc(4, 1, 2, 0.7, 0), tokens, attention))
    assert "token 3 ·sat  reads  token 2 ·cat" in text
    assert "layer 4 · head 0" in text and "70.00%" in text
    assert "<- this arc" in text and "(itself)" in text
    assert "head 1" in text and "30.0%" in text      # the other head on that token
    assert "70.00%" in inspector_text(arc_sections(Arc(4, 1, 2, 0.7, 0), tokens))
