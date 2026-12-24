"""MASK edits on attention."""

from __future__ import annotations

import numpy as np
import pytest

from tensortrace.edits import EditOp, EditRecord, EditScope, Lifetime, PatchTable
from tensortrace.exec import CharTokenizer, ExecPoint, ExecutionStepper, OpType, Recording
from tensortrace.gguf import GGUFFile
from tensortrace.scene import RowKind, SceneGraph, SphereHit
from tensortrace.ui.inspector import build_edit, parse_edit_value

VOCAB = 64
START = ExecPoint(-1, OpType.EMBED_LOOKUP, 0)


def _mask(index, tensor="act.blk.1.attention", op=EditOp.MASK) -> EditRecord:
    return EditRecord(tensor=tensor, index=index, op=op, value=0.0,
                      scope=EditScope.ACTIVATION, lifetime=Lifetime.SESSION,
                      label="mask", created_at=START)


def _run(path, *records):
    table = PatchTable()
    for record in records:
        table.put(record)
    with GGUFFile(path) as gguf:
        stepper = ExecutionStepper(gguf, CharTokenizer(VOCAB), patch_table=table)
        return Recording.of_run(stepper, "abcd")


def test_a_masked_token_is_not_read(llama_model_path) -> None:
    clean = _run(llama_model_path)
    masked = _run(llama_model_path, _mask((2, 1)))
    before, after = (r.passes(3)[1].attention for r in (clean, masked))
    expected = before[2].copy()
    expected[1] = 0
    np.testing.assert_allclose(after[2], expected / expected.sum(), rtol=1e-5)
    np.testing.assert_array_equal(np.delete(after, 2, axis=0), np.delete(before, 2, axis=0))
    np.testing.assert_array_equal(masked.passes(3)[0].after, clean.passes(3)[0].after)
    assert not np.allclose(masked.logits(3), clean.logits(3))
    np.testing.assert_array_equal(masked.logits(0), clean.logits(0))  # token 2 was not there yet


def test_a_whole_token_and_a_blind_head(llama_model_path) -> None:
    run = _run(llama_model_path, _mask((slice(None), 0)))
    first, last = run.passes(0)[1], run.passes(3)[1]
    assert not first.attention.any() and not first.mixed.any()   # nothing else to read
    assert not last.attention[:, 0].any()
    np.testing.assert_allclose(last.attention.sum(axis=1), 1, rtol=1e-5)


def test_masks_that_would_do_nothing_are_refused() -> None:
    table = PatchTable()
    for record in (_mask((0, 0), "blk.0.attn_q.weight"), _mask((0,), "residual"),
                   _mask((0, 0), op=EditOp.ZERO)):
        with pytest.raises(ValueError, match="MASK works on"):
            table.put(record)
    assert table.is_clean()


def test_masking_from_the_inspector(llama_model_path) -> None:
    head = SphereHit(RowKind.HEAD, 1, "", (2,), 0.5, 2)
    value = parse_edit_value("2", EditOp.MASK)
    record = build_edit(head, EditOp.MASK, value, Lifetime.SESSION, START)
    assert (record.tensor, record.index) == ("act.blk.1.attention", (2, 1))
    assert record.label == "Mask token 2 from layer 1 head 2"
    for text in ("0", "", "x"):
        with pytest.raises(ValueError):
            parse_edit_value(text, EditOp.MASK)
    _run(llama_model_path, record)
    with GGUFFile(llama_model_path) as gguf:
        stepper = ExecutionStepper(gguf, CharTokenizer(VOCAB))
        graph = SceneGraph(stepper.model)
    graph.set_edits([record])
    assert graph.edit_flags[(RowKind.HEAD, 1)][2] == EditOp.MASK.value
    assert not graph.edit_flags[(RowKind.HEAD, 1)][[0, 1, 3]].any()
