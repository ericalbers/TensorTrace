"""Edits that could not work are refused when made; baking; the weight cache."""

import numpy as np
import pytest
from test_phase10 import q4_0_model_path  # noqa: F401 - a fixture

from tensortrace.edits import EditOp, EditRecord, EditScope, Lifetime, PatchTable
from tensortrace.exec import (
    Branch, CharTokenizer, ExecutionStepper, Stopped, WeightCache, run_branch,
)
from tensortrace.exec.events import ExecPoint, OpType
from tensortrace.gguf import GGUFFile

P0 = ExecPoint(-1, OpType.EMBED_LOOKUP, 0)
Q = "blk.0.attn_q.weight"


def _edit(tensor, index, op=EditOp.SET, value=1.0):
    return EditRecord(tensor, index, op, value, EditScope.ACTIVATION, Lifetime.SESSION, "", P0)


def _stepper(gguf, table=None, **options):
    return ExecutionStepper(gguf, CharTokenizer(64), patch_table=table, **options)


@pytest.mark.parametrize("record, message", [
    (_edit("act.blk.0.fnn", (3,)), "did you mean act.blk.0.ffn"),
    (_edit("act.blk.9.ffn", (3,)), "no such tensor or stream"),
    (_edit("act.blk.0.head", (1,)), "2 dimension"),
    (_edit(Q, (1,)), "2 dimension"),
    (_edit("residual", (32,)), "use 0 to 31"),
    (_edit("residual", (slice(4, 40),)), "use 0 to 31"),
    (_edit("act.blk.0.attention", (4, 0), EditOp.MASK), "use 0 to 3"),
])
def test_edits_the_model_has_no_place_for(llama_model_path, record, message) -> None:
    with GGUFFile(llama_model_path) as gguf:
        table = PatchTable()
        _stepper(gguf, table)
        for one in (table, table.copy()):
            with pytest.raises(ValueError, match=message):
                one.put(record)
            assert one.is_clean()
        early = PatchTable()
        early.put(record)               # it cannot know the model yet
        with pytest.raises(ValueError, match=message):
            _stepper(gguf, early)


@pytest.mark.parametrize("record, message", [
    (_edit("residual", (slice(0, 5),), value=(1.0, 2.0)), "do not fit"),
    (_edit("residual", (0,), EditOp.CLAMP, 1.0), "low and a high"),
    (_edit("residual", (0,), EditOp.CLAMP, (2.0, 1.0)), "low and a high"),
    (_edit("residual", (0,), EditOp.SCALE, (2.0, 1.0)), "one number"),
    (_edit("residual", (slice(0, 8, 2),)), "with a step"),
    (_edit("residual", (slice(5, 5),)), "selects nothing"),
    (_edit("residual", (-1,)), "whole number"),
    (_edit("w", (slice(None), slice(None)), value=(1.0, 2.0)), "both ends"),
])
def test_edits_that_make_no_sense_anywhere(record, message) -> None:
    with pytest.raises(ValueError, match=message):
        PatchTable().put(record)


def test_every_stream_can_be_edited_over_its_whole_size(llama_model_path) -> None:
    with GGUFFile(llama_model_path) as gguf:
        clean = [e.values for e in _stepper(gguf).run("ab") if e.point.op == OpType.LOGITS]
        streams = {k: v for k, v in _stepper(gguf).edit_targets.items()
                   if k.startswith("act.") and not k.endswith("attention")}
        assert len(streams) == 6
        for name, shape in streams.items():
            table = PatchTable()
            table.put(_edit(name, tuple(slice(0, n) for n in shape),
                            value=tuple(np.linspace(-1, 1, int(np.prod(shape))).tolist())))
            found = [e.values for e in _stepper(gguf, table).run("ab")
                     if e.point.op == OpType.LOGITS]
            assert not np.allclose(found[-1], clean[-1]), name


def test_freeze_pins_exactly_the_named_values() -> None:
    table = PatchTable()
    table.put(_edit("act.blk.0.head", (1, 2), EditOp.FREEZE, 9.0))
    out = table.apply_write("act.blk.0.head", np.zeros((4, 8), dtype=np.float32))
    assert out[1, 2] == 9.0 and np.count_nonzero(out) == 1


def test_a_list_of_values_lands_right_when_read_in_blocks() -> None:
    table = PatchTable()
    table.put(_edit("w", (slice(1, 5), 2), value=(1.0, 2.0, 3.0, 4.0)))
    table.put(_edit("w", (slice(2, None), 0), EditOp.ADD, tuple(range(6))))
    whole = np.zeros((8, 3), dtype=np.float32)
    expected = table.apply("w", whole.copy(), (slice(None), slice(None)))
    assert expected[1:5, 2].tolist() == [1, 2, 3, 4] and expected[7, 0] == 5
    for size in (1, 3, 5):
        blocks = [table.apply("w", whole[i:i + size].copy(), (slice(i, min(i + size, 8)),))
                  for i in range(0, 8, size)]
        np.testing.assert_array_equal(np.concatenate(blocks), expected)


# ------------------------------------------------------------------ baking

def test_a_baked_edit_applies_once(q4_0_model_path) -> None:  # noqa: F811
    with GGUFFile(q4_0_model_path) as gguf:
        before = gguf.tensor(Q).dequantize()
        column = int(np.argmax(np.abs(before[0])))
        table = PatchTable()
        assert table.put_baked(gguf, _edit(Q, (0, column), EditOp.SCALE, 2.0))
        for one in (table, table.copy()):           # a copy used to lose it
            after = _stepper(gguf, one).read(Q)
            assert after[0, column] == pytest.approx(2 * before[0, column], rel=0.1)
        table.put(_edit(Q, (0, column), value=before[0, column]))   # an exact edit instead
        np.testing.assert_array_equal(_stepper(gguf, table).read(Q), before)
        table.remove(Q, (0, column))
        assert table.is_clean() and not table.has_baked(Q)


def test_two_edits_baked_into_one_block(q4_0_model_path) -> None:  # noqa: F811
    with GGUFFile(q4_0_model_path) as gguf:
        table = PatchTable()
        table.put_baked(gguf, _edit(Q, (0, 3), value=5.0))
        alone = _stepper(gguf, table).read(Q)
        table.put_baked(gguf, _edit(Q, (0, 9), value=-5.0))
        both = _stepper(gguf, table).read(Q)
        assert both[0, 3] == pytest.approx(5, abs=0.7) and both[0, 9] == pytest.approx(-5, abs=0.7)
        table.remove(Q, (0, 9))
        np.testing.assert_array_equal(_stepper(gguf, table).read(Q), alone)


# ------------------------------------------------------------ weight cache

@pytest.mark.parametrize("model", ["llama_model_path", "llama_moe_model_path",
                                   "qwen3_style_model_path"])
@pytest.mark.parametrize("limit", [0, 9_000, None])
def test_kept_weights_change_nothing(request, model, limit) -> None:
    with GGUFFile(request.getfixturevalue(model)) as gguf:
        def table():
            made = PatchTable()
            made.put(_edit(Q, (slice(0, 9), 3), EditOp.SCALE, 3.0))
            return made
        cache = WeightCache(gguf, limit)
        for edits in (None, table(), None):         # edits must not leak into the cache
            plain = list(_stepper(gguf, edits and table()).run("abc", 2))
            kept = list(_stepper(gguf, edits, weights=cache).run("abc", 2))
            assert len(plain) == len(kept)
            for a, b in zip(plain, kept):
                assert a.point == b.point
                if a.values is not None:
                    np.testing.assert_array_equal(a.values, b.values)
        assert cache.room >= 0 and bool(cache._kept) == (limit != 0)


def test_the_cache_keeps_blocks_not_what_an_inspector_reads(llama_model_path) -> None:
    with GGUFFile(llama_model_path) as gguf:
        cache = WeightCache(gguf)
        cache.read(Q, (slice(0, 1),))
        cache.read(Q, (slice(None), 3))
        cache.read(Q)
        assert not cache._kept
        block = cache.read(Q, (slice(0, 32),))
        assert cache.read(Q, (slice(0, 32),)) is block and not block.flags.writeable


def test_a_branch_can_be_stopped(llama_model_path) -> None:
    with GGUFFile(llama_model_path) as gguf:
        stepper = _stepper(gguf)
        list(stepper.run("ab"))
        with pytest.raises(Stopped):
            run_branch(gguf, CharTokenizer(64), Branch("b", stepper.snapshot()), stop=lambda: True)
