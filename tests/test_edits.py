"""Edit-layer tests: patch table contract, lifetimes, apply, ledger, stepper
integration (including the phase-8 "first test": exact override on Q4_K)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))

from conftest import _k_quant_bytes  # noqa: E402

from gguf import GGUFWriter
from gguf.constants import GGMLQuantizationType as Q
from gguf.quants import quant_shape_to_byte_shape

from tensortrace.edits import (
    EditLedger,
    EditOp,
    EditRecord,
    EditScope,
    Lifetime,
    PatchTable,
    bake_record,
    describe,
    should_expire,
)
from tensortrace.exec import CharTokenizer, ExecutionStepper
from tensortrace.exec.events import ExecPoint, OpType
from tensortrace.gguf import GGUFFile

VOCAB = 64
P0 = ExecPoint(-1, OpType.EMBED_LOOKUP, 0)


def _rec(tensor="t.weight", index=(0, 1), op=EditOp.SET, value=0.0,
         scope=EditScope.WEIGHT, lifetime=Lifetime.SESSION,
         point=P0, label="") -> EditRecord:
    return EditRecord(tensor=tensor, index=index, op=op, value=value,
                      scope=scope, lifetime=lifetime, label=label,
                      created_at=point)


# ------------------------------------------------------------------ lifetimes


def test_step_lifetime_expires_after_its_operation() -> None:
    created = ExecPoint(2, OpType.ATTN_QKV_PROJ, 0)
    record = _rec(lifetime=Lifetime.STEP, point=created)
    assert not should_expire(record, created)                       # active at its own op
    assert should_expire(record, ExecPoint(2, OpType.ATTN_SCORES, 0))
    assert should_expire(record, ExecPoint(2, OpType.ATTN_SOFTMAX, 0))
    assert should_expire(record, ExecPoint(3, OpType.LAYERNORM, 0))
    # a later token always outranks
    assert should_expire(record, ExecPoint(0, OpType.LAYERNORM, 1))


@pytest.mark.parametrize("model", ["llama_model_path", "llama_moe_model_path"])
def test_step_edit_covers_exactly_one_operation(model, request) -> None:
    """At every event of two tokens: norms and residual adds occur twice per layer."""
    with GGUFFile(request.getfixturevalue(model)) as gguf:
        points = [ev.point for ev in ExecutionStepper(gguf, CharTokenizer(VOCAB)).run("ab")]
        table = PatchTable()
        run = ExecutionStepper(gguf, CharTokenizer(VOCAB), patch_table=table).run("ab")
        record = None
        for i, ev in enumerate(run):
            if record is not None:                 # the operation just run could see it
                assert record in table.overlaps("t.weight", (i - 1,)), points[i - 1]
            if i >= 2:                             # and the one before that is gone
                assert not table.covers("t.weight", (i - 2,)), points[i - 2]
            assert list(table.active(ev.point)) == []
            record = _rec(index=(i,), lifetime=Lifetime.STEP, point=ev.point)
            table.put(record)


def test_step_edit_dated_further_on_waits_for_its_point() -> None:
    """As loaded from a script; also when the table has been through a run before."""
    ops = [OpType.LAYERNORM, OpType.FFN_UP, OpType.ACTIVATION, OpType.FFN_DOWN]
    stream = [ExecPoint(-1, OpType.EMBED_LOOKUP, 0), *(ExecPoint(0, op, 0) for op in ops)]
    table = PatchTable()
    for _ in range(2):
        table.put(_rec(index=(0,), lifetime=Lifetime.STEP, point=stream[3]))
        alive = []
        for point in stream:
            table.expire(point)
            alive.append(len(table))
        assert alive == [1, 1, 1, 1, 0]


def test_step_edit_by_a_rule_covers_the_next_operation() -> None:
    norm, qkv = ExecPoint(0, OpType.LAYERNORM, 0), ExecPoint(0, OpType.ATTN_QKV_PROJ, 0)
    table = PatchTable()
    table.expire(norm)                             # rules add edits after the expiry
    table.put(_rec(index=(0,), lifetime=Lifetime.STEP, point=norm))
    assert len(table) == 1
    table.expire(qkv)
    assert len(table) == 0


def test_token_lifetime_expires_at_token_advance() -> None:
    created = ExecPoint(5, OpType.FFN_DOWN, 1)
    record = _rec(lifetime=Lifetime.TOKEN, point=created)
    assert not should_expire(record, ExecPoint(6, OpType.RESIDUAL_ADD, 1))
    assert not should_expire(record, ExecPoint(-1, OpType.EMBED_LOOKUP, 1))
    assert should_expire(record, ExecPoint(-1, OpType.EMBED_LOOKUP, 2))


def test_session_lifetime_never_expires() -> None:
    record = _rec(lifetime=Lifetime.SESSION)
    assert not should_expire(record, ExecPoint(99, OpType.LOGITS, 99))


# ------------------------------------------------------------------ apply ops


def test_apply_set_zero_scale_add_clamp() -> None:
    values = np.full((4, 8), 2.0, dtype=np.float32)
    full = (slice(None), slice(None))

    table = PatchTable()
    table.put(_rec(index=(1, 3), op=EditOp.SET, value=7.5))
    out = table.apply("t.weight", values.copy(), full)
    assert out[1, 3] == 7.5 and out[0, 0] == 2.0

    table = PatchTable()
    table.put(_rec(index=(slice(0, 2), slice(0, 4)), op=EditOp.ZERO))
    out = table.apply("t.weight", values.copy(), full)
    assert np.all(out[0:2, 0:4] == 0.0) and out[2, 0] == 2.0

    table = PatchTable()
    table.put(_rec(index=(slice(None), 2), op=EditOp.SCALE, value=0.5))
    out = table.apply("t.weight", values.copy(), full)
    assert np.all(out[:, 2] == 1.0) and out[0, 1] == 2.0

    table = PatchTable()
    table.put(_rec(index=(0, 0), op=EditOp.ADD, value=3.0))
    out = table.apply("t.weight", values.copy(), full)
    assert out[0, 0] == 5.0

    table = PatchTable()
    table.put(_rec(index=(slice(None), slice(None)), op=EditOp.CLAMP, value=(-1.0, 1.0)))
    out = table.apply("t.weight", values.copy(), full)
    assert np.all(out == 1.0)


def test_apply_read_slice_mapping_and_exactness() -> None:
    # a row-chunk read: record coordinates are tensor coordinates
    values = np.arange(16, dtype=np.float32).reshape(4, 4)
    table = PatchTable()
    table.put(_rec(index=(2, 2), op=EditOp.SET, value=100.0))
    chunk = table.apply("t.weight", values[1:3].copy(), (slice(1, 3),))
    assert chunk[1, 2] == 100.0  # tensor (2,2) -> chunk (1,2)
    assert chunk[0, 0] == 4.0


def test_apply_ignores_freeze() -> None:
    values = np.ones((2, 2), dtype=np.float32)
    table = PatchTable()
    table.put(_rec(index=(1, 1), op=EditOp.FREEZE, value=9.0))
    out = table.apply("t.weight", values, (slice(None), slice(None)))
    assert np.all(out == 1.0)


def test_apply_works_on_readonly_f32_view() -> None:
    # F32 reads return non-writeable views; apply must copy first
    src = np.ones((4,), dtype=np.float32)
    view = src[:3]
    view.setflags(write=False)
    table = PatchTable()
    table.put(_rec(index=(1,), op=EditOp.SET, value=5.0))
    out = table.apply("t.weight", view, (slice(0, 3),))
    assert out[1] == 5.0 and src[1] == 1.0  # source untouched


# ------------------------------------------------------------------ patch table


def test_patch_table_lookup_contract() -> None:
    table = PatchTable()
    exact = _rec(index=(2, 3))
    row = _rec(index=(1, slice(None)), op=EditOp.SCALE, value=0.5)
    whole = _rec(index=(slice(None), slice(None)), op=EditOp.SCALE, value=0.5)
    table.put(exact)
    table.put(row)
    table.put(whole)

    assert table.get("t.weight", (2, 3)) is exact
    assert table.get("t.weight", (0, 0)) is None
    assert table.find("t.weight", (1, 7)) is row           # only row covers
    assert table.find("t.weight", (2, 3)) is exact         # exact beats slices
    assert table.find("t.weight", (4, 4)) is whole
    assert len(table.overlaps("t.weight", (slice(None), slice(None)))) == 3
    assert len(table.overlaps("t.weight", (slice(1, 2), slice(None)))) == 2
    assert table.covers("t.weight", (slice(0, 1), slice(0, 1)))
    assert not table.covers("other", (slice(None),))

    removed = table.remove("t.weight", (2, 3))
    assert removed is exact and len(table) == 2
    # remove() falls back to the most specific covering record (contract)
    second = table.remove("t.weight", (2, 3))
    assert second is whole and len(table) == 1
    assert table.remove("t.weight", (2, 3)) is None  # row covers only dim0=1

    assert not table.is_clean()
    table.revert_all()
    assert table.is_clean() and len(table) == 0


def test_patch_table_expire_drops_by_lifetime() -> None:
    table = PatchTable()
    p = ExecPoint(1, OpType.ATTN_QKV_PROJ, 0)
    table.put(_rec(index=(0,), lifetime=Lifetime.STEP, point=p))
    table.put(_rec(index=(1,), lifetime=Lifetime.TOKEN, point=p))
    table.put(_rec(index=(2,), lifetime=Lifetime.SESSION, point=p))
    table.expire(p)
    assert len(table) == 3                     # paused at p: all alive
    table.expire(ExecPoint(1, OpType.ATTN_SCORES, 0))
    assert len(table) == 2                     # STEP gone
    table.expire(ExecPoint(-1, OpType.EMBED_LOOKUP, 1))
    assert len(table) == 1                     # TOKEN gone
    table.expire(ExecPoint(9, OpType.LOGITS, 9))
    assert len(table) == 1                     # SESSION survives


# ------------------------------------------------------------------ ledger


def test_ledger_undo_redo_revert() -> None:
    table = PatchTable()
    ledger = EditLedger(table)
    a = ledger.commit(_rec(index=(0,), value=1.0))
    b = ledger.commit(_rec(index=(1,), op=EditOp.ZERO))
    assert len(table) == 2 and len(ledger) == 2

    assert ledger.undo() is b
    assert table.get("t.weight", (1,)) is None and table.get("t.weight", (0,)) is a
    assert ledger.redo() is b
    assert table.get("t.weight", (1,)) is b
    assert ledger.undo() is b and ledger.undo() is a
    assert ledger.undo() is None

    ledger.redo()
    ledger.redo()
    reverted = ledger.revert_all()
    assert len(reverted) == 2 and table.is_clean()


def test_ledger_describe_entry() -> None:
    record = _rec(tensor="blk.7.ffn_gate.weight", index=(1342,),
                  op=EditOp.ZERO, value=0.0, scope=EditScope.WEIGHT,
                  lifetime=Lifetime.SESSION,
                  point=ExecPoint(7, OpType.FFN_GATE, 3), label="disable neuron")
    text = describe(record)
    assert "blk.7.ffn_gate.weight[1342]" in text
    assert "ZERO" in text and "SESSION" in text and "WEIGHT" in text
    assert "[3:7:FFN_GATE]" in text


def test_bake_contract(llama_model_path: Path, tiny_gguf_path: Path) -> None:
    # full-precision tensors cannot be baked
    with GGUFFile(llama_model_path) as gguf:
        record = _rec(tensor="blk.0.attn_norm.weight")
        result = bake_record(gguf, record)
        assert result.supported is False and result.lossy is True
        assert "quantized" in result.note
    # K-quant bakes are unavailable in gguf-py 0.19 (clear note, still lossy)
    with GGUFFile(tiny_gguf_path) as gguf:
        record = _rec(tensor="blk.0.ffn_gate.weight", index=(0,))
        result = bake_record(gguf, record)
        assert result.supported is False and result.lossy is True
        assert "unavailable" in result.note


# ------------------------------------------------------------------ stepper integration


@pytest.fixture(scope="session")
def q4k_model_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A steppable 2-layer llama with blk.0.attn_q.weight stored as Q4_K.

    hidden=256 so every weight row is a multiple of the Q4_K block size.
    """
    path = tmp_path_factory.mktemp("edits") / "q4k.gguf"
    rng = np.random.default_rng(7)
    hidden, heads, kv_heads, head_dim, inter = 256, 4, 2, 64, 384
    writer = GGUFWriter(path, arch="llama")
    writer.add_name("q4k-edit-test")
    writer.add_context_length(64)
    writer.add_embedding_length(hidden)
    writer.add_block_count(2)
    writer.add_feed_forward_length(inter)
    writer.add_head_count(heads)
    writer.add_head_count_kv(kv_heads)
    writer.add_rope_dimension_count(head_dim)
    writer.add_rope_freq_base(10000.0)
    writer.add_layer_norm_rms_eps(1e-5)
    writer.add_vocab_size(VOCAB)
    writer.add_file_type(1)

    scale = 0.1
    writer.add_tensor("token_embd.weight",
                      rng.standard_normal((VOCAB, hidden), dtype=np.float32) * scale)
    writer.add_tensor("output_norm.weight", np.ones(hidden, dtype=np.float32))
    for i in range(2):
        p = f"blk.{i}"
        writer.add_tensor(f"{p}.attn_norm.weight", np.ones(hidden, dtype=np.float32))
        if i == 0:
            # Q4_K: (256, 256) elements = 256 blocks of 256 values x 144 bytes
            n_blocks = (hidden * hidden) // 256
            byte_shape = quant_shape_to_byte_shape((hidden, hidden), Q.Q4_K)
            writer.add_tensor(f"{p}.attn_q.weight",
                              _k_quant_bytes(rng, n_blocks, Q.Q4_K),
                              raw_shape=byte_shape, raw_dtype=Q.Q4_K)
        else:
            writer.add_tensor(f"{p}.attn_q.weight",
                              rng.standard_normal((hidden, hidden), dtype=np.float32) * scale)
        writer.add_tensor(f"{p}.attn_k.weight",
                          rng.standard_normal((kv_heads * head_dim, hidden),
                                              dtype=np.float32) * scale)
        writer.add_tensor(f"{p}.attn_v.weight",
                          rng.standard_normal((kv_heads * head_dim, hidden),
                                              dtype=np.float32) * scale)
        writer.add_tensor(f"{p}.attn_output.weight",
                          rng.standard_normal((hidden, heads * head_dim),
                                              dtype=np.float32) * scale)
        writer.add_tensor(f"{p}.ffn_norm.weight", np.ones(hidden, dtype=np.float32))
        writer.add_tensor(f"{p}.ffn_gate.weight",
                          rng.standard_normal((inter, hidden), dtype=np.float32) * scale)
        writer.add_tensor(f"{p}.ffn_up.weight",
                          rng.standard_normal((inter, hidden), dtype=np.float32) * scale)
        writer.add_tensor(f"{p}.ffn_down.weight",
                          rng.standard_normal((hidden, inter), dtype=np.float32) * scale)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return path


def test_set_q4k_weight_to_zero_is_exact(q4k_model_path: Path) -> None:
    """The phase-8 first test: a SET 0.0 override on a Q4_K weight reads back
    as exactly 0.0 — not the nearest representable Q4_K value — and the
    GGUF block bytes are never modified."""
    gguf = GGUFFile(q4k_model_path)
    try:
        tensor = "blk.0.attn_q.weight"
        raw_before = bytes(gguf.read_tensor_bytes(tensor))
        pristine = gguf.tensor(tensor).dequantize((slice(0, 1),))

        table = PatchTable()
        table.put(EditRecord(
            tensor=tensor, index=(0, 5), op=EditOp.SET, value=0.0,
            scope=EditScope.WEIGHT, lifetime=Lifetime.SESSION,
            label="zero one Q4_K weight", created_at=P0))
        stepper = ExecutionStepper(gguf, CharTokenizer(VOCAB), patch_table=table)

        row = stepper.read(tensor, (slice(0, 1),))
        assert row[0, 5] == 0.0                      # exactly zero
        assert pristine[0, 5] != 0.0 or row[0, 6] != pristine[0, 6]
        np.testing.assert_array_equal(row[0, :5], pristine[0, :5])
        np.testing.assert_array_equal(row[0, 6:], pristine[0, 6:])
        assert bytes(gguf.read_tensor_bytes(tensor)) == raw_before
    finally:
        gguf.close()


def test_weight_edit_flows_into_matmul(q4k_model_path: Path) -> None:
    """The override must reach the consuming multiply-accumulate."""
    gguf = GGUFFile(q4k_model_path)
    try:
        table = PatchTable()
        table.put(EditRecord(
            tensor="blk.0.attn_q.weight", index=(0, 5), op=EditOp.SET,
            value=0.0, scope=EditScope.WEIGHT, lifetime=Lifetime.SESSION,
            label="", created_at=P0))
        stepper = ExecutionStepper(gguf, CharTokenizer(VOCAB), patch_table=table)
        events = list(stepper.run("a"))
        h = next(ev for ev in events
                 if ev.point.op == OpType.LAYERNORM and ev.point.layer == 0).values
        pristine = gguf.tensor("blk.0.attn_q.weight").dequantize((slice(0, 1),))
        q = next(ev for ev in events
                 if ev.point.op == OpType.ATTN_QKV_PROJ and ev.point.layer == 0)
        expected = pristine[0].copy()
        expected[5] = 0.0
        np.testing.assert_allclose(q.values[0], expected @ h, rtol=1e-5, atol=1e-6)
    finally:
        gguf.close()


def test_edit_expires_after_step_and_token(llama_model_path: Path) -> None:
    gguf = GGUFFile(llama_model_path)
    try:
        table = PatchTable()
        table.put(_rec(tensor="blk.0.attn_norm.weight", index=(0,),
                       op=EditOp.SET, value=0.0, lifetime=Lifetime.STEP, point=P0))
        stepper = ExecutionStepper(gguf, CharTokenizer(VOCAB), patch_table=table)
        events = stepper.run("ab")
        ev = next(events)                          # EMBED_LOOKUP: still active
        assert len(table) == 1
        ev = next(events)                          # LAYERNORM reads the zeroed weight
        assert ev.values[0] == 0.0                 # only channel 0 is zeroed
        assert np.count_nonzero(ev.values[1:]) > 0
        assert len(table) == 1                     # still alive through its op
        next(events)                               # ATTN_QKV: resume drops it
        assert len(table) == 0                     # expired after its operation

        # TOKEN scope: survives the rest of the token, dies at token advance.
        table.put(_rec(tensor="blk.0.attn_norm.weight", index=(0,),
                       op=EditOp.SET, value=0.0, lifetime=Lifetime.TOKEN,
                       point=ExecPoint(0, OpType.LAYERNORM, 0)))
        for ev in events:                          # remainder of token 0 + token 1
            if ev.point.op == OpType.EMBED_LOOKUP and ev.point.token_pos == 1:
                next(events)                       # resume runs the token-1 expiry
                assert len(table) == 0
                break
        else:
            pytest.fail("token 1 never started")
    finally:
        gguf.close()


def test_freeze_pins_residual_channel(llama_model_path: Path) -> None:
    gguf = GGUFFile(llama_model_path)
    try:
        table = PatchTable()
        table.put(_rec(tensor="residual", index=(3,), op=EditOp.FREEZE,
                       value=5.0, scope=EditScope.ACTIVATION,
                       lifetime=Lifetime.SESSION))
        stepper = ExecutionStepper(gguf, CharTokenizer(VOCAB), patch_table=table)
        residual_events = [ev for ev in stepper.run("ab")
                           if ev.point.op == OpType.RESIDUAL_ADD]
        assert residual_events
        for ev in residual_events:
            assert ev.values[3] == 5.0
    finally:
        gguf.close()


def test_replacing_slice_edit_does_not_compound() -> None:
    table = PatchTable()
    table.put(_rec(index=(slice(None),), op=EditOp.SCALE, value=2.0))
    table.put(_rec(index=(slice(None),), op=EditOp.SCALE, value=3.0))
    assert len(table) == 1  # the old record is gone from the apply order too

    values = np.full((4,), 5.0, dtype=np.float32)
    out = table.apply("t.weight", values.copy(), (slice(0, 4),))
    np.testing.assert_array_equal(out, np.full(4, 15.0))  # 5*3, not 5*2*3

    # the write path (ablation/rule records) must not compound either
    table2 = PatchTable()
    table2.put(_rec(tensor="residual", index=(slice(None),), op=EditOp.ADD,
                    value=1.0, scope=EditScope.ACTIVATION,
                    lifetime=Lifetime.TOKEN))
    table2.put(_rec(tensor="residual", index=(slice(None),), op=EditOp.ADD,
                    value=2.0, scope=EditScope.ACTIVATION,
                    lifetime=Lifetime.TOKEN))
    out2 = table2.apply_write("residual", values.copy())
    np.testing.assert_array_equal(out2, np.full(4, 7.0))  # 5+2, not 5+1+2
