"""Phase 10 tests: edit scripts, sidecar patches, intervention logs,
safety checks (NaN/divergence), and bake-into-block."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tensortrace.analysis import InterventionLog
from tensortrace.edits import (
    EditLedger,
    EditOp,
    EditRecord,
    EditScope,
    Lifetime,
    PatchTable,
    decode_patch_block,
    export_patch,
    load_patch,
    load_script,
    save_script,
)
from tensortrace.exec import CharTokenizer, ExecutionStepper
from tensortrace.exec.events import ExecPoint, OpType
from tensortrace.gguf import GGUFFile
from tensortrace.util.finite import (
    NonFiniteValuesError,
    find_nonfinite,
    residual_norm,
)

VOCAB = 64
P0 = ExecPoint(2, OpType.FFN_GATE, 1)


def _record(**overrides) -> EditRecord:
    kwargs = dict(
        tensor="blk.1.ffn_gate.weight",
        index=(slice(0, 4), 7),
        op=EditOp.SCALE,
        value=0.25,
        scope=EditScope.WEIGHT,
        lifetime=Lifetime.SESSION,
        label="tamp gate row",
        created_at=P0,
        original_value=None,
        original_block=b"\x00\x01\x02\x03",
    )
    kwargs.update(overrides)
    return EditRecord(**kwargs)


# ------------------------------------------------------------------ scripts


def test_script_json_round_trip(tmp_path: Path) -> None:
    record = _record()
    path = tmp_path / "session.json"
    save_script(path, [record])
    loaded = load_script(path)
    assert len(loaded) == 1
    other = loaded[0]
    assert other.tensor == record.tensor
    assert other.index == record.index          # slices survive
    assert other.op is record.op
    assert other.value == record.value
    assert other.scope is record.scope
    assert other.lifetime is record.lifetime
    assert other.created_at == record.created_at
    assert other.original_block == record.original_block  # base64 round-trip


def test_script_yaml_round_trip(tmp_path: Path) -> None:
    pytest.importorskip("yaml")
    path = tmp_path / "session.yaml"
    save_script(path, [_record(), _record(index=(3,), op=EditOp.ZERO)])
    loaded = load_script(path)
    assert len(loaded) == 2
    assert loaded[1].op is EditOp.ZERO


# ------------------------------------------------------------------ sidecar


def test_sidecar_patch_export(llama_model_path: Path, tmp_path: Path) -> None:
    gguf = GGUFFile(llama_model_path)
    try:
        records = [
            _record(tensor="blk.0.attn_q.weight"),
            _record(tensor="blk.0.attn_q.weight", index=(1, 2), op=EditOp.SET,
                    value=0.0, lifetime=Lifetime.TOKEN),  # not session-scoped
            _record(tensor="blk.0.attn_norm.weight", index=(0,),
                    scope=EditScope.ACTIVATION),          # not a weight edit
        ]
        out = tmp_path / "patch.json"
        patch = export_patch(records, gguf, out)
        assert len(patch["edits"]) == 1                   # only WEIGHT+SESSION
        entry = patch["edits"][0]
        assert entry["tensor"] == "blk.0.attn_q.weight"
        assert entry["quantization"]["type"] == "F32"
        assert entry["op"] == "SCALE"
        loaded = load_patch(out)
        assert loaded["format"] == "tensortrace-sidecar-patch"
        assert decode_patch_block(loaded["edits"][0]) == b"\x00\x01\x02\x03"
    finally:
        gguf.close()


# ------------------------------------------------------------------ log


def test_intervention_log_round_trip(tmp_path: Path) -> None:
    log = InterventionLog()
    log.record_breakpoint(P0, label="gate")
    log.record_edit(_record(), source="manual")
    log.record_rule_fire(_record(tensor="residual", index=(slice(None),),
                                 scope=EditScope.ACTIVATION,
                                 lifetime=Lifetime.TOKEN))
    log.record_replay("ablated", checkpoint_kv=3, max_new_tokens=2)
    log.record_diff("1 flip", flips=1, tokens=2)
    path = tmp_path / "log.json"
    log.write(path)
    loaded = InterventionLog.load(path)
    assert len(loaded) == len(log)
    assert {e["type"] for e in loaded.entries} == {
        "breakpoint", "edit", "replay", "diff"}
    ndjson_path = tmp_path / "log.jsonl"
    log.write(ndjson_path, ndjson=True)
    assert len(InterventionLog.load(ndjson_path)) == len(log)


# ------------------------------------------------------------------ safety


def test_find_nonfinite_and_halt(llama_model_path: Path) -> None:
    assert find_nonfinite(np.array([1.0, np.nan, 3.0, np.inf])).tolist() == [1, 3]
    assert find_nonfinite(np.array([1, 2, 3])).size == 0

    gguf = GGUFFile(llama_model_path)
    try:
        table = PatchTable()
        table.put(EditRecord(
            tensor="residual", index=(0,), op=EditOp.SET, value=float("nan"),
            scope=EditScope.ACTIVATION, lifetime=Lifetime.SESSION,
            label="poison", created_at=P0))
        stepper = ExecutionStepper(gguf, CharTokenizer(VOCAB), patch_table=table)
        with pytest.raises(NonFiniteValuesError) as exc_info:
            list(stepper.run("a"))
        assert exc_info.value.tensor == "blk.0.attn_output.weight"  # the event's tensor
        assert exc_info.value.point.op == OpType.RESIDUAL_ADD
        assert 0 in exc_info.value.bad_indices
    finally:
        gguf.close()


def test_divergence_tracking(llama_model_path: Path) -> None:
    gguf = GGUFFile(llama_model_path)
    try:
        stepper = ExecutionStepper(gguf, CharTokenizer(VOCAB),
                                   divergence_threshold=1e-6)
        list(stepper.run("a"))
        assert stepper.diverged_layers
        assert stepper.divergence_events
        assert all(e.norm > 1e-6 for e in stepper.divergence_events)

        quiet = ExecutionStepper(gguf, CharTokenizer(VOCAB),
                                 divergence_threshold=None)
        list(quiet.run("a"))
        assert not quiet.diverged_layers
        assert residual_norm(np.array([3.0, 4.0])) == 5.0
    finally:
        gguf.close()


# ------------------------------------------------------------------ bake


@pytest.fixture(scope="session")
def q4_0_model_path(tmp_path_factory) -> Path:
    """A steppable 2-layer llama with blk.0.attn_q.weight stored as Q4_0."""
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from conftest import _quantized_tensor  # noqa: E402

    from gguf import GGUFWriter
    from gguf.constants import GGMLQuantizationType as Q

    path = tmp_path_factory.mktemp("bake") / "q40.gguf"
    rng = np.random.default_rng(11)
    writer = GGUFWriter(path, arch="llama")
    writer.add_name("q40-bake-test")
    writer.add_context_length(64)
    writer.add_embedding_length(32)
    writer.add_block_count(2)
    writer.add_feed_forward_length(48)
    writer.add_head_count(4)
    writer.add_head_count_kv(2)
    writer.add_rope_dimension_count(8)
    writer.add_rope_freq_base(10000.0)
    writer.add_layer_norm_rms_eps(1e-5)
    writer.add_vocab_size(VOCAB)
    writer.add_file_type(1)
    writer.add_tensor("token_embd.weight",
                      rng.standard_normal((VOCAB, 32), dtype=np.float32) * 0.1)
    writer.add_tensor("output_norm.weight", np.ones(32, dtype=np.float32))
    for i in range(2):
        p = f"blk.{i}"
        writer.add_tensor(f"{p}.attn_norm.weight", np.ones(32, dtype=np.float32))
        if i == 0:
            q_bytes, q_shape = _quantized_tensor(rng, (32, 32), Q.Q4_0)
            writer.add_tensor(f"{p}.attn_q.weight", q_bytes, raw_shape=q_shape,
                              raw_dtype=Q.Q4_0)
        else:
            writer.add_tensor(f"{p}.attn_q.weight",
                              rng.standard_normal((32, 32), dtype=np.float32) * 0.1)
        writer.add_tensor(f"{p}.attn_k.weight",
                          rng.standard_normal((16, 32), dtype=np.float32) * 0.1)
        writer.add_tensor(f"{p}.attn_v.weight",
                          rng.standard_normal((16, 32), dtype=np.float32) * 0.1)
        writer.add_tensor(f"{p}.attn_output.weight",
                          rng.standard_normal((32, 32), dtype=np.float32) * 0.1)
        writer.add_tensor(f"{p}.ffn_norm.weight", np.ones(32, dtype=np.float32))
        writer.add_tensor(f"{p}.ffn_gate.weight",
                          rng.standard_normal((48, 32), dtype=np.float32) * 0.1)
        writer.add_tensor(f"{p}.ffn_up.weight",
                          rng.standard_normal((48, 32), dtype=np.float32) * 0.1)
        writer.add_tensor(f"{p}.ffn_down.weight",
                          rng.standard_normal((32, 48), dtype=np.float32) * 0.1)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return path


def test_bake_q4_0_into_block(q4_0_model_path: Path) -> None:
    gguf = GGUFFile(q4_0_model_path)
    try:
        tensor = "blk.0.attn_q.weight"          # Q4_0, shape (32, 32)
        info = gguf.tensor_infos[tensor]
        assert info.qtype.name == "Q4_0"
        raw_before = bytes(gguf.read_tensor_bytes(tensor))
        pristine = gguf.tensor(tensor).dequantize((slice(0, 1),))

        record = EditRecord(
            tensor=tensor, index=(0, 5), op=EditOp.SET, value=10.0,
            scope=EditScope.WEIGHT, lifetime=Lifetime.SESSION,
            label="baked weight", created_at=P0)
        table = PatchTable()
        ledger = EditLedger(table)
        ledger.commit(record)
        result = table.put_baked(gguf, record)
        assert result.supported and result.lossy
        assert result.block == 0 and result.qtype == "Q4_0"

        stepper = ExecutionStepper(gguf, CharTokenizer(VOCAB), patch_table=table)
        row = stepper.read(tensor, (slice(0, 1),))
        # the element lands near 10.0 (quantized, not exact — lossy by design)
        assert 8.0 < row[0, 5] <= 10.5
        # a value beyond the block max rescales the block, so the neighbors
        # are re-quantized and differ from the pristine dequantization
        assert not np.array_equal(row[0, :5], pristine[0, :5])
        # the file was never modified
        assert bytes(gguf.read_tensor_bytes(tensor)) == raw_before

        # undo restores the pristine block exactly (baked bytes dropped)
        ledger.undo()
        restored = stepper.read(tensor, (slice(0, 1),))
        np.testing.assert_array_equal(restored, pristine)
    finally:
        gguf.close()
