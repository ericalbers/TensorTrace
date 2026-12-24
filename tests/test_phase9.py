"""Phase 9 tests: checkpoints, replay, branching, chains, rules, probe,
and the abliteration workflow end to end."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tensortrace.analysis import ProbeReport, ablation_rule, collect_residuals
from tensortrace.edits import (
    Chain,
    ChainLink,
    EditOp,
    EditRecord,
    EditScope,
    Lifetime,
    PatchTable,
    RuleEngine,
    TampRule,
    apply_chain,
)
from tensortrace.exec import Branch, CharTokenizer, ExecutionStepper, run_branch
from tensortrace.exec.events import ExecPoint, OpType
from tensortrace.gguf import GGUFFile
from tensortrace.scene import RowKind, SceneGraph, compute_diff

VOCAB = 64
P0 = ExecPoint(-1, OpType.EMBED_LOOKUP, 0)


def _run_prompt(path: Path, prompt: str, patch_table=None, rule_engine=None):
    gguf = GGUFFile(path)
    stepper = ExecutionStepper(gguf, CharTokenizer(VOCAB), patch_table=patch_table,
                               rule_engine=rule_engine)
    return gguf, list(stepper.run(prompt))


def _logits_tokens(events) -> list[int]:
    return [int(np.argmax(ev.values))
            for ev in events if ev.point.op == OpType.LOGITS]


# ------------------------------------------------------------------ checkpoints


def test_checkpoint_replay_is_deterministic(llama_model_path: Path) -> None:
    gguf, events = _run_prompt(llama_model_path, "ab")
    try:
        stepper = ExecutionStepper(gguf, CharTokenizer(VOCAB))
        list(stepper.run("ab"))
        logits_ev = [ev for ev in events if ev.point.op == OpType.LOGITS][-1]
        cp = stepper.snapshot(created_at=logits_ev.point, note="post-prompt")
        assert cp.kv_len == 2

        clean_tokens = [int(np.argmax(ev.values))
                        for ev in stepper.resume(3) if ev.point.op == OpType.LOGITS]
        stepper.restore(cp)
        again_tokens = [int(np.argmax(ev.values))
                        for ev in stepper.resume(3) if ev.point.op == OpType.LOGITS]
        assert clean_tokens == again_tokens
        assert stepper.kv_length == 2 + len(clean_tokens)
    finally:
        gguf.close()


def test_replay_with_edits_differs_and_diff_reports_it(llama_model_path: Path) -> None:
    gguf = GGUFFile(llama_model_path)
    try:
        model = ExecutionStepper(gguf, CharTokenizer(VOCAB)).model
        fresh = ExecutionStepper(gguf, CharTokenizer(VOCAB))
        events = list(fresh.run("ab"))
        cp = fresh.snapshot(created_at=events[-1].point)

        clean = Branch("clean", cp)
        clean_events = run_branch(gguf, CharTokenizer(VOCAB), clean, max_new_tokens=3)

        edited_table = PatchTable()
        edited_table.put(EditRecord(
            tensor="residual", index=(0,), op=EditOp.SET, value=100.0,
            scope=EditScope.ACTIVATION, lifetime=Lifetime.SESSION,
            label="pin channel 0", created_at=P0))
        edited = Branch("edited", cp, patch_table=edited_table)
        edited_events = run_branch(gguf, CharTokenizer(VOCAB), edited, max_new_tokens=3)

        clean_tokens = _logits_tokens(clean_events)
        edited_tokens = _logits_tokens(edited_events)
        assert len(clean_tokens) == len(edited_tokens) == 3

        diff = compute_diff(clean_events, edited_events, model)
        assert len(diff.token_diffs) == 3
        assert any(v.any() for v in diff.residual_diffs.values())
        assert "flip" in diff.summarize().lower() or diff.token_diffs[0].l1 > 0

        # the residual channel that was pinned shows up as the top diff
        layer0 = diff.residual_diffs[0]
        assert int(np.argmax(layer0)) == 0
    finally:
        gguf.close()


# ------------------------------------------------------------------ chains + rules


def test_chain_apply_dispatches_lifetimes_by_scope() -> None:
    chain = Chain("tamp", links=[
        ChainLink("blk.0.attn_q.weight", (3, 4), EditOp.ZERO, 0.0,
                  scope=EditScope.WEIGHT),
        ChainLink("residual", (7,), EditOp.SET, 1.0,
                  scope=EditScope.ACTIVATION),
    ])
    records = apply_chain(chain, P0)
    assert records[0].lifetime == Lifetime.SESSION
    assert records[1].lifetime == Lifetime.TOKEN
    assert all(r.label.startswith("tamp:") for r in records)


def test_rule_engine_adds_side_effect_edits(llama_model_path: Path) -> None:
    gguf = GGUFFile(llama_model_path)
    try:
        table = PatchTable()
        engine = RuleEngine([TampRule(
            condition='point.op.name == "EMBED_LOOKUP"',
            tensor="residual", index=(0,), op=EditOp.SET, value=7.0,
            lifetime=Lifetime.TOKEN, scope=EditScope.ACTIVATION,
            label="rule pin", max_fires=1)])
        _, events = _run_prompt(llama_model_path, "a", patch_table=table,
                                rule_engine=engine)
        residual_events = [ev for ev in events
                           if ev.point.op == OpType.RESIDUAL_ADD]
        assert residual_events
        assert all(ev.values[0] == 7.0 for ev in residual_events)
    finally:
        gguf.close()


# ------------------------------------------------------------------ probe + ablation


def test_probe_finds_planted_direction(llama_model_path: Path) -> None:
    gguf = GGUFFile(llama_model_path)
    try:
        plant = PatchTable()
        plant.put(EditRecord(
            tensor="residual", index=(3,), op=EditOp.ADD, value=5.0,
            scope=EditScope.ACTIVATION, lifetime=Lifetime.TOKEN,
            label="plant", created_at=P0))
        positive = collect_residuals(gguf, CharTokenizer(VOCAB), ["a"], patch_table=plant)
        negative = collect_residuals(gguf, CharTokenizer(VOCAB), ["b"])
        report = ProbeReport.difference_in_means(positive, negative)
        assert report.directions
        top = report.top_channels(0, 3)
        assert top and top[0][0] == 3
    finally:
        gguf.close()


def test_ablation_rule_removes_direction_end_to_end(llama_model_path: Path) -> None:
    gguf = GGUFFile(llama_model_path)
    try:
        table = PatchTable()
        direction = np.zeros(32, dtype=np.float32)
        direction[3] = 1.0
        engine = RuleEngine([ablation_rule({layer: direction for layer in range(2)})])
        _, events = _run_prompt(llama_model_path, "ab", patch_table=table,
                                rule_engine=engine)
        residual_events = [ev for ev in events
                           if ev.point.op == OpType.RESIDUAL_ADD]
        assert residual_events
        # the ablation applies from the first record fire onward: the final
        # residual write of each token must have the direction removed
        last_per_token: dict[int, list] = {}
        for ev in residual_events:
            last_per_token[ev.point.token_pos] = ev
        for ev in last_per_token.values():
            assert abs(ev.values[3]) < 1e-4
        # and the ablation records are in the patch table (replaced per layer)
        assert len(table) >= 1
    finally:
        gguf.close()


def test_diff_heat_overlay_recolors_residual_rows(llama_model_path: Path) -> None:
    gguf = GGUFFile(llama_model_path)
    try:
        graph = SceneGraph(ExecutionStepper(gguf, CharTokenizer(VOCAB)).model,
                           max_tokens=16)
        graph.set_diff({0: np.array([0.0, 0.0, 1.0, 0.5] + [0.0] * 28,
                                     dtype=np.float32)})
        assert graph.diff_mode
        row = graph.rows[(RowKind.RESIDUAL, 0)]
        colors = graph.glyph_colors(row).reshape(-1, graph.template_size, 4)
        assert tuple(colors[0, 0, :3]) != tuple(colors[2, 0, :3])  # heat varies
        graph.clear_diff()
        assert not graph.diff_mode
    finally:
        gguf.close()


# ------------------------------------------------------------------ CLI smoke


def test_probe_cli_smoke(llama_model_path: Path) -> None:
    from tensortrace.cli import main

    code = main(["probe", str(llama_model_path), "--pos", "a", "--neg", "b",
                 "--tokenizer", "char", "--layers", "0", "--top", "3"])
    assert code == 0


def test_probe_keeps_final_residual_per_token(llama_model_path: Path) -> None:
    gguf = GGUFFile(llama_model_path)
    try:
        # reference: the LAST RESIDUAL_ADD per (layer, token)
        stepper = ExecutionStepper(gguf, CharTokenizer(VOCAB))
        last_per_token: dict[int, np.ndarray] = {}
        for ev in stepper.run("ab"):
            if ev.point.op == OpType.RESIDUAL_ADD and ev.point.layer == 0:
                last_per_token[ev.point.token_pos] = \
                    np.asarray(ev.values, dtype=np.float32).reshape(-1)
        reference = np.stack([last_per_token[t] for t in sorted(last_per_token)])

        collected = collect_residuals(gguf, CharTokenizer(VOCAB), ["ab"])
        frames = collected[0][0]
        np.testing.assert_array_equal(frames, reference)
    finally:
        gguf.close()
