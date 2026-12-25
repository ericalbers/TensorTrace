"""Activation patching and steering, checked against the stepper."""

from __future__ import annotations

import numpy as np
import pytest

from tensortrace.analysis.patching import patch_activity
from tensortrace.analysis.steering import steer, steering_edit, usual_layer
from tensortrace.analysis.surgeon import study
from tensortrace.edits import EditLedger, EditOp, EditRecord, EditScope, Lifetime, PatchTable
from tensortrace.exec import (
    CharTokenizer, ExecPoint, ExecutionStepper, OpType, Recording, Stopped,
)
from tensortrace.gguf import GGUFFile

VOCAB = 64
SOURCE, TARGET = "abxcd", "abycd"       # they part at token 2
START = ExecPoint(-1, OpType.EMBED_LOOKUP, 0)


@pytest.fixture(params=["llama_model_path", "qwen3_style_model_path"])
def gguf(request):
    with GGUFFile(request.getfixturevalue(request.param)) as opened:
        yield opened


def _scores(gguf, prompt, edits=()):
    """The stepper's last scores, with ``edits`` as {token: [(stream, index, value)]}."""
    table = PatchTable()
    stepper = ExecutionStepper(gguf, CharTokenizer(VOCAB), patch_table=table)
    edits, done = dict(edits), None
    for number in edits.get(0, []):
        table.put(number)
    for ev in stepper.run(prompt):
        if ev.point.op == OpType.LOGITS:
            done = ev.values
            for record in edits.get(ev.point.token_pos, []):
                table.remove(record.tensor, record.index)
            for record in edits.get(ev.point.token_pos + 1, []):
                table.put(record)
    return done


def _set(stream, index, values):
    return EditRecord(stream, index, EditOp.SET, tuple(float(v) for v in values),
                      EditScope.ACTIVATION, Lifetime.SESSION, "copy", START)


def _answers(gguf):
    """Two tokens that the prompts weigh differently."""
    a, b = (_scores(gguf, p) for p in (SOURCE, TARGET))
    return int(np.argmax(a - b)), int(np.argmin(a - b)), a, b


def test_effects_match_copying_by_hand_in_the_stepper(gguf) -> None:
    wanted, other, a, b = _answers(gguf)
    found = patch_activity(gguf, CharTokenizer(VOCAB), SOURCE, TARGET, wanted, other, count=500)
    assert found.pairs == [(2, 2), (3, 3), (4, 4)] and not found.unpaired
    run = Recording.of_run(ExecutionStepper(gguf, CharTokenizer(VOCAB)), SOURCE)
    theirs = {t: run.passes(t) for t in (2, 3, 4)}

    def effect(scores):
        start, goal = b[wanted] - b[other], a[wanted] - a[other]
        return (scores[wanted] - scores[other] - start) / (goal - start)

    layers, heads = found.heads.shape
    whole = slice(0, theirs[2][0].after.size)
    for layer in range(layers):
        # one token's stream
        scores = _scores(gguf, TARGET, {3: [
            _set(f"act.blk.{layer}.residual", (whole,), theirs[3][layer].after)]})
        assert found.stream[layer + 1, 1] == pytest.approx(effect(scores), abs=2e-3)
        # one head, and all neurons, at every token that differs
        head = layer % heads
        dim = theirs[2][layer].mixed.shape[1]
        scores = _scores(gguf, TARGET, {t: [
            _set(f"act.blk.{layer}.head", (head, slice(0, dim)), theirs[t][layer].mixed[head])]
            for t in theirs})
        assert found.heads[layer, head] == pytest.approx(effect(scores), abs=2e-3)
        count = theirs[2][layer].neurons.size
        scores = _scores(gguf, TARGET, {t: [
            _set(f"act.blk.{layer}.ffn", (slice(0, count),), theirs[t][layer].neurons)]
            for t in theirs})
        assert found.mlps[layer] == pytest.approx(effect(scores), abs=2e-3)
    neuron = next(p for p in found.parts if p.kind == "ffn")
    scores = _scores(gguf, TARGET, {t: [
        _set(f"act.blk.{neuron.layer}.ffn", (slice(neuron.index, neuron.index + 1),),
             [theirs[t][neuron.layer].neurons[neuron.index]])] for t in theirs})
    assert neuron.effect == pytest.approx(effect(scores), abs=2e-3)
    odds = np.exp(scores.astype(float) - scores.max())
    assert neuron.chance == pytest.approx(odds[wanted] / odds.sum(), abs=1e-3)


def test_copying_everything_gives_the_other_answer(gguf) -> None:
    wanted, other, a, b = _answers(gguf)
    found = patch_activity(gguf, CharTokenizer(VOCAB), SOURCE, TARGET, wanted, other)
    assert found.stream[-1, -1] == pytest.approx(1.0, abs=1e-3)     # the last state decides
    np.testing.assert_allclose(found.stream[-1, :-1], 0.0, atol=1e-3)
    assert found.stream[0, 0] == pytest.approx(1.0, abs=1e-3)       # the only word that differs
    np.testing.assert_allclose(found.stream[0, 1:], 0.0, atol=1e-3)
    strengths = [abs(p.effect) for p in found.parts]
    assert strengths == sorted(strengths, reverse=True) and len(found.parts) == 20


def test_what_patching_cannot_compare(llama_model_path) -> None:
    with GGUFFile(llama_model_path) as gguf:
        tokenizer = CharTokenizer(VOCAB)
        with pytest.raises(ValueError, match="both prompts lead to"):
            patch_activity(gguf, tokenizer, "abc", "abc")
        with pytest.raises(ValueError, match="no matching last word"):
            patch_activity(gguf, tokenizer, "abcd", "ab", 1, 2) if _favors(
                gguf, "abcd", "ab", 1, 2) else patch_activity(gguf, tokenizer, "abcd", "ab", 2, 1)
        wanted, other, _, _ = _answers(gguf)
        with pytest.raises(ValueError, match="does not favor"):
            patch_activity(gguf, tokenizer, SOURCE, TARGET, other, wanted)
        with pytest.raises(Stopped):
            patch_activity(gguf, tokenizer, SOURCE, TARGET, wanted, other, stop=lambda: True)
        uneven = patch_activity(gguf, tokenizer, "axcd", "ayzcd", *_pick(gguf, "axcd", "ayzcd"))
        assert uneven.pairs[-1] == (3, 4) and uneven.unpaired == 1


def _pick(gguf, one, two):
    gap = _scores(gguf, one) - _scores(gguf, two)
    return int(np.argmax(gap)), int(np.argmin(gap))


def _favors(gguf, one, two, wanted, other):
    gap = _scores(gguf, one) - _scores(gguf, two)
    return gap[wanted] > gap[other]


def test_steering_matches_the_stepper(gguf) -> None:
    tokenizer = CharTokenizer(VOCAB)
    found = study(gguf, tokenizer, ["abc", "dea", "bca"], ["xyz", "zyw", "wxx"])
    layer = usual_layer(found.n_layers)
    vector = found.gap(layer)
    runs = steer(gguf, tokenizer, ["abc", "xa"], layer, vector, [0, 3, -3], 5)
    assert [r.strength for r in runs] == [0, 3, -3]
    np.testing.assert_allclose(runs[0].shifts, 0, atol=1e-6)
    assert runs[1].shifts.min() > 0 and runs[2].shifts.min() > 0
    for run in runs:
        table = PatchTable()
        if run.strength:
            table.put(steering_edit(layer, vector, run.strength))
        for prompt, text in zip(["abc", "xa"], run.texts):
            by_steps = Recording.of_run(ExecutionStepper(gguf, tokenizer, patch_table=table),
                                        prompt, 5)
            ids = [i for i, _ in by_steps.tokens[by_steps.n_prompt:]]
            assert tokenizer.decode(ids) == text
    with pytest.raises(ValueError, match="use 0-"):
        steer(gguf, tokenizer, ["abc"], 99, vector, [1.0])


def test_withdrawing_an_edit_leaves_the_others(llama_model_path) -> None:
    ledger = EditLedger(PatchTable())
    vector = np.ones(16)
    one = EditRecord("act.blk.0.residual", (3,), EditOp.ZERO, 0.0, EditScope.ACTIVATION,
                     Lifetime.SESSION, "one", START)
    push = steering_edit(0, vector, 1.0)
    late = EditRecord("act.blk.0.residual", (5,), EditOp.ZERO, 0.0, EditScope.ACTIVATION,
                      Lifetime.SESSION, "late", START)
    for record in (one, push, late):
        ledger.commit(record)
    ledger.withdraw(push)
    assert ledger.active() == [one, late]
    out = ledger.table.apply_write("act.blk.0.residual", np.full(16, 2.0, np.float32), layer=0)
    assert out[3] == out[5] == 0 and out[0] == 2
    ledger.withdraw(push)       # a second time changes nothing
    assert ledger.active() == [one, late]
