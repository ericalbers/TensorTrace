"""What layers, heads and neurons do: the measurements behind the tab."""

from __future__ import annotations

import numpy as np
import pytest

from tensortrace.analysis import survey
from tensortrace.analysis.roles import LOOKS, Roles, _apart, _likeness_to_groups, _told
from tensortrace.exec import BatchRunner, CharTokenizer, ExecutionStepper, OpType
from tensortrace.gguf import GGUFFile


def test_apart_is_the_chance_of_ranking_higher() -> None:
    rng = np.random.default_rng(0)
    values = rng.normal(size=(20, 3)).astype(np.float32)
    member = np.zeros((20, 2), dtype=bool)
    member[:6, 0] = member[4:15, 1] = True
    found = _apart(values, member)
    for column in range(3):
        for group in range(2):
            inside, outside = (values[m, column] for m in (member[:, group], ~member[:, group]))
            assert found[column, group] == pytest.approx(
                (inside[:, None] > outside).mean(), abs=1e-6)


def test_groups_are_told_from_the_other_words_only() -> None:
    rng = np.random.default_rng(0)
    labels = np.repeat(np.arange(4), 10)
    centers = rng.normal(size=(4, 32)).astype(np.float32)
    noise = rng.normal(size=(40, 32)).astype(np.float32)
    assert _told(centers[labels] + 0.3 * noise, labels, 4) == 1.0
    # with no groups at all, a word must not recognize itself in its own average
    assert _told(noise, labels, 4) < 0.5
    x = noise - noise.mean(axis=0)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    others = [i for i in range(10) if i != 3]
    assert _likeness_to_groups(noise, labels, 4)[3, 0] == pytest.approx(
        float((x[others] @ x[3]).mean()), abs=1e-5)


def test_attention_and_streams_are_the_steppers(llama_model_path) -> None:
    with GGUFFile(llama_model_path) as gguf:
        tokenizer = CharTokenizer(64)
        seen = {}
        BatchRunner(gguf, tokenizer).begin(
            [tokenizer.encode("ab"), tokenizer.encode("abcd")], scores=False,
            on_pass=lambda layer, attention, stream: seen.update({layer: (attention, stream)}))
        stepper = ExecutionStepper(gguf, tokenizer)
        weights, last = {}, {}
        for ev in stepper.run("abcd"):
            if ev.point.op == OpType.ATTN_SOFTMAX:
                weights[ev.point.layer] = np.asarray(ev.attention_weights)
            if ev.point.op == OpType.RESIDUAL_ADD:
                last[ev.point.layer] = ev.values
        for layer, (attention, stream) in seen.items():
            assert [a.shape[1:] for a in attention] == [(2, 2), (4, 4)] and len(stream) == 6
            np.testing.assert_allclose(attention[1][:, 3], weights[layer], atol=1e-5)
            np.testing.assert_allclose(stream[-1], last[layer], atol=1e-4)


def test_survey_of_a_random_model(llama_model_path) -> None:
    with GGUFFile(llama_model_path) as gguf:
        found = survey(gguf, CharTokenizer(64))
        model = ExecutionStepper(gguf, CharTokenizer(64)).model
    assert found.looks.shape == (model.n_layers, model.n_heads, len(LOOKS))
    assert found.tells.shape == (model.n_layers, model.n_heads, 12)
    for line in (found.spelling, found.meaning, found.settled):
        assert len(line) == model.n_layers + 1 and np.all((line >= 0) & (line <= 1))
    assert found.settled[-1] == 1.0
    assert found.counts().sum() == len(found.neurons)


def _roles(shares: list[float]) -> Roles:
    none = np.zeros(2)
    return Roles(["animals"], ["s"], none, none, none, (0.1, 0.1),
                 np.array([[shares]]), np.array([[[0.7]]]), 0.8, [])


def test_what_a_head_is_called() -> None:
    #      previous, first, itself, same, followed
    assert _roles([0.1, 0.9, 0.0, 0.0, 0.8]).main_look(0, 0) == "followed"  # idle on text
    assert _roles([0.0, 0.0, 0.9, 0.9, 0.0]).main_look(0, 0) == "itself"    # not "same"
    assert _roles([0.0, 0.2, 0.1, 0.9, 0.1]).main_look(0, 0) == "same"
    assert _roles([0.2, 0.2, 0.2, 0.1, 0.1]).main_look(0, 0) == ""
    assert _roles([0.0] * 5).main_group(0, 0) == ""                 # below the bar


def test_mixture_of_experts(llama_moe_model_path) -> None:
    with GGUFFile(llama_moe_model_path) as gguf:
        found = survey(gguf, CharTokenizer(64))
        model = ExecutionStepper(gguf, CharTokenizer(64)).model
    assert found.activity.shape[2] == model.layers[0].width == model.intermediate_dim
    ran = [np.any(found.activity[:, 0, b.span], axis=1) for b in model.layers[0].blocks]
    assert (np.sum(ran, axis=0) == model.n_experts_used).all()
