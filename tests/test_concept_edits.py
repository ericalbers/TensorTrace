"""Concepts as weight edits: the change must act like switching the concept off."""

from __future__ import annotations

import numpy as np
import pytest

from test_concepts import VOCAB, make_set
from tensortrace.analysis import concept_edits
from tensortrace.analysis.concept_edits import _mix, change_label, fit_change, separating
from tensortrace.analysis.concepts import ConceptSet, Turn, find_triggers, read_concepts, turning
from tensortrace.edits import PatchTable
from tensortrace.edits.recipe import Patch
from tensortrace.exec import BatchRunner, CharTokenizer, ModelDesc
from tensortrace.gguf import GGUFFile

A, B = ["abab", "abba", "baab", "aabb"], ["cdcd", "cddc", "dccd", "ccdd"]


@pytest.fixture(params=["llama_model_path", "qwen3_style_model_path"])
def gguf(request):
    with GGUFFile(request.getfixturevalue(request.param)) as opened:
        yield opened


@pytest.fixture
def setup(gguf, tmp_path):
    concepts = ConceptSet(make_set(tmp_path / "set", ModelDesc.from_gguf(gguf)))
    tokenizer = CharTokenizer(VOCAB)
    return gguf, tokenizer, concepts, find_triggers(gguf, tokenizer, concepts, ["ab", "cd", "ef"])


def test_separating_agrees_with_reading_every_prompt(setup) -> None:
    gguf, tokenizer, concepts, _ = setup
    found = separating(gguf, tokenizer, concepts, A, B, count=500)
    assert found and [abs(s.size) for s in found] == sorted(
        (abs(s.size) for s in found), reverse=True)
    active = [{(x.layer, x.index) for t in range(1, 4) for layer in run.active[t] for x in layer}
              for run in (read_concepts(gguf, tokenizer, concepts, p) for p in A + B)]
    for s in found:
        inside = [(s.layer, s.index) in one for one in active]
        assert s.a == np.mean(inside[:4]) and s.b == np.mean(inside[4:])
        assert abs(s.a - s.b) >= 0.5
    assert separating(gguf, tokenizer, concepts, A, A) == []


def test_the_edit_acts_like_changing_the_concepts(setup, monkeypatch) -> None:
    gguf, tokenizer, concepts, triggers = setup
    monkeypatch.setattr(concept_edits, "_RIDGE", 1e-9)
    monkeypatch.setattr(concept_edits, "_COMMON", 1)
    monkeypatch.setattr(concept_edits, "TEXTS", ())
    # few examples, so that the neurons can follow the concept exactly
    prompts = ["ab", "cd"]
    s = separating(gguf, tokenizer, concepts, A, B)[0]
    turns = [Turn(s.layer, s.index, 0.25)]
    triggers.best[...] = 0
    triggers.words[:] = ["a"]
    monkeypatch.setattr(concept_edits, "SENTENCE", "e")
    runner = BatchRunner(gguf, tokenizer)
    ids = [tokenizer.encode(p) for p in prompts]
    plain = runner.begin(ids)
    runner.mlp = turning(concepts, turns)
    # the first token is no example, so leave it alone here too
    change, firsts = runner.mlp, [0, 2]

    def later(layer, before, after):
        out = change(layer, before, after.copy())
        out[firsts] = after[firsts]
        return out
    runner.mlp = later
    wanted = runner.begin(ids)
    surgery, fits = fit_change(gguf, tokenizer, tokenizer, concepts, triggers, turns, prompts)
    assert len(fits) == 1 and fits[0].examples > 0 and "by 0.25" in surgery.label
    table = PatchTable()
    table.add_surgery(surgery)
    layer = ModelDesc.from_gguf(gguf).layers[s.layer]
    assert surgery.tensors == {layer.ffn_down}
    # at the examples, the added matrix writes just what the concept lost
    neurons, reads = concept_edits._capture(runner_without_hooks(gguf, tokenizer), ids, [s.layer],
                                            np.array([False, True, False, True]))
    added = neurons[s.layer] @ surgery.changes[0].right.T @ surgery.changes[0].left.T
    lost = (concepts.activity(s.layer, reads[s.layer], [s.index]) * -0.75
            @ concepts.writes(s.layer, [s.index]))
    assert np.allclose(added, lost, atol=1e-3) and np.abs(lost).max() > 0.01
    assert np.abs(BatchRunner(gguf, tokenizer, table).begin(ids) - plain).max() > 1e-3
    assert np.abs(wanted - plain).max() > 1e-3


def runner_without_hooks(gguf, tokenizer):
    return BatchRunner(gguf, tokenizer)


def test_a_mix_is_found_and_checked_on_examples_left_out() -> None:
    rng = np.random.default_rng(0)
    neurons = rng.normal(size=(400, 6))
    mix = rng.normal(size=(6, 2))
    wanted = np.maximum(neurons @ mix, 0)
    wanted[:, 1] = rng.random(400)                  # follows no neuron
    found, follows = _mix(neurons, wanted, np.arange(400) // 4)
    assert follows[0] > 0.4 > 0.1 > follows[1]
    assert np.corrcoef(neurons @ found[:, 0], wanted[:, 0])[0, 1] > 0.8
    wanted[4:, 0] = 0                               # hardly ever active
    assert np.isnan(_mix(neurons, wanted, np.arange(400) // 4)[1][0])


def test_what_is_refused_and_how_changes_are_named(setup) -> None:
    gguf, tokenizer, concepts, triggers = setup
    with pytest.raises(ValueError, match="at least one concept"):
        fit_change(gguf, tokenizer, tokenizer, concepts, triggers, [], ["ab"])
    with pytest.raises(ValueError, match="both sets"):
        separating(gguf, tokenizer, concepts, [], ["a"])
    assert change_label([Turn(1, 2, 0)]) == "switch off concept L1.C2"
    many = [Turn(1, n, 2.0) for n in range(5)]
    assert change_label(many) == "multiply concepts L1.C0, L1.C1, L1.C2 and 2 more by 2"


def test_a_patch_file_keeps_the_change(setup, tmp_path) -> None:
    gguf, tokenizer, concepts, triggers = setup
    turns = [Turn(s.layer, s.index, 0) for s in separating(gguf, tokenizer, concepts, A, B)[:5]]
    surgery, fits = fit_change(gguf, tokenizer, tokenizer, concepts, triggers, turns, A + B)
    patch = Patch.new(gguf, tmp_path / "p.json")
    patch.add_concepts(surgery, fits, "a set")
    patch.save(tmp_path / "p.json")
    again = Patch.load(tmp_path / "p.json").table(gguf)
    table = PatchTable()
    table.add_surgery(surgery)
    ids = [tokenizer.encode(p) for p in A + B]
    one, two = (BatchRunner(gguf, tokenizer, t).begin(ids) for t in (table, again))
    assert np.allclose(one, two, atol=2e-2)
    assert again.surgeries[0].label == surgery.label
    patch.ops[0]["changes"][0]["left"] = "AAAAAAAAAAA="
    with pytest.raises(ValueError, match="does not fit"):
        patch.table(gguf)
