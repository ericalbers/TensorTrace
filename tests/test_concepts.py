"""Concept sets: reading them, a prompt's concepts, and changing them."""

from __future__ import annotations

import json
import struct

import numpy as np
import pytest

from tensortrace.analysis.concepts import (
    ConceptSet, Triggers, Turn, favored, find_set, find_triggers, known_triggers,
    read_concepts, try_turns, turning,
)
from tensortrace.exec import BatchRunner, CharTokenizer, ExecutionStepper, ModelDesc
from tensortrace.gguf import GGUFFile

VOCAB = 64


def write_safetensors(path, tensors) -> None:
    """``tensors``: name -> float32 array, stored as BF16."""
    header, blobs, at = {}, [], 0
    for name, values in tensors.items():
        blob = (np.ascontiguousarray(values, np.float32).view(np.uint32) >> 16).astype(
            np.uint16).tobytes()
        header[name] = {"dtype": "BF16", "shape": list(values.shape),
                        "data_offsets": [at, at + len(blob)]}
        blobs.append(blob)
        at += len(blob)
    head = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(head)) + head + b"".join(blobs))


def make_set(folder, model, count=40, seed=0):
    folder.mkdir()
    rng = np.random.default_rng(seed)
    for layer in range(model.n_layers):
        write_safetensors(folder / f"layer_{layer}.safetensors", {
            "W_enc": rng.normal(size=(count, model.hidden_dim)),
            "W_dec": rng.normal(size=(count, model.hidden_dim)) * 0.3,
            "b_enc": rng.normal(size=count) - 0.5,
            "b_dec": rng.normal(size=model.hidden_dim) * 0.1})
    return folder


@pytest.fixture(params=["llama_model_path", "qwen3_style_model_path"])
def gguf(request):
    with GGUFFile(request.getfixturevalue(request.param)) as opened:
        yield opened


@pytest.fixture
def concepts(gguf, tmp_path):
    return ConceptSet(make_set(tmp_path / "set", ModelDesc.from_gguf(gguf)))


def _watched(gguf, ids):
    runner, kept = BatchRunner(gguf, CharTokenizer(VOCAB)), []
    runner.mlp = lambda _n, before, after: (kept.append((before, after)), after)[1]
    return kept, runner.begin([ids])[0]


def test_a_run_lists_what_the_formula_gives(gguf, concepts) -> None:
    tokenizer = CharTokenizer(VOCAB)
    run = read_concepts(gguf, tokenizer, concepts, "abcd")
    kept, scores = _watched(gguf, tokenizer.encode("abcd"))
    assert run.answer == int(np.argmax(scores)) and len(run.tokens) == 4
    for layer, (before, after) in enumerate(kept):
        file = concepts._layers[layer]
        active = np.maximum(before @ file.read("W_enc").T + file.read("b_enc"), 0)
        told = active @ file.read("W_dec") + file.read("b_dec")
        assert run.counts[:, layer].tolist() == (active > 0).sum(axis=1).tolist()
        want = 1 - np.sum((told - after)[1:] ** 2) / np.sum(after[1:] ** 2)
        assert run.fit(layer) == pytest.approx(want, rel=1e-4)
        for token in range(4):
            mine = run.active[token][layer]
            assert {a.index: a.activity for a in mine} == pytest.approx(
                {int(i): float(active[token, i]) for i in np.flatnonzero(active[token])}, rel=1e-4)
            assert [a.size for a in mine] == sorted((a.size for a in mine), reverse=True)


def test_turning_a_concept_equals_adding_what_it_writes(gguf, concepts) -> None:
    tokenizer = CharTokenizer(VOCAB)
    ids, last = tokenizer.encode("abcd"), ModelDesc.from_gguf(gguf).n_layers - 1
    concept = read_concepts(gguf, tokenizer, concepts, "abcd").active[3][last][0]
    runner = BatchRunner(gguf, tokenizer)
    plain = runner.begin([ids])[0]
    runner.mlp = turning(concepts, [Turn(last, concept.index, 1.0)])
    assert np.allclose(runner.begin([ids])[0], plain, atol=1e-5)
    for factor in (0.0, 3.0):
        runner.mlp = turning(concepts, [Turn(last, concept.index, factor)])
        turned = runner.begin([ids])[0]
        runner.mlp = None
        amount = (factor - 1) * concept.activity * concepts.writes(last, [concept.index])[0]
        runner.change = lambda where, at, x: x + amount if (where, at) == ("stream", last) else x
        assert np.allclose(turned, runner.begin([ids])[0], atol=1e-4)
        assert not np.allclose(turned, plain, atol=1e-3)
        runner.change = None


def test_push_is_the_effect_on_the_answer_with_the_last_norm_held(gguf, concepts) -> None:
    tokenizer = CharTokenizer(VOCAB)
    model = ModelDesc.from_gguf(gguf)
    last = model.n_layers - 1
    run = read_concepts(gguf, tokenizer, concepts, "abcd")
    concept = run.active[3][last][0]
    ids, runner = tokenizer.encode("abcd"), BatchRunner(gguf, tokenizer)
    scores = []
    for factor in (0.999, 1.001):       # so small a change leaves the norm almost alone
        runner.mlp = turning(concepts, [Turn(last, concept.index, factor)])
        final = []
        runner.begin([ids], on_pass=lambda _n, _a, x: final.append(x[-1]), scores=False)
        read = runner.stepper.read
        scores.append(float(final[-1] * read(model.output_norm)
                            @ read(model.output or model.token_embd, (run.answer,)).reshape(-1)))
        rms = np.sqrt(np.mean(final[-1] ** 2) + model.norm_eps)
    assert (scores[1] - scores[0]) / 0.002 / rms == pytest.approx(concept.push, rel=0.03, abs=2e-3)


def test_try_turns(gguf, concepts) -> None:
    tokenizer = CharTokenizer(VOCAB)
    strong = read_concepts(gguf, tokenizer, concepts, "abcd").strongest(3, 1)[0]
    same, = try_turns(gguf, tokenizer, concepts, ["abcd"], [Turn(strong.layer, strong.index, 1.0)], 3)
    assert same.texts[0] == same.texts[1] and same.chances[0] == pytest.approx(same.chances[1], abs=1e-5)
    off, = try_turns(gguf, tokenizer, concepts, ["abcd"], [Turn(strong.layer, strong.index, 0.0)], 3)
    assert off.chances[0] != pytest.approx(off.chances[1], abs=1e-5)
    assert off.likely[0][0][0] == off.answer
    with pytest.raises(ValueError, match="at least one concept"):
        try_turns(gguf, tokenizer, concepts, ["abcd"], [])


def test_triggers(gguf, concepts, tmp_path) -> None:
    tokenizer, words = CharTokenizer(VOCAB), list("abcdefghij")
    found = find_triggers(gguf, tokenizer, concepts, words)
    layer = concepts.n_layers - 1
    rows = np.stack([_watched(gguf, tokenizer.encode(f"This is about {w}"))[0][layer][0][-1]
                     for w in words])
    active = concepts.activity(layer, rows, np.arange(concepts.count))
    index = int(np.argmax(active.max(axis=0)))
    want = sorted(zip(words, active[:, index].tolist()), key=lambda p: -p[1])[:6]
    assert dict(found.of(layer, index)) == pytest.approx({w: v for w, v in want if v > 0}, rel=1e-2)
    assert found.share[layer, index] == pytest.approx((active[:, index] > 0).mean(), abs=1e-3)
    first = known_triggers(gguf, tokenizer, concepts)
    kept, = concepts.folder.glob("triggers-*.npz")
    assert np.array_equal(Triggers.load(kept).best, first.best)
    kept.write_bytes(b"broken")
    assert np.array_equal(known_triggers(gguf, tokenizer, concepts).best, first.best)


def test_favored_words(gguf, concepts) -> None:
    stepper = ExecutionStepper(gguf, CharTokenizer(VOCAB))
    model, writes = stepper.model, concepts.writes(0, [3, 5])
    push = (writes * stepper.read(model.output_norm)) @ stepper.read(
        model.output or model.token_embd).T
    assert [row[0] for row in favored(stepper, writes)] == [
        CharTokenizer(VOCAB).decode([int(i)]) for i in push.argmax(axis=1)]


def test_wrong_sets_are_refused(gguf, concepts, tmp_path) -> None:
    model = ModelDesc.from_gguf(gguf)
    assert find_set(tmp_path / "model.gguf", model) == (tmp_path / "set").resolve()
    assert concepts.parse("l0.c7") == (0, 7)
    for wrong in ("L1.N7", "L99.C1", f"L0.C{concepts.count}"):
        with pytest.raises(ValueError):
            concepts.parse(wrong)
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError, match="not a concept set"):
        ConceptSet(tmp_path / "empty")
    last = concepts.folder / f"layer_{model.n_layers - 1}.safetensors"
    whole = last.read_bytes()
    last.write_bytes(whole[:-10])
    with pytest.raises(ValueError, match="incomplete"):
        ConceptSet(concepts.folder)
    last.write_bytes(whole)
    more = concepts.folder / f"layer_{model.n_layers}.safetensors"
    more.write_bytes(whole)
    with pytest.raises(ValueError, match="made for another model"):
        ConceptSet(concepts.folder).check(model)
    (concepts.folder / "layer_0.safetensors").unlink()
    with pytest.raises(ValueError, match="has no layer_0"):
        ConceptSet(concepts.folder)


def test_a_token_that_activates_far_too_many_is_not_judged(gguf, concepts, monkeypatch) -> None:
    from tensortrace.analysis import concepts as module

    tokenizer = CharTokenizer(VOCAB)
    whole = read_concepts(gguf, tokenizer, concepts, "abcd")
    monkeypatch.setattr(module, "TOO_MANY", int(np.sort(whole.counts[:, 0])[-2]))
    monkeypatch.setattr(module, "_LOOKED_AT", 3)
    run = read_concepts(gguf, tokenizer, concepts, "abcd")
    most = int(np.argmax(whole.counts[:, 0]))
    assert np.isnan(run.misses[most, 0]) and len(run.active[most][0]) == 3
    assert run.counts.tolist() == whole.counts.tolist() and np.isfinite(run.fit(0))
    monkeypatch.setattr(module, "TOO_MANY", 0)
    assert np.isnan(read_concepts(gguf, tokenizer, concepts, "abcd").fit(0))
