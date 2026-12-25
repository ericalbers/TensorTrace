"""Circuits: the parts must add up exactly, and match a run that is changed."""

from __future__ import annotations

import numpy as np
import pytest

from test_concepts import VOCAB, make_set
from tensortrace.analysis.circuit import Tracer, trace_circuit
from tensortrace.analysis.concepts import ConceptSet
from tensortrace.exec import CharTokenizer, ModelDesc
from tensortrace.gguf import GGUFFile


@pytest.fixture(params=["llama_model_path", "qwen3_style_model_path"])
def gguf(request):
    with GGUFFile(request.getfixturevalue(request.param)) as opened:
        yield opened


@pytest.fixture
def tracer(gguf, tmp_path):
    concepts = ConceptSet(make_set(tmp_path / "set", ModelDesc.from_gguf(gguf)))
    return Tracer(gguf, CharTokenizer(VOCAB), concepts, "abcda")


def test_every_concept_receives_the_sum_of_its_sources(tracer) -> None:
    which = np.arange(tracer.first[-1])
    parts = tracer.into_concepts(which)
    total = sum(p.reshape(len(which), -1).sum(axis=1) for p in parts)
    bias = np.array([tracer.concepts._bias[n][0][i] for n, i in zip(tracer.layer, tracer.index)])
    assert np.allclose(total + bias, tracer.activity, atol=2e-3, rtol=2e-3)


def test_the_answer_is_the_sum_of_its_sources(tracer) -> None:
    scores = tracer.scores
    a, b = int(np.argmax(scores)), int(np.argmin(scores))
    for other, want in ((b, scores[a] - scores[b]), (None, scores[a] - scores.mean())):
        parts = tracer.into_answer(a, other)
        assert sum(float(p.sum()) for p in parts) == pytest.approx(float(want), rel=2e-3)


def test_later_parts_and_later_tokens_are_never_sources(tracer) -> None:
    parts = tracer.into_concepts(np.arange(tracer.first[-1]))
    for row, (layer, token) in enumerate(zip(tracer.layer, tracer.token)):
        assert not parts[0][row][(tracer.layer >= layer) | (tracer.token > token)].any()
        assert not parts[1][row][layer:].any() and not parts[2][row][token + 1:].any()


def test_circuit(gguf, tracer) -> None:
    def trace(**more):
        return trace_circuit(gguf, CharTokenizer(VOCAB), tracer.concepts, "abcda", **more)
    found = trace(count=12)
    assert found.answer == int(np.argmax(tracer.scores)) and found.nodes[0].kind == "answer"
    assert len(found.nodes) == 13 and sum(found.ends.values()) == pytest.approx(1, abs=1e-4)
    influences = [n.influence for n in found.nodes[1:]]
    assert influences == sorted(influences, reverse=True)
    direct = tracer.into_answer(found.answer, None)
    for edge in found.edges:
        source, target = found.nodes[edge.source], found.nodes[edge.target]
        assert source.layer < target.layer and source.token <= target.token
        if target.kind == "answer":
            assert edge.weight == source.push
            if source.kind == "word":
                assert edge.weight == pytest.approx(float(direct[2][0, source.token]), rel=1e-5)
    data = found.as_data()
    assert len(data["nodes"]) == 13 and data["nodes"][0]["name"] == "answer"
    hidden = {(n.layer, n.index) for n in found.nodes if n.kind == "concept"}
    fewer = trace(count=12, leave_out=lambda layer, index: (layer, index) in hidden)
    assert not hidden & {(n.layer, n.index) for n in fewer.nodes if n.kind == "concept"}
    assert fewer.ends == found.ends
    with pytest.raises(ValueError, match="same token"):
        trace(answer=3, other=3)
    with pytest.raises(ValueError, match="at most 64"):
        trace_circuit(gguf, CharTokenizer(VOCAB), tracer.concepts, "a" * 65)


def test_tokens_with_far_too_many_concepts_count_as_unexplained(gguf, tracer, monkeypatch) -> None:
    from tensortrace.analysis import circuit

    monkeypatch.setattr(circuit, "TOO_MANY", 0)
    found = trace_circuit(gguf, CharTokenizer(VOCAB), tracer.concepts, "abcda")
    assert {n.kind for n in found.nodes} == {"answer", "word", "unexplained"}
    assert found.ends["not followed"] == 0


def test_what_a_concept_really_does_is_measured_at_its_token(gguf, tracer) -> None:
    from tensortrace.exec.batch import BatchRunner

    found = trace_circuit(gguf, CharTokenizer(VOCAB), tracer.concepts, "abcda", count=30)
    concepts = [n for n in found.nodes if n.kind == "concept"]
    assert concepts and all(n.real is None for n in found.nodes if n.kind != "concept")
    for n in concepts[:4]:
        runner = BatchRunner(gguf, CharTokenizer(VOCAB))

        def without(layer, before, after):
            if layer == n.layer:
                after[n.token] -= n.activity * tracer.concepts.writes(layer, [n.index])[0]
            return after
        runner.mlp = without
        scores = runner.begin([tracer.ids])[0]
        lost = found.score - (scores[found.answer] - scores.mean())
        assert n.real == pytest.approx(float(lost), abs=2e-3)
        chance = np.exp(scores - scores.max())
        assert n.without == pytest.approx(float(chance[found.answer] / chance.sum()), rel=1e-2)
    plain = trace_circuit(gguf, CharTokenizer(VOCAB), tracer.concepts, "abcda", measure=False)
    assert all(n.real is None for n in plain.nodes)
