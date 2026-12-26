"""The pushes along a token's path must add up to it, for every kind of model."""

from __future__ import annotations

import numpy as np
import pytest
import test_family_parity
import test_streams

from tensortrace.analysis import path, word_vectors
from tensortrace.analysis.trails import read_word_paths, trails, word_trails
from tensortrace.edits import EditOp, EditRecord, EditScope, Lifetime, PatchTable
from tensortrace.exec import CharTokenizer, ExecPoint, ExecutionStepper, OpType, Recording
from tensortrace.gguf import GGUFFile

ALL = 100_000


def _adds_up(stepper, position: int) -> list:
    recording = Recording.of_run(stepper, "abc")
    points = path(recording, position)
    found = trails(stepper, recording, position, most=ALL)
    assert [trail.layer for trail in found] == list(range(stepper.model.n_layers))
    for trail in found:
        walked = trail.points(ALL)
        size = np.linalg.norm(trail.end - trail.start)
        np.testing.assert_array_equal(walked[0], points[trail.layer])
        np.testing.assert_array_equal(walked[-1], points[trail.layer + 1])
        assert np.linalg.norm(walked[-2] - walked[-1]) < 1e-3 * size
        assert abs(trail.rest(ALL)) < 1e-3
    return found


@pytest.mark.parametrize("name", ["llama_model_path", "qwen3_style_model_path",
                                  "qwen2_moe_model_path", "llama_moe_model_path"])
def test_pushes_add_up(name, request) -> None:
    with GGUFFile(request.getfixturevalue(name)) as gguf:
        _adds_up(ExecutionStepper(gguf, CharTokenizer(64)), 2)


@pytest.mark.parametrize("arch", ["gemma2", "gemma3", "phi3"])
def test_pushes_add_up_behind_extra_norms(arch, tmp_path) -> None:
    test_family_parity.write(tmp_path / "tiny.gguf", arch, layers=3, window=5)
    with GGUFFile(tmp_path / "tiny.gguf") as gguf:
        _adds_up(ExecutionStepper(gguf, test_family_parity.Ids(64)), 11)


def test_pushes_add_up_over_streams(tmp_path) -> None:
    """Qwen 4: linear attention, experts, four streams and the sequence table."""
    test_streams.write(tmp_path / "tiny.gguf")
    with GGUFFile(tmp_path / "tiny.gguf") as gguf:
        stepper = ExecutionStepper(gguf, test_streams.Ids(test_streams.VOCAB))
        found = _adds_up(stepper, len(test_streams.IDS) - 1)
        kinds = {trail.layer: {push.kind for push in trail.pushes} for trail in found}
        assert [n for n in kinds if "sequence" in kinds[n]] == [stepper.model.ngram.layer]


def test_the_strongest_come_first_and_edits_are_left_over(llama_model_path) -> None:
    with GGUFFile(llama_model_path) as gguf:
        plain = ExecutionStepper(gguf, CharTokenizer(64))
        recording = Recording.of_run(plain, "abc")
        few = trails(plain, recording, 2, most=4)
        whole = trails(plain, recording, 2, most=ALL)
        for some, every in zip(few, whole):
            assert len(some.pushes) == 4
            assert [(p.kind, p.index) for p in some.pushes] == [
                (p.kind, p.index) for p in every.pushes[:4]]
        assert trails(plain, recording, 2, stop=lambda: True) is None

        table = PatchTable()
        table.put(EditRecord("act.blk.0.residual", (3,), EditOp.ADD, 5.0, EditScope.ACTIVATION,
                             Lifetime.SESSION, "push", ExecPoint(-1, OpType.EMBED_LOOKUP, 0)))
        edited = ExecutionStepper(gguf, CharTokenizer(64), patch_table=table)
        trail = trails(edited, Recording.of_run(edited, "abc"), 2, most=ALL)[0]
        left = trail.points(ALL)
        assert (left[-1] - left[-2])[3] == pytest.approx(5.0, abs=1e-3)


def _words_add_up(gguf, tokenizer) -> None:
    paths, found = read_word_paths(gguf, tokenizer, ["zebra", "abc"])
    assert [word for _, word in paths.tokens] == ["zebra", "abc"]
    assert paths.words[0].usual is paths.words[1].usual             # read once
    stepper = ExecutionStepper(gguf, tokenizer)
    states = word_vectors(gguf, tokenizer, ["zebra"])
    np.testing.assert_allclose(paths.words[0].vectors, states.directions[0, 1:], atol=2e-3)
    for i, one in enumerate(paths.words):
        assert [trail.layer for trail in found[i]] == list(range(stepper.model.n_layers))
        table = stepper.model.ngram.layer if stepper.model.ngram is not None else None
        for trail in word_trails(stepper, one, most=ALL):
            np.testing.assert_array_equal(trail.end, path(paths, i)[trail.layer + 1])
            if trail.layer == table:
                continue                # what the sequence table adds is in the rest
            walked = trail.points(ALL)
            size = np.linalg.norm(trail.end - trail.start)
            assert np.linalg.norm(walked[-2] - walked[-1]) < 5e-3 * size
            assert abs(trail.rest(ALL)) < 5e-3


@pytest.mark.parametrize("name", ["llama_model_path", "qwen3_style_model_path",
                                  "qwen2_moe_model_path"])
def test_typed_words_add_up(name, request) -> None:
    with GGUFFile(request.getfixturevalue(name)) as gguf:
        _words_add_up(gguf, CharTokenizer(64))


@pytest.mark.parametrize("arch", ["gemma3", "phi3"])
def test_typed_words_add_up_behind_extra_norms(arch, tmp_path) -> None:
    test_family_parity.write(tmp_path / "tiny.gguf", arch, layers=3, window=5)
    with GGUFFile(tmp_path / "tiny.gguf") as gguf:
        _words_add_up(gguf, CharTokenizer(64))


def test_typed_words_add_up_over_streams(tmp_path) -> None:
    test_streams.write(tmp_path / "tiny.gguf")
    with GGUFFile(tmp_path / "tiny.gguf") as gguf:
        _words_add_up(gguf, CharTokenizer(test_streams.VOCAB))
