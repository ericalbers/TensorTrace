"""Word vectors, their map and their groups."""

from __future__ import annotations

import numpy as np
import pytest

from tensortrace.analysis.latent import unit
from tensortrace.analysis.words import (
    SENTENCE, STARTER_WORDS, find_groups, neighbor_map, parse_words, word_vectors,
)
from tensortrace.exec import CharTokenizer, ExecutionStepper, Stopped
from tensortrace.exec.events import OpType
from tensortrace.gguf import GGUFFile


def test_parse_words() -> None:
    text = "\ufeffpets: dog, cat;  hot   dog\nwide\n\n\"food\",dog\n"
    assert parse_words(text) == [
        ("dog", "pets"), ("cat", "pets"), ("hot dog", "pets"), ("wide", ""), ("food", "")]
    assert parse_words(" , ;\n") == []
    starters = parse_words(STARTER_WORDS)
    assert {"wide", "food"} <= {w for w, _ in starters} and all(g for _, g in starters)


def test_vectors_are_the_steppers_states_less_the_average(llama_model_path) -> None:
    with GGUFFile(llama_model_path) as gguf:
        tokenizer = CharTokenizer(64)
        found = word_vectors(gguf, tokenizer, ["ab", "cd"])
        stepper = ExecutionStepper(gguf, tokenizer)
        last = len(tokenizer.encode(f"{SENTENCE} ab")) - 1
        states = {}
        for ev in stepper.run(f"{SENTENCE} ab"):
            if ev.point.token_pos == last and ev.point.op == OpType.RESIDUAL_ADD:
                states[ev.point.layer] = ev.values.copy()      # the later of the two adds
        for layer, state in states.items():
            np.testing.assert_allclose(
                found.at(layer + 1)[0], unit(state - found.average[layer + 1]), atol=2e-3)

        # words added later agree with reading everything at once
        more = word_vectors(gguf, tokenizer, ["cd", "xyz"], known=found)
        both = word_vectors(gguf, tokenizer, ["cd", "xyz"])
        np.testing.assert_allclose(more.directions, both.directions, atol=2e-3)
        assert more.closest("cd", 1) == [("xyz", pytest.approx(
            float(more.at(1)[0] @ more.at(1)[1]), abs=1e-5))]
        with pytest.raises(Stopped):
            word_vectors(gguf, tokenizer, ["q"], stop=lambda: True)


def test_moe_models_give_embeddings_only(llama_moe_model_path) -> None:
    with GGUFFile(llama_moe_model_path) as gguf:
        assert word_vectors(gguf, CharTokenizer(64), ["ab", "cd"]).n_layers == 0


def _blobs(groups: int = 4, each: int = 12) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(1)
    centers = rng.normal(size=(groups, 40))
    group = np.repeat(np.arange(groups), each)
    return unit(centers[group] + 0.35 * rng.normal(size=(len(group), 40))), group


def test_map_keeps_neighbors_together() -> None:
    vectors, group = _blobs()
    at = neighbor_map(vectors)
    np.testing.assert_array_equal(at, neighbor_map(vectors))
    far = np.linalg.norm(at[:, None] - at[None], axis=-1)
    np.fill_diagonal(far, np.inf)
    assert (group[np.argsort(far, axis=1)[:, :5]] == group[:, None]).mean() > 0.95


@pytest.mark.parametrize("n", [1, 2, 4, 5, 6])
def test_map_of_a_few_words(n) -> None:
    at = neighbor_map(_blobs()[0][:n])
    assert at.shape == (n, 2) and np.isfinite(at).all()


def test_map_of_identical_vectors() -> None:
    assert np.isfinite(neighbor_map(np.repeat(_blobs()[0][:1], 9, axis=0))).all()


def test_groups_are_found() -> None:
    vectors, group = _blobs()
    found, typical = find_groups(vectors, 4)
    assert len({(a, b) for a, b in zip(group, found)}) == 4 == len(typical)
    assert [found[i] for i in typical] == [0, 1, 2, 3]
    assert len(find_groups(vectors[:2], 5)[1]) == 2
