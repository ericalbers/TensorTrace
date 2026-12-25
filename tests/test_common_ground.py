"""Comparing two models' latent spaces."""

import json

import numpy as np
import pytest

from tensortrace.analysis.common_ground import (
    _word_ends, compare_models, layer_path, read_both, read_text, shared_words, split_passages,
)
from tensortrace.cli import main
from tensortrace.exec import CharTokenizer, ExecutionStepper, OpType
from tensortrace.gguf import GGUFFile

WORDS = [f"{a}{b}{c}" for a in "bdfglmnprst" for b in "aeiou" for c in "bdglmnprst"]
VOCAB = 64


def _states(depths: int, channels: int, meaning: np.ndarray, seed: int, noise: float):
    """A made-up model: its own random view of the same meanings at every depth."""
    rng = np.random.default_rng(seed)
    return np.stack([
        meaning @ rng.normal(size=(meaning.shape[1], channels)) * 7 + 30
        + noise * rng.normal(size=(len(meaning), channels))
        for _ in range(depths)], axis=1).astype(np.float32)


def test_models_that_share_meaning_match_and_others_do_not() -> None:
    rng = np.random.default_rng(0)
    meaning = rng.normal(size=(len(WORDS), 24))
    a = _states(3, 40, meaning, 1, 0.5)
    same = compare_models(a, _states(4, 56, meaning, 2, 0.5), WORDS)
    assert same.best.rate > 0.95 and same.relations.shape == (3, 4)
    assert same.shuffled < 0.05 and same.spelling < 0.05
    other = compare_models(a, _states(4, 56, rng.normal(size=meaning.shape), 2, 0.5), WORDS)
    assert other.best.rate < 0.05 and abs(other.relations).max() < 0.1


def test_the_spelling_control_catches_models_that_only_spell() -> None:
    from tensortrace.analysis.common_ground import spelling_vectors
    letters = spelling_vectors(WORDS)
    letters = letters[:, letters.any(axis=0)]
    found = compare_models(_states(2, 200, letters, 1, 0.1), _states(2, 200, letters, 2, 0.1),
                           WORDS)
    assert found.spelling > 0.9 and found.best.rate - found.spelling < 0.1


def test_layers_that_correspond_are_found_in_order() -> None:
    rng = np.random.default_rng(0)
    views = [rng.normal(size=(len(WORDS), 20)) for _ in range(3)]       # meaning changes twice
    def model(plan, seed):
        return np.concatenate([_states(1, 50, views[v], seed + i, 0.3)
                               for i, v in enumerate(plan)], axis=1)
    found = compare_models(model([0, 1, 1, 2], 10), model([0, 0, 1, 2, 2], 20), WORDS)
    assert [[0, 0, 1, 2, 2][j] for j in found.path] == [0, 1, 1, 2]


def test_the_path_never_goes_back() -> None:
    rng = np.random.default_rng(3)
    for _ in range(20):
        grid = rng.normal(size=(5, 4))
        path = layer_path(grid)
        assert path == sorted(path)
        # as good as any other such path
        from itertools import combinations_with_replacement
        best = max(sum(grid[i, j] for i, j in enumerate(p))
                   for p in combinations_with_replacement(range(4), 5))
        assert sum(grid[i, j] for i, j in enumerate(path)) == pytest.approx(best)


class _Pieces:
    """Splits after every third character, with a start token as Llama's have."""
    eos_token_id = -1

    def encode(self, text):
        self.pieces = ["<s>"] + [text[i:i + 3] for i in range(0, len(text), 3)]
        return list(range(len(self.pieces)))

    def decode(self, ids):
        return "".join(self.pieces[i] for i in ids)


def test_words_are_found_whatever_the_tokens() -> None:
    ids, ends = _word_ends(_Pieces(), ["ab", "abc", "d", "ef"])     # <s>|ab |abc| d |ef
    assert len(ids) == 5 and ends == [-1, 2, -1, 4]


def test_running_text_gives_the_steppers_states(llama_model_path) -> None:
    passages = [["ab", "cd", "efg", "h"], ["xyz", "ab", "c"]]
    with GGUFFile(llama_model_path) as gguf:
        states, known = read_text(gguf, CharTokenizer(VOCAB), passages)
        assert known.tolist() == [False, False, True, True, False, False, True]
        events = list(ExecutionStepper(gguf, CharTokenizer(VOCAB)).run("ab cd efg h"))
    at = len("ab cd efg") - 1
    streams = [e.values for e in events if e.point.token_pos == at
               and e.point.op == OpType.RESIDUAL_ADD][1::2]
    np.testing.assert_allclose(states[2, 1:], streams, atol=1e-4)
    np.testing.assert_allclose(states[2, 0], next(
        e.values for e in events if e.point.token_pos == at), atol=1e-6)


def test_a_model_matches_itself(llama_model_path) -> None:
    with GGUFFile(llama_model_path) as one, GGUFFile(llama_model_path) as two:
        spell = CharTokenizer(VOCAB)
        listed = shared_words(one, two, own="mine: zebra, wide")
        assert listed[0] == ("zebra", "mine") and dict(listed)["wide"] == "mine"
        a, b, words, groups, passages = read_both(one, two, spell, spell)
        np.testing.assert_array_equal(a, b)
        found = compare_models(a, b, words, groups, passages)
        assert np.allclose(np.diag(found.relations), 1, atol=1e-4)


def _run(capsys, *args) -> tuple[int, dict]:
    code = main(["align", *map(str, args), "--tokenizer", "char"])
    return code, json.loads(capsys.readouterr().out)


def test_command_line(llama_model_path, qwen3_style_model_path, llama_moe_model_path,
                      tmp_path, capsys, monkeypatch) -> None:
    # passages that fit the test models' context of 64
    monkeypatch.setattr("tensortrace.analysis.common_ground._PASSAGE", 12)
    code, out = _run(capsys, llama_model_path, qwen3_style_model_path, "--top", 3)
    assert code == 0 and [row["a"] for row in out["layers"]] == ["embedding", 0, 1]
    assert len(out["hardest"]) <= 3 and {g["group"] for g in out["groups"]} >= {"animals"}
    assert 0 <= out["best"]["match_by_spelling"] <= 1
    text = tmp_path / "text.txt"
    text.write_text(" ".join(WORDS[:200] * 2))
    code, out = _run(capsys, llama_model_path, qwen3_style_model_path, "--text", text)
    assert code == 0 and "right_occurrence" in out["best"], out
    text.write_text("too short")
    for args, message in (((qwen3_style_model_path, "--text", text), "too short"),
                          ((llama_moe_model_path,), "mixture-of-experts"),
                          ((tmp_path / "no.gguf",), "no.gguf"),
                          ((qwen3_style_model_path, "--text", text, "--words", text), "either")):
        code, out = _run(capsys, llama_model_path, *args)
        assert code == 2 and message in out["error"], out


def test_passages_are_cut_at_the_limit() -> None:
    parts = split_passages("a " * 5000)
    assert sum(map(len, parts)) == 4000 and max(map(len, parts)) == 60
