"""The silence test against whole runs with the part taken out of the weights."""

from __future__ import annotations

import numpy as np
import pytest
import test_family_parity
import test_linear
import test_streams

from tensortrace.analysis import parts
from tensortrace.analysis.parts import describe_part, silence
from tensortrace.edits import PatchTable, scale_parts
from tensortrace.edits.recipe import parse_part
from tensortrace.exec import CharTokenizer, ExecutionStepper, OpType, Recording
from tensortrace.gguf import GGUFFile


def _chances(gguf, tokenizer, part=None) -> np.ndarray:
    table = PatchTable()
    stepper = ExecutionStepper(gguf, tokenizer, patch_table=table)
    if part is not None:
        table.add_surgery(scale_parts(stepper.model, [part], 0.0))
    scores = [ev.values for ev in stepper.run("abc") if ev.point.op == OpType.LOGITS][-1]
    chances = np.exp(scores.astype(np.float64) - scores.max())
    return chances / chances.sum()


def _check(gguf, tokenizer) -> None:
    run = Recording.of_run(ExecutionStepper(gguf, tokenizer), "abc")
    last, model = len(run.starts) - 1, ExecutionStepper(gguf, tokenizer).model
    whole = _chances(gguf, tokenizer)
    best = int(np.argmax(whole))
    for layer in range(model.n_layers):
        neurons = run.passes(last)[layer].neurons
        for kind, index in (("head", 1), ("ffn", int(np.argmax(np.abs(neurons))))):
            found = silence(gguf, tokenizer, run, last, kind, layer, index, others=2)
            without = _chances(gguf, tokenizer, (kind, layer, index))
            assert found.before == pytest.approx(whole[best], abs=1e-4)
            assert found.after == pytest.approx(without[best], abs=1e-4)
            assert found.now[0][1] == pytest.approx(without.max(), abs=1e-4)
            assert len(found.others) == 2
            for name, chance in found.others:
                part = parse_part(name, model)
                assert part[:2] == (kind, layer) and part[2] != index
                assert chance == pytest.approx(_chances(gguf, tokenizer, part)[best], abs=1e-4)


@pytest.mark.parametrize("name", ["llama_model_path", "qwen3_style_model_path",
                                  "qwen2_moe_model_path"])
def test_silence_matches_a_whole_run(name, request) -> None:
    with GGUFFile(request.getfixturevalue(name)) as gguf:
        _check(gguf, CharTokenizer(64))


@pytest.mark.parametrize("arch", ["gemma3", "phi3"])
def test_silence_behind_extra_norms(arch, tmp_path) -> None:
    test_family_parity.write(tmp_path / "tiny.gguf", arch, layers=2, window=5)
    with GGUFFile(tmp_path / "tiny.gguf") as gguf:
        _check(gguf, test_family_parity.Ids(64))


@pytest.mark.parametrize("family", [test_linear, test_streams])
def test_silence_with_linear_attention_and_streams(family, tmp_path) -> None:
    family.write(tmp_path / "tiny.gguf")
    with GGUFFile(tmp_path / "tiny.gguf") as gguf:
        _check(gguf, family.Ids(family.VOCAB))


def test_long_prompts_are_split_up_and_can_be_stopped(llama_model_path, monkeypatch) -> None:
    with GGUFFile(llama_model_path) as gguf:
        tokenizer = CharTokenizer(64)
        run = Recording.of_run(ExecutionStepper(gguf, tokenizer), "abc")
        whole = silence(gguf, tokenizer, run, 1, "ffn", 0, 3)
        monkeypatch.setattr(parts, "_ROWS", 5)
        split = silence(gguf, tokenizer, run, 1, "ffn", 0, 3)
        assert [name for name, _ in split.others] == [name for name, _ in whole.others]
        assert split.after == pytest.approx(whole.after, abs=1e-5)
        assert whole.position == 1 and 0 <= whole.beaten <= len(whole.others)
        assert silence(gguf, tokenizer, run, 1, "ffn", 0, 3, stop=lambda: True) is None


def test_describing_without_a_survey_or_a_run(llama_model_path) -> None:
    with GGUFFile(llama_model_path) as gguf:
        stepper = ExecutionStepper(gguf, CharTokenizer(64))
        row = describe_part(stepper, None, "ffn", 0, 3)
        assert "words" not in row and "in_prompt" not in row and len(row["raises"]) == 8
        assert describe_part(stepper, None, "head", 0, 1) == {"part": "L0.H1"}
        run = Recording.of_run(stepper, "abc")
        assert describe_part(stepper, None, "head", 0, 1, run, 1)["in_prompt"]["at"] == 1
