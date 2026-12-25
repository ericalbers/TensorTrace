"""The automatic search for a direction edit, on made-up landscapes, and the sampler."""

from __future__ import annotations

import numpy as np
import pytest

from tensortrace.analysis.search import Setting, Trial, search, trade_offs
from tensortrace.exec import (
    BatchRunner, CharTokenizer, ExecutionStepper, Sampler, generate, sample,
)
from tensortrace.gguf import GGUFFile


def _landscape(best_layer: int, best_strength: float):
    def measure(s: Setting) -> Trial:
        change = max(0.0, 1 - abs(s.layer - best_layer) / 8 - abs(s.strength - best_strength))
        keep = min(1.0, 1.4 - s.strength / 2)
        return Trial(s, round(change, 1), keep, s.strength, s.strength)
    return measure


def test_it_climbs_to_the_best_setting() -> None:
    found = search(28, 24, _landscape(14, 0.7), trials=40)
    assert abs(found[0].setting.layer - 14) <= 1 and abs(found[0].setting.strength - 0.7) <= 0.1
    first_look = search(28, 24, _landscape(14, 0.7), trials=7)
    assert len(first_look) == 7 and found[0].score > first_look[0].score
    assert len(found) == len({t.setting for t in found}) <= 40


def test_what_spoils_too_much_comes_last() -> None:
    def measure(s: Setting) -> Trial:           # stronger changes more, and keeps less
        return Trial(s, min(1.0, s.strength), 1 - s.strength / 2)
    strict = search(12, 6, measure, trials=30, min_keep=0.9)[0]
    loose = search(12, 6, measure, trials=30, min_keep=0.0)[0]
    assert strict.keep >= 0.9 and strict.change < loose.change
    never = search(12, 6, lambda s: Trial(s, 1.0, 0.1), trials=5, min_keep=0.9)
    assert len(never) == 5 and never[0].keep < 0.9      # says so by its keep


def test_layers_without_a_direction_are_left_out() -> None:
    found = search(12, 6, _landscape(8, 1.0), trials=40, usable=lambda n: n != 8)
    assert all(t.setting.layer != 8 for t in found)
    with pytest.raises(ValueError, match="do not differ"):
        search(12, 6, _landscape(8, 1.0), usable=lambda n: False)


def test_trade_offs() -> None:
    at = Setting(1, 1.0, 0, 1)
    pairs = [(1.0, 0.2), (0.8, 0.9), (0.7, 0.8), (0.3, 1.0), (0.2, 1.0)]
    assert [(t.change, t.keep) for t in trade_offs([Trial(at, c, k) for c, k in pairs])] == [
        (1.0, 0.2), (0.8, 0.9), (0.3, 1.0)]


def test_sampler_draws_as_often_as_likely() -> None:
    chances = np.array([0.5, 0.3, 0.15, 0.05])
    rows = np.tile(np.log(chances), (4000, 1)).astype(np.float32)
    drawn = np.bincount(Sampler(seed=3).pick(rows), minlength=4) / 4000
    assert np.abs(drawn - chances).max() < 0.03
    some = np.bincount(Sampler(top_p=0.7, seed=3).pick(rows), minlength=4) / 4000
    assert some[2:].sum() == 0 and abs(some[0] - 0.625) < 0.03
    assert (Sampler(0).pick(rows) == 0).all()
    wide = np.zeros((3, 5000), dtype=np.float32)        # more than it looks at first
    assert len(set(Sampler(top_p=0.9, seed=1).pick(np.tile(wide, (50, 1))))) > 100
    for wrong in ({"temperature": -1}, {"top_p": 0}, {"top_p": 1.5}, {"seed": -1},
                  {"temperature": float("nan")}):
        with pytest.raises(ValueError):
            Sampler(**wrong)


def test_sampling_agrees_with_running_alone(llama_model_path) -> None:
    with GGUFFile(llama_model_path) as gguf:
        tokenizer = CharTokenizer(64)
        prompts = [tokenizer.encode("abc"), tokenizer.encode("xy")]
        runner = BatchRunner(gguf, tokenizer, keep_weights=True)
        likeliest, _ = generate(runner, prompts, 4)
        assert sample(runner, prompts, 4, Sampler(0), 70) == [[ids] * 70 for ids in likeliest]
        # the step-by-step engine draws the same with the same seed
        [[drawn]] = sample(runner, prompts[:1], 4, Sampler(1.5, seed=5), 1)
        stepper = ExecutionStepper(gguf, tokenizer)
        stepper.sampler = Sampler(1.5, seed=5)
        for _ in stepper.run("abc", max_new_tokens=4):
            pass
        assert stepper.token_ids[3:] == drawn
