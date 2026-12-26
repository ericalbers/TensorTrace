"""Scoring a patch on test prompts: what should change, and what should not."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from tensortrace.exec.batch import BatchRunner, generate, sample

from .surgeon import _shift

if TYPE_CHECKING:
    from tensortrace.edits import PatchTable
    from tensortrace.exec import Sampler
    from tensortrace.gguf import GGUFFile

_FIELDS = {"prompt", "kind", "expect", "avoid", "next"}


@dataclass(frozen=True)
class Test:
    """One prompt. Every test must meet its ``expect``, ``avoid`` and ``next``;
    ``keep`` tests must also go on predicting what the original weights predict."""

    __test__ = False            # not for pytest

    prompt: str
    kind: str                   # "change" | "keep"
    expect: tuple[str, ...] = ()    # any of these must be in the continuation
    avoid: tuple[str, ...] = ()     # none of these may be
    next: str = ""                  # must come right after the prompt, likelier than not


@dataclass
class Result:
    test: Test
    text: str
    passed: bool
    why: str                    # what went wrong, or ""
    probability: float | None   # of ``next`` coming right after the prompt
    text_before: str = ""
    passed_before: bool = False
    probability_before: float | None = None
    shift: float = 0.0          # of the next-token prediction, in bits


def load_tests(path: str | Path) -> list[Test]:
    """Read one JSON object per line, or a JSON list of them."""
    text = Path(path).read_text(encoding="utf-8").strip()
    try:
        if text.startswith("["):
            items = list(enumerate(json.loads(text), 1))
        else:
            items = [(n, json.loads(line)) for n, line in enumerate(text.splitlines(), 1)
                     if line.strip()]
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path} is not valid JSON lines: {exc}") from exc
    if not items:
        raise ValueError(f"{path} has no tests")
    return [_test(item, f"{path}, test {n}") for n, item in items]


def _test(item, where: str) -> Test:
    if not isinstance(item, dict) or not isinstance(item.get("prompt"), str) or not item["prompt"]:
        raise ValueError(f'{where}: write {{"prompt": "...", "kind": "change" or "keep"}}')
    if unknown := set(item) - _FIELDS:
        raise ValueError(f"{where}: unknown field {sorted(unknown)[0]!r}; "
                         f"use {', '.join(sorted(_FIELDS))}")

    def texts(name: str) -> tuple[str, ...]:
        value = item.get(name, [])
        value = [value] if isinstance(value, str) else value
        if not isinstance(value, list) or not all(isinstance(v, str) and v for v in value):
            raise ValueError(f"{where}: {name} must be a text or a list of texts")
        return tuple(value)
    kind, expect, avoid = item.get("kind", "change"), texts("expect"), texts("avoid")
    if kind not in ("change", "keep"):
        raise ValueError(f"{where}: kind must be change or keep, not {kind!r}")
    after = item.get("next", "")
    if not isinstance(after, str):
        raise ValueError(f"{where}: next must be a text")
    if kind == "change" and not (expect or avoid or after):
        raise ValueError(f"{where}: a change test needs expect, avoid or next")
    return Test(item["prompt"], kind, expect, avoid, after)


def evaluate(gguf: "GGUFFile", tokenizer, tests: list[Test], table: "PatchTable | None",
             count: int = 16, max_shift: float = 0.5, base=None,
             original=None) -> list[Result]:
    """Run every test with the original weights and, if given, the patched ones.

    A ``keep`` test passes while the likeliest next token stays the same and
    the prediction moves by at most ``max_shift`` bits. ``base`` shares decoded
    weights, and ``original`` is an earlier :func:`run_tests` without a patch.
    """
    texts, scores, chances = original or run_tests(gguf, tokenizer, tests, None, count, base)
    before = [_meets(*each) for each in zip(tests, texts, chances)]
    if table is None:
        return [Result(t, texts[i], not before[i], before[i], chances[i], texts[i],
                       not before[i], chances[i]) for i, t in enumerate(tests)]
    after, new_scores, new_chances = run_tests(gguf, tokenizer, tests, table, count, base)
    shifts = _shift(scores, new_scores)
    results = []
    for i, test in enumerate(tests):
        why = _meets(test, after[i], new_chances[i])
        if not why and test.kind == "keep":
            if np.argmax(scores[i]) != np.argmax(new_scores[i]):
                why = "the next token changed"
            elif shifts[i] > max_shift:
                why = f"the prediction moved {shifts[i]:.2f} bits"
        results.append(Result(test, after[i], not why, why, new_chances[i], texts[i],
                              not before[i], chances[i], float(shifts[i])))
    return results


def _meets(test: Test, text: str, chance: float | None) -> str:
    """What is wrong with this continuation, or ""."""
    folded = text.casefold()
    for wrong in test.avoid:
        if wrong.casefold() in folded:
            return f"says {wrong!r}"
    if test.expect and not any(right.casefold() in folded for right in test.expect):
        return f"does not say {' or '.join(map(repr, test.expect))}"
    if chance is not None and chance <= 0.5:
        return f"{test.next!r} comes next with a probability of only {chance:.1%}"
    return ""


def meets_text(test: Test, text: str) -> str:
    """The same from the text alone: ``next`` must be what it begins with."""
    if test.next and not text.lstrip().startswith(test.next.strip()):
        return f"does not begin with {test.next!r}"
    return _meets(test, text, None)


def run_tests(gguf: "GGUFFile", tokenizer, tests: list[Test], table, count: int, base=None):
    """Every test's continuation, next-token scores and chance of its ``next``."""
    runner = BatchRunner(gguf, tokenizer, patch_table=table, keep_weights=True, base=base)
    prompts = [tokenizer.encode(test.prompt) for test in tests]
    written, scores = generate(runner, prompts, count)
    texts = [tokenizer.decode(ids) for ids in written]
    wanted = [i for i, test in enumerate(tests) if test.next]
    chances: list[float | None] = [None] * len(tests)
    if wanted:
        for i, chance in zip(wanted, _chances(
                runner, tokenizer, [(tests[i].prompt, prompts[i], tests[i].next)
                                    for i in wanted])):
            chances[i] = chance
    return texts, scores, chances


def sampled_rates(gguf: "GGUFFile", tokenizer, tests: list[Test], table, count: int,
                  sampler: "Sampler", samples: int, base=None) -> list[float]:
    """How often each test's text is as wanted when the tokens are drawn at random."""
    runner = BatchRunner(gguf, tokenizer, patch_table=table, keep_weights=True, base=base)
    written = sample(runner, [tokenizer.encode(t.prompt) for t in tests], count, sampler, samples)
    return [sum(not meets_text(test, tokenizer.decode(ids)) for ids in mine) / samples
            for test, mine in zip(tests, written)]


def _chances(runner: BatchRunner, tokenizer, asked: list[tuple[str, list[int], str]]
             ) -> list[float]:
    """The probability that each text comes right after its prompt."""
    full, starts = [], []
    for prompt, ids, text in asked:
        if hasattr(tokenizer, "encode_answer"):     # a chat turn: the answer starts afresh
            whole = tokenizer.encode_answer(prompt, text)
        else:
            space = "" if prompt[-1:].isspace() or text[:1].isspace() else " "
            whole = tokenizer.encode(prompt + space + text)
        same = 0                                # tokens the two have in common
        while same < min(len(ids), len(whole) - 1) and ids[same] == whole[same]:
            same += 1
        full.append(whole)
        starts.append(max(same, 1))
    ends = np.cumsum([len(ids) for ids in full])
    rows = [np.arange(end - len(ids) + start - 1, end - 1)
            for ids, end, start in zip(full, ends, starts)]
    kept = {}

    def keep(layer, _attention, _stream):
        if layer == runner.model.n_layers - 1:
            kept["states"] = runner.states[np.concatenate(rows)]
    runner.begin(full, scores=False, on_pass=keep)
    out, at = [], 0
    for ids, start, mine in zip(full, starts, rows):
        scores = runner.next_scores(kept["states"][at:at + len(mine)]).astype(np.float64)
        at += len(mine)
        scores -= scores.max(axis=1, keepdims=True)
        logs = scores - np.log(np.exp(scores).sum(axis=1, keepdims=True))
        out.append(float(np.exp(logs[np.arange(len(mine)), ids[start:]].sum())))
    return out
