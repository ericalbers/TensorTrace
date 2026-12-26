"""Commands for scripts and LLM agents: learn about a model, patch it, score it.

Every function returns plain data for JSON. The command line prints it; other
front ends can call the same functions. Heads and neurons are always named
``L16.H14`` and ``L18.N2549``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from tensortrace.gguf import GGUFFile

COMMANDS = ("ask", "contrast", "patch", "eval", "sweep", "search", "log", "explain", "survey",
            "look", "swap", "steer", "concepts", "circuit", "align", "merge")
_LONG = 300                 # characters of a continuation that are shown


class Session:
    """An open model. What was decoded or run once is kept for the next command."""

    def __init__(self, model: str | Path, tokenizer: str = "auto") -> None:
        self.gguf = GGUFFile(model)
        self._choice = tokenizer
        self._tokenizers: dict[bool, object] = {}
        self._base = None
        self._fingerprint = ""
        self._originals: dict[tuple, tuple] = {}
        self._surveys: dict[tuple, object] = {}
        self._concepts: dict[str, tuple] = {}

    def __enter__(self) -> "Session":
        return self

    def __exit__(self, *_exc) -> None:
        self.gguf.close()

    def tokenizer(self, chat: bool = False):
        from tensortrace.cli import _make_tokenizer
        from tensortrace.exec import ChatTokenizer

        if False not in self._tokenizers:
            self._tokenizers[False] = _make_tokenizer(
                self.gguf, str(self.gguf.path), self._choice)
        if chat and True not in self._tokenizers:
            self._tokenizers[True] = ChatTokenizer(self._tokenizers[False], self.gguf.metadata)
        return self._tokenizers[chat]

    @property
    def base(self):
        """The original weights, decoded as they are needed."""
        from tensortrace.exec import KeepingStepper

        if self._base is None:
            self._base = KeepingStepper(self.gguf, self.tokenizer(), max_kv=1)
        return self._base

    @property
    def fingerprint(self) -> str:
        from tensortrace.edits.recipe import fingerprint

        self._fingerprint = self._fingerprint or fingerprint(self.gguf)
        return self._fingerprint

    def original(self, tests: list, chat: bool, tokens: int):
        """The tests run without a patch."""
        from tensortrace.analysis.evaluate import run_tests

        key = (tuple(tests), chat, tokens)
        if key not in self._originals:
            if len(self._originals) >= 8:       # scores are large
                self._originals.pop(next(iter(self._originals)))
            self._originals[key] = run_tests(
                self.gguf, self.tokenizer(chat), tests, None, tokens, self.base)
        return self._originals[key]

    def stepper(self, table=None, chat: bool = False, max_kv: int | None = None):
        """A stepper that shares the decoded weights."""
        from tensortrace.exec import KeepingStepper

        more = {} if max_kv is None else {"max_kv": max_kv}
        return KeepingStepper(self.gguf, self.tokenizer(chat), patch_table=table,
                              base=self.base, **more)

    def survey(self, patch=None, table=None, own_words: str = ""):
        """What the parts of the model do; measured once per patch and word list."""
        from tensortrace.analysis import survey

        key = (json.dumps(patch.ops if patch is not None else []), own_words)
        if key not in self._surveys:
            if len(self._surveys) >= 4:
                self._surveys.pop(next(iter(self._surveys)))
            self._surveys[key] = survey(self.gguf, self.tokenizer(), table,
                                        own_words=own_words, base=self.base)
        return self._surveys[key]

    def concepts(self, folder: str, say=lambda text: None) -> tuple:
        """The concept set in ``folder`` (or beside the model) and its triggers."""
        from tensortrace.analysis.concepts import ConceptSet, find_set, known_triggers

        if folder not in self._concepts:
            model = self.base.model
            where = folder or find_set(self.gguf.path, model)
            if where is None:
                raise ValueError("no concept set for this model lies beside it; download one "
                                 "(manual, section 5.22) or name its folder with --set")
            found = ConceptSet(where)
            found.check(model)
            self._concepts[folder] = found, known_triggers(
                self.gguf, self.tokenizer(), found, progress=say,
                base=self.base)
        return self._concepts[folder]


# ------------------------------------------------------------------ the tools

@dataclass(frozen=True)
class Sampling:
    """Answers drawn at random, as asked for with ``--samples``."""

    samples: int
    temperature: float
    top_p: float
    seed: int

    def sampler(self):
        from tensortrace.exec import Sampler

        return Sampler(self.temperature, self.top_p, self.seed)

    def shown(self) -> dict:
        return {"samples": self.samples, "temperature": self.temperature, "top_p": self.top_p,
                "seed": self.seed}

    @classmethod
    def asked(cls, args: argparse.Namespace) -> "Sampling | None":
        given = [args.temperature, args.top_p, args.seed]
        if args.samples < 0 or args.samples > 1000:
            raise ValueError("--samples must be from 1 to 1000")
        if not args.samples:
            if any(value is not None for value in given):
                raise ValueError("--temperature, --top-p and --seed need --samples")
            return None
        out = cls(args.samples, *(usual if value is None else value
                                  for value, usual in zip(given, (1.0, 1.0, 0))))
        if out.temperature == 0:
            raise ValueError("at temperature 0 every sample is the same; leave out --samples")
        out.sampler()               # refuses what makes no sense
        return out


def ask(gguf: GGUFFile, tokenizer, prompts: list[str], table=None, tokens: int = 16,
        top: int = 5, base=None, sampling: "Sampling | None" = None) -> dict:
    """What the model says, and its likeliest next tokens."""
    from collections import Counter

    from tensortrace.exec.batch import BatchRunner, generate, sample

    runner = BatchRunner(gguf, tokenizer, patch_table=table, keep_weights=tokens > 1, base=base)
    written, scores = generate(runner, [tokenizer.encode(p) for p in prompts], max(tokens, 1))
    scores = scores.astype(np.float64)
    chances = np.exp(scores - scores.max(axis=1, keepdims=True))
    chances /= chances.sum(axis=1, keepdims=True)
    results = [
        {"prompt": prompt, "text": tokenizer.decode(ids) if tokens else "",
         "next": [{"token": tokenizer.decode([int(i)]), "p": round(float(row[i]), 4)}
                  for i in np.argsort(-row)[:top]]}
        for prompt, ids, row in zip(prompts, written, chances)]
    if sampling is None:
        return {"results": results}
    drawn = sample(runner, [tokenizer.encode(p) for p in prompts], max(tokens, 1),
                   sampling.sampler(), sampling.samples)
    for result, mine in zip(results, drawn):
        texts = Counter(tokenizer.decode(ids) for ids in mine)
        result["different_texts"] = len(texts)
        result["sampled"] = [{"text": text, "times": n} for text, n in texts.most_common(top)]
    return {**sampling.shown(), "results": results}


def contrast(gguf: GGUFFile, tokenizer, a: list[str], b: list[str], table=None,
             layer: int | None = None, top: int = 10, out: str = "", base=None) -> dict:
    """Which layer, heads and neurons separate prompts A from prompts B."""
    from tensortrace.analysis.surgeon import ENOUGH, find_writers, study
    from tensortrace.edits.recipe import Direction, check_layers, fingerprint, part_name
    from tensortrace.exec import ExecutionStepper

    stepper = ExecutionStepper(gguf, tokenizer, patch_table=table, max_kv=1)
    if layer is not None:
        check_layers([layer], stepper.model)
    found = study(gguf, tokenizer, a, b, table, base=base)
    layer = found.suggested if layer is None else layer
    writers = find_writers(found, stepper.read, stepper.model, layer, top)
    result: dict = {
        "layer": layer, "suggested_layer": found.suggested,
        "separation": round(float(found.gaps[layer]), 3),
        "held_out_accuracy": None if found.held_out is None
        else round(float(found.held_out[layer]), 3),
        "parts": [{"part": part_name(w.kind, w.layer, w.index), "share": round(w.share, 4),
                   "a": round(w.a, 3), "b": round(w.b, 3)} for w in writers],
        "separation_by_layer": [round(float(g), 3) for g in found.gaps],
    }
    if found.held_out is not None:
        result["held_out_by_layer"] = [round(float(h), 3) for h in found.held_out]
    if min(len(a), len(b)) < ENOUGH:
        result["warning"] = (f"with fewer than {ENOUGH} prompts per side this also holds topic "
                             "and wording and cannot be checked; use 10 or more similar pairs")
    elif len(a) < 10 or len(b) < 10:
        result["warning"] = "10 or more similar prompts per side work better"
    if out:
        layers = range(found.n_layers)
        Direction(np.stack([found.removable(n) for n in layers]),
                  np.stack([found.removable(n, keep_shared=False) for n in layers]),
                  layer, f"{len(a)} against {len(b)} prompts, e.g. {b[0][:40]!r}",
                  fingerprint(gguf), np.stack([found.gap(n) for n in layers])).save(out)
        result["saved"] = out
        result["next"] = f"tensortrace patch add PATCH --direction {out}"
    return result


def score(session: Session, tests: list, table=None, chat: bool = False, tokens: int = 16,
          max_shift: float = 0.5, everything: bool = False) -> dict:
    """Score a patch: did it change what it should, and nothing else?"""
    from tensortrace.analysis.evaluate import evaluate

    results = evaluate(session.gguf, session.tokenizer(chat), tests, table, tokens, max_shift,
                       session.base, session.original(tests, chat, tokens))
    summary: dict = {}
    total, before = 1.0, 1.0
    for kind in ("change", "keep"):
        mine = [r for r in results if r.test.kind == kind]
        if not mine:
            continue
        part = {"tests": len(mine), "passed": sum(r.passed for r in mine),
                "passed_before": sum(r.passed_before for r in mine)}
        total *= part["passed"] / len(mine)
        before *= part["passed_before"] / len(mine)
        asked = [r for r in mine if r.probability is not None]
        if asked:
            part["next_p_before"] = _mean(r.probability_before for r in asked)
            part["next_p"] = _mean(r.probability for r in asked)
        if table is not None:
            part["mean_shift_bits"] = _mean(r.shift for r in mine)
            part["worst_shift_bits"] = round(max(r.shift for r in mine), 3)
        summary[kind] = part

    def row(r) -> dict:
        shown = {"prompt": r.test.prompt, "kind": r.test.kind, "passed": r.passed}
        if r.why:
            shown["why"] = r.why
        shown["text"] = r.text[:_LONG]
        if table is not None:
            shown["text_before"] = r.text_before[:_LONG]
            shown["shift_bits"] = round(r.shift, 3)
        if r.probability is not None:
            shown["next_p"] = round(r.probability, 4)
            if table is not None:
                shown["next_p_before"] = round(r.probability_before, 4)
        return shown
    out = {"score": round(total, 3), "score_before": round(before, 3), **summary}
    if everything:
        out["tests"] = [row(r) for r in results]
    else:
        out["failed"] = [row(r) for r in results if not r.passed]
    return out


def sampled(session: Session, tests: list, table, chat: bool, tokens: int,
            sampling: Sampling) -> dict:
    """How often the texts are as wanted when the model does not always say the
    likeliest thing. Tests that ask nothing of the text are left out."""
    from tensortrace.analysis.evaluate import sampled_rates

    mine = [t for t in tests if t.expect or t.avoid or t.next]
    if not mine:
        raise ValueError("--samples needs tests with expect, avoid or next")

    def rates(edits) -> list[float]:
        return sampled_rates(session.gguf, session.tokenizer(chat), mine, edits, tokens,
                             sampling.sampler(), sampling.samples, session.base)
    now = rates(table)
    before = rates(None) if table is not None else now
    out = sampling.shown()
    for kind in ("change", "keep"):
        which = [i for i, t in enumerate(mine) if t.kind == kind]
        if which:
            out[kind] = {"tests": len(which), "rate": _mean(now[i] for i in which)}
            if table is not None:
                out[kind]["rate_before"] = _mean(before[i] for i in which)
    out["tests"] = [{"prompt": t.prompt, "kind": t.kind, "rate": round(now[i], 3),
                     **({"rate_before": round(before[i], 3)} if table is not None else {})}
                    for i, t in enumerate(mine)]
    if len(mine) < len(tests):
        out["left_out"] = len(tests) - len(mine)
    return out


def candidates(session: Session, start, model, scale: list[str], factors: list[float],
               together: bool, direction: str, found_at: list[int] | None,
               spans: list[list[int] | None], strengths: list[float]) -> list:
    """Patches to try: ``start`` with one more operation each."""
    from copy import copy

    from tensortrace.edits import Direction

    def fresh():
        patch = copy(start)
        patch.ops = list(start.ops)
        return patch
    out = []
    if scale:
        for parts in ([scale] if together else [[part] for part in dict.fromkeys(scale)]):
            for factor in factors:
                out.append(fresh())
                out[-1].add_scale(model, parts, factor)
        return out
    found = Direction.load(direction)
    for layer in found_at or [found.suggested]:
        for span in spans:
            for strength in strengths:
                out.append(fresh())
                out[-1].add_direction(model, found, layer, span, strength)
    return out


class _Scored:
    """Scores patches with one tests file. Those in its log are not run again."""

    def __init__(self, session: Session, tests_file: str, tests: list, chat: bool, tokens: int,
                 max_shift: float) -> None:
        from tensortrace.analysis.attempts import read_attempts, settings

        self.session, self.file, self.tests = session, tests_file, tests
        self.how = (chat, tokens, max_shift)
        self.used = settings(tests_file, session.fingerprint, *self.how)
        self.known = {entry["key"]: entry for entry in read_attempts(tests_file)}
        self.reused = 0

    def __call__(self, patch) -> tuple[int, dict]:
        """The patch's number in the log, and its result."""
        from tensortrace.analysis.attempts import add_attempt, attempt_key

        entry = self.known.get(attempt_key(patch.ops, self.used))
        if entry is not None:
            self.reused += 1
            return entry["id"], entry["result"]
        session = self.session
        result = _summary(score(session, self.tests, patch.table(session.gguf, session.base),
                                *self.how))
        return (add_attempt(self.file, patch.ops, self.used, _model(session, patch), result),
                result)


def search(session: Session, tests_file: str, tests: list, start, model, direction: str,
           trials: int = 30, min_keep: float = 0.8, chat: bool = False, tokens: int = 16,
           max_shift: float = 0.5, top: int = 5, check: list | None = None, out: str = "",
           say=None) -> dict:
    """Find the layer, strength and layers to change by itself."""
    from copy import copy

    from tensortrace.analysis.search import Setting, Trial, trade_offs
    from tensortrace.analysis.search import search as look_for
    from tensortrace.edits import Direction

    if not any(t.kind == "change" for t in tests):
        raise ValueError("the tests need at least one of kind change")
    found = Direction.load(direction)
    scored = _Scored(session, tests_file, tests, chat, tokens, max_shift)

    def made(setting: Setting):
        patch = copy(start)
        patch.ops = list(start.ops)
        patch.add_direction(model, found, setting.layer,
                            list(range(setting.first, setting.last + 1)), setting.strength)
        return patch
    count = 0

    def measure(setting: Setting) -> Trial:
        nonlocal count
        name, result = scored(made(setting))
        parts = {}
        for kind in ("change", "keep"):
            part = result.get(kind)
            parts[kind] = part["passed"] / part["tests"] if part else 1.0
            parts[kind + "_shift"] = part["mean_shift_bits"] if part else 0.0
        count += 1
        if say is not None:
            say(f"{count}/{trials}: score {result['score']} {setting}")
        return Trial(setting, **parts, note=(name, result))
    results = look_for(model.n_layers, found.suggested, measure, trials, min_keep,
                       lambda layer: float(np.linalg.norm(found.vectors[layer])) > 0)

    def row(trial: Trial) -> dict:
        s, (name, result) = trial.setting, trial.note
        return {"id": name, **_brief(result), "layer": s.layer, "strength": s.strength,
                "layers": f"{s.first}-{s.last}"}
    best = results[0]
    answer = {"tried": len(results), "already_in_log": scored.reused,
              "score_before": best.note[1]["score_before"], "best": row(best),
              "enough_kept": best.keep >= min_keep - 1e-9,
              "runners_up": [row(t) for t in results[1:top]],
              "trade_offs": [row(t) for t in trade_offs(results)]}
    patch = made(best.setting)
    if check:
        fresh = score(session, check, patch.table(session.gguf, session.base), chat, tokens,
                      max_shift)
        answer["check"] = {**_brief(fresh), "score_before": fresh["score_before"]}
    if out:
        patch.model_file = _model_path(session, out)
        patch.save(out)
        answer["patch"] = out
    else:
        answer["next"] = f"tensortrace log {tests_file} --restore {best.note[0]} --out best.json"
    return answer


def sweep(session: Session, tests_file: str, tests: list, patches: list, chat: bool = False,
          tokens: int = 16, max_shift: float = 0.5, top: int = 10, say=None) -> dict:
    """Score many patches, best first. Those in the log are not run again."""
    from tensortrace.analysis.attempts import rank
    from tensortrace.edits.recipe import describe_op

    scored = _Scored(session, tests_file, tests, chat, tokens, max_shift)
    rows = []
    for number, patch in enumerate(patches, 1):
        name, result = scored(patch)
        rows.append({"id": name, **_brief(result), "operation": describe_op(patch.ops[-1], short=True)})
        rows[-1]["_rank"] = rank(result)
        if say is not None:
            say(f"{number}/{len(patches)}: score {result['score']} {rows[-1]['operation']}")
    rows.sort(key=lambda row: row.pop("_rank"))
    return {"tried": len(rows), "already_in_log": scored.reused,
            "score_before": result["score_before"], "results": rows[:top],
            "next": f"tensortrace log {tests_file} --restore {rows[0]['id']} --out best.json"}


def show_log(tests_file: str, top: int = 10, recent: bool = False) -> dict:
    """The patches scored with these tests, best or latest first."""
    import hashlib

    from tensortrace.analysis.attempts import rank, read_attempts
    from tensortrace.edits.recipe import describe_op

    now = hashlib.sha256(Path(tests_file).read_bytes()).hexdigest()[:16]
    entries = read_attempts(tests_file)
    mine = list({e["key"]: e for e in entries if e["used"]["tests"] == now}.values())
    outdated = sum(e["used"]["tests"] != now for e in entries)
    mine.sort(key=lambda e: -e["id"] if recent else rank(e["result"]))
    out = {"attempts": len(mine), "results": [
        {"id": e["id"], "time": e["time"], **_brief(e["result"]), "model": e["model"]["name"],
         "chat": e["used"]["chat"], "tokens": e["used"]["tokens"],
         "operations": [describe_op(op, short=True) for op in e["ops"]]} for e in mine[:top]]}
    if outdated:
        out["note"] = (f"{outdated} attempts are not shown: the tests changed since, "
                       "so their scores do not compare")
    return out


def restore(tests_file: str, number: int, out: str, force: bool = False) -> dict:
    """Make a patch file from an attempt in the log."""
    import os

    from tensortrace.analysis.attempts import read_attempts
    from tensortrace.edits import Patch

    entry = next((e for e in read_attempts(tests_file) if e["id"] == number), None)
    if entry is None:
        raise ValueError(f"the log has no attempt {number}; tensortrace log lists them")
    _refuse_existing(out, force)
    model = entry["model"]
    try:
        file = Path(os.path.relpath(model["file"], Path(out).resolve().parent)).as_posix()
    except ValueError:                          # another drive on Windows
        file = model["file"]
    patch = Patch(model["name"], file, entry["used"]["model"], entry["ops"])
    patch.save(out)
    return show_patch(patch, out)


def explain(session: Session, prompt: str, table=None, chat: bool = False,
            token: str = "", against: str = "", at: int | None = None, top: int = 8) -> dict:
    """Which heads and neurons produced a prediction, checked by silencing each."""
    from tensortrace.edits.recipe import part_name
    from tensortrace.exec import Explainer, Recording, read_as_words

    stepper = session.stepper(table, chat)
    run = Recording.of_run(stepper, prompt)
    texts = [text for _, text in run.tokens]
    at = len(texts) - 1 if at is None else at
    if not 0 <= at < len(texts):
        raise ValueError(f"there is no token {at}; use 0-{len(texts) - 1}")
    scores = run.logits(at)
    wanted = _token(session, token, scores) if token else int(np.argmax(scores))
    other = _token(session, against, scores) if against else None
    if wanted == other:
        raise ValueError("the two words begin with the same token")
    found = Explainer(stepper).explain(run, at, parts=top, token=wanted, against=other)
    layers = run.passes(at)
    states = (run.streams(stepper).leaving(at) if stepper.model.streams else
              np.stack([layers[n].after for n in sorted(layers)]))
    ids, _ = read_as_words(stepper, states, 1)
    leads = len(ids)
    while leads and ids[leads - 1, 0] == wanted:
        leads -= 1

    def name(part) -> str:
        if part.kind == "embedding":
            return part.kind
        if part.kind in ("sequence", "experts"):
            return f"L{part.layer}.{part.kind}"
        return part_name(part.kind, part.layer, part.index)
    out = {"tokens": texts, "at": at, "token": found.text, "p": round(found.probability, 4)}
    if other is not None:
        out["against"] = session.tokenizer().decode([other])
        out["against_p"] = round(_chance(scores, other), 4)
    if leads < len(ids):
        out["leads_from_layer"] = leads
    out["score"] = round(found.score, 3)
    out["parts"] = [{"part": name(p), "amount": round(p.amount, 3)} for p in found.parts]
    _silence_each(session, stepper, run, at, wanted, other, found.parts, out["parts"], table)
    out["chain"] = []
    for part in found.chain:
        step: dict = {"part": name(part)}
        if part.source >= 0:
            step |= {"at": part.token, "copies_from": part.source, "text": texts[part.source]}
        else:
            step |= {"at": part.token, "text": texts[part.token]}
        out["chain"].append(step)
    return out


def _silence_each(session, stepper, run, at, wanted, other, parts, rows, table) -> None:
    """Add to each row what the prediction becomes without that part."""
    from tensortrace.edits import PatchTable, scale_parts
    from tensortrace.exec.batch import BatchRunner

    # What a layer reads does not depend on later ones: start at the part's own.
    passes = [run.passes(t) for t in range(at + 1)]
    for part, row in zip(parts, rows):
        if part.kind in ("embedding", "sequence"):
            continue
        without = table.surgeries_only() if table is not None else PatchTable()
        without.add_surgery(scale_parts(
            stepper.model, [(part.kind, part.layer, part.index)], 0.0))
        runner = BatchRunner(session.gguf, session.tokenizer(), without, base=session.base)
        runner.reset(1)
        if stepper.model.streams:
            wide = run.streams(stepper)
            streams = np.stack([wide.entering(t, part.layer) for t in range(at + 1)])
            runner.saw([i for i, _ in run.tokens[:at + 1]])
        else:
            streams = np.stack([layers[part.layer].before for layers in passes])
        streams = runner.through(streams, [0], [len(passes)], first=part.layer)
        scores = runner.next_scores(streams[-1:])[0]
        row["p_without"] = round(_chance(scores, wanted), 4)
        if other is not None:
            row["against_p_without"] = round(_chance(scores, other), 4)


def _chance(scores: np.ndarray, token: int) -> float:
    scores = scores.astype(np.float64)
    chances = np.exp(scores - scores.max())
    return float(chances[token] / chances.sum())


def _token(session: Session, text: str, scores: np.ndarray) -> int:
    """The first token of a word, with or without a space before it, whichever
    is likelier here."""
    tokenizer = session.tokenizer()
    encode = getattr(tokenizer, "encode_special", tokenizer.encode)
    choices = [encode(form)[0] for form in dict.fromkeys((text, " " + text.lstrip(" ")))
               if form and encode(form)]
    if not choices:
        raise ValueError(f"{text!r} is not a word")
    return int(max(choices, key=lambda i: scores[i]))


def show_survey(found, model, group: str = "", layers: list[int] | None = None,
                top: int = 10) -> dict:
    """What every layer does, or which parts respond to one group of words."""
    from tensortrace.analysis.roles import LOOKS
    from tensortrace.edits.recipe import part_name

    chosen = list(range(model.n_layers)) if layers is None else layers
    if group:
        names = dict.fromkeys(n.group for n in found.neurons)
        if group not in found.groups and group not in names:
            raise ValueError(f"no group {group!r}; use one of {', '.join(found.groups)}, or "
                             "give your own with --words")
        neurons = [n for n in found.neurons_of(group=group) if n.layer in chosen]
        out = {"group": group, "neurons_found": len(neurons),
               "neurons_by_layer": [sum(n.layer == layer for n in neurons) for layer in chosen],
               "neurons": [_neuron_row(n) for n in neurons[:top]]}
        if group in found.groups:
            tells = found.tells[:, :, found.groups.index(group)]
            order = sorted(((float(tells[layer, head]), layer, head) for layer in chosen
                            for head in found.heads_of(layer)), reverse=True)
            out["heads"] = [{"part": part_name("head", layer, head), "apart": round(value, 3)}
                            for value, layer, head in order[:top] if value > found.tells_bar]
        return out
    counts = found.counts().sum(axis=1)
    habits: dict[str, list] = {look: [] for look in LOOKS if look != "first"}
    resting = 0
    for layer in chosen:
        for head in found.heads_of(layer):
            look = found.main_look(layer, head)
            resting += look == "first"
            if look in habits:
                habits[look].append((float(found.looks[layer, head, LOOKS.index(look)]),
                                     part_name("head", layer, head)))
    return {
        "groups": found.groups,
        "chance": {"first_letter": round(found.chance[0], 3),
                   "word_group": round(found.chance[1], 3)},
        "layers": [{"layer": n, "first_letter": round(float(found.spelling[n + 1]), 2),
                    "word_group": round(float(found.meaning[n + 1]), 2),
                    "next_word_settled": round(float(found.settled[n + 1]), 2),
                    "group_neurons": int(counts[n])} for n in chosen],
        "heads_that_look_at": {look: [{"part": name, "share": round(share, 2)}
                                      for share, name in sorted(rows, reverse=True)[:top]]
                               for look, rows in habits.items()},
        "heads_resting_on_first_token": resting}


def _neuron_row(neuron) -> dict:
    from tensortrace.edits.recipe import part_name

    return {"part": part_name("ffn", neuron.layer, neuron.index),
            "apart": round(neuron.apart, 3), "words": neuron.words}


def look(session: Session, names: list[str], table=None, patch=None, chat: bool = False,
         prompt: str = "", own_words: str = "", top: int = 8) -> dict:
    """What single heads and neurons respond to, write, and do in a prompt."""
    from tensortrace.analysis.roles import LOOKS
    from tensortrace.edits.recipe import parse_part, part_name
    from tensortrace.exec import Recording
    from tensortrace.exec.experts import find_block
    from tensortrace.exec.ops import as_added, attention_shares

    stepper = session.stepper(table, chat)
    model = stepper.model
    parts = [parse_part(name, model) for name in names]
    found = session.survey(patch, table, own_words)
    run = Recording.of_run(stepper, prompt) if prompt else None
    texts = [text for _, text in run.tokens] if run is not None else []
    passes = [run.passes(t) for t in range(len(texts))] if run is not None else []
    out = []
    for kind, layer, index in parts:
        row: dict = {"part": part_name(kind, layer, index)}
        roles = model.layers[layer]
        if kind == "expert":
            row |= _expert_row(roles.blocks[index], found, layer, passes, texts, top)
        elif kind == "ffn":
            if roles.blocks:
                row["in"] = part_name("expert", layer, roles.blocks.index(
                    find_block(roles, index)))
            values = found.activity[:, layer, index].astype(np.float64)
            usual = float(np.median(values))    # one extreme word would pull the mean
            order = np.argsort(-np.abs(values - usual), kind="stable")
            row["words"] = {found.words[i]: round(float(values[i]), 2) for i in order[:top]}
            row["usual"] = round(usual, 2)
            special = [n for n in found.neurons if (n.layer, n.index) == (layer, index)]
            if special:
                row["prefers"] = {"group": special[0].group, "apart": round(special[0].apart, 3)}
            column = as_added(stepper.read, roles.ffn_post_norm,
                              stepper.read(roles.down, (slice(None), slice(index, index + 1))
                                           ).reshape(-1))
            # many neurons answer to a word by going far below zero
            sign = -1.0 if values[order[0]] < 0 else 1.0
            row["when"] = "negative" if sign < 0 else "positive"
            row |= _pushes(session, stepper, sign * column, top)
            if run is not None:
                active = [float(p[layer].neurons[index]) for p in passes]
                row["in_prompt"] = [{"at": t, "text": texts[t], "activation": round(active[t], 3)}
                                    for t in np.argsort(-np.abs(active))[:top].tolist()]
        else:
            row["looks_at"] = {key: round(float(share), 3)
                               for key, share in zip(LOOKS, found.looks[layer, index])}
            order = np.argsort(-found.tells[layer, index])
            row["tells_apart"] = {found.groups[g]: round(float(found.tells[layer, index, g]), 3)
                                  for g in order[:3]
                                  if found.tells[layer, index, g] > found.tells_bar}
            if run is not None:
                here = passes[-1][layer]
                share = attention_shares(here.attention[index])
                row["in_prompt"] = {
                    "at": len(texts) - 1, "attends_to": [
                        {"at": t, "text": texts[t], "share": round(float(share[t]), 3)}
                        for t in np.argsort(-share)[:5].tolist() if share[t] >= 0.01]}
                size = roles.head_dim
                columns = stepper.read(roles.attn_o)[:, index * size:(index + 1) * size]
                written = as_added(stepper.read, roles.attn_post_norm, columns @ here.mixed[index])
                row["in_prompt"] |= _pushes(session, stepper, written, top)
        out.append(row)
    return {"parts": out}


def _expert_row(block, found, layer: int, passes, texts, top: int) -> dict:
    """What makes the router pick an expert: words, and tokens of the prompt."""
    size = np.abs(found.activity[:, layer, block.span].astype(np.float32)).sum(axis=1)
    order = np.argsort(-size, kind="stable")
    row = {"expert": block.name(), "neurons": [block.start, block.start + block.width - 1],
           "picked_for": f"{np.count_nonzero(size)} of {len(size)} words",
           "words": [found.words[i] for i in order[:top] if size[i] > 0]}
    if passes:
        row["in_prompt"] = [{"at": t, "text": texts[t]} for t, p in enumerate(passes)
                            if p[layer].neurons[block.span].any()]
    return row


def swap(session: Session, source: str, target: str, table=None, chat: bool = False,
         token: str = "", against: str = "", top: int = 10) -> dict:
    """Copy activity between two prompts' runs: which parts cause the answer?"""
    from tensortrace.analysis.patching import patch_activity
    from tensortrace.edits.recipe import part_name
    from tensortrace.exec import BatchRunner

    tokenizer = session.tokenizer(chat)
    wanted = other = None
    if token or against:
        first = BatchRunner(session.gguf, tokenizer, table, base=session.base).begin(
            [tokenizer.encode(source), tokenizer.encode(target)])
        wanted, other = (_token(session, text, scores) if text else None
                         for text, scores in zip((token, against), first))
    found = patch_activity(session.gguf, tokenizer, source, target, wanted, other, table, top,
                           base=session.base)
    decode = tokenizer.decode
    out = {
        "answer": decode([found.wanted]), "instead_of": decode([found.other]),
        "p_in_source": round(found.chances[0], 4), "p_in_target": round(found.chances[1], 4),
        "parts": [{"part": part_name(e.kind, e.layer, e.index), "effect": round(e.effect, 3),
                   "p": round(e.chance, 4)} for e in found.parts],
        "all_neurons_of_layer": [round(float(e), 3) for e in found.mlps],
        "streams": [{"source_token": found.source[p], "target_token": found.target[q], "at": q,
                     "effect_after_layer": [round(float(e), 3) for e in found.stream[1:, i]]}
                    for i, (p, q) in enumerate(found.pairs)],
        "note": "effect: 0 changes nothing, 1 gives the source's full preference for the answer; "
                "p: probability of the answer in the target's run after copying only that part. "
                "Effects do not add up. Neurons were tried one by one in only a few layers.",
    }
    if found.unpaired:
        out["warning"] = (f"{found.unpaired} differing target tokens have no counterpart in the "
                          "source and were not tried; prompts of equal length work better")
    return out


def steer(session: Session, direction: str, prompts: list[str], layer: int | None,
          strengths: list[float], table=None, chat: bool = False, tokens: int = 24) -> dict:
    """What the model says while its stream is pushed toward prompts B."""
    from tensortrace.analysis import steering
    from tensortrace.edits import Direction

    found = Direction.load(direction)
    if found.gaps is None:
        raise ValueError(f"{direction} was made by an older version: run contrast again")
    if found.fingerprint != session.fingerprint:
        raise ValueError(f"{direction} was made with another model")
    layer = steering.usual_layer(len(found.gaps)) if layer is None else layer
    if not 0 <= layer < len(found.gaps):
        raise ValueError(f"layer {layer} does not exist; use 0-{len(found.gaps) - 1}")
    runs = steering.steer(session.gguf, session.tokenizer(chat), prompts, layer,
                          found.gaps[layer], strengths, max(tokens, 1), table, base=session.base)
    return {"layer": layer, "direction": found.source, "results": [
        {"strength": run.strength, "prompt": prompt, "text": text[:_LONG],
         "shift_bits": round(float(shift), 3)}
        for run in runs for prompt, text, shift in zip(prompts, run.texts, run.shifts)],
        "note": "strength 1 moves the state as far as from prompts A to prompts B, -1 the other "
                "way. The weights are unchanged, and patch export does not include steering."}


def concepts(session: Session, names: list[str], prompt: str = "", folder: str = "",
             factors: list[float] | None = None, at: int | None = None, layers=None,
             table=None, chat: bool = False, tokens: int = 12, top: int = 15,
             common: bool = False, a=(), b=(), out: str = "", say=lambda text: None) -> dict:
    """Which concepts are active in a prompt or separate prompts A from B, what
    they stand for, and what changing them does."""
    from tensortrace.analysis.concepts import (
        Turn, concept_name, favored, read_concepts, try_turns,
    )

    if a or b:
        if names or prompt or factors:
            raise ValueError("--a and --b compare prompts; leave out --prompt, --factor and names")
        return _separating(session, a, b, folder, table, chat, layers, top, out, say)
    if out:
        raise ValueError("--out needs --a and --b")
    if not names and not prompt:
        raise ValueError("give a --prompt, or --a and --b, or name concepts such as L20.C1234")
    if factors and not (names and prompt):
        raise ValueError("--factor needs concepts to change and a --prompt to test them on")
    found, triggers = session.concepts(folder, say)
    parts = [found.parse(name) for name in names]
    tokenizer = session.tokenizer(chat)
    stepper = session.stepper(table)

    def about(layer: int, index: int) -> dict:
        return {"concept": concept_name(layer, index),
                "words": {w: round(v, 2) for w, v in triggers.of(layer, index)},
                "active_for": round(float(triggers.share[layer, index]), 3)}

    def described(rows: list[dict], pairs: list[tuple[int, int]]) -> list[dict]:
        if pairs:
            writes = np.concatenate([found.writes(n, [i]) for n, i in pairs])
            for row, words in zip(rows, favored(stepper, writes)):
                row["raises"] = words
        return rows

    out: dict = {"set": found.folder.name}
    if parts:
        out["concepts"] = described([about(*part) for part in parts], parts)
    if prompt:
        run = read_concepts(session.gguf, tokenizer, found, prompt, table, base=session.base)
        last = len(run.tokens) - 1
        at = last if at is None else at
        if not 0 <= at <= last:
            raise ValueError(f"--at {at}: the prompt has tokens 0-{last}")
        for n in layers or []:
            if not 0 <= n < found.n_layers:
                raise ValueError(f"layer {n} does not exist; use 0-{found.n_layers - 1}")
        out["tokens"] = dict(enumerate(run.tokens))
        out["answer"], out["p"] = tokenizer.decode([run.answer]), round(run.chance, 4)
        fits = [run.fit(n) for n in range(found.n_layers)]
        out["explained"] = [round(f, 2) if np.isfinite(f) else None for f in fits]
        if parts:
            for row, (layer, index) in zip(out["concepts"], parts):
                row["in_prompt"] = {t: round(a.activity, 2) for t in range(last + 1)
                                    for a in run.active[t][layer] if a.index == index}
        else:
            every = run.strongest(at, 10 ** 6, layers)
            best = [a for a in every if common or not triggers.always_on(a.layer, a.index)][:top]
            rows = [about(a.layer, a.index) | {"activity": round(a.activity, 2),
                                               "size": round(a.size, 2),
                                               "push": round(a.push, 3)} for a in best]
            out["at"] = at
            if not common:
                out["always_on_left_out"] = sum(triggers.always_on(a.layer, a.index)
                                                for a in every)
            out["concepts"] = described(rows, [(a.layer, a.index) for a in best])
        out["note"] = ("words: sample words that activate the concept most, so names are guesses; "
                       "size: how much it writes at this token; push: what that adds directly to "
                       "the answer's score; explained: share of each layer's output that its "
                       "concepts account for (1 is all, the first token left out)")
    if factors:
        out["tests"] = []
        for factor in factors:
            result, = try_turns(session.gguf, tokenizer, found, [prompt],
                                [Turn(*part, factor) for part in parts], tokens, table,
                                base=session.base)
            if "before" not in out:
                out["before"] = {"text": result.texts[0][:_LONG], "top": _odds(result.likely[0])}
            out["tests"].append({"factor": factor, "text": result.texts[1][:_LONG],
                                 "p_answer": round(result.chances[1], 4),
                                 "top": _odds(result.likely[1])})
    return out


def _separating(session: Session, a, b, folder: str, table, chat: bool, layers, top: int,
                out: str, say) -> dict:
    """Concepts that prompts B activate and prompts A do not, or the reverse."""
    from tensortrace.analysis.concept_edits import separating
    from tensortrace.analysis.concepts import favored

    if not a or not b:
        raise ValueError("give both --a and --b")
    found, triggers = session.concepts(folder, say)
    rows = separating(session.gguf, session.tokenizer(chat), found, a, b, 10 ** 6, 0.5, table,
                      progress=say, base=session.base)
    rows = [s for s in rows if layers is None or s.layer in layers]
    best = rows[:max(top, 1)]
    raises = favored(session.stepper(table), np.concatenate(
        [found.writes(s.layer, [s.index]) for s in best])) if best else []
    result: dict = {"set": found.folder.name, "separate": len(rows), "concepts": [
        {"concept": s.name, "words": [w for w, _ in triggers.of(s.layer, s.index)],
         "raises": words, "active_in_a": round(s.a, 2), "active_in_b": round(s.b, 2),
         "writes_more_in_b": round(s.size, 2)} for s, words in zip(best, raises)]}
    if len(a) < 10 or len(b) < 10:
        result["warning"] = "10 or more similar prompts per side work better"
    if out:
        Path(out).write_text("".join(f"{s.name}\n" for s in best if s.size > 0),
                             encoding="utf-8")
        result["saved"] = out
        result["next"] = (f"tensortrace patch add PATCH --concepts @{out} --prompt @A.txt "
                          "--prompt @B.txt")
    return result


def _add_concepts(session: Session, patch, names: list[str], factor: float, prompts: list[str],
                  folder: str, chat: bool, say) -> dict:
    """Fit a change of concepts to the weights and add it to the patch."""
    from tensortrace.analysis.concept_edits import fit_change
    from tensortrace.analysis.concepts import Turn

    found, triggers = session.concepts(folder, say)
    turns = [Turn(*found.parse(name), factor) for name in read_prompts(names)]
    surgery, fits = fit_change(session.gguf, session.tokenizer(chat), session.tokenizer(), found,
                               triggers, turns, prompts, patch.table(session.gguf, session.base),
                               progress=say, base=session.base)
    patch.add_concepts(surgery, fits, found.folder.name)
    weak = [f.name for f in fits if f.weak]
    result: dict = {"fit": [{"concept": f.name, "examples": f.examples,
                             "follows": round(f.follows, 3) if np.isfinite(f.follows) else None}
                            for f in fits]}
    if weak:
        result["warning"] = (f"{len(weak)} of {len(fits)} are followed poorly, e.g. {weak[0]}: "
                             "the edit may do less there. Give more prompts in which they are active")
    return result


def circuit(session: Session, prompt: str, token: str = "", against: str = "", folder: str = "",
            table=None, chat: bool = False, top: int = 25, common: bool = False, out: str = "",
            say=lambda text: None) -> dict:
    """How a prompt's words lead to its answer, through concepts."""
    from tensortrace.analysis.circuit import trace_circuit
    from tensortrace.analysis.concepts import favored
    from tensortrace.exec import BatchRunner

    found, triggers = session.concepts(folder, say)
    tokenizer = session.tokenizer(chat)
    wanted = other = None
    if token or against:
        scores = BatchRunner(session.gguf, tokenizer, table, base=session.base).begin(
            [tokenizer.encode(prompt)])[0]
        wanted, other = (_token(session, text, scores) if text else None
                         for text in (token, against))
    drawn = trace_circuit(session.gguf, tokenizer, found, prompt, wanted, other, max(top, 1),
                          table, progress=say, base=session.base,
                          leave_out=(lambda layer, index: False) if common
                          else triggers.always_on)
    names = [f"{n.name}@{n.token}" if n.kind == "concept" else "answer" if n.kind == "answer"
             else f"word@{n.token}" if n.kind == "word" else f"L{n.layer}.unexplained@{n.token}"
             for n in drawn.nodes]
    parts = [n for n in drawn.nodes if n.kind == "concept"]
    raised = iter(favored(session.stepper(table), np.concatenate(
        [found.writes(n.layer, [n.index]) for n in parts])) if parts else [])
    rows = []
    for number, (name, n) in enumerate(zip(names, drawn.nodes)):
        row: dict = {"node": name}
        if n.kind == "concept":
            row |= {"words": [w for w, _ in triggers.of(n.layer, n.index)], "raises": next(raised),
                    "without": {"p": round(n.without, 4), "score_lost": round(n.real, 3)}}
        if n.kind != "answer":
            row |= {"influence": round(n.influence, 4), "push": round(n.push, 3)}
        fed = {names[e.source]: round(e.weight, 3) for e in drawn.into(number)}
        rows.append(row | ({"from": fed} if fed else {}))
    result = {"set": found.folder.name, "tokens": dict(enumerate(drawn.tokens)),
              "answer": tokenizer.decode([drawn.answer]), "p": round(drawn.chance, 4),
              "score": round(drawn.score, 3),
              "comes_from": {k: round(v, 3) for k, v in drawn.ends.items()}}
    if other is not None:
        result["against"] = tokenizer.decode([other])
    if out:
        _write_json(out, result | {"nodes": rows})
        result["out"] = out
    return result | {"nodes": rows, "note": (
        "node@token; without: measured by running the prompt with that concept off at that token, "
        "the number to trust; influence: share of the score that passes through a node; push: what "
        "it adds directly to the score; from: what each source adds to the node; words: sample "
        "words that activate a concept, so names are guesses; comes_from: how much of the score "
        "ends in words, in what concepts leave unexplained, or was not followed further")}


def _write_json(path: str, data: dict) -> None:
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def _odds(likely: list[tuple[str, float]]) -> list[dict]:
    return [{"text": text, "p": round(chance, 4)} for text, chance in likely]


def align(session: Session, other: str, own: str = "", text: str = "", count: int = 1500,
          top: int = 10, tokenizer: str = "auto", say=lambda text: None, base=None) -> dict:
    """How far another model's latent space maps onto this one's."""
    from tensortrace.analysis.common_ground import compare_models, read_both

    with Session(other, tokenizer) as second:
        a, b, words, groups, passages = read_both(
            session.gguf, second.gguf, session.tokenizer(), second.tokenizer(), own, text,
            count, progress=say, base=base)
        names = session.gguf.name, second.gguf.name
    found = compare_models(a, b, words, groups, passages, progress=say)

    def layer(depth: int):
        return "embedding" if depth == 0 else depth - 1
    best = found.best
    out: dict = {
        "a": names[0], "b": names[1], "compared": f"{len(words)} "
        + ("words of running text" if text else "words, each in a short sentence"),
        "best": {"a_layer": layer(best.depths[0]), "b_layer": layer(best.depths[1]),
                 "match": round(best.rate, 3), "match_by_spelling": round(found.spelling, 3),
                 "match_mixed_up": round(found.shuffled, 3),
                 "relations": round(float(found.relations[best.depths]), 3)},
        "layers": [{"a": layer(d), "b": layer(o), "match": round(rate, 3),
                    "match_by_spelling": round(spelled, 3),
                    "relations": round(float(found.relations[d, o]), 3)}
                   for d, (o, rate, spelled) in enumerate(zip(
                       found.path, found.path_rates, found.path_spelling))]}
    if found.occurrence is not None:
        out["best"] |= {"right_occurrence": round(found.occurrence[0], 3),
                        "right_occurrence_by_chance": round(found.occurrence[1], 3)}
    if any(groups):
        out["groups"] = [{"group": name, "words": size, "match": round(rate, 3)}
                         for name, size, rate in found.by_group()]
    out["hardest"] = [{"word": word, "rank": rank, "lands_on": near}
                      for word, rank, near in found.hardest(top)]
    return out


@contextmanager
def _parents(first, second, tokenizer: str, chat: bool = False):
    """Two models as the parents of a child."""
    from tensortrace.exec import ModelDesc
    from tensortrace.exec.child import Parent

    with Session(first, tokenizer) as a, Session(second, tokenizer) as b:
        for session in (a, b):
            if ModelDesc.from_gguf(session.gguf).is_moe:
                raise ValueError(f"{session.gguf.name} is a mixture-of-experts model; "
                                 "those cannot be merged yet")
        yield [Parent(s.gguf, s.tokenizer(), s.tokenizer(True) if chat else None)
               for s in (a, b)]


def merge(first: str, second: str, texts: list[str], out: str, method: str = "blend",
          writer: str = "auto", join: str = "", count: int = 45, force: bool = False,
          tokenizer: str = "auto", say=lambda text: None) -> dict:
    """Make a child of two models and compare it with both."""
    from tensortrace.analysis.merge import make_blend, make_stitch
    from tensortrace.exec.child import ChildFile

    _refuse_existing(out, force)
    if any(Path(out).exists() and Path(out).samefile(p) for p in (first, second, *texts)):
        raise ValueError("choose another name: that is one of the files it is made from")
    if not Path(out).resolve().parent.is_dir():
        raise ValueError(f"there is no folder {Path(out).resolve().parent}")
    if count < 6:
        raise ValueError("--count must be at least 6")
    at = _join(join)
    if method == "stitch" and writer == "a":
        raise ValueError("a stitch always writes in B's tokens; swap the two models instead")
    if method == "blend" and at:
        raise ValueError("--join is for --method stitch")
    read = {name: Path(name).read_text(encoding="utf-8") for name in texts}
    with _parents(first, second, tokenizer) as parents:
        about = [ChildFile.describe(p.gguf, out) for p in parents]
        # the file the child is written next to decides how its parents are found
        for mine, path in zip(about, (first, second)):
            mine["file"] = os.path.relpath(Path(path).resolve(), Path(out).resolve().parent)
        if method == "blend":
            child, wrote, rows, more = make_blend(
                *parents, read, count, None if writer == "auto" else "ab".index(writer),
                progress=say)
            saved = ChildFile("blend", about, wrote, {"gate": child.gate.weights})
        else:
            child, rows, more = make_stitch(*parents, read, count, at, progress=say)
            plan = child.translation
            saved = ChildFile("stitch", about, 1, {
                k: getattr(plan, k) for k in ("middle", "scale", "weights", "goal", "first")},
                plan.sources, plan.depth)
    listed = []
    for row in rows:
        item = {"text": row.name, "words_tested": row.words, "a": round(row.first, 3),
                "b": round(row.second, 3), "child": round(row.child, 3),
                "better_than_best_parent": round(row.gain, 4)}
        if method == "blend":
            item["listener_share"] = round(more["listener_share"][row.name], 3)
        else:
            item["b_without_a"] = round(more["without_first"][row.name], 3)
        listed.append(item)
    saved.report = {"bits_per_word": listed}
    saved.save(out)
    return show_child(saved, out)


def _join(text: str) -> tuple[int, int] | None:
    if not text:
        return None
    try:
        a, b = (int(part) for part in text.split(","))
    except ValueError:
        raise ValueError("--join takes two layers, such as 20,17") from None
    return a + 1, b + 1             # layers count from 0, depths are layers passed


def show_child(child, path: str) -> dict:
    out: dict = {"child": path, "method": child.method, "a": child.parents[0]["name"],
                 "b": child.parents[1]["name"], "writes_in_tokens_of": "ab"[child.writer]}
    if child.method == "stitch":
        out["joined"] = {"a_layers_read": [d - 1 for p, d in child.sources if p == 0],
                         "b_goes_on_after_layer": child.depth - 1}
    return out | child.report


def ask_child(child, parents, prompts: list[str], chat: bool, tokens: int, top: int) -> dict:
    results = []
    for prompt in prompts:
        said = child.write(prompt, max(tokens, 1), chat)
        words = child.writer if hasattr(child, "writer") else child.second
        item = {"prompt": prompt, "text": said["text"] if tokens else "",
                "next": [{"token": (words.vocabulary.texts[i] or b"<end>" if
                                    i != words.vocabulary.eos else b"<end>")
                          .decode("utf-8", errors="replace"), "p": round(float(said["first"][i]), 4)}
                         for i in np.argsort(-said["first"])[:top]]}
        if "listener_share" in said:
            item["listener_share"] = round(said["listener_share"], 3)
        if parents is not None:
            item |= {name: _alone(p, [prompt], chat, max(tokens, 1))[0]
                     for name, p in zip("ab", parents)}
        results.append(item)
    return {"results": results}


def _alone(parent, prompts: list[str], chat: bool, count: int) -> list[str]:
    from tensortrace.exec.batch import generate

    tokenizer = parent.chat if chat else parent.tokenizer
    written, _ = generate(parent.runner, [tokenizer.encode(p) for p in prompts], count)
    return [tokenizer.decode(ids) for ids in written]


def _check_child_tests(tests: list) -> None:
    unclear = [t.prompt for t in tests if not (t.expect or t.avoid or t.next)]
    if unclear:
        raise ValueError(f"the test {unclear[0]!r} needs expect, avoid or next: "
                         "a child has no original to be compared with")


def score_child(child, parents, tests: list, chat: bool, tokens: int,
                say=lambda text: None) -> dict:
    """How many tests the child passes, next to both parents."""
    from tensortrace.analysis.evaluate import meets_text

    _check_child_tests(tests)
    answers = {name: _alone(p, [t.prompt for t in tests], chat, tokens)
               for name, p in zip("ab", parents)}
    answers["child"] = []
    for n, test in enumerate(tests):
        if n % 5 == 0:
            say(f"test {n + 1} of {len(tests)}")
        answers["child"].append(child.write(test.prompt, tokens, chat)["text"])
    why = {who: [meets_text(t, text) for t, text in zip(tests, said)]
           for who, said in answers.items()}
    passed = {who: sum(not w for w in found) for who, found in why.items()}
    either = sum(not (a and b) for a, b in zip(why["a"], why["b"]))
    return {"tests": len(tests), "passed": passed, "passed_by_a_or_b": either,
            "results": [{"prompt": t.prompt, **{who: {
                "passed": not why[who][i], "text": answers[who][i][:_LONG]}
                for who in ("a", "b", "child")}} for i, t in enumerate(tests)]}


def average(first: str, second: str, out: str, shares: list[float], base: str = "",
            tests: list | None = None, texts: list[str] = (), chat: bool = False,
            tokens: int = 16, count: int = 45, force: bool = False, tokenizer: str = "auto",
            say=lambda text: None) -> dict:
    """Average the weights of two models of one design into a normal model file.

    With several ``shares``, each child is scored in memory and the best is written.
    """
    from tensortrace.analysis.average import UNRELATED, Average
    from tensortrace.analysis.evaluate import meets_text
    from tensortrace.analysis.merge import bits_per_word
    from tensortrace.exec.child import Parent
    from tensortrace.gguf.export import export_model

    _refuse_existing(out, force)
    sources = [first, second, *([base] if base else [])]
    if any(Path(out).exists() and Path(out).samefile(p) for p in (*sources, *texts)):
        raise ValueError("choose another name: that is one of the files it is made from")
    if not Path(out).resolve().parent.is_dir():
        raise ValueError(f"there is no folder {Path(out).resolve().parent}")
    most = 2 if base else 1
    if not shares or not all(0 < s <= most for s in shares):
        raise ValueError(f"--share must be above 0 and at most {most}")
    if len(shares) > 1 and not (tests or texts):
        raise ValueError("several shares need --tests or --text to choose between them")
    if tokens < 1 or count < 1:
        raise ValueError("--tokens and --count must be at least 1")
    _check_child_tests(tests or [])
    read = {name: Path(name).read_text(encoding="utf-8") for name in texts}
    if empty := [name for name, text in read.items() if not text.strip()]:
        raise ValueError(f"{empty[0]} is empty")

    def score(gguf, session: Session) -> tuple[dict, list[bool]]:
        """One model at a time, so that only its weights are in memory."""
        plain = session.tokenizer()
        model = Parent(gguf, plain, session.tokenizer(True) if chat else None)
        found: dict = {}
        passed: list[bool] = []
        if tests:
            said = _alone(model, [t.prompt for t in tests], chat, tokens)
            passed = [not meets_text(t, text) for t, text in zip(tests, said)]
            found["passed"] = sum(passed)
        if read:
            found["bits_per_word"] = {k: round(v, 3) for k, v in
                                      bits_per_word(model, read, count).items()}
        return found, passed

    with Session(first, tokenizer) as a, Session(second, tokenizer) as b:
        ancestor = GGUFFile(base) if base else None
        try:
            child = Average(a.gguf, b.gguf, shares[0], ancestor)
            say("comparing the weights")
            alike = child.likeness()
            if min(alike) < UNRELATED:
                raise ValueError(
                    f"these models have the same shape but are not relatives (likeness "
                    f"{min(alike):.2f}; fine-tunes of one model are near 1), so their average "
                    "would be noise. merge new can combine them")
            result: dict = {"child": out, "method": "average", "a": first, "b": second}
            if base:
                result["base"] = base
            result["likeness"] = {"b": round(alike[0], 3),
                                  **({"base": round(alike[1], 3)} if base else {})}
            if min(alike) < 0.9:
                result["warning"] = ("these models have drifted far apart; expect the child to "
                                     "be worse than both unless the scores say otherwise")
            if child.kept_tokens:
                result["tokens_only_in_a"] = child.kept_tokens
            best = child
            if tests or texts:
                say("scoring a")
                result["a_alone"], by_a = score(a.gguf, a)
                say("scoring b")
                result["b_alone"], by_b = score(b.gguf, b)
                if tests:
                    result["tests"] = len(tests)
                    result["passed_by_a_or_b"] = sum(x or y for x, y in zip(by_a, by_b))
                tried = []
                for share in shares:
                    say(f"scoring a share of {share:g}")
                    each = Average(a.gguf, b.gguf, share, ancestor)
                    tried.append(({"share": share, **score(each, a)[0]}, each))

                def rank(item) -> tuple:
                    found = item[0]
                    bits = sum(v / result["a_alone"]["bits_per_word"][k]
                               for k, v in found.get("bits_per_word", {}).items())
                    return -found.get("passed", 0), bits
                tried.sort(key=rank)
                result["tried"], best = [t[0] for t in tried], tried[0][1]
            result["share"] = best.share
            say("writing the child")
            how = (f"{Path(first).name} plus {best.share:g} of what {Path(second).name} learned "
                   f"since {Path(base).name}" if base else
                   f"{1 - best.share:g} {Path(first).name} and {best.share:g} "
                   f"{Path(second).name}")
            report = export_model(a.gguf, out, best.read, best.changed(),
                                  f"Averaged by TensorTrace: {how}.", name=Path(out).stem)
        finally:
            if ancestor is not None:
                ancestor.close()
    result["made_of"] = how
    result["megabytes"] = round(report.n_bytes / 1e6)
    result["rounding_error"] = round(report.error, 4)
    return result


def _merge(args: argparse.Namespace) -> dict:
    from tensortrace.exec.child import ChildFile

    def say(what: str) -> None:
        print(what, file=sys.stderr)
    if args.action == "new":
        return merge(args.a, args.b, args.text, args.out, args.method, args.writer, args.join,
                     args.count, args.force, args.tokenizer, say)
    if args.action == "average":
        from tensortrace.analysis.evaluate import load_tests
        return average(args.a, args.b, args.out, _numbers(args.share), args.base,
                       load_tests(args.tests) if args.tests else None, args.text, args.chat,
                       args.tokens, args.count, args.force, args.tokenizer, say)
    saved = ChildFile.load(args.child)
    if args.action == "show":
        return show_child(saved, args.child)
    if args.action == "ask":
        prompts = read_prompts(args.prompt)
    else:
        from tensortrace.analysis.evaluate import load_tests
        tests = load_tests(args.tests)
        if args.tokens < 1:
            raise ValueError("--tokens must be at least 1")
    if args.chat and saved.method == "stitch":
        raise ValueError("a stitched child reads plain text only; leave out --chat")
    with _parents(*saved.find_parents(args.child), args.tokenizer, args.chat) as parents:
        child = saved.build(parents)
        if args.action == "ask":
            return ask_child(child, parents if args.parents else None, prompts, args.chat,
                             args.tokens, args.top)
        return score_child(child, parents, tests, args.chat, args.tokens, say)


def _pushes(session: Session, stepper, vector: np.ndarray, top: int) -> dict:
    """The next words that adding a vector to the last stream favors directly."""
    model = stepper.model
    if model.streams:       # what the last mixing does with it depends on the other streams
        return {}
    scores = stepper.read(model.output or model.token_embd) @ (
        vector * stepper.read(model.output_norm))
    decode, order = session.tokenizer().decode, np.argsort(-scores)
    return {"raises": [decode([int(i)]) for i in order[:top]],
            "lowers": [decode([int(i)]) for i in order[::-1][:top]]}


def _model(session: Session, patch) -> dict:
    return {"name": patch.model_name, "file": str(session.gguf.path.resolve())}


def _model_path(session: Session, out: str) -> str:
    """The open model, as a patch file at ``out`` names it."""
    from tensortrace.edits import Patch

    return Patch.new(session.gguf, out).model_file


def _summary(result: dict) -> dict:
    return {k: v for k, v in result.items() if k not in ("failed", "tests", "sampled")}


def _brief(result: dict) -> dict:
    out = {"score": result["score"]}
    for kind in ("change", "keep"):
        if kind in result:
            out[kind] = f"{result[kind]['passed']}/{result[kind]['tests']}"
    if "next_p" in result.get("change", {}):
        out["next_p"] = result["change"]["next_p"]
    if "mean_shift_bits" in result.get("keep", {}):
        out["keep_shift_bits"] = result["keep"]["mean_shift_bits"]
    return out


def _refuse_existing(path: str, force: bool) -> None:
    if Path(path).exists() and not force:
        raise ValueError(f"{path} exists already; choose another name or pass --force")


def show_patch(patch, path: str) -> dict:
    from tensortrace.edits.recipe import describe_op

    return {"patch": path, "model": patch.model_name, "model_file": patch.model_file,
            "operations": [describe_op(op) for op in patch.ops]}


def export(gguf: GGUFFile, patch, out: str, force: bool = False, base=None) -> dict:
    """Write a patched copy of the model."""
    from tensortrace.exec import CharTokenizer, ExecutionStepper
    from tensortrace.gguf.export import export_model

    if not patch.ops:
        raise ValueError("the patch is empty: add an operation first")
    _refuse_existing(out, force)
    table = patch.table(gguf, base)
    stepper = ExecutionStepper(gguf, CharTokenizer(2), patch_table=table, max_kv=1)
    report = export_model(
        gguf, out, stepper.read, {n for s in table.surgeries for n in s.tensors},
        "Edited with TensorTrace: " + "; ".join(s.label for s in table.surgeries))
    formats = sorted({f"{a} to {b}" for a, b in report.stored_as.values() if a != b})
    return {"wrote": str(report.path), "bytes": report.n_bytes,
            "tensors_changed": len(report.changed), "formats_changed": formats,
            "rounding_error": round(report.error, 5)}


def _mean(values) -> float:
    return round(float(np.mean(list(values))), 4)


# ----------------------------------------------------------- the command line

def add_parsers(sub) -> None:
    """Add the commands to the ``tensortrace`` parser."""
    def running(parser, chat: bool = True) -> None:
        parser.add_argument("--patch", default="", help="use the model with this patch")
        if chat:
            parser.add_argument("--chat", action="store_true", help="send prompts as chat "
                                "messages (for instruction-tuned models)")
        parser.add_argument("--tokenizer", choices=("auto", "char", "llamacpp"), default="auto")

    def drawing(parser) -> None:
        parser.add_argument("--samples", type=int, default=0, metavar="N",
                            help="also draw N answers at random, to see how often each comes")
        parser.add_argument("--temperature", type=float, default=None, metavar="T",
                            help="for --samples: 1 (default) uses the model's own "
                                 "probabilities, less favors likely words")
        parser.add_argument("--top-p", type=float, default=None, metavar="P",
                            help="for --samples: only the likeliest tokens that together "
                                 "reach this probability (default: 1, all)")
        parser.add_argument("--seed", type=int, default=None,
                            help="for --samples: another number draws other answers (default: 0)")

    p = sub.add_parser("ask", help="JSON: what the model says and its likeliest next tokens")
    p.add_argument("model", help="path to a .gguf file")
    p.add_argument("--prompt", action="append", required=True, metavar="TEXT|@FILE",
                   help="repeatable; @FILE reads one prompt per line")
    p.add_argument("--tokens", type=int, default=16, help="tokens to write (0 = none)")
    p.add_argument("--top", type=int, default=5, help="next tokens to list")
    drawing(p)
    running(p)

    p = sub.add_parser("contrast", help="JSON: what separates prompts A from prompts B")
    p.add_argument("model", help="path to a .gguf file")
    p.add_argument("--a", action="append", required=True, metavar="TEXT|@FILE",
                   help="behavior to keep; repeatable; @FILE reads one prompt per line")
    p.add_argument("--b", action="append", required=True, metavar="TEXT|@FILE",
                   help="behavior to change")
    p.add_argument("--layer", type=int, default=None, help="look here, not at the best layer")
    p.add_argument("--top", type=int, default=10, help="heads and neurons to list")
    p.add_argument("--out", default="", metavar="FILE",
                   help="save the directions for patch add --direction, e.g. french.npz")
    running(p)

    def scoring(parser) -> None:
        parser.add_argument("model", help="path to a .gguf file")
        parser.add_argument("--tests", required=True, metavar="FILE",
                            help='JSON lines: {"prompt": .., "kind": "change"|"keep", '
                                 '"expect": .., "avoid": .., "next": ..}')
        parser.add_argument("--tokens", type=int, default=16, help="tokens to write per test")
        parser.add_argument("--max-shift", type=float, default=0.5, metavar="BITS",
                            help="how far a keep test's prediction may move")

    p = sub.add_parser("eval", help="JSON: score a patch on test prompts and log it")
    scoring(p)
    p.add_argument("--all", action="store_true", help="list every test, not only failed ones")
    drawing(p)
    running(p)

    p = sub.add_parser("search", help="JSON: find the best layer and strength for removing a "
                                      "direction, by itself")
    scoring(p)
    p.add_argument("--direction", required=True, metavar="FILE",
                   help="directions saved by contrast --out")
    p.add_argument("--trials", type=int, default=30, help="patches to try at most")
    p.add_argument("--min-keep", type=float, default=0.8, metavar="SHARE",
                   help="share of the keep tests that must still pass")
    p.add_argument("--check", default="", metavar="FILE",
                   help="other tests, to score the winner on: it was chosen by luck in part")
    p.add_argument("--out", default="", metavar="FILE", help="save the best as a patch file")
    p.add_argument("--force", action="store_true", help="for --out: replace an existing file")
    p.add_argument("--top", type=int, default=5, help="results to list")
    running(p)

    p = sub.add_parser("sweep", help="JSON: score many patches in one go, best first")
    scoring(p)
    what = p.add_mutually_exclusive_group(required=True)
    what.add_argument("--direction", metavar="FILE",
                      help="try removing the directions saved by contrast --out")
    what.add_argument("--scale", nargs="+", metavar="PART",
                      help="try each of these heads and neurons by itself, e.g. L16.H14 L18.N2549")
    p.add_argument("--layer", default="", metavar="A-B",
                   help="for --direction: layers whose direction to try, e.g. 18-24")
    p.add_argument("--layers", action="append", default=[], metavar="A-B",
                   help="for --direction: layers to change (default: all); repeat to try several")
    p.add_argument("--strength", default="1", metavar="S,S",
                   help="for --direction: strengths to try, e.g. 0.5,1,1.5 (write "
                        "--strength=-1,1 if the first is negative)")
    p.add_argument("--factor", default="0", metavar="F,F", help="for --scale: factors to try")
    p.add_argument("--together", action="store_true",
                   help="for --scale: change all the parts at once")
    p.add_argument("--limit", type=int, default=40, help="refuse to try more patches than this")
    p.add_argument("--top", type=int, default=10, help="results to list")
    running(p)

    p = sub.add_parser("log", help="JSON: list the patches scored so far, or restore one")
    p.add_argument("tests", help="the tests file they were scored with")
    p.add_argument("--top", type=int, default=10, help="attempts to list")
    p.add_argument("--recent", action="store_true", help="latest first, not best first")
    p.add_argument("--restore", type=int, default=None, metavar="ID",
                   help="write this attempt to a patch file")
    p.add_argument("--out", default="", metavar="FILE", help="for --restore: the patch file")
    p.add_argument("--force", action="store_true", help="for --restore: replace an existing file")

    p = sub.add_parser("explain", help="JSON: which heads and neurons produced a prediction")
    p.add_argument("model", help="path to a .gguf file")
    p.add_argument("--prompt", required=True, metavar="TEXT", help="one prompt")
    p.add_argument("--token", default="", metavar="WORD",
                   help="explain this next word (its first token), not the likeliest")
    p.add_argument("--against", default="", metavar="WORD",
                   help="explain why the word was preferred to this one")
    p.add_argument("--at", type=int, default=None, metavar="N",
                   help="explain the prediction after token N, from 0 (default: the last)")
    p.add_argument("--top", type=int, default=8, help="heads and neurons to list")
    running(p)

    def words(parser) -> None:
        parser.add_argument("--words", default="", metavar="FILE",
                            help="also test your own groups: lines of 'name: word, word, ...', "
                                 "12 or more words each")

    p = sub.add_parser("survey", help="JSON: what each layer, head and neuron mostly does")
    p.add_argument("model", help="path to a .gguf file")
    p.add_argument("--group", default="", metavar="NAME",
                   help="find the neurons and heads for one group of words, e.g. animals")
    p.add_argument("--layers", default="", metavar="A-B", help="only these layers")
    p.add_argument("--top", type=int, default=10, help="heads and neurons to list")
    words(p)
    running(p, chat=False)

    p = sub.add_parser("look", help="JSON: what single heads and neurons respond to and write")
    p.add_argument("model", help="path to a .gguf file")
    p.add_argument("parts", nargs="+", metavar="PART", help="e.g. L16.H14 L18.N2549")
    p.add_argument("--prompt", default="", metavar="TEXT", help="also show what they do here")
    p.add_argument("--top", type=int, default=8, help="words to list")
    words(p)
    running(p)

    p = sub.add_parser("swap", help="JSON: copy activity from one prompt's run into another's, "
                                    "to see which parts cause the answer (activation patching)")
    p.add_argument("model", help="path to a .gguf file")
    p.add_argument("--source", required=True, metavar="TEXT", help="prompt to copy from")
    p.add_argument("--target", required=True, metavar="TEXT",
                   help="prompt to copy into: the same but for a word or two")
    p.add_argument("--token", default="", metavar="WORD",
                   help="answer of the source (default: its likeliest next token)")
    p.add_argument("--against", default="", metavar="WORD",
                   help="answer of the target (default: its likeliest next token)")
    p.add_argument("--top", type=int, default=10, help="heads and neurons to list")
    running(p)

    p = sub.add_parser("steer", help="JSON: push the model toward prompts B while it writes, "
                                     "without changing its weights")
    p.add_argument("model", help="path to a .gguf file")
    p.add_argument("--direction", required=True, metavar="FILE",
                   help="directions saved by contrast --out")
    p.add_argument("--prompt", action="append", required=True, metavar="TEXT|@FILE",
                   help="repeatable; @FILE reads one prompt per line")
    p.add_argument("--layer", type=int, default=None,
                   help="push after this layer (default: a little before the middle)")
    p.add_argument("--strength", default="0,0.5,1,1.5", metavar="S,S",
                   help="strengths to try; 1 is the whole step from A to B (write "
                        "--strength=-1,1 if the first is negative)")
    p.add_argument("--tokens", type=int, default=24, help="tokens to write")
    running(p)

    p = sub.add_parser("concepts", help="JSON: the concepts active in a prompt, from a published "
                                        "concept set, and what changing them does")
    p.add_argument("model", help="path to a .gguf file")
    p.add_argument("names", nargs="*", default=[], metavar="CONCEPT",
                   help="look only at these, e.g. L20.C1234 (default: the strongest)")
    p.add_argument("--prompt", default="", metavar="TEXT", help="prompt to read")
    p.add_argument("--set", dest="set_folder", default="", metavar="FOLDER",
                   help="folder of the concept set (default: one beside the model that fits)")
    p.add_argument("--at", type=int, default=None, metavar="N",
                   help="token to list concepts for, counted from 0 (default: the last)")
    p.add_argument("--layers", default="", metavar="A-B", help="only these layers")
    p.add_argument("--a", action="append", default=[], metavar="TEXT|@FILE",
                   help="instead of --prompt: list the concepts that separate these prompts, "
                        "the behavior to keep, from those of --b; repeatable")
    p.add_argument("--b", action="append", default=[], metavar="TEXT|@FILE",
                   help="the behavior to change")
    p.add_argument("--out", default="", metavar="FILE",
                   help="for --a and --b: write the names of the listed concepts that are more "
                        "active in B, for patch add --concepts @FILE")
    p.add_argument("--force", action="store_true", help="replace the file if it exists")
    p.add_argument("--factor", default="", metavar="F,F",
                   help="answer the prompt with the named concepts multiplied by this; "
                        "0 switches them off")
    p.add_argument("--tokens", type=int, default=12, help="tokens to write with --factor")
    p.add_argument("--top", type=int, default=15, help="concepts to list")
    p.add_argument("--common", action="store_true",
                   help="also list concepts that are active for most words")
    running(p)

    p = sub.add_parser("circuit", help="JSON: how a prompt's words lead to its answer, through "
                                       "the concepts of a published set")
    p.add_argument("model", help="path to a .gguf file")
    p.add_argument("--prompt", required=True, metavar="TEXT", help="prompt to take apart")
    p.add_argument("--token", default="", metavar="WORD",
                   help="answer to explain (default: the likeliest)")
    p.add_argument("--against", default="", metavar="WORD",
                   help="explain why the answer is not this word")
    p.add_argument("--set", dest="set_folder", default="", metavar="FOLDER",
                   help="folder of the concept set (default: one beside the model that fits)")
    p.add_argument("--top", type=int, default=25, help="nodes to list")
    p.add_argument("--common", action="store_true",
                   help="also list concepts that are active for most words")
    p.add_argument("--out", default="", metavar="FILE", help="also write the circuit to this file")
    p.add_argument("--force", action="store_true", help="replace the file if it exists")
    running(p)

    p = sub.add_parser("patch", help="JSON: make, change, show and export patch files")
    todo = p.add_subparsers(dest="action", required=True)
    q = todo.add_parser("new", help="start an empty patch for a model")
    q.add_argument("model", help="path to a .gguf file")
    q.add_argument("patch", help="patch file to create, e.g. fix.json")
    q.add_argument("--force", action="store_true", help="replace an existing file")
    q = todo.add_parser("add", help="add one operation to a patch")
    q.add_argument("patch", help="patch file")
    what = q.add_mutually_exclusive_group(required=True)
    what.add_argument("--scale", nargs="+", metavar="PART",
                      help="multiply what heads or neurons write, e.g. L16.H14 L18.N2549")
    what.add_argument("--direction", metavar="FILE",
                      help="take out a direction saved by contrast --out")
    what.add_argument("--weights", metavar="TENSOR", help="change values of one tensor")
    what.add_argument("--concepts", nargs="+", metavar="CONCEPT|@FILE",
                      help="multiply concepts by --factor, e.g. L22.C76962, through the neurons "
                           "that drive them; needs --prompt")
    q.add_argument("--factor", type=float, default=0.0,
                   help="for --scale and --concepts: 0 silences (default), 2 doubles")
    q.add_argument("--prompt", action="append", default=[], metavar="TEXT|@FILE",
                   help="for --concepts: prompts in which they are active, and some in which "
                        "they are not; repeatable")
    q.add_argument("--set", dest="set_folder", default="", metavar="FOLDER",
                   help="for --concepts: folder of the concept set (default: one beside the "
                        "model that fits)")
    q.add_argument("--chat", action="store_true",
                   help="for --concepts: read the prompts as chat messages")
    q.add_argument("--tokenizer", choices=("auto", "char", "llamacpp"), default="auto")
    q.add_argument("--layer", type=int, default=None,
                   help="for --direction: use the one found at this layer")
    q.add_argument("--layers", default="", metavar="A-B",
                   help="for --direction: layers to change, e.g. 10-20,25 (default: all)")
    q.add_argument("--strength", type=float, default=1.0,
                   help="for --direction: 1 removes, 0.5 halves, negative boosts")
    q.add_argument("--embeddings", action="store_true",
                   help="for --direction: change the word vectors too")
    q.add_argument("--whole", action="store_true",
                   help="for --direction: also take out what the A prompts share (often breaks "
                        "the model)")
    q.add_argument("--index", nargs="+", default=[], metavar="I",
                   help="for --weights: numbers or start:stop, one per dimension")
    q.add_argument("--how", choices=("set", "add", "scale"), default="set")
    q.add_argument("--value", type=float, default=None, help="for --weights")
    q.add_argument("--model", default="", help="where the model is now, if it moved")
    q = todo.add_parser("undo", help="take back the last operation")
    q.add_argument("patch", help="patch file")
    q = todo.add_parser("show", help="list a patch's operations")
    q.add_argument("patch", help="patch file")
    q = todo.add_parser("export", help="write a patched copy of the model")
    q.add_argument("patch", help="patch file")
    q.add_argument("out", help=".gguf file to write")
    q.add_argument("--model", default="", help="where the model is now, if it moved")
    q.add_argument("--force", action="store_true", help="replace an existing file")


    p = sub.add_parser("align", help="JSON: how far two models' latent spaces map onto each "
                                     "other, layer by layer")
    p.add_argument("model", help="path to a .gguf file")
    p.add_argument("other", help="the second model, of any size and family")
    p.add_argument("--text", default="", metavar="FILE",
                   help="compare them on this running text (300 words or more), not on single "
                        "words; shows whether they also use context alike")
    p.add_argument("--words", default="", metavar="FILE",
                   help="add your own words: lines of 'group: word, word, ...'")
    p.add_argument("--count", type=int, default=1500, help="single words to compare")
    p.add_argument("--top", type=int, default=10, help="badly matched words to list")
    p.add_argument("--tokenizer", choices=("auto", "char", "llamacpp"), default="auto")

    p = sub.add_parser("merge", help="JSON: make a child of two models, try it and score it")
    todo = p.add_subparsers(dest="action", required=True)
    q = todo.add_parser("new", help="make a child of two models and compare it with both")
    q.add_argument("a", help="path to the first .gguf file")
    q.add_argument("b", help="the second model, of any size and family")
    q.add_argument("--text", action="append", required=True, metavar="FILE",
                   help="sample text of what the child should be good at (450 words or more); "
                        "repeat it for every skill")
    q.add_argument("--out", required=True, help="file for the child, such as child.npz")
    q.add_argument("--method", choices=("blend", "stitch"), default="blend",
                   help="blend: both models predict and a small gate mixes them; stitch: A's "
                        "early layers feed B's late layers (an experiment)")
    q.add_argument("--writer", choices=("auto", "a", "b"), default="auto",
                   help="blend: whose tokens the child writes; auto tries both")
    q.add_argument("--join", default="", metavar="A,B",
                   help="stitch: read A after this layer and go on in B after that one")
    q.add_argument("--count", type=int, default=45,
                   help="passages of 75 words to use of each text; a third are held back "
                        "for the comparison")
    q.add_argument("--force", action="store_true", help="replace an existing file")
    v = todo.add_parser("average", help="average two fine-tunes of one model into a normal "
                                        ".gguf file")
    v.add_argument("a", help="path to the first .gguf file; the child keeps its tokens, "
                             "settings and formats")
    v.add_argument("b", help="a model of the same design, trained from the same ancestor")
    v.add_argument("--out", required=True, help="the .gguf file to write")
    v.add_argument("--base", default="", metavar="FILE",
                   help="the model both were trained from: then what B learned since is added "
                        "to A")
    v.add_argument("--share", default="0.5", metavar="S[,S..]",
                   help="how much of B: 0.5 is halfway from A to B, or with --base half of what "
                        "B learned; several are scored and the best is written")
    v.add_argument("--tests", default="", metavar="FILE",
                   help='score A, B and the child: JSON lines {"prompt": .., "expect": .., '
                        '"avoid": ..}')
    v.add_argument("--text", action="append", default=[], metavar="FILE",
                   help="score them on how well they predict this text; repeatable")
    v.add_argument("--chat", action="store_true", help="send the tests as chat messages")
    v.add_argument("--tokens", type=int, default=16, help="tokens to write per test")
    v.add_argument("--count", type=int, default=45, help="passages of 75 words to use of each text")
    v.add_argument("--force", action="store_true", help="replace an existing file")
    r = todo.add_parser("ask", help="what the child says")
    r.add_argument("child", help="file made by merge new")
    r.add_argument("--prompt", action="append", required=True, metavar="TEXT|@FILE",
                   help="repeatable; @FILE reads one prompt per line")
    r.add_argument("--tokens", type=int, default=16, help="tokens to write (0 = none)")
    r.add_argument("--top", type=int, default=5, help="next tokens to list")
    r.add_argument("--parents", action="store_true", help="also show what each parent says")
    s = todo.add_parser("eval", help="how many tests the child passes, next to both parents")
    s.add_argument("child", help="file made by merge new")
    s.add_argument("--tests", required=True, metavar="FILE",
                   help='JSON lines: {"prompt": .., "expect": .., "avoid": ..}')
    s.add_argument("--tokens", type=int, default=16, help="tokens to write per test")
    for each in (r, s):
        each.add_argument("--chat", action="store_true", help="send prompts as chat messages "
                          "(if both parents are instruction-tuned)")
    t = todo.add_parser("show", help="how a child was made and how it compared")
    t.add_argument("child", help="file made by merge new")
    for each in (q, v, r, s):
        each.add_argument("--tokenizer", choices=("auto", "char", "llamacpp"), default="auto")


def read_prompts(given: list[str]) -> list[str]:
    """Texts as they are; ``@file`` stands for the lines of a file."""
    from tensortrace.analysis.surgeon import split_prompts

    out: list[str] = []
    for item in given:
        out += (split_prompts(Path(item[1:]).read_text(encoding="utf-8"))
                if item.startswith("@") else [item])
    if not out or not all(out):
        raise ValueError("a prompt is empty")
    return out


def _layers(text: str) -> list[int] | None:
    if not text.strip():
        return None
    out: list[int] = []
    for part in text.split(","):
        first, dash, last = part.strip().partition("-")
        if not first.isdigit() or (dash and not last.isdigit()):
            raise ValueError(f"cannot read the layers {text!r}; write 10-20,25")
        found = range(int(first), int(last or first) + 1)
        if not found:
            raise ValueError(f"the layers {part.strip()} run backwards")
        out += found
    return sorted(set(out))


def _numbers(text: str) -> list[float]:
    try:
        return list(dict.fromkeys(float(part) for part in text.split(",")))
    except ValueError:
        raise ValueError(f"cannot read the numbers {text!r}; write 0.5,1,1.5") from None


def run(args: argparse.Namespace) -> int:
    """Carry out a parsed command. Standard output is always one JSON object."""
    try:
        result, code = perform(args), 0
    except ERRORS as exc:
        result, code = {"error": error_text(exc)}, 2
    print(json.dumps(result, ensure_ascii=False, indent=2 if sys.stdout.isatty() else None))
    return code


#: What a wrong input can raise; anything else is a bug in TensorTrace.
ERRORS = (KeyError, ValueError, IndexError, NotImplementedError, OSError, ImportError)


def error_text(exc: Exception) -> str:
    return str(exc.args[0] if isinstance(exc, KeyError) and exc.args else exc)


def perform(args: argparse.Namespace, session: Session | None = None) -> dict:
    """Carry out a command, with the model in ``session`` if one is open."""
    if getattr(args, "tokens", 0) < 0 or getattr(args, "top", 1) < 1:
        raise ValueError("--tokens cannot be negative and --top must be at least 1")
    if args.command == "patch":
        return _patch(args, session)
    if args.command == "merge":
        return _merge(args)
    if args.command == "align":
        if args.text and args.words:
            raise ValueError("give either --text or --words")
        own, text = (Path(name).read_text(encoding="utf-8") if name else ""
                     for name in (args.words, args.text))
        if args.text and not text.strip():
            raise ValueError(f"{args.text} is empty")
        with _opened(session, args.model, args.tokenizer) as first:
            return align(first, args.other, own, text, args.count, args.top, args.tokenizer,
                         lambda what: print(what, file=sys.stderr),
                         session.base if session is not None else None)
    if args.command == "log":
        if args.restore is None:
            return show_log(args.tests, args.top, args.recent)
        if not args.out:
            raise ValueError("--restore needs --out")
        return restore(args.tests, args.restore, args.out, args.force)
    return _run(args, session)


@contextmanager
def _opened(session: Session | None, model, tokenizer: str = "auto"):
    """The open session, or one that lasts for this command."""
    if session is not None:
        yield session
    else:
        with Session(model, tokenizer) as own:
            yield own


def _run(args: argparse.Namespace, session: Session | None) -> dict:
    from tensortrace.edits import Patch
    from tensortrace.edits.recipe import check_layers
    from tensortrace.exec import ModelDesc

    # anything wrong with the input should show before the model is loaded
    if args.command in ("ask", "steer"):
        prompts = read_prompts(args.prompt)
        sampling = Sampling.asked(args) if args.command == "ask" else None
        strengths = _numbers(args.strength) if args.command == "steer" else []
    elif args.command == "swap":
        if not args.source or not args.target:
            raise ValueError("a prompt is empty")
    elif args.command == "concepts":
        factors = _numbers(args.factor) if args.factor else []
        layers = _layers(args.layers) if args.layers else None
        a, b = (read_prompts(side) if side else [] for side in (args.a, args.b))
        if args.out:
            _refuse_existing(args.out, args.force)
    elif args.command == "circuit":
        if not args.prompt:
            raise ValueError("the prompt is empty")
        if args.out:
            _refuse_existing(args.out, args.force)
    elif args.command == "contrast":
        a, b = read_prompts(args.a), read_prompts(args.b)
    elif args.command in ("explain", "survey", "look"):
        if args.command == "explain" and not args.prompt:
            raise ValueError("the prompt is empty")
        own = (Path(args.words).read_text(encoding="utf-8")
               if getattr(args, "words", "") else "")
        layers = _layers(args.layers) if args.command == "survey" else None
    else:
        from tensortrace.analysis.evaluate import load_tests
        tests = load_tests(args.tests)
        sampling = Sampling.asked(args) if args.command == "eval" else None
    if args.command == "search":
        check = load_tests(args.check) if args.check else None
        if args.out:
            _refuse_existing(args.out, args.force)
    if args.command == "sweep":
        found_at, strengths = _layers(args.layer), _numbers(args.strength)
        factors, spans = _numbers(args.factor), [_layers(text) for text in args.layers] or [None]
    patch = Patch.load(args.patch) if args.patch else None
    with _opened(session, args.model, args.tokenizer) as session:
        gguf = session.gguf
        if args.command in ("sweep", "search"):
            if patch is None:
                patch = Patch.new(gguf, "patch.json")
            patch.check_model(gguf)
        if args.command == "search":
            return search(session, args.tests, tests, patch, ModelDesc.from_gguf(gguf),
                          args.direction, args.trials, args.min_keep, args.chat, args.tokens,
                          args.max_shift, args.top, check, args.out,
                          lambda text: print(text, file=sys.stderr))
        if args.command == "sweep":
            patches = candidates(session, patch, ModelDesc.from_gguf(gguf), args.scale or [],
                                 factors, args.together, args.direction, found_at, spans,
                                 strengths)
            if len(patches) > args.limit:
                raise ValueError(f"that is {len(patches)} patches; try fewer, or raise "
                                 f"--limit (now {args.limit})")
            return sweep(session, args.tests, tests, patches, args.chat, args.tokens,
                         args.max_shift, args.top, lambda text: print(text, file=sys.stderr))
        table = patch.table(gguf, session.base) if patch is not None else None
        if args.command == "explain":
            return explain(session, args.prompt, table, args.chat, args.token, args.against,
                           args.at, args.top)
        if args.command == "survey":
            model = ModelDesc.from_gguf(gguf)
            check_layers(layers or [], model)
            return show_survey(session.survey(patch, table, own), model, args.group, layers,
                               args.top)
        if args.command == "look":
            return look(session, args.parts, table, patch, args.chat, args.prompt, own, args.top)
        if args.command == "swap":
            return swap(session, args.source, args.target, table, args.chat, args.token,
                        args.against, args.top)
        if args.command == "concepts":
            return concepts(session, args.names, args.prompt, args.set_folder, factors, args.at,
                            layers, table, args.chat, args.tokens, args.top, args.common, a, b,
                            args.out,
                            lambda text: print(text, file=sys.stderr))
        if args.command == "circuit":
            return circuit(session, args.prompt, args.token, args.against, args.set_folder, table,
                           args.chat, args.top, args.common, args.out,
                           lambda text: print(text, file=sys.stderr))
        if args.command == "steer":
            return steer(session, args.direction, prompts, args.layer, strengths, table,
                         args.chat, args.tokens)
        tokenizer = session.tokenizer(args.chat)
        if args.command == "ask":
            return ask(gguf, tokenizer, prompts, table, args.tokens, args.top, session.base,
                       sampling)
        if args.command == "contrast":
            return contrast(gguf, tokenizer, a, b, table, args.layer, args.top, args.out,
                            session.base)
        result = score(session, tests, table, args.chat, args.tokens, args.max_shift, args.all)
        if sampling is not None:
            result["sampled"] = sampled(session, tests, table, args.chat, args.tokens, sampling)
        if patch is not None:
            from tensortrace.analysis.attempts import add_attempt, settings
            result["id"] = add_attempt(
                args.tests, patch.ops, settings(args.tests, session.fingerprint, args.chat,
                                                args.tokens, args.max_shift),
                _model(session, patch), _summary(result))
        return result


def _patch(args: argparse.Namespace, session: Session | None) -> dict:
    from tensortrace.cli import _parse_index
    from tensortrace.edits import Direction, Patch
    from tensortrace.exec import ModelDesc

    path = args.patch
    if args.action == "new":
        _refuse_existing(path, args.force)
        with _opened(session, args.model) as opened:
            gguf = opened.gguf
            if Path(path).exists() and Path(path).samefile(gguf.path):
                raise ValueError("choose another name: that is the model itself")
            patch = Patch.new(gguf, path)
        patch.save(path)
        return show_patch(patch, path)
    patch = Patch.load(path)
    if args.action == "show":
        return show_patch(patch, path)
    if args.action == "undo":
        if not patch.ops:
            raise ValueError("the patch is empty")
        patch.ops.pop()
        patch.save(path)
        return show_patch(patch, path)
    more: dict = {}
    prompts = []
    if args.action == "add" and args.concepts:
        if not args.prompt:
            raise ValueError("--concepts needs --prompt: texts in which these concepts are active")
        prompts = read_prompts(args.prompt)
    moved = getattr(args, "model", "")
    with _opened(session, moved or (session is None and patch.find_model(path)),
                 getattr(args, "tokenizer", "auto")) as opened:
        gguf = opened.gguf
        patch.check_model(gguf)
        if args.action == "export":
            return export(gguf, patch, args.out, args.force, opened.base if session else None)
        if args.scale:
            patch.add_scale(ModelDesc.from_gguf(gguf), args.scale, args.factor)
        elif args.concepts:
            more = _add_concepts(opened, patch, args.concepts, args.factor, prompts,
                                 args.set_folder, args.chat,
                                 lambda text: print(text, file=sys.stderr))
        elif args.direction:
            patch.add_direction(ModelDesc.from_gguf(gguf), Direction.load(args.direction),
                                args.layer, _layers(args.layers), args.strength,
                                args.embeddings, args.whole)
        else:
            if args.value is None:
                raise ValueError("--weights needs --value")
            patch.add_weights(gguf, args.weights, _parse_index(args.index), args.how, args.value)
        if moved:
            patch.model_file = Patch.new(gguf, path).model_file
    patch.save(path)
    return show_patch(patch, path) | more
