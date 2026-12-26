"""Score patches on test prompts, try many of them, and keep a log."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from tensortrace.tools.base import (
    LONG, Session, open_model, open_patched, read_layers, read_numbers, refuse_existing,
    rounded_mean, run_options, say,
)
from tensortrace.tools.patch import show_patch
from tensortrace.tools.sampling import Sampling, draw_options


def score_options(parser) -> None:
    parser.add_argument("model", help="path to a .gguf file")
    parser.add_argument("--tests", required=True, metavar="FILE",
                        help='JSON lines: {"prompt": .., "kind": "change"|"keep", '
                             '"expect": .., "avoid": .., "next": ..}')
    parser.add_argument("--tokens", type=int, default=16, help="tokens to write per test")
    parser.add_argument("--max-shift", type=float, default=0.5, metavar="BITS",
                        help="how far a keep test's prediction may move")


def add_eval(sub) -> None:
    p = sub.add_parser("eval", help="JSON: score a patch on test prompts and log it")
    score_options(p)
    p.add_argument("--all", action="store_true", help="list every test, not only failed ones")
    draw_options(p)
    run_options(p)


def run_eval(args: argparse.Namespace, session: Session | None) -> dict:
    from tensortrace.analysis.attempts import add_attempt, settings
    from tensortrace.analysis.evaluate import load_tests

    tests, sampling = load_tests(args.tests), Sampling.asked(args)
    with open_patched(args, session) as (session, patch, table):
        result = score(session, tests, table, args.chat, args.tokens, args.max_shift, args.all)
        if sampling is not None:
            result["sampled"] = sampled(session, tests, table, args.chat, args.tokens, sampling)
        if patch is not None:
            result["id"] = add_attempt(
                args.tests, patch.ops, settings(args.tests, session.fingerprint, args.chat,
                                                args.tokens, args.max_shift),
                model_names(session, patch), _summary(result))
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
            part["next_p_before"] = rounded_mean(r.probability_before for r in asked)
            part["next_p"] = rounded_mean(r.probability for r in asked)
        if table is not None:
            part["mean_shift_bits"] = rounded_mean(r.shift for r in mine)
            part["worst_shift_bits"] = round(max(r.shift for r in mine), 3)
        summary[kind] = part

    def row(r) -> dict:
        shown = {"prompt": r.test.prompt, "kind": r.test.kind, "passed": r.passed}
        if r.why:
            shown["why"] = r.why
        shown["text"] = r.text[:LONG]
        if table is not None:
            shown["text_before"] = r.text_before[:LONG]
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
            out[kind] = {"tests": len(which), "rate": rounded_mean(now[i] for i in which)}
            if table is not None:
                out[kind]["rate_before"] = rounded_mean(before[i] for i in which)
    out["tests"] = [{"prompt": t.prompt, "kind": t.kind, "rate": round(now[i], 3),
                     **({"rate_before": round(before[i], 3)} if table is not None else {})}
                    for i, t in enumerate(mine)]
    if len(mine) < len(tests):
        out["left_out"] = len(tests) - len(mine)
    return out


def add_search(sub) -> None:
    p = sub.add_parser("search", help="JSON: find the best layer and strength for removing a "
                                      "direction, by itself")
    score_options(p)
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
    run_options(p)


@contextmanager
def _open_start(args: argparse.Namespace, session: Session | None):
    """The model, and the patch that every try adds to: the one given or an empty one."""
    from tensortrace.edits import Patch

    patch = Patch.load(args.patch) if args.patch else None
    with open_model(session, args.model, args.tokenizer) as session:
        if patch is None:
            patch = Patch.new(session.gguf, "patch.json")
        patch.check_model(session.gguf)
        yield session, patch


def run_search(args: argparse.Namespace, session: Session | None) -> dict:
    from tensortrace.analysis.evaluate import load_tests
    from tensortrace.exec import ModelDesc

    tests = load_tests(args.tests)
    check = load_tests(args.check) if args.check else None
    if args.out:
        refuse_existing(args.out, args.force)
    with _open_start(args, session) as (session, patch):
        return search(session, args.tests, tests, patch, ModelDesc.from_gguf(session.gguf),
                      args.direction, args.trials, args.min_keep, args.chat, args.tokens,
                      args.max_shift, args.top, check, args.out, say)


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


def add_sweep(sub) -> None:
    p = sub.add_parser("sweep", help="JSON: score many patches in one go, best first")
    score_options(p)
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
    run_options(p)


def run_sweep(args: argparse.Namespace, session: Session | None) -> dict:
    from tensortrace.analysis.evaluate import load_tests
    from tensortrace.exec import ModelDesc

    tests = load_tests(args.tests)
    found_at, strengths = read_layers(args.layer), read_numbers(args.strength)
    factors, spans = read_numbers(args.factor), [read_layers(text) for text in args.layers] or [None]
    with _open_start(args, session) as (session, patch):
        patches = candidates(session, patch, ModelDesc.from_gguf(session.gguf), args.scale or [],
                             factors, args.together, args.direction, found_at, spans, strengths)
        if len(patches) > args.limit:
            raise ValueError(f"that is {len(patches)} patches; try fewer, or raise "
                             f"--limit (now {args.limit})")
        return sweep(session, args.tests, tests, patches, args.chat, args.tokens,
                     args.max_shift, args.top, say)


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
        return (add_attempt(self.file, patch.ops, self.used, model_names(session, patch), result),
                result)


def add_log(sub) -> None:
    p = sub.add_parser("log", help="JSON: list the patches scored so far, or restore one")
    p.add_argument("tests", help="the tests file they were scored with")
    p.add_argument("--top", type=int, default=10, help="attempts to list")
    p.add_argument("--recent", action="store_true", help="latest first, not best first")
    p.add_argument("--restore", type=int, default=None, metavar="ID",
                   help="write this attempt to a patch file")
    p.add_argument("--out", default="", metavar="FILE", help="for --restore: the patch file")
    p.add_argument("--force", action="store_true", help="for --restore: replace an existing file")


def run_log(args: argparse.Namespace, _session: Session | None) -> dict:
    if args.restore is None:
        return show_log(args.tests, args.top, args.recent)
    if not args.out:
        raise ValueError("--restore needs --out")
    return restore(args.tests, args.restore, args.out, args.force)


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
    refuse_existing(out, force)
    model = entry["model"]
    try:
        file = Path(os.path.relpath(model["file"], Path(out).resolve().parent)).as_posix()
    except ValueError:                          # another drive on Windows
        file = model["file"]
    patch = Patch(model["name"], file, entry["used"]["model"], entry["ops"])
    patch.save(out)
    return show_patch(patch, out)


def model_names(session: Session, patch) -> dict:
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
