"""Commands for scripts and LLM agents: learn about a model, patch it, score it.

Every function returns plain data for JSON. The command line prints it; other
front ends can call the same functions. Heads and neurons are always named
``L16.H14`` and ``L18.N2549``.
"""

from __future__ import annotations

import argparse
import json
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from tensortrace.gguf import GGUFFile

COMMANDS = ("ask", "contrast", "patch", "eval", "sweep", "log")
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


# ------------------------------------------------------------------ the tools

def ask(gguf: GGUFFile, tokenizer, prompts: list[str], table=None, tokens: int = 16,
        top: int = 5, base=None) -> dict:
    """What the model says, and its likeliest next tokens."""
    from tensortrace.exec.batch import BatchRunner, generate

    runner = BatchRunner(gguf, tokenizer, patch_table=table, keep_weights=tokens > 1, base=base)
    written, scores = generate(runner, [tokenizer.encode(p) for p in prompts], max(tokens, 1))
    scores = scores.astype(np.float64)
    chances = np.exp(scores - scores.max(axis=1, keepdims=True))
    chances /= chances.sum(axis=1, keepdims=True)
    return {"results": [
        {"prompt": prompt, "text": tokenizer.decode(ids) if tokens else "",
         "next": [{"token": tokenizer.decode([int(i)]), "p": round(float(row[i]), 4)}
                  for i in np.argsort(-row)[:top]]}
        for prompt, ids, row in zip(prompts, written, chances)]}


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
                  fingerprint(gguf)).save(out)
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
    from tensortrace.analysis.attempts import (
        add_attempt, attempt_key, rank, read_attempts, settings,
    )
    from tensortrace.edits.recipe import describe_op

    used = settings(tests_file, session.fingerprint, chat, tokens, max_shift)
    known = {entry["key"]: entry for entry in read_attempts(tests_file)}
    rows, reused = [], 0
    for number, patch in enumerate(patches, 1):
        entry = known.get(attempt_key(patch.ops, used))
        if entry is not None:
            reused += 1
            name, result = entry["id"], entry["result"]
        else:
            result = _summary(score(session, tests, patch.table(session.gguf, session.base),
                                    chat, tokens, max_shift))
            name = add_attempt(tests_file, patch.ops, used, _model(session, patch), result)
        rows.append({"id": name, **_brief(result), "operation": describe_op(patch.ops[-1], short=True)})
        rows[-1]["_rank"] = rank(result)
        if say is not None:
            say(f"{number}/{len(patches)}: score {result['score']} {rows[-1]['operation']}")
    rows.sort(key=lambda row: row.pop("_rank"))
    return {"tried": len(rows), "already_in_log": reused,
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


def _model(session: Session, patch) -> dict:
    return {"name": patch.model_name, "file": str(session.gguf.path.resolve())}


def _summary(result: dict) -> dict:
    return {k: v for k, v in result.items() if k not in ("failed", "tests")}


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
    def running(parser, patch: bool = True) -> None:
        if patch:
            parser.add_argument("--patch", default="", help="use the model with this patch")
        parser.add_argument("--chat", action="store_true",
                            help="send prompts as chat messages (for instruction-tuned models)")
        parser.add_argument("--tokenizer", choices=("auto", "char", "llamacpp"), default="auto")

    p = sub.add_parser("ask", help="JSON: what the model says and its likeliest next tokens")
    p.add_argument("model", help="path to a .gguf file")
    p.add_argument("--prompt", action="append", required=True, metavar="TEXT|@FILE",
                   help="repeatable; @FILE reads one prompt per line")
    p.add_argument("--tokens", type=int, default=16, help="tokens to write (0 = none)")
    p.add_argument("--top", type=int, default=5, help="next tokens to list")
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
    q.add_argument("--factor", type=float, default=0.0,
                   help="for --scale: 0 silences (default), 2 doubles")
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
    from tensortrace.exec import ModelDesc

    # anything wrong with the input should show before the model is loaded
    if args.command == "ask":
        prompts = read_prompts(args.prompt)
    elif args.command == "contrast":
        a, b = read_prompts(args.a), read_prompts(args.b)
    else:
        from tensortrace.analysis.evaluate import load_tests
        tests = load_tests(args.tests)
    if args.command == "sweep":
        found_at, strengths = _layers(args.layer), _numbers(args.strength)
        factors, spans = _numbers(args.factor), [_layers(text) for text in args.layers] or [None]
    patch = Patch.load(args.patch) if args.patch else None
    with _opened(session, args.model, args.tokenizer) as session:
        gguf = session.gguf
        if args.command == "sweep":
            if patch is None:
                patch = Patch.new(gguf, "patch.json")
            patch.check_model(gguf)
            patches = candidates(session, patch, ModelDesc.from_gguf(gguf), args.scale or [],
                                 factors, args.together, args.direction, found_at, spans,
                                 strengths)
            if len(patches) > args.limit:
                raise ValueError(f"that is {len(patches)} patches; try fewer, or raise "
                                 f"--limit (now {args.limit})")
            return sweep(session, args.tests, tests, patches, args.chat, args.tokens,
                         args.max_shift, args.top, lambda text: print(text, file=sys.stderr))
        table = patch.table(gguf, session.base) if patch is not None else None
        tokenizer = session.tokenizer(args.chat)
        if args.command == "ask":
            return ask(gguf, tokenizer, prompts, table, args.tokens, args.top, session.base)
        if args.command == "contrast":
            return contrast(gguf, tokenizer, a, b, table, args.layer, args.top, args.out,
                            session.base)
        result = score(session, tests, table, args.chat, args.tokens, args.max_shift, args.all)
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
    moved = getattr(args, "model", "")
    with _opened(session, moved or (session is None and patch.find_model(path))) as opened:
        gguf = opened.gguf
        patch.check_model(gguf)
        if args.action == "export":
            return export(gguf, patch, args.out, args.force, opened.base if session else None)
        if args.scale:
            patch.add_scale(ModelDesc.from_gguf(gguf), args.scale, args.factor)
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
    return show_patch(patch, path)
