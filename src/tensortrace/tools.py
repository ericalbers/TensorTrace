"""Commands for scripts and LLM agents: learn about a model, patch it, score it.

Every function returns plain data for JSON. The command line prints it; other
front ends can call the same functions. Heads and neurons are always named
``L16.H14`` and ``L18.N2549``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from tensortrace.gguf import GGUFFile

COMMANDS = ("ask", "contrast", "patch", "eval")
_LONG = 300                 # characters of a continuation that are shown


# ------------------------------------------------------------------ the tools

def ask(gguf: GGUFFile, tokenizer, prompts: list[str], table=None, tokens: int = 16,
        top: int = 5) -> dict:
    """What the model says, and its likeliest next tokens."""
    from tensortrace.exec.batch import BatchRunner, generate

    runner = BatchRunner(gguf, tokenizer, patch_table=table, keep_weights=tokens > 1)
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
             layer: int | None = None, top: int = 10, out: str = "") -> dict:
    """Which layer, heads and neurons separate prompts A from prompts B."""
    from tensortrace.analysis.surgeon import ENOUGH, find_writers, study
    from tensortrace.edits.recipe import Direction, check_layers, fingerprint, part_name
    from tensortrace.exec import ExecutionStepper

    stepper = ExecutionStepper(gguf, tokenizer, patch_table=table, max_kv=1)
    if layer is not None:
        check_layers([layer], stepper.model)
    found = study(gguf, tokenizer, a, b, table)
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


def run_tests(gguf: GGUFFile, tokenizer, tests, table=None, tokens: int = 16,
              max_shift: float = 0.5, everything: bool = False) -> dict:
    """Score a patch: did it change what it should, and nothing else?"""
    from tensortrace.analysis.evaluate import evaluate

    results = evaluate(gguf, tokenizer, tests, table, tokens, max_shift)
    summary: dict = {}
    score, before = 1.0, 1.0
    for kind in ("change", "keep"):
        mine = [r for r in results if r.test.kind == kind]
        if not mine:
            continue
        part = {"tests": len(mine), "passed": sum(r.passed for r in mine),
                "passed_before": sum(r.passed_before for r in mine)}
        score *= part["passed"] / len(mine)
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
    out = {"score": round(score, 3), "score_before": round(before, 3), **summary}
    if everything:
        out["tests"] = [row(r) for r in results]
    else:
        out["failed"] = [row(r) for r in results if not r.passed]
    return out


def show_patch(patch, path: str) -> dict:
    from tensortrace.edits.recipe import describe_op

    return {"patch": path, "model": patch.model_name, "model_file": patch.model_file,
            "operations": [describe_op(op) for op in patch.ops]}


def export(gguf: GGUFFile, patch, out: str, force: bool = False) -> dict:
    """Write a patched copy of the model."""
    from tensortrace.exec import CharTokenizer, ExecutionStepper
    from tensortrace.gguf.export import export_model

    if not patch.ops:
        raise ValueError("the patch is empty: add an operation first")
    if Path(out).exists() and not force:
        raise ValueError(f"{out} exists already; choose another name or pass --force")
    table = patch.table(gguf)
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

    p = sub.add_parser("eval", help="JSON: score a patch on test prompts")
    p.add_argument("model", help="path to a .gguf file")
    p.add_argument("--tests", required=True, metavar="FILE",
                   help='JSON lines: {"prompt": .., "kind": "change"|"keep", '
                        '"expect": .., "avoid": .., "next": ..}')
    p.add_argument("--tokens", type=int, default=16, help="tokens to write per test")
    p.add_argument("--max-shift", type=float, default=0.5, metavar="BITS",
                   help="how far a keep test's prediction may move")
    p.add_argument("--all", action="store_true", help="list every test, not only failed ones")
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


def run(args: argparse.Namespace) -> int:
    """Carry out a parsed command. Standard output is always one JSON object."""
    try:
        result, code = (_patch(args) if args.command == "patch" else _run(args)), 0
    except (KeyError, ValueError, IndexError, NotImplementedError, OSError, ImportError) as exc:
        result, code = {"error": str(exc.args[0] if isinstance(exc, KeyError) else exc)}, 2
    print(json.dumps(result, ensure_ascii=False, indent=2 if sys.stdout.isatty() else None))
    return code


def _run(args: argparse.Namespace) -> dict:
    from tensortrace.cli import _make_tokenizer
    from tensortrace.edits import Patch
    from tensortrace.exec import ChatTokenizer

    if getattr(args, "tokens", 0) < 0 or getattr(args, "top", 1) < 1:
        raise ValueError("--tokens cannot be negative and --top must be at least 1")
    # anything wrong with the input should show before the model is loaded
    if args.command == "ask":
        prompts = read_prompts(args.prompt)
    elif args.command == "contrast":
        a, b = read_prompts(args.a), read_prompts(args.b)
    else:
        from tensortrace.analysis.evaluate import load_tests
        tests = load_tests(args.tests)
    patch = Patch.load(args.patch) if args.patch else None
    with GGUFFile(args.model) as gguf:
        table = patch.table(gguf) if patch is not None else None
        tokenizer = _make_tokenizer(gguf, args.model, args.tokenizer)
        if args.chat:
            tokenizer = ChatTokenizer(tokenizer, gguf.metadata)
        if args.command == "ask":
            return ask(gguf, tokenizer, prompts, table, args.tokens, args.top)
        if args.command == "contrast":
            return contrast(gguf, tokenizer, a, b, table, args.layer, args.top, args.out)
        return run_tests(gguf, tokenizer, tests, table, args.tokens, args.max_shift, args.all)


def _patch(args: argparse.Namespace) -> dict:
    from tensortrace.cli import _parse_index
    from tensortrace.edits import Direction, Patch
    from tensortrace.exec import ModelDesc

    path = args.patch
    if args.action == "new":
        if Path(path).exists() and not args.force:
            raise ValueError(f"{path} exists already; choose another name or pass --force")
        with GGUFFile(args.model) as gguf:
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
    with GGUFFile(args.model or patch.find_model(path)) as gguf:
        patch.check_model(gguf)
        if args.action == "export":
            return export(gguf, patch, args.out, args.force)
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
        if args.model:
            patch.model_file = Patch.new(gguf, path).model_file
    patch.save(path)
    return show_patch(patch, path)
