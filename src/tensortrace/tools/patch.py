"""Make, change, show and export patch files."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from tensortrace.gguf import GGUFFile
from tensortrace.tools.base import (
    Session, open_model, read_layers, read_prompts, refuse_existing, say,
)


def add_patch(sub) -> None:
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


def run_patch(args: argparse.Namespace, session: Session | None) -> dict:
    from tensortrace.cli import _parse_index
    from tensortrace.edits import Direction, Patch
    from tensortrace.exec import ModelDesc

    path = args.patch
    if args.action == "new":
        refuse_existing(path, args.force)
        with open_model(session, args.model) as opened:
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
    with open_model(session, moved or (session is None and patch.find_model(path)),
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
                                 say)
        elif args.direction:
            patch.add_direction(ModelDesc.from_gguf(gguf), Direction.load(args.direction),
                                args.layer, read_layers(args.layers), args.strength,
                                args.embeddings, args.whole)
        else:
            if args.value is None:
                raise ValueError("--weights needs --value")
            patch.add_weights(gguf, args.weights, _parse_index(args.index), args.how, args.value)
        if moved:
            patch.model_file = Patch.new(gguf, path).model_file
    patch.save(path)
    return show_patch(patch, path) | more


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
    refuse_existing(out, force)
    table = patch.table(gguf, base)
    stepper = ExecutionStepper(gguf, CharTokenizer(2), patch_table=table, max_kv=1)
    report = export_model(
        gguf, out, stepper.read, {n for s in table.surgeries for n in s.tensors},
        "Edited with TensorTrace: " + "; ".join(s.label for s in table.surgeries))
    formats = sorted({f"{a} to {b}" for a, b in report.stored_as.values() if a != b})
    return {"wrote": str(report.path), "bytes": report.n_bytes,
            "tensors_changed": len(report.changed), "formats_changed": formats,
            "rounding_error": round(report.error, 5)}
