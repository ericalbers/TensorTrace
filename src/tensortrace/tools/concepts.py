"""The concepts active in a prompt, and the circuit they form."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from tensortrace.tools.base import (
    LONG, Session, find_token, open_patched, read_layers, read_numbers, read_prompts,
    refuse_existing, run_options, say,
)


def add_concepts(sub) -> None:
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
    run_options(p)


def run_concepts(args: argparse.Namespace, session: Session | None) -> dict:
    factors = read_numbers(args.factor) if args.factor else []
    layers = read_layers(args.layers) if args.layers else None
    a, b = (read_prompts(side) if side else [] for side in (args.a, args.b))
    if args.out:
        refuse_existing(args.out, args.force)
    with open_patched(args, session) as (session, _patch, table):
        return concepts(session, args.names, args.prompt, args.set_folder, factors, args.at,
                        layers, table, args.chat, args.tokens, args.top, args.common, a, b,
                        args.out, say)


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
                out["before"] = {"text": result.texts[0][:LONG], "top": _odds(result.likely[0])}
            out["tests"].append({"factor": factor, "text": result.texts[1][:LONG],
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


def _odds(likely: list[tuple[str, float]]) -> list[dict]:
    return [{"text": text, "p": round(chance, 4)} for text, chance in likely]


def add_circuit(sub) -> None:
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
    run_options(p)


def run_circuit(args: argparse.Namespace, session: Session | None) -> dict:
    if not args.prompt:
        raise ValueError("the prompt is empty")
    if args.out:
        refuse_existing(args.out, args.force)
    with open_patched(args, session) as (session, _patch, table):
        return circuit(session, args.prompt, args.token, args.against, args.set_folder, table,
                       args.chat, args.top, args.common, args.out, say)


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
        wanted, other = (find_token(session, text, scores) if text else None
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
