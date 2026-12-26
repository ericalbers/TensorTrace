"""Try prompts: what the model says, what separates two sets, copying and pushing activity."""

from __future__ import annotations

import argparse

import numpy as np

from tensortrace.gguf import GGUFFile
from tensortrace.tools.base import (
    LONG, Session, find_token, open_patched, read_numbers, read_prompts, run_options,
)
from tensortrace.tools.sampling import Sampling, draw_options


def add_ask(sub) -> None:
    p = sub.add_parser("ask", help="JSON: what the model says and its likeliest next tokens")
    p.add_argument("model", help="path to a .gguf file")
    p.add_argument("--prompt", action="append", required=True, metavar="TEXT|@FILE",
                   help="repeatable; @FILE reads one prompt per line")
    p.add_argument("--tokens", type=int, default=16, help="tokens to write (0 = none)")
    p.add_argument("--top", type=int, default=5, help="next tokens to list")
    draw_options(p)
    run_options(p)


def run_ask(args: argparse.Namespace, session: Session | None) -> dict:
    prompts, sampling = read_prompts(args.prompt), Sampling.asked(args)
    with open_patched(args, session) as (session, _patch, table):
        return ask(session.gguf, session.tokenizer(args.chat), prompts, table, args.tokens,
                   args.top, session.base, sampling)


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


def add_contrast(sub) -> None:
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
    run_options(p)


def run_contrast(args: argparse.Namespace, session: Session | None) -> dict:
    a, b = read_prompts(args.a), read_prompts(args.b)
    with open_patched(args, session) as (session, _patch, table):
        return contrast(session.gguf, session.tokenizer(args.chat), a, b, table, args.layer,
                        args.top, args.out, session.base)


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


def add_swap(sub) -> None:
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
    run_options(p)


def run_swap(args: argparse.Namespace, session: Session | None) -> dict:
    if not args.source or not args.target:
        raise ValueError("a prompt is empty")
    with open_patched(args, session) as (session, _patch, table):
        return swap(session, args.source, args.target, table, args.chat, args.token,
                    args.against, args.top)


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
        wanted, other = (find_token(session, text, scores) if text else None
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


def add_steer(sub) -> None:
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
    run_options(p)


def run_steer(args: argparse.Namespace, session: Session | None) -> dict:
    prompts, strengths = read_prompts(args.prompt), read_numbers(args.strength)
    with open_patched(args, session) as (session, _patch, table):
        return steer(session, args.direction, prompts, args.layer, strengths, table,
                     args.chat, args.tokens)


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
        {"strength": run.strength, "prompt": prompt, "text": text[:LONG],
         "shift_bits": round(float(shift), 3)}
        for run in runs for prompt, text, shift in zip(prompts, run.texts, run.shifts)],
        "note": "strength 1 moves the state as far as from prompts A to prompts B, -1 the other "
                "way. The weights are unchanged, and patch export does not include steering."}
