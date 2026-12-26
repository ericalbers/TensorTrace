"""Two models: how far they agree, and children made of both."""

from __future__ import annotations

import argparse
import os
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from tensortrace.gguf import GGUFFile
from tensortrace.tools.base import (
    LONG, Session, open_model, read_numbers, read_prompts, read_words, refuse_existing, say,
)


def add_align(sub) -> None:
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


def run_align(args: argparse.Namespace, session: Session | None) -> dict:
    if args.text and args.words:
        raise ValueError("give either --text or --words")
    own, text = read_words(args.words), read_words(args.text)
    if args.text and not text.strip():
        raise ValueError(f"{args.text} is empty")
    with open_model(session, args.model, args.tokenizer) as first:
        return align(first, args.other, own, text, args.count, args.top, args.tokenizer, say,
                     session.base if session is not None else None)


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


def add_merge(sub) -> None:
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


def run_merge(args: argparse.Namespace, _session: Session | None) -> dict:
    from tensortrace.exec.child import ChildFile

    if args.action == "new":
        return merge(args.a, args.b, args.text, args.out, args.method, args.writer, args.join,
                     args.count, args.force, args.tokenizer, say)
    if args.action == "average":
        from tensortrace.analysis.evaluate import load_tests
        return average(args.a, args.b, args.out, read_numbers(args.share), args.base,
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

    refuse_existing(out, force)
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
                "passed": not why[who][i], "text": answers[who][i][:LONG]}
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

    refuse_existing(out, force)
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
