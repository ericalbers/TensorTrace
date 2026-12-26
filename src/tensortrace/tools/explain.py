"""What parts do: which of them made a prediction, and what each responds to."""

from __future__ import annotations

import argparse

import numpy as np

from tensortrace.tools.base import (
    Session, find_token, open_patched, read_layers, read_words, run_options,
)


def add_explain(sub) -> None:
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
    run_options(p)


def run_explain(args: argparse.Namespace, session: Session | None) -> dict:
    if not args.prompt:
        raise ValueError("the prompt is empty")
    with open_patched(args, session) as (session, _patch, table):
        return explain(session, args.prompt, table, args.chat, args.token, args.against,
                       args.at, args.top)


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
    wanted = find_token(session, token, scores) if token else int(np.argmax(scores))
    other = find_token(session, against, scores) if against else None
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


def word_options(parser) -> None:
    parser.add_argument("--words", default="", metavar="FILE",
                        help="also test your own groups: lines of 'name: word, word, ...', "
                             "12 or more words each")


def add_survey(sub) -> None:
    p = sub.add_parser("survey", help="JSON: what each layer, head and neuron mostly does")
    p.add_argument("model", help="path to a .gguf file")
    p.add_argument("--group", default="", metavar="NAME",
                   help="find the neurons and heads for one group of words, e.g. animals")
    p.add_argument("--layers", default="", metavar="A-B", help="only these layers")
    p.add_argument("--top", type=int, default=10, help="heads and neurons to list")
    word_options(p)
    run_options(p, chat=False)


def run_survey(args: argparse.Namespace, session: Session | None) -> dict:
    from tensortrace.edits.recipe import check_layers
    from tensortrace.exec import ModelDesc

    own, layers = read_words(args.words), read_layers(args.layers)
    with open_patched(args, session) as (session, patch, table):
        model = ModelDesc.from_gguf(session.gguf)
        check_layers(layers or [], model)
        return show_survey(session.survey(patch, table, own), model, args.group, layers,
                           args.top)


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


def add_look(sub) -> None:
    p = sub.add_parser("look", help="JSON: what single heads and neurons respond to and write")
    p.add_argument("model", help="path to a .gguf file")
    p.add_argument("parts", nargs="+", metavar="PART", help="e.g. L16.H14 L18.N2549")
    p.add_argument("--prompt", default="", metavar="TEXT", help="also show what they do here")
    p.add_argument("--top", type=int, default=8, help="words to list")
    word_options(p)
    run_options(p)


def run_look(args: argparse.Namespace, session: Session | None) -> dict:
    own = read_words(args.words)
    with open_patched(args, session) as (session, patch, table):
        return look(session, args.parts, table, patch, args.chat, args.prompt, own, args.top)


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
