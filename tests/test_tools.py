"""The JSON commands for scripts and agents, run as a user would."""

from __future__ import annotations

import json

import numpy as np
import pytest
from gguf.gguf_reader import GGUFReader

from tensortrace.analysis.evaluate import evaluate, load_tests
from tensortrace.cli import main
from tensortrace.edits import Patch, PatchTable, parse_part, part_name
from tensortrace.edits.recipe import layer_ranges
from tensortrace.edits.surgery import ChangeBlock, Surgery
from tensortrace.exec import BatchRunner, CharTokenizer, ExecutionStepper, ModelDesc
from tensortrace.gguf import GGUFFile


@pytest.fixture()
def tool(capsys, monkeypatch, tmp_path):
    """Run a command; standard output must be one JSON object."""
    monkeypatch.chdir(tmp_path)

    def run(*args, fails=False):
        capsys.readouterr()
        if args[0] not in ("patch", "log"):
            args = (*args, "--tokenizer", "char")
        code = main([str(a) for a in args])
        found = json.loads(capsys.readouterr().out)
        assert code == (2 if fails else 0), found
        assert ("error" in found) == fails
        return found["error"] if fails else found
    return run


def test_quick_reader_reads_the_same_fields(llama_model_path) -> None:
    plain = GGUFReader(llama_model_path)
    with GGUFFile(llama_model_path) as gguf:
        assert list(plain.fields) == list(gguf._reader.fields)
        for name, item in plain.fields.items():
            mine = gguf._reader.fields[name]
            assert (mine.contents(), mine.types) == (item.contents(), item.types), name


def test_quick_reader_arrays(tmp_path) -> None:
    from gguf import GGUFEndian, GGUFWriter
    for order in (GGUFEndian.LITTLE, GGUFEndian.BIG):
        path = tmp_path / f"{order.name}.gguf"
        writer = GGUFWriter(path, arch="llama", endianess=order)
        writer.add_array("x.texts", ["a", "", "né"])
        writer.add_array("x.numbers", [1, 2, 3])
        writer.add_array("x.flags", [True, False])
        writer.add_uint32("x.after", 7)
        writer.add_tensor("t", np.arange(4, dtype=np.float32))
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
        with GGUFFile(path) as gguf:
            assert gguf.get("x.texts") == ["a", "", "né"]
            assert gguf.get("x.numbers").tolist() == [1, 2, 3]
            assert gguf.get("x.flags").tolist() == [True, False] and gguf.get("x.after") == 7


def test_parts_and_layers(llama_model_path) -> None:
    with GGUFFile(llama_model_path) as gguf:
        model = ModelDesc.from_gguf(gguf)
    assert parse_part("l1.h2", model) == ("head", 1, 2)
    assert part_name(*parse_part("L0.N47", model)) == "L0.N47"
    for wrong, hint in (("L9.H0", "use 0-"), ("L0.H4", "use 0-3"), ("L0.N48", "use 0-47"),
                        ("neuron 5", "L18.N2549")):
        with pytest.raises(ValueError, match=hint):
            parse_part(wrong, model)
    assert layer_ranges([5, 0, 1, 2]) == "0-2,5"


def test_block_changes_show_in_any_slice() -> None:
    weights = np.arange(48, dtype=np.float32).reshape(6, 8)
    wanted = weights.copy()
    wanted[2:4, 1:5] = -1
    wanted[3, 2:3] += 10
    table = PatchTable()
    table.add_surgery(Surgery("x", (
        ChangeBlock("w", (slice(2, 4), slice(1, 5)), "set", -1.0),
        ChangeBlock("w", (slice(3, 4), slice(2, 3)), "add", 10.0))))
    for index in ((slice(None), slice(None)), (slice(3, 6), slice(None)),
                  (slice(None), slice(2, 3)), (slice(0, 2), slice(0, 8))):
        np.testing.assert_array_equal(table.apply("w", weights[index], index), wanted[index])
    assert weights[2, 1] == 17


def test_the_whole_loop(tool, llama_model_path, tmp_path) -> None:
    model = llama_model_path
    plain = tool("ask", model, "--prompt", "abc", "--prompt", "ba", "--tokens", 3, "--top", 2)
    assert [r["prompt"] for r in plain["results"]] == ["abc", "ba"]
    assert all(len(r["next"]) == 2 for r in plain["results"])
    with GGUFFile(model) as gguf:
        stepper = ExecutionStepper(gguf, CharTokenizer(64))
        scores = [ev.values for ev in stepper.run("abc") if ev.point.op.name == "LOGITS"][-1]
        best = CharTokenizer(64).decode([int(np.argmax(scores))])
    assert plain["results"][0]["next"][0]["token"] == best

    (tmp_path / "a.txt").write_text("ab\nabc\n\nabd\n")
    found = tool("contrast", model, "--a", "@a.txt", "--b", "xy", "--b", "xyz", "--b", "xyw",
                 "--out", "d.npz", "--top", 3)
    assert len(found["parts"]) == 3 and found["saved"] == "d.npz" and "warning" in found
    assert len(found["separation_by_layer"]) == len(found["held_out_by_layer"])

    assert tool("patch", "new", model, "p.json")["operations"] == []
    assert "--force" in tool("patch", "new", model, "p.json", fails=True)
    part = found["parts"][0]["part"]
    tool("patch", "add", "p.json", "--scale", part, "L0.H1", "--factor", 0.5)
    tool("patch", "add", "p.json", "--direction", "d.npz", "--layers", "0-1", "--strength", 2)
    shown = tool("patch", "add", "p.json", "--weights", "blk.0.attn_norm.weight",
                 "--index", "2:4", "--how", "scale", "--value", 3)
    assert len(shown["operations"]) == 3 and part in shown["operations"][0]
    assert tool("patch", "show", "p.json") == shown
    patched = tool("ask", model, "--prompt", "abc", "--patch", "p.json", "--tokens", 0)
    assert patched["results"][0]["next"] != plain["results"][0]["next"]

    # a copy of the model with the patch written into it answers the same
    written = tool("patch", "export", "p.json", "new.gguf")
    assert written["tensors_changed"] >= 3 and written["rounding_error"] < 1e-6
    exported = tool("ask", "new.gguf", "--prompt", "abc", "--tokens", 0)
    for one, two in zip(exported["results"][0]["next"], patched["results"][0]["next"]):
        assert one["token"] == two["token"] and one["p"] == pytest.approx(two["p"], abs=2e-4)
    assert "exists" in tool("patch", "export", "p.json", "new.gguf", fails=True)
    assert "original" in tool("patch", "export", "p.json", model, "--force", fails=True)
    assert "another model" in tool("ask", "new.gguf", "--prompt", "a", "--patch", "p.json",
                                   fails=True)

    assert len(tool("patch", "undo", "p.json")["operations"]) == 2


def test_scoring(tool, llama_model_path, tmp_path) -> None:
    model = llama_model_path
    first = tool("ask", model, "--prompt", "abc", "--tokens", 1)["results"][0]["text"]
    lines = [{"prompt": "abc", "avoid": first}, {"prompt": "ab", "kind": "keep"},
             {"prompt": "ab", "kind": "keep", "next": "c"}]
    (tmp_path / "t.jsonl").write_text("\n".join(map(json.dumps, lines)))
    tool("patch", "new", model, "p.json")
    same = tool("eval", model, "--tests", "t.jsonl", "--tokens", 1, "--patch", "p.json", "--all")
    assert same["change"]["passed"] == 0 and same["score"] == same["score_before"] == 0
    assert same["keep"]["worst_shift_bits"] == 0 and same["tests"][1]["passed"]
    assert "probability" in same["tests"][2]["why"]
    # the last norm's sign flips every score, so nothing stays the same
    tool("patch", "add", "p.json", "--weights", "output_norm.weight", "--how", "scale",
         "--value", -1)
    flipped = tool("eval", model, "--tests", "t.jsonl", "--tokens", 1, "--patch", "p.json")
    assert flipped["change"]["passed"] == 1 and flipped["keep"]["passed"] == 0
    assert flipped["failed"][0]["why"] == "the next token changed"
    assert "tests" not in flipped


def test_probability_of_what_comes_next(llama_model_path, tmp_path) -> None:
    (tmp_path / "t.json").write_text('[{"prompt": "ab ", "next": "cd"}, {"prompt": "a", "avoid": "?"}]')
    tests = load_tests(tmp_path / "t.json")
    tokenizer = CharTokenizer(64)
    with GGUFFile(llama_model_path) as gguf:
        results = evaluate(gguf, tokenizer, tests, None, 1)
        wanted = 1.0
        for text, then in (("ab ", "c"), ("ab c", "d")):
            scores = BatchRunner(gguf, tokenizer).begin([tokenizer.encode(text)])[0]
            chances = np.exp(scores - scores.max())
            wanted *= chances[tokenizer.encode(then)[0]] / chances.sum()
    assert results[0].probability == pytest.approx(float(wanted), rel=1e-3)
    assert results[1].probability is None


@pytest.mark.parametrize("line, hint", [
    ('{"prompt": "a"}', "needs expect"), ('{"prompt": "a", "kind": "x"}', "change or keep"),
    ('{"promt": "a"}', "prompt"), ('{"prompt": "a", "expects": "b"}', "unknown field"),
    ("nope", "JSON"), ("", "no tests"), ('{"prompt": "a", "expect": 3}', "a text or a list")])
def test_bad_test_files_say_what_is_wrong(tmp_path, line, hint) -> None:
    (tmp_path / "t.jsonl").write_text(line)
    with pytest.raises(ValueError, match=hint):
        load_tests(tmp_path / "t.jsonl")


def test_mistakes_get_json_errors(tool, llama_model_path, tmp_path) -> None:
    model = llama_model_path
    tool("patch", "new", model, "p.json")
    for args, hint in (
            (("--weights", "nope", "--value", 1), "inspect"),
            (("--weights", "output_norm.weight"), "--value"),
            (("--weights", "output_norm.weight", "--index", 9999, "--value", 1), "use 0-"),
            (("--scale", "L0.H1", "--factor", "nan"), "finite"),
            (("--direction", "p.json"), "contrast")):
        assert hint in tool("patch", "add", "p.json", *args, fails=True)
    assert tool("patch", "show", "p.json")["operations"] == []      # nothing half done
    assert "not a TensorTrace patch" in tool("ask", model, "--prompt", "a", "--patch",
                                             "t.txt" if (tmp_path / "t.txt").write_text("x")
                                             else "", fails=True)
    tool("ask", "missing.gguf", "--prompt", "a", fails=True)
    data = Patch.load("p.json")
    data.model_file = "gone.gguf"
    data.save("p.json")
    assert "--model" in tool("patch", "add", "p.json", "--scale", "L0.H1", fails=True)
    tool("patch", "add", "p.json", "--scale", "L0.H1", "--model", model)
    tool("patch", "add", "p.json", "--scale", "L0.H2")               # remembered


def test_shared_weights_are_the_patched_weights(llama_model_path) -> None:
    from tensortrace.exec import KeepingStepper
    with GGUFFile(llama_model_path) as gguf:
        model, tokenizer = ModelDesc.from_gguf(gguf), CharTokenizer(64)
        patch = Patch.new(gguf, "p.json")
        patch.add_scale(model, ["L0.H1", "L1.N3"], 0.0)
        patch.add_weights(gguf, model.token_embd, (slice(3, 9),), "scale", 2.0)
        base = KeepingStepper(gguf, tokenizer, max_kv=1)
        shared, plain = patch.table(gguf, base), patch.table(gguf)
        one = BatchRunner(gguf, tokenizer, shared, base=base)
        prompts = [tokenizer.encode("abcdef")]
        np.testing.assert_allclose(one.begin(prompts),
                                   BatchRunner(gguf, tokenizer, plain).begin(prompts), atol=1e-6)
        # the originals are still that, and only changed matrices are held twice
        np.testing.assert_allclose(BatchRunner(gguf, tokenizer, base=base).begin(prompts),
                                   BatchRunner(gguf, tokenizer).begin(prompts), atol=1e-6)
        assert {name for name, _ in one.stepper._kept} <= {
            n for s in shared.surgeries for n in s.tensors}


@pytest.fixture()
def tests_file(tmp_path):
    (tmp_path / "t.jsonl").write_text(
        '{"prompt": "abc", "avoid": "zz", "next": "d"}\n{"prompt": "ab", "kind": "keep"}\n')
    return "t.jsonl"


def test_sweep_and_log(tool, tests_file, llama_model_path, tmp_path) -> None:
    model = llama_model_path
    tool("contrast", model, "--a", "ab", "--a", "abc", "--b", "xy", "--b", "xyz", "--out", "d.npz")
    found = tool("sweep", model, "--tests", tests_file, "--direction", "d.npz", "--layer", "0-1",
                 "--strength", "0.5,1", "--tokens", 2)
    assert (found["tried"], found["already_in_log"]) == (4, 0)
    ranks = [(-r["score"], -round(r["next_p"], 1), r["keep_shift_bits"]) for r in found["results"]]
    assert ranks == sorted(ranks)

    # a patch made by hand scores the same, and is known to the log
    best = found["results"][0]
    assert tool("log", tests_file, "--restore", best["id"], "--out", "b.json", fails=False)
    alone = tool("eval", model, "--tests", tests_file, "--patch", "b.json", "--tokens", 2)
    assert alone["score"] == best["score"]
    assert alone["keep"]["mean_shift_bits"] == best["keep_shift_bits"]
    again = tool("sweep", model, "--tests", tests_file, "--direction", "d.npz", "--layer", "0-1",
                 "--strength", "1,2", "--tokens", 2)
    assert (again["tried"], again["already_in_log"]) == (4, 2)
    assert tool("sweep", model, "--tests", tests_file, "--direction", "d.npz",
                "--tokens", 1)["already_in_log"] == 0       # other options, other score

    # parts one by one, on top of a patch
    parts = tool("sweep", model, "--tests", tests_file, "--scale", "L0.H1", "L1.N3", "--patch",
                 "b.json", "--tokens", 2)
    assert {r["operation"] for r in parts["results"]} == {"silence L0.H1", "silence L1.N3"}
    listed = tool("log", tests_file, "--recent", "--top", 1)
    assert listed["attempts"] == 9 and len(listed["results"][0]["operations"]) == 2

    log = tmp_path / "t.log.jsonl"
    log.write_text(log.read_text() + '{"key": "cut sho')        # as after a crash
    tool("eval", model, "--tests", tests_file, "--patch", "b.json", "--tokens", 3)
    assert tool("log", tests_file)["attempts"] == 10
    (tmp_path / tests_file).write_text('{"prompt": "abc", "avoid": "q"}')
    changed = tool("log", tests_file)
    assert changed["attempts"] == 0 and "tests changed" in changed["note"]


def test_sweep_mistakes(tool, tests_file, llama_model_path) -> None:
    sweep = ("sweep", llama_model_path, "--tests", tests_file, "--scale", "L0.H1", "L0.H2")
    assert "--limit" in tool(*sweep, "--factor", "0,1,2", "--limit", 5, fails=True)
    assert "numbers" in tool(*sweep, "--factor", "0;1", fails=True)
    assert "no attempt 7" in tool("log", tests_file, "--restore", 7, "--out", "x.json", fails=True)


def test_explain(tool, llama_model_path) -> None:
    model = llama_model_path
    found = tool("explain", model, "--prompt", "abcd", "--top", 5)
    shown = CharTokenizer(64)               # it does not give back the letters it was given
    assert found["tokens"] == [shown.decode([i]) for i in shown.encode("abcd")]
    assert found["at"] == 3
    asked = tool("ask", model, "--prompt", "abcd", "--tokens", 0, "--top", 1)["results"][0]
    assert found["token"] == asked["next"][0]["token"]
    assert found["p"] == pytest.approx(asked["next"][0]["p"], abs=2e-4)

    # what it says about silencing a part is what a patch does
    rows = [r for r in found["parts"] if "p_without" in r]
    assert len({r["part"].split(".")[0] for r in rows}) > 1     # in more than one layer
    for row in rows:
        tool("patch", "new", model, "p.json", "--force")
        tool("patch", "add", "p.json", "--scale", row["part"])
        after = tool("explain", model, "--prompt", "abcd", "--patch", "p.json", "--token",
                     found["token"])
        assert after["p"] == pytest.approx(row["p_without"], abs=2e-4)

    # preferring x to y is the opposite of preferring y to x
    one = tool("explain", model, "--prompt", "abcd", "--token", "x", "--against", "y")
    two = tool("explain", model, "--prompt", "abcd", "--token", "y", "--against", "x")
    assert (one["token"], one["against"]) == (two["against"], two["token"])
    assert one["token"] != one["against"]
    assert one["score"] == pytest.approx(-two["score"], abs=2e-3)
    assert one["against_p"] == two["p"]
    amounts = {r["part"]: r["amount"] for r in two["parts"]}
    assert all(r["amount"] == pytest.approx(-amounts[r["part"]], abs=2e-3)
               for r in one["parts"] if r["part"] in amounts)

    early = tool("explain", model, "--prompt", "abcd", "--at", 1)
    assert early["at"] == 1 and early["p"] == pytest.approx(
        tool("explain", model, "--prompt", "ab")["p"], abs=2e-4)
    assert "use 0-3" in tool("explain", model, "--prompt", "abcd", "--at", 4, fails=True)
    assert "same token" in tool("explain", model, "--prompt", "abcd", "--token", "x",
                                "--against", "x", fails=True)


def test_explain_a_mixture_of_experts(tool, llama_moe_model_path) -> None:
    found = tool("explain", llama_moe_model_path, "--prompt", "ab")
    assert all("p_without" in r for r in found["parts"] if r["part"] != "embedding")
    neuron = next(r["part"] for r in found["parts"] if ".N" in r["part"])
    one, two = tool("look", llama_moe_model_path, neuron, "L0.E1", "--prompt", "ab")["parts"]
    assert one["in"].startswith("L0.E") and two["neurons"][0] > 0 and two["words"]
    assert all(set(row) == {"at", "text"} for row in two["in_prompt"])


OWN = "birds: owl, crow, raven, robin, swan, duck, goose, finch, heron, stork, kite, wren\n"


def test_survey(tool, llama_model_path, tmp_path) -> None:
    model = llama_model_path
    (tmp_path / "own.txt").write_text(OWN)
    found = tool("survey", model, "--words", "own.txt")
    assert "birds" in found["groups"] and "animals" in found["groups"]
    assert [row["layer"] for row in found["layers"]] == [0, 1]
    assert [r["layer"] for r in tool("survey", model, "--layers", "1")["layers"]] == [1]
    one = tool("survey", model, "--words", "own.txt", "--group", "birds")
    assert one["neurons_found"] == sum(one["neurons_by_layer"]) and "heads" in one
    assert "--words" in tool("survey", model, "--group", "birds", fails=True)
    assert "use 0-1" in tool("survey", model, "--layers", "0-5", fails=True)
    (tmp_path / "few.txt").write_text("birds: owl, crow")
    assert "at least 12" in tool("survey", model, "--words", "few.txt", fails=True)
    (tmp_path / "few.txt").write_text("owl, crow")
    assert "name" in tool("survey", model, "--words", "few.txt", fails=True)


def test_look(tool, llama_model_path) -> None:
    model = llama_model_path
    neuron, head = tool("look", model, "L1.N7", "L0.H2", "--prompt", "abc", "--top", 3)["parts"]
    assert (neuron["part"], head["part"]) == ("L1.N7", "L0.H2")
    with GGUFFile(model) as gguf:
        tokenizer = CharTokenizer(64)
        kept = {}
        BatchRunner(gguf, tokenizer).begin(
            [tokenizer.encode("This is about dog"), tokenizer.encode("abc")],
            lambda layer, neurons, heads, stream: kept.update({layer: neurons}))
        stepper = ExecutionStepper(gguf, tokenizer)
        weights = [ev.attention_weights for ev in stepper.run("abc")
                   if ev.point.op.name == "ATTN_SOFTMAX" and ev.point.layer == 0][-1]
        out = stepper.read(stepper.model.layers[1].ffn_down)[:, 7]
        rows = stepper.read(stepper.model.output or stepper.model.token_embd)
        push = rows @ (out * stepper.read(stepper.model.output_norm))
    last = next(r for r in neuron["in_prompt"] if r["at"] == 2)
    assert last["activation"] == pytest.approx(float(kept[1][1, 7]), abs=2e-3)
    values = list(neuron["words"].values())
    away = [abs(v - neuron["usual"]) for v in values]
    assert len(values) == len(neuron["raises"]) == 3 and away[0] >= away[1] - 0.02
    assert neuron["when"] == ("negative" if values[0] < 0 else "positive")
    best = int(np.argmax(-push if neuron["when"] == "negative" else push))
    assert neuron["raises"][0] == CharTokenizer(64).decode([best])
    shares = {r["at"]: r["share"] for r in head["in_prompt"]["attends_to"]}
    assert shares == pytest.approx({t: float(weights[2, t]) for t in shares}, abs=2e-3)
    assert "L18.N2549" in tool("look", model, "dog", fails=True)
    row = tool("look", model, "L1.N7", "--prompt", "abc", "--silence")["parts"][0]["silenced"]
    assert row["at"] == 2 and 0 <= row["p_without"] <= 1 and len(row["similar_parts"]) == 8
    assert "--prompt" in tool("look", model, "L1.N7", "--silence", fails=True)


def test_swap_and_steer(tool, llama_model_path, tmp_path) -> None:
    model = llama_model_path
    given = ("--source", "abxcd", "--target", "abycd")
    scores = {}
    with GGUFFile(model) as gguf:
        for prompt in given[1::2]:
            stepper = ExecutionStepper(gguf, CharTokenizer(64))
            scores[prompt] = [ev.values for ev in stepper.run(prompt)
                              if ev.point.op.name == "LOGITS"][-1]
        gap = scores["abxcd"] - scores["abycd"]
        words = [CharTokenizer(64).decode([int(i)]) for i in (np.argmax(gap), np.argmin(gap))]
    found = tool("swap", model, *given, "--token", words[0], "--against", words[1], "--top", 3)
    assert [found["answer"], found["instead_of"]] == words and len(found["parts"]) == 3
    assert [s["at"] for s in found["streams"]] == [2, 3, 4]
    assert found["streams"][-1]["effect_after_layer"][-1] == pytest.approx(1.0, abs=1e-3)
    assert "different answers" in tool("swap", model, "--source", "abc", "--target", "abc",
                                       fails=True)

    tool("contrast", model, "--a", "ab", "--a", "abc", "--b", "xy", "--b", "xyz", "--out", "d.npz")
    out = tool("steer", model, "--direction", "d.npz", "--prompt", "abc",
               "--strength=-2,0,2", "--tokens", 3)
    assert [r["strength"] for r in out["results"]] == [-2, 0, 2]
    assert out["results"][1]["shift_bits"] == 0 < out["results"][2]["shift_bits"]
    plain = tool("ask", model, "--prompt", "abc", "--tokens", 3)["results"][0]["text"]
    assert out["results"][1]["text"] == plain
    assert "use 0-" in tool("steer", model, "--direction", "d.npz", "--prompt", "abc",
                            "--layer", 99, fails=True)
    old = dict(np.load(tmp_path / "d.npz"))
    old.pop("gaps")
    np.savez(tmp_path / "old.npz", **old)
    assert "run contrast again" in tool("steer", model, "--direction", "old.npz",
                                        "--prompt", "abc", fails=True)


def test_search(tool, tests_file, llama_model_path, tmp_path) -> None:
    model = llama_model_path
    tool("contrast", model, "--a", "ab", "--a", "abc", "--b", "xy", "--b", "xyz", "--out", "d.npz")
    ask = ("search", model, "--tests", tests_file, "--direction", "d.npz", "--tokens", 2)
    found = tool(*ask, "--trials", 9, "--min-keep", 0, "--check", tests_file, "--out", "best.json")
    assert found["tried"] == 9 and found["already_in_log"] == 0 and found["enough_kept"]
    assert found["best"]["score"] == max(r["score"] for r in [found["best"], *found["runners_up"]])
    assert found["check"]["score"] == found["best"]["score"]        # the same tests here
    again = tool("eval", model, "--tests", tests_file, "--patch", "best.json", "--tokens", 2)
    assert again["score"] == found["best"]["score"]
    # it goes on from the log, and a saved patch is not replaced by accident
    more = tool(*ask, "--trials", 9, "--min-keep", 0)
    assert more["already_in_log"] == 9
    assert {**more["best"], "id": 0} == {**found["best"], "id": 0}
    assert "best.json" in tool(*ask, "--out", "best.json", fails=True)
    assert "between 0 and 1" in tool(*ask, "--min-keep", 2, fails=True)


def test_samples(tool, tests_file, llama_model_path) -> None:
    model = llama_model_path
    ask = ("ask", model, "--prompt", "abc", "--tokens", 1)
    plain = tool(*ask)["results"][0]
    found = tool(*ask, "--samples", 400, "--top", 3)
    row = found["results"][0]
    assert found["temperature"] == 1 and row["text"] == plain["text"]
    assert found == tool(*ask, "--samples", 400, "--top", 3)
    assert found != tool(*ask, "--samples", 400, "--top", 3, "--seed", 1)
    likely = plain["next"][0]           # comes about as often as the model says
    times = {r["text"]: r["times"] for r in tool(
        *ask, "--samples", 400, "--top", 400)["results"][0]["sampled"]}
    assert sum(times.values()) == 400
    assert abs(times.get(likely["token"], 0) / 400 - likely["p"]) < 0.1
    cold = tool(*ask, "--samples", 20, "--temperature", 0.001)["results"][0]
    assert cold["sampled"] == [{"text": plain["text"], "times": 20}]

    scored = tool("eval", model, "--tests", tests_file, "--samples", 10, "--tokens", 2)
    assert scored["sampled"]["samples"] == 10
    assert all(0 <= r["rate"] <= 1 for r in scored["sampled"]["tests"])
    assert "need --samples" in tool(*ask, "--seed", 1, fails=True)
    assert "temperature 0" in tool(*ask, "--samples", 2, "--temperature", 0, fails=True)
    assert "top-p" in tool(*ask, "--samples", 2, "--top-p", 0, fails=True)


def test_concepts(tool, llama_model_path, tmp_path) -> None:
    from test_concepts import make_set
    from tensortrace.exec import ModelDesc

    model = llama_model_path
    assert "no concept set" in tool("concepts", model, "--prompt", "abcd", fails=True)
    with GGUFFile(model) as gguf:
        make_set(tmp_path / "set", ModelDesc.from_gguf(gguf))
    given = ("--prompt", "abcd", "--set", "set", "--common")
    found = tool("concepts", model, *given, "--top", 4)
    assert found["at"] == 3 and len(found["concepts"]) == 4 and len(found["explained"]) == 2
    sizes = [c["size"] for c in found["concepts"]]
    assert sizes == sorted(sizes, reverse=True) and all(c["raises"] for c in found["concepts"])
    some = tool("concepts", model, *given[:-1], "--top", 99)
    assert some["always_on_left_out"] > 0 and all(c["active_for"] <= 0.5 for c in some["concepts"])
    only = tool("concepts", model, *given, "--layers", "1", "--at", 0)
    assert only["at"] == 0 and all(c["concept"].startswith("L1.") for c in only["concepts"])
    name = found["concepts"][0]["concept"]
    tested = tool("concepts", model, name, *given, "--factor", "0,1", "--tokens", 3)
    concept, = tested["concepts"]
    assert concept["in_prompt"]["3"] == found["concepts"][0]["activity"]
    off, same = tested["tests"]
    assert same["text"] == tested["before"]["text"] and same["p_answer"] == pytest.approx(
        tested["p"], abs=1e-4)
    assert off["factor"] == 0 and off["p_answer"] != same["p_answer"]
    assert "words" in tool("concepts", model, name, "--set", "set")["concepts"][0]
    for wrong, said in ((("L1.N3", *given), "write it like"), (given[2:], "--prompt"),
                        ((*given, "--at", 9), "tokens 0-3"), ((*given, "--layers", 7), "layer 7"),
                        ((*given, "--factor", 0), "--factor needs")):
        assert said in tool("concepts", model, *wrong, fails=True)


def test_circuit(tool, llama_model_path, tmp_path) -> None:
    from test_concepts import make_set
    from tensortrace.exec import ModelDesc

    model = llama_model_path
    assert "no concept set" in tool("circuit", model, "--prompt", "abcd", fails=True)
    with GGUFFile(model) as gguf:
        make_set(tmp_path / "set", ModelDesc.from_gguf(gguf))
    given = ("--prompt", "abcd", "--set", "set", "--common")
    found = tool("circuit", model, *given, "--top", 9, "--out", "graph.json")
    nodes = {row["node"]: row for row in found["nodes"]}
    assert len(found["nodes"]) == 10 and found["nodes"][0]["node"] == "answer"
    assert sum(found["comes_from"].values()) == pytest.approx(1, abs=0.01)
    assert set(nodes["answer"]["from"]) <= set(nodes)
    for name, row in nodes.items():
        if name[:2] in ("L0", "L1") and "unexplained" not in name:
            assert 0 <= row["without"]["p"] <= 1 and row["raises"]
    assert json.loads((tmp_path / "graph.json").read_text())["nodes"] == found["nodes"]
    assert "exists" in tool("circuit", model, *given, "--out", "graph.json", fails=True)
    versus = tool("circuit", model, *given, "--token", "a", "--against", "b")
    assert versus["answer"] != versus["against"] and versus["score"] != found["score"]
    assert "same token" in tool("circuit", model, *given, "--token", "a", "--against", "a",
                                fails=True)


def test_concepts_become_a_patch(tool, llama_model_path, tmp_path) -> None:
    from test_concepts import make_set
    from tensortrace.exec import ModelDesc

    model = llama_model_path
    with GGUFFile(model) as gguf:
        make_set(tmp_path / "set", ModelDesc.from_gguf(gguf))
    (tmp_path / "a.txt").write_text("abab\nabba\nbaab\naabb\n")
    (tmp_path / "b.txt").write_text("cdcd\ncddc\ndccd\nccdd\n")
    sides = ("--a", "@a.txt", "--b", "@b.txt", "--set", "set")
    found = tool("concepts", model, *sides, "--top", 8, "--out", "names.txt")
    assert len(found["concepts"]) == 8 <= found["separate"] and "10 or more" in found["warning"]
    names = (tmp_path / "names.txt").read_text().split()
    assert names == [c["concept"] for c in found["concepts"] if c["writes_more_in_b"] > 0]
    assert all(abs(c["active_in_b"] - c["active_in_a"]) >= 0.5 for c in found["concepts"])
    assert "exists" in tool("concepts", model, *sides, "--out", "names.txt", fails=True)
    assert "both" in tool("concepts", model, "--a", "ab", "--set", "set", fails=True)
    assert "leave out" in tool("concepts", model, *sides, "--prompt", "ab", fails=True)

    tool("patch", "new", model, "p.json")
    add = ("patch", "add", "p.json", "--concepts", "@names.txt", "--set", "set",
           "--tokenizer", "char")
    assert "--prompt" in tool(*add, fails=True)
    added = tool(*add, "--prompt", "@a.txt", "--prompt", "@b.txt")
    assert [f["concept"] for f in added["fit"]] == names
    assert all(f["examples"] > 0 for f in added["fit"])
    assert added["operations"][0].startswith("switch off concept")
    before, after = (tool("ask", model, "--prompt", "cdcd", *extra)["results"][0]["next"]
                     for extra in ((), ("--patch", "p.json")))
    assert before != after
    tool("patch", "export", "p.json", "edited.gguf")
    again = tool("ask", tmp_path / "edited.gguf", "--prompt", "cdcd")["results"][0]["next"]
    assert again[0]["p"] == pytest.approx(after[0]["p"], abs=2e-2)
