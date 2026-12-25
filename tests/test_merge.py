"""Children of two models: the text bridge, the gate, the stitch and the commands."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from tensortrace.analysis import merge
from tensortrace.cli import main
from tensortrace.exec import CharTokenizer
from tensortrace.exec.batch import BatchRunner, generate
from tensortrace.exec.child import Blend, ChildFile, Gate, Parent, Stitch, Translation, track
from tensortrace.exec.vocabulary import Interpreter, Vocabulary
from tensortrace.gguf import GGUFFile

VOCAB = 64


def _vocabulary(*tokens: str) -> Vocabulary:
    """Tokens in the GPT-2 way of writing them; the last one ends the text."""
    gguf = SimpleNamespace(
        tensor_infos={"token_embd.weight": SimpleNamespace(shape=(len(tokens), 4))},
        metadata={"tokenizer.ggml.model": "gpt2", "tokenizer.ggml.tokens": list(tokens)})
    return Vocabulary(gguf, SimpleNamespace(eos_token_id=len(tokens) - 1))


def test_predictions_move_between_vocabularies() -> None:
    listener = _vocabulary("a", "b", "ab", "abc", "Ġcat", "Ġ", "<eos>")
    writer = _vocabulary("a", "b", "c", "Ġc", "at", "é", "<eos>")
    assert listener.texts[4] == b" cat" and listener.texts[-1] is None
    bridge = Interpreter(listener, writer)
    own = np.array([.2, .2, .2, .1, .1, .1, .1])
    # "ab" and "abc" begin with the writer's "a", " cat" with its " c"; the listener
    # would write "at" as "a" and more, so the writer decides between "a" and "at"
    said = bridge.interpret(bridge.groups(np.array([.1, .2, .2, .1, .3, 0, .1])), own)
    np.testing.assert_allclose(said, [.8 / 3, .2, 0, .3, .4 / 3, 0, .1], atol=1e-9)
    # after "a" it may have wanted "ab" or "abc" instead: both go on with "b"
    before = np.array([.5, 0, .25, .25, 0, 0, 0])
    now = np.array([0, 0, 0, 0, 1., 0, 0])
    said = bridge.interpret(bridge.groups(now, before, 0), own)
    np.testing.assert_allclose(said, [0, .5, 0, .5, 0, 0, 0], atol=1e-9)
    assert bridge.groups(None, before, begun=b"zz") is None


def test_the_gate_finds_out_who_is_right() -> None:
    rng = np.random.default_rng(0)
    good = np.repeat([True, False], 300)        # the listener knows the first text only
    other, own = np.where(good, .6, .01), np.where(good, .05, .5)
    sure = rng.uniform(1, 2, 600)
    inputs = np.concatenate([Gate.inputs(np.log2(other / own)[part], sure[part], sure[part])
                             for part in (good, ~good)])
    gate = Gate.fit(inputs, own, other)
    share = gate(inputs)
    assert share[20:300].min() > .8 and share[320:].max() < .2
    child = share * other + (1 - share) * own
    assert np.log(child).sum() > max(np.log(own).sum(), np.log(other).sum())


def test_the_gate_only_knows_the_past() -> None:
    sure = np.ones(5)
    a = Gate.inputs(np.array([1., 2, 3, 4, 5]), sure, sure)
    b = Gate.inputs(np.array([1., 2, -3, 4, 5]), sure, sure)
    np.testing.assert_array_equal(a[:3], b[:3])
    assert not np.allclose(a[3], b[3])


def _parent(path) -> Parent:
    return Parent(GGUFFile(path), CharTokenizer(VOCAB))


def _alone(parent: Parent, prompt: str, count: int) -> str:
    runner = BatchRunner(parent.gguf, parent.tokenizer)
    return parent.tokenizer.decode(generate(runner, [parent.tokenizer.encode(prompt)],
                                            count)[0][0])


def test_reading_gives_each_place_its_chances(llama_model_path) -> None:
    parent = _parent(llama_model_path)
    readings = list(parent.read(["abc", "zyxwv"], (0, 1, 2)))
    ids, reach, chance, states = readings[1]
    assert reach.tolist() == [1, 2, 3, 4, 5] and np.allclose(chance.sum(axis=1), 1)
    alone = next(parent.read(["zyx"], (2,)))
    np.testing.assert_allclose(states[2][:3], alone[3][2], atol=1e-4)
    np.testing.assert_allclose(chance[2], alone[2][2], atol=1e-5)
    np.testing.assert_allclose(states[0], parent.runner.embed(ids))


def test_a_blend_of_a_model_with_itself_is_that_model(llama_model_path) -> None:
    child = Blend(_parent(llama_model_path), _parent(llama_model_path),
                  Gate(np.array([.3, 1, 1, .2, .2])))
    said = child.write("hello", 8)
    assert said["text"] == _alone(child.writer, "hello", 8)
    assert .1 < said["listener_share"] < .9


@pytest.mark.parametrize("side", (-30, 30))
def test_a_gate_can_leave_it_to_one_parent(llama_model_path, qwen3_style_model_path, side) -> None:
    parents = _parent(llama_model_path), _parent(qwen3_style_model_path)
    said = Blend(*parents, Gate(np.array([side, 0, 0, 0, 0.]))).write("hello", 6)
    assert said["text"] == _alone(parents[side > 0], "hello", 6)


def test_writing_agrees_with_reading(llama_model_path, qwen3_style_model_path) -> None:
    # what decides about the next token is the same as when passages are scored
    writer, listener = _parent(llama_model_path), _parent(qwen3_style_model_path)
    child = Blend(writer, listener, Gate(np.array([.2, .5, .5, -.3, .4])))
    first = child.write("QRS#$%", 1)["first"]
    text = "QRS#$%&"                # its last token is the one that is predicted
    row = track(child.interpreter, *(next(p.read([text])) for p in (writer, listener)), text)
    token = writer.tokenizer.encode(text)[-1]
    assert first[token] == pytest.approx(row.child(child.gate)[-1], rel=1e-4)


def test_a_perfect_translation_changes_nothing(llama_model_path) -> None:
    first, second = _parent(llama_model_path), _parent(llama_model_path)
    width = second.runner.model.hidden_dim
    start = next(second.read(["h"], (1,)))[3][1][0]
    same = Translation([(0, 1)], 1, np.zeros(width), np.ones(width), np.eye(width),
                       np.zeros(width), start)
    assert Stitch(first, second, same).write("hello", 8)["text"] == _alone(second, "hello", 8)
    with pytest.raises(ValueError, match="plain text"):
        Stitch(first, second, same).write("hello", 1, chat=True)


def test_passages_keep_the_layout_and_the_end() -> None:
    text = "\n\n".join(" ".join(f"w{i}.{j}" for j in range(50)) for i in range(30))
    parts = merge.split_text(text)
    assert len(parts) == 20 and "\n\n" in parts[0] and parts[-1].endswith("w29.49")
    assert len(merge.split_text(text, 7)) == 7


@pytest.fixture
def files(tmp_path, monkeypatch, llama_model_path, qwen3_style_model_path):
    monkeypatch.setattr(merge, "_WORDS", 6)     # the test models read 64 tokens
    rng = np.random.default_rng(0)
    for name in ("one.txt", "two.txt"):
        (tmp_path / name).write_text(" ".join(
            "".join(rng.choice(list("QRSTUV"), 4)) for _ in range(150)))
    (tmp_path / "t.jsonl").write_text('{"prompt": "QRS", "avoid": "zz"}\n'
                                      '{"prompt": "RST", "expect": "no such answer"}')
    monkeypatch.chdir(tmp_path)
    return str(llama_model_path), str(qwen3_style_model_path)


def _run(capsys, *args, code: int = 0) -> dict:
    more = () if args[0] == "show" else ("--tokenizer", "char")
    found = main(["merge", *map(str, args), *more])
    out = json.loads(capsys.readouterr().out)
    assert found == code, out
    return out


@pytest.mark.parametrize("method", ("blend", "stitch"))
def test_command_line(files, capsys, tmp_path, method) -> None:
    files = files[::-1]                 # the second needs two layers for a stitch
    made = _run(capsys, "new", *files, "--text", "one.txt", "--text", "two.txt",
                "--out", "kid.npz", "--method", method)
    assert [r["text"] for r in made["bits_per_word"]] == ["one.txt", "two.txt"]
    assert all(r[k] > 0 for r in made["bits_per_word"] for k in ("a", "b", "child"))
    assert _run(capsys, "show", "kid.npz") == made
    assert not list(tmp_path.glob("*.part"))
    asked = _run(capsys, "ask", "kid.npz", "--prompt", "QRS", "--tokens", 4, "--parents")
    assert asked["results"][0].keys() >= {"text", "next", "a", "b"}
    scored = _run(capsys, "eval", "kid.npz", "--tests", "t.jsonl", "--tokens", 4)
    assert scored["passed"] == {"a": 1, "b": 1, "child": 1} and scored["passed_by_a_or_b"] == 1
    assert "exists" in _run(capsys, "new", *files, "--text", "one.txt", "--out", "kid.npz",
                            code=2)["error"]


def test_mistakes_are_explained(files, capsys, tmp_path, llama_moe_model_path) -> None:
    a, b = files
    (tmp_path / "short.txt").write_text("too short")
    (tmp_path / "keep.jsonl").write_text('{"prompt": "QRS", "kind": "keep"}')

    def new(*args, text="one.txt"):
        return _run(capsys, "new", *args, "--text", text, "--out", "x.npz", code=2)["error"]
    assert "too short" in new(a, b, text="short.txt")
    assert "mixture-of-experts" in new(a, llama_moe_model_path)
    assert "swap" in new(a, b, "--method", "stitch", "--writer", "a")
    assert "--method stitch" in new(a, b, "--join", "1,1")
    assert "two layers" in new(a, b, "--method", "stitch", "--join", "1")
    assert "join after" in new(a, b, "--method", "stitch", "--join", "0,1")
    assert not (tmp_path / "x.npz").exists()
    _run(capsys, "new", a, b, "--text", "one.txt", "--out", "x.npz")
    assert "needs expect" in _run(capsys, "eval", "x.npz", "--tests", "keep.jsonl",
                                  code=2)["error"]
    assert "was not made by" in _run(capsys, "ask", "one.txt", "--prompt", "a", code=2)["error"]
    child = ChildFile.load("x.npz")
    child.parents.reverse()             # each file is now taken for the other
    child.parents[0]["file"], child.parents[1]["file"] = (
        child.parents[1]["file"], child.parents[0]["file"])
    child.save("y.npz")
    assert "is not the" in _run(capsys, "ask", "y.npz", "--prompt", "a", code=2)["error"]
    child.parents[0]["file"] = "gone.gguf"
    child.save("y.npz")
    assert "not at" in _run(capsys, "ask", "y.npz", "--prompt", "a", code=2)["error"]
