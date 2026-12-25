"""The MCP server: its messages, its tools, and what it refuses."""

from __future__ import annotations

import json
import subprocess
import sys

import pytest

from tensortrace.serve import Server
from tensortrace.tools import Session


@pytest.fixture()
def server(llama_model_path, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with Session(llama_model_path, "char") as session:
        yield Server(session, tmp_path)


def _call(server, name, fails=False, **arguments):
    reply = server.answer({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                           "params": {"name": name, "arguments": arguments}})["result"]
    found = json.loads(reply["content"][0]["text"])
    assert reply["isError"] == fails, found
    return found["error"] if fails else found


def test_tools_describe_the_command_line(server) -> None:
    listed = server.answer({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})["result"]["tools"]
    by_name = {tool["name"]: tool for tool in listed}
    assert set(by_name) == {"ask", "contrast", "eval", "sweep", "search", "log", "explain", "survey",
                            "look", "swap", "steer", "concepts", "circuit", "align", "patch_new", "patch_add",
                            "patch_undo", "patch_show", "patch_export"}
    ask = by_name["ask"]["inputSchema"]
    assert ask["required"] == ["prompt"] and ask["properties"]["prompt"]["type"] == "array"
    assert ask["properties"]["chat"]["type"] == "boolean"
    assert "exactly one of" in by_name["patch_add"]["description"]
    for tool in listed:
        assert tool["description"] and "model" not in tool["inputSchema"]["properties"]
        assert all(o.get("type") and o.get("description")
                   for name, o in tool["inputSchema"]["properties"].items() if name != "how")


def test_the_loop_over_mcp(server, tmp_path) -> None:
    (tmp_path / "t.jsonl").write_text('{"prompt": "abc", "avoid": "zz"}')
    (tmp_path / "a.txt").write_text("ab\nabc\n")
    assert _call(server, "contrast", a=["@a.txt"], b=["xy", "xyz"], out="d.npz")["saved"]
    _call(server, "patch_new", patch="p.json")
    _call(server, "patch_add", patch="p.json", scale=["L0.H1"], factor=0)
    shown = _call(server, "patch_add", patch="p.json", direction="d.npz", layer=1, strength=1)
    assert len(shown["operations"]) == 2
    assert "score" in _call(server, "eval", tests="t.jsonl", patch="p.json", tokens=2)
    found = _call(server, "sweep", tests="t.jsonl", direction="d.npz", strength="1,2", tokens=2)
    assert found["tried"] == 2 and _call(server, "log", tests="t.jsonl")["attempts"] == 3
    assert _call(server, "patch_export", patch="p.json", out="n.gguf")["tensors_changed"]
    # what is kept between calls does not leak from one patch into another
    first = _call(server, "ask", prompt=["abc"])
    assert _call(server, "ask", prompt=["abc"], patch="p.json") != first
    assert _call(server, "ask", prompt=["abc"]) == first


def test_understanding_over_mcp(server, tmp_path) -> None:
    found = _call(server, "explain", prompt="abc", top=3)
    part = next(r["part"] for r in found["parts"] if r["part"] != "embedding")
    assert _call(server, "look", parts=[part])["parts"][0]["part"] == part
    # a survey is kept, but not for another patch
    plain = _call(server, "survey")
    assert len(server.session._surveys) == 1
    _call(server, "patch_new", patch="p.json")
    _call(server, "patch_add", patch="p.json", weights="blk.0.ffn_down.weight", how="scale",
          value=-9)
    assert _call(server, "survey", patch="p.json") != plain
    assert _call(server, "survey") == plain and len(server.session._surveys) == 2
    assert "outside" in _call(server, "survey", fails=True, words="/etc/passwd")
    assert "cannot be" in _call(server, "explain", fails=True, prompt=["a"])


def test_mistakes_are_answers_not_crashes(server, tmp_path) -> None:
    for name, arguments, hint in (
            ("ask", {}, "needs prompt"), ("ask", {"prompt": ["a"], "model": "x"}, "no option"),
            ("ask", {"prompt": ["a"], "tokens": "many"}, "tokens cannot be"),
            ("ask", {"prompt": ["a"], "chat": 1}, "true or false"),
            ("ask", {"prompt": ["@../x"]}, "outside"),
            ("patch_new", {"patch": "/etc/x.json"}, "outside"),
            ("patch_new", {"patch": "../x.json"}, "outside"),
            ("patch_add", {"patch": "p.json"}, "exactly one of")):
        assert hint in _call(server, name, fails=True, **arguments)
    (tmp_path / "way-out").symlink_to("/etc")
    assert "outside" in _call(server, "patch_show", fails=True, patch="way-out/passwd")

    def code(message):
        return server.answer(message)["error"]["code"]
    assert code({"jsonrpc": "2.0", "id": 1, "method": "nope"}) == -32601
    assert code({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                 "params": {"name": "nope"}}) == -32602
    assert code([1]) == -32600
    assert server.answer({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None


def test_the_process_speaks_only_json(llama_model_path, tmp_path) -> None:
    asked = [{"jsonrpc": "2.0", "id": 1, "method": "initialize",
              "params": {"protocolVersion": "2024-11-05"}},
             {"jsonrpc": "2.0", "method": "notifications/initialized"},
             {"jsonrpc": "2.0", "id": 2, "method": "tools/call",
              "params": {"name": "ask", "arguments": {"prompt": ["é"], "tokens": 1}}}]
    done = subprocess.run(
        [sys.executable, "-m", "tensortrace.cli", "serve", str(llama_model_path), "--folder",
         str(tmp_path), "--tokenizer", "char"], capture_output=True, timeout=60,
        input=("\n".join(map(json.dumps, asked)) + "\nnot json\n").encode())
    replies = [json.loads(line) for line in done.stdout.decode().splitlines()]
    assert done.returncode == 0 and [r["id"] for r in replies] == [1, 2, None], done.stderr
    assert replies[0]["result"]["protocolVersion"] == "2024-11-05"
    assert replies[2]["error"]["code"] == -32700


def test_concepts_over_mcp(server, tmp_path) -> None:
    from test_concepts import make_set

    make_set(tmp_path / "set", server.session.base.model)
    given = {"prompt": "abcd", "set_folder": "set"}
    found = _call(server, "concepts", **given, common=True, top=2)
    names = [row["concept"] for row in found["concepts"]]
    tested = _call(server, "concepts", names=names, **given, factor="0")
    assert [row["concept"] for row in tested["concepts"]] == names and len(tested["tests"]) == 1
    assert "outside" in _call(server, "concepts", prompt="abcd", set_folder="..", fails=True)


def test_a_relative_model_path_survives_the_change_of_folder(llama_model_path, tmp_path) -> None:
    (tmp_path / "work").mkdir()
    code = ("import sys, os, tensortrace.tools as t\n"
            "from tensortrace.serve import Server, serve\n"
            "Server.run = lambda self, *_: print('AT', self.session.gguf.path, file=sys.stderr)\n"
            "serve(sys.argv[1], 'char', sys.argv[2])")
    done = subprocess.run([sys.executable, "-c", code, llama_model_path.name, str(tmp_path / "work")],
                          cwd=llama_model_path.parent, capture_output=True, text=True, timeout=60)
    assert f"AT {llama_model_path}" in done.stderr, done.stderr
