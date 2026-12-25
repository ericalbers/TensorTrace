"""``tensortrace serve``: the agent commands as MCP tools, with the model kept open.

The Model Context Protocol over standard input and output: one JSON-RPC
message per line. The tools are made from the command line's own parsers, so
both always take the same options. Requests are carried out one at a time.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import sys
import traceback
from pathlib import Path
from typing import IO

from tensortrace import __version__, tools

PROTOCOLS = ("2025-06-18", "2025-03-26", "2024-11-05")
_NOT_OFFERED = {"help", "model", "tokenizer"}       # the server has its model
_FILES = {"patch", "out", "tests", "check", "direction", "words", "text", "other",
          "set_folder"}         # options that name one file
_PROMPTS = {"prompt", "a", "b", "concepts"}                     # these may be "@file"

_INTRO = """\
Study and patch the language model {name}. Heads and neurons are named L16.H14 and L18.N2549.
The loop: write tests (JSON lines: {{"prompt": .., "kind": "change" or "keep", "expect": ..,
"avoid": ..}}) to a file; contrast two sets of prompts and save the direction with "out"; search
finds the best layer and strength by itself (sweep tries the ones you name); restore any with log; patch_export writes the model.
To understand it: explain a prediction, look at the parts it names, survey the layers.
swap tests which parts cause an answer, by copying activity between two prompts' runs; steer
pushes the model along a saved direction without changing it.
concepts and circuit need a published concept set: the parts a prompt activates, and how they lead
to its answer. patch_add with "concepts" and example prompts changes them in the weights.
align compares its latent space with another model's.
"keep" tests guard what must stay the same. File names are relative to {folder}, and only
files inside it can be used. Prompts may be "@file" with one prompt per line."""


class ServeError(Exception):
    """A malformed request, with its JSON-RPC code."""

    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code


class Server:
    def __init__(self, session: tools.Session, folder: str | Path = ".") -> None:
        self.session = session
        self.folder = Path(folder).resolve()
        self.commands: dict[str, tuple[argparse.ArgumentParser, dict]] = {}
        parser = argparse.ArgumentParser()
        tools.add_parsers(parser.add_subparsers(dest="command"))
        for command, sub in _choices(parser).items():
            if command == "merge":          # needs two models of its own
                continue
            nested = _choices(sub)
            for action, inner in (nested or {"": sub}).items():
                name = f"{command}_{action}" if action else command
                self.commands[name] = (inner, {"command": command, "action": action})
        self._help = _helps(parser)

    # ------------------------------------------------------------- the tools

    def tools(self) -> list[dict]:
        out = []
        for name, (parser, _) in self.commands.items():
            options = _options(parser)
            schema: dict = {"type": "object", "additionalProperties": False,
                            "properties": {o.dest: _schema(o) for o in options}}
            required = [o.dest for o in options if o.required]
            if required:
                schema["required"] = required
            text = self._help[name].removeprefix("JSON: ")
            for group in parser._mutually_exclusive_groups:
                text += "; give exactly one of " + ", ".join(
                    o.dest for o in group._group_actions)
            out.append({"name": name, "description": text, "inputSchema": schema})
        return out

    def call(self, name: str, given: dict) -> dict:
        if name not in self.commands:
            raise ServeError(-32602, f"unknown tool {name!r}")
        if not isinstance(given, dict):
            raise ServeError(-32602, "arguments must be an object")
        parser, fixed = self.commands[name]
        options = {o.dest: o for o in _options(parser)}
        if unknown := set(given) - set(options):
            raise ValueError(f"{name} has no option {sorted(unknown)[0]!r}; "
                             f"it takes {', '.join(options)}")
        values = {o.dest: o.default for o in parser._actions if o.dest != "help"}
        values |= {"model": "", "tokenizer": "auto", **fixed}
        for key, value in given.items():
            values[key] = _checked(options[key], value)
        if missing := [k for k, o in options.items() if o.required and k not in given]:
            raise ValueError(f"{name} needs {', '.join(missing)}")
        for group in parser._mutually_exclusive_groups:
            names = [o.dest for o in group._group_actions]
            if sum(bool(values[n]) for n in names) != 1:
                raise ValueError(f"{name} needs exactly one of {', '.join(names)}")
        for key, value in values.items():
            if key in _FILES and value:
                values[key] = self._inside(value)
            elif key in _PROMPTS and isinstance(value, list):
                values[key] = ["@" + self._inside(v[1:]) if v.startswith("@") else v
                               for v in value]
        return tools.perform(argparse.Namespace(**values), self.session)

    def _inside(self, name: str) -> str:
        path = (self.folder / name).resolve()
        if not path.is_relative_to(self.folder):
            raise ValueError(f"{name} is outside {self.folder}; start the server with "
                             "another --folder to use it")
        return os.path.relpath(path)

    # ---------------------------------------------------------- the protocol

    def answer(self, message) -> dict | None:
        """The reply to one message, or ``None`` for a notification."""
        number = message.get("id") if isinstance(message, dict) else None
        try:
            if not isinstance(message, dict) or not isinstance(message.get("method"), str):
                if isinstance(message, dict) and ("result" in message or "error" in message):
                    return None
                raise ServeError(-32600, "not a JSON-RPC request")
            params = message.get("params") or {}
            if "id" not in message:
                return None
            if not isinstance(params, dict):
                raise ServeError(-32602, "params must be an object")
            return {"jsonrpc": "2.0", "id": number,
                    "result": self._result(message["method"], params)}
        except ServeError as exc:
            return {"jsonrpc": "2.0", "id": number,
                    "error": {"code": exc.code, "message": str(exc)}}

    def _result(self, method: str, params: dict) -> dict:
        if method == "initialize":
            asked = params.get("protocolVersion")
            return {"protocolVersion": asked if asked in PROTOCOLS else PROTOCOLS[0],
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "tensortrace", "version": __version__},
                    "instructions": _INTRO.format(name=self.session.gguf.name,
                                                  folder=self.folder)}
        if method == "ping":
            return {}
        if method == "tools/list":
            return {"tools": self.tools()}
        if method != "tools/call":
            raise ServeError(-32601, f"unknown method {method}")
        failed = False
        try:
            found = self.call(str(params.get("name")), params.get("arguments") or {})
        except tools.ERRORS as exc:
            found, failed = {"error": tools.error_text(exc)}, True
        except ServeError:
            raise
        except Exception as exc:        # a bug must not end the session
            traceback.print_exc(file=sys.stderr)
            found, failed = {"error": f"internal error: {type(exc).__name__}: {exc}"}, True
        return {"content": [{"type": "text", "text": json.dumps(found, ensure_ascii=False)}],
                "isError": failed}

    def run(self, source: IO[str], target: IO[str]) -> None:
        for line in source:
            if not line.strip():
                continue
            try:
                reply = self.answer(json.loads(line))
            except json.JSONDecodeError as exc:
                reply = {"jsonrpc": "2.0", "id": None,
                         "error": {"code": -32700, "message": f"not JSON: {exc}"}}
            if reply is not None:
                target.write(json.dumps(reply, ensure_ascii=False) + "\n")
                target.flush()


def serve(model: str, tokenizer: str = "auto", folder: str = ".") -> int:
    if not Path(folder).is_dir():
        raise ValueError(f"{folder} is not a folder")
    # nothing but replies may reach standard output, whatever a library prints
    with os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8") as target:
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        sys.stdin.reconfigure(encoding="utf-8")
        with contextlib.redirect_stdout(sys.stderr), tools.Session(model, tokenizer) as session:
            session.gguf.path = session.gguf.path.absolute()     # before the folder changes
            os.chdir(folder)
            print(f"tensortrace: serving {session.gguf.name} in {os.getcwd()}", file=sys.stderr)
            with contextlib.suppress(KeyboardInterrupt, BrokenPipeError):
                Server(session, ".").run(sys.stdin, target)
    return 0


# --------------------------------------------------- reading the command line

def _choices(parser: argparse.ArgumentParser) -> dict[str, argparse.ArgumentParser]:
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            return dict(action.choices)
    return {}


def _helps(parser: argparse.ArgumentParser, before: str = "") -> dict[str, str]:
    out = {}
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            for choice in action._choices_actions:
                out[before + choice.dest] = choice.help or ""
            for name, sub in action.choices.items():
                out |= _helps(sub, f"{before}{name}_")
    return out


def _options(parser: argparse.ArgumentParser) -> list[argparse.Action]:
    return [a for a in parser._actions if a.dest not in _NOT_OFFERED]


def _is_list(option: argparse.Action) -> bool:
    return isinstance(option, argparse._AppendAction) or option.nargs in ("+", "*")


def _schema(option: argparse.Action) -> dict:
    if option.nargs == 0:
        kind: dict = {"type": "boolean"}
    else:
        kind = {"type": {int: "integer", float: "number"}.get(option.type, "string")}
        if option.choices:
            kind["enum"] = list(option.choices)
        if _is_list(option):
            kind = {"type": "array", "items": kind}
    if option.help:
        kind["description"] = option.help
    if option.default not in (None, "", False, []):
        kind["default"] = option.default
    return kind


def _checked(option: argparse.Action, value):
    """The value as the command line would have given it."""
    def one(item):
        if option.type in (int, float):
            good = isinstance(item, (int, float)) and not isinstance(item, bool) and (
                option.type is float or (math.isfinite(item) and item == int(item)))
            if good:
                return option.type(item)
        elif isinstance(item, str):
            if option.choices and item not in option.choices:
                raise ValueError(f"{option.dest} must be one of {', '.join(option.choices)}")
            return item
        elif isinstance(item, (int, float)) and not isinstance(item, bool):
            return str(item)            # a number where a list such as "0.5,1" is meant
        raise ValueError(f"{option.dest} cannot be {item!r}")
    if option.nargs == 0:
        if not isinstance(value, bool):
            raise ValueError(f"{option.dest} must be true or false")
        return value
    if _is_list(option):
        return [one(item) for item in (value if isinstance(value, list) else [value])]
    return one(value)
