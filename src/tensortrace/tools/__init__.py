"""Commands for scripts and LLM agents: learn about a model, patch it, score it.

Every function returns plain data for JSON. The command line prints it; other
front ends can call the same functions. Heads and neurons are always named
``L16.H14`` and ``L18.N2549``.

Each command has an ``add_`` function for its options, a ``run_`` function that
checks them before the model is loaded, and a function that does the work.
"""

from __future__ import annotations

import argparse
import json
import sys

from tensortrace.tools import ask, concepts, evaluate, explain, merge, patch
from tensortrace.tools.base import Session

__all__ = ["COMMANDS", "ERRORS", "Session", "add_parsers", "error_text", "perform", "run"]

#: Every command: what adds its options, and what carries it out. In the order of ``--help``.
COMMANDS = {
    "ask": (ask.add_ask, ask.run_ask),
    "contrast": (ask.add_contrast, ask.run_contrast),
    "eval": (evaluate.add_eval, evaluate.run_eval),
    "search": (evaluate.add_search, evaluate.run_search),
    "sweep": (evaluate.add_sweep, evaluate.run_sweep),
    "log": (evaluate.add_log, evaluate.run_log),
    "explain": (explain.add_explain, explain.run_explain),
    "survey": (explain.add_survey, explain.run_survey),
    "look": (explain.add_look, explain.run_look),
    "swap": (ask.add_swap, ask.run_swap),
    "steer": (ask.add_steer, ask.run_steer),
    "concepts": (concepts.add_concepts, concepts.run_concepts),
    "circuit": (concepts.add_circuit, concepts.run_circuit),
    "patch": (patch.add_patch, patch.run_patch),
    "align": (merge.add_align, merge.run_align),
    "merge": (merge.add_merge, merge.run_merge),
}

#: What a wrong input can raise; anything else is a bug in TensorTrace.
ERRORS = (KeyError, ValueError, IndexError, NotImplementedError, OSError, ImportError)


def add_parsers(sub) -> None:
    """Add the commands to the ``tensortrace`` parser."""
    for add, _run in COMMANDS.values():
        add(sub)


def run(args: argparse.Namespace) -> int:
    """Carry out a parsed command. Standard output is always one JSON object."""
    try:
        result, code = perform(args), 0
    except ERRORS as exc:
        result, code = {"error": error_text(exc)}, 2
    print(json.dumps(result, ensure_ascii=False, indent=2 if sys.stdout.isatty() else None))
    return code


def error_text(exc: Exception) -> str:
    return str(exc.args[0] if isinstance(exc, KeyError) and exc.args else exc)


def perform(args: argparse.Namespace, session: Session | None = None) -> dict:
    """Carry out a command, with the model in ``session`` if one is open."""
    if getattr(args, "tokens", 0) < 0 or getattr(args, "top", 1) < 1:
        raise ValueError("--tokens cannot be negative and --top must be at least 1")
    return COMMANDS[args.command][1](args, session)
