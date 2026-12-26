"""What the JSON commands share: the open model, and reading and checking their input."""

from __future__ import annotations

import argparse
import json
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from tensortrace.gguf import GGUFFile


LONG = 300                 # characters of a continuation that are shown


class Session:
    """An open model. What was decoded or run once is kept for the next command."""

    def __init__(self, model: str | Path, tokenizer: str = "auto") -> None:
        self.gguf = GGUFFile(model)
        self._choice = tokenizer
        self._tokenizers: dict[bool, object] = {}
        self._base = None
        self._fingerprint = ""
        self._originals: dict[tuple, tuple] = {}
        self._surveys: dict[tuple, object] = {}
        self._concepts: dict[str, tuple] = {}

    def __enter__(self) -> "Session":
        return self

    def __exit__(self, *_exc) -> None:
        self.gguf.close()

    def tokenizer(self, chat: bool = False):
        from tensortrace.cli import _make_tokenizer
        from tensortrace.exec import ChatTokenizer

        if False not in self._tokenizers:
            self._tokenizers[False] = _make_tokenizer(
                self.gguf, str(self.gguf.path), self._choice)
        if chat and True not in self._tokenizers:
            self._tokenizers[True] = ChatTokenizer(self._tokenizers[False], self.gguf.metadata)
        return self._tokenizers[chat]

    @property
    def base(self):
        """The original weights, decoded as they are needed."""
        from tensortrace.exec import KeepingStepper

        if self._base is None:
            self._base = KeepingStepper(self.gguf, self.tokenizer(), max_kv=1)
        return self._base

    @property
    def fingerprint(self) -> str:
        from tensortrace.edits.recipe import fingerprint

        self._fingerprint = self._fingerprint or fingerprint(self.gguf)
        return self._fingerprint

    def original(self, tests: list, chat: bool, tokens: int):
        """The tests run without a patch."""
        from tensortrace.analysis.evaluate import run_tests

        key = (tuple(tests), chat, tokens)
        if key not in self._originals:
            if len(self._originals) >= 8:       # scores are large
                self._originals.pop(next(iter(self._originals)))
            self._originals[key] = run_tests(
                self.gguf, self.tokenizer(chat), tests, None, tokens, self.base)
        return self._originals[key]

    def stepper(self, table=None, chat: bool = False, max_kv: int | None = None):
        """A stepper that shares the decoded weights."""
        from tensortrace.exec import KeepingStepper

        more = {} if max_kv is None else {"max_kv": max_kv}
        return KeepingStepper(self.gguf, self.tokenizer(chat), patch_table=table,
                              base=self.base, **more)

    def survey(self, patch=None, table=None, own_words: str = ""):
        """What the parts of the model do; measured once per patch and word list."""
        from tensortrace.analysis import survey

        key = (json.dumps(patch.ops if patch is not None else []), own_words)
        if key not in self._surveys:
            if len(self._surveys) >= 4:
                self._surveys.pop(next(iter(self._surveys)))
            self._surveys[key] = survey(self.gguf, self.tokenizer(), table,
                                        own_words=own_words, base=self.base)
        return self._surveys[key]

    def concepts(self, folder: str, say=lambda text: None) -> tuple:
        """The concept set in ``folder`` (or beside the model) and its triggers."""
        from tensortrace.analysis.concepts import ConceptSet, find_set, known_triggers

        if folder not in self._concepts:
            model = self.base.model
            where = folder or find_set(self.gguf.path, model)
            if where is None:
                raise ValueError("no concept set for this model lies beside it; download one "
                                 "(manual, section 5.22) or name its folder with --set")
            found = ConceptSet(where)
            found.check(model)
            self._concepts[folder] = found, known_triggers(
                self.gguf, self.tokenizer(), found, progress=say,
                base=self.base)
        return self._concepts[folder]


@contextmanager
def open_model(session: Session | None, model, tokenizer: str = "auto"):
    """The open session, or one that lasts for this command."""
    if session is not None:
        yield session
    else:
        with Session(model, tokenizer) as own:
            yield own


@contextmanager
def open_patched(args: argparse.Namespace, session: Session | None):
    """The model of a command and its ``--patch``: (session, patch, its table)."""
    from tensortrace.edits import Patch

    patch = Patch.load(args.patch) if args.patch else None
    with open_model(session, args.model, args.tokenizer) as session:
        yield session, patch, (patch.table(session.gguf, session.base)
                               if patch is not None else None)


def run_options(parser, chat: bool = True) -> None:
    parser.add_argument("--patch", default="", help="use the model with this patch")
    if chat:
        parser.add_argument("--chat", action="store_true", help="send prompts as chat "
                            "messages (for instruction-tuned models)")
    parser.add_argument("--tokenizer", choices=("auto", "char", "llamacpp"), default="auto")


def say(text: str) -> None:
    """Progress; standard output is for the result."""
    print(text, file=sys.stderr)


def read_prompts(given: list[str]) -> list[str]:
    """Texts as they are; ``@file`` stands for the lines of a file."""
    from tensortrace.analysis.surgeon import split_prompts

    out: list[str] = []
    for item in given:
        out += (split_prompts(Path(item[1:]).read_text(encoding="utf-8"))
                if item.startswith("@") else [item])
    if not out or not all(out):
        raise ValueError("a prompt is empty")
    return out


def read_words(path: str) -> str:
    """The text of a word list, or nothing if none was named."""
    return Path(path).read_text(encoding="utf-8") if path else ""


def read_layers(text: str) -> list[int] | None:
    if not text.strip():
        return None
    out: list[int] = []
    for part in text.split(","):
        first, dash, last = part.strip().partition("-")
        if not first.isdigit() or (dash and not last.isdigit()):
            raise ValueError(f"cannot read the layers {text!r}; write 10-20,25")
        found = range(int(first), int(last or first) + 1)
        if not found:
            raise ValueError(f"the layers {part.strip()} run backwards")
        out += found
    return sorted(set(out))


def read_numbers(text: str) -> list[float]:
    try:
        return list(dict.fromkeys(float(part) for part in text.split(",")))
    except ValueError:
        raise ValueError(f"cannot read the numbers {text!r}; write 0.5,1,1.5") from None


def find_token(session: Session, text: str, scores: np.ndarray) -> int:
    """The first token of a word, with or without a space before it, whichever
    is likelier here."""
    tokenizer = session.tokenizer()
    encode = getattr(tokenizer, "encode_special", tokenizer.encode)
    choices = [encode(form)[0] for form in dict.fromkeys((text, " " + text.lstrip(" ")))
               if form and encode(form)]
    if not choices:
        raise ValueError(f"{text!r} is not a word")
    return int(max(choices, key=lambda i: scores[i]))


def refuse_existing(path: str, force: bool) -> None:
    if Path(path).exists() and not force:
        raise ValueError(f"{path} exists already; choose another name or pass --force")


def rounded_mean(values) -> float:
    return round(float(np.mean(list(values))), 4)
