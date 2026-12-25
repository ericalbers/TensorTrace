"""One model's predictions in another model's tokens.

Tokenizers cut text in different places, so "the next token" means something
else to each model. What both predict is text. :class:`Vocabulary` holds every
token's bytes, and :class:`Interpreter` turns the listening model's chances
into chances for the writing model's tokens:

- Tokens are put in *groups* that begin with the same text. The listener says
  how likely each group is, the writer how the tokens within a group compare.
- If the text so far ends in the middle of a word, the listener may have wanted
  a longer token there. So its previous prediction counts too: tokens that
  begin with its last token and go on.
"""

from __future__ import annotations

from bisect import bisect_left
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from tensortrace.gguf import GGUFFile

_CONTROL = 3            # tokenizer.ggml.token_type of tokens that are not text


def _byte_letters() -> dict[str, int]:
    """The letters that GPT-2 style vocabularies write bytes with."""
    plain = [*range(33, 127), *range(161, 173), *range(174, 256)]
    others = [b for b in range(256) if b not in plain]
    return {chr(b): b for b in plain} | {chr(256 + i): b for i, b in enumerate(others)}


class Vocabulary:
    """The text of every token, as bytes; ``None`` for control tokens."""

    def __init__(self, gguf: "GGUFFile", tokenizer) -> None:
        size = gguf.tensor_infos["token_embd.weight"].shape[0]
        tokens = gguf.metadata.get("tokenizer.ggml.tokens")
        kinds = gguf.metadata.get("tokenizer.ggml.token_type")
        self.eos = int(tokenizer.eos_token_id)
        if not tokens:
            self.texts = [tokenizer.decode([i]).encode() for i in range(size)]
        elif gguf.metadata.get("tokenizer.ggml.model") == "gpt2":
            letters = _byte_letters()
            self.texts = [bytes(letters[c] for c in t) if all(c in letters for c in t)
                          else t.encode() for t in tokens]
        else:                                           # SentencePiece
            self.texts = [bytes([int(t[3:5], 16)]) if len(t) == 6 and t.startswith("<0x")
                          else t.replace("▁", " ").encode() for t in tokens]
        self.texts = (self.texts + [None] * size)[:size]    # models pad their vocabulary
        for i in range(size):
            if not self.texts[i] or i == self.eos or (
                    kinds is not None and i < len(kinds) and kinds[i] == _CONTROL):
                self.texts[i] = None
        self.ids: dict[bytes, int] = {}
        for i, text in enumerate(self.texts):
            if text is not None:
                self.ids.setdefault(text, i)

    def __len__(self) -> int:
        return len(self.texts)

    def longest(self, text: bytes) -> bytes | None:
        """The longest token that ``text`` begins with."""
        for end in range(len(text), 0, -1):
            if text[:end] in self.ids:
                return text[:end]
        return None


class Interpreter:
    def __init__(self, listener: Vocabulary, writer: Vocabulary) -> None:
        self.listener, self.writer = listener, writer
        self._groups: dict[bytes, int] = {}
        # group 0: tokens that the listener has no word for
        self.of_writer = np.array([self._group(t) for t in writer.texts])
        self.count = len(self._groups) + 2
        self._end = self.count - 1
        if 0 <= writer.eos < len(writer):
            self.of_writer[writer.eos] = self._end
        self.of_listener = np.array([self._place(t) for t in listener.texts])
        if 0 <= listener.eos < len(listener):
            self.of_listener[listener.eos] = self._end
        self._sorted = sorted(listener.ids)
        self._beyond: dict[bytes, tuple[np.ndarray, np.ndarray]] = {}

    def _group(self, text: bytes | None) -> int:
        begins = self.listener.longest(text) if text is not None else None
        return 0 if begins is None else self._groups.setdefault(begins, len(self._groups) + 1)

    def _place(self, text: bytes | None) -> int:
        """The group of the token that the writer would begin this text with."""
        begins = self.writer.longest(text) if text is not None else None
        return 0 if begins is None else int(self.of_writer[self.writer.ids[begins]])

    def _longer(self, text: bytes) -> tuple[np.ndarray, np.ndarray]:
        """The listener's tokens that go on after ``text``, and the groups of the rest."""
        if text not in self._beyond:
            if len(self._beyond) > 5000:
                self._beyond.clear()
            ids, groups = [], []
            for i in range(bisect_left(self._sorted, text), len(self._sorted)):
                token = self._sorted[i]
                if not token.startswith(text):
                    break
                if len(token) > len(text):
                    ids.append(self.listener.ids[token])
                    groups.append(self._place(token[len(text):]))
            self._beyond[text] = np.array(ids, dtype=int), np.array(groups, dtype=int)
        return self._beyond[text]

    def groups(self, now: np.ndarray | None, before: np.ndarray | None = None,
               last: int = -1, begun: bytes = b"") -> np.ndarray | None:
        """How likely the listener finds each group of the writer's tokens next.

        ``now`` are its chances at the end of the text, ``before`` those one
        token earlier, and ``last`` the token in between. If its tokens do not
        end where the text does, leave out ``now`` and give the text ``begun``
        since the place that ``before`` stands for. ``None``: it cannot say.
        """
        out = np.zeros(self.count)
        if now is not None:
            stay = 1.0 if before is None else float(before[last])
            out += stay * np.bincount(self.of_listener, now, self.count)
            begun = (self.listener.texts[last] or b"") if before is not None else b""
        if before is not None and begun:
            ids, groups = self._longer(begun)
            if len(ids):
                out += np.bincount(groups, before[ids], self.count)
        out[0] = 0.0
        total = out.sum()
        return out / total if total > 1e-6 else None

    def interpret(self, groups: np.ndarray, own: np.ndarray) -> np.ndarray:
        """The listener's chances for every token of the writer, whose own are ``own``."""
        share = np.bincount(self.of_writer, own, self.count)
        return groups[self.of_writer] * own / np.maximum(share[self.of_writer], 1e-30)
