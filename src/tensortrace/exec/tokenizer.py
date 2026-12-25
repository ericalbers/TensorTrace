"""Tokenizer interface for the stepper (phase 4).

The spec's runtime executes model math itself, so tokenization is the one
piece of ecosystem machinery it borrows. The plan (IMPLEMENTATION-PLAN.md
Phase 0/5) calls for llama-cpp's tokenizer for byte-exact parity with the
ecosystem in v1; :class:`LlamaCppTokenizer` wraps it lazily so the heavy
dependency is only imported when actually used. :class:`CharTokenizer` exists
for synthetic/testing models and small demos.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence, runtime_checkable


@runtime_checkable
class Tokenizer(Protocol):
    """Minimal tokenizer contract used by the stepper."""

    @property
    def vocab_size(self) -> int: ...

    @property
    def eos_token_id(self) -> int: ...

    def encode(self, text: str) -> list[int]: ...

    def decode(self, ids: Sequence[int]) -> str: ...


@dataclass
class CharTokenizer:
    """Fallback tokenizer for synthetic models and demos.

    Maps each character to ``ord(c) % (vocab_size - 1)``, reserving the last
    id as EOS. Not a real LLM tokenizer — use :class:`LlamaCppTokenizer` for
    real models.
    """

    vocab_size: int

    @property
    def eos_token_id(self) -> int:
        return self.vocab_size - 1

    def encode(self, text: str) -> list[int]:
        if not text:
            return []
        return [ord(c) % (self.vocab_size - 1) for c in text]

    def decode(self, ids: Sequence[int]) -> str:
        out: list[str] = []
        for i in ids:
            i = int(i)
            if i == self.eos_token_id:
                out.append("<eos>")
            elif i < self.vocab_size - 1:
                out.append(chr(i))
            else:
                out.append(f"<id:{i}>")
        return "".join(out)


class LlamaCppTokenizer:
    """Byte-exact tokenizer via llama-cpp-python's low-level API.

    ``llama-cpp-python`` is an optional dependency (the ``tokenizer`` extra);
    it is imported lazily so the rest of TensorTrace never requires it. The
    model is loaded tokenize-only — no inference runs through llama.cpp.
    """

    def __init__(self, model_path: str | object, *, n_ctx: int = 4096) -> None:
        try:
            from llama_cpp import Llama  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "llama-cpp-python is required for real tokenization; "
                "install it with: pip install 'tensortrace[tokenizer]'"
            ) from exc
        self._llm = Llama(model_path=str(model_path), n_ctx=n_ctx, verbose=False,
                          embedding=False, logits_all=False)

    @property
    def vocab_size(self) -> int:
        return int(self._llm.n_vocab())

    @property
    def eos_token_id(self) -> int:
        return int(self._llm.token_eos())

    @property
    def end_of_turn_id(self) -> int | None:
        """The token that ends a chat answer, e.g. Gemma's <end_of_turn>."""
        found = int(self._llm._model.token_eot())
        return found if found >= 0 else None

    def encode(self, text: str) -> list[int]:
        return list(self._llm.tokenize(text.encode("utf-8"), add_bos=True))

    def encode_special(self, text: str) -> list[int]:
        """Encode text in which control tokens are spelled out (chat formats)."""
        return list(self._llm.tokenize(text.encode("utf-8"), add_bos=False, special=True))

    def decode(self, ids: Sequence[int]) -> str:
        return self._llm.detokenize(list(ids)).decode("utf-8", errors="replace")
