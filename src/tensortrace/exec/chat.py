"""Prompts in the format a chat model was trained on.

Behaviors such as refusing belong to the assistant's turn; a bare sentence
often does not trigger them. The model file carries the format as a template.
"""

from __future__ import annotations

from typing import Sequence


class ChatTokenizer:
    """Wraps a tokenizer so that ``encode`` puts the text in a user turn."""

    def __init__(self, tokenizer, metadata) -> None:
        template = metadata.get("tokenizer.chat_template")
        if not template:
            raise ValueError("this model has no chat format; run the prompts as plain text")
        if not hasattr(tokenizer, "encode_special"):
            raise ValueError("the chat format needs the model's own tokenizer (llama.cpp)")
        try:
            from jinja2 import TemplateError
            from jinja2.ext import Extension
            from jinja2.sandbox import ImmutableSandboxedEnvironment
        except ImportError as exc:
            raise ValueError("the chat format needs the jinja2 package") from exc

        def refuse(message):
            raise ValueError(message)

        class Generation(Extension):
            """Marks the model's own words for training; here it changes nothing."""

            tags = {"generation"}

            def parse(self, parser):
                next(parser.stream)
                return parser.parse_statements(("name:endgeneration",), drop_needle=True)

        environment = ImmutableSandboxedEnvironment(
            trim_blocks=True, lstrip_blocks=True,
            extensions=[Generation, "jinja2.ext.loopcontrols"])
        environment.globals["raise_exception"] = refuse
        try:
            self._template = environment.from_string(str(template))
        except TemplateError as exc:
            raise ValueError(f"the model's chat template cannot be read: {exc}") from exc
        self.inner = tokenizer
        tokens = metadata.get("tokenizer.ggml.tokens")
        bos = metadata.get("tokenizer.ggml.bos_token_id")
        self._start = (int(bos) if bos is not None
                       and metadata.get("tokenizer.ggml.add_bos_token") else None)
        self._spaces = metadata.get("tokenizer.ggml.model") == "llama"     # SentencePiece
        self._bos = "" if bos is None or tokens is None else str(tokens[int(bos)])

    def render(self, text: str) -> str:
        def fill(ask: bool) -> str:
            return self._template.render(
                messages=[{"role": "user", "content": text}], add_generation_prompt=ask,
                enable_thinking=False, bos_token=self._bos)
        try:
            out = fill(True)
            if out == fill(False) and out.rstrip().endswith("<|im_end|>"):
                # the template leaves it to the caller to open the answer
                out = out.rstrip() + "\n<|im_start|>assistant\n"
            return out
        except Exception as exc:
            raise ValueError(f"the model's chat template failed: {exc}") from exc

    def encode(self, text: str) -> list[int]:
        return self._encode(self.render(text))

    def _encode(self, rendered: str) -> list[int]:
        ids = self.inner.encode_special(rendered)
        if self._start is not None and ids[:1] != [self._start]:
            ids = [self._start, *ids]           # most templates spell it out
        return ids

    def encode_answer(self, text: str, answer: str) -> list[int]:
        """The same, with the beginning of the model's answer."""
        if self._spaces:        # by itself, the answer would get a space in front
            return self._encode(self.render(text) + answer)
        return [*self.encode(text), *self.inner.encode_special(answer)]

    def decode(self, ids: Sequence[int]) -> str:
        return self.inner.decode(ids)

    @property
    def vocab_size(self) -> int:
        return self.inner.vocab_size

    @property
    def eos_token_id(self) -> int:
        """What ends an answer: the end of a turn, where the model has a token for it."""
        return getattr(self.inner, "end_of_turn_id", None) or self.inner.eos_token_id
