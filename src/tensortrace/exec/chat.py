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
            from jinja2.sandbox import ImmutableSandboxedEnvironment
        except ImportError as exc:
            raise ValueError("the chat format needs the jinja2 package") from exc

        def refuse(message):
            raise ValueError(message)

        environment = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
        environment.globals["raise_exception"] = refuse
        self._template = environment.from_string(str(template))
        self.inner = tokenizer
        tokens = metadata.get("tokenizer.ggml.tokens")
        bos = metadata.get("tokenizer.ggml.bos_token_id")
        self._bos = "" if bos is None or tokens is None else str(tokens[int(bos)])

    def render(self, text: str) -> str:
        try:
            return self._template.render(
                messages=[{"role": "user", "content": text}], add_generation_prompt=True,
                enable_thinking=False, bos_token=self._bos)
        except Exception as exc:
            raise ValueError(f"the model's chat template failed: {exc}") from exc

    def encode(self, text: str) -> list[int]:
        return self.inner.encode_special(self.render(text))   # has its own start token

    def decode(self, ids: Sequence[int]) -> str:
        return self.inner.decode(ids)

    @property
    def vocab_size(self) -> int:
        return self.inner.vocab_size

    @property
    def eos_token_id(self) -> int:
        return self.inner.eos_token_id
