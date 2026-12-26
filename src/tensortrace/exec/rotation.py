"""How a file says that its positions are stretched, to read longer texts.

The rules are llama.cpp's (``load_hparams`` and ``get_yarn_attn_factor``).
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from .arch import lookup

if TYPE_CHECKING:
    from tensortrace.gguf import GGUFFile


def stretching(gguf: "GGUFFile", arch: str, context: int) -> tuple[float, dict]:
    """What positions are divided by, and the model's fields that say the rest."""
    def number(key: str, default: float) -> float:
        value = lookup(gguf, f"rope.scaling.{key}", arch)
        return default if value is None else float(value)

    kind = lookup(gguf, "rope.scaling.type", arch) or "linear"
    stretch = number("factor", 0) or float(lookup(gguf, "rope.scale_linear", arch, 0) or 0) or 1.0
    found: dict = {"rope_size": number("attn_factor", 1.0)}
    if kind == "none":
        return 1.0, found
    if kind == "yarn":
        original = int(number("original_context_length", 0)) or context
        found["yarn"] = (original, number("yarn_beta_fast", 32.0), number("yarn_beta_slow", 1.0))

        def length(much: float) -> float:
            return 1.0 if stretch <= 1 else 0.1 * much * math.log(stretch) + 1

        much = number("yarn_log_multiplier", 0.0) if arch == "mistral3" else 0.0
        found["rope_size"] *= length(1.0) / (length(much) if much else 1.0)
        if number("yarn_ext_factor", 1.0) != 1.0 or original < 1:
            found["faults"] = ["it stretches positions in a way that is not supported yet"]
    elif kind not in ("linear", "longrope"):
        found["faults"] = [f"it stretches positions in a way that is not supported yet ({kind})"]
    return stretch, found
