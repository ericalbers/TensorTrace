"""Phi-3, Phi-3.5 and Phi-4.

The file keeps queries, keys and values in one matrix, and the two halves of the
feed-forward part in another; :class:`~tensortrace.gguf.GGUFFile` takes them apart.
"""

from __future__ import annotations

from ..roles import LAYER_GLOBAL, Role
from .draft import Draft


def rules(draft: Draft) -> dict:
    found: dict = {"rope_dim": int(draft.gguf.get(f"{draft.arch}.rope.dimension_count", 0) or 0)}
    short, long = (f"rope_factors_{kind}.weight" for kind in ("short", "long"))
    for name in (short, long):
        if name in draft.gguf.tensor_infos:
            draft.roles[name] = (Role.ROPE_FREQS, LAYER_GLOBAL)
            if name in draft.unrecognized:
                draft.unrecognized.remove(name)
    if short in draft.roles:
        # Longer texts would turn by the other factors, and so would every token
        # that came before. Only the length without them is supported.
        found["rope_freqs"] = short
        original = int(draft.lookup("rope.scaling.original_context_length", 0) or 0)
        if original:
            found["context_length"] = min(original, int(draft.lookup("context_length", original)))
    return found
