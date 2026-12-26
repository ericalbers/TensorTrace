"""Gemma 1, 2 and 3."""

from __future__ import annotations

import numpy as np

from .draft import Draft


def rules(draft: Draft) -> dict:
    """What sets Gemma apart, as llama.cpp reads it (src/models/gemma*.cpp)."""
    gguf, arch, n_layers = draft.gguf, draft.arch, len(draft.layers)
    hidden, heads, theta, stretch = draft.hidden, draft.n_heads, draft.theta, draft.stretch
    found: dict = {"activation": "gelu", "embed_scale": float(hidden) ** 0.5}
    if arch not in ("gemma2", "gemma3"):
        return found
    if n_layers == {"gemma2": 46, "gemma3": 62}[arch] and heads:     # the 27B models
        found["attn_scale"] = (hidden // heads) ** -0.5
    if arch == "gemma2":
        found["attn_cap"] = float(gguf.get(f"{arch}.attn_logit_softcapping", 50.0))
    found["final_cap"] = float(gguf.get(f"{arch}.final_logit_softcapping",
                                        30.0 if arch == "gemma2" else 0.0) or 0.0)
    key = f"{arch}.attention.sliding_window"
    window = int(gguf.get(key, 4096 if arch == "gemma2" else 0) or 0)
    if window:
        pattern = gguf.get(f"{key}_pattern", 2 if arch == "gemma2" else 6)
        if np.ndim(pattern):
            windowed = [bool(x) for x in pattern]
        else:           # every ``pattern``-th layer sees everything
            windowed = [not pattern or i % int(pattern) < int(pattern) - 1
                        for i in range(n_layers)]
        own = gguf.get(f"{arch}.rope.freq_base_swa")
        found |= {"window": window, "windowed": windowed, "window_rope": (
            float(own if own is not None else theta if arch == "gemma2" else 10000.0),
            stretch if arch == "gemma2" else 1.0)}
    return found
