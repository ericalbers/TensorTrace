"""Granite, with or without experts."""

from __future__ import annotations

from .draft import Draft


def rules(draft: Draft) -> dict:
    """Granite multiplies what enters the stream and the final scores by constants."""
    def value(key: str) -> float:
        return float(draft.lookup(key, 0) or 0)
    return {"embed_scale": value("embedding_scale") or 1.0,
            "residual_scale": value("residual_scale") or 1.0,
            "logit_scale": 1.0 / (value("logit_scale") or 1.0),
            "attn_scale": value("attention.scale")}
