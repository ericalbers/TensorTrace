"""Ministral 3 and the models of its design."""

from __future__ import annotations

from .draft import Draft


def rules(draft: Draft) -> dict:
    much = float(draft.lookup("attention.temperature_scale", 0) or 0)
    if not much:
        return {}
    every = int(draft.lookup("rope.scaling.original_context_length", 0)
                or draft.lookup("context_length", 0) or 0)
    if every < 1:
        return {"faults": ["the settings of its attention are not valid"]}
    return {"sharpen": (much, every)}
