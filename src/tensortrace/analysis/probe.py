"""Activation probing (phase 9): find behavior directions.

The probe runs prompt groups through the executor and collects the residual
stream at every layer and token. Difference-in-means between two groups
(e.g. harmless vs. refusal prompts) yields a per-layer **behavior
direction** — the standard first step of abliteration: find the direction,
then ablate it (see :mod:`tensortrace.analysis.ablation`) and compare
logits/tokens against the clean branch.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from tensortrace.exec.events import StepEvent
    from tensortrace.exec.stepper import ExecutionStepper
    from tensortrace.gguf import GGUFFile


def collect_residuals(gguf: "GGUFFile", tokenizer, prompts: list[str],
                      layers: list[int] | None = None,
                      patch_table=None, rule_engine=None) -> dict[int, list[np.ndarray]]:
    """Run each prompt and collect residual streams at every RESIDUAL_ADD.

    Returns ``{layer: [array(n_tokens, hidden), ...]}`` — one array per
    prompt. Each layer/token cell holds the LAST residual written at that
    point (the post-FFN stream — there are TWO RESIDUAL_ADD events per
    layer and token, and only the final one propagates). Arrays are kept
    ragged: prompts with different token counts are never zero-padded, so
    difference-in-means is computed over real activations only.
    """
    from tensortrace.exec import ExecutionStepper
    from tensortrace.exec.events import OpType

    stepper = ExecutionStepper(gguf, tokenizer, patch_table=patch_table,
                               rule_engine=rule_engine)
    hidden = stepper.model.hidden_dim
    collected: dict[int, list[np.ndarray]] = {}
    for prompt in prompts:
        per_layer: dict[int, dict[int, np.ndarray]] = {}
        for ev in stepper.run(prompt):
            if ev.point.op == OpType.RESIDUAL_ADD and ev.values is not None:
                frame = np.asarray(ev.values, dtype=np.float32).reshape(-1)
                per_layer.setdefault(ev.point.layer, {})[ev.point.token_pos] = \
                    frame[:hidden].copy()
        for layer, by_token in per_layer.items():
            frames = np.stack([by_token[t] for t in sorted(by_token)])
            collected.setdefault(layer, []).append(frames)
    if layers is not None:
        collected = {layer: frames for layer, frames in collected.items()
                     if layer in layers}
    return collected


@dataclass
class ProbeReport:
    """Difference-in-means between two prompt groups, per layer."""

    directions: dict[int, np.ndarray] = field(default_factory=dict)
    scores: dict[int, np.ndarray] = field(default_factory=dict)

    @classmethod
    def difference_in_means(cls, positive: dict[int, list[np.ndarray]],
                            negative: dict[int, list[np.ndarray]]) -> "ProbeReport":
        """Per-layer mean-difference direction between the two groups.

        Frames are concatenated across prompts per group, so prompts of
        different lengths contribute only their real tokens — never
        padding zeros.
        """
        directions: dict[int, np.ndarray] = {}
        scores: dict[int, np.ndarray] = {}
        for layer in positive.keys() & negative.keys():
            pos_frames = [f for f in positive[layer] if len(f)]
            neg_frames = [f for f in negative[layer] if len(f)]
            if not pos_frames or not neg_frames:
                continue
            pos_mean = np.concatenate(pos_frames, axis=0).mean(
                axis=0, dtype=np.float32)
            neg_mean = np.concatenate(neg_frames, axis=0).mean(
                axis=0, dtype=np.float32)
            diff = pos_mean - neg_mean
            norm = float(np.linalg.norm(diff))
            direction = diff / norm if norm > 1e-12 else diff
            directions[layer] = direction.astype(np.float32)
            scores[layer] = np.abs(diff).astype(np.float32)
        return cls(directions=directions, scores=scores)

    def top_channels(self, layer: int, k: int = 10) -> list[tuple[int, float]]:
        """Channels with the largest absolute mean difference at a layer."""
        scores = self.scores.get(layer)
        if scores is None:
            return []
        order = np.argsort(scores)[::-1][:k]
        return [(int(i), float(scores[i])) for i in order]

    def summarize(self, top: int = 10) -> str:
        lines = [f"{len(self.directions)} layers probed; top-{top} channels per layer:"]
        for layer in sorted(self.directions):
            channels = self.top_channels(layer, top)
            shown = ", ".join(f"c{ch} ({score:.4f})" for ch, score in channels)
            lines.append(f"  layer {layer:>2}: {shown}")
        return "\n".join(lines)


def probe(gguf: "GGUFFile", tokenizer, positive_prompts: list[str],
          negative_prompts: list[str], layers: list[int] | None = None,
          top: int = 10) -> ProbeReport:
    """Convenience: collect both groups and return the difference report."""
    positive = collect_residuals(gguf, tokenizer, positive_prompts, layers)
    negative = collect_residuals(gguf, tokenizer, negative_prompts, layers)
    return ProbeReport.difference_in_means(positive, negative)
