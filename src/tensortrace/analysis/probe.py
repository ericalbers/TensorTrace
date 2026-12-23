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
                      patch_table=None, rule_engine=None) -> dict[int, np.ndarray]:
    """Run each prompt and collect residual streams at every RESIDUAL_ADD.

    Returns ``{layer: array(n_prompts, max_tokens, hidden)}``; prompts with
    fewer tokens are zero-padded at the end. ``patch_table`` / ``rule_engine``
    let tests plant directions and let callers probe tamped variants.
    """
    from tensortrace.exec import ExecutionStepper
    from tensortrace.exec.events import OpType

    stepper = ExecutionStepper(gguf, tokenizer, patch_table=patch_table,
                               rule_engine=rule_engine)
    hidden = stepper.model.hidden_dim
    collected: dict[int, list[np.ndarray]] = {}
    max_tokens = 0
    for prompt in prompts:
        per_layer: dict[int, list[np.ndarray]] = {}
        tokens = 0
        for ev in stepper.run(prompt):
            if ev.point.op == OpType.RESIDUAL_ADD and ev.values is not None:
                tokens = max(tokens, ev.point.token_pos + 1)
                per_layer.setdefault(ev.point.layer, []).append(
                    np.asarray(ev.values, dtype=np.float32).reshape(-1))
        max_tokens = max(max_tokens, tokens)
        for layer, frames in per_layer.items():
            arr = np.zeros((tokens, hidden), dtype=np.float32)
            for i, frame in enumerate(frames[:tokens]):
                arr[i, : min(hidden, len(frame))] = frame[:hidden]
            collected.setdefault(layer, []).append(arr)

    out: dict[int, np.ndarray] = {}
    for layer, prompt_arrays in collected.items():
        buf = np.zeros((len(prompts), max_tokens, hidden), dtype=np.float32)
        for p, arr in enumerate(prompt_arrays):
            buf[p, : arr.shape[0]] = arr
        out[layer] = buf
    if layers is not None:
        out = {layer: out[layer] for layer in layers if layer in out}
    return out


@dataclass
class ProbeReport:
    """Difference-in-means between two prompt groups, per layer."""

    directions: dict[int, np.ndarray] = field(default_factory=dict)
    scores: dict[int, np.ndarray] = field(default_factory=dict)

    @classmethod
    def difference_in_means(cls, positive: dict[int, np.ndarray],
                            negative: dict[int, np.ndarray]) -> "ProbeReport":
        """Per-layer mean-difference direction between the two groups."""
        directions: dict[int, np.ndarray] = {}
        scores: dict[int, np.ndarray] = {}
        for layer in positive.keys() & negative.keys():
            pos_mean = positive[layer].mean(axis=(0, 1), dtype=np.float32)
            neg_mean = negative[layer].mean(axis=(0, 1), dtype=np.float32)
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
