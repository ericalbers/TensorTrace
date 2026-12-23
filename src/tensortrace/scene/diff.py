"""Branch comparison and the diff overlay (Part II section 13).

``compute_diff`` compares a clean event stream against a tamped replay of
the same checkpoint: per-token logit changes (argmax flips, top-k movement,
L1 distance) and per-layer residual-channel changes. ``SceneGraph`` renders
the residual part as a diff heat overlay on the sphere rows.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from tensortrace.exec.events import StepEvent
    from tensortrace.exec.model import ModelDesc


@dataclass
class TokenDiff:
    token_pos: int
    clean_argmax: int
    edited_argmax: int
    clean_top: list[tuple[int, float]]
    edited_top: list[tuple[int, float]]
    l1: float

    @property
    def flipped(self) -> bool:
        return self.clean_argmax != self.edited_argmax


@dataclass
class BranchDiff:
    token_diffs: list[TokenDiff] = field(default_factory=list)
    residual_diffs: dict[int, np.ndarray] = field(default_factory=dict)
    clean_text: str = ""
    edited_text: str = ""

    def summarize(self, top_k: int = 5) -> str:
        lines = []
        flips = [td for td in self.token_diffs if td.flipped]
        lines.append(f"{len(self.token_diffs)} tokens compared, "
                     f"{len(flips)} argmax flip(s), "
                     f"{len(self.residual_diffs)} layers with residual diffs")
        for td in self.token_diffs:
            flag = "FLIP" if td.flipped else "    "
            lines.append(f"  [{flag}] tok {td.token_pos}: "
                         f"argmax {td.clean_argmax} -> {td.edited_argmax} "
                         f"(L1 {td.l1:.2f})")
        for layer in sorted(self.residual_diffs):
            d = self.residual_diffs[layer]
            top = list(np.argsort(d)[::-1][:5])
            detail = ", ".join(f"c{c} {d[c]:.4f}" for c in top)
            lines.append(f"  layer {layer:>2} residual ΔL1 {d.sum():.2f}: {detail}")
        return "\n".join(lines)


def _logits_by_token(events: list["StepEvent"]) -> dict[int, np.ndarray]:
    from tensortrace.exec.events import OpType

    out: dict[int, np.ndarray] = {}
    for ev in events:
        if ev.point.op == OpType.LOGITS and ev.values is not None:
            out[ev.point.token_pos] = np.asarray(ev.values, dtype=np.float32)
    return out


def _final_residuals(events: list["StepEvent"], model: "ModelDesc") -> dict[int, np.ndarray]:
    from tensortrace.exec.events import OpType

    out: dict[int, np.ndarray] = {}
    for ev in events:
        if ev.point.op == OpType.RESIDUAL_ADD and ev.values is not None:
            out[ev.point.layer] = np.asarray(ev.values, dtype=np.float32).reshape(-1)
    return out


def compute_diff(clean_events: list["StepEvent"], edited_events: list["StepEvent"],
                 model: "ModelDesc", top_k: int = 5,
                 decode=None) -> BranchDiff:
    """Compare two event streams from the same checkpoint."""
    clean_logits = _logits_by_token(clean_events)
    edited_logits = _logits_by_token(edited_events)

    token_diffs: list[TokenDiff] = []
    for token_pos in sorted(set(clean_logits) & set(edited_logits)):
        clean = clean_logits[token_pos]
        edited = edited_logits[token_pos]
        token_diffs.append(TokenDiff(
            token_pos=token_pos,
            clean_argmax=int(np.argmax(clean)),
            edited_argmax=int(np.argmax(edited)),
            clean_top=[(int(i), float(v)) for i, v in
                       zip(np.argsort(clean)[::-1][:top_k],
                           np.sort(clean)[::-1][:top_k])],
            edited_top=[(int(i), float(v)) for i, v in
                        zip(np.argsort(edited)[::-1][:top_k],
                            np.sort(edited)[::-1][:top_k])],
            l1=float(np.abs(clean - edited).sum()),
        ))

    clean_res = _final_residuals(clean_events, model)
    edited_res = _final_residuals(edited_events, model)
    residual_diffs: dict[int, np.ndarray] = {}
    for layer in set(clean_res) & set(edited_res):
        d = np.abs(clean_res[layer] - edited_res[layer])
        if d.any():
            residual_diffs[layer] = d

    clean_text = edited_text = ""
    if decode is not None:
        clean_text = "".join(decode([td.clean_argmax]) for td in token_diffs)
        edited_text = "".join(decode([td.edited_argmax]) for td in token_diffs)

    return BranchDiff(token_diffs=token_diffs, residual_diffs=residual_diffs,
                      clean_text=clean_text, edited_text=edited_text)
