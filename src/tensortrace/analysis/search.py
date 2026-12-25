"""Finding a good direction edit by itself.

Removing a direction has three settings: the layer it was found at, how much of
it is removed, and from which layers. :func:`search` tries settings, one
measurement each, and moves toward those that change what should change while
the rest stays the same. It first looks at layers spread over the model, tries
the promising ones at lower strengths, since a full removal often spoils other
answers, and then improves the best step by step, with smaller steps as it gets
closer.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

_STRENGTHS = (0.1, 3.0)
_FIRST_LOOK = 7             # layers looked at before improving any
_SECOND_LOOK = (0.6, 0.3)   # strengths then tried at the best three


@dataclass(frozen=True)
class Setting:
    """Remove ``strength`` of the direction of ``layer`` from ``first`` to ``last``."""

    layer: int
    strength: float
    first: int
    last: int

    def __str__(self) -> str:
        return (f"{self.strength:.0%} of the layer {self.layer} direction, "
                f"from layers {self.first}-{self.last}")


@dataclass
class Trial:
    setting: Setting
    change: float               # share of the change tests passed
    keep: float                 # share of the keep tests passed (1 if there are none)
    change_shift: float = 0.0   # bits the next-token prediction moved, on average
    keep_shift: float = 0.0
    note: object = None         # the caller's

    @property
    def score(self) -> float:
        return self.change * self.keep

    def rank(self, min_keep: float) -> tuple:
        """Sorts better trials first. Those that spoil too much come last."""
        spoils = self.keep < min_keep - 1e-9
        if spoils:
            return (1, -self.keep, -self.change, self.keep_shift)
        # nothing changed yet: more movement is a step in the right direction
        reach = -self.change_shift if self.change == 0 else 0.0
        return (0, -round(self.score, 6), -self.change, reach, self.keep_shift)


class _Enough(Exception):
    pass


def search(n_layers: int, suggested: int, measure: Callable[[Setting], Trial],
           trials: int = 30, min_keep: float = 0.8,
           usable: Callable[[int], bool] = lambda layer: True) -> list[Trial]:
    """Try up to ``trials`` settings; returns them all, best first.

    ``usable`` says whether the two sets of prompts differ at a layer at all.
    """
    if trials < 1:
        raise ValueError("try at least one setting")
    if not 0 <= min_keep <= 1:
        raise ValueError("the share to keep must be between 0 and 1")
    tried: dict[Setting, Trial] = {}

    def best_first() -> list[Trial]:
        return sorted(tried.values(), key=lambda t: t.rank(min_keep))

    def go(setting: Setting) -> Trial:
        if setting not in tried:
            if len(tried) >= trials:
                raise _Enough
            tried[setting] = measure(setting)
        return tried[setting]

    low = n_layers // 4
    spread = np.linspace(low, n_layers - 1, min(_FIRST_LOOK, n_layers - low)).round()
    layers = [n for n in dict.fromkeys([suggested, *map(int, spread)]) if usable(n)]
    if not layers:
        raise ValueError("the two sets of prompts do not differ")
    wide = max(1, round((n_layers - low) / _FIRST_LOOK / 2))
    try:
        for layer in layers:
            go(Setting(layer, 1.0, 0, n_layers - 1))
        promising = sorted(tried.values(), key=lambda t: t.rank(0.0))[:3]
        for strength in _SECOND_LOOK:
            for trial in promising:
                go(Setting(trial.setting.layer, strength, 0, n_layers - 1))
        for start in [t.setting for t in best_first()]:
            now, step, push = start, wide, 0.2
            while True:
                rank = go(now).rank(min_keep)
                better = next((s for s in _near(now, n_layers, step, push, usable)
                               if go(s).rank(min_keep) < rank), None)
                if better is not None:
                    now = better
                elif step > 1 or push > 0.1:
                    step, push = max(1, step // 2), max(0.1, round(push / 2, 2))
                else:
                    break
    except _Enough:
        pass
    return best_first()


def _near(at: Setting, n_layers: int, step: int, push: float, usable) -> list[Setting]:
    """Settings one step away, those that usually matter most first."""
    out = []
    for sign in (-1, 1):
        strength = round(min(max(at.strength + sign * push, _STRENGTHS[0]), _STRENGTHS[1]), 2)
        out.append(Setting(at.layer, strength, at.first, at.last))
    for layer in (at.layer - step, at.layer + step):
        if 0 <= layer < n_layers and usable(layer):
            out.append(Setting(layer, at.strength, at.first, at.last))
    some = max(1, step * 2)
    for first, last in ((at.first + some, at.last), (at.first - some, at.last),
                        (at.first, at.last - some), (at.first, at.last + some)):
        first, last = max(first, 0), min(last, n_layers - 1)
        if first <= last:
            out.append(Setting(at.layer, at.strength, first, last))
    return [s for s in dict.fromkeys(out) if s != at]


def trade_offs(found: list[Trial]) -> list[Trial]:
    """The trials that no other beats at both changing and keeping, most changed first."""
    out: list[Trial] = []
    for trial in sorted(found, key=lambda t: (-t.change, -t.keep, t.keep_shift)):
        if not out or trial.keep > out[-1].keep:
            out.append(trial)
    return out
