"""Choosing the next token: the likeliest, or drawn at random."""

from __future__ import annotations

import numpy as np

_LIKELY = 1024              # tokens looked at first when only the likeliest may be drawn


class Sampler:
    """Draws tokens as often as the model finds them likely.

    ``temperature`` 1 keeps the model's own probabilities, less favors the
    likely ones, more evens them out, and 0 always takes the likeliest.
    ``top_p`` draws only from the likeliest tokens that together reach that
    probability. The same ``seed`` and the same questions give the same draws.
    """

    def __init__(self, temperature: float = 1.0, top_p: float = 1.0, seed: int = 0) -> None:
        if not (np.isfinite(temperature) and temperature >= 0):
            raise ValueError("the temperature must be 0 or more")
        if not 0 < top_p <= 1:
            raise ValueError("top-p must be above 0 and at most 1")
        if seed < 0:
            raise ValueError("the seed cannot be negative")
        self.temperature, self.top_p = float(temperature), float(top_p)
        self._random = np.random.default_rng(seed)

    def pick(self, scores: np.ndarray) -> np.ndarray:
        """One token for every row of next-token scores."""
        if self.temperature == 0:
            return np.argmax(scores, axis=1)
        return np.array([self._draw(row) for row in scores], dtype=np.int64)

    def _draw(self, scores: np.ndarray) -> int:
        chances = (scores.astype(np.float64) - scores.max()) / self.temperature
        chances = np.exp(chances)
        chances /= chances.sum()
        if self.top_p < 1:
            allowed = self._likeliest(chances)
            chances = chances[allowed]
        else:
            allowed = None
        reached = np.cumsum(chances)
        at = min(int(np.searchsorted(reached, self._random.random() * reached[-1], "right")),
                 len(chances) - 1)
        return at if allowed is None else int(allowed[at])

    def _likeliest(self, chances: np.ndarray) -> np.ndarray:
        """The fewest tokens that together reach ``top_p``, likeliest first."""
        for count in (_LIKELY, len(chances)):
            count = min(count, len(chances))
            some = np.argpartition(-chances, count - 1)[:count]
            some = some[np.argsort(-chances[some], kind="stable")]
            reached = np.cumsum(chances[some])
            if reached[-1] >= self.top_p or count == len(chances):
                break
        return some[:int(np.searchsorted(reached, self.top_p)) + 1]
