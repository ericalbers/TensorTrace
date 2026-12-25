"""Decoded weights kept between tokens.

A run reads every weight again for every token, in the same order, and decoding
them is most of its time. What does not fit is decoded each time, as without
the cache. Dropping the least recently used instead would not help: in a loop
longer than the cache, that is always the one needed soonest.
"""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from tensortrace.gguf import GGUFFile

#: The most a cache takes by itself: enough for a model of a billion weights.
MOST = 4_000_000_000


def free_memory() -> int:
    """Bytes that can be used without swapping; 0 where that is unknown."""
    try:
        with open("/proc/meminfo") as lines:
            for line in lines:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return 0


class WeightCache:
    """The weights as they are in the file. Edits are applied to what it returns.

    Steppers of the same file can share one, also from different threads.
    """

    def __init__(self, gguf: "GGUFFile", limit: int | None = None) -> None:
        self.gguf = gguf
        self.room = min(MOST, free_memory() // 4) if limit is None else limit
        self._kept: dict[tuple[str, str], np.ndarray] = {}
        self._lock = threading.Lock()

    def read(self, tensor: str, index=None) -> np.ndarray:
        key = (tensor, repr(index))
        values = self._kept.get(key)
        if values is None:
            values = self.gguf.tensor(tensor).dequantize(index)
            if self._recurs(tensor, index):
                with self._lock:
                    if key not in self._kept and values.nbytes <= self.room:
                        self.room -= values.nbytes
                        values.flags.writeable = False      # everyone gets the same array
                        self._kept[key] = values
        return values

    def _recurs(self, tensor: str, index) -> bool:
        """Whether this is a read of the forward pass, not one of an inspector:
        a whole vector, or a big block of whole rows."""
        shape = self.gguf.tensor_infos[tensor].shape
        if index is None:
            return len(shape) == 1
        if (not isinstance(index, tuple) or len(index) != len(shape) - 1
                or not isinstance(index[-1], slice)):
            return False
        rows = len(range(*index[-1].indices(shape[-2])))
        return rows == shape[-2] or rows >= 512
