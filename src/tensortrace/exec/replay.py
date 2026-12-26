"""Qwen 4's parallel streams, rebuilt from a recording.

A recording holds the average of the streams (:mod:`.streams`), but also, in
full, what every part of every layer wrote. The streams start out alike, and
what each takes of an output follows from the streams before it. So they can be
worked out again without running attention or the experts, which is quick.

Where the average then differs from the recorded one, an edit moved the stream.
Edits move all streams alike, so the difference is added to each.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Iterator

import numpy as np

from . import streams

if TYPE_CHECKING:
    from .stepper import ExecutionStepper
    from .trace import LayerPass

#: An average that is off by more than this, relative to its largest value, was edited.
_EDITED = 1e-3


class StreamReplay:
    """The streams of a run's first tokens, at any point of the model.

    ``embedded`` holds each token's vector, ``passes`` what its layers did.
    A point is a layer and what reads there, "head" or "ffn"; the layer after
    the last stands for the output.
    """

    def __init__(self, stepper: "ExecutionStepper", ids: list[int], embedded: np.ndarray,
                 passes: list[dict[int, "LayerPass"]]) -> None:
        self.stepper, self.model = stepper, stepper.model
        self.embedded, self.passes = embedded, passes
        self.sequence: np.ndarray | None = None             # added to (tokens, streams, channels)
        self._shares: dict[tuple[int, str], np.ndarray] = {}    # (tokens, streams)
        self._edits: dict[tuple[int, str], np.ndarray] = {}     # (tokens, channels)
        model, read = self.model, stepper.read
        wide = np.repeat(embedded[:, None], model.streams, axis=1)
        for roles in model.layers:
            if model.ngram is not None and roles.index == model.ngram.layer:
                found = model.ngram.lookup(read, ids)
                self.sequence, _ = model.ngram.apply(read, stepper.project, found, wide,
                                                     model.norm_eps)
                wide = wide + self.sequence
            for kind, mixer in (("head", roles.attn_mix), ("ffn", roles.ffn_mix)):
                at = (roles.index, kind)
                _, shares = streams.mix(read, stepper.project, mixer, wide, model.norm_eps)
                runs = [run[roles.index] for run in passes]
                out = np.stack([r.attn_out if kind == "head" else r.ffn_out for r in runs])
                seen = np.stack([r.mid if kind == "head" else r.after for r in runs])
                self._shares[at] = shares
                wide = streams.add(wide, out, shares)
                off = seen - wide.mean(axis=1)
                if np.abs(off).max() > _EDITED * np.abs(seen).max():
                    self._edits[at] = off
                    wide = wide + off[:, None]

    def __len__(self) -> int:
        return len(self.passes)

    def _walk(self, token: int) -> Iterator[tuple[int, str, np.ndarray]]:
        """Every point in turn, with the streams ``(streams, channels)`` that are read there."""
        wide = np.repeat(self.embedded[token][None], self.model.streams, axis=0)
        for roles in self.model.layers:
            layer = roles.index
            if self.sequence is not None and layer == self.model.ngram.layer:
                wide = wide + self.sequence[token]
            run = self.passes[token][layer]
            for kind, out in (("head", run.attn_out), ("ffn", run.ffn_out)):
                yield layer, kind, wide
                wide = wide + self._shares[layer, kind][token][:, None] * out
                if (layer, kind) in self._edits:
                    wide = wide + self._edits[layer, kind][token]
        yield self.model.n_layers, "head", wide

    def at(self, token: int, layer: int, kind: str = "head") -> np.ndarray:
        """The streams that one part of a layer reads."""
        return next(wide for where, what, wide in self._walk(token)
                    if (where, what) == (layer, kind))

    def entering(self, token: int, layer: int) -> np.ndarray:
        """The streams as they leave the layer before."""
        wide = self.at(token, layer)
        if self.sequence is not None and layer == self.model.ngram.layer:
            wide = wide - self.sequence[token]
        return wide

    def leaving(self, token: int) -> np.ndarray:
        """The streams after every layer, ``(layers, streams, channels)``."""
        return np.stack([self.entering(token, layer + 1)
                         for layer in range(self.model.n_layers)])

    def shared(self, toward: np.ndarray, token: int, layer: int, kind: str) -> np.ndarray:
        """A direction in the streams, for what a part of a layer writes."""
        return self._shares[layer, kind][token] @ toward

    def behind(self, toward: np.ndarray, token: int, layer: int, kind: str = "head"
               ) -> np.ndarray:
        """A direction in what is read at a point, as one in the streams.

        The mixing's own norm and gates are taken as they were.
        """
        mixer = (self.model.out_mix if layer == self.model.n_layers else
                 getattr(self.model.layers[layer], "attn_mix" if kind == "head" else "ffn_mix"))
        return toward * streams.taken(self.stepper.read, self.stepper.project, mixer,
                                      self.at(token, layer, kind)[None], self.model.norm_eps)[0]
