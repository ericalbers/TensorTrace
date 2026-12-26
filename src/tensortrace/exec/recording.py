"""Recordings: every operation of a run, kept for playback and comparison.

A :class:`Recording` holds the run's complete event stream (values, attention
and flow lines), so playing it back shows exactly what the live run showed,
without computing anything. It takes roughly 3 MB per token for a 0.6B model.

Files (``.ttrec``) are plain NumPy archives: one float array, one integer
array, and a JSON description. Loading never unpickles anything.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Callable

import numpy as np

from .events import ATTENDED, ExecPoint, OpType, StepEvent
from .flow import FlowEdges
from .trace import LayerPass, PassRecorder

if TYPE_CHECKING:
    from tensortrace.gguf import GGUFFile

    from .model import ModelDesc
    from .replay import StreamReplay

FORMAT = "tensortrace-recording"
VERSION = 2         # 2 has values stored without their zeros
#: Predictions kept per token, with their text.
TOP = 10
#: What rebuilding a scene needs from tokens long past (tokens, arcs, fading).
_LASTING = (OpType.EMBED_LOOKUP, *ATTENDED, OpType.LOGITS)


#: Rows from this size on are kept without their zeros, if those are most of them.
_LARGE = 1 << 14


class SparseEvent(StepEvent):
    """An event that holds only the values that are not zero.

    Of the neurons of a large mixture-of-experts layer nearly all are zero,
    those of the experts that did not run. ``values`` puts the row together.
    """

    def __init__(self, ev: StepEvent, at: np.ndarray, kept: np.ndarray, size: int) -> None:
        self.at, self.kept, self.size = at, kept, size
        super().__init__(ev.point, ev.tensor, None, ev.attention_weights, ev.router_logits,
                         ev.selected_experts, ev.flow)

    @property
    def values(self) -> np.ndarray:
        out = np.zeros(self.size, dtype=np.float32)
        out[self.at] = self.kept
        return out

    @values.setter
    def values(self, _none) -> None:
        """Set by StepEvent's own constructor."""


def compact(ev: StepEvent) -> StepEvent:
    """The event itself, or one that takes less memory."""
    values = ev.values
    if isinstance(ev, SparseEvent) or values is None or values.ndim != 1 or values.size < _LARGE:
        return ev
    at = np.flatnonzero(values).astype(np.int32)
    return SparseEvent(ev, at, values[at], values.size) if 4 * at.size < values.size else ev


def model_info(gguf: "GGUFFile", model: "ModelDesc") -> dict:
    """What a recording must know about its model to be read without it."""
    digest = hashlib.sha256()
    for name, info in sorted(gguf.tensor_infos.items()):
        digest.update(f"{name}{tuple(info.shape)}{info.qtype.name}".encode())
        digest.update(bytes(gguf.read_tensor_bytes(name)[:256]))
    return {
        "name": gguf.name,
        "fingerprint": digest.hexdigest()[:16],
        "shape": [model.n_layers, model.hidden_dim, model.intermediate_dim,
                  model.n_heads, model.vocab_size],
        "layers": [[lr.attn_norm, lr.ffn_norm, bool(lr.is_moe)] for lr in model.layers],
    }


def top_predictions(logits: np.ndarray, count: int = TOP) -> list[tuple[int, float]]:
    """The likeliest next tokens as (id, probability)."""
    scores = np.asarray(logits, dtype=np.float64)
    probs = np.exp(scores - scores.max())
    probs /= probs.sum()
    best = np.argpartition(-probs, min(count, len(probs) - 1))[:count]
    return [(int(i), float(probs[i])) for i in best[np.argsort(-probs[best])]]


class Recording:
    """One run's events in order, with its tokens and predictions."""

    def __init__(self, model: dict, prompt: str, tokens: list[tuple[int, str]],
                 decode: Callable[[list[int]], str] | None = None) -> None:
        self.model = model
        self.prompt = prompt
        self.tokens = [(int(i), str(text)) for i, text in tokens]
        self.n_prompt = len(tokens)
        self.created = time.time()
        self.edits: list[str] = []              # labels of edits active during it
        self.events: list[StepEvent] = []
        self.starts: list[int] = []             # each token's first event
        self.top: dict[int, list[tuple[int, str, float]]] = {}  # by token position
        self.explanations: dict[int, object] = {}               # by token position
        self.words: dict[int, list[list[tuple[str, float]]]] = {}  # by token, by layer
        self.n_bytes = 0
        self._decode = decode
        self._passes: dict[int, dict[int, LayerPass]] = {}
        self._replay: StreamReplay | None = None

    @classmethod
    def of_run(cls, stepper, prompt: str, max_new_tokens: int = 0,
               stop: Callable[[], bool] = lambda: False) -> "Recording | None":
        """Run a prompt to the end and record it; ``None`` if ``stop()`` came true."""
        from .flow import FlowTracer

        decode = stepper.tokenizer.decode
        ids = stepper.tokenizer.encode(prompt)
        recording = cls(model_info(stepper.gguf, stepper.model), prompt,
                        [(i, decode([i])) for i in ids], decode)
        tracer = FlowTracer(stepper)
        for ev in stepper.run(prompt, max_new_tokens=max_new_tokens):
            if stop():
                return None
            recording.append(tracer.trace(ev))
        return recording

    def append(self, ev: StepEvent) -> bool:
        """Add the next event; ``False`` if it is only a part of the last one.

        Step Into sends an operation's full result and then its row chunks,
        all at the same point. No two operations in a row share one.
        """
        if self.events and ev.point == self.events[-1].point:
            return False
        position = ev.point.token_pos
        if position == len(self.starts):
            self.starts.append(len(self.events))
            if position == len(self.tokens):   # a generated token: the last top choice
                token_id, text, _ = self.top[position - 1][0]
                self.tokens.append((token_id, text))
        ev = compact(ev)
        self.events.append(ev)
        held = (ev.at, ev.kept) if isinstance(ev, SparseEvent) else (ev.values,)
        self.n_bytes += sum(a.nbytes for a in (*held, ev.attention_weights) if a is not None)
        if ev.point.op == OpType.LOGITS:
            self.top[position] = [
                (i, self._decode([i]) if self._decode else str(i), p)
                for i, p in top_predictions(ev.values)]
        return True

    def __len__(self) -> int:
        return len(self.events)

    @property
    def title(self) -> str:
        text = "".join(text for _, text in self.tokens)
        text = text if len(text) <= 48 else text[:45] + "..."
        return f"{text!r}" + (f"  [{len(self.edits)} edit(s)]" if self.edits else "")

    # ------------------------------------------------------------ positions

    def end_of(self, position: int) -> int:
        """Index of a token's last recorded event."""
        after = position + 1
        return (self.starts[after] if after < len(self.starts) else len(self.events)) - 1

    def index_of(self, position: int, layer: int) -> int:
        """Index of the last event of ``layer`` (-1: the embedding) for a token."""
        index = self.starts[position]
        while index < self.end_of(position) and self.events[index + 1].point.layer <= layer:
            index += 1
        return index

    def complete(self, position: int) -> bool:
        """Whether the token's pass reached its prediction."""
        return position in self.top

    def advance(self, index: int, unit: str) -> int:
        """The next index to stop at: by "operation", "layer" or "token"."""
        last = len(self.events) - 1
        if index >= last:
            return last
        if unit == "operation":
            return index + 1
        here = self.events[index + 1].point
        if unit == "token":
            return self.end_of(here.token_pos)
        while index < last and (self.events[index + 1].point.token_pos,
                                self.events[index + 1].point.layer) == (
                                    here.token_pos, here.layer):
            index += 1
        return index

    def rebuild(self, index: int) -> list[StepEvent]:
        """The events that recreate the scene as it was at ``index``.

        Rows show the current and previous token; from older ones only the
        tokens themselves and their attention remain visible.
        """
        position = self.events[index].point.token_pos
        full_from = self.starts[max(0, position - 1)]
        return [ev for ev in self.events[:full_from] if ev.point.op in _LASTING
                ] + self.events[full_from:index + 1]

    def passes(self, position: int) -> dict[int, LayerPass]:
        """What every layer computed for one token."""
        if position in self._passes:
            return self._passes[position]
        layers = [SimpleNamespace(attn_norm=a, ffn_norm=f, is_moe=m)
                  for a, f, m in self.model["layers"]]
        recorder = PassRecorder(SimpleNamespace(
            n_layers=len(layers), layers=layers, intermediate_dim=self.model["shape"][2]))
        if 0 <= position < len(self.starts):
            for ev in self.events[self.starts[position]:self.end_of(position) + 1]:
                recorder.on_event(ev)
        if self.complete(position):
            self._passes[position] = recorder.layers
        return recorder.layers

    def streams(self, stepper) -> "StreamReplay":
        """The parallel streams of all finished tokens (Qwen 4).

        ``stepper`` must have the weights that this was recorded with.
        """
        from .replay import StreamReplay

        done = sum(self.complete(t) for t in range(len(self.starts)))
        if self._replay is None or len(self._replay) < done:
            self._replay = StreamReplay(
                stepper, [i for i, _ in self.tokens[:done]],
                np.stack([self.events[start].values for start in self.starts[:done]]),
                [self.passes(t) for t in range(done)])
        return self._replay

    def logits(self, position: int) -> np.ndarray | None:
        if not self.complete(position):
            return None
        return self.events[self.end_of(position)].values

    # ---------------------------------------------------------------- files

    def save(self, path: str | Path) -> None:
        from .explain import explanation_to_dict

        floats: list[np.ndarray] = []
        ints: list[np.ndarray] = []
        offsets = {"f": 0, "i": 0}

        def put(array, kind: str):
            if array is None:
                return None
            array = np.asarray(array, dtype=np.float32 if kind == "f" else np.int64)
            (floats if kind == "f" else ints).append(array.reshape(-1))
            start = offsets[kind]
            offsets[kind] += array.size
            return [start, list(array.shape)]

        events = [{
            "at": [ev.point.layer, ev.point.op.name, ev.point.token_pos],
            "tensor": ev.tensor,
            **({"nonzero": [ev.size, put(ev.at, "i"), put(ev.kept, "f")], "values": None}
               if isinstance(ev, SparseEvent) else {"values": put(ev.values, "f")}),
            "attention": put(ev.attention_weights, "f"),
            "router": put(ev.router_logits, "f"),
            "experts": list(ev.selected_experts),
            "flow": [[e.stage, e.layer, e.src_kind, e.src_layer, e.dst_kind,
                      put(e.src, "i"), put(e.dst, "i"), put(e.weight, "f")]
                     for e in ev.flow],
        } for ev in self.events]
        about = {
            "format": FORMAT, "model": self.model,
            # any version can read a recording that needs nothing new
            "version": VERSION if any("nonzero" in e for e in events) else 1,
            "prompt": self.prompt, "tokens": self.tokens, "n_prompt": self.n_prompt,
            "created": self.created, "edits": self.edits,
            "top": {str(k): v for k, v in self.top.items()},
            "explanations": {str(k): explanation_to_dict(v)
                             for k, v in self.explanations.items()},
            "events": events,
        }
        path = Path(path)
        partial = path.with_name(path.name + ".part")   # never leave half a file
        with open(partial, "wb") as out:
            np.savez(out,
                     about=np.frombuffer(json.dumps(about).encode(), dtype=np.uint8),
                     floats=np.concatenate(floats or [np.zeros(0, np.float32)]),
                     ints=np.concatenate(ints or [np.zeros(0, np.int64)]))
        partial.replace(path)

    @classmethod
    def load(cls, path: str | Path) -> "Recording":
        from .explain import explanation_from_dict

        try:
            with np.load(path, allow_pickle=False) as archive:
                about = json.loads(archive["about"].tobytes())
                floats, ints = archive["floats"], archive["ints"]
            if about["format"] != FORMAT:
                raise ValueError("wrong format")
        except (ValueError, KeyError, TypeError, EOFError, OSError) as exc:
            if isinstance(exc, FileNotFoundError):
                raise
            raise ValueError(f"{path} is not a TensorTrace recording") from exc
        if about["version"] > VERSION:
            raise ValueError(f"{path} was made by a newer version of TensorTrace")

        def get(where, source):
            if where is None:
                return None
            start, shape = where
            return source[start:start + int(np.prod(shape))].reshape(shape)

        self = cls(about["model"], about["prompt"], about["tokens"])
        self.n_prompt = about["n_prompt"]
        self.created = about["created"]
        self.edits = about["edits"]
        for item in about["events"]:
            layer, op, position = item["at"]
            if position == len(self.starts):
                self.starts.append(len(self.events))
            ev = StepEvent(
                ExecPoint(layer, OpType[op], position), item["tensor"],
                values=get(item["values"], floats),
                attention_weights=get(item["attention"], floats),
                router_logits=get(item["router"], floats),
                selected_experts=tuple(item["experts"]),
                flow=tuple(FlowEdges(stage, at, src_kind, src_layer, dst_kind,
                                     get(src, ints), get(dst, ints), get(weight, floats))
                           for stage, at, src_kind, src_layer, dst_kind, src, dst, weight
                           in item["flow"]))
            if "nonzero" in item:
                size, at, kept = item["nonzero"]
                ev = SparseEvent(ev, get(at, ints), get(kept, floats), int(size))
            self.events.append(ev)
        self.n_bytes = floats.nbytes
        self.top = {int(k): [(i, text, p) for i, text, p in v]
                    for k, v in about["top"].items()}
        self.explanations = {int(k): explanation_from_dict(v)
                             for k, v in about["explanations"].items()}
        return self
