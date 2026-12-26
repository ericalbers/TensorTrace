"""Patch files: a list of weight changes, kept as a small JSON recipe.

Unlike an edit script, which records single edits of a session, a patch holds
whole operations (scale these heads, remove this direction) and is tied to one
model file. The operations are worked out again, in order, when the patch is
used, so a patch is a few kilobytes and reads well in version control.

Format::

    {"format": "tensortrace-patch", "version": 1,
     "model": {"name": .., "file": "relative/path.gguf", "fingerprint": ".."},
     "ops": [{"op": "scale", "parts": ["L16.H14", "L18.N2549"], "factor": 0.0},
             {"op": "direction", "layers": [0, 1], "strength": 1.0,
              "embeddings": false, "found_at": 21, "source": "..", "vector": ".."},
             {"op": "weights", "tensor": "..", "block": [[5, 6], [0, 1024]],
              "how": "set", "value": 0.0},
             {"op": "concepts", "concepts": ["L22.C76962"], "label": "..", "set": "..",
              "follows": [0.9], "changes": [{"tensor": "..", "rank": 1, "left": "..",
              "right": "..", "scales": [0.1, 0.2]}]}]}

``vector`` is base64 of little-endian float32. ``left`` and ``right`` are thin
matrices whose product is added to the tensor: float16, each to be multiplied
by its scale. They were fitted once and are not worked out again.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from .patch_table import PatchTable
from .surgery import ChangeBlock, LowRank, Surgery, remove_direction, scale_parts

if TYPE_CHECKING:
    from tensortrace.exec.model import ModelDesc
    from tensortrace.gguf import GGUFFile

_PART = re.compile(r"L(\d+)\.([HNE])(\d+)$", re.IGNORECASE)
_IN_EXPERT = re.compile(r"(L\d+\.E\d+)\.N(\d+)$", re.IGNORECASE)
_SAMPLE = 8192              # bytes of every tensor that go into the fingerprint
HOWS = ("set", "add", "scale")


def part_name(kind: str, layer: int, index: int) -> str:
    """``L16.H14`` for a head, ``L18.N2549`` for a neuron (kind ``ffn``) and
    ``L3.E5`` for an expert."""
    return f"L{layer}.{ {'head': 'H', 'expert': 'E'}.get(kind, 'N')}{index}"


def parse_part(name: str, model: "ModelDesc") -> tuple[str, int, int]:
    """``(kind, layer, index)``, checked against the model.

    ``L3.E5.N12``, neuron 12 of expert 5, gives the neuron's place among all
    of the layer's neurons, which is how it is named everywhere else.
    """
    inside = _IN_EXPERT.match(name.strip())
    if inside:
        _, layer, expert = parse_part(inside[1], model)
        block, neuron = model.layers[layer].blocks[expert], int(inside[2])
        if neuron >= block.width:
            raise ValueError(f"{name}: {block.name()} has only neurons 0-{block.width - 1}")
        return "ffn", layer, block.start + neuron
    found = _PART.match(name.strip())
    if not found:
        raise ValueError(f"{name!r} is not a part: write L16.H14 for a head "
                         "or L18.N2549 for a neuron"
                         + (", L3.E5 for an expert or L3.E5.N12 for one of its neurons"
                            if model.is_moe else ""))
    layer, index = int(found[1]), int(found[3])
    check_layers([layer], model)
    kind, count = {"H": ("head", model.layers[layer].heads), "N": ("ffn", model.intermediate_dim),
                   "E": ("expert", len(model.layers[layer].blocks))}[found[2].upper()]
    if kind == "expert" and not count:
        raise ValueError(f"{name}: this model has no experts")
    if index >= count:
        what = "neuron" if kind == "ffn" else kind
        raise ValueError(f"{name}: {what} {index} does not exist; use 0-{count - 1}")
    return kind, layer, index


def check_layers(layers: list[int], model: "ModelDesc") -> None:
    for layer in layers:
        if not 0 <= layer < model.n_layers:
            raise ValueError(f"layer {layer} does not exist; use 0-{model.n_layers - 1}")


def fingerprint(gguf: "GGUFFile") -> str:
    """Tells model files apart by every tensor's name, shape, format and first
    bytes. Quick, even for a large file; not proof against a deliberate copy."""
    digest = hashlib.sha256()
    for name, info in gguf.tensor_infos.items():
        digest.update(f"{name}{info.shape}{info.qtype.name}".encode())
        digest.update(gguf.read_tensor_bytes(name)[:_SAMPLE].tobytes())
    return digest.hexdigest()[:32]


@dataclass
class Direction:
    """Directions that separate two sets of prompts, one per layer."""

    vectors: np.ndarray         # (layers, channels), what is safe to remove
    whole: np.ndarray           # the same with what set A's prompts share
    suggested: int
    source: str
    fingerprint: str
    gaps: np.ndarray | None = None      # (layers, channels), from A's average to B's

    def save(self, path: str | Path) -> None:
        more = {} if self.gaps is None else {"gaps": self.gaps.astype(np.float32)}
        with open(path, "wb") as file:          # np.savez would add .npz to the name
            np.savez(file, vectors=self.vectors.astype(np.float32),
                     whole=self.whole.astype(np.float32), suggested=self.suggested,
                     source=self.source, fingerprint=self.fingerprint, **more)

    @classmethod
    def load(cls, path: str | Path) -> "Direction":
        try:
            with np.load(path, allow_pickle=False) as data:
                return cls(data["vectors"], data["whole"], int(data["suggested"]),
                           str(data["source"]), str(data["fingerprint"]),
                           data["gaps"] if "gaps" in data else None)
        except (KeyError, ValueError, EOFError) as exc:
            raise ValueError(f"{path} was not saved by tensortrace contrast") from exc


@dataclass
class Patch:
    """An ordered list of operations on one model's weights."""

    model_name: str
    model_file: str             # relative to the patch file's folder
    fingerprint: str
    ops: list[dict] = field(default_factory=list)

    # ---------------------------------------------------------------- files

    @classmethod
    def new(cls, gguf: "GGUFFile", path: str | Path) -> "Patch":
        folder = Path(path).resolve().parent
        try:
            file = os.path.relpath(gguf.path.resolve(), folder)
        except ValueError:                      # another drive on Windows
            file = str(gguf.path.resolve())
        return cls(gguf.name, Path(file).as_posix(), fingerprint(gguf))

    @classmethod
    def load(cls, path: str | Path) -> "Patch":
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            if data["format"] != "tensortrace-patch":
                raise KeyError("format")
            if data["version"] != 1:
                raise ValueError(f"{path} was made by a newer TensorTrace")
            model = data["model"]
            return cls(model["name"], model["file"], model["fingerprint"], list(data["ops"]))
        except (KeyError, TypeError, json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise ValueError(f"{path} is not a TensorTrace patch; make one with "
                             "tensortrace patch new") from exc

    def save(self, path: str | Path) -> None:
        path = Path(path)
        partial = path.with_name(path.name + ".part")
        partial.write_text(json.dumps({
            "format": "tensortrace-patch", "version": 1,
            "model": {"name": self.model_name, "file": self.model_file,
                      "fingerprint": self.fingerprint},
            "ops": self.ops}, indent=1) + "\n", encoding="utf-8")
        partial.replace(path)

    def find_model(self, path: str | Path) -> Path:
        """The model file, for a patch stored at ``path``."""
        found = Path(path).resolve().parent / self.model_file
        if not found.exists():
            raise ValueError(f"the model {self.model_file} is not there any more; "
                             "say where it is with --model")
        return found

    def check_model(self, gguf: "GGUFFile") -> None:
        if fingerprint(gguf) != self.fingerprint:
            raise ValueError(f"this patch was made for another model ({self.model_name}, "
                             f"{Path(self.model_file).name}), not for {gguf.path.name}")

    # ----------------------------------------------------------- operations

    def add_scale(self, model: "ModelDesc", parts: list[str], factor: float) -> dict:
        names = [part_name(*parse_part(p, model)) for p in parts]
        if not names:
            raise ValueError("name at least one head or neuron, such as L16.H14")
        return self._add({"op": "scale", "parts": list(dict.fromkeys(names)),
                          "factor": _finite(factor)})

    def add_direction(self, model: "ModelDesc", found: Direction, layer: int | None = None,
                      layers: list[int] | None = None, strength: float = 1.0,
                      embeddings: bool = False, whole: bool = False) -> dict:
        """Take the direction found at ``layer`` out of what ``layers`` write."""
        if found.fingerprint != self.fingerprint:
            raise ValueError("this direction was found in another model; "
                             "run tensortrace contrast on this one")
        layer = found.suggested if layer is None else layer
        layers = list(range(model.n_layers)) if layers is None else layers
        check_layers([layer, *layers], model)
        vector = (found.whole if whole else found.vectors)[layer]
        if not np.linalg.norm(vector) > 0:
            raise ValueError(f"the prompts do not differ at layer {layer}")
        return self._add({
            "op": "direction", "layers": layers, "strength": _finite(strength),
            "embeddings": bool(embeddings), "found_at": layer, "source": found.source,
            "vector": base64.b64encode(vector.astype("<f4").tobytes()).decode()})

    def add_concepts(self, surgery: Surgery, fits: list, source: str) -> dict:
        """Keep a change made by :func:`tensortrace.analysis.concept_edits.fit_change`."""
        changes = []
        for change in surgery.changes:
            row: dict = {"tensor": change.tensor, "rank": change.left.shape[1]}
            scales = []
            for side in ("left", "right"):
                values = getattr(change, side)
                scales.append(float(np.abs(values).max()) or 1.0)
                row[side] = base64.b64encode(
                    (values / scales[-1]).astype("<f2").tobytes()).decode()
            changes.append(row | {"scales": scales})
        return self._add({"op": "concepts", "concepts": [f.name for f in fits],
                          "label": surgery.label, "set": source,
                          "follows": [round(f.follows, 3) if np.isfinite(f.follows) else None
                                      for f in fits], "changes": changes})

    def add_weights(self, gguf: "GGUFFile", tensor: str, index: tuple[int | slice, ...],
                    how: str, value: float) -> dict:
        if tensor not in gguf.tensor_infos:
            raise ValueError(f"no tensor named {tensor}; tensortrace inspect lists them")
        if how not in HOWS:
            raise ValueError(f"cannot {how!r} weights; use {', '.join(HOWS)}")
        shape = gguf.tensor_infos[tensor].shape
        if len(index) > len(shape):
            raise ValueError(f"{tensor} has {len(shape)} dimensions, not {len(index)}")
        block = []
        for axis, size in enumerate(shape):
            at = index[axis] if axis < len(index) else slice(None)
            lo, hi = ((at, at + 1) if isinstance(at, int) else
                      (at.start or 0, size if at.stop is None else at.stop))
            if not 0 <= lo < hi <= size:
                raise ValueError(f"index {axis} of {tensor} is out of range; use 0-{size - 1}")
            block.append([int(lo), int(hi)])
        return self._add({"op": "weights", "tensor": tensor, "block": block, "how": how,
                          "value": _finite(value)})

    def _add(self, op: dict) -> dict:
        self.ops.append(op)
        return op

    # ------------------------------------------------------------------ use

    def table(self, gguf: "GGUFFile", base=None) -> PatchTable:
        """Work the operations out for this model, each on top of those before.

        ``base``, a :class:`~tensortrace.exec.KeepingStepper` without edits,
        saves decoding the weights again.
        """
        from tensortrace.exec import CharTokenizer, ExecutionStepper

        self.check_model(gguf)
        table = PatchTable()
        stepper = ExecutionStepper(gguf, CharTokenizer(2), patch_table=table, max_kv=1)

        def read(name, optional=False):
            if optional and name not in gguf.tensor_infos:
                return None
            if base is None:
                return stepper.read(name)
            values = base.read(name)
            return table.apply(name, values, (slice(None),) * values.ndim)
        for number, op in enumerate(self.ops, 1):
            try:
                table.add_surgery(self._surgery(op, read, stepper.model, gguf))
            except (KeyError, TypeError) as exc:
                raise ValueError(f"operation {number} of the patch is damaged: {exc}") from exc
        return table

    def _surgery(self, op: dict, read, model: "ModelDesc", gguf: "GGUFFile") -> Surgery:
        label = describe_op(op)
        if op["op"] == "scale":
            parts = [parse_part(p, model) for p in op["parts"]]
            return Surgery(label, scale_parts(model, parts, op["factor"]).changes)
        if op["op"] == "direction":
            check_layers(op["layers"], model)
            vector = np.frombuffer(base64.b64decode(op["vector"]), dtype="<f4")
            if len(vector) != model.hidden_dim:
                raise ValueError("a direction in the patch does not fit this model")
            return remove_direction(read, model, vector, op["layers"], op["strength"],
                                    op["embeddings"], label)
        if op["op"] == "concepts":
            changes = []
            for change in op["changes"]:
                shape, rank = gguf.tensor_infos[change["tensor"]].shape, int(change["rank"])
                left, right = (np.frombuffer(base64.b64decode(change[side]), dtype="<f2")
                               .astype(np.float32) * np.float32(scale)
                               for side, scale in zip(("left", "right"), change["scales"]))
                if len(shape) != 2 or (left.size, right.size) != (shape[0] * rank, rank * shape[1]):
                    raise ValueError("a concept change in the patch does not fit this model")
                changes.append(LowRank(change["tensor"], left.reshape(shape[0], rank),
                                       right.reshape(rank, shape[1])))
            return Surgery(label, tuple(changes))
        if op["op"] == "weights":
            shape = gguf.tensor_infos[op["tensor"]].shape
            block = tuple(slice(lo, hi) for lo, hi in op["block"])
            if len(block) != len(shape) or op["how"] not in HOWS:
                raise ValueError("a weight change in the patch does not fit this model")
            return Surgery(label, (ChangeBlock(op["tensor"], block, op["how"], op["value"]),))
        raise ValueError(f"the patch has an unknown operation {op['op']!r}")


def _finite(value: float) -> float:
    if not np.isfinite(value):
        raise ValueError("give a finite number")
    return float(value)


def layer_ranges(layers: list[int]) -> str:
    """``[0, 1, 2, 5]`` as ``0-2,5``."""
    out: list[list[int]] = []
    for layer in sorted(set(layers)):
        if out and layer == out[-1][1] + 1:
            out[-1][1] = layer
        else:
            out.append([layer, layer])
    return ",".join(str(a) if a == b else f"{a}-{b}" for a, b in out)


def describe_op(op: dict, short: bool = False) -> str:
    """One line that says what an operation does; ``short`` leaves out where a
    direction came from."""
    if op["op"] == "scale":
        shown = ", ".join(op["parts"][:4])
        more = f" and {len(op['parts']) - 4} more" if len(op["parts"]) > 4 else ""
        return (f"silence {shown}{more}" if op["factor"] == 0
                else f"scale {shown}{more} by {op['factor']:g}")
    if op["op"] == "direction":
        what = "remove" if op["strength"] > 0 else "boost"
        source = "" if short else f" ({op['source']})"
        return (f"{what} {abs(op['strength']):.0%} of the layer {op['found_at']} direction"
                f"{source} in layers {layer_ranges(op['layers'])}"
                + (" and the word vectors" if op["embeddings"] else ""))
    if op["op"] == "concepts":
        return op["label"]
    block = ", ".join(str(a) if b == a + 1 else f"{a}:{b}" for a, b in op["block"])
    joined = {"set": "to", "add": "plus", "scale": "times"}[op["how"]]
    return f"{op['how']} {op['tensor']}[{block}] {joined} {op['value']:g}"
