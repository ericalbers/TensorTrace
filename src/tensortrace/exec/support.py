"""Which models can be run, and what a file holds.

A GGUF file names its own design, so nobody has to choose one. Everything that
opens a model asks here, and a design that is not listed is refused: running it
by the rules of another would give wrong numbers without a sign of it.
"""

from __future__ import annotations

import re
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO

import numpy as np

from tensortrace.gguf.reader import parts_of

if TYPE_CHECKING:
    from tensortrace.exec.model import ModelDesc
    from tensortrace.gguf import GGUFFile

#: The designs that are implemented, under the name that files give them.
FAMILIES = {
    "llama": "Llama / Mistral",
    "qwen2": "Qwen2",
    "qwen3": "Qwen3",
    "qwen35": "Qwen3.5",
    "qwen35moe": "Qwen3.5 MoE",
    "qwen4exp": "Qwen 4 MoE",
    "gemma": "Gemma",
    "gemma2": "Gemma 2",
    "gemma3": "Gemma 3",
    "granite": "Granite",
    "phi3": "Phi-3 / Phi-4",
    "mistral3": "Ministral 3",
    "qwen2moe": "Qwen2 MoE",
    "qwen3moe": "Qwen3 MoE",
    "olmoe": "OLMoE",
    "granitemoe": "Granite MoE",
}

#: Those whose expert layers are implemented; others share or weigh their
#: experts by rules of their own.
EXPERT_FAMILIES = ("llama", "qwen2moe", "qwen3moe", "qwen35moe", "qwen4exp", "olmoe", "granitemoe",
                   "granite")

_NOT_LANGUAGE = {"clip": "the image part of a model, not a language model"}
_CONVERT = ("TensorTrace opens .gguf files. Look for a GGUF version of the model, or convert "
            "the original with llama.cpp's convert_hf_to_gguf.py")


def why_not(architecture: str) -> str | None:
    """The reason that a design cannot be run, or None if it can."""
    if architecture in FAMILIES:
        return None
    if architecture in _NOT_LANGUAGE:
        return f"this file is {_NOT_LANGUAGE[architecture]}"
    return (f"cannot execute {architecture}: this model design is not supported yet. "
            f"Supported: {', '.join(FAMILIES.values())}")


def check(model: "ModelDesc", gguf: "GGUFFile") -> None:
    """Raise a ValueError if running the model would fail or give wrong results."""
    problem = why_not(model.architecture)
    if problem:
        raise ValueError(problem)
    if model.faults:
        raise ValueError(f"cannot execute {model.architecture}: {model.faults[0]}")
    if model.is_moe:
        _check_experts(model, gguf)
    if model.architecture == "qwen4exp":
        _check_streams(model, gguf)
    if model.architecture in ("qwen35", "qwen35moe", "qwen4exp"):
        lost = [lr.index for lr in model.layers if not (lr.has_attention and lr.ffn_norm)
                or not (lr.is_moe or lr.is_complete_dense)]
        if lost:
            raise ValueError(f"cannot execute {model.architecture}: layer {lost[0]} lacks tensors, or packs them "
                             "in a way that is not supported yet")
    if model.head_dim <= 0:
        raise ValueError(f"cannot execute {model.architecture}: the file does not say how large "
                         "an attention head is")


def _check_streams(model: "ModelDesc", gguf: "GGUFFile") -> None:
    lost = [lr.index for lr in model.layers if None in (lr.attn_mix, lr.ffn_mix)
            or None in (lr.attn_mix.inject, lr.ffn_mix.inject)]
    if model.streams < 2 or model.out_mix is None or lost:
        raise ValueError(f"cannot execute {model.architecture}: tensors that mix its parallel "
                         "streams are missing")
    if model.ngram is None and np.size(gguf.get(f"{model.architecture}.ple.layers", ())):
        raise ValueError(f"cannot execute {model.architecture}: tensors of its table of token "
                         "sequences are missing")


def _check_experts(model: "ModelDesc", gguf: "GGUFFile") -> None:
    if model.architecture not in EXPERT_FAMILIES:
        raise ValueError(
            f"cannot execute {model.architecture}: of the mixture-of-experts models only "
            "Mixtral, Qwen2, Qwen3, Qwen3.5 and Qwen 4 MoE, OLMoE and Granite MoE are supported")
    odd = [name for name in gguf.tensor_infos
           if "exp_probs_b" in name or re.search(r"_(sh)?exps?\.bias$", name)]
    incomplete = [lr.index for lr in model.layers if lr.is_moe and not (lr.blocks and lr.router)]
    # 0 means that the file leaves it open; llama.cpp always uses softmax for these designs
    if gguf.metadata.get(f"{model.architecture}.expert_gating_func", 1) not in (0, 1):
        raise ValueError(f"cannot execute {model.architecture}: its router does not use softmax")
    if len({lr.width for lr in model.layers}) > 1:
        raise ValueError(f"cannot execute {model.architecture}: only some of its layers have "
                         "experts, which is not supported yet")
    if odd or incomplete:
        raise ValueError(f"cannot execute {model.architecture}: its expert layers are of an "
                         f"unknown kind ({odd[0] if odd else f'layer {incomplete[0]}'})")


# ------------------------------------------------------------------- files


@dataclass(frozen=True)
class Found:
    """What a file turned out to be."""

    path: Path
    architecture: str = ""      # as the file names it
    problem: str | None = None  # why it cannot be opened

    @property
    def family(self) -> str:
        return FAMILIES.get(self.architecture, self.architecture or "not a model")

    @property
    def size(self) -> int:
        return sum(part.stat().st_size for part in parts_of(self.path) if part.is_file())

    def as_json(self) -> dict[str, Any]:
        out = {"file": str(self.path), "design": self.architecture or None,
               "family": self.family, "gb": round(self.size / 1e9, 2),
               "supported": self.problem is None}
        return out | ({"why": self.problem} if self.problem else {})


def identify(path: str | Path) -> Found:
    """Tell what a file is from its first bytes, whatever its name says."""
    path = Path(path)
    if path.is_dir():
        held = any(path.glob("*.safetensors")) or any(path.glob("pytorch_model*.bin"))
        return Found(path, problem="this folder holds an original PyTorch model. " + _CONVERT
                     if held else "this is a folder, not a model file")
    try:
        with open(path, "rb") as file:
            start = file.read(8)
            if start[:4] != b"GGUF":
                return Found(path, problem=_other_format(start))
            architecture = _architecture(file, start)
    except OSError as exc:
        return Found(path, problem=f"cannot read the file: {exc.strerror}")
    except (struct.error, KeyError, UnicodeDecodeError, OverflowError):
        return Found(path, problem="this GGUF file is damaged or incomplete")
    parts = parts_of(path)
    missing = [part.name for part in parts if not part.is_file()]
    if missing:
        return Found(path, architecture, f"this model is split into {len(parts)} files, and "
                     f"{missing[0]} is missing")
    if path != parts[0]:
        return identify(parts[0])       # any part stands for the whole model
    return Found(path, architecture, why_not(architecture))


def find_models(folder: str | Path) -> list[Found]:
    """Every ``.gguf`` file in a folder; those that can be opened come first."""
    files = [p for p in Path(folder).glob("*") if p.suffix.lower() == ".gguf" and p.is_file()
             and (p == parts_of(p)[0] or not parts_of(p)[0].is_file())]
    return sorted((identify(p) for p in files),
                  key=lambda f: (f.problem is not None, f.path.name.lower()))


def _other_format(start: bytes) -> str:
    if start[:2] == b"PK" or start[:1] == b"\x80":
        return "this is a PyTorch file. " + _CONVERT
    if len(start) == 8 and struct.unpack("<Q", start)[0] < 1 << 30:
        return "this looks like a .safetensors file. " + _CONVERT
    if start[:4] in (b"lmgg", b"tjgg", b"fmgg"):
        return "this is a GGML file, the old format that GGUF replaced. " + _CONVERT
    return "this is not a model file that TensorTrace knows. " + _CONVERT


_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
_STRING, _ARRAY = 8, 9


def _architecture(file: BinaryIO, start: bytes) -> str:
    """``general.architecture``, reading no further than it.

    It comes first in practice, so this takes no time even for a large file.
    """
    order = "<" if struct.unpack("<I", start[4:])[0] < 1 << 16 else ">"

    def number(kind: str) -> int:
        return struct.unpack(order + kind, file.read(struct.calcsize(kind)))[0]

    def text() -> str:
        size = number("Q")
        if size > 1 << 24:
            raise struct.error("no text is that long")
        value = file.read(size)
        if len(value) < size:
            raise struct.error("the file ends too early")
        return value.decode()

    def skip(kind: int) -> None:
        if kind == _STRING:
            file.seek(number("Q"), 1)
        elif kind == _ARRAY:
            inner, count = number("I"), number("Q")
            if inner in _SIZES:
                file.seek(count * _SIZES[inner], 1)
            else:
                for _ in range(count):
                    skip(inner)
        else:
            file.seek(_SIZES[kind], 1)

    number("Q")     # tensors
    for _ in range(number("Q")):
        key, kind = text(), number("I")
        if key == "general.architecture" and kind == _STRING:
            return text()
        skip(kind)
    return "unknown"
