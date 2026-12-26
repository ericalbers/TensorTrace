"""Thin read-only wrapper over the GGUF format.

The ``gguf`` (gguf-py) package does the low-level parsing; this module owns the
API TensorTrace actually uses: a lazy, read-only view over the file with a
per-tensor :class:`TensorInfo` and on-demand byte access. The GGUF file is
opened read-only and there is no code path that writes to it (spec Part II,
section 16).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterator, Mapping

import numpy as np
from numpy.typing import NDArray

from gguf.constants import GGML_QUANT_SIZES
from gguf.constants import GGMLQuantizationType as Q
from gguf.constants import GGUFValueType
from gguf.gguf_reader import GGUFReader, ReaderField

from . import dequant
from .tensors import Tensor

__all__ = ["GGUFFile", "TensorInfo", "parts_of"]

_PART = re.compile(r"-(\d{5})-of-(\d{5})(\.gguf)$")


def parts_of(path: str | Path) -> list[Path]:
    """All files of a model that is split into several, or just ``path``.

    They need not all exist. llama.cpp names them ``...-00001-of-00003.gguf``.
    """
    path = Path(path)
    found = _PART.search(path.name)
    if not found or int(found[2]) < 2:
        return [path]
    return [path.with_name(f"{path.name[:found.start()]}-{i:05d}-of-{found[2]}{found[3]}")
            for i in range(1, int(found[2]) + 1)]


def model_name(path: str | Path) -> str:
    """The file's name without its extension and, for a split model, the part's number."""
    return _PART.sub("", Path(path).name).removesuffix(".gguf")


@dataclass(frozen=True)
class TensorInfo:
    """Static description of one tensor in the file (no data is read)."""

    name: str
    shape: tuple[int, ...]
    qtype: Q
    n_elements: int
    n_bytes: int
    data_offset: int
    part: int = 0           # which of the model's files holds it

    @property
    def is_quantized(self) -> bool:
        return self.qtype in dequant.BLOCKED_TYPES

    @property
    def block_size(self) -> int:
        return dequant.block_size(self.qtype)

    @property
    def n_blocks(self) -> int:
        return self.n_elements // self.block_size

    @property
    def element_size(self) -> int:
        return dequant.element_size(self.qtype)

    def __str__(self) -> str:
        return (
            f"{self.name:<44} shape={str(self.shape):<18} type={self.qtype.name:<6}"
            f" elems={self.n_elements:<10} bytes={self.n_bytes}"
        )


class _QuickReader(GGUFReader):
    """The same reader, without a memory-map view for every array element.

    A vocabulary has hundreds of thousands of entries, which made opening a
    small model take seconds.
    """

    def _get_field_parts(self, orig_offs: int, raw_type: int):
        if GGUFValueType(raw_type) != GGUFValueType.ARRAY:
            return super()._get_field_parts(orig_offs, raw_type)
        kind = GGUFValueType(int(self._get(orig_offs, np.uint32)[0]))
        count = int(self._get(orig_offs + 4, np.uint64)[0])
        head = [self._get(orig_offs, np.uint32), self._get(orig_offs + 4, np.uint64)]
        types = [GGUFValueType.ARRAY] + ([kind] if count else [])
        at = orig_offs + 12
        scalar = self.gguf_scalar_to_np.get(kind)
        if scalar is not None:          # all elements are one part
            values = self._get(at, scalar, count)
            return 12 + int(values.nbytes), [*head, values], [2] if count else [], types
        if kind != GGUFValueType.STRING:
            return super()._get_field_parts(orig_offs, raw_type)
        raw = self.data.view(np.ndarray)
        order = "little" if int.from_bytes(head[1].tobytes(), "little") == count else "big"
        parts = list(head)
        for _ in range(count):
            size = int.from_bytes(raw[at:at + 8].tobytes(), order)
            parts += (raw[at:at + 8], raw[at + 8:at + 8 + size])
            at += 8 + size
        return at - orig_offs, parts, list(range(3, 3 + 2 * count, 2)), types


def _field_value(field: ReaderField) -> Any:
    """Convert a gguf-py ``ReaderField`` into a plain Python value."""
    types = field.types
    if types[0] == GGUFValueType.STRING:
        return bytes(field.parts[field.data[0]]).decode("utf-8", errors="replace")
    if types[0] == GGUFValueType.ARRAY:
        if len(types) > 1 and types[1] == GGUFValueType.STRING:
            return [bytes(field.parts[i]).decode("utf-8", errors="replace") for i in field.data]
        return np.array([value for i in field.data for value in field.parts[i]])
    return field.parts[field.data[0]][0].item()


def _value_shape(dims: Any) -> tuple[int, ...]:
    """A tensor's shape in NumPy order, without padding.

    llama.cpp's own tools write four dimensions for every tensor, so a vector
    of 1024 arrives as (1, 1, 1, 1024). No tensor that we use has four.
    """
    shape = tuple(int(d) for d in reversed(dims))
    if len(shape) == 4:
        while len(shape) > 1 and shape[0] == 1:
            shape = shape[1:]
    return shape


class GGUFFile:
    """Read-only, lazy view over a GGUF v3 model file.

    The file is memory-mapped read-only; tensor bytes are never copied unless
    the caller asks for them (and even then dequantization produces fresh
    float32 arrays, never writes into the mmap).
    """

    def __init__(self, path: str | Path) -> None:
        self.paths = parts_of(path)
        for i, part in enumerate(self.paths, 1):
            if len(self.paths) > 1 and not part.is_file():
                raise FileNotFoundError(f"this model is split into {len(self.paths)} files, and "
                                        f"part {i} is missing: {part.name}")
        self.path = self.paths[0]
        self._readers = [_QuickReader(part, mode="r") for part in self.paths]
        self._reader = self._readers[0]         # the first holds the metadata
        self.tensor_infos: dict[str, TensorInfo] = {}
        for i, reader in enumerate(self._readers):
            for t in reader.tensors:
                # gguf-py leaves tensor dims in on-disk (ggml) order, which is the
                # reverse of the numpy-order value shape; reverse them here.
                self.tensor_infos[t.name] = TensorInfo(
                    name=t.name,
                    shape=_value_shape(t.shape),
                    qtype=Q(t.tensor_type),
                    n_elements=int(t.n_elements),
                    n_bytes=int(t.n_bytes),
                    data_offset=int(t.data_offset),
                    part=i,
                )
        self.fields: Mapping[str, Any] = {
            name: _field_value(field) for name, field in self._reader.fields.items()
        }
        self.metadata: Mapping[str, Any] = {
            name: value for name, value in self.fields.items() if not name.startswith("GGUF.")
        }
        #: Stored matrices that are shown as the two they consist of, by name.
        self.stacked: dict[str, tuple[str, ...]] = {}
        self._unstack()

    def _unstack(self) -> None:
        """Show matrices that a file stores on top of each other one by one.

        Phi and Qwen 4 files do this for speed. Rows are stored one after another, so each
        matrix is a plain stretch of the file, and everything else can use the
        names that it has in files that keep them apart.
        """
        arch = self.architecture
        streams = int(self.get(f"{arch}.hyper_connection.count", 0))
        heads = int(self.get(f"{arch}.ssm.time_step_rank", 0))
        #: the parts from top to bottom, with their rows; None: all that is left
        parts_in: dict[str, list[tuple[str, int | None]]] = {
            "attn_qkv_gate": [("attn_qkv", None),
                              ("attn_gate", heads * int(self.get(f"{arch}.ssm.state_size", 0)))],
            "ssm_beta_alpha": [("ssm_beta", None), ("ssm_alpha", heads)],
            "hc_attn_down_inject": [("hc_attn_down", None), ("hc_attn_inject", streams)],
            "hc_ffn_down_inject": [("hc_ffn_down", None), ("hc_ffn_inject", streams)]}
        if arch == "phi3":
            all_heads = int(self.get(f"{arch}.attention.head_count", 0))
            size = int(self.get(f"{arch}.attention.key_length", 0)
                       or int(self.get(f"{arch}.embedding_length", 0)) // max(1, all_heads))
            shared = size * int(self.get(f"{arch}.attention.head_count_kv", all_heads))
            inner = int(self.get(f"{arch}.feed_forward_length", 0))
            parts_in |= {"attn_qkv": [("attn_q", None), ("attn_k", shared), ("attn_v", shared)],
                         "ffn_up": [("ffn_gate", None), ("ffn_up", inner)]}
        found: dict[str, TensorInfo] = {}
        for name, info in self.tensor_infos.items():
            layer, _, kind = name.removesuffix(".weight").rpartition(".")
            parts, total = parts_in.get(kind, []), info.shape[0]
            rest = total - sum(rows or 0 for _, rows in parts)
            if not name.startswith("blk.") or not parts or rest <= 0 or 0 in dict(parts).values():
                found[name] = info
                continue
            each, wide = info.n_bytes // total, info.n_elements // total
            size, stored = GGML_QUANT_SIZES[info.qtype]
            if info.n_bytes % total or wide % size or each != wide // size * stored:
                raise ValueError(f"cannot take {name} apart: its rows are not stored one "
                                 "after another")
            start = 0
            for part, rows in parts:
                count = rest if rows is None else rows
                full = f"{layer}.{part}.weight"
                found[full] = replace(
                    info, name=full, shape=(count, *info.shape[1:]),
                    n_elements=info.n_elements // total * count, n_bytes=each * count,
                    data_offset=info.data_offset + start * each)
                start += count
            self.stacked[name] = tuple(f"{layer}.{part}.weight" for part, _ in parts)
        self.tensor_infos = found

    # ------------------------------------------------------------------ info

    @property
    def version(self) -> int:
        return int(self.fields.get("GGUF.version", 0))

    @property
    def architecture(self) -> str:
        return str(self.metadata.get("general.architecture", "unknown"))

    @property
    def name(self) -> str:
        return str(self.metadata.get("general.name", self.path.stem))

    def get(self, key: str, default: Any = None) -> Any:
        return self.metadata.get(key, default)

    def tensor_names(self) -> list[str]:
        return list(self.tensor_infos)

    # ------------------------------------------------------------------ data

    def read_tensor_bytes(self, name: str) -> NDArray[np.uint8]:
        """Return a read-only uint8 view of the tensor's raw stored bytes."""
        info = self._info(name)
        view = self._readers[info.part].data[info.data_offset : info.data_offset + info.n_bytes]
        view = np.asarray(view, dtype=np.uint8)
        view.flags.writeable = False
        return view

    def tensor(self, name: str) -> Tensor:
        return Tensor(self, self._info(name))

    def _info(self, name: str) -> TensorInfo:
        try:
            return self.tensor_infos[name]
        except KeyError:
            raise KeyError(f"no tensor named {name!r} in {self.path.name}") from None

    def iter_tensors(self) -> Iterator[tuple[str, TensorInfo]]:
        yield from self.tensor_infos.items()

    # ------------------------------------------------------------ lifecycle

    def close(self) -> None:
        """Release the mmap. The object is unusable afterwards."""
        for reader in getattr(self, "_readers", ()):
            data = getattr(reader, "data", None)
            if isinstance(data, np.memmap):
                try:
                    data._mmap.close()
                except Exception:
                    pass
        self._readers, self._reader = [], None

    def __enter__(self) -> "GGUFFile":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __repr__(self) -> str:
        return (
            f"GGUFFile(path={self.path.name!r}, arch={self.architecture!r}, "
            f"tensors={len(self.tensor_infos)})"
        )
