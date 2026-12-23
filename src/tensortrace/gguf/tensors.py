"""Uniform tensor interface over quantized and full-precision GGUF tensors.

``Tensor.dequantize(index)`` is the workhorse: it decodes *only* the blocks
needed to satisfy the requested index. Contiguous flat ranges (whole tensors,
last-dim slices, single elements — the step-through hot paths) decode just the
covering blocks; genuinely non-contiguous slices fall back to a full decode
followed by NumPy fancy indexing (correct, but not slice-optimal; see the
optimization note in IMPLEMENTATION-PLAN.md Phase 2).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from gguf.constants import GGMLQuantizationType as Q

from . import dequant

if TYPE_CHECKING:
    from .reader import GGUFFile, TensorInfo

Index = int | slice | None | tuple[Any, ...]


def dequantize_with_blocks(
    gguf: "GGUFFile", tensor: str, index: Index,
    replacements: dict[int, bytes],
) -> NDArray[np.float32]:
    """Dequantize a tensor with some blocks' raw bytes replaced in memory.

    Bake-into-block (Part II §10.1): the block is re-quantized in memory so
    the edit participates in the block's scale arithmetic. The GGUF file is
    never touched — replacements live only in this read. Slightly slower
    than a plain slice read (full decode + fancy indexing), which is fine
    because baked edits are rare and the tool is deliberately slow.
    """
    info = gguf.tensor_infos[tensor]
    raw = np.frombuffer(gguf.read_tensor_bytes(tensor), dtype=np.uint8).copy()
    ts = dequant.type_size(info.qtype)
    for block, block_bytes in replacements.items():
        raw[block * ts:(block + 1) * ts] = np.frombuffer(block_bytes, dtype=np.uint8)
    full = dequant.dequantize(raw, info.qtype).reshape(info.shape)
    slices, out_shape, _ = normalize_index(index, info.shape)
    return np.ascontiguousarray(full[slices].reshape(out_shape))


def normalize_index(
    index: Index, shape: tuple[int, ...]
) -> tuple[tuple[slice, ...], tuple[int, ...], tuple[int, int] | None]:
    """Normalize an index expression against a tensor shape.

    Returns ``(slices, out_shape, flat_range)`` where ``slices`` is a tuple of
    one :class:`slice` per dimension (ints are widened to unit slices),
    ``out_shape`` is the resulting array shape, and ``flat_range`` is the
    contiguous ``[start, stop)`` flat-element range when the selection is
    contiguous in memory (otherwise ``None``).
    """
    shape = tuple(int(d) for d in shape)

    if index is None:
        index = (slice(None),) * len(shape)
    elif isinstance(index, (int, np.integer, slice)):
        index = (index,)
    else:
        index = tuple(index)

    if any(i is Ellipsis for i in index):
        if sum(1 for i in index if i is Ellipsis) > 1:
            raise IndexError("an index can only have a single ellipsis")
        pos = index.index(Ellipsis)
        n_missing = len(shape) - (len(index) - 1)
        index = index[:pos] + (slice(None),) * n_missing + index[pos + 1 :]

    if len(index) > len(shape):
        raise IndexError(f"too many indices for shape {shape}: {index!r}")
    index = index + (slice(None),) * (len(shape) - len(index))

    slices: list[slice] = []
    out_shape: list[int] = []
    partial_ax: int | None = None
    contiguous = True

    for ax, (idx, dim) in enumerate(zip(index, shape)):
        if isinstance(idx, (int, np.integer)):
            i = int(idx)
            if i < 0:
                i += dim
            if not 0 <= i < dim:
                raise IndexError(f"index {idx} out of bounds for axis {ax} with size {dim}")
            s = slice(i, i + 1, 1)
            out_shape.append(1)
            if partial_ax is not None:
                contiguous = False  # a unit dim after a partial dim breaks contiguity
        elif isinstance(idx, slice):
            start, stop, step = idx.indices(dim)
            length = len(range(start, stop, step))
            s = slice(start, stop, step)
            out_shape.append(length)
            full = step == 1 and length == dim
            if step != 1 or (partial_ax is not None and not full):
                contiguous = False
            if not full and length > 1:
                partial_ax = ax
        else:
            raise NotImplementedError(
                f"fancy indexing ({idx!r}) is not supported yet; use ints and slices"
            )
        slices.append(s)

    flat_range: tuple[int, int] | None = None
    if contiguous:
        strides = [int(np.prod(shape[ax + 1 :])) for ax in range(len(shape))]
        starts = [slices[ax].start for ax in range(len(shape))]
        start = int(sum(a * b for a, b in zip(starts, strides)))
        length = int(np.prod(out_shape, dtype=np.int64)) if out_shape else 1
        flat_range = (start, start + length)

    return tuple(slices), tuple(out_shape), flat_range


class Tensor:
    """Read-only accessor for a single tensor inside a :class:`GGUFFile`."""

    def __init__(self, file: "GGUFFile", info: "TensorInfo") -> None:
        self._file = file
        self.info = info

    # ------------------------------------------------------------ metadata

    @property
    def name(self) -> str:
        return self.info.name

    @property
    def shape(self) -> tuple[int, ...]:
        return self.info.shape

    @property
    def qtype(self) -> Q:
        return self.info.qtype

    @property
    def n_elements(self) -> int:
        return self.info.n_elements

    # ------------------------------------------------------------- reading

    def read_bytes(self) -> NDArray[np.uint8]:
        """Raw stored bytes (read-only view into the file's mmap)."""
        return self._file.read_tensor_bytes(self.info.name)

    def dequantize(self, index: Index = None) -> NDArray[np.float32]:
        """Dequantize the tensor (or the requested index into it) to float32.

        Only the blocks intersecting the request are decoded when the request
        is a contiguous flat range; see :func:`normalize_index`.
        """
        slices, out_shape, flat_range = normalize_index(index, self.info.shape)

        if flat_range is not None:
            start, stop = flat_range
            if stop <= start:
                return np.empty(out_shape, dtype=np.float32)
            if self.info.qtype in dequant.DIRECT_TYPES:
                es = dequant.element_size(self.info.qtype)
                raw = self.read_bytes()[start * es : stop * es]
                values = dequant.dequantize(raw, self.info.qtype)
            else:
                bs, ts = dequant.block_size(self.info.qtype), dequant.type_size(self.info.qtype)
                b0, b1 = start // bs, (stop - 1) // bs
                raw = self.read_bytes()[b0 * ts : (b1 + 1) * ts]
                decoded = dequant.dequantize(raw, self.info.qtype)
                off = start - b0 * bs
                values = decoded[off : off + (stop - start)]
            return values.reshape(out_shape)

        # Non-contiguous selection: decode the whole tensor, then slice.
        full = dequant.dequantize(self.read_bytes(), self.info.qtype).reshape(self.info.shape)
        return np.ascontiguousarray(full[slices].reshape(out_shape))

    def __repr__(self) -> str:
        return (
            f"Tensor(name={self.info.name!r}, shape={self.info.shape}, "
            f"qtype={self.info.qtype.name})"
        )
