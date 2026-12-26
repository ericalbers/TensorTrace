"""Slice semantics for Tensor.dequantize: exact, on-demand decoding."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tensortrace.gguf import GGUFFile, dequant, normalize_index
from tensortrace.gguf.tensors import Tensor


def _full_reference(gguf: GGUFFile, name: str) -> np.ndarray:
    """Full-tensor decode via our own dequantizer (validated elsewhere vs oracle)."""
    return gguf.tensor(name).dequantize()


def test_normalize_index_basics() -> None:
    shape = (4, 5, 6)
    slices, out_shape, flat_range = normalize_index((1, slice(1, 4), 2), shape)
    assert slices == (slice(1, 2, 1), slice(1, 4, 1), slice(2, 3, 1))
    assert out_shape == (1, 3, 1)
    assert flat_range is None  # non-contiguous: int after a partial dim

    slices, out_shape, flat_range = normalize_index((slice(None), slice(1, 4), 2), shape)
    assert out_shape == (4, 3, 1)
    assert flat_range is None  # non-contiguous: int after a partial dim

    slices, out_shape, flat_range = normalize_index((-1, slice(None)), (4, 6))
    assert slices == (slice(3, 4, 1), slice(0, 6, 1))
    assert out_shape == (1, 6)
    assert flat_range == (18, 24)

    slices, out_shape, flat_range = normalize_index(None, shape)
    assert out_shape == shape
    assert flat_range == (0, 120)


def test_quantized_slices_match_full_decode(tiny_gguf_path: Path) -> None:
    with GGUFFile(tiny_gguf_path) as gguf:
        t = gguf.tensor("blk.0.attn_q.weight")  # Q4_0, (64, 64)
        full = _full_reference(gguf, t.name)

        np.testing.assert_array_equal(t.dequantize(), full)
        np.testing.assert_array_equal(t.dequantize((3, 7)), full[3:4, 7:8])
        np.testing.assert_array_equal(t.dequantize((2, slice(7, 19))), full[2:3, 7:19])
        np.testing.assert_array_equal(t.dequantize((slice(5, 9),)), full[5:9])
        np.testing.assert_array_equal(t.dequantize((-1, 0)), full[-1:, :1])
        # non-contiguous path: both dims sliced
        np.testing.assert_array_equal(t.dequantize((slice(1, 4), slice(2, 6))), full[1:4, 2:6])
        # partial first dim + full last dim stays on the contiguous fast path
        np.testing.assert_array_equal(t.dequantize((slice(33, 41),)), full[33:41])


def test_k_quant_slices_match_full_decode(tiny_gguf_path: Path) -> None:
    with GGUFFile(tiny_gguf_path) as gguf:
        t = gguf.tensor("blk.0.ffn_gate.weight")  # Q4_K, (128, 256)
        full = _full_reference(gguf, t.name)
        np.testing.assert_array_equal(t.dequantize((5, 250)), full[5:6, 250:251])
        np.testing.assert_array_equal(t.dequantize((7, slice(0, 256, 2))), full[7:8, 0:256:2])
        np.testing.assert_array_equal(t.dequantize((slice(0, 3), slice(100, 200))),
                                      full[0:3, 100:200])


def test_direct_format_slices(tiny_gguf_path: Path) -> None:
    with GGUFFile(tiny_gguf_path) as gguf:
        t = gguf.tensor("tok_embd.weight")  # F16, (64, 64)
        full = _full_reference(gguf, t.name)
        np.testing.assert_array_equal(t.dequantize((10, 11)), full[10:11, 11:12])
        np.testing.assert_array_equal(t.dequantize((slice(3, 6), slice(8, 10))),
                                      full[3:6, 8:10])

        t32 = gguf.tensor("scalar.weight")  # F32, (32,)
        assert t32.dequantize(4).shape == (1,)
        assert t32.dequantize(4).item() == t32.dequantize()[4]


def test_f32_views_are_read_only(tiny_gguf_path: Path) -> None:
    with GGUFFile(tiny_gguf_path) as gguf:
        values = gguf.tensor("scalar.weight").dequantize()
        assert not values.flags.writeable


def test_errors(tiny_gguf_path: Path) -> None:
    with GGUFFile(tiny_gguf_path) as gguf:
        t = gguf.tensor("scalar.weight")  # (32,)
        with pytest.raises(IndexError):
            t.dequantize((5, 5))  # too many indices
        with pytest.raises(IndexError):
            t.dequantize(32)
        with pytest.raises(NotImplementedError):
            t.dequantize(([0, 1],))  # fancy indexing


@pytest.mark.parametrize("name", ["tok_embd.weight", "blk.0.attn_q.weight"])
@pytest.mark.parametrize("index", [
    (slice(None), 7), (slice(None), slice(7, 8)), (slice(None), slice(8, 40)),
    (slice(3, 9), slice(8, 40)), (slice(3, 4), slice(8, 40)), (slice(3, 9),), (5, 6)])
def test_slices_match_the_full_tensor(tiny_gguf_path, name, index) -> None:
    """Columns in particular: they are not one contiguous run of the file."""
    with GGUFFile(tiny_gguf_path) as gguf:
        tensor = gguf.tensor(name)
        full = tensor.dequantize().copy()
        np.testing.assert_array_equal(tensor.dequantize(index).reshape(-1),
                                      full[index].reshape(-1))


@pytest.mark.parametrize("qtype", sorted(dequant.SUPPORTED_TYPES), ids=lambda q: q.name)
def test_parts_of_rows_read_only_their_blocks(qtype, monkeypatch) -> None:
    """One neuron's column must not cost decoding a stack of experts."""
    shape, rng = (3, 4, 512), np.random.default_rng(0)
    values = 1 if qtype in dequant.DIRECT_TYPES else dequant.block_size(qtype)
    data = rng.integers(0, 60, 3 * 4 * 512 // values * dequant.type_size(qtype), dtype=np.uint8)
    file = SimpleNamespace(read_tensor_bytes=lambda name: data)
    tensor = Tensor(file, SimpleNamespace(name="x", shape=shape, qtype=qtype))
    decode, sizes = dequant.dequantize, []
    full = decode(data, qtype).reshape(shape)
    monkeypatch.setattr(dequant, "dequantize",
                        lambda raw, q: sizes.append(raw.size) or decode(raw, q))
    for index, kept in [
        ((1, slice(None), slice(300, 301)), (slice(1, 2), slice(None), slice(300, 301))),
        ((slice(None), 2, slice(250, 270)), (slice(None), slice(2, 3), slice(250, 270))),
        ((slice(0, 3, 2), slice(1, 3), slice(0, 512, 5)),) * 2,
        ((slice(None), slice(None), slice(9, 9)),) * 2,
    ]:
        found = tensor.dequantize(index)
        np.testing.assert_array_equal(found, full[kept])
        assert found.flags.c_contiguous and found.flags.writeable
    assert sizes[0] == 4 * dequant.type_size(qtype)         # one block of each of four rows
