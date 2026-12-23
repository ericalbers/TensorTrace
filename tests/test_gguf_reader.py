"""Tests for the read-only GGUF wrapper."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from gguf.constants import GGMLQuantizationType as Q

from tensortrace.gguf import GGUFFile


def test_metadata_and_tensor_index(tiny_gguf_path: Path) -> None:
    with GGUFFile(tiny_gguf_path) as gguf:
        assert gguf.architecture == "llama"
        assert gguf.name == "tiny-test"
        assert gguf.get("test.uint") == 7
        assert gguf.get("test.bool") is True
        assert gguf.get("test.string") == "hello-tensortrace"
        np.testing.assert_allclose(gguf.get("test.array"), [1.5, -2.5, 3.25])
        assert gguf.get("test.missing", default=42) == 42

        names = set(gguf.tensor_names())
        assert {
            "tok_embd.weight",
            "blk.0.attn_q.weight",
            "blk.0.attn_k.weight",
            "blk.0.ffn_gate.weight",
            "blk.0.ffn_up.weight",
            "blk.0.ffn_down.weight",
            "out.weight",
            "scalar.weight",
        } <= names

        info = gguf.tensor_infos["blk.0.attn_q.weight"]
        assert info.shape == (64, 64)
        assert info.qtype == Q.Q4_0
        assert info.n_elements == 4096
        assert info.n_bytes == 4096 // 32 * 18
        assert info.is_quantized
        assert info.n_blocks == 128

        f16 = gguf.tensor_infos["tok_embd.weight"]
        assert f16.qtype == Q.F16
        assert not f16.is_quantized
        assert f16.n_bytes == 64 * 64 * 2


def test_file_is_opened_read_only(tiny_gguf_path: Path) -> None:
    gguf = GGUFFile(tiny_gguf_path)
    try:
        memmap = gguf._reader.data
        assert isinstance(memmap, np.memmap)
        assert memmap.mode == "r"
    finally:
        gguf.close()


def test_read_tensor_bytes(tiny_gguf_path: Path) -> None:
    with GGUFFile(tiny_gguf_path) as gguf:
        raw = gguf.read_tensor_bytes("blk.0.attn_q.weight")
        assert raw.dtype == np.uint8
        assert raw.size == gguf.tensor_infos["blk.0.attn_q.weight"].n_bytes
        assert not raw.flags.writeable


def test_missing_tensor_raises(tiny_gguf_path: Path) -> None:
    with GGUFFile(tiny_gguf_path) as gguf:
        try:
            gguf.tensor("no.such.tensor")
        except KeyError as exc:
            assert "no.such.tensor" in str(exc)
        else:
            raise AssertionError("expected KeyError")
