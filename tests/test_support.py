"""Detecting what a file is, and refusing what would run wrongly."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from gguf import GGUFWriter

from tensortrace.cli import main
from tensortrace.exec import CharTokenizer, ExecutionStepper
from tensortrace.exec.support import FAMILIES, find_models, identify
from tensortrace.gguf import GGUFFile


def _header(path: Path, arch: str, first: bool = True) -> Path:
    w = GGUFWriter(path, arch=arch)
    if not first:       # the design after other fields, of every awkward kind
        field = w.kv_data[0].pop("general.architecture")
        w.add_array("tokenizer.ggml.tokens", ["a", "bc", ""])
        w.add_array("tokenizer.ggml.scores", [0.5, 1.0])
        w.add_string("general.name", "x")
        w.add_bool("a.flag", True)
        w.add_uint32("a.number", 7)
        w.kv_data[0]["general.architecture"] = field
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return path


@pytest.mark.parametrize("first", [True, False])
def test_the_design_is_read_from_the_file_and_not_its_name(tmp_path: Path, first: bool) -> None:
    found = identify(_header(tmp_path / "gemma.gguf", "qwen3", first))
    assert (found.architecture, found.family, found.problem) == ("qwen3", "Qwen3", None)


def test_an_unknown_design_is_refused_with_the_ones_that_work(llama_model_path, tmp_path) -> None:
    found = identify(_header(tmp_path / "a.gguf", "deepseek2"))
    assert "deepseek2" in found.problem and "Gemma 3" in found.problem
    from tests.conftest import _write_transformer_model
    odd = _write_transformer_model(tmp_path / "odd.gguf", arch="mystery")
    with GGUFFile(odd) as gguf, pytest.raises(ValueError, match="cannot execute mystery"):
        ExecutionStepper(gguf, CharTokenizer(64))


@pytest.mark.parametrize("start, words", [
    (b"PK\x03\x04aaaaaaa", "PyTorch"), (b"\x80\x02aaaaaaaa", "PyTorch"),
    (b"\x40\x00\x00\x00\x00\x00\x00\x00{}", "safetensors"), (b"lmggaaaaaaa", "old format"),
    (b"hello world", "not a model"), (b"", "not a model"),
    (b"GGUF\x03\x00\x00\x00\x01", "damaged"),
])
def test_other_formats_are_named(tmp_path: Path, start: bytes, words: str) -> None:
    path = tmp_path / "x.gguf"
    path.write_bytes(start)
    assert words in identify(path).problem


def test_folders_and_split_files_say_what_to_do(tmp_path: Path) -> None:
    (tmp_path / "model.safetensors").write_bytes(b"x")
    assert "convert_hf_to_gguf" in identify(tmp_path).problem
    part = _header(tmp_path / "big-00001-of-00002.gguf", "llama")
    assert "big-00002-of-00002.gguf is missing" in identify(part).problem
    later = _header(tmp_path / "big-00002-of-00002.gguf", "llama")
    assert identify(part).problem is None
    assert identify(later) == identify(part)        # any part stands for the whole model
    assert [f.path for f in find_models(tmp_path)] == [part]
    assert identify(tmp_path / "missing.gguf").problem.startswith("cannot read")


def test_a_folder_lists_what_can_be_opened_first(tmp_path: Path, capsys) -> None:
    _header(tmp_path / "a.gguf", "clip")
    _header(tmp_path / "b.gguf", "llama")
    (tmp_path / "notes.txt").write_text("no")
    assert [f.path.name for f in find_models(tmp_path)] == ["b.gguf", "a.gguf"]
    assert main(["models", str(tmp_path)]) == 0
    one, two = json.loads(capsys.readouterr().out)["models"]
    assert one["supported"] and one["family"] == FAMILIES["llama"]
    assert not two["supported"] and "image" in two["why"]
    assert main(["models", str(tmp_path / "none")]) == 2


def test_the_window_offers_the_models_beside_its_own(llama_model_path, tmp_path,
                                                     monkeypatch) -> None:
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QMessageBox

    from tensortrace.ui.shell import TensorTraceShell

    mine, other = tmp_path / "mine.gguf", tmp_path / "other.gguf"
    shutil.copy(llama_model_path, mine)
    shutil.copy(llama_model_path, other)
    _header(tmp_path / "bert.gguf", "bert")
    broken = _header(tmp_path / "empty.gguf", "llama")      # the design is right, the rest missing
    told: list[str] = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a: told.append(a[-1]))
    shell = TensorTraceShell(str(mine), tokenizer_choice="char")
    try:
        combo = shell.models.combo
        assert combo.currentData() == str(mine)
        bert = combo.findData(str(tmp_path / "bert.gguf"))
        assert not combo.model().item(bert).isEnabled()
        combo.activated.emit(combo.findData(str(broken)))
        assert told and shell.next_model is None and combo.currentData() == str(mine)
        shell.playback.live = object()
        monkeypatch.setattr(QMessageBox, "question",
                            lambda *a: QMessageBox.StandardButton.No)
        combo.activated.emit(combo.findData(str(other)))
        assert shell.next_model is None
        monkeypatch.setattr(QMessageBox, "question",
                            lambda *a: QMessageBox.StandardButton.Yes)
        combo.activated.emit(combo.findData(str(other)))
        assert shell.next_model == str(other)
    finally:
        shell.playback.live = None
        shell.close()


def test_the_next_model_opens_with_the_same_prompt(llama_model_path, tmp_path,
                                                   monkeypatch) -> None:
    pytest.importorskip("PySide6")
    from PySide6.QtCore import QTimer

    from tensortrace.ui import shell as module

    other = tmp_path / "other.gguf"
    shutil.copy(llama_model_path, other)
    seen: list[tuple[str, str]] = []

    class Shell(module.TensorTraceShell):
        def show(self):
            super().show()
            seen.append((self.gguf.path.name, self.prompt_edit.text()))
            if len(seen) == 1:
                self.prompt_edit.setText("ba")
                QTimer.singleShot(0, lambda: self.open_model(str(other)))
            else:
                QTimer.singleShot(0, self.app.quit)

    monkeypatch.setattr(module, "TensorTraceShell", Shell)
    assert module.run_shell(str(llama_model_path), "ab", "char") == 0
    assert seen == [(Path(llama_model_path).name, "ab"), ("other.gguf", "ba")]


def test_text_is_split_even_if_llama_cpp_does_not_know_the_name(tmp_path, monkeypatch) -> None:
    llama_cpp = pytest.importorskip("llama_cpp")
    from gguf import GGUFWriter

    from tensortrace.exec.tokenizer import load_llama

    def model(pre: str) -> Path:
        writer = GGUFWriter(tmp_path / f"{pre}.gguf", arch="qwen4exp")
        writer.add_tokenizer_pre(pre)
        writer.add_tensor("token_embd.weight", np.zeros((2, 2), np.float32))
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
        return tmp_path / f"{pre}.gguf"
    asked = []

    def old_llama(model_path, verbose, kv_overrides=None, **options):
        asked.append(kv_overrides)
        if kv_overrides is None:
            raise ValueError("Failed to load model from file")
        return "opened"
    monkeypatch.setattr(llama_cpp, "Llama", old_llama)
    assert load_llama(model("qwen4"), n_ctx=8) == "opened"
    assert asked == [None, {"tokenizer.ggml.pre": "qwen35"}]
    with pytest.raises(ValueError, match="Failed to load"):
        load_llama(model("something-new"), n_ctx=8)
