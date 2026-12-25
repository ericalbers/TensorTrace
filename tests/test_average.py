"""Averaging two models of one design into a normal model file."""

import json

import numpy as np
import pytest
from gguf import GGUFReader, GGUFWriter

from tensortrace.analysis.average import Average
from tensortrace.cli import main
from tensortrace.exec import CharTokenizer
from tensortrace.exec.batch import BatchRunner
from tensortrace.gguf import GGUFFile

from conftest import _write_transformer_model


def _rewrite(source, path, change, tokens=None):
    """A copy of a test model with other weights: ``change(name, values)``, None to drop one."""
    reader = GGUFReader(source)
    out = GGUFWriter(path, arch="llama")
    for key, item in reader.fields.items():
        if not key.startswith("GGUF.") and key != "general.architecture":
            out.add_key_value(key, item.contents(), item.types[0])
    if tokens:
        out.add_token_list(tokens)
    for tensor in reader.tensors:
        values = change(tensor.name, np.array(tensor.data, np.float32))
        if values is not None:
            out.add_tensor(tensor.name, values.astype(np.float32))
    out.write_header_to_file()
    out.write_kv_data_to_file()
    out.write_tensors_to_file()
    out.close()
    return path


def _tuned(seed, size=.02):
    rng = np.random.default_rng(seed)
    return lambda name, v: v + rng.standard_normal(v.shape) * size


def _rescaled(name, v):
    """The same model with its scales spread differently, as AWQ does."""
    rng = np.random.default_rng(int(name.split(".")[1]) if name.startswith("blk") else 0)
    attn, ffn = rng.uniform(.3, 3, 32), rng.uniform(.3, 3, 32)
    neurons = rng.uniform(.3, 3, 48)
    if "attn_norm" in name:
        return v * attn
    if "ffn_norm" in name:
        return v * ffn
    if any(k in name for k in ("attn_q.", "attn_k.", "attn_v.")):
        return v / attn
    if "ffn_gate" in name:
        return v / ffn
    if "ffn_up" in name:
        return v / ffn * neurons[:, None]
    return v / neurons if "ffn_down" in name else v


@pytest.fixture
def family(tmp_path, llama_model_path):
    base = GGUFFile(llama_model_path)
    return base, *(GGUFFile(_rewrite(llama_model_path, tmp_path / f"{n}.gguf", _tuned(seed)))
                   for n, seed in (("a", 1), ("b", 2)))


def _scores(gguf):
    return BatchRunner(gguf, CharTokenizer(64)).begin([[5, 9, 2, 33]])[0]


def test_the_rescaled_model_is_the_same_model(tmp_path, llama_model_path) -> None:
    other = GGUFFile(_rewrite(llama_model_path, tmp_path / "awq.gguf", _rescaled))
    np.testing.assert_allclose(_scores(other), _scores(GGUFFile(llama_model_path)), atol=1e-4)


@pytest.mark.parametrize("rescale", (False, True))
def test_the_average_is_the_average(family, tmp_path, rescale) -> None:
    base, a, b = family
    if rescale:             # what the files look like must not matter
        b, base = (GGUFFile(_rewrite(g.path, tmp_path / f"s{i}.gguf", _rescaled))
                   for i, g in enumerate((b, base)))
    plain = {g: GGUFFile(g) for g in (family[1].path, family[2].path, family[0].path)}
    a0, b0, base0 = plain.values()
    half, added = Average(a, b, .25), Average(a, b, .5, base)
    # A's own scales are kept, up to the choice of scale for each neuron and channel
    for name in ("blk.0.attn_output.weight", "token_embd.weight", "output.weight"):
        x, y, z = (g.tensor(name).dequantize() for g in (a0, b0, base0))
        np.testing.assert_allclose(half.read(name), .75 * x + .25 * y, atol=1e-5)
        np.testing.assert_allclose(added.read(name), x + .5 * (y - z), atol=1e-5)
    np.testing.assert_allclose(_scores(Average(a, b, 1.0)), _scores(b0), atol=1e-3)
    if rescale:
        np.testing.assert_allclose(_scores(half), _scores(Average(a0, b0, .25)), atol=1e-3)
        np.testing.assert_allclose(_scores(added), _scores(Average(a0, b0, .5, base0)), atol=1e-3)
        assert min(half.likeness()) > .95


def test_adding_what_nobody_learned_changes_nothing(family) -> None:
    base, a, _ = family
    np.testing.assert_allclose(_scores(Average(a, base, 1.0, base)), _scores(a), atol=1e-4)


def test_parts_are_read_like_the_whole(family, tmp_path) -> None:
    base, a, b = family
    b = GGUFFile(_rewrite(b.path, tmp_path / "s.gguf", _rescaled))
    child = Average(a, b, .4, base)
    for name in ("blk.1.ffn_up.weight", "blk.1.ffn_down.weight", "token_embd.weight"):
        whole = child.read(name)
        for index in (3, (slice(2, 9),), (slice(None), 4), (5, 6), slice(1, 20, 3)):
            kept = tuple(slice(i, i + 1) if isinstance(i, int) else i
                         for i in (index if isinstance(index, tuple) else (index,)))
            got = child.read(name, index)
            assert got.shape == a.tensor(name).dequantize(index).shape
            np.testing.assert_allclose(got.ravel(), whole[kept].ravel(), atol=1e-6)


def test_vocabularies_that_differ_a_little(tmp_path, llama_model_path) -> None:
    names = [f"t{i}" for i in range(64)]
    a = GGUFFile(_rewrite(llama_model_path, tmp_path / "a.gguf", _tuned(1), names))

    def shorter(name, v):
        return None if name == "output.weight" else v[:-1] if name == "token_embd.weight" else v
    b = GGUFFile(_rewrite(llama_model_path, tmp_path / "b.gguf", shorter, names[:63]))
    with pytest.raises(ValueError, match="different tokens"):
        Average(a, b)                   # one of 64 is more than a hundredth
    import tensortrace.analysis.average as module
    old, module._DIFFERENT_TOKENS = module._DIFFERENT_TOKENS, .05
    try:
        child = Average(a, b, 1.0)
    finally:
        module._DIFFERENT_TOKENS = old
    assert child.kept_tokens == 1
    for name in ("token_embd.weight", "output.weight"):     # b's output is its embedding
        got = child.read(name)
        np.testing.assert_array_equal(got[63], a.tensor(name).dequantize()[63])
        np.testing.assert_allclose(got[:63], b.tensor("token_embd.weight").dequantize(), atol=1e-6)
        np.testing.assert_array_equal(child.read(name, (slice(60, 64),)), got[60:])


def _run(capsys, *args, code=0):
    found = main(["merge", "average", *map(str, args), "--tokenizer", "char"])
    out = json.loads(capsys.readouterr().out)
    assert found == code, out
    return out


def test_command_line(family, tmp_path, capsys, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "t.jsonl").write_text('{"prompt": "QRS", "avoid": "zz"}\n'
                                      '{"prompt": "RST", "expect": "no such answer"}')
    (tmp_path / "text.txt").write_text("QRST UVQR STUV QRSU")
    base, a, b = family
    made = _run(capsys, a.path, b.path, "--base", base.path, "--share", "0.5,1", "--tests",
                "t.jsonl", "--text", "text.txt", "--tokens", 3, "--out", "kid.gguf")
    assert made["passed_by_a_or_b"] == 1 and made["a_alone"]["passed"] == 1
    assert {t["share"] for t in made["tried"]} == {.5, 1} and made["tried"][0]["share"] == made["share"]
    bits = [t["bits_per_word"]["text.txt"] for t in made["tried"]]
    assert bits[0] <= bits[1]
    with GGUFFile("kid.gguf") as kid:
        assert kid.name == "kid" and "what b.gguf learned" in kid.metadata["general.description"]
        np.testing.assert_allclose(
            _scores(kid), _scores(Average(a, b, made["share"], base)), atol=1e-3)
    assert "exists" in _run(capsys, a.path, b.path, "--out", "kid.gguf", code=2)["error"]


def test_mistakes_are_explained(family, tmp_path, capsys, monkeypatch, llama_moe_model_path,
                                qwen3_style_model_path) -> None:
    monkeypatch.chdir(tmp_path)
    _, a, b = family

    def error(*args):
        return _run(capsys, *args, "--out", "x.gguf", code=2)["error"]
    stranger = _write_transformer_model(tmp_path / "stranger.gguf", seed=7)
    wide = _write_transformer_model(tmp_path / "wide.gguf", inter=64)
    assert "not relatives" in error(a.path, stranger)
    assert "intermediate_dim: 48 and 64" in error(a.path, wide)
    assert "differ in design" in error(a.path, qwen3_style_model_path)
    assert "mixture-of-experts" in error(llama_moe_model_path, llama_moe_model_path)
    assert "at most 1" in error(a.path, b.path, "--share", "1.5")
    assert "--tests or --text" in error(a.path, b.path, "--share", "0.2,0.4")
    assert "one of the files" in _run(capsys, a.path, b.path, "--force", "--out", a.path,
                                      code=2)["error"]
    assert not (tmp_path / "x.gguf").exists() and not list(tmp_path.glob("*.part"))
