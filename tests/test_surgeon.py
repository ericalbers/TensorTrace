"""Weight surgery, batched runs, the two-prompt study, and exporting."""

from __future__ import annotations

import numpy as np
import pytest

from tensortrace.analysis import path, project, similarity, unit
from tensortrace.analysis.surgeon import (
    compare_groups, find_writers, run_group, split_prompts, study, try_out,
)
from tensortrace.edits import EditOp, EditRecord, PatchTable, remove_direction, scale_parts
from tensortrace.exec import (
    BatchRunner, CharTokenizer, ChatTokenizer, ExecutionStepper, KeepingStepper, OpType, Recording, Stopped, generate,
    read_as_words,
)
from tensortrace.gguf import GGUFFile
from tensortrace.gguf.export import export_model

VOCAB = 64
A, B = ["abc", "dea", "bca", "aab"], ["xyz", "zyw", "wxx", "yzz"]


@pytest.fixture
def model(llama_model_path):
    with GGUFFile(llama_model_path) as gguf:
        yield gguf


def _reader(gguf, table=None):
    stepper = ExecutionStepper(gguf, CharTokenizer(VOCAB), patch_table=table)

    def read(name, optional=False):
        if optional and name not in gguf.tensor_infos:
            return None
        return stepper.read(name)
    return stepper, read


def _cut(gguf, table, **kwargs):
    stepper, read = _reader(gguf, table)
    direction = np.random.default_rng(1).standard_normal(stepper.model.hidden_dim)
    surgery = remove_direction(read, stepper.model, direction, range(stepper.model.n_layers),
                               **kwargs)
    table.add_surgery(surgery)
    return (direction / np.linalg.norm(direction)).astype(np.float32), surgery


@pytest.mark.parametrize("fixture", ["llama_model_path", "qwen3_style_model_path"])
def test_batched_runs_match_the_stepper(request, fixture) -> None:
    with GGUFFile(request.getfixturevalue(fixture)) as gguf:
        table = PatchTable()
        _cut(gguf, table)
        tokenizer = CharTokenizer(VOCAB)
        prompts = ["abcd", "x", "hello"]
        kept = {}
        runner = BatchRunner(gguf, tokenizer, table)
        scores = runner.begin([tokenizer.encode(p) for p in prompts],
                              lambda layer, *state: kept.__setitem__(layer, state))
        written, _ = generate(BatchRunner(gguf, tokenizer, table),
                              [tokenizer.encode(p) for p in prompts], 4)
        kept_runner = BatchRunner(gguf, tokenizer, table, keep_weights=True)
        assert generate(kept_runner, [tokenizer.encode(p) for p in prompts], 4)[0] == written
        for i, prompt in enumerate(prompts):
            stepper = ExecutionStepper(gguf, tokenizer, patch_table=table)
            run = Recording.of_run(stepper, prompt, 4)
            last = run.n_prompt - 1
            np.testing.assert_allclose(scores[i], run.logits(last), atol=1e-4)
            for layer, seen in run.passes(last).items():
                neurons, heads, stream = (x[i] for x in kept[layer])
                np.testing.assert_allclose(neurons, seen.neurons, atol=1e-5)
                np.testing.assert_allclose(heads, seen.mixed, atol=1e-5)
                np.testing.assert_allclose(stream, seen.after, atol=1e-5)
            assert written[i] == [t for t, _ in run.tokens[run.n_prompt:]]


def test_kept_weights_change_nothing(model) -> None:
    table = PatchTable()
    _cut(model, table)
    keeping = KeepingStepper(model, CharTokenizer(VOCAB), patch_table=table)
    plain = ExecutionStepper(model, CharTokenizer(VOCAB), patch_table=table)
    for prompt in ("abc", "xy"):          # the second run uses what was kept
        for one, two in zip(Recording.of_run(keeping, prompt, 2).events,
                            Recording.of_run(plain, prompt, 2).events, strict=True):
            assert one.point == two.point
            if one.values is not None:
                np.testing.assert_array_equal(one.values, two.values)
    assert keeping._kept


def test_batched_runs_can_be_stopped(model) -> None:
    with pytest.raises(Stopped):
        BatchRunner(model, CharTokenizer(VOCAB), stop=lambda: True).begin([[1]])


def test_removing_a_direction(model) -> None:
    table = PatchTable()
    clean_stepper, clean = _reader(model)
    unit_vector, surgery = _cut(model, table)
    stepper, read = _reader(model, table)
    for name in surgery.tensors:
        whole = read(name)
        assert np.abs(unit_vector @ whole).max() < 1e-6
        expected = clean(name) - np.outer(unit_vector, unit_vector @ clean(name))
        np.testing.assert_allclose(whole, expected, atol=1e-6)
        # any slice is the same part of the whole
        np.testing.assert_array_equal(stepper.read(name, (slice(3, 9),)), whole[3:9])
        np.testing.assert_allclose(stepper.read(name, (slice(None), 5)), whole[:, 5:6])
        np.testing.assert_allclose(stepper.read(name, (7,)), whole[7:8])
    # so no layer moves the stream along it any more
    run = Recording.of_run(stepper, "abc")
    for layer in run.passes(2).values():
        assert abs(unit_vector @ (layer.after - layer.before)) < 1e-5
    # other tensors are untouched, and undoing restores the model exactly
    np.testing.assert_array_equal(read("output.weight"), clean("output.weight"))
    assert not table.is_clean()
    assert table.undo_surgery() is surgery and table.is_clean()
    np.testing.assert_array_equal(read("blk.0.ffn_down.weight"), clean("blk.0.ffn_down.weight"))


def test_strength_and_embeddings(model) -> None:
    table = PatchTable()
    unit_vector, _ = _cut(model, table, strength=0.5, embeddings=True)
    _, read = _reader(model, table)
    _, clean = _reader(model)
    np.testing.assert_allclose(unit_vector @ read("blk.1.ffn_down.weight"),
                               0.5 * (unit_vector @ clean("blk.1.ffn_down.weight")), atol=1e-6)
    np.testing.assert_allclose(read("token_embd.weight") @ unit_vector,
                               0.5 * (clean("token_embd.weight") @ unit_vector), atol=1e-6)


def test_a_zero_direction_is_refused(model) -> None:
    stepper, read = _reader(model)
    with pytest.raises(ValueError, match="zero"):
        remove_direction(read, stepper.model, np.zeros(stepper.model.hidden_dim), [0])


def test_silencing_parts_and_stacking(model) -> None:
    table = PatchTable()
    unit_vector, _ = _cut(model, table)
    stepper, read = _reader(model, table)
    before = read("blk.1.attn_output.weight")
    table.add_surgery(scale_parts(stepper.model, [("head", 1, 2), ("ffn", 0, 7)], 0.0))
    after, width = read("blk.1.attn_output.weight"), stepper.model.head_dim
    assert not after[:, 2 * width:3 * width].any()
    np.testing.assert_array_equal(np.delete(after, range(2 * width, 3 * width), axis=1),
                                  np.delete(before, range(2 * width, 3 * width), axis=1))
    assert not read("blk.0.ffn_down.weight")[:, 7].any()
    assert not stepper.read("blk.0.ffn_down.weight", (slice(None), 7)).any()
    assert stepper.read("blk.0.ffn_down.weight", (slice(None), 8)).any()
    # point edits apply on top; copies for replays keep the surgeries
    from tensortrace.edits import EditScope, Lifetime
    from tensortrace.exec import ExecPoint
    table.put(EditRecord(
        tensor="blk.0.ffn_down.weight", index=(0, 7), op=EditOp.SET, value=3.0,
        lifetime=Lifetime.SESSION, scope=EditScope.WEIGHT, label="",
        created_at=ExecPoint(-1, OpType.EMBED_LOOKUP, 0)))
    assert read("blk.0.ffn_down.weight")[0, 7] == 3.0
    assert table.copy().surgeries == table.surgeries
    assert len(table.surgeries_only()) == 0 and table.surgeries_only().surgeries


def test_study_and_writers(model) -> None:
    tokenizer = CharTokenizer(VOCAB)
    found = study(model, tokenizer, A, B)
    stepper, read = _reader(model)
    gap = found.b.streams.mean(axis=0) - found.a.streams.mean(axis=0)
    np.testing.assert_allclose(np.linalg.norm(gap, axis=1)[:, None] * found.directions, gap,
                               atol=1e-6)
    writers = find_writers(found, read, stepper.model, 1, count=10 ** 6)
    embedded = [np.mean([clean_embedding(stepper, tokenizer, p) for p in group], axis=0)
                for group in (A, B)]
    along = found.directions[1] @ (embedded[1] - embedded[0]) / np.linalg.norm(gap[1])
    assert sum(w.share for w in writers) + along == pytest.approx(1.0, abs=1e-4)
    assert find_writers(found, read, stepper.model, 1, count=3) == writers[:3]


def clean_embedding(stepper, tokenizer, prompt):
    return stepper.read("token_embd.weight", (tokenizer.encode(prompt)[-1],)).reshape(-1)


def test_what_ordinary_prompts_share_is_kept(model) -> None:
    found = study(model, CharTokenizer(VOCAB), A, B)
    shared = found.a.streams[:, 1].mean(axis=0)
    direction = found.removable(1)
    assert abs(direction @ shared) < 1e-5 * np.linalg.norm(shared)
    assert np.linalg.norm(direction) == pytest.approx(1.0)
    np.testing.assert_allclose(found.removable(1, keep_shared=False), found.directions[1],
                               atol=1e-6)
    found.directions[1] = shared / np.linalg.norm(shared)      # nothing else is left
    assert not found.removable(1).any()


def test_chat_format() -> None:
    class Inner:
        eos_token_id = 7
        encode_special = staticmethod(lambda text: [ord(c) for c in text])

    template = ("{{ bos_token }}{% for m in messages %}<{{ m.role }}>{{ m.content }}"
                "{% endfor %}{% if add_generation_prompt %}<assistant>{% endif %}")
    metadata = {"tokenizer.chat_template": template,
                "tokenizer.ggml.tokens": ["a", "^"], "tokenizer.ggml.bos_token_id": 1}
    chat = ChatTokenizer(Inner(), metadata)
    assert "".join(map(chr, chat.encode("hi {{ x }}"))) == "^<user>hi {{ x }}<assistant>"
    assert chat.eos_token_id == 7
    with pytest.raises(ValueError, match="no chat format"):
        ChatTokenizer(Inner(), {})
    # Qwen 4 marks the model's own words, which only matters for training
    marked = "{% generation %}" + template + "{% endgeneration %}"
    same = ChatTokenizer(Inner(), metadata | {"tokenizer.chat_template": marked})
    assert same.render("hi") == chat.render("hi")
    with pytest.raises(ValueError, match="cannot be read"):
        ChatTokenizer(Inner(), metadata | {"tokenizer.chat_template": "{% nonsense %}"})
    with pytest.raises(ValueError, match="own tokenizer"):
        ChatTokenizer(CharTokenizer(VOCAB), metadata)
    with pytest.raises(ValueError, match="template failed"):
        ChatTokenizer(Inner(), {"tokenizer.chat_template":
                                "{{ raise_exception('no') }}"}).encode("x")


def test_held_out_check_is_honest(model) -> None:
    group = run_group(model, CharTokenizer(VOCAB), A)
    rng = np.random.default_rng(0)

    def fake(offset, n=20):
        streams = rng.standard_normal((n, 2, 32))
        streams[:, 1, 0] += offset
        return type(group)(["p"] * n, streams, group.neurons, group.heads)
    noise = compare_groups(fake(0), fake(0)).held_out
    assert (0.2 < noise).all() and (noise < 0.8).all()       # nothing to find
    found = compare_groups(fake(0), fake(12))
    assert found.held_out[1] == 1.0 and found.suggested == 1
    assert compare_groups(fake(0, 2), fake(9, 2)).held_out is None  # too few to tell


def test_trying_out(model) -> None:
    table = PatchTable()
    tokenizer = CharTokenizer(VOCAB)
    pairs = [("A", "abc"), ("B", "xyz")]
    same = try_out(model, tokenizer, pairs, 3, table)
    assert all(t.before == t.after and t.shift == 0 for t in same.trials)
    _cut(model, table, strength=5.0)
    told = []
    changed = try_out(model, tokenizer, pairs, 3, table, progress=told.append)
    assert [t.before for t in changed.trials] == [t.before for t in same.trials]
    assert changed.shift("A") > 0 and told


@pytest.mark.parametrize("fixture", ["llama_model_path", "qwen3_style_model_path"])
def test_export(request, tmp_path, fixture) -> None:
    with GGUFFile(request.getfixturevalue(fixture)) as gguf:
        table = PatchTable()
        _, surgery = _cut(gguf, table, embeddings=True)
        stepper, read = _reader(gguf, table)
        report = export_model(gguf, tmp_path / "new.gguf", read, surgery.tensors, "edited")
        assert sorted(p.name for p in tmp_path.iterdir()) == ["new.gguf"]
        assert report.error < 1e-6 and "tensors changed" in report.summary()
        with GGUFFile(tmp_path / "new.gguf") as copy:
            for key, value in gguf.metadata.items():
                np.testing.assert_array_equal(copy.metadata[key], value)
            assert copy.metadata["general.description"] == "edited"
            one = Recording.of_run(ExecutionStepper(copy, CharTokenizer(VOCAB)), "abc")
        two = Recording.of_run(stepper, "abc")
        np.testing.assert_allclose(one.logits(2), two.logits(2), atol=1e-5)
        with pytest.raises(ValueError, match="never overwritten"):
            export_model(gguf, gguf.path, read, surgery.tensors)
        (tmp_path / "x.gguf").write_text("keep")
        assert export_model(gguf, tmp_path / "x.gguf", read, surgery.tensors,
                            stop=lambda: True) is None
        assert (tmp_path / "x.gguf").read_text() == "keep"
        assert len(list(tmp_path.iterdir())) == 2


def test_export_of_formats_that_cannot_be_written(tiny_gguf_path, tmp_path) -> None:
    with GGUFFile(tiny_gguf_path) as gguf:
        chosen = [n for n, t in gguf.tensor_infos.items()
                  if len(t.shape) == 2 and t.shape[1] % 32 == 0]
        report = export_model(gguf, tmp_path / "new.gguf",
                              lambda name: gguf.tensor(name).dequantize(), chosen)
        for name, (before, after) in report.stored_as.items():
            assert after == (before if before in ("F32", "F16", "Q8_0", "Q4_0") else "Q8_0")


def test_split_prompts() -> None:
    assert split_prompts(" one \n\n two\n") == ["one", "two"]


# ------------------------------------------------------------ latent space


def test_words_by_layer_end_in_the_prediction(model) -> None:
    stepper, _ = _reader(model)
    run = Recording.of_run(stepper, "abc")
    ids, chances = read_as_words(stepper, path(run, 2)[1:], count=3, chunk=10)
    assert list(ids[-1]) == [i for i, _, _ in run.top[2][:3]]
    np.testing.assert_allclose(chances[-1], [p for _, _, p in run.top[2][:3]], rtol=1e-4)


def test_paths_and_projections(model) -> None:
    stepper, _ = _reader(model)
    run = Recording.of_run(stepper, "abc")
    points = path(run, 1)
    np.testing.assert_array_equal(points[2], run.passes(1)[1].after)
    np.testing.assert_array_equal(points[0], stepper.read("token_embd.weight", (
        run.tokens[1][0],)).reshape(-1))
    rng = np.random.default_rng(0)
    flat = rng.standard_normal((40, 3)) @ rng.standard_normal((3, 50))
    fitted = project(flat)
    assert fitted.kept == pytest.approx(1.0)
    shown = fitted(flat)              # three true dimensions: distances survive
    np.testing.assert_allclose(np.linalg.norm(shown[0] - shown[1]),
                               np.linalg.norm(flat[0] - flat[1]), rtol=1e-6)
    np.testing.assert_allclose(project(-flat + 2 * flat.mean(axis=0), like=fitted).axes,
                               fitted.axes, atol=1e-6)
    for few in (flat[:1], flat[:2]):
        assert np.isfinite(project(few)(few)).all()
    assert similarity(flat[0], flat[:1] * 5)[0] == pytest.approx(1.0)
    assert np.linalg.norm(unit(flat), axis=1) == pytest.approx(1.0)


def test_chat_formats_that_leave_things_to_the_caller() -> None:
    from tensortrace.exec import ChatTokenizer

    class Inner:                    # one id per character, as SentencePiece: a space in front
        eos_token_id = 0

        def encode_special(self, text):
            return [ord(c) for c in (text if text.startswith("<") else " " + text)]

        def decode(self, ids):
            return "".join(map(chr, ids))
    bare = "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"
    metadata = {"tokenizer.chat_template": bare, "tokenizer.ggml.model": "llama",
                "tokenizer.ggml.tokens": ["a", "<s>"], "tokenizer.ggml.bos_token_id": 1,
                "tokenizer.ggml.add_bos_token": True}
    chat = ChatTokenizer(Inner(), metadata)
    asked = "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n"
    assert chat.render("Hi") == asked
    ids = chat.encode("Hi")
    assert ids[0] == 1 and chat.decode(ids[1:]) == asked        # the start token is added
    assert chat.decode(chat.encode_answer("Hi", "Yes")[1:]) == asked + "Yes"    # and no space
    spelled = ChatTokenizer(Inner(), metadata | {"tokenizer.chat_template": bare
                            + "{% if add_generation_prompt %}<|im_start|>bot\n{% endif %}"})
    assert spelled.render("Hi").endswith("<|im_end|>\n<|im_start|>bot\n")
