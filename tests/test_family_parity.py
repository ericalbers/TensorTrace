"""Gemma's and Llama 3.1's own rules against llama.cpp, on tiny random models."""

from __future__ import annotations

import numpy as np
import pytest
from gguf import GGUFWriter

from tensortrace.analysis.activity import word_activity
from tensortrace.analysis.patching import patch_activity
from tensortrace.analysis.surgeon import find_writers, study
from tensortrace.edits import PatchTable, remove_direction
from tensortrace.exec import CharTokenizer, ExecutionStepper, OpType, Recording
from tensortrace.exec.batch import BatchRunner
from tensortrace.exec.explain import Explainer
from tensortrace.exec.flow import FlowTracer
from tensortrace.exec.trace import PassRecorder, trace_object
from tensortrace.gguf import GGUFFile
from tensortrace.gguf.export import export_model

HEADS, KV_HEADS, HEAD_DIM, DIM, VOCAB, INNER = 4, 2, 16, 48, 64, 96
IDS = [5, 17, 42, 8, 8, 30, 61, 2, 19, 44, 7, 23]


class Ids(CharTokenizer):
    def encode(self, text: str) -> list[int]:
        return IDS


def write(path, arch: str, *, layers: int = 4, window: int = 0, freqs: bool = False,
          stretch: float = 0.0, loud: float = 1.0, settings: dict | None = None,
          rotated: int = 0, factors: bool = False) -> None:
    # llama.cpp wants the heads of these to fill the stream exactly
    head = DIM // HEADS if arch in ("phi3", "qwen2") else HEAD_DIM
    rng = np.random.default_rng(3)

    def noise(*shape, size=0.3):
        return (rng.standard_normal(shape) * size).astype(np.float32)

    def near_one(n):
        return (1 + 0.3 * rng.standard_normal(n)).astype(np.float32)

    w = GGUFWriter(path, arch=arch)
    w.add_context_length(64)
    w.add_embedding_length(DIM)
    w.add_block_count(layers)
    w.add_feed_forward_length(INNER)
    w.add_head_count(HEADS)
    w.add_head_count_kv(KV_HEADS)
    if arch != "phi3":      # its files leave the size of a head to be worked out
        w.add_key_length(head)
        w.add_value_length(head)
    w.add_rope_dimension_count(rotated or head)
    w.add_rope_freq_base(500000.0)
    w.add_layer_norm_rms_eps(1e-6)
    w.add_vocab_size(VOCAB)
    w.add_tokenizer_model("no_vocab")
    if window:
        w.add_sliding_window(window)
    if stretch:
        w.add_string(f"{arch}.rope.scaling.type", "linear")
        w.add_float32(f"{arch}.rope.scaling.factor", stretch)
    for key, value in (settings or {}).items():
        (w.add_string if isinstance(value, str) else w.add_uint32 if isinstance(value, int)
         else w.add_float32)(f"{arch}.{key}", value)
    if factors:
        for name, most in (("short", 3), ("long", 20)):
            w.add_tensor(f"rope_factors_{name}.weight",
                         np.linspace(1, most, (rotated or head) // 2, dtype=np.float32))
    if arch == "gemma2":
        w.add_attn_logit_softcapping(5.0)
        w.add_final_logit_softcapping(3.0)
    w.add_tensor("token_embd.weight", noise(VOCAB, DIM))
    w.add_tensor("output_norm.weight", near_one(DIM))
    if arch in ("llama", "phi3", "mistral3"):
        w.add_tensor("output.weight", noise(VOCAB, DIM))
    if freqs:
        w.add_tensor("rope_freqs.weight", np.linspace(1, 8, HEAD_DIM // 2, dtype=np.float32))
    for i in range(layers):
        tensors = {
            "attn_norm": near_one(DIM), "ffn_norm": near_one(DIM),
            "attn_q": noise(HEADS * head, DIM, size=loud * 0.3),
            "attn_k": noise(KV_HEADS * head, DIM),
            "attn_v": noise(KV_HEADS * head, DIM),
            "attn_output": noise(DIM, HEADS * head),
            "ffn_gate": noise(INNER, DIM), "ffn_up": noise(INNER, DIM),
            "ffn_down": noise(DIM, INNER),
        }
        if arch in ("gemma2", "gemma3"):
            tensors |= {"post_attention_norm": near_one(DIM), "post_ffw_norm": near_one(DIM)}
        if arch == "gemma3":
            tensors |= {"attn_q_norm": near_one(HEAD_DIM), "attn_k_norm": near_one(HEAD_DIM)}
        if arch == "phi3":          # it keeps these on top of each other
            tensors["attn_qkv"] = np.concatenate([tensors.pop(f"attn_{x}") for x in "qkv"])
            tensors["ffn_up"] = np.concatenate([tensors.pop("ffn_gate"), tensors["ffn_up"]])
        for name, values in tensors.items():
            w.add_tensor(f"blk.{i}.{name}.weight", values)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def _llama_cpp_scores(path) -> np.ndarray:
    llama = pytest.importorskip("llama_cpp")
    llama.llama_backend_init()
    model = llama.llama_model_load_from_file(
        str(path).encode(), llama.llama_model_default_params())
    assert model
    params = llama.llama_context_default_params()
    params.n_ctx = 64
    context = llama.llama_init_from_model(model, params)
    out = []
    try:
        for token in IDS:
            batch = llama.llama_batch_get_one((llama.llama_token * 1)(token), 1)
            assert llama.llama_decode(context, batch) == 0
            out.append(np.ctypeslib.as_array(
                llama.llama_get_logits(context), (VOCAB,)).copy())
    finally:
        llama.llama_free(context)
        llama.llama_model_free(model)
    return np.array(out)


YARN = {"rope.scaling.type": "yarn", "rope.scaling.factor": 16.0,
        "rope.scaling.original_context_length": 4, "rope.scaling.yarn_beta_fast": 0.5,
        "rope.scaling.yarn_beta_slow": 0.01}
#: Without limits of its own, which older versions of llama.cpp read only for Ministral 3.
USUAL_YARN = {"rope.scaling.type": "yarn", "rope.scaling.factor": 16.0,
              "rope.scaling.original_context_length": 2000}
CASES = {
    "gemma": dict(arch="gemma"),
    "gemma2, with a window and score limits": dict(arch="gemma2", window=5, loud=6.0),
    "gemma2, as deep as the 27B model": dict(arch="gemma2", layers=46, window=5),
    "gemma3, with a window": dict(arch="gemma3", layers=7, window=5),
    "gemma3, stretched as in the 4B model": dict(arch="gemma3", layers=7, window=5, stretch=8.0),
    "gemma3, without a window": dict(arch="gemma3"),
    "llama": dict(arch="llama"),
    "llama 3.1, with its own rotation": dict(arch="llama", freqs=True),
    "llama, stretched": dict(arch="llama", stretch=4.0),
    "llama, stretched by YaRN": dict(arch="llama", settings=USUAL_YARN),
    "qwen2, stretched by YaRN": dict(arch="qwen2", settings=USUAL_YARN),
    "llama, not stretched after all": dict(arch="llama", settings={
        "rope.scaling.type": "none", "rope.scaling.factor": 4.0}),
    "phi3": dict(arch="phi3"),
    "phi3, with factors for part of a head": dict(
        arch="phi3", rotated=8, factors=True, settings={
            "rope.scaling.attn_factor": 1.19, "rope.scaling.type": "longrope",
            "rope.scaling.original_context_length": 256}),
    "phi3, with a window that is not used": dict(arch="phi3", window=5),
    "mistral3": dict(arch="mistral3"),
    "mistral3, as published": dict(arch="mistral3", settings=YARN | {
        "rope.scaling.yarn_log_multiplier": 1.0, "attention.temperature_scale": 0.3}),
    "mistral3, with another length": dict(arch="mistral3", settings=YARN | {
        "rope.scaling.yarn_log_multiplier": 0.5}),
}


@pytest.mark.parametrize("case", CASES)
def test_matches_llama_cpp(case, tmp_path) -> None:
    path = tmp_path / "tiny.gguf"
    write(path, **CASES[case])
    theirs = _llama_cpp_scores(path)
    with GGUFFile(path) as gguf:
        ours = np.array([ev.values for ev in ExecutionStepper(gguf, Ids(VOCAB)).run("x")
                         if ev.point.op == OpType.LOGITS])
        runner = BatchRunner(gguf, Ids(VOCAB))
        streams = []
        runner.begin([IDS], on_pass=lambda layer, attention, x: streams.append(x))
        together = runner.next_scores(streams[-1])
    # breaking any one of these rules is off by 0.08 or more
    np.testing.assert_allclose(ours, theirs, atol=0.02 * np.abs(theirs).max())
    np.testing.assert_allclose(together, ours, atol=1e-3 * np.abs(theirs).max())


def test_other_gemmas_are_refused(tmp_path) -> None:
    write(tmp_path / "tiny.gguf", "gemma4")
    with GGUFFile(tmp_path / "tiny.gguf") as gguf:
        with pytest.raises(ValueError, match="gemma4.*not supported yet"):
            ExecutionStepper(gguf, Ids(VOCAB))


def test_matrices_kept_in_one_are_shown_and_saved(tmp_path) -> None:
    """Phi's files hold three matrices in one, and the copy does so again."""
    write(tmp_path / "tiny.gguf", "phi3")
    target = "blk.1.attn_k.weight"
    with GGUFFile(tmp_path / "tiny.gguf") as gguf:
        assert gguf.stacked["blk.1.attn_qkv.weight"] == tuple(
            f"blk.1.attn_{x}.weight" for x in "qkv")
        assert gguf.stacked["blk.1.ffn_up.weight"] == ("blk.1.ffn_gate.weight",
                                                       "blk.1.ffn_up.weight")
        plain = ExecutionStepper(gguf, Ids(VOCAB))
        assert not plain.model.unrecognized

        def read(name):
            return plain.read(name) * (0.25 if name in (target, "blk.2.ffn_gate.weight") else 1)
        export_model(gguf, tmp_path / "copy.gguf", read, [target, "blk.2.ffn_gate.weight"], "x")
    theirs = _llama_cpp_scores(tmp_path / "copy.gguf")
    with GGUFFile(tmp_path / "copy.gguf") as gguf:
        ours = np.array([ev.values for ev in ExecutionStepper(gguf, Ids(VOCAB)).run("x")
                         if ev.point.op == OpType.LOGITS])
    np.testing.assert_allclose(ours, theirs, atol=0.02 * np.abs(theirs).max())


def test_phi_keeps_to_the_length_that_its_factors_are_for(tmp_path) -> None:
    write(tmp_path / "tiny.gguf", "phi3", factors=True, settings={
        "rope.scaling.type": "longrope", "rope.scaling.original_context_length": 8})
    with GGUFFile(tmp_path / "tiny.gguf") as gguf:
        stepper = ExecutionStepper(gguf, Ids(VOCAB))
        assert stepper.model.context_length == 8
        with pytest.raises(ValueError, match="8 tokens that fit"):
            list(stepper.run("x"))
        with pytest.raises(ValueError, match="8 tokens"):
            BatchRunner(gguf, Ids(VOCAB)).begin([IDS])


def test_an_unknown_way_to_stretch_is_refused(tmp_path) -> None:
    write(tmp_path / "tiny.gguf", "llama", settings={"rope.scaling.type": "dynamic"})
    with GGUFFile(tmp_path / "tiny.gguf") as gguf:
        with pytest.raises(ValueError, match="stretches positions"):
            ExecutionStepper(gguf, Ids(VOCAB))


# ------------------------------------------- what the extra norms must not break


@pytest.fixture(params=["gemma2", "gemma3", "llama", "phi3", "mistral3"])
def stepper(request, tmp_path):
    write(tmp_path / "tiny.gguf", request.param, layers=3, window=5,
          settings=YARN | {"attention.temperature_scale": 0.3}
          if request.param == "mistral3" else None)
    with GGUFFile(tmp_path / "tiny.gguf") as gguf:
        yield ExecutionStepper(gguf, Ids(VOCAB))


def test_an_explanation_adds_up(stepper) -> None:
    recording = Recording.of_run(stepper, "x")
    last = len(IDS) - 1
    found = Explainer(stepper).explain(recording, last, parts=10_000)
    assert abs(found.other) < 1e-3 * max(abs(p.amount) for p in found.parts)
    assert found.chain


def test_what_feeds_a_channel_adds_up_to_it(stepper) -> None:
    record = PassRecorder(stepper.model)
    for ev in stepper.run("x"):
        record.on_event(ev)
    trace = trace_object(stepper, record, "residual", 1, 7, k=INNER, floor=0.0)
    run = record.layers[1]
    np.testing.assert_allclose(sum(link.amount for link in trace.inputs), run.after[7],
                               rtol=1e-3, atol=1e-3)
    # and what one neuron writes is the same amount seen from the other side
    link = next(link for link in trace.inputs if link.kind == "ffn")
    out = trace_object(stepper, record, "ffn", 1, link.index, k=DIM, floor=0.0).outputs
    assert next(o.amount for o in out if o.index == 7) == pytest.approx(link.amount, rel=1e-3)


def test_flow_lines_show_what_reaches_the_stream(stepper) -> None:
    tracer, record = FlowTracer(stepper, outputs=DIM, inputs=INNER), PassRecorder(stepper.model)
    added = None
    for ev in stepper.run("x"):
        record.on_event(ev)
        for edges in tracer.trace(ev).flow:
            if edges.stage == "ffn_out" and ev.point.layer == 1:
                added = np.bincount(edges.dst, edges.weight, minlength=DIM)
    run = record.layers[1]
    np.testing.assert_allclose(added, run.after - run.mid, atol=2e-3)


def test_the_writers_of_a_difference_add_up(stepper) -> None:
    class Spelled(Ids):
        def encode(self, text):
            return [ord(c) % VOCAB for c in text]

    gguf, model = stepper.gguf, stepper.model
    found = study(gguf, Spelled(VOCAB), ["abcd", "bcde"], ["wxyz", "vwxy"])
    writers = find_writers(found, stepper.read, model, 2, count=10_000)
    direction = found.directions[2]
    ids = [[ord(t[-1]) % VOCAB for t in side] for side in (["abcd", "bcde"], ["wxyz", "vwxy"])]
    words = [np.mean([stepper.embed(i) @ direction for i in side]) for side in ids]
    gap = float(direction @ found.gap(2))
    assert sum(w.share for w in writers) + (words[1] - words[0]) / gap == pytest.approx(1, abs=1e-3)


def test_a_removed_direction_is_not_written(stepper) -> None:
    gguf, model = stepper.gguf, stepper.model
    direction = np.random.default_rng(1).standard_normal(DIM).astype(np.float32)
    direction /= np.linalg.norm(direction)
    table = PatchTable()
    table.add_surgery(remove_direction(
        lambda name, optional=False: None if name not in gguf.tensor_infos else stepper.read(name),
        model, direction, range(model.n_layers)))
    edited = ExecutionStepper(gguf, Ids(VOCAB), patch_table=table)
    before, after = [], []
    for run, out in ((stepper, before), (edited, after)):
        record = PassRecorder(model)
        for ev in run.run("x"):
            record.on_event(ev)
        out += [float(direction @ (p.after - p.before)) for p in record.layers.values()]
    assert np.abs(after).max() < 1e-4 * np.abs(before).max()


def test_lit_up_words_add_up(stepper) -> None:
    """What a word's neurons and heads write, against the rest of its vector."""
    class Words(Ids):
        def encode(self, text):
            return [ord(c) % VOCAB for c in text[-6:]]

    found = word_activity(stepper.gguf, Words(VOCAB), "zebra")
    streams = []
    BatchRunner(stepper.gguf, Words(VOCAB)).begin(
        [Words(VOCAB).encode(" zebra")], lambda layer, n, h, stream: streams.append(stream[0]))
    gaps = np.stack(streams) - found.usual.streams
    for layer in (1, 2):        # what they add is how far the vector moved in that layer
        moved = found.vectors[layer] @ (gaps[layer] - gaps[layer - 1])
        shares = found.neurons[layer].sum() + found.heads[layer].sum()
        assert shares == pytest.approx(moved / np.linalg.norm(gaps[layer]), abs=1e-2)


def test_activity_can_be_copied(stepper) -> None:
    class Two(Ids):
        def encode(self, text):
            return [5, 17, ord(text), 8]

    runner = BatchRunner(stepper.gguf, Two(VOCAB))
    one, two = runner.begin([Two(VOCAB).encode(t) for t in "01"])
    found = patch_activity(stepper.gguf, Two(VOCAB), "0", "1",
                           int(np.argmax(one - two)), int(np.argmin(one - two)))
    # copying the whole last stream gives the whole answer
    assert found.stream[-1, -1] == pytest.approx(1, abs=1e-3)
