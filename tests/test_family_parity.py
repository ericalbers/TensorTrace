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

HEADS, KV_HEADS, HEAD_DIM, DIM, VOCAB, INNER = 4, 2, 16, 48, 64, 96
IDS = [5, 17, 42, 8, 8, 30, 61, 2, 19, 44, 7, 23]


class Ids(CharTokenizer):
    def encode(self, text: str) -> list[int]:
        return IDS


def write(path, arch: str, *, layers: int = 4, window: int = 0, freqs: bool = False,
          stretch: float = 0.0, loud: float = 1.0) -> None:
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
    w.add_key_length(HEAD_DIM)
    w.add_value_length(HEAD_DIM)
    w.add_rope_dimension_count(HEAD_DIM)
    w.add_rope_freq_base(500000.0)
    w.add_layer_norm_rms_eps(1e-6)
    w.add_vocab_size(VOCAB)
    w.add_tokenizer_model("no_vocab")
    if window:
        w.add_sliding_window(window)
    if stretch:
        w.add_string(f"{arch}.rope.scaling.type", "linear")
        w.add_float32(f"{arch}.rope.scaling.factor", stretch)
    if arch == "gemma2":
        w.add_attn_logit_softcapping(5.0)
        w.add_final_logit_softcapping(3.0)
    w.add_tensor("token_embd.weight", noise(VOCAB, DIM))
    w.add_tensor("output_norm.weight", near_one(DIM))
    if arch == "llama":
        w.add_tensor("output.weight", noise(VOCAB, DIM))
    if freqs:
        w.add_tensor("rope_freqs.weight", np.linspace(1, 8, HEAD_DIM // 2, dtype=np.float32))
    for i in range(layers):
        tensors = {
            "attn_norm": near_one(DIM), "ffn_norm": near_one(DIM),
            "attn_q": noise(HEADS * HEAD_DIM, DIM, size=loud * 0.3),
            "attn_k": noise(KV_HEADS * HEAD_DIM, DIM),
            "attn_v": noise(KV_HEADS * HEAD_DIM, DIM),
            "attn_output": noise(DIM, HEADS * HEAD_DIM),
            "ffn_gate": noise(INNER, DIM), "ffn_up": noise(INNER, DIM),
            "ffn_down": noise(DIM, INNER),
        }
        if arch in ("gemma2", "gemma3"):
            tensors |= {"post_attention_norm": near_one(DIM), "post_ffw_norm": near_one(DIM)}
        if arch == "gemma3":
            tensors |= {"attn_q_norm": near_one(HEAD_DIM), "attn_k_norm": near_one(HEAD_DIM)}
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


# ------------------------------------------- what the extra norms must not break


@pytest.fixture(params=["gemma2", "gemma3", "llama"])
def stepper(request, tmp_path):
    write(tmp_path / "tiny.gguf", request.param, layers=3, window=5)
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
