"""Reading a hidden state as words: the prediction if the model stopped there.

The model's own final normalization and output weights are applied to the
stream leaving any layer (the "logit lens"). After the last layer this is
exactly the model's prediction; earlier it is what the unfinished state
already points to, which need not mean anything.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .ops import soft_cap
from .streams import mix

if TYPE_CHECKING:
    from .stepper import ExecutionStepper


def read_as_words(stepper: "ExecutionStepper", streams: np.ndarray, count: int = 3,
                  chunk: int = 8192) -> tuple[np.ndarray, np.ndarray]:
    """The likeliest ``count`` tokens for each row of ``streams``.

    Returns ids and probabilities, each ``(rows, count)``, likeliest first.
    One pass over the output weights serves all rows. For a model with parallel
    streams, a row holds all of them: ``(rows, streams, channels)``.
    """
    model = stepper.model
    streams = np.asarray(streams, dtype=np.float32)
    if streams.ndim == 3:
        states = np.concatenate([
            mix(stepper.read, stepper.project, model.out_mix, streams[i:i + 256],
                model.norm_eps)[0] for i in range(0, len(streams), 256)]).T
    else:
        model.needs_one_stream("reading the average stream as words")
        size = np.sqrt(np.mean(streams * streams, axis=1, keepdims=True) + model.norm_eps)
        states = (streams / size * stepper.read(model.output_norm)).T     # (dim, rows)

    name = model.output or model.token_embd
    vocab = stepper.gguf.tensor_infos[name].shape[0]
    count = min(count, vocab)
    rows = np.arange(states.shape[1])
    ids = np.zeros((0, len(rows)), dtype=np.int64)
    best = np.zeros((0, len(rows)), dtype=np.float32)
    peak = np.full(len(rows), -np.inf)
    total = np.zeros(len(rows))          # sum of exp(score - peak)
    for start in range(0, vocab, chunk):
        stop = min(start + chunk, vocab)
        scores = soft_cap(stepper.read(name, (slice(start, stop),)) @ states
                          * np.float32(model.logit_scale), model.final_cap)
        top = scores.max(axis=0).astype(np.float64)
        new_peak = np.maximum(peak, top)
        total = (total * np.exp(peak - new_peak)
                 + np.exp(scores - new_peak.astype(np.float32)).sum(axis=0, dtype=np.float64))
        peak = new_peak
        keep = min(count, stop - start)
        part = np.argpartition(-scores, keep - 1, axis=0)[:keep]
        ids = np.vstack([ids, part + start])
        best = np.vstack([best, scores[part, rows]])
        order = np.argsort(-best, axis=0, kind="stable")[:count]
        ids, best = ids[order, rows], best[order, rows]
    return ids.T, (np.exp(best - peak) / total).T
