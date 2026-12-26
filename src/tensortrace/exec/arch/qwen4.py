"""Qwen 4: parallel streams, a table of token sequences, and a filter."""

from __future__ import annotations

import numpy as np

from ..roles import LAYER_GLOBAL, Role
from ..streams import Filter, Mixer, NGram
from . import qwen35
from .draft import Draft


def rules(draft: Draft) -> dict:
    """Qwen 4: Qwen3.5's layers between parallel streams (:mod:`.streams`)."""
    gguf, arch, layers = draft.gguf, draft.arch, draft.layers
    roles, unrecognized = draft.roles, draft.unrecognized
    found = qwen35.rules(draft)
    infos, faults = gguf.tensor_infos, found["faults"]

    def claim(name: str, role: Role, layer: int) -> str | None:
        if name not in infos:
            return None
        roles[name] = (role, layer)
        if name in unrecognized:
            unrecognized.remove(name)
        return name

    def mixer(stem: str, layer: int) -> Mixer | None:
        parts = [claim(f"{stem}_{part}.weight", Role.STREAMS, layer)
                 for part in ("norm", "down", "up", "inject")]
        return Mixer(*parts) if None not in parts[:3] else None

    def number(key: str) -> int:
        return int(gguf.get(f"{arch}.{key}", 0) or 0)

    ratios = gguf.get(f"{arch}.attention.compress_ratios", 0)
    if np.ndim(ratios) and len(ratios) < len(layers):
        faults.append("its attention filter is not described for every layer")
        ratios = 0
    blocks = set()
    for lr in layers:
        i = lr.index
        lr.sigmoid_gate = True
        lr.attn_mix, lr.ffn_mix = (mixer(f"blk.{i}.hc_{part}", i) for part in ("attn", "ffn"))
        # The norms inside the mixers stand for the layer's own, in names and events.
        lr.attn_norm = lr.attn_mix and lr.attn_mix.norm
        lr.ffn_norm = lr.ffn_mix and lr.ffn_mix.norm
        ratio = int(ratios[i] if np.ndim(ratios) else ratios or 0)
        if ratio and not lr.is_linear:
            blocks.add(ratio)
            for part in ("q", "k"):
                setattr(lr, f"pick_{part}",
                        claim(f"blk.{i}.indexer.{part}_proj.weight", Role.PICK, i))
                setattr(lr, f"pick_{part}_norm",
                        claim(f"blk.{i}.indexer.{part}_norm.weight", Role.PICK, i))
            if None in (lr.pick_q, lr.pick_k, lr.pick_q_norm, lr.pick_k_norm):
                faults.append(f"tensors of layer {i}'s attention filter are missing")
    out = mixer("output_hc", LAYER_GLOBAL)
    found |= {"streams": number("hyper_connection.count"), "out_mix": out,
              "output_norm": out and out.norm}
    if blocks:
        block, most = max(blocks), number("attention.indexer.top_k")
        picks = Filter(number("attention.indexer.head_count"),
                       number("attention.indexer.key_length"), block, most // block)
        # the same limits as in llama.cpp
        if len(blocks) > 1 or block < 2 or most % block or min(
                picks.heads, picks.size, picks.most) < 1:
            faults.append("the settings of its attention filter are not valid")
        else:
            found["picks"] = picks
    where = gguf.get(f"{arch}.ple.layers")
    if where is not None and np.size(where):
        i = int(np.ravel(where)[0])
        if np.size(where) > 1 or not 0 <= i < len(layers) or not layers[i].is_linear:
            faults.append("its table of token sequences belongs to one layer with linear "
                          f"attention, not to {np.ravel(where).tolist()}")
            return found
        names = [claim(f"blk.{i}.ple_{part}.weight", Role.STREAMS, i) for part in
                 ("key", "value", "norm_key", "norm_query", "norm_conv", "conv1d")]
        table = claim("per_layer_token_embd.weight", Role.STREAMS, LAYER_GLOBAL)

        def numbers(key: str) -> tuple[int, ...]:
            return tuple(int(x) for x in np.ravel(gguf.get(f"{arch}.ple.{key}", ())))
        if table and None not in names:
            longest, each = number("ple.ngram_size"), number("ple.heads_per_ngram")
            hashes = (longest - 1) * each
            starts, sizes = numbers("head_offsets")[:hashes], numbers("head_vocab_sizes")[:hashes]
            if (hashes < 1 or number("ple.conv_kernel") < 1 or len(starts) < hashes
                    or len(sizes) < hashes or len(numbers("layer_multipliers")) < longest
                    or min(sizes) < 1 or max(map(sum, zip(starts, sizes))) > infos[table].shape[0]):
                faults.append("the settings of its table of token sequences are not valid")
                return found
            found["ngram"] = NGram(
                i, table, infos[table].shape[1], longest, each, number("ple.eos_token_id"),
                numbers("layer_multipliers"), starts, sizes, number("ple.conv_kernel"), *names,
                claim("per_layer_token_embd.scale", Role.STREAMS, LAYER_GLOBAL))
    return found
