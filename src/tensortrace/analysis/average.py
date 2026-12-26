"""One set of weights from two models of the same design.

Fine-tunes of one model keep its layout: channel 35 or neuron 1330 is still the
same part in both, so their weights can be averaged. With their common ancestor
(the *base*), what one of them learned can be added to the other instead.
Models that were trained apart may have the same shape, but their parts do not
correspond, and an average of them is noise.

Some files spread their scales differently without changing what the model
does: a norm's weight can be larger where the matrices that read it are smaller,
and a neuron's input larger where its output is smaller (AWQ does both before
rounding). Every other model is brought to the first one's scales before its
weights are used.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING

import numpy as np

from tensortrace.exec import ModelDesc
from tensortrace.gguf.tensors import normalize_index

if TYPE_CHECKING:
    from tensortrace.gguf import GGUFFile

_TOKENS, _OUTPUT = "token_embd.weight", "output.weight"
_LAYOUT = ("architecture", "n_layers", "n_heads", "n_kv_heads", "head_dim", "hidden_dim",
           "intermediate_dim", "rope_theta", "norm_eps", "ffn_gated", "activation",
           "rope_style", "rope_stretch", "rope_dim", "rope_size", "yarn", "sharpen", "embed_scale", "attn_scale", "attn_cap", "final_cap",
           "residual_scale", "logit_scale", "window", "windowed", "window_rope")
_DIFFERENT_TOKENS = 0.01        # of the vocabulary may differ; those rows stay the first's
#: Below this likeness two models are not relatives.
UNRELATED = 0.2


class _Source:
    """A model's weights in the scales of ``first``."""

    def __init__(self, gguf: "GGUFFile", first: "GGUFFile", model: ModelDesc) -> None:
        self.gguf, self.first = gguf, first
        self.before: dict[str, str] = {}      # matrix -> the norm it reads
        self.neurons: dict[str, tuple[str, int]] = {}           # tensor -> (up matrix, axis)
        for roles in model.layers:
            for norm, readers in ((roles.attn_norm, (roles.attn_q, roles.attn_k, roles.attn_v)),
                                  (roles.ffn_norm, (roles.ffn_gate, roles.ffn_up))):
                for name in readers:
                    if norm and name:
                        self.before[name] = norm
            if model.ffn_gated and roles.ffn_up and roles.ffn_down:
                self.neurons[roles.ffn_up] = (roles.ffn_up, 0)
                self.neurons[roles.ffn_down] = (roles.ffn_up, 1)
                bias = roles.ffn_up.replace(".weight", ".bias")
                if bias in first.tensor_infos:
                    self.neurons[bias] = (roles.ffn_up, 0)
        self.norms = set(self.before.values())
        self._scales: dict[str, np.ndarray] = {}

    def _norm_scale(self, norm: str) -> np.ndarray:
        """What this model's norm is multiplied by to become the first's."""
        if norm not in self._scales:
            mine, wanted = (g.tensor(norm).dequantize() for g in (self.gguf, self.first))
            usable = np.minimum(abs(mine), abs(wanted)) > 1e-6
            self._scales[norm] = np.where(usable, wanted / np.where(usable, mine, 1), 1)
        return self._scales[norm]

    def _neuron_scale(self, up: str) -> np.ndarray:
        if up not in self._scales:
            wanted = np.linalg.norm(self.first.tensor(up).dequantize(), axis=1)
            mine = np.linalg.norm(self.gguf.tensor(up).dequantize()
                                  / self._norm_scale(self.before[up]), axis=1)
            usable = np.minimum(mine, wanted) > 1e-6
            self._scales[up] = np.where(usable, wanted / np.where(usable, mine, 1), 1)
        return self._scales[up]

    def read(self, name: str, at: tuple[slice, ...]) -> np.ndarray:
        stored = name if name in self.gguf.tensor_infos else _TOKENS    # a tied output
        rows = self.gguf.tensor_infos[stored].shape[0]
        if name in (_TOKENS, _OUTPUT) and at[0].stop > rows:        # it has fewer tokens
            some = self.gguf.tensor(stored).dequantize((slice(0, rows),) + at[1:])[at[0]]
            asked = len(range(*at[0].indices(at[0].stop)))
            return np.pad(some, ((0, asked - len(some)), (0, 0)))
        values = self.gguf.tensor(stored).dequantize(at)
        if name in self.norms:
            values = values * self._norm_scale(name)[at]
        if name in self.before:
            values = values / self._norm_scale(self.before[name])[at[1]]
        if name in self.neurons:
            up, axis = self.neurons[name]
            scale = self._neuron_scale(up)[at[axis]]
            if axis:
                values = values / scale
            else:
                values = values * (scale[:, None] if values.ndim == 2 else scale)
        return values.astype(np.float32, copy=False)


class Average:
    """The child, readable like an open model file.

    Without ``base`` it is ``share`` of the way from ``first`` to ``second``;
    with it, ``first`` plus ``share`` of what ``second`` learned since ``base``.
    Tokens, settings and storage formats are the first's.
    """

    def __init__(self, first: "GGUFFile", second: "GGUFFile", share: float = 0.5,
                 base: "GGUFFile | None" = None) -> None:
        self.first, self.share = first, float(share)
        others = [second] if base is None else [second, base]
        model = ModelDesc.from_gguf(first)
        if any(roles.is_linear or roles.gated for roles in model.layers):
            raise ValueError(f"{first.path.name} has linear attention layers; "
                             "such models cannot be averaged yet")
        if model.is_moe:
            raise ValueError(f"{first.path.name} is a mixture-of-experts model; "
                             "those cannot be merged yet")
        rows = first.tensor_infos[_TOKENS].shape[0]
        self._alike = np.ones(rows, bool)
        for other in others:
            _check_design(first, other, model)
            self._alike &= _same_tokens(first, other, rows)
        self.kept_tokens = int((~self._alike).sum())
        self._others = [_Source(g, first, model) for g in others]
        self.path, self.name = first.path, first.name
        self.metadata, self.architecture = first.metadata, first.architecture
        self.tensor_infos = first.tensor_infos

    def tensor_names(self) -> list[str]:
        return list(self.tensor_infos)

    def get(self, key: str, default=None):
        return self.metadata.get(key, default)

    def tensor(self, name: str):
        return SimpleNamespace(name=name, info=self.tensor_infos[name],
                               dequantize=lambda index=None: self.read(name, index))

    def read(self, name: str, index=None) -> np.ndarray:
        at, shape, _ = normalize_index(index, self.tensor_infos[name].shape)
        mine = self.first.tensor(name).dequantize(index)
        if name.startswith("rope_"):
            return mine
        there = self._others[0].read(name, at)
        start = mine.reshape(there.shape) if len(self._others) == 1 \
            else self._others[1].read(name, at)
        change = np.subtract(there, start, dtype=np.float32)
        del there, start                # the word table is large, so few copies of it
        change *= self.share
        if name in (_TOKENS, _OUTPUT) and self.kept_tokens:
            change *= self._alike[at[0]][:, None]
        change = change.reshape(shape)
        change += mine
        return change

    def changed(self) -> list[str]:
        return [n for n in self.tensor_infos if not n.startswith("rope_")] if self.share else []

    def likeness(self) -> list[float]:
        """How alike the matrices of each other model and the first are: the
        median cosine over a few layers (1: the same, 0: strangers)."""
        model = ModelDesc.from_gguf(self.first)
        layers = sorted({0, model.n_layers // 3, 2 * model.n_layers // 3, model.n_layers - 1})
        names = [n for i in layers for r in [model.layers[i]]
                 for n in (r.attn_q, r.attn_v, r.attn_o, r.ffn_up, r.ffn_down)]
        out = []
        for other in self._others:
            found = []
            for name in names:
                at = normalize_index(None, self.tensor_infos[name].shape)[0]
                a, b = self.first.tensor(name).dequantize().ravel(), other.read(name, at).ravel()
                found.append(float(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-12)))
            out.append(float(np.median(found)))
        return out


def _check_design(first: "GGUFFile", other: "GGUFFile", model: ModelDesc) -> None:
    theirs = ModelDesc.from_gguf(other)
    for name in _LAYOUT:
        a, b = getattr(model, name), getattr(theirs, name)
        same = np.isclose(a, b, rtol=1e-5) if isinstance(a, float) else a == b
        if not same:
            raise ValueError(
                f"{first.path.name} and {other.path.name} differ in design ({name}: {a} and {b}); their "
                "weights cannot be averaged. merge new can combine models of different design")
    shapes = [{n: i.shape[1:] if n in (_TOKENS, _OUTPUT) else i.shape
               for n, i in g.tensor_infos.items()} for g in (first, other)]
    missing = set(shapes[0]) ^ set(shapes[1])
    if missing == {_OUTPUT}:            # one of them uses its embedding for the output too
        has = other if _OUTPUT in other.tensor_infos else first
        if has is other and not _tied(other):
            raise ValueError(f"{other.path.name} has an output matrix of its own and {first.path.name} "
                             "does not; name them the other way round")
        missing = set()
        shapes[0].pop(_OUTPUT, None)
    wrong = sorted(missing) or [n for n, s in shapes[0].items() if shapes[1][n] != s]
    if wrong:
        raise ValueError(f"{first.path.name} and {other.path.name} differ in design ({wrong[0]}); "
                         "their weights cannot be averaged")


def _tied(gguf: "GGUFFile") -> bool:
    """Whether the output matrix just repeats the embedding (judged by some rows)."""
    some = slice(0, 256)
    a, b = (gguf.tensor(n).dequantize((some,)) for n in (_TOKENS, _OUTPUT))
    return a.shape == b.shape and bool(np.linalg.norm(a - b) < 0.05 * np.linalg.norm(a))


def _same_tokens(first: "GGUFFile", other: "GGUFFile", rows: int) -> np.ndarray:
    """Which rows of the vocabulary mean the same in both."""
    mine, theirs = (list(g.metadata.get("tokenizer.ggml.tokens") or [])[:rows]
                    for g in (first, other))
    alike = np.arange(rows) < other.tensor_infos[_TOKENS].shape[0]
    both = min(len(mine), len(theirs))
    alike[:both] &= np.fromiter((a == b for a, b in zip(mine, theirs)), bool, both)
    if np.mean(~alike) > _DIFFERENT_TOKENS:
        raise ValueError(f"{first.path.name} and {other.path.name} use different tokens "
                         f"({np.mean(~alike):.0%} of them); their weights cannot be averaged. "
                         "merge new can combine such models")
    return alike
