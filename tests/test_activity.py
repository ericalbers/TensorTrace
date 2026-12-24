"""What makes up a word's vector, and its colors in the scene."""

from __future__ import annotations

import numpy as np
import pytest

from tensortrace.analysis import word_activity, word_vectors
from tensortrace.edits import PatchTable, scale_parts
from tensortrace.exec import CharTokenizer
from tensortrace.gguf import GGUFFile
from tensortrace.scene import RowKind, SceneGraph
from tensortrace.exec import ModelDesc


def test_shares_add_up_to_what_each_layer_writes(llama_model_path) -> None:
    with GGUFFile(llama_model_path) as gguf:
        tokenizer = CharTokenizer(64)
        found = word_activity(gguf, tokenizer, "ab")
        vectors = word_vectors(gguf, tokenizer, ["ab"])      # as the Latent space tab
        for layer in range(len(found.vectors)):
            np.testing.assert_allclose(found.vectors[layer], vectors.at(layer + 1)[0], atol=2e-3)

        # a layer's shares are what it adds, seen along the vector that leaves it
        states = {}
        from tensortrace.analysis.activity import _run
        from tensortrace.exec import BatchRunner
        _, _, streams = _run(BatchRunner(gguf, tokenizer), ["ab"])
        gap = streams[0] - found.usual.streams
        for layer in range(1, len(gap)):
            added = found.vectors[layer] @ (gap[layer] - gap[layer - 1])
            states[layer] = added / np.linalg.norm(gap[layer])
            assert found.neurons[layer].sum() + found.heads[layer].sum() == pytest.approx(
                states[layer], abs=1e-4)
        assert states

        again = word_activity(gguf, tokenizer, "ab", usual=found.usual)
        np.testing.assert_allclose(again.neurons, found.neurons, atol=1e-5)
        listed = found.strongest(count=5, per_layer=2)
        assert [s.share for s in listed] == sorted((s.share for s in listed), reverse=True)
        assert all(s.share > 0 for s in listed)
        assert "dog" not in word_activity(gguf, tokenizer, "Dog", usual=found.usual).alike(0, 0, 999)


def test_edited_weights_are_used(llama_model_path) -> None:
    with GGUFFile(llama_model_path) as gguf:
        tokenizer = CharTokenizer(64)
        table = PatchTable()
        table.add_surgery(scale_parts(ModelDesc.from_gguf(gguf), [("ffn", 0, 3)], 0.0))
        assert word_activity(gguf, tokenizer, "ab").neurons[0, 3] != 0
        assert word_activity(gguf, tokenizer, "ab", table).neurons[0, 3] == 0


def test_moe_models_are_refused(llama_moe_model_path) -> None:
    with GGUFFile(llama_moe_model_path) as gguf, pytest.raises(ValueError, match="mixture"):
        word_activity(gguf, CharTokenizer(64), "ab")


def test_scene_shows_the_strongest_without_a_run(llama_model_path) -> None:
    with GGUFFile(llama_model_path) as gguf:
        graph = SceneGraph(ModelDesc.from_gguf(gguf), max_per_row=4)     # rows are cut short
        found = word_activity(gguf, CharTokenizer(64), "ab")
        before = graph.glyph_colors(graph.rows[(RowKind.FFN, 0)]).copy()
        graph.set_word(found.colors())
        for layer in range(len(found.neurons)):
            row = graph.rows[(RowKind.FFN, layer)]
            best = int(np.argmax(found.neurons[layer]))
            sphere = graph.sphere_of(row, best)
            assert row.source_indices[sphere] == best
            assert graph.shown_radii(row)[sphere] == graph.shown_radii(row).max()
        assert graph.word_shown and graph.showing_changes
        assert graph.rows[(RowKind.RESIDUAL, 0)].source_indices[
            graph.sphere_of(graph.rows[(RowKind.RESIDUAL, 0)],
                            int(np.argmax(found.vectors[0] ** 2)))] == np.argmax(found.vectors[0] ** 2)
        graph.clear_diff()
        assert not graph.word_shown
        np.testing.assert_array_equal(graph.glyph_colors(graph.rows[(RowKind.FFN, 0)]), before)


def test_quiet_and_unfocused_spheres_stay_visible(llama_model_path) -> None:
    with GGUFFile(llama_model_path) as gguf:
        graph = SceneGraph(ModelDesc.from_gguf(gguf))
        graph.set_word(word_activity(gguf, CharTokenizer(64), "ab").colors())
        for kind in (RowKind.FFN, RowKind.HEAD, RowKind.RESIDUAL):
            row = graph.rows[(kind, 0)]
            shown = graph.glyph_colors(row)[:, :3].max(axis=1)
            assert shown.min() >= 70 and shown.max() >= 250
            graph.focus_lit = {(kind, 0): {0}}      # as when flying to sphere 0
            around = graph.glyph_colors(row)[:, :3].max(axis=1)
            assert around.min() >= 50
            graph.focus_lit = {}
