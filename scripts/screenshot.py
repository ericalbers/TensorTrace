"""Render docs/screenshot.png from a real model, without a window.

    python scripts/screenshot.py models/Qwen3-0.6B-Q4_K_M.gguf [out.png]
    python scripts/screenshot.py models/Qwen3-0.6B-Q4_K_M.gguf docs/overview/scene.png bare

``bare`` leaves out the overlay, for docs/overview/index.html.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from tensortrace.exec import ExecutionStepper, FlowTracer, LlamaCppTokenizer, OpType
from tensortrace.gguf import GGUFFile
from tensortrace.scene import SceneGraph, SceneRenderer

PROMPT = "The capital of France is"


def main(model: str, out: str = "docs/screenshot.png", style: str = "") -> None:
    hud = style != "bare"
    with GGUFFile(model) as gguf:
        stepper = ExecutionStepper(gguf, LlamaCppTokenizer(model))
        graph = SceneGraph(stepper.model)
        renderer = SceneRenderer(graph, off_screen=True, window_size=(1500, 640))
        if hud:
            renderer.enable_hud(gguf)
        tracer = FlowTracer(stepper)
        last = len(stepper.tokenizer.encode(PROMPT)) - 1
        stop = (last, stepper.model.n_layers * 3 // 4, OpType.FFN_DOWN)
        for ev in stepper.run(PROMPT):
            tracer.trace(ev)
            graph.on_event(ev)
            if hud:
                renderer.hud.on_event(ev)
            if (ev.point.token_pos, ev.point.layer, ev.point.op) == stop:
                break
        renderer.view("layer")
        renderer.update()
        renderer.screenshot(Path(out))
        image = np.asarray(renderer.plotter.screenshot(return_img=True))
        renderer.close()
    if (image.max(axis=-1) > 60).mean() < 0.01:
        raise SystemExit("the picture is almost empty: rendering is broken")
    print(f"wrote {out}")


if __name__ == "__main__":
    main(*sys.argv[1:])
