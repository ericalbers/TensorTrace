"""Command-line entry point: ``tensortrace``.

Current subcommands:

``tensortrace version``                       print the package version
``tensortrace inspect MODEL.gguf``            metadata + full tensor index
``tensortrace describe MODEL.gguf``           resolved architecture + tensor roles
``tensortrace dequant MODEL.gguf``            parity check vs gguf-py oracle
``tensortrace dequant --tensor NAME --index i [j ...]``   print decoded values
``tensortrace step MODEL.gguf --prompt TEXT`` headless single-step event log
``tensortrace record MODEL.gguf --prompt TEXT --out FILE``  save a run's recording
``tensortrace compare A.ttrec B.ttrec``       what differs between two recordings

``tensortrace ask, explain, survey, look, contrast, patch, eval, sweep, log``  JSON tools for scripts and LLM agents
``tensortrace serve MODEL.gguf``              the same tools over MCP

``tensortrace --help`` lists the rest.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

import numpy as np

import gguf.quants as gguf_quants
from gguf.constants import GGMLQuantizationType as Q

from tensortrace import __version__, tools
from tensortrace.exec.support import find_models, identify
from tensortrace.gguf import GGUFFile, dequant


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tensortrace",
        description="Single-step neural activity visualizer for GGUF models (spec: README.md)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("version", help="print the tensortrace version")

    p_inspect = sub.add_parser("inspect", help="print GGUF metadata and tensor index")
    p_inspect.add_argument("model", help="path to a .gguf file")
    p_inspect.add_argument("--tensors", type=int, default=0, metavar="N",
                           help="show only the first N tensors (0 = all)")

    p_describe = sub.add_parser("describe", help="resolve architecture and tensor roles")
    p_describe.add_argument("model", help="path to a .gguf file")

    p_dequant = sub.add_parser("dequant", help="dequantization parity check / value probe")
    p_dequant.add_argument("model", help="path to a .gguf file")
    p_dequant.add_argument("--tensor", metavar="NAME", help="probe one tensor instead of checking")
    p_dequant.add_argument("--index", nargs="+", metavar="I",
                           help="index expression for --tensor (ints/slices as 'a:b')")
    p_dequant.add_argument("--max-tensors", type=int, default=0, metavar="N",
                           help="limit the parity check to the first N tensors (0 = all)")
    p_dequant.add_argument("--samples", type=int, default=4, metavar="N",
                           help="sample slices per large tensor during the parity check")

    p_step = sub.add_parser("step", help="headless single-step execution (event log)")
    p_step.add_argument("model", help="path to a .gguf file")
    p_step.add_argument("--prompt", required=True, help="input text")
    p_step.add_argument("--max-new-tokens", type=int, default=0, metavar="N",
                        help="generate up to N more tokens (0 = prompt only)")
    p_step.add_argument("--tokenizer", choices=("char", "llamacpp"), default="char",
                        help="tokenizer: 'char' fallback (synthetic models) or 'llamacpp'")
    _add_drawing(p_step)
    p_step.add_argument("--json", action="store_true", help="emit JSON lines instead of text")
    p_step.add_argument("--break-layer", type=int, default=None, metavar="N",
                        help="stop at the first event in layer N")
    p_step.add_argument("--break-tensor", default=None, metavar="PATTERN",
                        help="stop at the first event whose tensor matches PATTERN (regex)")
    p_step.add_argument("--break-token", type=int, default=None, metavar="N",
                        help="stop at the first event for token position N")
    p_step.add_argument("--break-condition", default=None, metavar="EXPR",
                        help="stop at the first event where EXPR is true "
                             '(e.g. "values.max() > 0.3")')

    p_parity = sub.add_parser("parity", help="compare logits against llama.cpp (f32 oracle)")
    p_parity.add_argument("model", help="path to a .gguf file")
    p_parity.add_argument("--prompt", action="append", default=None, metavar="TEXT",
                          help="prompt to check (repeatable; default: a small built-in set)")
    p_parity.add_argument("--max-tokens", type=int, default=8, metavar="N",
                          help="truncate each prompt to N tokens")
    p_parity.add_argument("--tolerance", type=float, default=3.5, metavar="T",
                          help="max acceptable |ours - llama.cpp| per logit. With the "
                               "Qwen3 per-head Q/K norms and neox RoPE in place the "
                               "remaining error is ggml integer-dot drift, typically "
                               "1-2 and occasionally up to ~3.5 on Q4_K and more on Q2_K, IQ2 and IQ1")
    p_parity.add_argument("--n-ctx", type=int, default=8192, metavar="N",
                          help="llama.cpp context size for the oracle")

    p_render = sub.add_parser("render", help="off-screen 3D scene render (frame export)")
    p_render.add_argument("model", help="path to a .gguf file")
    p_render.add_argument("--prompt", required=True, help="input text")
    p_render.add_argument("--tokenizer", choices=("char", "llamacpp"), default="char",
                          help="tokenizer: 'char' fallback (synthetic models) or 'llamacpp'")
    p_render.add_argument("--max-tokens", type=int, default=2, metavar="N",
                          help="generate up to N tokens after the prompt (0 = prompt only)")
    p_render.add_argument("--every", type=int, default=25, metavar="N",
                          help="write a frame every N step events")
    p_render.add_argument("--out", default="frames", metavar="DIR",
                          help="output directory for frame_%%04d.png files")
    p_render.add_argument("--max-per-row", type=int, default=512, metavar="N",
                          help="cap on spheres per channel row")
    p_render.add_argument("--size", default="1600x1000", metavar="WxH",
                          help="window size for off-screen frames")
    p_render.add_argument("--no-hud", action="store_true",
                          help="disable the HUD overlay (state/stats/selection panels)")

    p_models = sub.add_parser(
        "models", help="list the models in a folder: what each one is, and whether it can be opened")
    p_models.add_argument("path", nargs="?", default=".", help="a folder, or one file")

    p_ui = sub.add_parser("ui", help="interactive shell (Qt window)")
    p_ui.add_argument("model", nargs="?",
                      help="path to a .gguf file (default: ask for one)")
    p_ui.add_argument("--prompt", default="", help="initial prompt text")
    p_ui.add_argument("--tokenizer", choices=("auto", "char", "llamacpp"), default="auto",
                      help="tokenizer choice (auto: llama.cpp when available)")

    p_record = sub.add_parser("record", help="run a prompt and save a recording")
    p_record.add_argument("model", help="path to a .gguf file")
    p_record.add_argument("--prompt", required=True, help="input text")
    p_record.add_argument("--max-new-tokens", type=int, default=0, metavar="N",
                          help="tokens to generate after the prompt")
    _add_drawing(p_record)
    p_record.add_argument("--out", required=True, metavar="FILE", help="e.g. run.ttrec")
    p_record.add_argument("--trace", action="store_true",
                          help="also log what produced every prediction (seconds per token)")
    p_record.add_argument("--tokenizer", choices=("auto", "char", "llamacpp"), default="auto")

    p_compare = sub.add_parser("compare", help="show how two recordings differ")
    p_compare.add_argument("a", help="a recording made by record or the shell")
    p_compare.add_argument("b", help="the recording to compare with it")

    p_probe = sub.add_parser("probe", help="find behavior directions (difference in means)")
    p_probe.add_argument("model", help="path to a .gguf file")
    p_probe.add_argument("--pos", action="append", required=True,
                         help="positive-group prompt (repeatable)")
    p_probe.add_argument("--neg", action="append", required=True,
                         help="negative-group prompt (repeatable)")
    p_probe.add_argument("--tokenizer", choices=("auto", "char", "llamacpp"), default="auto")
    p_probe.add_argument("--layers", default="",
                         help="comma-separated layers to probe (default: all)")
    p_probe.add_argument("--top", type=int, default=10,
                         help="channels to report per layer")

    p_ablate = sub.add_parser(
        "ablate", help="abliteration experiment: probe directions, replay, diff")
    p_ablate.add_argument("model", help="path to a .gguf file")
    p_ablate.add_argument("--pos", action="append", required=True,
                          help="positive-group prompt (repeatable)")
    p_ablate.add_argument("--neg", action="append", required=True,
                          help="negative-group prompt (repeatable)")
    p_ablate.add_argument("--prompt", required=True,
                          help="prompt to generate from after ablation")
    p_ablate.add_argument("--tokenizer", choices=("auto", "char", "llamacpp"),
                          default="auto")
    p_ablate.add_argument("--layers", default="",
                          help="comma-separated layers to ablate (default: all)")
    p_ablate.add_argument("--max-new-tokens", type=int, default=3)
    p_ablate.add_argument("--strength", type=float, default=1.0)
    p_ablate.add_argument("--top", type=int, default=10,
                          help="channels to report per layer")

    p_script = sub.add_parser(
        "script", help="edit scripts: apply or export to a sidecar patch")
    p_script.add_argument("action", choices=("apply", "sidecar"))
    p_script.add_argument("model", help="path to a .gguf file")
    p_script.add_argument("script", help="edit script (JSON or YAML)")
    p_script.add_argument("--prompt", default="",
                          help="prompt for 'apply' (replay + diff)")
    p_script.add_argument("--max-new-tokens", type=int, default=3,
                          help="tokens to generate for 'apply'")
    p_script.add_argument("--tokenizer", choices=("auto", "char", "llamacpp"),
                          default="auto")
    p_script.add_argument("--out", default="sidecar-patch.json",
                          help="output path for 'sidecar'")

    p_fly = sub.add_parser("fly", help="fly around a model in a bare 3D window")
    p_fly.add_argument("model", help="path to a .gguf file")
    p_fly.add_argument("--prompt", default="",
                       help="prompt to run before flying (populates the scene)")
    p_fly.add_argument("--max-tokens", type=int, default=0,
                       help="extra tokens to generate (0 = prompt only)")
    p_fly.add_argument("--tokenizer", choices=("auto", "char", "llamacpp"),
                       default="auto")
    p_fly.add_argument("--max-per-row", type=int, default=512,
                       help="cap channel-row spheres")

    tools.add_parsers(sub)
    p_serve = sub.add_parser("serve", help="offer the JSON commands as MCP tools for LLM agents")
    p_serve.add_argument("model", help="path to a .gguf file; it stays open")
    p_serve.add_argument("--folder", default=".",
                         help="the only folder whose files the tools can read and write")
    p_serve.add_argument("--tokenizer", choices=("auto", "char", "llamacpp"), default="auto")
    return parser


def _parse_index(tokens: Sequence[str]) -> tuple[int | slice, ...]:
    out: list[int | slice] = []
    for tok in tokens:
        if ":" in tok:
            parts = tok.split(":")
            if len(parts) != 2 or (not parts[0] and not parts[1]):
                raise ValueError(f"bad slice {tok!r}; use 'start:stop' (ints and ':' only)")
            start = int(parts[0]) if parts[0] else None
            stop = int(parts[1]) if parts[1] else None
            out.append(slice(start, stop))
        else:
            out.append(int(tok))
    return tuple(out)


def cmd_version() -> int:
    print(f"tensortrace {__version__}")
    return 0


def cmd_inspect(args: argparse.Namespace) -> int:
    with GGUFFile(args.model) as gguf:
        print(f"file:      {gguf.path}")
        print(f"name:      {gguf.name}")
        print(f"arch:      {gguf.architecture}")
        print(f"version:   {gguf.version}")
        print(f"tensors:   {len(gguf.tensor_infos)}")
        print("\nmetadata:")
        for key in sorted(gguf.metadata):
            value = repr(gguf.metadata[key])
            if len(value) > 80:
                value = value[:77] + "..."
            print(f"  {key} = {value}")
        print("\ntensors:")
        infos = list(gguf.tensor_infos.values())
        if args.tensors:
            infos = infos[: args.tensors]
        for info in infos:
            blocks = f"{info.n_blocks:>6}" if info.is_quantized else "     -"
            print(f"  {str(info):<96} blocks={blocks}")
    return 0


def _oracle(raw: np.ndarray, qtype) -> np.ndarray:
    return np.asarray(gguf_quants.dequantize(np.asarray(raw, dtype=np.uint8), qtype), dtype=np.float32)


def cmd_dequant(args: argparse.Namespace) -> int:
    with GGUFFile(args.model) as gguf:
        if args.tensor:
            return _probe_tensor(gguf, args.tensor, args.index or ())

        failures = 0
        checked = 0
        skipped_no_oracle = 0
        infos = list(gguf.tensor_infos.values())
        if args.max_tensors:
            infos = infos[: args.max_tensors]

        print(f"parity check against gguf-py oracle ({gguf.path.name}, {len(infos)} tensors)\n")
        for info in infos:
            if info.qtype not in dequant.SUPPORTED_TYPES:
                continue
            if info.qtype == Q.F32:
                continue  # trivially a view of the file; nothing to check
            tensor = gguf.tensor(info.name)
            if info.qtype == Q.Q8_K:  # gguf-py has no oracle for Q8_K
                skipped_no_oracle += 1
                _check_q8_k_structural(tensor)
                continue

            err = _check_tensor_parity(tensor, args.samples)
            checked += 1
            status = "ok" if err < 1e-6 else "FAIL"
            if err >= 1e-6:
                failures += 1
            print(f"  [{status}] {info.name:<44} {info.qtype.name:<6} max|err| = {err:.3e}")

        print(f"\nchecked {checked} tensors, {failures} failures, "
              f"{skipped_no_oracle} Q8_K tensors checked structurally (no gguf-py oracle)")
        return 1 if failures else 0


def _probe_tensor(gguf: GGUFFile, name: str, index_tokens: Sequence[str]) -> int:
    tensor = gguf.tensor(name)
    index = _parse_index(index_tokens) if index_tokens else None
    values = tensor.dequantize(index)
    print(f"{tensor!r}")
    print(f"index:     {index}")
    print(f"out shape: {values.shape}")
    print(f"dtype:     {values.dtype}")
    with np.printoptions(precision=6, suppress=False, linewidth=100):
        print(values)
    return 0


def _check_tensor_parity(tensor, samples: int) -> float:
    """Return the max |mine - oracle| over sampled slices of one tensor."""
    info = tensor.info
    raw = tensor.read_bytes()
    if info.n_elements > 2_000_000_000:         # decoding it whole would not fit in memory
        rows, size = info.shape[0], len(raw) // info.shape[0]
        starts = np.random.default_rng(rows).integers(0, rows - 8, max(samples, 8))
        return max(float(np.max(np.abs(
            tensor.dequantize((slice(int(a), int(a) + 8),))
            - _oracle(raw[a * size:(a + 8) * size], info.qtype).reshape(8, -1)))) for a in starts)
    oracle_full = _oracle(raw, info.qtype).reshape(info.shape)
    max_err = 0.0

    if info.n_elements <= 2_000_000:
        mine = tensor.dequantize()
        max_err = max(max_err, float(np.max(np.abs(mine - oracle_full))))
    else:
        # Sample a few slices. Row slices are contiguous flat ranges whenever
        # the row length is a multiple of the block size (true for real GGUF
        # weight tensors), so these exercises the block-range fast path.
        shape = info.shape
        rng = np.random.default_rng(info.n_blocks if info.is_quantized else info.n_elements)
        for _ in range(samples):
            if len(shape) == 1:
                a = int(rng.integers(0, max(1, shape[0] - 256)))
                idx: tuple[int | slice, ...] = (slice(a, a + 256),)
            else:
                a = int(rng.integers(0, shape[0]))
                idx = (slice(a, min(a + 8, shape[0])),)
            mine = tensor.dequantize(idx)
            max_err = max(max_err, float(np.max(np.abs(mine - oracle_full[idx]))))

    # Always verify a handful of single-element reads (the inspector hot path).
    rng = np.random.default_rng(info.n_elements)
    for _ in range(min(samples, 8)):
        flat = int(rng.integers(0, info.n_elements))
        idx = np.unravel_index(flat, info.shape)
        mine = float(tensor.dequantize(tuple(int(i) for i in idx)).item())
        max_err = max(max_err, abs(mine - float(oracle_full[idx])))
    return max_err


def _check_q8_k_structural(tensor) -> None:
    values = tensor.dequantize()
    if not np.all(np.isfinite(values)):
        raise SystemExit(f"Q8_K tensor {tensor.name} produced non-finite values")


def cmd_describe(args: argparse.Namespace) -> int:
    from tensortrace.exec import ModelDesc

    with GGUFFile(args.model) as gguf:
        print(ModelDesc.from_gguf(gguf).describe())
    return 0


def _event_summary(ev) -> str:
    values = ev.values
    shape = "no-values" if values is None else str(values.shape)
    attn = f" attn={ev.attention_weights.shape}" if ev.attention_weights is not None else ""
    experts = f" experts={ev.selected_experts}" if ev.selected_experts else ""
    return (f"[tok {ev.point.token_pos}] layer={ev.point.layer:>2} op={ev.point.op.name:<16}"
            f" tensor={ev.tensor:<32} values={shape}{attn}{experts}")


def cmd_step(args: argparse.Namespace) -> int:
    from tensortrace.exec import CharTokenizer, ExecutionStepper, LlamaCppTokenizer, WeightCache
    from tensortrace.exec.breakpoints import Breakpoint
    from tensortrace.util.finite import NonFiniteValuesError

    with GGUFFile(args.model) as gguf:
        if args.tokenizer == "llamacpp":
            tokenizer = LlamaCppTokenizer(args.model)
        else:
            if "token_embd.weight" in gguf.tensor_infos:
                vocab = gguf.tensor_infos["token_embd.weight"].shape[0]
            else:
                vocab = int(gguf.get(f"{gguf.architecture}.vocab_size", 256))
            tokenizer = CharTokenizer(vocab)
            if args.tokenizer == "char":
                print("# warning: --tokenizer char is a fallback for synthetic models; "
                      "real models need --tokenizer llamacpp", file=sys.stderr)

        breakpoint = None
        if any(v is not None for v in (args.break_layer, args.break_tensor,
                                       args.break_token, args.break_condition)):
            breakpoint = Breakpoint(layer=args.break_layer,
                                    tensor_pattern=args.break_tensor,
                                    token_pos=args.break_token,
                                    condition=args.break_condition)

        stepper = ExecutionStepper(gguf, tokenizer, weights=WeightCache(gguf))
        stepper.sampler = _sampler(args)
        try:
            for ev in stepper.run(args.prompt, max_new_tokens=args.max_new_tokens):
                if args.json:
                    print(json.dumps({
                        "token_pos": ev.point.token_pos,
                        "layer": ev.point.layer,
                        "op": ev.point.op.name,
                        "tensor": ev.tensor,
                        "values_shape": None if ev.values is None else list(ev.values.shape),
                        "selected_experts": list(ev.selected_experts),
                    }))
                else:
                    print(_event_summary(ev))
                if breakpoint is not None and breakpoint.matches(ev):
                    print(f"# breakpoint hit: {breakpoint.describe()}")
                    return 0
        except NonFiniteValuesError as exc:
            print(f"# HALTED: {exc}", file=sys.stderr)
            return 3
        finally:
            for divergence in stepper.divergence_events:
                print(f"# divergence: layer {divergence.layer} "
                      f"residual norm {divergence.norm:.2f} "
                      f"[tok {divergence.token_pos}]", file=sys.stderr)
    return 0


def cmd_parity(args: argparse.Namespace) -> int:
    """Compare our per-token logits against llama.cpp's f32 evaluation."""
    import time

    from tensortrace.exec import (
        ExecutionStepper, LlamaCppTokenizer, ModelDesc, OpType, WeightCache,
    )
    from tensortrace.exec.tokenizer import load_llama

    prompts = args.prompt or [
        "The meaning of life is",
        "Once upon a time",
        "1 + 1 =",
        "def fibonacci(n):",
        "The capital of France",
    ]

    with GGUFFile(args.model) as gguf:
        # some models (Phi) follow other rules in llama.cpp when it makes room for longer texts
        n_ctx = min(args.n_ctx, ModelDesc.from_gguf(gguf).context_length)
    print(f"loading llama.cpp oracle (n_ctx={n_ctx})...")
    t0 = time.time()
    oracle = load_llama(args.model, n_ctx=n_ctx, logits_all=True)
    print(f"oracle loaded in {time.time() - t0:.1f}s")

    tokenizer = LlamaCppTokenizer(args.model)
    total_fail = 0
    for prompt in prompts:
        ids = tokenizer.encode(prompt)
        if args.max_tokens and len(ids) > args.max_tokens:
            ids = ids[: args.max_tokens]
        if not ids:
            continue

        oracle.reset()
        oracle.eval(ids)
        # llama-cpp-python >= 0.3 stores per-token logits in eval_logits
        # (a deque with one vocab-sized row per token) instead of returning them.
        ref_logits = [np.asarray(row, dtype=np.float32) for row in oracle.eval_logits]
        if len(ref_logits) != len(ids):
            print(f"[FAIL] {prompt!r}: llama.cpp returned {len(ref_logits)} rows "
                  f"for {len(ids)} tokens")
            total_fail += 1
            continue

        with GGUFFile(args.model) as gguf:
            stepper = ExecutionStepper(gguf, tokenizer, weights=WeightCache(gguf))
            ours = [ev.values for ev in stepper.run(prompt)
                    if ev.point.op == OpType.LOGITS]
        ours = ours[: len(ids)]

        worst = 0.0
        hard_flips = 0
        rows = []
        for i, (a, b) in enumerate(zip(ours, ref_logits)):
            err = float(np.max(np.abs(a - b)))
            worst = max(worst, err)
            same_top1 = bool(np.argmax(a) == np.argmax(b))
            # A top-1 flip only matters if llama's winner was not itself a
            # close race: dequantize-then-f32 vs integer-dot drift can flip
            # near-tied tokens legitimately.
            order = np.sort(b)[::-1]
            margin = float(order[0] - order[1]) if len(order) > 1 else float("inf")
            hard_flip = (not same_top1) and margin > args.tolerance
            if hard_flip:
                hard_flips += 1
            verdict = "match" if same_top1 else ("close-flip" if margin <= args.tolerance else "FLIP")
            rows.append(f"    token {i}: max|err|={err:.2e} top-1={verdict} "
                        f"(llama margin {margin:.2e})")

        status = "ok" if worst <= args.tolerance and hard_flips == 0 else "FAIL"
        if status == "FAIL":
            total_fail += 1
        print(f"[{status}] {prompt!r} ({len(ids)} tokens)")
        for row in rows:
            print(row)

    print(f"\n{len(prompts) - total_fail}/{len(prompts)} prompts within tolerance "
          f"{args.tolerance} (top-1 flips counted only when the race margin exceeds it)")
    return 1 if total_fail else 0


def cmd_render(args: argparse.Namespace) -> int:
    """Run the stepper into a SceneGraph, exporting off-screen PNG frames."""
    from pathlib import Path

    from tensortrace.exec import (
        WeightCache,
        CharTokenizer, ExecutionStepper, FlowTracer, LlamaCppTokenizer, ModelDesc,
    )
    from tensortrace.scene import SceneGraph, SceneRenderer

    width, _, height = args.size.partition("x")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    with GGUFFile(args.model) as gguf:
        if args.tokenizer == "llamacpp":
            tokenizer = LlamaCppTokenizer(args.model)
        else:
            if "token_embd.weight" in gguf.tensor_infos:
                vocab = gguf.tensor_infos["token_embd.weight"].shape[0]
            else:
                vocab = int(gguf.get(f"{gguf.architecture}.vocab_size", 256))
            tokenizer = CharTokenizer(vocab)

        desc = ModelDesc.from_gguf(gguf)
        graph = SceneGraph(desc, max_per_row=args.max_per_row)
        renderer = SceneRenderer(
            graph, off_screen=True,
            window_size=(int(width), int(height)))
        if not args.no_hud:
            renderer.enable_hud(gguf)
        stepper = ExecutionStepper(gguf, tokenizer, weights=WeightCache(gguf))
        tracer = FlowTracer(stepper)

        frame = 0
        for i, ev in enumerate(stepper.run(args.prompt, max_new_tokens=args.max_tokens)):
            tracer.trace(ev)
            graph.on_event(ev)
            if renderer.hud is not None:
                renderer.hud.on_event(ev)
            if (i + 1) % args.every == 0 or ev.point.op.name == "LOGITS":
                frame += 1
                path = out_dir / f"frame_{frame:04d}.png"
                renderer.screenshot(path)
                print(f"frame {frame:4d}: event {i + 1:5d} "
                      f"[tok {ev.point.token_pos}] layer={ev.point.layer:>2} "
                      f"op={ev.point.op.name:<14} -> {path.name}")
        renderer.close()
    print(f"\n{frame} frames written to {out_dir}/")
    return 0


def cmd_models(args: argparse.Namespace) -> int:
    """Print what a file or every model of a folder is, as JSON."""
    path = Path(args.path)
    if not path.exists():
        raise ValueError(f"there is no {path}")
    found = (find_models(path) if path.is_dir() else []) or [identify(path)]
    print(json.dumps({"models": [f.as_json() for f in found]}, indent=1))
    return 0


def cmd_ui(args: argparse.Namespace) -> int:
    """Launch the interactive Qt shell."""
    from tensortrace.ui.shell import run_shell

    return run_shell(args.model, prompt=args.prompt, tokenizer=args.tokenizer)


def _add_drawing(parser) -> None:
    parser.add_argument("--temperature", type=float, default=0.0, metavar="T",
                        help="draw new tokens at random: 1 uses the model's own probabilities, "
                             "less favors likely words (default: 0, always the likeliest)")
    parser.add_argument("--top-p", type=float, default=1.0, metavar="P",
                        help="draw only from the likeliest tokens that together reach this")
    parser.add_argument("--seed", type=int, default=0, help="another number, other draws")


def _sampler(args: argparse.Namespace):
    from tensortrace.exec import Sampler

    found = Sampler(args.temperature, args.top_p, args.seed)
    return found if found.temperature else None


def cmd_record(args: argparse.Namespace) -> int:
    from tensortrace.exec import ExecutionStepper, Explainer, Recording, WeightCache, chain_text

    with GGUFFile(args.model) as gguf:
        stepper = ExecutionStepper(gguf, _make_tokenizer(gguf, args.model, args.tokenizer),
                                   weights=WeightCache(gguf))
        stepper.sampler = _sampler(args)
        recording = Recording.of_run(stepper, args.prompt, args.max_new_tokens)
        if args.trace:
            explainer = Explainer(stepper)
            for position in sorted(recording.top):
                found = explainer.explain(recording, position)
                recording.explanations[position] = found
                print(f"after token {position + 1}: {chain_text(found, recording.tokens)}")
        recording.save(args.out)
    print(f"{args.out}: {len(recording.starts)} tokens, {len(recording)} operations, "
          f"{Path(args.out).stat().st_size / 1e6:.1f} MB")
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    from tensortrace.analysis import RecordingDiff
    from tensortrace.exec import Recording

    print(RecordingDiff(Recording.load(args.a), Recording.load(args.b)).report())
    return 0


def _make_tokenizer(gguf, model_path: str, choice: str):
    from tensortrace.exec import CharTokenizer, LlamaCppTokenizer

    if choice == "char":
        vocab = gguf.tensor_infos["token_embd.weight"].shape[0] \
            if "token_embd.weight" in gguf.tensor_infos else 256
        return CharTokenizer(vocab)
    return LlamaCppTokenizer(model_path)


def _parse_layers(text: str) -> list[int] | None:
    return ([int(x) for x in text.split(",") if x.strip()]
            if text.strip() else None)


def cmd_probe(args: argparse.Namespace) -> int:
    """Difference-in-means behavior directions between two prompt groups."""
    from tensortrace.analysis import probe
    from tensortrace.gguf import GGUFFile

    gguf = GGUFFile(args.model)
    try:
        tokenizer = _make_tokenizer(gguf, args.model, args.tokenizer)
        report = probe(gguf, tokenizer, args.pos, args.neg,
                       layers=_parse_layers(args.layers), top=args.top)
        print(report.summarize(top=args.top))
        print("\nAbliteration: feed these directions to "
              "analysis.ablation_rule(directions) and replay a checkpoint "
              "(Part II §13-14; see MANUAL 5.12).")
        return 0
    finally:
        gguf.close()


def cmd_ablate(args: argparse.Namespace) -> int:
    """Abliteration experiment: probe directions, ablate, replay, diff."""
    from tensortrace.analysis import ablation_rule, probe
    from tensortrace.edits import PatchTable
    from tensortrace.edits.rules import RuleEngine
    from tensortrace.exec import Branch, ExecutionStepper, WeightCache, run_branch
    from tensortrace.gguf import GGUFFile
    from tensortrace.scene import compute_diff

    gguf = GGUFFile(args.model)
    try:
        tokenizer = _make_tokenizer(gguf, args.model, args.tokenizer)
        report = probe(gguf, tokenizer, args.pos, args.neg,
                       layers=_parse_layers(args.layers), top=args.top)
        print(report.summarize(top=args.top))

        # run the prompt once to the checkpoint, then fork clean/ablated
        stepper = ExecutionStepper(gguf, tokenizer, weights=WeightCache(gguf))
        events = list(stepper.run(args.prompt))
        checkpoint = stepper.snapshot(created_at=events[-1].point,
                                      note="pre-ablation")

        clean_events = run_branch(gguf, tokenizer, Branch("clean", checkpoint),
                                  max_new_tokens=args.max_new_tokens,
                                  weights=stepper.weights)
        engine = RuleEngine([ablation_rule(report.directions,
                                           strength=args.strength)])
        ablated_events = run_branch(
            gguf, tokenizer,
            Branch("ablated", checkpoint, patch_table=PatchTable(), rules=engine),
            max_new_tokens=args.max_new_tokens, weights=stepper.weights)

        diff = compute_diff(clean_events, ablated_events, stepper.model,
                            decode=tokenizer.decode)
        print("\n" + diff.summarize())
        if diff.clean_text or diff.edited_text:
            print(f"\nclean:   {diff.clean_text!r}")
            print(f"ablated: {diff.edited_text!r}")
        return 0
    finally:
        gguf.close()


def cmd_fly(args: argparse.Namespace) -> int:
    """Open a bare 3D window with fly controls (WASD/EQ) around the model."""
    from tensortrace.ui.shell import run_fly

    return run_fly(args.model, prompt=args.prompt, max_tokens=args.max_tokens,
                   tokenizer=args.tokenizer, max_per_row=args.max_per_row)


def cmd_script(args: argparse.Namespace) -> int:
    """Apply an edit script (replay + diff) or export a sidecar patch."""
    from tensortrace.edits import PatchTable, export_patch, load_script
    from tensortrace.exec import Branch, ExecutionStepper, WeightCache, run_branch
    from tensortrace.gguf import GGUFFile
    from tensortrace.scene import compute_diff

    records = load_script(args.script)
    if not records:
        print("script contains no edits")
        return 2
    gguf = GGUFFile(args.model)
    try:
        if args.action == "sidecar":
            patch = export_patch(records, gguf, args.out)
            print(f"{len(patch['edits'])} session-scoped weight edit(s) "
                  f"written to {args.out}")
            return 0

        tokenizer = _make_tokenizer(gguf, args.model, args.tokenizer)
        table = PatchTable()
        for record in records:
            table.put(record)
        stepper = ExecutionStepper(gguf, tokenizer, weights=WeightCache(gguf))
        table.bind(stepper.edit_targets)    # refuse a bad edit before running anything
        events = list(stepper.run(args.prompt))
        checkpoint = stepper.snapshot(created_at=events[-1].point,
                                      note="script apply")
        clean = run_branch(gguf, tokenizer, Branch("clean", checkpoint),
                           max_new_tokens=args.max_new_tokens, weights=stepper.weights)
        edited = run_branch(gguf, tokenizer,
                            Branch("scripted", checkpoint, patch_table=table),
                            max_new_tokens=args.max_new_tokens, weights=stepper.weights)
        diff = compute_diff(clean, edited, stepper.model,
                            decode=tokenizer.decode)
        print(diff.summarize())
        if diff.clean_text or diff.edited_text:
            print(f"\nclean:    {diff.clean_text!r}")
            print(f"scripted: {diff.edited_text!r}")
        return 0
    finally:
        gguf.close()


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command in tools.COMMANDS:
        return tools.run(args)
    try:
        if args.command == "version":
            return cmd_version()
        if args.command == "inspect":
            return cmd_inspect(args)
        if args.command == "describe":
            return cmd_describe(args)
        if args.command == "dequant":
            return cmd_dequant(args)
        if args.command == "step":
            return cmd_step(args)
        if args.command == "parity":
            return cmd_parity(args)
        if args.command == "render":
            return cmd_render(args)
        if args.command == "models":
            return cmd_models(args)
        if args.command == "ui":
            return cmd_ui(args)
        if args.command == "record":
            return cmd_record(args)
        if args.command == "compare":
            return cmd_compare(args)
        if args.command == "probe":
            return cmd_probe(args)
        if args.command == "ablate":
            return cmd_ablate(args)
        if args.command == "script":
            return cmd_script(args)
        if args.command == "fly":
            return cmd_fly(args)
        if args.command == "serve":
            from tensortrace.serve import serve
            return serve(args.model, args.tokenizer, args.folder)
    except (KeyError, ValueError, IndexError, NotImplementedError, OSError) as exc:
        print(f"tensortrace: error: {exc}", file=sys.stderr)
        return 2
    raise AssertionError(f"unhandled command {args.command!r}")


if __name__ == "__main__":
    raise SystemExit(main())
