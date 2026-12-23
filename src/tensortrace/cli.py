"""Command-line entry point: ``tensortrace``.

Current subcommands (implementation phases 0-2):

``tensortrace version``                       print the package version
``tensortrace inspect MODEL.gguf``            metadata + full tensor index
``tensortrace dequant MODEL.gguf``            parity check vs gguf-py oracle
``tensortrace dequant --tensor NAME --index i [j ...]``   print decoded values

Later phases add ``describe`` (phase 3), ``step`` / ``parity`` (phases 4-5),
and ``ui`` (phase 6+).
"""

from __future__ import annotations

import argparse
import sys
from typing import Sequence

import numpy as np

import gguf.quants as gguf_quants
from gguf.constants import GGMLQuantizationType as Q

from tensortrace import __version__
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

    p_dequant = sub.add_parser("dequant", help="dequantization parity check / value probe")
    p_dequant.add_argument("model", help="path to a .gguf file")
    p_dequant.add_argument("--tensor", metavar="NAME", help="probe one tensor instead of checking")
    p_dequant.add_argument("--index", nargs="+", metavar="I",
                           help="index expression for --tensor (ints/slices as 'a:b')")
    p_dequant.add_argument("--max-tensors", type=int, default=0, metavar="N",
                           help="limit the parity check to the first N tensors (0 = all)")
    p_dequant.add_argument("--samples", type=int, default=4, metavar="N",
                           help="sample slices per large tensor during the parity check")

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
            print(f"  {key} = {gguf.metadata[key]!r}")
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


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "version":
            return cmd_version()
        if args.command == "inspect":
            return cmd_inspect(args)
        if args.command == "dequant":
            return cmd_dequant(args)
    except (KeyError, ValueError, IndexError, NotImplementedError, OSError) as exc:
        print(f"tensortrace: error: {exc}", file=sys.stderr)
        return 2
    raise AssertionError(f"unhandled command {args.command!r}")


if __name__ == "__main__":
    raise SystemExit(main())
