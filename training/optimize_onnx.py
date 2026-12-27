#!/usr/bin/env python
"""Write a cleaned, numerically verified copy of any ONNX model (OCR, detector, colour).

Steps:

1. flush subnormal float32 weights to 0 (skip with ``--no-flush``). Subnormal weights
   are numerically zero but force x86 CPUs into microcode assists on every multiply:
   ``models/anpr_ocr_ft.onnx`` has 89% subnormal weights and ``anpr_ocr_nrtr.onnx``
   58%; flushed, they run 22x / 56x faster (1.5 s -> 68 ms, 7.0 s -> 125 ms per crop on
   an i7-12650H, 4 threads, ORT basic) with identical predictions;
2. optional ``--slim`` (onnxslim: constant folding, dead-code elimination);
3. verification: original vs optimised outputs on ``--check`` random inputs must agree
   within ``--atol`` / ``--rtol`` (the output is not written otherwise);
4. optional ``--bench N``: median CPU latency before / after;
5. atomic write; charset / dict / plate-config sidecars of the input
   (``<stem>_charset.txt``, ``<stem>_dict.txt``, ``<stem>_plate_config.yaml``) are copied
   next to the output under the new stem so ``eval_ocr.py`` still auto-detects them.

Examples::

    python training/optimize_onnx.py models/anpr_ocr_nrtr.onnx out/anpr_ocr_nrtr.onnx --bench 5
    python training/optimize_onnx.py big.onnx small.onnx --slim --input-shape 1,3,48,320

The input file is never modified (writing over it is refused).
"""
from __future__ import annotations

import argparse
import logging
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tooling_common import (  # noqa: E402
    ToolError, configure_logging, count_denormals, create_cpu_session, flush_denormals,
    run_session, sha256_file, write_json,
)

LOG = logging.getLogger("anpr.optimize")

#: Sidecar suffixes copied along with the model.
SIDECAR_SUFFIXES = ("_charset.txt", "_dict.txt", "_plate_config.yaml")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    ap = argparse.ArgumentParser(
        description="Flush subnormal weights (+ optional onnxslim) with output verification.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("input", help="source .onnx (never modified)")
    ap.add_argument("output", help="destination .onnx")
    ap.add_argument("--no-flush", dest="flush", action="store_false",
                    help="keep subnormal weights")
    ap.add_argument("--slim", action="store_true", help="run onnxslim")
    ap.add_argument("--input-shape", default="",
                    help="comma-separated shape for inputs with dynamic dimensions, e.g. "
                         "1,3,48,320 (must match their rank and static dimensions)")
    ap.add_argument("--check", type=int, default=3, help="random inputs used for verification")
    ap.add_argument("--atol", type=float, default=1e-4)
    ap.add_argument("--rtol", type=float, default=1e-3)
    ap.add_argument("--bench", type=int, default=0, help="timed runs before/after (0 = skip)")
    ap.add_argument("--threads", type=int, default=4, help="ORT intra-op threads")
    ap.add_argument("--no-sidecars", dest="sidecars", action="store_false",
                    help="do not copy charset / plate-config sidecars")
    ap.add_argument("--report", default="", help="write a JSON report here")
    ap.add_argument("--overwrite", action="store_true", help="replace an existing output")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)
    if args.check < 1 or args.bench < 0 or args.threads < 0:
        ap.error("--check must be >= 1, --bench and --threads >= 0")
    try:
        args.input_shape = parse_shape(args.input_shape)
    except ValueError as exc:
        ap.error(f"--input-shape: {exc}")
    return args


def parse_shape(text: str) -> list[int]:
    """``"1,3,48,320"`` -> ``[1, 3, 48, 320]``; ``""`` -> ``[]``.

    Raises:
        ValueError: a dimension that is not a positive integer.
    """
    if not text.strip():
        return []
    dims = []
    for part in text.split(","):
        try:
            d = int(part.strip())
        except ValueError:
            raise ValueError(f"{part.strip()!r} is not an integer (expected e.g. 1,3,48,320)") \
                from None
        if d < 1:
            raise ValueError(f"dimension {d} must be >= 1")
        dims.append(d)
    return dims


def _input_feed(session, shape_override: Sequence[int], seed: int) -> dict[str, np.ndarray]:
    """Random inputs for every model input; ``shape_override`` is used for inputs with
    dynamic dimensions and must agree with their rank and static dimensions."""
    rng = np.random.default_rng(seed)
    feed = {}
    for inp in session.get_inputs():
        shape = list(inp.shape)
        if any(not isinstance(d, int) or d < 0 for d in shape):
            if not shape_override:
                raise ToolError(f"input {inp.name} has dynamic shape {shape}; pass --input-shape")
            if len(shape_override) != len(shape):
                raise ToolError(f"--input-shape {list(shape_override)} has rank "
                                f"{len(shape_override)} but input {inp.name} is {shape} "
                                f"(rank {len(shape)})")
            bad = [i for i, (d, o) in enumerate(zip(shape, shape_override))
                   if isinstance(d, int) and d >= 0 and d != o]
            if bad:
                raise ToolError(f"--input-shape {list(shape_override)} conflicts with the "
                                f"static dimension(s) {bad} of input {inp.name} {shape}")
            shape = list(shape_override)
        if "uint8" in inp.type:
            feed[inp.name] = rng.integers(0, 256, shape, dtype=np.uint8)
        elif "float16" in inp.type:
            feed[inp.name] = rng.random(shape, dtype=np.float32).astype(np.float16)
        elif "float" in inp.type:
            feed[inp.name] = rng.random(shape, dtype=np.float32)
        else:
            raise ToolError(f"unsupported input type {inp.type} for {inp.name}")
    return feed


def _bench(session, feed: dict[str, np.ndarray], runs: int, label: str) -> float:
    run_session(session, feed, label)
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        run_session(session, feed, label)
        times.append((time.perf_counter() - t0) * 1e3)
    return round(float(np.median(times)), 2)


def run(args: argparse.Namespace) -> dict[str, Any]:
    """Optimise, verify and write; returns the report."""
    import onnx

    src, dst = Path(args.input).resolve(), Path(args.output).resolve()
    if not src.is_file():
        raise ToolError(f"input not found: {src}")
    if src == dst:
        raise ToolError("output must differ from input (the input is never modified)")
    if dst.exists() and not args.overwrite:
        raise ToolError(f"{dst} exists (pass --overwrite)")
    try:
        shape = (parse_shape(args.input_shape) if isinstance(args.input_shape, str)
                 else [int(d) for d in args.input_shape])
    except (TypeError, ValueError) as exc:
        raise ToolError(f"--input-shape: {exc}") from exc
    try:
        model = onnx.load(str(src))
    except Exception as exc:  # protobuf / IO errors
        raise ToolError(f"cannot load {src}: {exc}") from exc
    nodes_before = len(model.graph.node)
    sub, total = count_denormals(model)
    LOG.info("%s: %d float weights, %d subnormal (%.1f%%), %d nodes", src.name, total, sub,
             100.0 * sub / max(1, total), len(model.graph.node))
    flushed = flush_denormals(model) if args.flush else 0
    slimmed = False
    if args.slim:
        try:
            import onnxslim

            model = onnxslim.slim(model)
            slimmed = True
        except Exception as exc:  # onnxslim is optional and can fail on exotic graphs
            LOG.warning("onnxslim skipped: %s", exc)

    report: dict[str, Any] = {"input": str(src), "output": str(dst),
                              "input_sha256": sha256_file(src), "float_weights": total,
                              "subnormal_weights": sub, "flushed": flushed, "slimmed": slimmed,
                              "nodes_before": nodes_before, "nodes_after": len(model.graph.node)}
    with tempfile.TemporaryDirectory(prefix="anpr_opt_", ignore_cleanup_errors=True) as td:
        tmp = Path(td) / dst.name
        onnx.save(model, str(tmp))
        ref = create_cpu_session(src, args.threads)
        new = create_cpu_session(tmp, args.threads)
        worst = 0.0
        for k in range(args.check):
            feed = _input_feed(ref, shape, k)
            outs = zip(run_session(ref, feed, f"original {src.name}"),
                       run_session(new, feed, f"optimised {dst.name}"))
            for a, b in outs:
                a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
                if a.shape != b.shape:
                    raise ToolError(f"output shape changed {a.shape} -> {b.shape}")
                worst = max(worst, float(np.max(np.abs(a - b))) if a.size else 0.0)
                if not np.allclose(a, b, atol=args.atol, rtol=args.rtol):
                    raise ToolError(f"outputs differ beyond tolerance (max abs diff "
                                    f"{np.max(np.abs(a - b)):.3g}); nothing written")
        report["max_abs_diff"] = worst
        if args.bench:
            feed = _input_feed(ref, shape, 0)
            report["latency_ms_before"] = _bench(ref, feed, args.bench, f"original {src.name}")
            report["latency_ms_after"] = _bench(new, feed, args.bench, f"optimised {dst.name}")
            report["bench_threads"] = args.threads
        del ref, new
        dst.parent.mkdir(parents=True, exist_ok=True)
        part = dst.with_name(f".{dst.name}.tmp")
        shutil.copyfile(tmp, part)
        part.replace(dst)
    report["output_sha256"] = sha256_file(dst)
    copied = []
    if args.sidecars:
        for suffix in SIDECAR_SUFFIXES:
            s = src.with_name(src.stem + suffix)
            d = dst.with_name(dst.stem + suffix)
            if s.is_file() and (not d.exists() or args.overwrite):
                shutil.copyfile(s, d)
                copied.append(d.name)
    report["sidecars_copied"] = copied
    return report


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point; returns the process exit status."""
    args = parse_args(argv)
    configure_logging(args.verbose)
    try:
        report = run(args)
        if args.report:
            write_json(args.report, report)
    except ToolError as exc:
        LOG.error("%s", exc)
        return 2
    except OSError as exc:
        LOG.error("I/O error: %s", exc)
        return 2
    except KeyboardInterrupt:
        LOG.error("interrupted")
        return 130
    msg = (f"wrote {report['output']}: flushed {report['flushed']} subnormal weights, "
           f"max |diff| {report['max_abs_diff']:.3g}")
    if "latency_ms_before" in report:
        msg += (f", median latency {report['latency_ms_before']} -> "
                f"{report['latency_ms_after']} ms @ {report['bench_threads']} threads")
    LOG.info("%s", msg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
