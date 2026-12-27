#!/usr/bin/env python
"""Export an Ultralytics detector checkpoint to deployable ONNX model profiles.

For every requested static square size this writes into ``--out-dir``::

    <name>_<size>.onnx        FP32, onnxslim-simplified, Ultralytics metadata kept
    <name>_<size>_fp16.onnx   (--fp16) FP16 weights + activations, FP32 inputs/outputs
    <name>_<size>_int8.onnx   (--int8) static INT8 QDQ, per-channel weights, calibrated on
                              images letterboxed exactly like the runtime
    <name>_<size>[_x].json    sidecar: size, classes, opset, I/O + preprocessing
                              contract, quantisation settings, checks, source checkpoint
    <name>.manifest.json      index of every file exported for <name> in --out-dir; every
                              entry names its own checkpoint (sha256), and the manifest is
                              rewritten after each published file

``<name>`` defaults to ``anpr_det_<scale>`` (``anpr_det_s`` for a YOLO*s checkpoint).
Sidecars, manifests and ONNX metadata ship with the models, so they carry checkpoint
file names, repo-relative paths and hashes only (no local absolute paths).

Examples::

    # server (640) + edge (416, 320) profiles, INT8 for the edge sizes
    python training/export_models.py --weights runs/detect/det26-s3/weights/best.pt \\
        --sizes 640 416 320 --int8 --int8-sizes 416 320 \\
        --calib datasets/typed/images/train --calib-n 128 --out-dir models

    # everything, FP16 for GPU / NPU execution providers too
    python training/export_models.py --weights best.pt --sizes 640 512 416 320 --fp16 \\
        --int8 --calib path/to/images --out-dir models --overwrite

Graph contract: input ``images`` float32 ``[1, 3, S, S]`` (RGB, top-left letterbox,
pad 114, /255); output ``output0`` float32 ``[1, 4 + nc, anchors]`` = cx, cy, w, h in
input pixels + per-class sigmoid scores. The runtime (anpr-core ``grouped_nms``) keeps
the best class per anchor and runs grouped NMS: boxes of the class named ``plate``
only against plates, every other class class-agnostically against each other. With
``--end2end`` the NMS-free head ``[1, 300, 6]`` (x1, y1, x2, y2, score, class) is
exported instead (the runtime still applies grouped NMS to it).

INT8 modes (``--int8-mode``):

* ``full`` - quantise every op ONNX Runtime supports except the detection-head tail
  (the final 1x1 box / class prediction convs and every decode op after them:
  reshape/concat, DFL softmax + expectation conv, box arithmetic, stride multiply,
  class sigmoid). That tail mixes box pixels (0..S) and probabilities (0..1), which
  one INT8 scale cannot represent.
* ``conv`` - quantise only weighted ops (Conv / Gemm / MatMul, Ultralytics style),
  still keeping the head tail in float. More conservative, slower (more Q/DQ hops).

The tail is found structurally: nodes from which no weighted op is reachable, where
the DFL expectation conv (a 1-output-channel 1x1 Conv fed by a Softmax, YOLOv8/11)
counts as a decode op, not a weighted one. So the whole box branch of DFL heads, from
its prediction convs on, stays in float, as on YOLO26 heads without DFL. Use
``--exclude-nodes REGEX`` / ``--exclude-op-types`` to keep more of the graph in float.

Histogram calibration (``percentile`` / ``entropy`` / ``distribution``) keeps every
calibrated activation of a whole stride of images in RAM (YOLO26s: 382 tensors, about
204 MiB per image at 416 and 492 MiB at 640, so the former fixed stride of 16 needed
~8 GiB at 640). The stride is derived from ``--calib-ram-mb`` using the activation
sizes from shape inference, or set with ``--calib-batch``; the image list is padded by
repeating its first images when the count is not a multiple of it.

INT8 defaults were chosen by measurement (YOLO26s @416, 200 val images, i7-12650H,
ORT 1.32, 4 threads): U8 activations + S8 per-channel weights, ``full`` mode and
percentile calibration kept mAP50 within 0.001 and mAP50-95 within 0.012 of FP32 at
about half the latency. That is one x86-64 laptop CPU with AVX-VNNI: latency and
accuracy on ARM (Raspberry Pi class) CPUs were not measured; benchmark there before
choosing INT8 (``eval_detector.py --latency-threads``). S8 activations are NOT fused
by the ORT CPU EP on x86 (the graph then runs float Conv between Q/DQ pairs and is
~2x slower than FP32). The runtime must create sessions with graph optimisation level
``extended`` or ``all``; at ``basic`` the QDQ groups are not fused and INT8 is ~4x
slower. On pre-VNNI x86 CPUs (AVX2/AVX512 without VNNI) U8S8 can saturate: re-export
with ``--reduce-range`` if INT8 accuracy drops there.

Subnormal float32 weights (|x| < 1.2e-38) are flushed to zero before saving: they are
numerically zero but make x86 CPUs take microcode assists (the project's PaddleOCR
exports ran 22-56x slower because of them). ``training/optimize_onnx.py`` applies the
same clean-up, with output verification, to any other ONNX model.

Runs on CPU only. CUDA is hidden from torch (a GPU training job is never touched)
and Ultralytics runs offline (no downloads, no analytics). Requires ultralytics,
torch, onnx, onnxslim and onnxruntime >= 1.17.
"""
from __future__ import annotations

import argparse
import copy
import datetime as _dt
import heapq
import itertools
import json
import logging
import math
import random
import re
import shutil
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tooling_common import (  # noqa: E402
    LETTERBOX_PAD, RUNTIME_MAX_PER_GROUP, ToolError, box_iou, collect_image_paths,
    configure_logging, cpu_name, cpu_only_environment, create_cpu_session, decode_detections,
    flush_denormals, letterbox, markdown_table, parse_names, plate_class_ids, portable_path,
    read_image, run_session, scrub_local_paths, sha256_file, to_input_tensor, write_json,
)

LOG = logging.getLogger("anpr.export")

SIDECAR_SCHEMA = "anpr.model-sidecar/v1"
MANIFEST_SCHEMA = "anpr.model-manifest/v2"
DEFAULT_OPSET = 17
MIN_ORT = "1.20"
#: Ops carrying weights; the head tail is everything that cannot reach one of these.
WEIGHTED_OPS = frozenset({"Conv", "ConvTranspose", "Gemm", "MatMul"})
#: Calibration methods exposed on the command line.
_CALIB_METHODS = ("minmax", "percentile", "entropy", "distribution")
#: Transient copies ORT's histogram collector makes of one tensor (stack, flatten, abs).
_HIST_TRANSIENT_COPIES = 3
#: Post-processing contract written into sidecars of raw-head exports.
RUNTIME_NMS_CONTRACT = (
    "required, grouped like anpr-core grouped_nms: best class per anchor; boxes of the "
    "class named 'plate' are suppressed only against plates, every other class "
    "class-agnostically against each other; suppress when IoU > threshold ([detect] iou, "
    f"0.45); at most {RUNTIME_MAX_PER_GROUP} boxes per group")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    ap = argparse.ArgumentParser(
        description="Export an Ultralytics detector to FP32 / FP16 / INT8 ONNX profiles.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--weights", required=True, help="Ultralytics .pt checkpoint")
    ap.add_argument("--sizes", type=int, nargs="+", default=[640],
                    help="static square input sizes (multiples of the model stride)")
    ap.add_argument("--out-dir", default="models", help="output folder")
    ap.add_argument("--name", default="", help="file prefix (default: anpr_det_<scale>)")
    ap.add_argument("--opset", type=int, default=DEFAULT_OPSET,
                    help="ONNX opset (13..21; 17 runs on ORT >= 1.14, TensorRT, OpenVINO, RKNN)")
    ap.add_argument("--end2end", action="store_true",
                    help="export the NMS-free head [1,300,6] instead of the raw head")
    ap.add_argument("--no-slim", action="store_true", help="skip onnxslim")
    ap.add_argument("--fp16", action="store_true", help="also write an FP16 variant")
    ap.add_argument("--int8", action="store_true", help="also write a static INT8 QDQ variant")
    ap.add_argument("--int8-sizes", type=int, nargs="+", default=None,
                    help="sizes that get INT8 (default: all --sizes)")
    ap.add_argument("--int8-mode", choices=("full", "conv"), default="full",
                    help="which ops are quantised (see module docstring)")
    ap.add_argument("--calib", nargs="+", default=[],
                    help="calibration images: folders, list files (.txt) or globs")
    ap.add_argument("--calib-n", type=int, default=128, help="number of calibration images")
    ap.add_argument("--calib-method", choices=_CALIB_METHODS, default="percentile",
                    help="percentile: best accuracy (slow histograms); minmax: fast")
    ap.add_argument("--calib-batch", type=int, default=0,
                    help="images per calibration stride for the histogram methods (ORT keeps "
                         "all their activations in RAM); 0 = derive from --calib-ram-mb")
    ap.add_argument("--calib-ram-mb", type=int, default=2048,
                    help="RAM budget (MiB) of one histogram calibration stride")
    ap.add_argument("--percentile", type=float, default=99.999,
                    help="percentile for --calib-method percentile")
    ap.add_argument("--act-type", choices=("uint8", "int8"), default="uint8",
                    help="activation type; uint8 (U8S8) is the only one the ORT CPU EP fuses "
                         "into QLinearConv on x86 (int8 activations ran 2x slower than FP32)")
    ap.add_argument("--no-per-channel", dest="per_channel", action="store_false",
                    help="per-tensor instead of per-channel weight scales")
    ap.add_argument("--reduce-range", action="store_true",
                    help="7-bit weights (avoids U8S8 saturation on pre-VNNI AVX2/AVX512 CPUs)")
    ap.add_argument("--exclude-op-types", nargs="*", default=[],
                    help="extra op types kept in float (e.g. Softmax MatMul)")
    ap.add_argument("--exclude-nodes", default="",
                    help="regex; matching node names are kept in float")
    ap.add_argument("--verify", nargs="*", default=[],
                    help="images used for numeric checks (default: held out from --calib)")
    ap.add_argument("--verify-n", type=int, default=8, help="images for numeric checks")
    ap.add_argument("--interp", choices=("linear", "area"), default="linear",
                    help="letterbox resize used for calibration (runtime uses bilinear)")
    ap.add_argument("--seed", type=int, default=0, help="sampling seed")
    ap.add_argument("--threads", type=int, default=0,
                    help="ONNX Runtime intra-op threads for checks/calibration (0 = all cores)")
    ap.add_argument("--tmp-dir", default="", help="scratch folder (default: system temp)")
    ap.add_argument("--overwrite", action="store_true", help="replace existing output files")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)
    args.sizes = list(dict.fromkeys(args.sizes))
    if args.int8_sizes is not None:
        args.int8_sizes = list(dict.fromkeys(args.int8_sizes))
    return args


def validate_args(args: argparse.Namespace) -> None:
    """Reject inconsistent arguments before any expensive work."""
    w = Path(args.weights)
    if not w.is_file():
        raise ToolError(f"--weights not found: {w}")
    if w.suffix.lower() != ".pt":
        raise ToolError(f"--weights must be an Ultralytics .pt checkpoint, got {w.name}")
    for s in args.sizes:
        if s < 32 or s > 4096:
            raise ToolError(f"size {s} out of range 32..4096")
    if not 13 <= args.opset <= 21:
        raise ToolError("--opset must be within 13..21 (per-channel QDQ needs >= 13; "
                        "ORT static quantisation rejects >= 22)")
    if args.int8:
        if args.int8_sizes is None:
            args.int8_sizes = list(args.sizes)
        unknown = sorted(set(args.int8_sizes) - set(args.sizes))
        if unknown:
            raise ToolError(f"--int8-sizes {unknown} are not in --sizes {args.sizes}")
        if not args.calib:
            raise ToolError("--int8 needs calibration images (--calib)")
        if args.calib_n < 1:
            raise ToolError("--calib-n must be >= 1")
        if not 90.0 <= args.percentile < 100.0:
            raise ToolError("--percentile must be within [90, 100)")
        if args.calib_batch < 0:
            raise ToolError("--calib-batch must be >= 0 (0 = automatic)")
        if args.calib_ram_mb < 64:
            raise ToolError("--calib-ram-mb must be >= 64")
    elif args.int8_sizes:
        raise ToolError("--int8-sizes given without --int8")
    if args.exclude_nodes:
        try:
            re.compile(args.exclude_nodes)
        except re.error as exc:
            raise ToolError(f"--exclude-nodes is not a valid regex: {exc}") from exc
    if args.verify_n < 0:
        raise ToolError("--verify-n must be >= 0")


# --------------------------------------------------------------------------- #
# checkpoint
# --------------------------------------------------------------------------- #
def load_checkpoint_info(weights: Path) -> dict[str, Any]:
    """Load an Ultralytics checkpoint on CPU and describe it."""
    import torch
    import ultralytics
    from ultralytics import YOLO

    try:
        yolo = YOLO(str(weights), task="detect")
    except Exception as exc:  # ultralytics raises many exception types on bad files
        raise ToolError(f"cannot load checkpoint {weights}: {exc}") from exc
    task = getattr(yolo, "task", "")
    if task != "detect":
        raise ToolError(f"only detection checkpoints are supported (task={task!r})")
    net = yolo.model
    names = parse_names(getattr(net, "names", None) or getattr(yolo, "names", None))
    if not names:
        raise ToolError("checkpoint has no class names")
    try:
        strides = [int(s) for s in net.stride.tolist()]
    except Exception:  # very old checkpoints keep stride elsewhere
        strides = [8, 16, 32]
    yaml_cfg = getattr(net, "yaml", {}) or {}
    yaml_file = str(yaml_cfg.get("yaml_file", ""))
    scale = str(yaml_cfg.get("scale", "") or "")
    arch = Path(yaml_file).stem if yaml_file else type(net).__name__
    if scale and arch and not arch.endswith(scale) and re.search(r"\d$", arch):
        arch = f"{arch}{scale}"
    ckpt = getattr(yolo, "ckpt", None) or {}
    train_args = dict(ckpt.get("train_args", {}) or {})
    head = net.model[-1] if hasattr(net, "model") else None
    return {
        "names": names,
        "nc": len(names),
        "strides": strides,
        "stride": max(strides),
        "scale": scale,
        "architecture": arch,
        "reg_max": int(getattr(head, "reg_max", 0) or 0),
        "end2end_capable": bool(getattr(head, "end2end", False)),
        "ultralytics": ultralytics.__version__,
        "torch": torch.__version__,
        "checkpoint_date": str(ckpt.get("date", "")),
        "train": {k: train_args.get(k) for k in ("data", "epochs", "imgsz", "batch", "model", "name")
                  if k in train_args},
    }


def export_raw_onnx(weights_copy: Path, size: int, opset: int, end2end: bool) -> Path:
    """Run the Ultralytics ONNX exporter (no simplify) next to ``weights_copy``."""
    from ultralytics import YOLO

    kwargs: dict[str, Any] = dict(format="onnx", imgsz=size, opset=opset, simplify=False,
                                  dynamic=False, batch=1, device="cpu", verbose=False)
    if end2end:
        kwargs["nms"] = False  # ultralytics: end2end = (nms is False)
    try:
        out = YOLO(str(weights_copy), task="detect").export(**kwargs)
    except Exception as exc:
        raise ToolError(f"Ultralytics ONNX export failed at size {size}: {exc}") from exc
    p = Path(str(out))
    if p.suffix != ".onnx" or not p.is_file():
        raise ToolError(f"Ultralytics export produced no ONNX file (got {out!r})")
    return p


# --------------------------------------------------------------------------- #
# graph helpers
# --------------------------------------------------------------------------- #
def metadata_dict(model) -> dict[str, str]:
    """``metadata_props`` of an ONNX model as a dict."""
    return {p.key: p.value for p in model.metadata_props}


def set_metadata(model, props: dict[str, str]) -> None:
    """Replace ``metadata_props`` with ``props`` (keys sorted for stable files)."""
    del model.metadata_props[:]
    for k in sorted(props):
        entry = model.metadata_props.add()
        entry.key, entry.value = k, str(props[k])


def graph_io(model) -> tuple[dict[str, Any], dict[str, Any]]:
    """Name / shape / dtype of the first graph input and output."""
    import onnx

    def describe(v) -> dict[str, Any]:
        tt = v.type.tensor_type
        dims = [d.dim_value if d.HasField("dim_value") else (d.dim_param or "?")
                for d in tt.shape.dim]
        return {"name": v.name, "shape": dims,
                "dtype": onnx.helper.tensor_dtype_to_np_dtype(tt.elem_type).name}

    inits = {i.name for i in model.graph.initializer}
    inputs = [v for v in model.graph.input if v.name not in inits]
    if len(inputs) != 1 or len(model.graph.output) < 1:
        raise ToolError(f"expected 1 input and >= 1 output, got {len(inputs)} / "
                        f"{len(model.graph.output)}")
    return describe(inputs[0]), describe(model.graph.output[0])


def toposort_graph(graph) -> None:
    """Sort ``graph.node`` topologically in place, keeping the original order where free.

    ``convert_float_to_float16(keep_io_types=True)`` appends its input casts at the end
    of the node list; ONNX Runtime tolerates that but ``onnx.checker`` and some other
    runtimes do not.
    """
    nodes = [copy.deepcopy(n) for n in graph.node]
    producer = {}
    for i, n in enumerate(nodes):
        for t in n.output:
            if t:
                producer[t] = i
    users: dict[int, list[int]] = defaultdict(list)
    indeg = [0] * len(nodes)
    for i, n in enumerate(nodes):
        deps = {producer[t] for t in n.input if t in producer and producer[t] != i}
        indeg[i] = len(deps)
        for d in deps:
            users[d].append(i)
    ready = [i for i, d in enumerate(indeg) if d == 0]
    heapq.heapify(ready)
    order: list[int] = []
    while ready:
        i = heapq.heappop(ready)
        order.append(i)
        for u in users[i]:
            indeg[u] -= 1
            if indeg[u] == 0:
                heapq.heappush(ready, u)
    if len(order) != len(nodes):
        raise ToolError("graph contains a cycle; cannot sort it")
    del graph.node[:]
    graph.node.extend(nodes[i] for i in order)


def ensure_node_names(model) -> int:
    """Give every unnamed node a unique name (needed to exclude nodes by name)."""
    used = {n.name for n in model.graph.node if n.name}
    fixed = 0
    for i, n in enumerate(model.graph.node):
        if not n.name:
            base = f"{n.op_type}_anon_{i}"
            name, k = base, 0
            while name in used:
                k += 1
                name = f"{base}_{k}"
            n.name = name
            used.add(name)
            fixed += 1
    return fixed


def _constant_dims(graph) -> dict[str, tuple[int, ...]]:
    """Shapes of the graph's constant tensors (initializers and ``Constant`` outputs)."""
    dims = {i.name: tuple(int(d) for d in i.dims) for i in graph.initializer}
    for n in graph.node:
        if n.op_type == "Constant" and n.output:
            for a in n.attribute:
                if a.name == "value" and a.HasField("t"):
                    dims[n.output[0]] = tuple(int(d) for d in a.t.dims)
    return dims


def dfl_conv_indices(graph) -> set[int]:
    """Positions (in ``graph.node``) of DFL expectation convs.

    Ultralytics ``DFL`` (YOLOv8/11 heads) turns per-side bin logits into a distance:
    Softmax over the ``reg_max`` bins, then a 1x1 Conv with ONE output channel and fixed
    weights ``0..reg_max-1``. It carries weights, but it is box decoding, not a learned
    layer. Detected structurally: a Conv whose data input is produced by a Softmax and
    whose constant weight has shape ``[1, C, 1, 1]`` with ``C >= 2``.
    """
    nodes = list(graph.node)
    producer = {t: n for n in nodes for t in n.output if t}
    consts = _constant_dims(graph)
    found: set[int] = set()
    for i, n in enumerate(nodes):
        if n.op_type != "Conv" or len(n.input) < 2:
            continue
        src = producer.get(n.input[0])
        w = consts.get(n.input[1])
        if (src is not None and src.op_type == "Softmax" and w is not None and len(w) == 4
                and w[0] == 1 and w[1] >= 2 and w[2:] == (1, 1)):
            found.add(i)
    return found


def head_tail_nodes(graph) -> list[str]:
    """Nodes from which no weighted op (Conv/Gemm/MatMul) is reachable downstream.

    DFL expectation convs (:func:`dfl_conv_indices`) do not count as weighted ops. For a
    YOLO graph the result is the detection-head tail: the final 1x1 box and class
    prediction convs plus every decode op after them (reshape/concat/split, DFL softmax
    and expectation conv, dist2bbox, stride multiply, class sigmoid, output concat), for
    heads with DFL (YOLOv8/11) and without (YOLO26). Relies on the ONNX rule that nodes
    are stored in topological order.
    """
    nodes = list(graph.node)
    dfl = dfl_conv_indices(graph)
    weighted = [n.op_type in WEIGHTED_OPS and i not in dfl for i, n in enumerate(nodes)]
    consumers: dict[str, list[int]] = defaultdict(list)
    for i, n in enumerate(nodes):
        for t in n.input:
            if t:
                consumers[t].append(i)
    reaches = [False] * len(nodes)
    for i in range(len(nodes) - 1, -1, -1):
        reaches[i] = any(weighted[c] or reaches[c]
                         for t in nodes[i].output for c in consumers.get(t, ()))
    return [n.name for i, n in enumerate(nodes) if not reaches[i]]


def select_excluded_nodes(model, mode: str, extra_op_types: Sequence[str] = (),
                          name_regex: str = "") -> tuple[list[str], dict[str, Any]]:
    """Node names kept in float for INT8 quantisation, plus a summary for the sidecar."""
    graph = model.graph
    tail = set(head_tail_nodes(graph))
    excluded = set(tail)
    if mode == "conv":
        excluded |= {n.name for n in graph.node if n.op_type not in WEIGHTED_OPS}
    elif mode != "full":
        raise ValueError(f"unknown INT8 mode {mode!r}")
    extra = set(extra_op_types)
    if extra:
        excluded |= {n.name for n in graph.node if n.op_type in extra}
    if name_regex:
        rx = re.compile(name_regex)
        excluded |= {n.name for n in graph.node if rx.search(n.name)}
    by_op = Counter(n.op_type for n in graph.node if n.name in tail)
    summary = {
        "mode": mode,
        "excluded_nodes": len(excluded),
        "total_nodes": len(graph.node),
        "head_tail_nodes": len(tail),
        "head_tail_ops": dict(sorted(by_op.items())),
        "dfl_convs": len(dfl_conv_indices(graph)),
        "extra_excluded_op_types": sorted(extra),
        "exclude_regex": name_regex or None,
    }
    return sorted(excluded), summary


# --------------------------------------------------------------------------- #
# calibration data
# --------------------------------------------------------------------------- #
def pick_readable(pool: Sequence[Path], n: int, seed: int,
                  skip: set[str] | None = None) -> list[Path]:
    """Random ``n`` paths from ``pool`` that decode as images (unreadable ones replaced)."""
    skip = skip or set()
    order = list(pool)
    random.Random(seed).shuffle(order)
    candidates = [p for p in order if str(p) not in skip]
    picked: list[Path] = []
    bad = 0
    for p in candidates:
        if len(picked) >= n:
            break
        if read_image(p) is None:
            bad += 1
            continue
        picked.append(p)
    if bad:
        LOG.warning("skipped %d unreadable image(s) while sampling", bad)
    return picked


class LetterboxCalibrationReader:
    """ONNX Runtime calibration reader feeding runtime-identical letterboxed images.

    Implements ``get_next`` / ``rewind`` plus ``__len__`` / ``set_range`` so ONNX
    Runtime can stream large calibration sets in strides (bounded memory for the
    histogram-based methods).
    """

    def __init__(self, paths: Sequence[Path], size: int, input_name: str,
                 interp: str = "linear") -> None:
        self.paths = list(paths)
        self.size = size
        self.input_name = input_name
        self.interp = interp
        self._start, self._end, self._pos = 0, len(self.paths), 0
        self.fed = 0
        self.fed_unique: set[str] = set()
        self.failed: list[str] = []

    def __len__(self) -> int:
        return len(self.paths)

    def set_range(self, start_index: int, end_index: int) -> None:
        """Restrict the reader to ``paths[start_index:end_index]`` and rewind."""
        self._start = max(0, start_index)
        self._end = min(len(self.paths), end_index)
        self._pos = self._start

    def rewind(self) -> None:
        """Restart the current range."""
        self._pos = self._start

    def get_next(self) -> dict[str, np.ndarray] | None:
        """Next ``{input_name: [1,3,S,S] float32}`` sample, ``None`` when exhausted."""
        while self._pos < self._end:
            p = self.paths[self._pos]
            self._pos += 1
            img = read_image(p, "rgb")
            if img is None:
                self.failed.append(str(p))
                continue
            canvas, _ = letterbox(img, self.size, LETTERBOX_PAD, self.interp)
            self.fed += 1
            self.fed_unique.add(str(p))
            return {self.input_name: to_input_tensor(canvas)}
        return None


def calibration_memory(model) -> tuple[int, int, int]:
    """Activation bytes ORT's histogram calibrators keep per calibration image.

    Mirrors onnxruntime ``select_tensors_to_calibrate``: float / float16 inputs and
    outputs (initializers excluded) of nodes whose op type ONNX Runtime can quantise
    (``QLinearOpsRegistry`` + ``QDQRegistry``), sized from shape inference.

    Returns:
        ``(bytes_per_image, largest_tensor_bytes, tensors)``. A tensor of unknown size
        counts as the largest known one.
    """
    import onnx
    from onnx import TensorProto

    try:
        from onnxruntime.quantization.registry import QDQRegistry, QLinearOpsRegistry
        op_types: set[str] | None = set(QDQRegistry) | set(QLinearOpsRegistry)
    except ImportError:  # registry moved: count every op (over-estimates, which is safe)
        op_types = None
    try:
        g = onnx.shape_inference.infer_shapes(model).graph
    except Exception as exc:  # inference is best effort; value_info may already be there
        LOG.debug("shape inference failed (%s); using stored value_info", exc)
        g = model.graph
    infos = {v.name: v for v in itertools.chain(g.value_info, g.output, g.input)}
    inits = {i.name for i in g.initializer}
    float_types = {TensorProto.FLOAT: 4, TensorProto.FLOAT16: 2}
    names = {t for n in g.node if op_types is None or n.op_type in op_types
             for t in itertools.chain(n.input, n.output)
             if t in infos and t not in inits and infos[t].type.HasField("tensor_type")
             and infos[t].type.tensor_type.elem_type in float_types}
    sizes: list[int] = []
    unknown = 0
    for t in names:
        tt = infos[t].type.tensor_type
        dims = ([d.dim_value if d.HasField("dim_value") else 0 for d in tt.shape.dim]
                if tt.HasField("shape") else [0])
        if not dims or any(d <= 0 for d in dims):
            unknown += 1
            continue
        sizes.append(math.prod(dims) * float_types[tt.elem_type])
    largest = max(sizes, default=0)
    return sum(sizes) + unknown * largest, largest, len(names)


def calibration_stride(n: int, max_stride: int, exact: bool = False) -> tuple[int, int]:
    """Stride for ORT's strided calibration and the padded number of samples.

    ONNX Runtime requires the sample count to be a multiple of the stride. With
    ``exact`` the stride is ``max_stride`` (capped at ``n``) and the list is padded;
    otherwise the largest divisor of ``n`` up to ``max_stride`` is taken when it is at
    least half of ``max_stride`` (no padding), else ``max_stride`` with padding.
    Padding repeats the first images (fewer than one stride of them).

    Returns:
        ``(stride, padded_n)`` with ``padded_n % stride == 0`` and
        ``n <= padded_n < n + stride``.
    """
    if n < 1 or max_stride < 1:
        raise ValueError(f"need n >= 1 and max_stride >= 1, got {n}, {max_stride}")
    s = min(int(max_stride), n)
    if not exact:
        d = max(k for k in range(1, s + 1) if n % k == 0)
        if 2 * d >= s:
            return d, n
    return s, n + (-n) % s


def synthetic_image(size: int, seed: int) -> np.ndarray:
    """Deterministic stand-in image (noise + rectangles) when no real image is given."""
    rng = np.random.default_rng(seed)
    img = rng.integers(0, 255, (size, int(size * 16 / 9), 3), dtype=np.uint8)
    for _ in range(6):
        x, y = int(rng.integers(0, img.shape[1] - 64)), int(rng.integers(0, size - 32))
        img[y:y + 32, x:x + 64] = rng.integers(0, 255, 3, dtype=np.uint8)
    return img


# --------------------------------------------------------------------------- #
# numeric checks
# --------------------------------------------------------------------------- #
def run_model(session, x: np.ndarray, label: str = "model") -> np.ndarray:
    """First output of ``session`` for input ``x`` (ORT failures -> ``ToolError``)."""
    name = session.get_inputs()[0].name
    return np.asarray(run_session(session, {name: x}, label)[0], np.float32)


def compare_raw(ref: np.ndarray, out: np.ndarray, nc: int, end2end: bool,
                active: float = 0.25) -> dict[str, float]:
    """Absolute differences of the score channels (all anchors) and of the box
    channels on anchors the reference scores >= ``active`` (background anchors'
    boxes are meaningless)."""
    if ref.shape != out.shape:
        raise ToolError(f"output shape changed: {ref.shape} vs {out.shape}")
    if end2end:
        r, o = ref[0], out[0]
        box, score_r, score_o = np.abs(r[:, :4] - o[:, :4]), r[:, 4:5], o[:, 4:5]
    else:
        r, o = ref[0], out[0]
        if r.shape[0] != 4 + nc:
            r, o = r.T, o.T
        box, score_r, score_o = np.abs(r[:4] - o[:4]).T, r[4:].T, o[4:].T
    d = np.abs(score_r - score_o)
    on = score_r.max(1) >= active
    return {"box_max_abs": float(box[on].max()) if on.any() else 0.0,
            "score_max_abs": float(d.max()), "score_mean_abs": float(d.mean())}


def detection_agreement(ref_dets, out_dets, iou_thr: float = 0.5) -> tuple[int, int, int]:
    """(matched, n_ref, n_out): same-class pairs with IoU >= ``iou_thr`` (greedy)."""
    rb, rs, rc = ref_dets
    ob, _, oc = out_dets
    if len(rb) == 0 or len(ob) == 0:
        return 0, len(rb), len(ob)
    iou = box_iou(rb, ob)
    iou[rc[:, None] != oc[None, :]] = 0.0
    matched = 0
    used = np.zeros(len(ob), bool)
    for i in np.argsort(-rs):
        j = int(np.argmax(np.where(used, -1.0, iou[i])))
        if not used[j] and iou[i, j] >= iou_thr:
            used[j] = True
            matched += 1
    return matched, len(rb), len(ob)


def verify_variant(ref_sess, sess, verify: list[tuple[np.ndarray, float, int, int]],
                   nc: int, end2end: bool, conf: float = 0.25,
                   plate_classes: Sequence[int] = (), label: str = "variant") -> dict[str, Any]:
    """Compare a variant against the FP32 reference on the verification inputs.

    Raw outputs are compared with :func:`compare_raw`; detections (``conf`` threshold,
    grouped NMS at IoU 0.45 with ``plate_classes`` as the plate group, like the runtime)
    with :func:`detection_agreement`.
    """
    worst: dict[str, float] = {}
    matched = n_ref = n_out = 0
    for x, scale, w, h in verify:
        a, b = run_model(ref_sess, x, "reference"), run_model(sess, x, label)
        for k, v in compare_raw(a, b, nc, end2end).items():
            worst[k] = max(worst.get(k, 0.0), v) if k.endswith("max_abs") else worst.get(k, 0.0) + v
        try:
            da = decode_detections(a, nc, scale, w, h, conf, 0.45, nms_mode="grouped",
                                   plate_classes=plate_classes, end2end=end2end)
            db = decode_detections(b, nc, scale, w, h, conf, 0.45, nms_mode="grouped",
                                   plate_classes=plate_classes, end2end=end2end)
        except ValueError as exc:
            raise ToolError(f"{label}: cannot decode the detector output: {exc}") from exc
        m, r, o = detection_agreement(da, db)
        matched, n_ref, n_out = matched + m, n_ref + r, n_out + o
    if verify and "score_mean_abs" in worst:
        worst["score_mean_abs"] /= len(verify)
    f1 = 1.0 if n_ref + n_out == 0 else 2.0 * matched / (n_ref + n_out)
    return {"images": len(verify), **{k: round(v, 6) for k, v in worst.items()},
            "detections_ref": n_ref, "detections_variant": n_out,
            "detection_agreement_f1": round(f1, 4), "agreement_conf": conf,
            "agreement_nms": "grouped"}


# --------------------------------------------------------------------------- #
# variants
# --------------------------------------------------------------------------- #
def slim(model):
    """onnxslim-simplify ``model``; returns ``(model, ok)``."""
    try:
        import onnxslim
    except ImportError:
        LOG.warning("onnxslim not installed; keeping the unsimplified graph")
        return model, False
    try:
        return onnxslim.slim(model), True
    except Exception as exc:  # onnxslim can fail on exotic graphs; the export still works
        LOG.warning("onnxslim failed (%s); keeping the unsimplified graph", exc)
        return model, False


def to_fp16(model):
    """FP16 copy with FP32 inputs/outputs (ORT inserts casts where kernels need FP32).

    ``model`` itself is left untouched.
    """
    from onnxruntime.transformers.float16 import convert_float_to_float16

    try:
        out = convert_float_to_float16(copy.deepcopy(model), keep_io_types=True)
    except Exception as exc:
        raise ToolError(f"FP16 conversion failed: {exc}") from exc
    toposort_graph(out.graph)
    return out


def quantize_int8(fp32_path: Path, out_path: Path, calib_paths: Sequence[Path], size: int,
                  args: argparse.Namespace, tmp: Path) -> dict[str, Any]:
    """Static INT8 QDQ quantisation of ``fp32_path`` into ``out_path``."""
    import onnx
    from onnxruntime.quantization import (CalibrationMethod, QuantFormat, QuantType,
                                          quantize_static)
    from onnxruntime.quantization.shape_inference import quant_pre_process

    pre = tmp / f"pre_{size}.onnx"
    pre_ok = True
    try:
        quant_pre_process(str(fp32_path), str(pre), skip_symbolic_shape=False)
    except Exception as exc:
        LOG.warning("quant_pre_process failed (%s); retrying without symbolic shapes", exc)
        try:
            quant_pre_process(str(fp32_path), str(pre), skip_symbolic_shape=True)
        except Exception as exc2:
            LOG.warning("quant_pre_process failed again (%s); quantising the raw graph", exc2)
            shutil.copyfile(fp32_path, pre)
            pre_ok = False
    model = onnx.load(str(pre))
    renamed = ensure_node_names(model)
    excluded, summary = select_excluded_nodes(model, args.int8_mode, args.exclude_op_types,
                                              args.exclude_nodes)
    named = tmp / f"pre_named_{size}.onnx"
    onnx.save(model, str(named))
    input_name = graph_io(model)[0]["name"]

    method = {"minmax": CalibrationMethod.MinMax, "percentile": CalibrationMethod.Percentile,
              "entropy": CalibrationMethod.Entropy,
              "distribution": CalibrationMethod.Distribution}[args.calib_method]
    paths = list(calib_paths)
    if not paths:
        raise ToolError("no calibration images")
    extra: dict[str, Any] = {}
    memory: dict[str, Any] = {}
    if args.calib_method != "minmax":
        # histogram calibrators keep every calibrated activation of a stride in RAM
        per_image, largest, n_tensors = calibration_memory(model)
        need = per_image + _HIST_TRANSIENT_COPIES * largest
        ram_mb = int(getattr(args, "calib_ram_mb", 2048))
        budget = ram_mb * 2 ** 20
        batch = int(getattr(args, "calib_batch", 0) or 0)
        if batch:
            stride, padded = calibration_stride(len(paths), batch, exact=True)
        else:
            stride, padded = calibration_stride(
                len(paths), max(1, budget // need) if need > 0 else len(paths))
        if stride * need > budget:
            LOG.warning("INT8 %d: one calibration stride of %d image(s) needs about %.0f MiB, "
                        "more than --calib-ram-mb %d", size, stride, stride * need / 2 ** 20,
                        ram_mb)
        paths += paths[: padded - len(paths)]
        extra["CalibStridedMinMax"] = stride
        memory = {"calibrated_tensors": n_tensors,
                  "mib_per_image": round(per_image / 2 ** 20, 1), "stride": stride,
                  "stride_peak_mib_estimate": round(stride * need / 2 ** 20),
                  "ram_budget_mib": ram_mb, "padding_images": padded - len(calib_paths)}
        LOG.info("INT8 %d: %d calibrated tensors, %.0f MiB per image; stride %d (~%.0f MiB), "
                 "%d padding image(s)", size, n_tensors, per_image / 2 ** 20, stride,
                 stride * need / 2 ** 20, padded - len(calib_paths))
    del model
    reader = LetterboxCalibrationReader(paths, size, input_name, args.interp)
    if args.calib_method == "percentile":
        extra["CalibPercentile"] = args.percentile
    act = QuantType.QInt8 if args.act_type == "int8" else QuantType.QUInt8
    LOG.info("INT8 %d: calibrating on %d images (%s, %s mode, %d nodes kept float)",
             size, len(calib_paths), args.calib_method, args.int8_mode, len(excluded))
    try:
        quantize_static(
            str(named), str(out_path), reader,
            quant_format=QuantFormat.QDQ,
            per_channel=args.per_channel,
            reduce_range=args.reduce_range,
            activation_type=act,
            weight_type=QuantType.QInt8,
            nodes_to_exclude=excluded,
            calibrate_method=method,
            calibration_providers=["CPUExecutionProvider"],
            extra_options=extra,
        )
    except Exception as exc:
        raise ToolError(f"INT8 quantisation failed at size {size}: {exc}") from exc
    if reader.fed == 0:
        raise ToolError("no calibration image could be decoded")
    qmodel = onnx.load(str(out_path))
    ops = Counter(n.op_type for n in qmodel.graph.node)
    return {
        "format": "QDQ",
        "activation_type": args.act_type,
        "weight_type": "int8",
        "per_channel": bool(args.per_channel),
        "reduce_range": bool(args.reduce_range),
        "calibrate_method": args.calib_method,
        "percentile": args.percentile if args.calib_method == "percentile" else None,
        "calibration_images": len(reader.fed_unique),
        "calibration_samples": reader.fed,
        "calibration_failed_images": len(set(reader.failed)),
        "calibration_memory": memory or None,
        "calibration_preprocess": f"RGB, letterbox top-left pad {LETTERBOX_PAD}, "
                                  f"{args.interp} resize, /255",
        "quant_pre_process": pre_ok,
        "runtime_requirements": "ORT graph optimisation level >= extended (QDQ fusion; at "
                                "basic INT8 runs several times slower than FP32)",
        "validated_on": cpu_name(),
        "renamed_nodes": renamed,
        "quantize_linear_nodes": ops.get("QuantizeLinear", 0),
        "dequantize_linear_nodes": ops.get("DequantizeLinear", 0),
        **summary,
    }


# --------------------------------------------------------------------------- #
# sidecars
# --------------------------------------------------------------------------- #
def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).astimezone().isoformat(timespec="seconds")


def tool_versions() -> dict[str, str]:
    """Versions of the libraries that produced the files."""
    import onnx
    import onnxruntime

    out = {"onnx": onnx.__version__, "onnxruntime": onnxruntime.__version__,
           "python": sys.version.split()[0]}
    try:
        import onnxslim
        out["onnxslim"] = onnxslim.__version__
    except ImportError:
        pass
    return out


def build_sidecar(path: Path, precision: str, size: int, info: dict[str, Any],
                  source: dict[str, Any], model, end2end: bool, slimmed: bool,
                  quant: dict[str, Any] | None, checks: dict[str, Any]) -> dict[str, Any]:
    """Sidecar document for one exported file."""
    inp, out = graph_io(model)
    anchors = sum((size // s) ** 2 for s in info["strides"])
    opset = next((o.version for o in model.opset_import if o.domain in ("", "ai.onnx")), None)
    return {
        "schema": SIDECAR_SCHEMA,
        "file": path.name,
        "created": _now(),
        "kind": "detector",
        "task": "detect",
        "precision": precision,
        "imgsz": size,
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
        "opset": opset,
        "ir_version": int(model.ir_version),
        "min_onnxruntime": MIN_ORT,
        "simplified": slimmed,
        "input": {**inp, "layout": "NCHW", "color": "RGB", "scale": 1.0 / 255.0,
                  "letterbox": {"align": "top-left", "pad_value": LETTERBOX_PAD,
                                "resize": "bilinear",
                                "scale_rule": "s = imgsz / max(h, w) in f32; new_w = round(w * s), "
                                              "new_h = round(h * s), half away from zero"}},
        "output": {**out, **({"format": "end2end", "layout": "[1, N, 6] x1,y1,x2,y2,score,class",
                              "nms": "not needed (NMS-free head); the ANPR runtime still "
                                     "applies its grouped NMS"} if end2end else
                             {"format": "raw", "layout": "[1, 4+nc, anchors] cx,cy,w,h,scores...",
                              "scores": "per-class sigmoid", "nms": RUNTIME_NMS_CONTRACT,
                              "anchors": anchors}),
                   "plate_classes": plate_class_ids(info["names"])},
        "boxes_to_frame": "divide by the letterbox scale (new_w / w + new_h / h) / 2 (no pad "
                          "offset), clamp to the frame, drop boxes under 1 px",
        "stride": info["stride"],
        "strides": info["strides"],
        "nc": info["nc"],
        "names": {str(k): v for k, v in sorted(info["names"].items())},
        "architecture": info["architecture"],
        "quantization": quant,
        "checks": checks,
        "source": source,
        "tooling": {**tool_versions(), "script": "training/export_models.py",
                    "ultralytics": info["ultralytics"], "torch": info["torch"]},
    }


def _sidecar_source(out_dir: Path, entry: Mapping[str, Any]) -> dict[str, Any] | None:
    """``source`` block of an entry's sidecar (authoritative provenance), if readable."""
    side = entry.get("sidecar")
    if not isinstance(side, str) or not side or Path(side).name != side:
        return None
    try:
        doc = json.loads((out_dir / side).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    src = doc.get("source") if isinstance(doc, dict) else None
    return src if isinstance(src, dict) else None


def _valid_entry(out_dir: Path, e: Any) -> bool:
    """A manifest entry that names an existing file in ``out_dir`` of the recorded size."""
    if not isinstance(e, dict):
        return False
    f = e.get("file")
    if not isinstance(f, str) or not f or Path(f).name != f:
        return False
    try:
        int(e.get("imgsz"))
        return (out_dir / f).stat().st_size == int(e.get("bytes", -1))
    except (TypeError, ValueError, OSError):
        return False


def update_manifest(out_dir: Path, name: str, source: dict[str, Any],
                    entries: list[dict[str, Any]]) -> Path:
    """Merge ``entries`` into ``<out_dir>/<name>.manifest.json`` (keyed by file name).

    Every entry records its own checkpoint (``checkpoint`` + ``checkpoint_sha256``), so
    files exported from different checkpoints under the same name stay attributable;
    ``sources`` maps each referenced checkpoint sha256 to its description. Existing
    entries are kept only while their file exists with the recorded size; entries of
    older (v1) manifests get their provenance from their own sidecar. Call it after
    every published file so a later failure never leaves files out of the manifest.
    """
    path = out_dir / f"{name}.manifest.json"
    files: dict[str, dict[str, Any]] = {}
    sources: dict[str, dict[str, Any]] = {}
    if path.is_file():
        try:
            old = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(old, dict):
                raise ValueError("not a JSON object")
            old_sources = old.get("sources") if isinstance(old.get("sources"), dict) else {}
            for e in old.get("files", []) or []:
                if not _valid_entry(out_dir, e):
                    continue
                e = dict(e)
                if not e.get("checkpoint_sha256"):
                    src = _sidecar_source(out_dir, e) or {}
                    e["checkpoint_sha256"] = src.get("checkpoint_sha256")
                    e["checkpoint"] = src.get("checkpoint")
                    if e["checkpoint_sha256"]:
                        old_sources.setdefault(e["checkpoint_sha256"], src)
                files[e["file"]] = e
            sources.update({k: v for k, v in old_sources.items() if isinstance(v, dict)})
        except (OSError, ValueError) as exc:
            LOG.warning("ignoring unreadable manifest %s: %s", path, exc)
    sha = source.get("checkpoint_sha256")
    for e in entries:
        files[e["file"]] = {**e, "checkpoint": source.get("checkpoint"),
                            "checkpoint_sha256": sha}
    if sha:
        sources[sha] = source
    used = {e.get("checkpoint_sha256") for e in files.values()}
    write_json(path, {
        "schema": MANIFEST_SCHEMA,
        "name": name,
        "updated": _now(),
        "sources": {k: v for k, v in sorted(sources.items()) if k in used},
        "files": sorted(files.values(), key=lambda e: (-int(e["imgsz"]), e["file"])),
    })
    return path


# --------------------------------------------------------------------------- #
# main flow
# --------------------------------------------------------------------------- #
def _save_model(model, path: Path) -> None:
    import onnx

    try:
        onnx.checker.check_model(model)
    except Exception as exc:
        raise ToolError(f"generated graph for {path.name} fails onnx.checker: {exc}") from exc
    tmp = path.with_name(f".{path.name}.tmp")
    onnx.save(model, str(tmp))
    tmp.replace(path)


def _prepare_verify_inputs(paths: Sequence[Path], size: int, interp: str,
                           seed: int) -> list[tuple[np.ndarray, float, int, int]]:
    out = []
    for p in paths:
        img = read_image(p, "rgb")
        if img is None:
            continue
        canvas, s = letterbox(img, size, LETTERBOX_PAD, interp)
        out.append((to_input_tensor(canvas), s, img.shape[1], img.shape[0]))
    if not out:
        img = synthetic_image(size, seed)
        canvas, s = letterbox(img, size, LETTERBOX_PAD, interp)
        out.append((to_input_tensor(canvas), s, img.shape[1], img.shape[0]))
    return out


def run(args: argparse.Namespace) -> list[dict[str, Any]]:
    """Execute the export; returns the manifest entries written."""
    validate_args(args)
    weights = Path(args.weights).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    cpu_only_environment()
    import onnx  # noqa: F401  (fail early if missing)

    info = load_checkpoint_info(weights)
    bad = [s for s in args.sizes if s % info["stride"]]
    if bad:
        raise ToolError(f"sizes {bad} are not multiples of the model stride {info['stride']}")
    if args.end2end and not info["end2end_capable"]:
        raise ToolError("--end2end needs an NMS-free (one-to-one) head, this checkpoint has none")
    name = args.name or (f"anpr_det_{info['scale']}" if info["scale"] else weights.stem)
    if not re.fullmatch(r"[A-Za-z0-9._-]+", name):
        raise ToolError(f"--name {name!r} may only contain letters, digits, '.', '_' and '-'")

    plan: list[tuple[int, str, Path]] = []
    for s in args.sizes:
        plan.append((s, "fp32", out_dir / f"{name}_{s}.onnx"))
        if args.fp16:
            plan.append((s, "fp16", out_dir / f"{name}_{s}_fp16.onnx"))
        if args.int8 and s in args.int8_sizes:
            plan.append((s, "int8", out_dir / f"{name}_{s}_int8.onnx"))
    existing = [str(p) for _, _, p in plan if p.exists() or p.with_suffix(".json").exists()]
    if existing and not args.overwrite:
        raise ToolError("refusing to overwrite (pass --overwrite): " + ", ".join(existing))

    calib_paths: list[Path] = []
    verify_paths: list[Path] = []
    if args.int8:
        pool = collect_image_paths(args.calib)
        calib_paths = pick_readable(pool, args.calib_n, args.seed)
        if not calib_paths:
            raise ToolError("no readable calibration images in --calib")
        if len(calib_paths) < args.calib_n:
            LOG.warning("only %d readable calibration images (asked for %d)",
                        len(calib_paths), args.calib_n)
        if not args.verify:
            verify_paths = pick_readable(pool, args.verify_n, args.seed + 1,
                                         skip={str(p) for p in calib_paths})
    if args.verify:
        verify_paths = pick_readable(collect_image_paths(args.verify), args.verify_n, args.seed)
    if args.verify_n and not verify_paths:
        LOG.warning("no verification images given; numeric checks use a synthetic image")

    source = checkpoint_source(weights, info)
    LOG.info("checkpoint %s: %s, %d classes %s, strides %s", weights, info["architecture"],
             info["nc"], list(info["names"].values()), info["strides"])

    entries: list[dict[str, Any]] = []
    tmp_parent = Path(args.tmp_dir).resolve() if args.tmp_dir else None
    if tmp_parent:
        tmp_parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="anpr_export_", dir=tmp_parent,
                                     ignore_cleanup_errors=True) as td:
        tmp = Path(td)
        src_copy = tmp / "src.pt"  # Ultralytics writes the .onnx next to the .pt
        shutil.copyfile(weights, src_copy)
        for size in args.sizes:
            entries.extend(export_size(size, name, out_dir, src_copy, tmp, info, source,
                                       calib_paths, verify_paths, args))
    LOG.info("manifest: %s", out_dir / f"{name}.manifest.json")
    return entries


def checkpoint_source(weights: Path, info: Mapping[str, Any]) -> dict[str, Any]:
    """Provenance block for sidecars / manifests: file name, sha256, repo-relative path
    (when the checkpoint lives in the repository) and training settings, without local
    absolute paths (these files ship with the models)."""
    train = {k: (portable_path(v) if k in ("data", "model") and isinstance(v, str)
                 else scrub_local_paths(v) if isinstance(v, str) else v)
             for k, v in dict(info.get("train") or {}).items()}
    src: dict[str, Any] = {"checkpoint": weights.name}
    rel = portable_path(weights)
    if rel != weights.name:
        src["checkpoint_path"] = rel
    src.update({
        "checkpoint_sha256": sha256_file(weights),
        "architecture": info["architecture"],
        "checkpoint_date": info["checkpoint_date"],
        "train": train,
        "ultralytics": info["ultralytics"],
    })
    return src


def export_size(size: int, name: str, out_dir: Path, src_copy: Path, tmp: Path,
                info: dict[str, Any], source: dict[str, Any], calib_paths: Sequence[Path],
                verify_paths: Sequence[Path], args: argparse.Namespace) -> list[dict[str, Any]]:
    """Export every requested precision at one input size."""
    import onnx

    raw_path = export_raw_onnx(src_copy, size, args.opset, args.end2end)
    raw_copy = tmp / f"raw_{size}.onnx"
    shutil.move(str(raw_path), raw_copy)
    raw = onnx.load(str(raw_copy))
    meta = {k: scrub_local_paths(v) for k, v in metadata_dict(raw).items()}
    verify = _prepare_verify_inputs(verify_paths, size, args.interp, args.seed)
    nc, e2e = info["nc"], args.end2end
    plates = plate_class_ids(info["names"])

    model, slimmed = (raw, False) if args.no_slim else slim(raw)
    checks: dict[str, Any] = {}
    if slimmed:
        slim_tmp = tmp / f"slim_{size}.onnx"
        onnx.save(model, str(slim_tmp))
        ref = create_cpu_session(raw_copy, args.threads, "basic")
        diff = verify_variant(ref, create_cpu_session(slim_tmp, args.threads, "basic"),
                              verify, nc, e2e, plate_classes=plates, label="slimmed graph")
        if diff["score_max_abs"] > 1e-3 or diff["box_max_abs"] > 0.05:
            LOG.warning("onnxslim changed outputs (%s); keeping the unsimplified graph", diff)
            model, slimmed = raw, False
        else:
            checks["slim_vs_raw"] = diff
    flushed = flush_denormals(model)  # subnormal weights cost x86 CPUs microcode assists
    if flushed:
        LOG.warning("flushed %d subnormal weight values to 0", flushed)
    checks["subnormal_weights_flushed"] = flushed
    if model.ir_version > 10:
        model.ir_version = 10  # ONNX Runtime >= 1.20 reads IR <= 10
    base_meta = dict(meta)
    base_meta.update({
        "anpr_preprocess": json.dumps({"color": "RGB", "layout": "NCHW", "scale": "1/255",
                                       "letterbox": "top-left", "pad": LETTERBOX_PAD,
                                       "resize": "bilinear"}),
        "anpr_output": "end2end [1,N,6]" if e2e else "raw [1,4+nc,anchors] cxcywh+scores",
        "anpr_source": f"{Path(source['checkpoint']).name} sha256:{source['checkpoint_sha256'][:16]}",
    })
    entries: list[dict[str, Any]] = []

    def publish(m, path: Path, precision: str, quant: dict[str, Any] | None,
                chk: dict[str, Any]) -> None:
        """Save model + sidecar and list them in the manifest right away, so a later
        failure never leaves a published file orphaned or unlisted."""
        _save_model(m, path)
        side = build_sidecar(path, precision, size, info, source, m, e2e, slimmed, quant, chk)
        side_path = path.with_suffix(".json")
        write_json(side_path, side)
        entry = {"file": path.name, "sidecar": side_path.name, "imgsz": size,
                 "precision": precision, "bytes": side["bytes"], "sha256": side["sha256"],
                 "exported": side["created"]}
        update_manifest(out_dir, name, source, [entry])
        entries.append(entry)

    set_metadata(model, {**base_meta, "anpr_precision": "fp32"})
    fp32_path = out_dir / f"{name}_{size}.onnx"
    publish(model, fp32_path, "fp32", None, checks)
    ref_sess = create_cpu_session(fp32_path, args.threads, "all")
    LOG.info("wrote %s", fp32_path.name)

    if args.fp16:
        f16 = to_fp16(model)
        set_metadata(f16, {**base_meta, "anpr_precision": "fp16"})
        f16_tmp = tmp / f"fp16_{size}.onnx"
        onnx.save(f16, str(f16_tmp))
        chk = {"fp16_vs_fp32": verify_variant(ref_sess, create_cpu_session(f16_tmp, args.threads),
                                              verify, nc, e2e, plate_classes=plates,
                                              label=f"fp16 {size}")}
        f16_path = out_dir / f"{name}_{size}_fp16.onnx"
        publish(f16, f16_path, "fp16", None, chk)
        LOG.info("wrote %s (agreement F1 %.3f)", f16_path.name,
                 chk["fp16_vs_fp32"]["detection_agreement_f1"])

    if args.int8 and size in args.int8_sizes:
        i8_tmp = tmp / f"int8_{size}.onnx"
        quant = quantize_int8(fp32_path, i8_tmp, calib_paths, size, args, tmp)
        q = onnx.load(str(i8_tmp))
        set_metadata(q, {**base_meta, "anpr_precision": "int8",
                         "anpr_quantization": json.dumps(
                             {k: quant[k] for k in ("format", "activation_type", "per_channel",
                                                    "calibrate_method", "calibration_images",
                                                    "mode")})})
        onnx.save(q, str(i8_tmp))
        chk = {"int8_vs_fp32": verify_variant(ref_sess, create_cpu_session(i8_tmp, args.threads),
                                              verify, nc, e2e, plate_classes=plates,
                                              label=f"int8 {size}")}
        i8_path = out_dir / f"{name}_{size}_int8.onnx"
        publish(q, i8_path, "int8", quant, chk)
        LOG.info("wrote %s (agreement F1 %.3f, score max abs diff %.4f)", i8_path.name,
                 chk["int8_vs_fp32"]["detection_agreement_f1"],
                 chk["int8_vs_fp32"]["score_max_abs"])
    return entries


def print_summary(entries: list[dict[str, Any]], out_dir: Path) -> None:
    """Human summary of the written files."""
    rows = []
    for e in entries:
        side = json.loads((out_dir / e["sidecar"]).read_text(encoding="utf-8"))
        chk = next((v for v in (side.get("checks") or {}).values() if isinstance(v, dict)), {})
        rows.append([e["file"], e["precision"], e["imgsz"], f"{e['bytes'] / 1e6:.1f}",
                     chk.get("detection_agreement_f1", "-"), chk.get("score_max_abs", "-")])
    print(markdown_table(["file", "precision", "imgsz", "MB", "agree F1 vs ref",
                          "max |score diff|"], rows))


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point; returns the process exit status."""
    args = parse_args(argv)
    configure_logging(args.verbose)
    try:
        entries = run(args)
    except ToolError as exc:
        LOG.error("%s", exc)
        return 2
    except OSError as exc:  # disk full, permissions, vanished files
        LOG.error("I/O error: %s", exc)
        return 2
    except KeyboardInterrupt:
        LOG.error("interrupted")
        return 130
    print_summary(entries, Path(args.out_dir).resolve())
    return 0


if __name__ == "__main__":
    sys.exit(main())
