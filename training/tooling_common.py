"""Shared, dependency-light helpers for the ANPR model tooling.

Used by ``export_models.py``, ``eval_detector.py`` and ``eval_ocr.py``. Only numpy,
OpenCV and (lazily) onnxruntime are imported here, so the unit tests run without
torch or ultralytics.

Detector preprocessing contract (the geometry of ``anpr-core`` ``letterbox_tensor``)::

    RGB uint8 frame (h, w)
      -> s = S / max(h, w) in f32; new size = (round(w * s), round(h * s)) in f32,
         rounded half away from zero (Rust ``f32::round``)
      -> bilinear resize (cv2.INTER_LINEAR; the runtime uses fast_image_resize's
         ``Interpolation(Bilinear)``, which follows OpenCV but is not bit-identical)
      -> paste at the TOP-LEFT of an S x S canvas filled with 114
      -> NCHW float32, divided by 255
    detections map back to frame pixels by dividing by the mean of the two real
    per-axis scales ``(new_w / w + new_h / h) / 2`` (there is no pad offset).

Detector output contract (Ultralytics raw head, ``end2end=False``)::

    output0: [1, 4 + nc, anchors]   rows 0..3 = cx, cy, w, h in input pixels,
                                    rows 4.. = per-class sigmoid scores
    (NMS-free exports instead give [1, N, 6] = x1, y1, x2, y2, score, class)

Runtime decode (``anpr-core`` ``Detector::detect`` + ``Analyzer::observe_with``), see
:func:`runtime_detections`: best class per anchor, candidates with score >=
min(plate_conf, vehicle_conf), boxes clamped to the frame and dropped below 1 px, then
*grouped* NMS (class ``plate`` only against plates, every other class
class-agnostically against each other, suppress when IoU > threshold, at most 300 per
group), then the per-class thresholds.
"""
from __future__ import annotations

import ast
import hashlib
import json
import logging
import math
import os
import platform
import random
import re
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import cv2
import numpy as np

LOG = logging.getLogger("anpr.tooling")

#: Repository root (``training/`` lives directly below it).
REPO_ROOT = Path(__file__).resolve().parent.parent

#: File extensions treated as images when scanning folders.
IMAGE_EXTS = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"})

#: Letterbox pad value used by Ultralytics and by the ANPR runtime.
LETTERBOX_PAD = 114

#: NMS modes of :func:`decode_detections`.
NMS_MODES = ("grouped", "class", "agnostic", "none")

#: Class name the ANPR runtime treats as a plate (ASCII case-insensitive, exact).
RUNTIME_PLATE_NAME = "plate"

#: Detections the ANPR runtime keeps per NMS group (anpr-core ``grouped_nms``).
RUNTIME_MAX_PER_GROUP = 300

#: The runtime clamps plate / vehicle confidence thresholds to this range.
RUNTIME_CONF_RANGE = (0.01, 0.99)

#: OpenCV interpolation flags by name.
INTERPOLATIONS = {
    "linear": cv2.INTER_LINEAR,
    "area": cv2.INTER_AREA,
    "cubic": cv2.INTER_CUBIC,
    "nearest": cv2.INTER_NEAREST,
}


class ToolError(RuntimeError):
    """An expected, user-facing failure (bad path, bad argument, unusable model).

    Command-line entry points catch it, print the message without a traceback and
    exit with status 2.
    """


# --------------------------------------------------------------------------- #
# process environment / logging
# --------------------------------------------------------------------------- #
def configure_logging(verbose: bool = False) -> None:
    """Configure root logging once: INFO (or DEBUG with ``verbose``) to stderr."""
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S",
    )


def cpu_only_environment(hide_cuda: bool = True) -> None:
    """Make torch / ultralytics safe to import next to a running GPU job.

    Must run before torch is imported. Hides CUDA devices from torch (so nothing is
    allocated on a busy GPU) and puts Ultralytics in offline mode (no update checks,
    no analytics, no downloads).
    """
    if hide_cuda:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["YOLO_OFFLINE"] = "1"
    os.environ.setdefault("YOLO_VERBOSE", "False")


# --------------------------------------------------------------------------- #
# image IO + letterbox
# --------------------------------------------------------------------------- #
def read_image(path: str | Path, color: str = "rgb") -> np.ndarray | None:
    """Decode an image file into an ``HxWx3`` uint8 array.

    Works with non-ASCII Windows paths (``cv2.imread`` does not). Grayscale and
    4-channel files are converted to 3 channels. Returns ``None`` if the file is
    missing or cannot be decoded; never raises for bad image data.

    Args:
        path: image file.
        color: ``"rgb"`` or ``"bgr"`` channel order of the result.
    """
    if color not in ("rgb", "bgr"):
        raise ValueError(f"color must be 'rgb' or 'bgr', got {color!r}")
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
    except (OSError, ValueError):
        return None
    if data.size == 0:
        return None
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)  # always 3-channel BGR
    if img is None or img.ndim != 3 or img.shape[0] == 0 or img.shape[1] == 0:
        return None
    if color == "rgb":
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img


def _round_half_away(x: np.floating) -> int:
    """Rust ``f32::round`` of a non-negative value (half away from zero), exact.

    ``float(x) + 0.5`` is exact in float64 for any f32 below 2**24, so flooring it
    gives the same integer as rounding the f32 value half away from zero.
    """
    return int(math.floor(float(x) + 0.5))


def letterbox_geometry(w: int, h: int, size: int) -> tuple[int, int, float]:
    """Resized size and box scale of a ``w x h`` frame letterboxed into ``size x size``.

    Mirrors anpr-core ``letterbox_tensor`` for a full-frame region in f32 arithmetic:
    ``s = size / max(w, h)``, sides ``round(w * s)`` / ``round(h * s)`` rounded half away
    from zero and clamped to ``1..size``. Python's ``round`` (half to even, float64)
    differs by one row / column whenever a scaled side lands exactly on .5, e.g. a
    1280x721 frame at 640 (721 * 0.5 = 360.5 -> 361 rows, not 360).

    Returns:
        ``(new_w, new_h, scale)``. ``scale`` is the mean of the two real per-axis scales
        after rounding, ``(new_w / w + new_h / h) / 2`` in f32: the runtime divides model
        coordinates by it to get frame pixels.
    """
    if w <= 0 or h <= 0 or size <= 0:
        raise ValueError(f"invalid letterbox geometry: image {w}x{h}, size {size}")
    f32 = np.float32
    s = f32(size) / f32(max(w, h))
    nw = min(size, max(1, _round_half_away(f32(w) * s)))
    nh = min(size, max(1, _round_half_away(f32(h) * s)))
    scale = (f32(nw) / f32(w) + f32(nh) / f32(h)) * f32(0.5)
    return nw, nh, float(scale)


def letterbox(img: np.ndarray, size: int, pad_value: int = LETTERBOX_PAD,
              interp: str = "linear") -> tuple[np.ndarray, float]:
    """Resize keeping aspect ratio and pad to ``size x size`` at the TOP-LEFT.

    The resized size and the returned scale follow the runtime exactly
    (:func:`letterbox_geometry`).

    Args:
        img: ``HxWx3`` uint8 image (channel order is preserved).
        size: square network input size.
        pad_value: fill value of the padded area.
        interp: one of :data:`INTERPOLATIONS`.

    Returns:
        ``(canvas, scale)`` where ``canvas`` is ``size x size x 3`` uint8 and ``scale``
        (about ``size / max(h, w)``) maps frame pixels to input pixels; divide model
        coordinates by it to get frame pixels.
    """
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"expected an HxWx3 image, got shape {img.shape}")
    h, w = img.shape[:2]
    if h <= 0 or w <= 0 or size <= 0:
        raise ValueError(f"invalid letterbox geometry: image {w}x{h}, size {size}")
    if interp not in INTERPOLATIONS:
        raise ValueError(f"unknown interpolation {interp!r}")
    nw, nh, scale = letterbox_geometry(w, h, size)
    resized = img if (nw, nh) == (w, h) else cv2.resize(
        img, (nw, nh), interpolation=INTERPOLATIONS[interp])
    canvas = np.full((size, size, 3), pad_value, dtype=np.uint8)
    canvas[:nh, :nw] = resized
    return canvas, scale


def to_input_tensor(canvas: np.ndarray) -> np.ndarray:
    """``HxWx3`` uint8 -> contiguous ``1x3xHxW`` float32 in ``[0, 1]``."""
    x = canvas.transpose(2, 0, 1)[None].astype(np.float32) / 255.0
    return np.ascontiguousarray(x)


# --------------------------------------------------------------------------- #
# dataset discovery
# --------------------------------------------------------------------------- #
def _read_lines(path: Path) -> list[str]:
    try:
        text = path.read_text(encoding="utf-8-sig", errors="replace")
    except OSError as exc:
        raise ToolError(f"cannot read list file {path}: {exc}") from exc
    out = []
    for line in text.splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            out.append(line)
    return out


def _resolve_listed(entry: str, base: Path) -> Path:
    p = Path(entry)
    if p.is_absolute():
        return p
    for cand in (base / p, Path.cwd() / p):
        if cand.exists():
            return cand
    return base / p


def collect_image_paths(sources: Sequence[str | Path], recursive: bool = True) -> list[Path]:
    """Expand folders, list files (one path per line), globs and single images.

    Relative entries inside a list file are resolved against the list file's folder
    first, then against the current directory. Duplicates are removed, order is kept.

    Raises:
        ToolError: if a source does not exist or yields no images.
    """
    found: list[Path] = []
    for src in sources:
        s = str(src)
        p = Path(s)
        if any(ch in s for ch in "*?[") and not p.exists():
            matches = sorted(Path().glob(s)) if not p.is_absolute() else sorted(
                Path(p.anchor).glob(str(p.relative_to(p.anchor))))
            items = [m for m in matches if m.suffix.lower() in IMAGE_EXTS]
        elif p.is_dir():
            it = p.rglob("*") if recursive else p.iterdir()
            items = sorted(f for f in it if f.is_file() and f.suffix.lower() in IMAGE_EXTS)
        elif p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            items = [p]
        elif p.is_file():
            base = p.resolve().parent
            items = [_resolve_listed(line, base) for line in _read_lines(p)]
        else:
            raise ToolError(f"image source not found: {s}")
        if not items:
            raise ToolError(f"image source has no images: {s}")
        found.extend(items)
    seen: set[str] = set()
    unique = []
    for f in found:
        key = os.path.normcase(str(f))
        if key not in seen:
            seen.add(key)
            unique.append(f)
    return unique


def sample_items(items: Sequence[Any], n: int, seed: int) -> list[Any]:
    """Deterministic random subset of ``n`` items (all items, in order, if ``n <= 0``)."""
    items = list(items)
    if n <= 0 or n >= len(items):
        return items
    return random.Random(seed).sample(items, n)


def yolo_label_path(img_path: Path, labels_dir: Path | None = None) -> Path:
    """Label file of an image, Ultralytics conventions.

    With ``labels_dir`` the label is ``labels_dir/<stem>.txt``. Otherwise the last
    ``images`` folder of the path is swapped for ``labels`` when that file exists,
    else the label sits next to the image (``<image path minus suffix>.txt``).
    """
    if labels_dir is not None:
        return Path(labels_dir) / f"{img_path.stem}.txt"
    parts = list(img_path.parts)
    for i in range(len(parts) - 2, -1, -1):
        if parts[i].lower() == "images":
            cand = Path(*parts[:i], "labels", *parts[i + 1:]).with_suffix(".txt")
            if cand.exists():
                return cand
            break
    return img_path.with_suffix(".txt")


def read_yolo_labels(path: Path, img_w: int, img_h: int) -> tuple[np.ndarray, np.ndarray, int]:
    """Parse a YOLO label file into pixel boxes.

    Accepts ``cls cx cy w h`` rows (normalised) and polygon rows
    (``cls x1 y1 x2 y2 ...``, converted to their bounding box). A missing file means
    "no objects" (background image), as in Ultralytics.

    Returns:
        ``(classes int64[N], boxes float32[N, 4] xyxy pixels, n_bad_rows)``.
    """
    classes: list[int] = []
    boxes: list[list[float]] = []
    bad = 0
    if not path.exists():
        return np.zeros(0, np.int64), np.zeros((0, 4), np.float32), 0
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return np.zeros(0, np.int64), np.zeros((0, 4), np.float32), 1
    for line in text.splitlines():
        vals = line.split()
        if not vals:
            continue
        try:
            nums = [float(v) for v in vals]
        except ValueError:
            bad += 1
            continue
        cls = nums[0]
        if cls < 0 or cls != int(cls):
            bad += 1
            continue
        coords = nums[1:]
        if len(coords) == 4:
            cx, cy, bw, bh = coords
            x1, y1, x2, y2 = cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2
        elif len(coords) >= 6 and len(coords) % 2 == 0:
            xs, ys = coords[0::2], coords[1::2]
            x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
        else:
            bad += 1
            continue
        if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
            bad += 1
            continue
        x1, x2 = max(0.0, x1) * img_w, min(1.0, x2) * img_w
        y1, y2 = max(0.0, y1) * img_h, min(1.0, y2) * img_h
        if x2 <= x1 or y2 <= y1:
            bad += 1
            continue
        classes.append(int(cls))
        boxes.append([x1, y1, x2, y2])
    if not boxes:
        return np.zeros(0, np.int64), np.zeros((0, 4), np.float32), bad
    return np.asarray(classes, np.int64), np.asarray(boxes, np.float32), bad


# --------------------------------------------------------------------------- #
# onnx graph hygiene
# --------------------------------------------------------------------------- #
def _iter_graphs(graph):
    yield graph
    for node in graph.node:
        for attr in node.attribute:
            if attr.HasField("g"):
                yield from _iter_graphs(attr.g)
            for g in attr.graphs:
                yield from _iter_graphs(g)


def flush_denormals(model) -> int:
    """Set subnormal float32/float64 weights to 0 in place; returns how many were changed.

    Subnormal weights (|x| < 1.2e-38 for float32) are numerically zero for inference but
    make x86 CPUs take microcode assists on every multiply: models/anpr_ocr_ft.onnx (89%
    subnormal) needs 1.5 s per crop instead of 68 ms, anpr_ocr_nrtr.onnx (58%) 7.0 s
    instead of 125 ms (i7-12650H, 4 threads, ORT basic). Covers
    initializers and ``Constant`` nodes, including subgraphs. float16 is left untouched
    (its subnormals are representable values that matter).
    """
    from onnx import TensorProto, numpy_helper

    changed = 0

    def fix(t) -> None:
        nonlocal changed
        if t.data_type not in (TensorProto.FLOAT, TensorProto.DOUBLE):
            return
        if t.data_location == TensorProto.EXTERNAL:
            raise ToolError(f"tensor {t.name!r} uses external data; load the model with it")
        a = numpy_helper.to_array(t)
        mask = (a != 0) & (np.abs(a) < np.finfo(a.dtype).tiny)
        n = int(mask.sum())
        if n:
            a = a.copy()
            a[mask] = 0
            t.CopyFrom(numpy_helper.from_array(a, t.name))
            changed += n

    for graph in _iter_graphs(model.graph):
        for init in graph.initializer:
            fix(init)
        for node in graph.node:
            if node.op_type == "Constant":
                for attr in node.attribute:
                    if attr.name == "value" and attr.HasField("t"):
                        fix(attr.t)
    return changed


def count_denormals(model) -> tuple[int, int]:
    """``(subnormal, total)`` float32/float64 weight values of ``model``."""
    from onnx import TensorProto, numpy_helper

    sub = total = 0
    for graph in _iter_graphs(model.graph):
        tensors = list(graph.initializer) + [
            a.t for n in graph.node if n.op_type == "Constant"
            for a in n.attribute if a.name == "value" and a.HasField("t")]
        for t in tensors:
            if t.data_type in (TensorProto.FLOAT, TensorProto.DOUBLE) and \
                    t.data_location != TensorProto.EXTERNAL:
                a = numpy_helper.to_array(t)
                total += a.size
                sub += int(((a != 0) & (np.abs(a) < np.finfo(a.dtype).tiny)).sum())
    return sub, total


# --------------------------------------------------------------------------- #
# onnxruntime
# --------------------------------------------------------------------------- #
_OPT_LEVELS = ("disable", "basic", "extended", "all")

_FTZ_LOCK = threading.Lock()
#: Flush-to-zero state of the first session created through :func:`create_cpu_session`.
_process_ftz: bool | None = None


def process_ftz() -> bool | None:
    """Flush-to-zero state ONNX Runtime fixed for this process's calling threads.

    ORT reads ``session.set_denormal_as_zero`` of the FIRST session created in a process
    and applies it to the calling thread exactly once (``std::call_once`` in the
    ``InferenceSession`` constructor); later sessions only apply their own value to their
    intra-op pool threads, while the calling thread still runs part of every kernel.
    So FTZ is effectively process-wide: a session asking for a different value than the
    first one runs in a mixed state, and its latency depends on which session came
    first (measured with models/anpr_ocr_ft.onnx, 4 threads: an FTZ session created
    after a non-FTZ one took 241 ms per crop instead of 47 ms; a non-FTZ session created
    after an FTZ one looked fast, 52 ms, instead of over 1 s).

    Returns the value recorded by the first :func:`create_cpu_session` call of this
    process, or ``None`` before that. Sessions created directly through onnxruntime
    are not seen. Shipping flushed weights (``optimize_onnx.py``) avoids the issue.
    """
    return _process_ftz


def create_cpu_session(model_path: str | Path, threads: int = 0, opt_level: str = "all",
                       denormal_as_zero: bool = False):
    """Create a CPU-only ONNX Runtime session.

    Args:
        model_path: ``.onnx`` file.
        threads: intra-op threads (0 = ONNX Runtime default = all physical cores).
        opt_level: ``disable`` | ``basic`` | ``extended`` | ``all``.
        denormal_as_zero: set ``session.set_denormal_as_zero`` (flush-to-zero for
            subnormal values). Only fully effective when every session of the process
            uses the same value: see :func:`process_ftz`.

    Raises:
        ToolError: if the file is missing or ONNX Runtime rejects it.
    """
    global _process_ftz
    import onnxruntime as ort

    if opt_level not in _OPT_LEVELS:
        raise ValueError(f"opt_level must be one of {_OPT_LEVELS}")
    path = Path(model_path)
    if not path.is_file():
        raise ToolError(f"model not found: {path}")
    so = ort.SessionOptions()
    so.intra_op_num_threads = max(0, int(threads))
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.log_severity_level = 3
    if denormal_as_zero:
        so.add_session_config_entry("session.set_denormal_as_zero", "1")
    so.graph_optimization_level = {
        "disable": ort.GraphOptimizationLevel.ORT_DISABLE_ALL,
        "basic": ort.GraphOptimizationLevel.ORT_ENABLE_BASIC,
        "extended": ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED,
        "all": ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
    }[opt_level]
    with _FTZ_LOCK:
        if _process_ftz is None:  # ORT fixes the calling thread's state in this call
            _process_ftz = bool(denormal_as_zero)
    try:
        return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
    except Exception as exc:  # onnxruntime raises several unrelated exception types
        raise ToolError(f"ONNX Runtime cannot load {path}: {exc}") from exc


def run_session(session, feed: Mapping[str, Any], label: str = "model",
                outputs: Sequence[str] | None = None) -> list:
    """``session.run`` that reports ONNX Runtime failures as :class:`ToolError`.

    ORT raises ``InvalidArgument`` / ``Fail`` / ``RuntimeException`` for inputs whose
    shape or dtype does not fit the model; the tools turn them into a one-line error
    naming ``label`` instead of a traceback.
    """
    try:
        return session.run(None if outputs is None else list(outputs), dict(feed))
    except Exception as exc:  # several unrelated onnxruntime exception types
        raise ToolError(f"{label}: ONNX Runtime inference failed: {exc}") from exc


def session_metadata(session) -> dict[str, str]:
    """Custom metadata of a session's model (empty dict if none)."""
    try:
        return dict(session.get_modelmeta().custom_metadata_map or {})
    except Exception:  # metadata is optional; never fail on it
        return {}


def parse_names(raw: Any) -> dict[int, str]:
    """Class names from Ultralytics metadata (``"{0: 'plate'}"``), a dict or a list."""
    if raw is None or raw == "":
        return {}
    val = raw
    if isinstance(raw, str):
        try:
            val = ast.literal_eval(raw)
        except (ValueError, SyntaxError):
            return {}
    if isinstance(val, Mapping):
        out = {}
        for k, v in val.items():
            try:
                out[int(k)] = str(v)
            except (TypeError, ValueError):
                continue
        return out
    if isinstance(val, (list, tuple)):
        return {i: str(v) for i, v in enumerate(val)}
    return {}


# --------------------------------------------------------------------------- #
# detector decode + NMS
# --------------------------------------------------------------------------- #
def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise IoU of ``a`` [N, 4] and ``b`` [M, 4] (xyxy) -> [N, M]."""
    a = np.asarray(a, np.float64).reshape(-1, 4)
    b = np.asarray(b, np.float64).reshape(-1, 4)
    if a.size == 0 or b.size == 0:
        return np.zeros((len(a), len(b)), np.float64)
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area_a = np.clip(a[:, 2] - a[:, 0], 0, None) * np.clip(a[:, 3] - a[:, 1], 0, None)
    area_b = np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)


def nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float, max_det: int = 300) -> np.ndarray:
    """Greedy NMS: a box is dropped when its IoU with a kept, higher-scoring box is
    ``> iou_thr``. Returns kept indices by descending score, ties in input order (at
    most ``max_det``)."""
    if len(boxes) == 0 or max_det <= 0:
        return np.zeros(0, np.int64)
    b = np.asarray(boxes, np.float64)
    order = np.argsort(-np.asarray(scores), kind="stable")
    areas = np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)
    keep: list[int] = []
    while order.size and len(keep) < max_det:
        i = int(order[0])
        keep.append(i)
        rest = order[1:]
        if rest.size == 0:
            break
        xx1 = np.maximum(b[i, 0], b[rest, 0])
        yy1 = np.maximum(b[i, 1], b[rest, 1])
        xx2 = np.minimum(b[i, 2], b[rest, 2])
        yy2 = np.minimum(b[i, 3], b[rest, 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        union = areas[i] + areas[rest] - inter
        iou = np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)
        order = rest[iou <= iou_thr]
    return np.asarray(keep, np.int64)


def grouped_nms(boxes: np.ndarray, scores: np.ndarray, groups: np.ndarray, iou_thr: float,
                max_per_group: int = RUNTIME_MAX_PER_GROUP) -> np.ndarray:
    """Greedy NMS inside groups (boxes of different groups never suppress each other).

    With ``groups`` = 0 for plates and 1 for every other class this is anpr-core
    ``grouped_nms``: suppress when IoU > ``iou_thr``, at most ``max_per_group`` boxes per
    group. With one group per class it is class-aware NMS.

    Returns:
        kept indices by descending score, ties in input order (the runtime's stable sort).
    """
    n = len(boxes)
    if n == 0:
        return np.zeros(0, np.int64)
    groups = np.asarray(groups).reshape(-1)
    if len(groups) != n:
        raise ValueError(f"{len(groups)} group ids for {n} boxes")
    sc = np.asarray(scores)
    kept = [idx[nms(np.asarray(boxes)[idx], sc[idx], iou_thr, max_per_group)]
            for idx in (np.flatnonzero(groups == g) for g in np.unique(groups))]
    out = np.concatenate(kept) if kept else np.zeros(0, np.int64)
    return out[np.lexsort((out, -sc[out]))].astype(np.int64)


def is_runtime_plate(name: str) -> bool:
    """True when the ANPR runtime treats a class of this name as a licence plate.

    anpr-core matches the name ``plate`` exactly, ignoring ASCII case; a class named
    e.g. ``license_plate`` is grouped and thresholded like a vehicle there.
    """
    return str(name).lower() == RUNTIME_PLATE_NAME


def plate_class_ids(names: Mapping[int, str]) -> list[int]:
    """Model class ids the runtime treats as plates (see :func:`is_runtime_plate`)."""
    return sorted(int(k) for k, v in names.items() if is_runtime_plate(v))


def clamp_runtime_conf(conf: float) -> np.float32:
    """A plate / vehicle threshold as the runtime uses it: f32, clamped to 0.01..0.99."""
    lo, hi = RUNTIME_CONF_RANGE
    return np.float32(min(max(np.float32(conf), np.float32(lo)), np.float32(hi)))


def runtime_class_thresholds(names: Mapping[int, str], nc: int, plate_conf: float,
                             vehicle_conf: float) -> np.ndarray:
    """Per-class runtime confidence (f32): ``plate_conf`` for plate classes, else
    ``vehicle_conf``, both clamped like the runtime. Length ``nc``."""
    thr = np.full(max(0, int(nc)), clamp_runtime_conf(vehicle_conf), np.float32)
    for k in plate_class_ids(names):
        if 0 <= k < len(thr):
            thr[k] = clamp_runtime_conf(plate_conf)
    return thr


def decode_detections(output: np.ndarray, nc: int, scale: float, orig_w: int, orig_h: int,
                      conf_thr: float | Sequence[float] | np.ndarray = 0.25,
                      iou_thr: float = 0.45, max_det: int = 300, multi_label: bool = False,
                      nms_mode: str = "class", plate_classes: Iterable[int] = (),
                      end2end: bool = False, max_nms: int = 30000,
                      min_size: float = 1.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decode one image's detector output into frame-pixel detections.

    Candidates (score >= threshold) are mapped to frame pixels, clamped to the frame,
    dropped when narrower or shorter than ``min_size`` pixels or non-finite (as the
    runtime's ``BBox::is_valid``), then suppressed by ``nms_mode``.

    Args:
        output: raw head ``[1, 4+nc, A]`` (also ``[4+nc, A]`` / ``[A, 4+nc]``) or, with
            ``end2end``, ``[1, N, 6]`` rows of ``x1, y1, x2, y2, score, class``.
        nc: number of classes.
        scale: letterbox scale (input pixels per frame pixel, see :func:`letterbox`).
        orig_w, orig_h: frame size; boxes are clamped to it.
        conf_thr: score threshold, scalar or one value per class.
        iou_thr: NMS IoU threshold (suppress when IoU > ``iou_thr``).
        max_det: ``grouped``: boxes kept per group (the runtime keeps 300 per group);
            other modes: boxes kept in total (Ultralytics ``max_det``).
        multi_label: allow several classes per anchor (Ultralytics ``val`` behaviour);
            the default keeps only the best class per anchor like the runtime.
        nms_mode: ``grouped`` (ANPR runtime: ``plate_classes`` against each other only,
            every other class class-agnostically against the rest), ``class`` (per
            class, Ultralytics), ``agnostic`` (all classes together) or ``none``.
            The runtime applies grouped NMS to NMS-free (end2end) outputs as well.
        plate_classes: class ids of the plate group for ``grouped``.
        end2end: the output is an NMS-free head.
        max_nms: cap on candidates entering NMS (highest scores kept).
        min_size: minimum box width and height in frame pixels.

    Returns:
        ``(boxes float32[K, 4] xyxy, scores float32[K], classes int64[K])`` sorted by
        descending score.

    Raises:
        ValueError: on an output shape that does not fit ``nc`` / ``end2end`` or an
            unknown ``nms_mode``.
    """
    if nms_mode not in NMS_MODES:
        raise ValueError(f"nms_mode must be one of {NMS_MODES}, got {nms_mode!r}")
    thr = np.broadcast_to(np.asarray(conf_thr, np.float32), (nc,)).astype(np.float32)
    pred = np.asarray(output, np.float32)
    if pred.ndim == 3:
        if pred.shape[0] != 1:
            raise ValueError(f"batch size must be 1, got output shape {pred.shape}")
        pred = pred[0]
    if pred.ndim != 2:
        raise ValueError(f"unexpected detector output shape {np.shape(output)}")
    empty = (np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, np.int64))
    if end2end:
        if pred.shape[1] != 6:
            raise ValueError(f"end2end output must have 6 values per row, got {pred.shape}")
        cls = pred[:, 5].astype(np.int64)
        valid = (cls >= 0) & (cls < nc)
        pred, cls = pred[valid], cls[valid]
        keep = pred[:, 4] >= thr[cls]
        pred, cls = pred[keep], cls[keep]
        order = np.argsort(-pred[:, 4], kind="stable")[:max_nms]
        boxes = pred[order, :4] / scale
        scores, cls = pred[order, 4], cls[order]
    else:
        width = 4 + nc
        if pred.shape[0] == width and pred.shape[1] != width:
            pred = pred.T
        if pred.shape[1] != width:
            raise ValueError(f"output shape {np.shape(output)} does not match nc={nc}")
        cls_scores = pred[:, 4:]
        if multi_label:
            ai, ci = np.nonzero(cls_scores >= thr[None, :])
            scores = cls_scores[ai, ci]
            cls = ci.astype(np.int64)
            raw = pred[ai, :4]
        else:
            cls = cls_scores.argmax(1)
            scores = cls_scores[np.arange(len(cls)), cls]
            keep = scores >= thr[cls]
            raw, scores, cls = pred[keep, :4], scores[keep], cls[keep].astype(np.int64)
        if scores.size > max_nms:
            top = np.argsort(-scores, kind="stable")[:max_nms]
            raw, scores, cls = raw[top], scores[top], cls[top]
        xy = raw[:, :2]
        half = raw[:, 2:4] * np.float32(0.5)
        boxes = np.concatenate([xy - half, xy + half], axis=1) / np.float32(scale)
    if len(boxes) == 0:
        return empty
    boxes = np.asarray(boxes, np.float32)
    boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, orig_w)
    boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, orig_h)
    ok = (np.isfinite(boxes).all(1) & (boxes[:, 2] - boxes[:, 0] >= min_size)
          & (boxes[:, 3] - boxes[:, 1] >= min_size))
    boxes, scores, cls = boxes[ok], np.asarray(scores, np.float32)[ok], cls[ok]
    if len(boxes) == 0:
        return empty
    if nms_mode == "none":
        keep_idx = np.argsort(-scores, kind="stable")[:max_det]
    elif nms_mode == "agnostic":
        keep_idx = nms(boxes, scores, iou_thr, max_det)
    elif nms_mode == "class":
        keep_idx = grouped_nms(boxes, scores, cls, iou_thr, max_det)[:max_det]
    else:
        plates = np.asarray(sorted({int(c) for c in plate_classes}), np.int64)
        keep_idx = grouped_nms(boxes, scores, np.where(np.isin(cls, plates), 0, 1), iou_thr,
                               max_det)
    return boxes[keep_idx], scores[keep_idx], cls[keep_idx].astype(np.int64)


def runtime_filter(boxes: np.ndarray, scores: np.ndarray, classes: np.ndarray,
                   class_thr: np.ndarray, plate_classes: Iterable[int],
                   iou_thr: float = 0.45) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply the runtime's NMS + thresholds to already-decoded frame-pixel detections.

    Candidates >= the lowest class threshold, grouped NMS (300 per group), then each
    class's own threshold. :func:`runtime_detections` does this on a raw head; this
    variant serves detections that come from elsewhere (Ultralytics ``predict`` on a
    ``.pt`` checkpoint, which has already run its own per-class NMS).
    """
    class_thr = np.asarray(class_thr, np.float32)
    boxes = np.asarray(boxes, np.float32).reshape(-1, 4)
    scores = np.asarray(scores, np.float32).reshape(-1)
    classes = np.asarray(classes, np.int64).reshape(-1)
    if len(boxes) == 0 or len(class_thr) == 0:
        return boxes[:0], scores[:0], classes[:0]
    cls_thr = class_thr[np.clip(classes, 0, len(class_thr) - 1)]
    on = scores >= class_thr.min()
    boxes, scores, classes, cls_thr = boxes[on], scores[on], classes[on], cls_thr[on]
    plates = np.asarray(sorted({int(c) for c in plate_classes}), np.int64)
    keep = grouped_nms(boxes, scores, np.where(np.isin(classes, plates), 0, 1), iou_thr)
    keep = keep[scores[keep] >= cls_thr[keep]]
    return boxes[keep], scores[keep], classes[keep]


def runtime_detections(output: np.ndarray, names: Mapping[int, str], nc: int, scale: float,
                       orig_w: int, orig_h: int, plate_conf: float = 0.35,
                       vehicle_conf: float = 0.40, iou_thr: float = 0.45,
                       end2end: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Detections of one image exactly as the ANPR runtime keeps them.

    anpr-core ``Analyzer::observe_with`` calls ``Detector::detect`` with
    ``min(plate_conf, vehicle_conf)`` (both clamped to 0.01..0.99): best class per anchor,
    boxes clamped to the frame and dropped below 1 px, grouped NMS (class ``plate`` vs
    every other class, class-agnostic among those, IoU > ``iou_thr``, 300 per group);
    afterwards plates need ``plate_conf`` and every other class ``vehicle_conf``.
    ``multi_label`` / class-aware NMS settings used for mAP never apply here.

    Returns:
        ``(boxes, scores, classes)`` like :func:`decode_detections`.
    """
    thr = runtime_class_thresholds(names, nc, plate_conf, vehicle_conf)
    plates = plate_class_ids(names)
    if len(thr) == 0:
        return (np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, np.int64))
    b, s, c = decode_detections(output, nc, scale, orig_w, orig_h, thr.min(), iou_thr,
                                RUNTIME_MAX_PER_GROUP, False, "grouped", plates, end2end,
                                max_nms=sys.maxsize)
    keep = s >= thr[c]
    return b[keep], s[keep], c[keep]


# --------------------------------------------------------------------------- #
# misc
# --------------------------------------------------------------------------- #
def cpu_name() -> str:
    """Human-readable CPU / board name (Windows registry, /proc on Linux, Pi model)."""
    if sys.platform == "win32":
        try:
            import winreg

            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
        except OSError:
            pass
    for path, keys in (("/proc/device-tree/model", None),
                       ("/proc/cpuinfo", ("model name", "Model", "Hardware"))):
        try:
            text = Path(path).read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if keys is None:
            name = text.strip("\x00 \n")
            if name:
                return name
            continue
        for line in text.splitlines():
            k, _, v = line.partition(":")
            if k.strip() in keys and v.strip():
                return v.strip()
    return platform.processor() or platform.machine() or "unknown"


def timing_stats(values_ms: Iterable[float]) -> dict[str, float | int | None]:
    """``{n, mean, p50, p95, min, max}`` of a list of millisecond timings."""
    arr = np.asarray(list(values_ms), np.float64)
    if arr.size == 0:
        return {"n": 0, "mean": None, "p50": None, "p95": None, "min": None, "max": None}
    return {
        "n": int(arr.size),
        "mean": round(float(arr.mean()), 3),
        "p50": round(float(np.percentile(arr, 50)), 3),
        "p95": round(float(np.percentile(arr, 95)), 3),
        "min": round(float(arr.min()), 3),
        "max": round(float(arr.max()), 3),
    }


def unique_names(names: Sequence[str]) -> list[str]:
    """Make labels unique, in order: repeated names get ``_2``, ``_3``... suffixes."""
    used: set[str] = set()
    out = []
    for name in names:
        cand, k = name, 1
        while cand in used:
            k += 1
            cand = f"{name}_{k}"
        used.add(cand)
        out.append(cand)
    return out


def session_runner(session, input_name: str, inputs: Sequence[Any],
                   prepare: Callable[[Any], np.ndarray] | None = None,
                   label: str = "model") -> Callable[[int], float]:
    """Return ``run(i) -> ms``: one timed ``session.run`` on ``inputs[i]``.

    ``prepare`` (e.g. uint8 canvas -> float tensor) runs before the clock starts, so
    only inference is timed. Kept small so many prepared inputs fit in memory. ONNX
    Runtime failures are raised as :class:`ToolError` naming ``label``.
    """
    def run(i: int) -> float:
        x = inputs[i] if prepare is None else prepare(inputs[i])
        t0 = time.perf_counter()
        run_session(session, {input_name: x}, label)
        return (time.perf_counter() - t0) * 1e3
    return run


def interleaved_latency(runners: Mapping[str, Callable[[int], float]], n_inputs: int,
                        block: int = 10, rounds: int = 1) -> dict[str, dict[str, Any]]:
    """Inference latency of several models measured in rotating blocks.

    Inputs are processed in blocks of ``block``. Within a block every model first runs
    once untimed (absorbing cache refill and the previous session's spinning thread
    pool), then times each input of the block. The model order rotates from block to
    block (and round to round), so drifts in background CPU load (training jobs,
    thermal limits) affect all models alike: the fair way to compare models on a busy
    host. Sequential per-model passes are not comparable there (the same model measured
    36 ms in one pass and 50 ms in another on the development laptop).

    Args:
        runners: ``name -> run(i) -> ms`` (see :func:`session_runner`).
        n_inputs: inputs ``0 .. n_inputs-1`` are used.
        block: inputs per block (>= 1).
        rounds: passes over all inputs.

    Returns:
        ``name -> timing_stats`` (``n == n_inputs * rounds``).
    """
    if block < 1 or rounds < 1:
        raise ValueError("block and rounds must be >= 1")
    names = list(runners)
    times: dict[str, list[float]] = {n: [] for n in names}
    if not names or n_inputs <= 0:
        return {n: timing_stats([]) for n in names}
    k = 0
    for _ in range(rounds):
        for start in range(0, n_inputs, block):
            idx = range(start, min(n_inputs, start + block))
            shift = k % len(names)
            k += 1
            for name in names[shift:] + names[:shift]:
                run = runners[name]
                run(idx[0])  # untimed switch-over run
                times[name].extend(run(i) for i in idx)
    return {n: timing_stats(v) for n, v in times.items()}


def portable_path(value: str | Path, root: Path = REPO_ROOT) -> str:
    """A path safe to ship inside model metadata (sidecars, manifests).

    Absolute paths inside ``root`` become ``root``-relative POSIX paths, other absolute
    paths are reduced to their file name (local folders and the account name never
    leave the machine), relative paths are kept (as POSIX).
    """
    text = str(value)
    if not text:
        return text
    p = Path(text)
    if not p.is_absolute():
        return p.as_posix()
    try:
        return p.resolve().relative_to(root.resolve()).as_posix()
    except (ValueError, OSError):
        return p.name


def scrub_local_paths(text: str, root: Path = REPO_ROOT) -> str:
    """Strip local folder prefixes from free text that ships with a model.

    ``root`` (the repository) followed by a separator is removed, which leaves
    repository-relative paths, and ``root`` alone becomes ``.``; the home directory
    (it contains the account name) becomes ``~``. Matching ignores case and slash
    direction, and only whole path components match (``<root>-old`` is left alone,
    apart from its home prefix). Other text is unchanged.
    """
    out = str(text)
    sep = r"[\\/]+"
    for base, inside, bare in ((root, "", "."), (Path.home(), "~/", "~")):
        try:
            base_text = str(base.resolve())
        except OSError:
            base_text = str(base)
        parts = [p for p in re.split(r"[\\/]+", base_text) if p]
        if len(parts) < 2:  # never strip a bare drive or "/"
            continue
        pattern = (sep if base_text[:1] in "\\/" else "") + sep.join(map(re.escape, parts))
        out = re.sub(pattern + sep, lambda _m, r=inside: r, out, flags=re.IGNORECASE)
        out = re.sub(pattern + r"(?![\w.\-])", lambda _m, r=bare: r, out, flags=re.IGNORECASE)
    return out


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    """Hex SHA-256 of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"not JSON serialisable: {type(obj).__name__}")


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def write_json(path: str | Path, obj: Any) -> None:
    """Atomically write ``obj`` as pretty UTF-8 JSON (numpy values allowed)."""
    data = json.dumps(obj, indent=2, ensure_ascii=False, default=_json_default) + "\n"
    _atomic_write(Path(path), data.encode("utf-8"))


def write_text(path: str | Path, text: str) -> None:
    """Atomically write UTF-8 text."""
    _atomic_write(Path(path), text.encode("utf-8"))


def fmt(value: Any, digits: int = 3) -> str:
    """Format a number for markdown tables (``-`` for missing)."""
    if value is None:
        return "-"
    if isinstance(value, float):
        if math.isnan(value):
            return "-"
        return f"{value:.{digits}f}"
    return str(value)


def markdown_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    """Render a GitHub-flavoured markdown table."""
    def cell(v: Any) -> str:
        return (v if isinstance(v, str) else fmt(v)).replace("|", "\\|")
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    for r in rows:
        out.append("| " + " | ".join(cell(v) for v in r) + " |")
    return "\n".join(out)
