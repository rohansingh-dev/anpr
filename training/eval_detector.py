#!/usr/bin/env python
"""Evaluate ONNX / Ultralytics ``.pt`` detectors on a YOLO-format validation split.

Every model sees the same images. ONNX models get the runtime's preprocessing (RGB,
top-left letterbox with the anpr-core geometry, pad 114, /255; resize with OpenCV
bilinear, which the runtime's resizer follows closely but not bit for bit) and two
decodes of the same raw output:

* the **runtime decode** (``tooling_common.runtime_detections``, a port of anpr-core
  ``Detector::detect`` + ``grouped_nms`` + the thresholds of ``Analyzer``): best class
  per anchor, candidates >= min(plate, vehicle conf), grouped NMS (``plate`` only
  against plates, every other class class-agnostically against each other, IoU >
  ``--iou``, 300 per group), then ``--plate-conf`` for the class named ``plate`` and
  ``--vehicle-conf`` for every other class. Precision / recall / F1 and the size
  recall table always come from it, whatever ``--nms`` / ``--multi-label`` say;
* the **mAP decode**: candidates >= ``--conf`` (0.001), NMS by ``--nms`` (default
  ``grouped`` like the runtime; ``class`` = Ultralytics-style per-class NMS),
  optionally ``--multi-label``.

Reported per model:

* per-class AP50 and AP50-95 (COCO definition: score-ordered greedy matching,
  IoU 0.50:0.05:0.95, 101-point interpolated precision), mAP over classes;
* precision / recall / F1 at the runtime operating point, plus recall by
  ground-truth height in network-input pixels (how small plates suffer at low sizes).
  The overall precision counts false positives of every evaluated class, including
  classes without ground truth in the subset;
* CPU latency (batch 1, ``--threads`` intra-op threads): preprocess, inference and
  postprocess at the runtime threshold, mean / p50 / p95; optional ``--latency-threads``
  sweeps (e.g. 1 2 4 to plan Raspberry Pi deployments);
* with two or more ONNX models, an interleaved inference benchmark (``--bench-n``
  images, model order rotating per block) whose numbers stay comparable while other
  jobs load the CPU. Prefer it for model-vs-model latency on a shared host.

Ultralytics ``val`` is deliberately not used: it letterboxes centred, uses multi-label
NMS and writes ``*.cache`` files next to the dataset labels. ``.pt`` checkpoints run
through ``YOLO.predict`` (Ultralytics letterbox and per-class NMS); grouped NMS and
the runtime thresholds are applied on top, which approximates the runtime decode.

Examples::

    python training/eval_detector.py \\
        --models models/anpr_det_s_640.onnx models/anpr_det_s_416_int8.onnx \\
        --data datasets/typed/typed.yaml --n 500 \\
        --threads 4 --latency-threads 1 2 4 \\
        --out-json eval/det.json --out-md eval/det.md

    # a 9-class unified model on a 2-class (plate / vehicle) split: vehicle types are
    # merged into "vehicle" automatically
    python training/eval_detector.py --models anpr_det_s_640.onnx \\
        --data path/to/plate_vehicle.yaml

Dataset sources: image folders, list files (one image path per line) or an Ultralytics
data ``.yaml`` (its ``val`` split and ``names``). Labels follow Ultralytics conventions
(``images/`` -> ``labels/`` swap, else ``<image>.txt`` next to the image) unless
``--labels-dir`` is given. Images without a label file count as background.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import logging
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tooling_common import (  # noqa: E402
    LETTERBOX_PAD, NMS_MODES, RUNTIME_MAX_PER_GROUP, ToolError, box_iou,
    collect_image_paths, configure_logging, cpu_name, cpu_only_environment,
    create_cpu_session, decode_detections, fmt, grouped_nms, interleaved_latency,
    is_runtime_plate, letterbox, markdown_table, parse_names, plate_class_ids, read_image,
    read_yolo_labels, run_session, runtime_class_thresholds, runtime_detections,
    runtime_filter, sample_items, session_metadata, session_runner, timing_stats,
    to_input_tensor, unique_names, write_json, write_text, yolo_label_path,
)

LOG = logging.getLogger("anpr.eval_det")

SCHEMA = "anpr.det-eval/v1"
#: COCO IoU thresholds 0.50:0.05:0.95.
IOU_THRESHOLDS = np.round(np.linspace(0.5, 0.95, 10), 2)
#: COCO recall sampling points.
RECALL_POINTS = np.linspace(0.0, 1.0, 101)
#: Vehicle classes of the unified detector; merged into "vehicle" on 2-class splits.
VEHICLE_TYPES = frozenset({"car", "motorcycle", "auto_rickshaw", "tempo", "truck", "bus",
                           "bicycle", "tractor", "van", "motorbike", "scooter", "jeep",
                           "pickup", "minibus", "lcv", "e_rickshaw"})
#: GT height buckets (network-input pixels) for the size-recall table.
SIZE_BUCKETS = ((0.0, 8.0, "<8px"), (8.0, 16.0, "8-16px"), (16.0, 32.0, "16-32px"),
                (32.0, float("inf"), ">=32px"))


# --------------------------------------------------------------------------- #
# metrics (pure numpy; unit-tested)
# --------------------------------------------------------------------------- #
def match_image(pred_boxes: np.ndarray, pred_scores: np.ndarray, pred_cls: np.ndarray,
                gt_boxes: np.ndarray, gt_cls: np.ndarray,
                iou_thrs: Sequence[float] = tuple(IOU_THRESHOLDS)) -> tuple[np.ndarray, np.ndarray]:
    """COCO matching of one image's predictions to its ground truth.

    Predictions are visited in descending score order; each takes the unmatched
    same-class ground-truth box with the highest IoU, if that IoU >= threshold.

    Returns:
        ``(tp bool[P, T], gt_matched bool[G, T])`` for the ``T`` IoU thresholds.
    """
    n_p, n_g, n_t = len(pred_boxes), len(gt_boxes), len(iou_thrs)
    tp = np.zeros((n_p, n_t), bool)
    gt_hit = np.zeros((n_g, n_t), bool)
    if n_p == 0 or n_g == 0:
        return tp, gt_hit
    iou = box_iou(pred_boxes, gt_boxes)
    iou[np.asarray(pred_cls)[:, None] != np.asarray(gt_cls)[None, :]] = -1.0
    order = np.argsort(-np.asarray(pred_scores), kind="mergesort")
    for ti, thr in enumerate(iou_thrs):
        used = gt_hit[:, ti]
        for p in order:
            cand = np.where(used, -1.0, iou[p])
            g = int(np.argmax(cand))
            if cand[g] >= thr - 1e-12:
                used[g] = True
                tp[p, ti] = True
    return tp, gt_hit


def coco_ap(tp: np.ndarray, scores: np.ndarray, n_gt: int) -> np.ndarray:
    """COCO 101-point interpolated AP per IoU threshold.

    Args:
        tp: bool ``[N, T]`` true-positive flags of all predictions of one class.
        scores: ``[N]`` confidences.
        n_gt: number of ground-truth boxes of the class.

    Returns:
        float ``[T]`` AP values; ``nan`` when ``n_gt == 0`` (undefined, as COCO's -1).
    """
    tp = np.asarray(tp, bool).reshape(len(scores), -1) if len(scores) else np.asarray(tp, bool)
    n_t = tp.shape[1] if tp.ndim == 2 and tp.shape[1] else len(IOU_THRESHOLDS)
    if n_gt <= 0:
        return np.full(n_t, np.nan)
    if len(scores) == 0:
        return np.zeros(n_t)
    order = np.argsort(-np.asarray(scores), kind="mergesort")
    tps = tp[order]
    tpc = np.cumsum(tps, axis=0, dtype=np.float64)
    fpc = np.cumsum(~tps, axis=0, dtype=np.float64)
    ap = np.zeros(n_t)
    for t in range(n_t):
        rc = tpc[:, t] / n_gt
        pr = tpc[:, t] / (tpc[:, t] + fpc[:, t] + np.spacing(1))
        pr = np.maximum.accumulate(pr[::-1])[::-1]  # precision envelope
        idx = np.searchsorted(rc, RECALL_POINTS, side="left")
        q = np.zeros(len(RECALL_POINTS))
        ok = idx < len(pr)
        q[ok] = pr[idx[ok]]
        ap[t] = q.mean()
    return ap


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #
@dataclass
class Sample:
    """One evaluation image with its ground truth (dataset class ids, frame pixels)."""

    path: Path
    width: int
    height: int
    gt_cls: np.ndarray
    gt_boxes: np.ndarray


@dataclass
class Dataset:
    """Evaluation images plus dataset-level facts."""

    samples: list[Sample]
    names: dict[int, str]
    sources: list[str]
    missing_labels: int = 0
    bad_label_rows: int = 0
    unreadable: list[str] = field(default_factory=list)


def _load_yaml_split(path: Path) -> tuple[list[str], dict[int, str]]:
    import yaml

    try:
        cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError) as exc:
        raise ToolError(f"cannot read data yaml {path}: {exc}") from exc
    if not isinstance(cfg, dict) or "val" not in cfg:
        raise ToolError(f"data yaml {path} has no 'val' entry")
    root = Path(str(cfg.get("path") or path.parent))
    if not root.is_absolute():
        root = (path.parent / root).resolve()
    vals = cfg["val"] if isinstance(cfg["val"], list) else [cfg["val"]]
    srcs = []
    for v in vals:
        p = Path(str(v))
        srcs.append(str(p if p.is_absolute() else root / p))
    return srcs, parse_names(cfg.get("names"))


def load_dataset(sources: Sequence[str], n: int, seed: int, labels_dir: Path | None,
                 names: dict[int, str]) -> Dataset:
    """Resolve sources, sample ``n`` images and read their labels."""
    srcs: list[str] = []
    yaml_names: dict[int, str] = {}
    for s in sources:
        if Path(s).suffix.lower() in (".yaml", ".yml"):
            extra, nm = _load_yaml_split(Path(s))
            srcs.extend(extra)
            yaml_names = yaml_names or nm
        else:
            srcs.append(s)
    paths = sample_items(collect_image_paths(srcs), n, seed)
    ds = Dataset([], names or yaml_names, srcs)
    for p in paths:
        img = read_image(p, "rgb")
        if img is None:
            ds.unreadable.append(str(p))
            continue
        h, w = img.shape[:2]
        lp = yolo_label_path(p, labels_dir)
        if not lp.exists():
            ds.missing_labels += 1
        cls, boxes, bad = read_yolo_labels(lp, w, h)
        ds.bad_label_rows += bad
        ds.samples.append(Sample(p, w, h, cls, boxes))
    if not ds.samples:
        raise ToolError("no readable evaluation images")
    if ds.unreadable:
        LOG.warning("%d unreadable image(s) skipped", len(ds.unreadable))
    if ds.missing_labels:
        LOG.warning("%d image(s) have no label file (treated as background)", ds.missing_labels)
    if ds.bad_label_rows:
        LOG.warning("%d malformed label row(s) ignored", ds.bad_label_rows)
    return ds


# --------------------------------------------------------------------------- #
# models
# --------------------------------------------------------------------------- #
@dataclass
class Detections:
    """Predictions of one image: boxes in frame pixels, model class ids."""

    boxes: np.ndarray
    scores: np.ndarray
    model_cls: np.ndarray
    scale: float


class OnnxDetector:
    """ONNX detector with the runtime's preprocessing and head interpretation.

    Raises ``ToolError`` at load when the model cannot be one the runtime understands:
    non-square input, an output that is not ``[1, C, N]``, or class-name metadata that
    does not match the number of score rows of a raw head.
    """

    def __init__(self, path: Path, threads: int, opt_level: str, interp: str,
                 imgsz: int | None = None) -> None:
        self.path = path
        self.session = create_cpu_session(path, threads, opt_level)
        self.meta = session_metadata(self.session)
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        shape = list(inp.shape)
        if len(shape) != 4:
            raise ToolError(f"{path.name}: expected a 4-D NCHW image input, got {shape}")
        static = isinstance(shape[2], int) and isinstance(shape[3], int)
        if static and shape[2] != shape[3]:
            raise ToolError(f"{path.name}: only square inputs are supported, got {shape}")
        self.imgsz = int(shape[2]) if static else int(imgsz or 640)
        if self.imgsz < 1:
            raise ToolError(f"{path.name}: invalid input size {self.imgsz}")
        self.interp = interp
        out_shape = list(self.session.get_outputs()[0].shape)
        if len(out_shape) != 3 or not all(isinstance(d, int) and d > 0 for d in out_shape):
            # dynamic output dims: learn the real shape from one inference on a blank canvas
            blank = np.full((self.imgsz, self.imgsz, 3), LETTERBOX_PAD, np.uint8)
            probe = run_session(self.session, {self.input_name: to_input_tensor(blank)},
                                path.name)[0]
            out_shape = list(np.shape(probe))
        if len(out_shape) != 3 or out_shape[0] != 1:
            raise ToolError(f"{path.name}: expected a [1, C, N] detector output, got {out_shape}")
        names = parse_names(self.meta.get("names"))
        # anpr-core: NMS-free when the metadata says so or the output looks like [1, K, 6]
        self.end2end = str(self.meta.get("end2end", "")).lower() == "true" or (
            out_shape[2] == 6 and out_shape[1] != 6 and out_shape[1] <= 1000)
        if self.end2end:
            if out_shape[2] != 6:
                raise ToolError(f"{path.name}: end2end metadata but output {out_shape} is not "
                                f"[1, K, 6]")
            if not names:
                raise ToolError(f"{path.name}: NMS-free output without class names in metadata")
            nc = max(names) + 1
        else:
            nc = int(out_shape[1]) - 4
            if nc < 1:
                raise ToolError(f"{path.name}: cannot infer class count from output {out_shape}")
            if names and max(names) + 1 != nc:
                raise ToolError(f"{path.name}: metadata names {sorted(names.values())} give "
                                f"{max(names) + 1} classes but the output {out_shape} has "
                                f"{nc} score rows")
        if nc < 1 or min(names, default=0) < 0:
            raise ToolError(f"{path.name}: invalid class ids in metadata names {names}")
        self.names = {i: names.get(i, str(i)) for i in range(nc)}
        self.nc = nc
        self.precision = self.meta.get("anpr_precision") or _guess_precision(path)

    def warmup(self, img: np.ndarray, n: int) -> None:
        """Run ``n`` untimed inferences (allocator / thread-pool warm-up)."""
        canvas, _ = letterbox(img, self.imgsz, LETTERBOX_PAD, self.interp)
        x = to_input_tensor(canvas)
        for _ in range(max(0, n)):
            run_session(self.session, {self.input_name: x}, self.path.name)

    def infer(self, img: np.ndarray) -> tuple[np.ndarray, float, float, float]:
        """Returns ``(raw_output, scale, pre_ms, infer_ms)``."""
        t0 = time.perf_counter()
        canvas, scale = letterbox(img, self.imgsz, LETTERBOX_PAD, self.interp)
        x = to_input_tensor(canvas)
        t1 = time.perf_counter()
        out = run_session(self.session, {self.input_name: x}, self.path.name)[0]
        t2 = time.perf_counter()
        return np.asarray(out), scale, (t1 - t0) * 1e3, (t2 - t1) * 1e3


class PtDetector:
    """Ultralytics ``.pt`` checkpoint via ``YOLO.predict`` (Ultralytics letterbox)."""

    def __init__(self, path: Path, imgsz: int | None, device: str) -> None:
        from ultralytics import YOLO

        try:
            self.yolo = YOLO(str(path), task="detect")
        except Exception as exc:
            raise ToolError(f"cannot load {path}: {exc}") from exc
        self.path = path
        self.names = parse_names(getattr(self.yolo, "names", None))
        self.nc = len(self.names)
        ckpt = getattr(self.yolo, "ckpt", None) or {}
        train_sz = (ckpt.get("train_args", {}) or {}).get("imgsz", 640)
        self.imgsz = int(imgsz or (train_sz if isinstance(train_sz, int) else 640))
        self.device = device
        self.precision = "fp32 (torch)"
        self.end2end = False

    def predict(self, img_rgb: np.ndarray, conf: float, iou: float, max_det: int,
                agnostic: bool) -> tuple[Detections, dict[str, float]]:
        """Detections in frame pixels plus Ultralytics' own speed breakdown."""
        bgr = np.ascontiguousarray(img_rgb[:, :, ::-1])
        try:
            res = self.yolo.predict(bgr, imgsz=self.imgsz, conf=conf, iou=iou, max_det=max_det,
                                    agnostic_nms=agnostic, device=self.device,
                                    verbose=False)[0]
        except Exception as exc:  # torch / ultralytics raise many exception types
            raise ToolError(f"{self.path.name}: Ultralytics predict failed: {exc}") from exc
        b = res.boxes
        dets = Detections(b.xyxy.cpu().numpy().astype(np.float32),
                          b.conf.cpu().numpy().astype(np.float32),
                          b.cls.cpu().numpy().astype(np.int64), self.imgsz / max(img_rgb.shape[:2]))
        return dets, dict(res.speed or {})


def _guess_precision(path: Path) -> str:
    stem = path.stem.lower()
    for tag in ("int8", "fp16", "uint8", "qdq"):
        if tag in stem:
            return tag
    return "fp32"


def class_mapping(model_names: dict[int, str], ds_names: dict[int, str]) -> dict[int, int]:
    """Model class id -> dataset class id (missing = dropped).

    Same names map directly; vehicle types (car, truck, ...) map to a dataset class
    named "vehicle" when the dataset has no class of that exact name.
    """
    if not ds_names:
        return {i: i for i in model_names}
    by_name = {v.strip().lower(): k for k, v in ds_names.items()}
    out: dict[int, int] = {}
    for mid, mname in model_names.items():
        key = mname.strip().lower()
        if key in by_name:
            out[mid] = by_name[key]
        elif key in VEHICLE_TYPES and "vehicle" in by_name:
            out[mid] = by_name["vehicle"]
        elif "plate" in key and "plate" in by_name:
            out[mid] = by_name["plate"]
    return out


def runtime_thresholds(model_names: dict[int, str], plate_conf: float,
                       vehicle_conf: float) -> np.ndarray:
    """Per model-class runtime confidence (f32): ``plate_conf`` for the class the runtime
    treats as a plate (named ``plate``), ``vehicle_conf`` for every other class, both
    clamped to 0.01..0.99 like anpr-core."""
    nc = max(model_names) + 1 if model_names else 0
    return runtime_class_thresholds(model_names, nc, plate_conf, vehicle_conf)


def warn_plate_like_names(label: str, names: dict[int, str]) -> list[str]:
    """Log (and return) class names that look like plates but are not named ``plate``:
    the runtime groups and thresholds them as vehicles."""
    odd = [v for v in names.values() if "plate" in v.lower() and not is_runtime_plate(v)]
    if odd:
        LOG.warning("%s: class(es) %s look like plates, but the ANPR runtime only treats a "
                    "class named 'plate' as a plate; the runtime decode groups and "
                    "thresholds them as vehicles", label, odd)
    return odd


# --------------------------------------------------------------------------- #
# evaluation
# --------------------------------------------------------------------------- #
def _mapped(d: Detections, cmap: dict[int, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray,
                                                            np.ndarray]:
    """``(boxes, scores, model classes, dataset classes)`` of the mapped detections."""
    keep = np.array([int(c) in cmap for c in d.model_cls], bool).reshape(-1)
    mcls = d.model_cls[keep]
    return (d.boxes[keep], d.scores[keep], mcls,
            np.array([cmap[int(c)] for c in mcls], np.int64))


def evaluate_predictions(ds: Dataset, preds: list[Detections], cmap: dict[int, int],
                         rt_thr: np.ndarray,
                         rt_preds: list[Detections] | None = None) -> dict[str, Any]:
    """AP, P/R at the runtime operating point and size-bucket recall for one model.

    Args:
        ds: evaluation images with ground truth.
        preds: mAP-decode detections per image (low threshold, any NMS mode).
        cmap: model class id -> dataset class id (unmapped classes are ignored).
        rt_thr: per model-class runtime thresholds (reported; also used to threshold
            ``preds`` when ``rt_preds`` is not given).
        rt_preds: runtime-decode detections per image (already thresholded, see
            ``tooling_common.runtime_detections``). P/R, F1 and the size recall come from
            them; without them ``preds`` above ``rt_thr`` stand in (approximation).

    The overall ``precision_at_rt`` sums true and false positives over every evaluated
    class, including classes without ground truth in ``ds``; ``recall_at_rt`` divides by
    all ground-truth instances.
    """
    if rt_preds is not None and len(rt_preds) != len(preds):
        raise ValueError(f"{len(rt_preds)} runtime predictions for {len(preds)} images")
    n_cls = max(ds.names) + 1 if ds.names else 1 + max(
        [int(c) for s in ds.samples for c in s.gt_cls] + list(cmap.values()) + [0])
    tps, scores, pcls = [], [], []
    rt_tp = np.zeros(n_cls, np.int64)
    rt_fp = np.zeros(n_cls, np.int64)
    n_gt = np.zeros(n_cls, np.int64)
    n_img = np.zeros(n_cls, np.int64)
    size_hit = {c: np.zeros(len(SIZE_BUCKETS), np.int64) for c in range(n_cls)}
    size_tot = {c: np.zeros(len(SIZE_BUCKETS), np.int64) for c in range(n_cls)}
    for i, (s, d) in enumerate(zip(ds.samples, preds)):
        boxes, sc, mcls, dcls = _mapped(d, cmap)
        gcls = s.gt_cls.astype(np.int64)
        for c in np.unique(gcls):
            if 0 <= c < n_cls:
                n_gt[c] += int((gcls == c).sum())
                n_img[c] += 1
        tp, _ = match_image(boxes, sc, dcls, s.gt_boxes, gcls)
        tps.append(tp)
        scores.append(sc)
        pcls.append(dcls)
        # runtime operating point
        if rt_preds is None:
            on = sc >= (rt_thr[mcls] if len(mcls) else np.zeros(0, np.float32))
            rb, rs, rc = boxes[on], sc[on], dcls[on]
        else:
            rb, rs, _, rc = _mapped(rt_preds[i], cmap)
        rtp, gt_hit = match_image(rb, rs, rc, s.gt_boxes, gcls, (0.5,))
        for c in range(n_cls):
            sel = rc == c
            rt_tp[c] += int(rtp[sel, 0].sum())
            rt_fp[c] += int((~rtp[sel, 0]).sum())
        heights = (s.gt_boxes[:, 3] - s.gt_boxes[:, 1]) * d.scale if len(gcls) else np.zeros(0)
        for g, (c, h) in enumerate(zip(gcls, heights)):
            if not 0 <= c < n_cls:
                continue
            b = next(i for i, (lo, hi, _) in enumerate(SIZE_BUCKETS) if lo <= h < hi)
            size_tot[int(c)][b] += 1
            size_hit[int(c)][b] += int(gt_hit[g, 0])
    tp_all = np.concatenate(tps) if tps else np.zeros((0, len(IOU_THRESHOLDS)), bool)
    sc_all = np.concatenate(scores) if scores else np.zeros(0, np.float32)
    cl_all = np.concatenate(pcls) if pcls else np.zeros(0, np.int64)
    classes = []
    for c in range(n_cls):
        m = cl_all == c
        ap = coco_ap(tp_all[m], sc_all[m], int(n_gt[c]))
        tp_c, fp_c = int(rt_tp[c]), int(rt_fp[c])
        prec = tp_c / (tp_c + fp_c) if tp_c + fp_c else None
        rec = tp_c / int(n_gt[c]) if n_gt[c] else None
        f1 = (2 * prec * rec / (prec + rec)) if prec and rec else (0.0 if prec is not None
                                                                   and rec is not None else None)
        model_ids = [k for k, v in cmap.items() if v == c]
        classes.append({
            "id": c,
            "name": ds.names.get(c, str(c)),
            "images": int(n_img[c]),
            "instances": int(n_gt[c]),
            "predictions": int(m.sum()),
            "ap50": None if np.isnan(ap[0]) else round(float(ap[0]), 4),
            "ap50_95": None if np.isnan(ap).all() else round(float(np.nanmean(ap)), 4),
            "runtime_conf": sorted({round(float(rt_thr[k]), 3) for k in model_ids
                                    if k < len(rt_thr)}),
            "tp": tp_c, "fp": fp_c, "fn": int(n_gt[c]) - tp_c,
            "precision": None if prec is None else round(prec, 4),
            "recall": None if rec is None else round(rec, 4),
            "f1": None if f1 is None else round(f1, 4),
            "recall_by_input_height": {
                label: (None if size_tot[c][i] == 0 else
                        {"recall": round(size_hit[c][i] / size_tot[c][i], 4),
                         "instances": int(size_tot[c][i])})
                for i, (_, _, label) in enumerate(SIZE_BUCKETS)},
        })
    scored = [c for c in classes if c["ap50"] is not None]
    # every false positive counts, also those of classes absent from this subset
    tp_sum = sum(c["tp"] for c in classes)
    fp_sum = sum(c["fp"] for c in classes)
    gt_sum = sum(c["instances"] for c in classes)
    return {
        "map50": round(float(np.mean([c["ap50"] for c in scored])), 4) if scored else None,
        "map50_95": round(float(np.mean([c["ap50_95"] for c in scored])), 4) if scored else None,
        "precision_at_rt": round(tp_sum / (tp_sum + fp_sum), 4) if tp_sum + fp_sum else None,
        "recall_at_rt": round(tp_sum / gt_sum, 4) if gt_sum else None,
        "classes": classes,
    }


def run_onnx_model(path: Path, ds: Dataset, args: argparse.Namespace) -> dict[str, Any]:
    """Accuracy + latency pass of one ONNX model."""
    det = OnnxDetector(path, args.threads, args.opt_level, args.interp, args.imgsz)
    cmap = class_mapping(det.names, ds.names)
    rt_thr = runtime_thresholds(det.names, args.plate_conf, args.vehicle_conf)
    plate_ids = plate_class_ids(det.names)
    warn_plate_like_names(path.name, det.names)
    LOG.info("%s: imgsz %d, %d classes %s, precision %s%s", path.name, det.imgsz, det.nc,
             list(det.names.values()), det.precision, ", NMS-free head" if det.end2end else "")
    first = read_image(ds.samples[0].path, "rgb")
    if first is not None:
        det.warmup(first, args.warmup)
    empty = Detections(np.zeros((0, 4), np.float32), np.zeros(0, np.float32),
                       np.zeros(0, np.int64), 1.0)
    preds: list[Detections] = []
    rt_preds: list[Detections] = []
    pre_ms, inf_ms, post_ms, tot_ms = [], [], [], []
    failed = 0
    for i, s in enumerate(ds.samples):
        img = read_image(s.path, "rgb")
        if img is None:
            failed += 1
            preds.append(empty)
            rt_preds.append(empty)
            continue
        out, scale, t_pre, t_inf = det.infer(img)
        try:
            t0 = time.perf_counter()  # the runtime decode is what production pays
            rb, rs, rc = runtime_detections(out, det.names, det.nc, scale, s.width, s.height,
                                            args.plate_conf, args.vehicle_conf, args.iou,
                                            det.end2end)
            t_post = (time.perf_counter() - t0) * 1e3
            b, sc, c = decode_detections(out, det.nc, scale, s.width, s.height, args.conf,
                                         args.iou, args.max_det, args.multi_label, args.nms,
                                         plate_ids, det.end2end)
        except ValueError as exc:  # output shape changed (dynamic export) or bad head
            raise ToolError(f"{path.name}: cannot decode the output of {s.path.name}: "
                            f"{exc}") from exc
        preds.append(Detections(b, sc, c, scale))
        rt_preds.append(Detections(rb, rs, rc, scale))
        pre_ms.append(t_pre)
        inf_ms.append(t_inf)
        post_ms.append(t_post)
        tot_ms.append(t_pre + t_inf + t_post)
        if args.verbose and (i + 1) % 50 == 0:
            LOG.debug("  %d/%d", i + 1, len(ds.samples))
    res = evaluate_predictions(ds, preds, cmap, rt_thr, rt_preds)
    sweep = []
    for th in args.latency_threads or []:
        sweep.append({"threads": th, "infer": latency_only(path, ds, th, args, det.imgsz)})
    return {
        "model": str(path),
        "file": path.name,
        "format": "onnx",
        "precision": det.precision,
        "imgsz": det.imgsz,
        "bytes": path.stat().st_size,
        "names": {str(k): v for k, v in det.names.items()},
        "class_map": {det.names[k]: ds.names.get(v, str(v)) for k, v in cmap.items()},
        "end2end": det.end2end,
        "failed_images": failed,
        **res,
        "decode_note": "runtime decode: best class per anchor, grouped NMS (plate vs other "
                       "classes), per-class thresholds after NMS (anpr-core)",
        "latency_ms": {"threads": args.threads, "pre": timing_stats(pre_ms),
                       "infer": timing_stats(inf_ms), "post": timing_stats(post_ms),
                       "total": timing_stats(tot_ms)},
        "latency_sweep": sweep,
    }


def latency_only(path: Path, ds: Dataset, threads: int, args: argparse.Namespace,
                 imgsz: int) -> dict[str, Any]:
    """Inference-only latency at a given thread count (first ``--latency-n`` images)."""
    sess = OnnxDetector(path, threads, args.opt_level, args.interp, imgsz)
    xs = []
    for s in ds.samples[: max(1, args.latency_n)]:
        img = read_image(s.path, "rgb")
        if img is not None:
            canvas, _ = letterbox(img, sess.imgsz, LETTERBOX_PAD, args.interp)
            xs.append(to_input_tensor(canvas))
    if not xs:
        return timing_stats([])
    run = session_runner(sess.session, sess.input_name, xs, label=path.name)
    for _ in range(max(1, args.warmup)):
        run(0)
    return timing_stats([run(i) for i in range(len(xs))])


def bench_onnx_models(paths: Sequence[Path], labels: Sequence[str], ds: Dataset,
                      args: argparse.Namespace) -> dict[str, Any]:
    """Interleaved inference-only latency of ONNX detectors on the first ``--bench-n``
    images (see :func:`tooling_common.interleaved_latency`).

    Letterboxed uint8 canvases are prepared once per input size; float conversion
    happens outside the timed region, so only ``session.run`` is measured.
    """
    dets = [OnnxDetector(p, args.threads, args.opt_level, args.interp, args.imgsz)
            for p in paths]
    sizes = sorted({d.imgsz for d in dets})
    canvases: dict[int, list[np.ndarray]] = {s: [] for s in sizes}
    for s in ds.samples[: max(0, args.bench_n)]:
        img = read_image(s.path, "rgb")
        if img is None:
            continue
        for size in sizes:
            canvases[size].append(letterbox(img, size, LETTERBOX_PAD, args.interp)[0])
    n = len(canvases[sizes[0]]) if sizes else 0
    runners = {lab: session_runner(d.session, d.input_name, canvases[d.imgsz], to_input_tensor,
                                   lab)
               for lab, d in zip(labels, dets)}
    return {"images": n, "block": args.bench_block, "rounds": args.bench_rounds,
            "threads": args.threads,
            "models": interleaved_latency(runners, n, args.bench_block, args.bench_rounds)}


def run_pt_model(path: Path, ds: Dataset, args: argparse.Namespace) -> dict[str, Any]:
    """Accuracy pass of an Ultralytics checkpoint (latency from Ultralytics' timers)."""
    det = PtDetector(path, args.imgsz, args.device)
    cmap = class_mapping(det.names, ds.names)
    rt_thr = runtime_thresholds(det.names, args.plate_conf, args.vehicle_conf)
    plate_ids = plate_class_ids(det.names)
    warn_plate_like_names(path.name, det.names)
    LOG.info("%s: imgsz %d (Ultralytics letterbox), %d classes", path.name, det.imgsz, det.nc)
    if args.nms == "none":
        LOG.warning("%s: Ultralytics predict always runs NMS; --nms none acts as class",
                    path.name)
    agnostic = args.nms == "agnostic"
    empty = Detections(np.zeros((0, 4), np.float32), np.zeros(0, np.float32),
                       np.zeros(0, np.int64), 1.0)
    preds, rt_preds, pre_ms, inf_ms, post_ms, failed = [], [], [], [], [], 0
    first = read_image(ds.samples[0].path, "rgb")
    for _ in range(args.warmup if first is not None else 0):
        det.predict(first, args.conf, args.iou, args.max_det, agnostic)
    for s in ds.samples:
        img = read_image(s.path, "rgb")
        if img is None:
            failed += 1
            preds.append(empty)
            rt_preds.append(empty)
            continue
        d, speed = det.predict(img, args.conf, args.iou, args.max_det, agnostic)
        # runtime operating point: grouped NMS + thresholds on top of Ultralytics' output
        rb, rs, rc = runtime_filter(d.boxes, d.scores, d.model_cls, rt_thr, plate_ids, args.iou)
        rt_preds.append(Detections(rb, rs, rc, d.scale))
        if args.nms == "grouped":
            k = grouped_nms(d.boxes, d.scores, np.isin(d.model_cls, plate_ids, invert=True),
                            args.iou, args.max_det)
            d = Detections(d.boxes[k], d.scores[k], d.model_cls[k], d.scale)
        preds.append(d)
        pre_ms.append(float(speed.get("preprocess", 0.0)))
        inf_ms.append(float(speed.get("inference", 0.0)))
        post_ms.append(float(speed.get("postprocess", 0.0)))
    res = evaluate_predictions(ds, preds, cmap, rt_thr, rt_preds)
    return {
        "model": str(path), "file": path.name, "format": "pt", "precision": det.precision,
        "imgsz": det.imgsz, "bytes": path.stat().st_size,
        "names": {str(k): v for k, v in det.names.items()},
        "class_map": {det.names[k]: ds.names.get(v, str(v)) for k, v in cmap.items()},
        "failed_images": failed, **res,
        "latency_ms": {"threads": None, "device": args.device, "pre": timing_stats(pre_ms),
                       "infer": timing_stats(inf_ms), "post": timing_stats(post_ms),
                       "total": timing_stats([a + b + c for a, b, c in
                                              zip(pre_ms, inf_ms, post_ms)]),
                       "note": "Ultralytics timers; postprocess includes NMS at --conf"},
        "decode_note": "Ultralytics letterbox + per-class NMS, then grouped NMS and runtime "
                       "thresholds (approximation of the runtime decode)",
        "latency_sweep": [],
    }


# --------------------------------------------------------------------------- #
# report
# --------------------------------------------------------------------------- #
def _label(m: dict[str, Any]) -> str:
    return str(m.get("label") or m["file"])


def render_markdown(report: dict[str, Any]) -> str:
    """Markdown summary, per-class and small-object tables."""
    st = report["settings"]
    lines = [f"# Detector evaluation ({report['created']})", "",
             f"Data: {report['data']['images']} images, "
             f"{report['data']['instances']} instances ({', '.join(report['data']['sources'])}). "
             f"Runtime conf: plate {st['plate_conf']}, other {st['vehicle_conf']}; "
             f"NMS IoU {st['iou']}; host: {report['host']['cpu']} "
             f"({report['host']['logical_cpus']} logical CPUs), "
             f"{st['threads']} intra-op thread(s).", "",
             f"P / R / F1 and size recall: runtime decode (best class per anchor, grouped "
             f"NMS: plate vs all other classes, per-class thresholds after NMS). mAP: "
             f"candidates >= {st['map_conf']}, {st.get('nms', 'grouped')} NMS"
             f"{', multi-label' if st.get('multi_label') else ''}.", ""]
    rows = []
    for m in report["models"]:
        lat = m["latency_ms"]
        rows.append([_label(m), m["precision"], m["imgsz"], f"{m['bytes'] / 1e6:.1f}",
                     m["map50"], m["map50_95"], m["precision_at_rt"], m["recall_at_rt"],
                     f"{fmt(lat['infer']['mean'], 1)} / {fmt(lat['infer']['p95'], 1)}",
                     f"{fmt(lat['total']['mean'], 1)} / {fmt(lat['total']['p95'], 1)}"])
    lines += ["## Summary", "", markdown_table(
        ["model", "precision", "imgsz", "MB", "mAP50", "mAP50-95", "P@rt", "R@rt",
         "infer ms mean/p95", "total ms mean/p95"], rows), ""]
    bench = report.get("latency_interleaved")
    if bench:
        lines += [f"## Inference latency, interleaved ({bench['images']} images x "
                  f"{bench['rounds']} round(s), rotating blocks of {bench['block']}, "
                  f"{bench['threads']} thread(s))", "",
                  markdown_table(["model", "mean ms", "p50 ms", "p95 ms"],
                                 [[name, fmt(s["mean"], 1), fmt(s["p50"], 1), fmt(s["p95"], 1)]
                                  for name, s in bench["models"].items()]), ""]
    lines += ["## Per class", ""]
    crow = []
    for m in report["models"]:
        for c in m["classes"]:
            if not c["instances"] and not c["predictions"] and not c["fp"]:
                continue
            crow.append([_label(m), c["name"], c["images"], c["instances"], c["ap50"],
                         c["ap50_95"], ",".join(str(t) for t in c["runtime_conf"]) or "-",
                         c["precision"], c["recall"], c["f1"]])
    lines += [markdown_table(["model", "class", "images", "instances", "AP50", "AP50-95",
                              "conf", "P", "R", "F1"], crow), ""]
    lines += ["## Recall at runtime conf by GT height in network-input pixels", ""]
    srow = []
    for m in report["models"]:
        for c in m["classes"]:
            if not c["instances"]:
                continue
            cells = []
            for _, _, label in SIZE_BUCKETS:
                v = c["recall_by_input_height"][label]
                cells.append("-" if v is None else f"{v['recall']:.3f} ({v['instances']})")
            srow.append([_label(m), c["name"], *cells])
    lines += [markdown_table(["model", "class", *[b[2] for b in SIZE_BUCKETS]], srow), ""]
    sweeps = [(_label(m), s) for m in report["models"] for s in m.get("latency_sweep", [])]
    if sweeps:
        lines += ["## Inference latency by thread count", "", markdown_table(
            ["model", "threads", "mean ms", "p50 ms", "p95 ms"],
            [[f, s["threads"], s["infer"]["mean"], s["infer"]["p50"], s["infer"]["p95"]]
             for f, s in sweeps]), ""]
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    ap = argparse.ArgumentParser(
        description="mAP / runtime P-R / CPU latency of ONNX and .pt detectors.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--models", nargs="+", required=True, help=".onnx and/or .pt files")
    ap.add_argument("--data", nargs="+", required=True,
                    help="image folders, list files or an Ultralytics data yaml")
    ap.add_argument("--labels-dir", default="", help="label folder (default: Ultralytics rules)")
    ap.add_argument("--names", nargs="*", default=[],
                    help="dataset class names in id order (default: yaml, else model names)")
    ap.add_argument("--n", type=int, default=0, help="random subset size (0 = all images)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--plate-conf", type=float, default=0.35,
                    help="runtime conf for the class named 'plate'")
    ap.add_argument("--vehicle-conf", type=float, default=0.40,
                    help="runtime conf for every other class")
    ap.add_argument("--conf", type=float, default=0.001, help="candidate threshold for mAP")
    ap.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold (both decodes)")
    ap.add_argument("--max-det", type=int, default=300,
                    help="mAP decode: boxes per NMS group for --nms grouped, else in total")
    ap.add_argument("--nms", choices=NMS_MODES, default=None,
                    help="NMS of the mAP decode: grouped = ANPR runtime (plate vs all other "
                         "classes, class-agnostic among those) [default], class = per class "
                         "(Ultralytics), agnostic, none (NMS-free heads only). P/R always "
                         "use the runtime decode")
    ap.add_argument("--multi-label", action="store_true",
                    help="several classes per anchor in the mAP decode (Ultralytics val "
                         "style); the runtime decode always keeps the best class")
    ap.add_argument("--agnostic-nms", action="store_true",
                    help="deprecated alias of --nms agnostic")
    ap.add_argument("--imgsz", type=int, default=0,
                    help=".pt / dynamic ONNX input size (default: checkpoint / 640)")
    ap.add_argument("--threads", type=int, default=4, help="ORT intra-op threads (0 = all cores)")
    ap.add_argument("--latency-threads", type=int, nargs="*", default=[],
                    help="extra inference-only latency passes at these thread counts")
    ap.add_argument("--latency-n", type=int, default=100, help="images per latency sweep")
    ap.add_argument("--bench-n", type=int, default=100,
                    help="images for the interleaved latency benchmark across ONNX models "
                         "(needs >= 2 ONNX models; 0 = off)")
    ap.add_argument("--bench-block", type=int, default=10, help="images per interleaving block")
    ap.add_argument("--bench-rounds", type=int, default=1, help="interleaved benchmark passes")
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--opt-level", choices=("disable", "basic", "extended", "all"), default="all")
    ap.add_argument("--interp", choices=("linear", "area"), default="linear")
    ap.add_argument("--device", default="cpu", help="torch device for .pt models")
    ap.add_argument("--out-json", default="", help="write the full report here")
    ap.add_argument("--out-md", default="", help="write the markdown report here")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)
    for name in ("plate_conf", "vehicle_conf", "conf", "iou"):
        v = getattr(args, name)
        if not 0.0 <= v <= 1.0:
            ap.error(f"--{name.replace('_', '-')} must be within [0, 1]")
    if args.max_det < 1 or args.n < 0 or args.latency_n < 1 or args.warmup < 0:
        ap.error("--max-det/--latency-n must be >= 1, --n/--warmup >= 0")
    if args.bench_n < 0 or args.bench_block < 1 or args.bench_rounds < 1:
        ap.error("--bench-n must be >= 0, --bench-block/--bench-rounds >= 1")
    if args.threads < 0 or any(t < 0 for t in args.latency_threads):
        ap.error("thread counts must be >= 0")
    if args.imgsz < 0:
        ap.error("--imgsz must be >= 0")
    if args.agnostic_nms:
        if args.nms not in (None, "agnostic"):
            ap.error(f"--agnostic-nms conflicts with --nms {args.nms}")
        args.nms = "agnostic"
    args.nms = args.nms or "grouped"
    return args


def run(args: argparse.Namespace) -> dict[str, Any]:
    """Evaluate every model and return the report dict."""
    models = [Path(m) for m in args.models]
    for m in models:
        if not m.is_file():
            raise ToolError(f"model not found: {m}")
        if m.suffix.lower() not in (".onnx", ".pt"):
            raise ToolError(f"unsupported model type: {m.name} (need .onnx or .pt)")
    if any(m.suffix.lower() == ".pt" for m in models):
        cpu_only_environment(hide_cuda=args.device == "cpu")
    names = {i: n for i, n in enumerate(args.names)}
    ds = load_dataset(args.data, args.n, args.seed,
                      Path(args.labels_dir) if args.labels_dir else None, names)
    if not ds.names:
        first = models[0]
        ds.names = (OnnxDetector(first, 1, "basic", args.interp, args.imgsz).names
                    if first.suffix.lower() == ".onnx" else PtDetector(first, args.imgsz,
                                                                       args.device).names)
        LOG.info("dataset class names taken from %s: %s", first.name, list(ds.names.values()))
    inst = sum(len(s.gt_cls) for s in ds.samples)
    LOG.info("evaluating %d model(s) on %d images / %d instances", len(models),
             len(ds.samples), inst)
    labels = unique_names([m.name for m in models])
    results = []
    for m, label in zip(models, labels):
        r = run_onnx_model(m, ds, args) if m.suffix.lower() == ".onnx" else run_pt_model(m, ds, args)
        r["label"] = label
        LOG.info("%s: mAP50 %s mAP50-95 %s P %s R %s infer %s ms (p95 %s)", label,
                 fmt(r["map50"]), fmt(r["map50_95"]), fmt(r["precision_at_rt"]),
                 fmt(r["recall_at_rt"]), fmt(r["latency_ms"]["infer"]["mean"], 1),
                 fmt(r["latency_ms"]["infer"]["p95"], 1))
        results.append(r)
    onnx_idx = [i for i, m in enumerate(models) if m.suffix.lower() == ".onnx"]
    bench = None
    if len(onnx_idx) > 1 and args.bench_n > 0:
        LOG.info("interleaved latency benchmark: %d ONNX model(s) x %d image(s) x %d round(s)",
                 len(onnx_idx), min(args.bench_n, len(ds.samples)), args.bench_rounds)
        bench = bench_onnx_models([models[i] for i in onnx_idx], [labels[i] for i in onnx_idx],
                                  ds, args)
    import onnxruntime

    return {
        "schema": SCHEMA,
        "created": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "data": {"sources": ds.sources, "images": len(ds.samples), "instances": inst,
                 "names": {str(k): v for k, v in ds.names.items()},
                 "missing_label_files": ds.missing_labels, "bad_label_rows": ds.bad_label_rows,
                 "unreadable_images": ds.unreadable, "seed": args.seed, "subset": args.n},
        "settings": {"plate_conf": args.plate_conf, "vehicle_conf": args.vehicle_conf,
                     "map_conf": args.conf, "iou": args.iou, "max_det": args.max_det,
                     "nms": args.nms, "multi_label": args.multi_label,
                     "threads": args.threads, "warmup": args.warmup, "opt_level": args.opt_level,
                     "interp": args.interp, "ap": "COCO 101-point, IoU 0.50:0.05:0.95",
                     "runtime_decode": "best class per anchor, candidates >= min(plate_conf, "
                                       "vehicle_conf) (clamped 0.01..0.99), boxes clamped and "
                                       ">= 1 px, grouped NMS (plate vs other classes, IoU > "
                                       f"iou, {RUNTIME_MAX_PER_GROUP} per group), per-class "
                                       "thresholds after NMS",
                     "preprocess": "RGB, top-left letterbox pad 114 (anpr-core geometry), "
                                   "/255 (ONNX models)"},
        "host": {"cpu": cpu_name(), "logical_cpus": os.cpu_count(),
                 "onnxruntime": onnxruntime.__version__, "python": sys.version.split()[0]},
        "models": results,
        "latency_interleaved": bench,
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point; returns the process exit status."""
    args = parse_args(argv)
    configure_logging(args.verbose)
    try:
        report = run(args)
    except ToolError as exc:
        LOG.error("%s", exc)
        return 2
    except OSError as exc:  # disk full, permissions, vanished files
        LOG.error("I/O error: %s", exc)
        return 2
    except KeyboardInterrupt:
        LOG.error("interrupted")
        return 130
    md = render_markdown(report)
    try:
        if args.out_json:
            write_json(args.out_json, report)
        if args.out_md:
            write_text(args.out_md, md + "\n")
    except OSError as exc:
        LOG.error("cannot write report: %s", exc)
        return 2
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
