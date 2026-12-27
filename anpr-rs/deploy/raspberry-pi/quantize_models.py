#!/usr/bin/env python3
"""INT8 quantisation of the ANPR ONNX models for ARM / low-power CPUs.

Run this on a workstation (not on the Pi), then copy the INT8 models to the
device. Requires: onnx, onnxruntime (>= 1.17), numpy, opencv-python.

    # 1. detector: static INT8 (QDQ) with a calibration set of real frames
    python quantize_models.py detector models/anpr_det_416.onnx models/anpr_det_416_int8.onnx \\
        --calib /path/to/frames_from_your_cameras --max-images 300

    # 2. check the INT8 detector against FP32 on DIFFERENT images (gate before deploying)
    python quantize_models.py compare-detector models/anpr_det_416.onnx models/anpr_det_416_int8.onnx \\
        --images /path/to/held_out_frames

    # 3. OCR (transformer recogniser): dynamic INT8 of MatMul/Gemm weights, then
    #    compare its reads with FP32 on real plate crops (labels optional)
    python quantize_models.py ocr models/anpr_ocr_nrtr.onnx models/anpr_ocr_nrtr_int8.onnx
    python quantize_models.py compare-ocr models/anpr_ocr_nrtr.onnx models/anpr_ocr_nrtr_int8.onnx \\
        --images /path/to/plate_crops [--labels labels.tsv]

Why the detector head is excluded: a YOLO Detect head turns per-scale logits
into pixel-scale boxes (0..imgsz) and 0..1 scores and concatenates them into
one tensor. Quantising that with a single uint8 scale destroys the scores, and
the class logits (about -55..+5, dominated by background) clip every confident
detection to the same value. The final prediction convolutions and all
post-processing therefore stay FP32 (``--whole-head`` keeps the entire head
FP32: slower, closest to FP32).

Calibration frames must look like production: the same cameras, day and night,
the same resolution/ROI. Preprocessing here matches the Ultralytics letterbox
(pad 114, RGB, 0..1, NCHW) that the detector was trained with.
"""
from __future__ import annotations

import argparse
import pathlib
import re
import sys
import tempfile

import numpy as np

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}


def _imports():
    try:
        import cv2  # noqa: F401
        import onnx  # noqa: F401
        import onnxruntime  # noqa: F401
    except ImportError as exc:  # pragma: no cover - environment problem
        sys.exit(f"missing dependency: {exc.name} (pip install onnx onnxruntime opencv-python numpy)")


def list_images(folder: pathlib.Path, limit: int | None = None) -> list[pathlib.Path]:
    if not folder.is_dir():
        sys.exit(f"not a directory: {folder}")
    files = sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)
    if not files:
        sys.exit(f"no images (*.jpg/*.png/*.bmp) under {folder}")
    return files[:limit] if limit else files


def letterbox(img: np.ndarray, size: int) -> np.ndarray:
    """Ultralytics-style letterbox to a square canvas padded with 114."""
    import cv2

    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nh, nw = max(1, round(h * r)), max(1, round(w * r))
    out = np.full((size, size, 3), 114, np.uint8)
    top, left = (size - nh) // 2, (size - nw) // 2
    out[top:top + nh, left:left + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return out


def model_input(model_path: pathlib.Path) -> tuple[str, int]:
    """Input name and square size of a static-shape detector."""
    import onnx

    inp = onnx.load(str(model_path), load_external_data=False).graph.input[0]
    dims = [d.dim_value for d in inp.type.tensor_type.shape.dim]
    if len(dims) != 4 or dims[2] <= 0 or dims[2] != dims[3]:
        sys.exit(f"{model_path}: expected a static square NCHW input, got {dims} "
                 "(export with a fixed imgsz and dynamic=False)")
    return inp.name, dims[2]


def to_tensor(path: pathlib.Path, size: int) -> np.ndarray | None:
    import cv2

    img = cv2.imread(str(path))
    if img is None:
        print(f"warning: cannot read {path}, skipped", file=sys.stderr)
        return None
    x = letterbox(img, size)[:, :, ::-1].transpose(2, 0, 1)[None]
    return np.ascontiguousarray(x, dtype=np.float32) / 255.0


def head_nodes_to_exclude(model_path: pathlib.Path, whole_head: bool) -> list[str]:
    """Detect-head nodes that must stay FP32 (see module docstring)."""
    import onnx

    graph = onnx.load(str(model_path), load_external_data=False).graph
    modules = [int(m.group(1)) for n in graph.node for m in [re.match(r"/model\.(\d+)/", n.name)] if m]
    if not modules:
        sys.exit("cannot find Ultralytics node names (/model.N/...) in the graph; "
                 "export the detector with Ultralytics `yolo export format=onnx`")
    head = f"/model.{max(modules)}/"
    final_conv = re.compile(re.escape(head) + r"cv[23]\.\d+/cv[23]\.\d+\.2/")
    return [n.name for n in graph.node if n.name.startswith(head)
            and (whole_head or n.op_type != "Conv" or final_conv.match(n.name))]


def cmd_detector(args: argparse.Namespace) -> None:
    from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat,
                                          QuantType, quantize_static)
    from onnxruntime.quantization.shape_inference import quant_pre_process

    files = list_images(args.calib, args.max_images)
    if len(files) < 50:
        print(f"warning: only {len(files)} calibration images; use 200-500 representative frames",
              file=sys.stderr)

    with tempfile.TemporaryDirectory() as tmp:
        pre = pathlib.Path(tmp) / "pre.onnx"
        quant_pre_process(str(args.src), str(pre))
        name, size = model_input(pre)

        class Frames(CalibrationDataReader):
            def __init__(self) -> None:
                self.it = iter(files)

            def get_next(self):
                for f in self.it:
                    x = to_tensor(f, size)
                    if x is not None:
                        return {name: x}
                return None

        quantize_static(str(pre), str(args.dst), Frames(),
                        quant_format=QuantFormat.QDQ, per_channel=True,
                        activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                        calibrate_method=CalibrationMethod.MinMax,
                        nodes_to_exclude=head_nodes_to_exclude(pre, args.whole_head))
    print(f"wrote {args.dst} ({args.dst.stat().st_size / 1e6:.1f} MB, input {size}x{size}, "
          f"{len(files)} calibration images)")


QUANTISED_OPS = {"MatMulInteger", "DynamicQuantizeLinear", "DynamicQuantizeMatMul", "QGemm",
                 "QLinearMatMul", "MatMulIntegerToFloat"}


def cmd_ocr(args: argparse.Namespace) -> None:
    import onnx
    import onnxruntime as ort
    from onnxruntime.quantization import QuantType, quantize_dynamic

    with tempfile.TemporaryDirectory() as tmp:
        opt = pathlib.Path(tmp) / "opt.onnx"
        # quantize_dynamic only quantises MatMul/Gemm whose weight is an initializer.
        # Exports that carry weights as Constant nodes (paddle2onnx, some PyTorch
        # exports) need constant folding first; ORT's basic optimisation level does
        # that and emits only standard ONNX ops. (quant_pre_process(...,
        # skip_symbolic_shape=True) is not used: onnxruntime 1.24.4 returns the
        # un-optimised graph in that mode, which leaves nothing to quantise.)
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        so.optimized_model_filepath = str(opt)
        sess = ort.InferenceSession(str(args.src), so, providers=["CPUExecutionProvider"])
        del sess  # release the file before the temporary directory is removed (Windows)
        quantize_dynamic(str(opt), str(args.dst), op_types_to_quantize=["MatMul", "Gemm"],
                         weight_type=QuantType.QInt8, per_channel=False)

    model = onnx.load(str(args.dst), load_external_data=False)
    quantised = sum(1 for n in model.graph.node if n.op_type in QUANTISED_OPS)
    if quantised == 0:
        args.dst.unlink(missing_ok=True)
        sys.exit("nothing was quantised (no MatMul/Gemm with constant weights found); "
                 "the FP32 model is the one to deploy")
    print(f"wrote {args.dst} ({args.dst.stat().st_size / 1e6:.1f} MB, {quantised} quantised ops); "
          "check it with: compare-ocr FP32 INT8 --images <plate crops> [--labels <file>]")


def _ocr_reader(path: pathlib.Path, charset: pathlib.Path, threads: int):
    """Session + preprocessing/decoding that mirror anpr-core's NRTR and CTC readers."""
    import cv2
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC  # as in anpr-core
    sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
    if sess.get_modelmeta().custom_metadata_map.get("anpr_ocr_head") == "slots":
        sys.exit(f"{path}: slot-head OCR models are not supported by compare-ocr")
    inp = sess.get_inputs()[0]
    shape = inp.shape
    in_h = shape[2] if len(shape) == 4 and isinstance(shape[2], int) else 48
    in_w = shape[3] if len(shape) == 4 and isinstance(shape[3], int) else 320
    lines = [ln.rstrip("\r\n") for ln in charset.read_text(encoding="utf-8").splitlines()]
    nrtr = "</s>" in lines
    tokens = lines if nrtr else [t for t in lines if t] + ([" "] if " " not in lines else [])

    def read(img: np.ndarray) -> str:
        # anpr-core text_line_tensor: BGR, height in_h keeping aspect, width <= in_w,
        # zero padding on the right, 0..1, NCHW.
        h, w = img.shape[:2]
        nw = int(min(max(w * in_h / h, 1), in_w))
        x = np.zeros((in_h, in_w, 3), np.float32)
        x[:, :nw] = cv2.resize(img, (nw, in_h), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        out = sess.run(None, {inp.name: x.transpose(2, 0, 1)[None]})[0]
        rows = out.reshape(-1, out.shape[-1])
        ids = rows.argmax(axis=1)
        text = []
        if nrtr:
            for i in ids:
                tok = tokens[i] if i < len(tokens) else ""
                if tok == "</s>":
                    break
                if tok not in ("blank", "<unk>", "<s>", ""):
                    text.append(tok)
        else:  # CTC greedy: blank = 0, collapse repeats
            prev = -1
            for i in ids:
                if i != prev and i != 0 and i - 1 < len(tokens):
                    text.append(tokens[i - 1])
                prev = i
        return "".join(text).strip().upper()

    return read


def cmd_compare_ocr(args: argparse.Namespace) -> None:
    import time

    import cv2

    charset = args.charset or args.fp32.with_name(f"{args.fp32.stem}_charset.txt")
    if not charset.is_file():
        sys.exit(f"charset not found: {charset} (use --charset)")
    labels: dict[str, str] = {}
    if args.labels:
        for ln in args.labels.read_text(encoding="utf-8").splitlines():
            name, sep, text = ln.partition("\t")
            if sep:
                labels[name.strip()] = re.sub(r"[^0-9A-Z]", "", text.upper())
    files = list_images(args.images)
    if labels:
        files = [f for f in files if f.name in labels]
        if not files:
            sys.exit("no image in --images matches a name in --labels")
    files = files[: args.max_images]
    fp32 = _ocr_reader(args.fp32, charset, args.threads)
    int8 = _ocr_reader(args.int8, charset, args.threads)
    n = agree = ok32 = ok8 = 0
    t32: list[float] = []
    t8: list[float] = []
    for f in files:
        img = cv2.imread(str(f), cv2.IMREAD_COLOR)
        if img is None or min(img.shape[:2]) < 2:
            continue
        t = time.perf_counter()
        a = fp32(img)
        t32.append(time.perf_counter() - t)
        t = time.perf_counter()
        b = int8(img)
        t8.append(time.perf_counter() - t)
        n += 1
        agree += a == b
        if labels:
            want = labels[f.name]
            ok32 += re.sub(r"[^0-9A-Z]", "", a) == want
            ok8 += re.sub(r"[^0-9A-Z]", "", b) == want
    if n == 0:
        sys.exit("no readable images")
    rate = agree / n
    print(f"crops {n} | INT8 text == FP32 text: {rate:.3f} | p50 latency FP32 "
          f"{1000 * float(np.median(t32)):.1f} ms, INT8 {1000 * float(np.median(t8)):.1f} ms "
          f"({args.threads} threads)")
    if labels:
        print(f"exact plate accuracy vs labels: FP32 {ok32 / n:.3f} | INT8 {ok8 / n:.3f}")
    if rate < args.min_agreement:
        sys.exit(f"FAIL: agreement {rate:.3f} < {args.min_agreement} - keep the FP32 OCR model")
    print("PASS")


def _detections(out: np.ndarray, conf: float, iou: float) -> list[tuple[int, float, np.ndarray]]:
    """Decode a [1, 4+C, N] Ultralytics output: per-class NMS, xyxy boxes."""
    import cv2

    o = out[0]
    scores = o[4:].max(0)
    classes = o[4:].argmax(0)
    keep = scores > conf
    b, c, s = o[:4, keep].T, classes[keep], scores[keep]
    xyxy = np.c_[b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2, b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2]
    result = []
    for k in np.unique(c):
        m = c == k
        boxes = [[float(x1), float(y1), float(x2 - x1), float(y2 - y1)] for x1, y1, x2, y2 in xyxy[m]]
        idx = cv2.dnn.NMSBoxes(boxes, s[m].tolist(), conf, iou)
        for i in np.array(idx).flatten():
            result.append((int(k), float(s[m][i]), xyxy[m][i]))
    return result


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / union) if union > 0 else 0.0


def cmd_compare_detector(args: argparse.Namespace) -> None:
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = args.threads
    ref = ort.InferenceSession(str(args.fp32), opts, providers=["CPUExecutionProvider"])
    q = ort.InferenceSession(str(args.int8), opts, providers=["CPUExecutionProvider"])
    name, size = model_input(args.fp32)
    files = list_images(args.images, args.max_images)
    n_ref = n_q = matched = 0
    score_diff, ious = [], []
    for f in files:
        x = to_tensor(f, size)
        if x is None:
            continue
        a = _detections(ref.run(None, {name: x})[0], args.conf, args.iou)
        b = _detections(q.run(None, {name: x})[0], args.conf, args.iou)
        n_ref += len(a)
        n_q += len(b)
        used: set[int] = set()
        for cls, score, box in b:
            best, best_j = 0.0, -1
            for j, (cls2, _, box2) in enumerate(a):
                if cls2 == cls and j not in used:
                    v = _iou(box, box2)
                    if v > best:
                        best, best_j = v, j
            if best >= 0.5:
                matched += 1
                used.add(best_j)
                score_diff.append(abs(score - a[best_j][1]))
                ious.append(best)
    recall = matched / n_ref if n_ref else 1.0
    precision = matched / n_q if n_q else 1.0
    print(f"images {len(files)} | FP32 detections {n_ref} | INT8 detections {n_q}")
    print(f"agreement with FP32: recall {recall:.3f} precision {precision:.3f} | "
          f"mean IoU {np.mean(ious) if ious else 0:.3f} | mean |score diff| "
          f"{np.mean(score_diff) if score_diff else 0:.3f}")
    if recall < args.min_recall:
        sys.exit(f"FAIL: recall {recall:.3f} < {args.min_recall} (try --whole-head, more/better "
                 "calibration frames, or keep FP32)")
    print("PASS")


def main() -> None:
    _imports()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("detector", help="static INT8 (QDQ) quantisation of a YOLO detector")
    d.add_argument("src", type=pathlib.Path)
    d.add_argument("dst", type=pathlib.Path)
    d.add_argument("--calib", type=pathlib.Path, required=True, help="folder of representative frames")
    d.add_argument("--max-images", type=int, default=300)
    d.add_argument("--whole-head", action="store_true", help="keep the entire Detect head FP32")
    d.set_defaults(func=cmd_detector)

    o = sub.add_parser("ocr", help="dynamic INT8 quantisation of MatMul/Gemm weights")
    o.add_argument("src", type=pathlib.Path)
    o.add_argument("dst", type=pathlib.Path)
    o.set_defaults(func=cmd_ocr)

    c = sub.add_parser("compare-detector", help="agreement of an INT8 detector with its FP32 source")
    c.add_argument("fp32", type=pathlib.Path)
    c.add_argument("int8", type=pathlib.Path)
    c.add_argument("--images", type=pathlib.Path, required=True, help="held-out frames (not the calibration set)")
    c.add_argument("--max-images", type=int, default=200)
    c.add_argument("--conf", type=float, default=0.25)
    c.add_argument("--iou", type=float, default=0.45)
    c.add_argument("--threads", type=int, default=2)
    c.add_argument("--min-recall", type=float, default=0.97)
    c.set_defaults(func=cmd_compare_detector)

    r = sub.add_parser("compare-ocr", help="agreement of an INT8 OCR model with its FP32 source")
    r.add_argument("fp32", type=pathlib.Path)
    r.add_argument("int8", type=pathlib.Path)
    r.add_argument("--images", type=pathlib.Path, required=True, help="folder of plate crops")
    r.add_argument("--labels", type=pathlib.Path, help="optional 'file name<TAB>plate text' lines")
    r.add_argument("--charset", type=pathlib.Path, help="default: <fp32 stem>_charset.txt next to the model")
    r.add_argument("--max-images", type=int, default=300)
    r.add_argument("--threads", type=int, default=2)
    r.add_argument("--min-agreement", type=float, default=0.98)
    r.set_defaults(func=cmd_compare_ocr)

    args = p.parse_args()
    if getattr(args, "labels", None) is not None and not args.labels.is_file():
        sys.exit(f"labels file not found: {args.labels}")
    for attr in ("src", "fp32", "int8"):
        path = getattr(args, attr, None)
        if path is not None and not path.is_file():
            sys.exit(f"model not found: {path}")
    args.func(args)


if __name__ == "__main__":
    main()
