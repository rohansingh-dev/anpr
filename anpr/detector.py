"""YOLO plate detector wrapper.

Design point: ONE batched session serves all cameras. Detector input is
640 (server) / 480 (edge), single class. Everything optional-imports so
unit tests run without weights.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import List, Optional
import numpy as np


@dataclass
class Detection:
    x1: float
    y1: float
    x2: float
    y2: float
    conf: float
    cls: int = 0  # 0 = plate, 1 = vehicle (joint model); COCO model: original COCO id
    label: str = ""  # "plate" / "vehicle", or COCO name ("car", "truck", ...)

    @property
    def w(self) -> float:
        return self.x2 - self.x1

    @property
    def h(self) -> float:
        return self.y2 - self.y1


# COCO names that count as vehicles when using a COCO-pretrained fallback
VEHICLE_NAMES = {"car", "bus", "truck", "motorcycle", "motorbike"}


def map_class(name: str):
    """Joint-model or COCO class name -> 0 (plate) / 1 (vehicle) / None (ignore)."""
    n = name.strip().lower()
    if "plate" in n or "number" in n:
        return 0
    if n in VEHICLE_NAMES or "vehicle" in n or "car" in n or "truck" in n or "bus" in n:
        return 1
    return None


def _onnx_probe(path: Optional[str]):
    """One throwaway session -> (static_input_size|None, {class_id: name})."""
    if not path or not str(path).endswith(".onnx"):
        return None, {}
    try:
        import ast
        import onnxruntime as ort
        s = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        shape = s.get_inputs()[0].shape
        size = int(shape[2]) if len(shape) == 4 and isinstance(shape[2], int) \
            and shape[2] == shape[3] else None
        raw = (s.get_modelmeta().custom_metadata_map or {}).get("names", "")
        names = {int(k): str(v) for k, v in dict(ast.literal_eval(raw)).items()} if raw else {}
        return size, names
    except Exception:
        return None, {}


def onnx_input_size(path: Optional[str]) -> Optional[int]:
    """Static square input size of an ONNX detector (640 / 960), else None."""
    return _onnx_probe(path)[0]


def onnx_class_names(path: Optional[str]) -> dict:
    """{class_id: name} from Ultralytics ONNX metadata, e.g. {0:'plate',1:'vehicle'}."""
    return _onnx_probe(path)[1]


def letterbox(img: np.ndarray, size: int = 640):
    """Resize keeping aspect + pad. Returns (blob, scale, pad_x, pad_y)."""
    h, w = img.shape[:2]
    s = size / max(h, w)
    nh, nw = int(round(h * s)), int(round(w * s))
    try:
        import cv2
        small = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((size, size, 3), 114, dtype=np.uint8)
        canvas[:nh, :nw] = small
    except ImportError:  # fallback for tests without cv2
        small = img[:: max(1, h // nh), :: max(1, w // nw)]
        canvas = np.zeros((size, size, 3), dtype=np.uint8)
        canvas[: min(nh, size), : min(nw, size)] = small[: min(nh, size), : min(nw, size)]
    return canvas, s, 0, 0


class PlateDetector:
    """Thin wrapper: ultralytics .pt in train, ONNX/TensorRT/OpenVINO in prod.

    `session=None` -> mock mode (returns []), used for pipeline tests.
    """

    def __init__(self, weights: Optional[str] = None, size: int = 640,
                 conf: float = 0.35, iou: float = 0.45, provider: str = "cpu"):
        self.weights = weights
        self.size = size
        self.conf = conf
        self.iou = iou
        self.session = None
        self.yolo = None
        self.names: dict = {}
        if weights and weights.endswith(".onnx"):
            # Static exports (640 / 960) reject any other input size, so the
            # model's own input shape always wins over the configured size.
            native, self.names = _onnx_probe(weights)
            if native:
                self.size = native
        if weights and weights.endswith(".onnx"):
            try:
                import onnxruntime as ort
                opts = ort.SessionOptions()
                opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                self.session = ort.InferenceSession(weights, opts,
                    providers=["CPUExecutionProvider"] if provider == "cpu"
                    else ["CUDAExecutionProvider", "CPUExecutionProvider"])
            except ImportError:
                self.session = None
        elif weights and weights.endswith(".pt"):
            try:
                from ultralytics import YOLO
                self.yolo = YOLO(weights)
            except ImportError:
                self.yolo = None

    def preprocess(self, img: np.ndarray) -> np.ndarray:
        canvas, _, _, _ = letterbox(img, self.size)
        blob = canvas.transpose(2, 0, 1).astype(np.float32) / 255.0
        return np.expand_dims(blob, 0)

    def infer_batch(self, frames: List[np.ndarray],
                    conf: Optional[float] = None) -> List[List[Detection]]:
        """Batched detect. Empty-model -> empty lists (keeps server logic testable).

        `conf` overrides the constructor threshold for this call only. Every
        Detection keeps its ORIGINAL class id + name in cls/label: joint
        plate+vehicle weights give 0/1 ("plate"/"vehicle"); COCO weights
        give the COCO id and its name ("car", "truck", "motorcycle", ...),
        which is what anpr.scene merges to label each vehicle.
        """
        thr = self.conf if conf is None else conf
        if self.session is None and self.yolo is None:
            return [[] for _ in frames]
        out: List[List[Detection]] = []
        if self.yolo is not None:
            rs = self.yolo.predict(frames, imgsz=self.size, conf=thr,
                                   iou=self.iou, verbose=False)
            for r in rs:
                dets = []
                names = getattr(r, "names", {}) or {}
                for b in r.boxes or []:
                    ci = int(b.cls[0])
                    label = str(names.get(ci, ci))
                    if map_class(label) is None:
                        continue  # person, traffic light, ... not needed
                    x1, y1, x2, y2 = b.xyxy[0].tolist()
                    dets.append(Detection(x1, y1, x2, y2, float(b.conf[0]), ci, label))
                out.append(dets)
            return out
        # ONNX path: ultralytics head (1, 4+nc, 8400) -> transpose -> decode+NMS
        import numpy as _np  # local alias to avoid shadowing
        for f in frames:
            x = self.preprocess(f)
            pred = self.session.run(None, {self.session.get_inputs()[0].name: x})[0]
            if pred.ndim == 3:
                pred = pred[0]                      # (4+nc, 8400)
            if pred.shape[0] < pred.shape[1]:
                pred = pred.T                        # -> (8400, 4+nc)
            out.append(self._decode(pred, f.shape[1], f.shape[0], thr))
        return out

    @staticmethod
    def _xyxy(box):
        return box

    def _nms(self, boxes: np.ndarray, scores: np.ndarray, thr: float):
        idx = scores.argsort()[::-1]
        keep = []
        while len(idx):
            i = idx[0]
            keep.append(i)
            if len(idx) == 1:
                break
            xx1 = np.maximum(boxes[i, 0], boxes[idx[1:], 0])
            yy1 = np.maximum(boxes[i, 1], boxes[idx[1:], 1])
            xx2 = np.minimum(boxes[i, 2], boxes[idx[1:], 2])
            yy2 = np.minimum(boxes[i, 3], boxes[idx[1:], 3])
            inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
            a = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
            b = (boxes[idx[1:], 2] - boxes[idx[1:], 0]) * (boxes[idx[1:], 3] - boxes[idx[1:], 1])
            ovr = inter / np.maximum(a + b - inter, 1e-6)
            idx = idx[1:][ovr < thr]
        return keep

    def _decode(self, pred: np.ndarray, W: int, H: int,
                conf: Optional[float] = None) -> List[Detection]:
        s = self.size / max(H, W)
        if pred.shape[1] < 6:
            return []
        boxes = np.empty((len(pred), 4))
        boxes[:, 0] = (pred[:, 0] - pred[:, 2] / 2) / s  # x1
        boxes[:, 1] = (pred[:, 1] - pred[:, 3] / 2) / s  # y1
        boxes[:, 2] = (pred[:, 0] + pred[:, 2] / 2) / s  # x2
        boxes[:, 3] = (pred[:, 1] + pred[:, 3] / 2) / s  # y2
        scores = pred[:, 4:]
        cls = scores.argmax(1)
        confs = scores.max(1)
        thr = self.conf if conf is None else conf
        dets: List[Detection] = []
        for c in np.unique(cls):
            m = (cls == c) & (confs >= thr)
            ids = np.where(m)[0]
            if len(ids) == 0:
                continue
            for i in self._nms(boxes[ids], confs[ids], self.iou):
                j = ids[i]
                x1, y1, x2, y2 = (float(v) for v in boxes[j])
                label = self.names.get(int(c), "")
                if not label:
                    label = "plate" if int(c) == 0 else "vehicle" if int(c) == 1 else str(int(c))
                dets.append(Detection(x1, y1, x2, y2, float(confs[j]), int(c), label))
        return dets


# Same wrapper, COCO weights (models/vehicle_coco640.onnx): detections keep
# COCO ids/names (car, truck, bus, motorcycle, bicycle, train) for anpr.scene.
CocoVehicleDetector = PlateDetector
