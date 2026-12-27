"""Whole-frame scene detection: every vehicle + plate in ONE photo.

Unlike the tracker pipeline (which OCRs a track over time and saves crops),
this module answers the integration question directly: "here is the whole
traffic photo from the camera — classify every vehicle, read every plate,
and give me rectangles (pixels + normalised) I can draw on the image."

Inputs are two detectors used together:
  * trained joint YOLO  (plate + vehicle)  -> plate boxes, generic vehicle boxes
  * COCO YOLO             (car/truck/bus/motorcycle/bicycle/train)
        -> vehicle TYPE per box (matched to the joint vehicle box by IoU)

COCO has no auto-rickshaw/tempo class (in Indian traffic those land in
"car"/"truck" depending on viewpoint), so when no COCO box matches, the
type falls back to a documented aspect-ratio heuristic and
`vehicle_type_source` says so. Nothing is invented: a plate with no vehicle
box is returned with vehicle_bbox=null, never an expanded "road" box.
"""
from __future__ import annotations

import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np

from .detector import Detection
from .postprocess import format_correct, is_valid_indian_plate, normalise

# COCO name -> reported vehicle_type. "tempo_auto" is deliberately absent:
# COCO cannot label it, so it only ever comes from the heuristic fallback.
COCO_VEHICLE_TYPES = {
    "car": "car",
    "truck": "truck",
    "bus": "bus",
    "motorcycle": "motorcycle",
    "bicycle": "bicycle",
    "train": "train",
}

# Types a user could pick when fixing an entry in the old Python dashboard
# (_archive/old_frontend/scripts/camera_web.py). Its training-data YOLO labels
# used plate 0, vehicle 1, car 2, truck 3, bus 4, motorcycle 5, bicycle 6,
# tempo_auto 7, train 8 ("unknown" was never a label class).
VEHICLE_TYPES = ("car", "truck", "bus", "motorcycle", "bicycle",
                 "tempo_auto", "train", "unknown")
VEHICLE_COLORS = ("white", "black", "silver", "grey", "red", "blue",
                  "green", "yellow", "orange", "brown", "maroon",
                  "purple", "pink", "cyan", "other", "unknown")


def _color_name(hsv_px: np.ndarray) -> np.ndarray:
    """Vectorised HSV (OpenCV scale H 0..179) -> category index into _COLOR_BINS."""
    h = hsv_px[:, 0].astype(np.int32)
    s = hsv_px[:, 1].astype(np.int32)
    v = hsv_px[:, 2].astype(np.int32)
    cat = np.empty(len(h), dtype=np.int32)
    achro = s < 45
    # achromatic: white / silver / grey / black by value (+ saturation)
    cat[achro] = np.where(v[achro] >= 200, 0,                       # white
                          np.where(v[achro] <= 65, 3,               # black
                                   np.where((s[achro] < 25) & (v[achro] >= 140), 1, 2)))  # silver / grey
    c = ~achro
    hc, vc = h[c], v[c]
    # hue bins (warm dark variants first): maroon/red, orange/brown ...
    cat_c = np.full(len(hc), 4, dtype=np.int32)  # red
    warm = (hc < 8) | (hc >= 172)
    cat_c[warm & (vc < 95)] = 11                # maroon (dark red)
    orange = (hc >= 8) & (hc < 22)
    cat_c[orange & (vc < 115)] = 10             # brown
    cat_c[orange & (vc >= 115)] = 9             # orange
    cat_c[(hc >= 22) & (hc < 35)] = 7           # yellow
    cat_c[(hc >= 35) & (hc < 85)] = 6           # green
    cat_c[(hc >= 85) & (hc < 98)] = 15          # cyan
    cat_c[(hc >= 98) & (hc < 135)] = 5          # blue
    cat_c[(hc >= 135) & (hc < 158)] = 12        # purple
    cat_c[(hc >= 158) & (hc < 172)] = 13        # pink
    cat[c] = cat_c
    return cat


_COLOR_BINS = ["white", "silver", "grey", "black", "red", "blue", "green",
               "yellow", None, "orange", "brown", "maroon", "purple",
               "pink", None, "cyan"]


def dominant_color(frame: np.ndarray, box, exclude_boxes=None) -> dict:
    """Dominant vehicle colour inside `box` (frame pixels), plate excluded.

    Returns {"name", "hex", "share"} where share is the fraction of sampled
    vehicle pixels in the winning colour named bin. Night/blur frames still
    return the best guess with a low share. No box / tiny crop -> unknown.
    """
    unknown = {"name": "unknown", "hex": None, "share": 0.0}
    if box is None or frame is None:
        return unknown
    import cv2
    H, W = frame.shape[:2]
    x1, y1, x2, y2 = (int(round(float(v))) for v in box[:4])
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(W, x2), min(H, y2)
    if x2 - x1 < 8 or y2 - y1 < 8:
        return unknown
    crop = frame[y1:y2, x1:x2]
    mask = np.ones(crop.shape[:2], dtype=bool)
    for eb in (exclude_boxes or []):
        if eb is None:
            continue
        ex1, ey1, ex2, ey2 = (int(round(float(v))) for v in eb[:4])
        mx, my = 0.15 * (ex2 - ex1), 0.15 * (ey2 - ey1)
        ix1, iy1 = max(0, int(ex1 - mx) - x1), max(0, int(ey1 - my) - y1)
        ix2, iy2 = min(crop.shape[1], int(ex2 + mx) - x1), min(crop.shape[0], int(ey2 + my) - y1)
        if ix2 > ix1 and iy2 > iy1:
            mask[iy1:iy2, ix1:ix2] = False
    if mask.mean() < 0.05:
        return unknown
    small = cv2.resize(crop, (min(160, crop.shape[1]), min(160, crop.shape[0])),
                       interpolation=cv2.INTER_AREA)
    msmall = cv2.resize(mask.astype(np.uint8), (small.shape[1], small.shape[0]),
                        interpolation=cv2.INTER_NEAREST).astype(bool)
    if msmall.mean() < 0.05:
        return unknown
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    bgr = small.reshape(-1, 3)
    keep = msmall.reshape(-1)
    hsv, bgr = hsv[keep], bgr[keep]
    if len(hsv) < 20:
        return unknown
    cats = _color_name(hsv)
    counts = np.bincount(cats, minlength=len(_COLOR_BINS)).astype(np.float64)
    counts[[8, 14]] = 0.0  # unused bins
    win = int(counts.argmax())
    name = _COLOR_BINS[win]
    if not name or counts[win] <= 0:
        return unknown
    sel = bgr[cats == win]
    mean_bgr = sel.mean(axis=0) if len(sel) else np.zeros(3)
    hexv = "#{:02X}{:02X}{:02X}".format(int(mean_bgr[2]), int(mean_bgr[1]), int(mean_bgr[0]))
    return {"name": name, "hex": hexv, "share": round(float(counts[win] / len(hsv)), 4)}

NOTES = [
    "bbox coordinates are pixels in the ORIGINAL full frame unless suffixed _norm (0..1) or _pct (0..100).",
    "Draw with cv2.rectangle(img, (x1, y1), (x2, y2), color, 2) using vehicle_bbox / plate_bbox.",
    "COCO has no tempo/auto-rickshaw class: tempo_auto only comes from the aspect heuristic (vehicle_type_source=heuristic_aspect).",
]


def box_dict(x1, y1, x2, y2, W: int, H: int) -> dict:
    """One rectangle, three coordinate systems (px / 0..1 / 0..100)."""
    x1, x2 = int(round(float(x1))), int(round(float(x2)))
    y1, y2 = int(round(float(y1))), int(round(float(y2)))
    w, h = max(0, x2 - x1), max(0, y2 - y1)
    return {
        "x1": x1, "y1": y1, "x2": x2, "y2": y2,
        "width": w, "height": h,
        "cx": round((x1 + x2) / 2.0, 1), "cy": round((y1 + y2) / 2.0, 1),
        "x1_norm": round(x1 / W, 4) if W else 0.0,
        "y1_norm": round(y1 / H, 4) if H else 0.0,
        "x2_norm": round(x2 / W, 4) if W else 0.0,
        "y2_norm": round(y2 / H, 4) if H else 0.0,
        "x1_pct": round(100 * x1 / W, 2) if W else 0.0,
        "y1_pct": round(100 * y1 / H, 2) if H else 0.0,
        "x2_pct": round(100 * x2 / W, 2) if W else 0.0,
        "y2_pct": round(100 * y2 / H, 2) if H else 0.0,
    }


def _iou(a, b) -> float:
    ix1, iy1 = max(a.x1, b.x1), max(a.y1, b.y1)
    ix2, iy2 = min(a.x2, b.x2), min(a.y2, b.y2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    ua = a.w * a.h + b.w * b.h - inter
    return inter / ua if ua > 0 else 0.0


def _centre_inside(inner, outer, margin_frac: float = 0.15) -> bool:
    cx, cy = (inner.x1 + inner.x2) / 2, (inner.y1 + inner.y2) / 2
    mx, my = margin_frac * outer.w, margin_frac * outer.h
    return (outer.x1 - mx <= cx <= outer.x2 + mx
            and outer.y1 - my <= cy <= outer.y2 + my)


def heuristic_vehicle_type(box) -> str:
    """Aspect-only fallback (front vs side view makes this rough by design).

    w/h < 0.75 motorcycle | 0.75-1.35 tempo_auto/auto | 1.35-2.0 car | >=2.0 truck
    Only used when no COCO box matched; `vehicle_type_source` flags it.
    """
    ar = box.w / max(1.0, box.h)
    if ar < 0.75:
        return "motorcycle"
    if ar < 1.35:
        return "tempo_auto"
    if ar < 2.0:
        return "car"
    return "truck"


def best_coco_match(det, coco_dets, min_iou: float = 0.25):
    """Highest-IoU COCO vehicle box for a joint vehicle box (or None)."""
    best, best_iou = None, 0.0
    for c in coco_dets:
        v = _iou(det, c)
        if v > best_iou:
            best, best_iou = c, v
    return best if best_iou >= min_iou else None


def _label_of(d: Detection) -> str:
    return (d.label or "").strip().lower()


def _is_plate(d: Detection) -> bool:
    lab = _label_of(d)
    return lab == "plate" or (lab == "" and d.cls == 0)


def _is_joint_vehicle(d: Detection) -> bool:
    lab = _label_of(d)
    return lab == "vehicle" or (lab == "" and d.cls == 1) or lab in COCO_VEHICLE_TYPES


def expand_box(x1, y1, x2, y2, W, H, mx_frac=0.12, my_frac=0.18):
    mx, my = mx_frac * (x2 - x1), my_frac * (y2 - y1)
    return (int(max(0, x1 - mx)), int(max(0, y1 - my)),
            int(min(W, x2 + mx)), int(min(H, y2 + my)))


def plate_crop(frame: np.ndarray, box) -> np.ndarray:
    """Plate crop for OCR with margin so no character is clipped."""
    H, W = frame.shape[:2]
    x1, y1, x2, y2 = expand_box(box.x1, box.y1, box.x2, box.y2, W, H)
    return frame[y1:y2, x1:x2]


def _ocr_plate(frame, det, ocr):
    """OCR one plate crop. Returns dict; never raises, never invents text."""
    out = {"plate_text": None, "plate_text_raw": None, "ocr_conf": None,
           "valid_format": False, "read_status": "unreadable"}
    if ocr is None:
        out["read_status"] = "ocr_disabled"
        return out
    try:
        crop = plate_crop(frame, det)
        if crop.size == 0 or crop.shape[1] < 24:
            return out
        conf = None
        if hasattr(ocr, "read_detailed"):
            rows = ocr.read_detailed([crop])
            if not rows:
                return out
            raw, conf = rows[0].get("text", ""), rows[0].get("conf")
        else:
            texts = ocr.read_batch([crop])
            raw = texts[0] if texts else ""
        raw_norm = normalise(raw or "")
        if not raw_norm:
            return out
        corr, _ = format_correct(raw_norm)
        valid = is_valid_indian_plate(corr)
        out.update({
            "plate_text_raw": raw_norm,
            "plate_text": corr if valid else raw_norm,
            "ocr_conf": round(float(conf), 4) if conf is not None else None,
            "valid_format": bool(valid),
            # "read" = trust it; anything else is surfaced but flagged, so an
            # integrator never has to display a hallucinated number as fact.
            "read_status": "read" if valid and (conf is None or conf >= 0.40) else "uncertain",
        })
    except Exception:
        pass
    return out


def detect_scene(frame: np.ndarray, plate_detector=None, vehicle_detector=None,
                 ocr=None, plate_conf: float = 0.35, vehicle_conf: float = 0.40,
                 do_ocr: bool = True, min_plate_w: float = 32,
                 min_plate_h: float = 10, source: str = "") -> dict:
    """Detect EVERY vehicle and plate in one full frame. Pure + stateless.

    plate_detector: trained joint model (classes plate/vehicle).
    vehicle_detector: COCO model for car/truck/bus/motorcycle/... (optional;
    without it types come from the aspect heuristic, flagged as such).
    """
    H, W = frame.shape[:2]
    run_conf = min(plate_conf, vehicle_conf)
    joint: list[Detection] = []
    coco: list[Detection] = []
    if plate_detector is not None:
        try:
            got = plate_detector.infer_batch([frame], conf=run_conf)
            joint = got[0] if got else []
        except TypeError:  # detector without the conf override
            got = plate_detector.infer_batch([frame])
            joint = [d for d in (got[0] if got else []) if d.conf >= run_conf]
    if vehicle_detector is not None:
        try:
            got = vehicle_detector.infer_batch([frame], conf=vehicle_conf)
            coco = got[0] if got else []
        except TypeError:
            got = vehicle_detector.infer_batch([frame])
            coco = [d for d in (got[0] if got else []) if d.conf >= vehicle_conf]

    plates = [d for d in joint if _is_plate(d) and d.conf >= plate_conf
              and d.w >= min_plate_w and d.h >= min_plate_h]
    joint_vehicles = [d for d in joint if _is_joint_vehicle(d)
                      and _label_of(d) not in COCO_VEHICLE_TYPES
                      and d.conf >= vehicle_conf]
    coco = [d for d in coco if _label_of(d) in COCO_VEHICLE_TYPES]
    # COCO-only vehicles not covered by a joint vehicle box still count.
    covered = {id(c) for v in joint_vehicles
               for c in [best_coco_match(v, coco)] if c is not None}
    extra_coco = [c for c in coco if id(c) not in covered
                  and not any(_iou(c, v) >= 0.3 for v in joint_vehicles)]

    # --- vehicle entries -------------------------------------------------
    entries = []  # {det, type, type_source, type_conf, conf}
    for v in joint_vehicles:
        m = best_coco_match(v, coco)
        if m is not None:
            entries.append({"det": v, "type": COCO_VEHICLE_TYPES[_label_of(m)],
                            "type_source": "coco_yolo",
                            "type_conf": round(float(m.conf), 4)})
        else:
            entries.append({"det": v, "type": heuristic_vehicle_type(v),
                            "type_source": "heuristic_aspect", "type_conf": None})
    for c in extra_coco:
        entries.append({"det": c, "type": COCO_VEHICLE_TYPES[_label_of(c)],
                        "type_source": "coco_yolo",
                        "type_conf": round(float(c.conf), 4)})
    entries.sort(key=lambda e: -(e["det"].w * e["det"].h))

    # --- plates: OCR + link to tightest containing vehicle ---------------
    plate_objs = []
    for d in sorted(plates, key=lambda x: -x.conf):
        p = {"plate_conf": round(float(d.conf), 4), "_det": d,
             "plate_bbox": box_dict(d.x1, d.y1, d.x2, d.y2, W, H)}
        p.update(_ocr_plate(frame, d, ocr if do_ocr else None))
        owner = None
        for e in entries:
            if _centre_inside(d, e["det"]) and (owner is None
                                                or e["det"].w * e["det"].h < owner["det"].w * owner["det"].h):
                owner = e
        p["_owner"] = owner
        plate_objs.append(p)

    vehicles = []
    for i, e in enumerate(entries, 1):
        mine = [p for p in plate_objs if p["_owner"] is e]
        for p in mine:
            p["vehicle_index"] = i
        color = dominant_color(
            frame, (e["det"].x1, e["det"].y1, e["det"].x2, e["det"].y2),
            exclude_boxes=[(p["_det"].x1, p["_det"].y1, p["_det"].x2, p["_det"].y2)
                           for p in mine if "_det" in p])
        vehicles.append({
            "vehicle_index": i,
            "vehicle_id": f"veh_{i}",
            "vehicle_type": e["type"],
            "vehicle_type_source": e["type_source"],
            "vehicle_type_conf": e["type_conf"],
            "vehicle_conf": round(float(e["det"].conf), 4),
            "vehicle_color": color,
            "vehicle_color_name": color["name"],
            "vehicle_bbox": box_dict(e["det"].x1, e["det"].y1, e["det"].x2, e["det"].y2, W, H),
            "plates": [{k: v for k, v in p.items() if not k.startswith("_")} for p in mine],
            # Convenience mirroring for the common one-plate case:
            "plate": ({k: v for k, v in mine[0].items() if not k.startswith("_")}
                      if mine else None),
        })
    orphans = [p for p in plate_objs if p["_owner"] is None]
    for p in orphans:
        p["vehicle_index"] = None
        vehicles.append({
            "vehicle_index": len(vehicles) + 1,
            "vehicle_id": f"veh_{len(vehicles) + 1}",
            "vehicle_type": "unknown",
            "vehicle_type_source": "plate_only",
            "vehicle_type_conf": None,
            "vehicle_conf": None,
            "vehicle_color": {"name": "unknown", "hex": None, "share": 0.0},
            "vehicle_color_name": "unknown",
            "vehicle_bbox": None,  # never invent a box around a bare plate
            "plates": [{k: v for k, v in p.items() if not k.startswith("_")}],
            "plate": {k: v for k, v in p.items() if not k.startswith("_")},
        })
    for p in plate_objs:
        p.pop("_owner", None)
        p.pop("_det", None)
    for i, v in enumerate(vehicles, 1):
        v["vehicle_index"] = i
        v["vehicle_id"] = f"veh_{i}"
        for p in v["plates"]:
            p["vehicle_index"] = i
        if v.get("plate") is not None and v["plates"]:
            v["plate"] = v["plates"][0]

    flat_plates = [p for v in vehicles for p in v["plates"]]
    return {
        "schema_version": 1,
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "ts": time.time(),
        "source": source,
        "image": {"width": int(W), "height": int(H)},
        "counts": {
            "vehicles": len(vehicles),
            "plates": len(flat_plates),
            "plates_read": sum(1 for p in flat_plates if p["read_status"] == "read"),
        },
        "vehicles": vehicles,
        "plates": flat_plates,
        "notes": NOTES,
    }


def _draw_label(vis, x1, y1, text, color, font, fs, thick):
    import cv2
    (tw, th), _ = cv2.getTextSize(text, font, fs, thick)
    x1, y1 = int(x1), int(y1)
    top = y1 - th - 6
    if top < 2:  # box at frame edge: put the label inside, below the top edge
        top = y1 + 2
    cv2.rectangle(vis, (x1, top), (min(vis.shape[1] - 1, x1 + tw + 4), top + th + 6), color, -1)
    cv2.putText(vis, text, (x1 + 2, top + th + 2), font, fs,
                (0, 0, 0), thick, cv2.LINE_AA)


def draw_scene(frame: np.ndarray, scene: dict) -> np.ndarray:
    """Annotated copy: ONLY real detected boxes (vehicle + plate), labelled."""
    import cv2
    vis = frame.copy()
    H, W = vis.shape[:2]
    thick = max(2, int(round(W / 640.0)))
    fs = max(0.5, W / 1600.0)
    font = cv2.FONT_HERSHEY_SIMPLEX

    def label(x1, y1, text, color):
        _draw_label(vis, x1, y1, text, color, font, fs, thick)

    for v in scene.get("vehicles", []):
        vb = v.get("vehicle_bbox")
        if vb:
            cv2.rectangle(vis, (vb["x1"], vb["y1"]), (vb["x2"], vb["y2"]), (255, 170, 0), thick)
            t = v.get("vehicle_type") or "vehicle"
            if v.get("vehicle_type_conf") is not None:
                t += f" {v['vehicle_type_conf']:.2f}"
            label(vb["x1"], vb["y1"], t, (255, 170, 0))
        for p in v.get("plates", []):
            pb = p["plate_bbox"]
            cv2.rectangle(vis, (pb["x1"], pb["y1"]), (pb["x2"], pb["y2"]), (0, 220, 0), thick)
            txt = p.get("plate_text") or "PLATE"
            label(pb["x1"], pb["y1"], txt, (0, 220, 0) if p.get("read_status") == "read" else (0, 200, 255))
    return vis


def draw_evidence_boxes(frame: np.ndarray, vehicle_box=None, plate_box=None,
                        plate_text: str = "", vehicle_type: str = "") -> np.ndarray:
    """Annotated copy for a live-pipeline event (boxes already in pixels)."""
    import cv2
    vis = frame.copy()
    H, W = vis.shape[:2]
    thick = max(2, int(round(W / 640.0)))
    fs = max(0.5, W / 1600.0)
    font = cv2.FONT_HERSHEY_SIMPLEX

    def label(x1, y1, text, color):
        _draw_label(vis, x1, y1, text, color, font, fs, thick)

    if vehicle_box is not None:
        x1, y1, x2, y2 = (int(v) for v in vehicle_box)
        cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 170, 0), thick)
        label(x1, y1, vehicle_type or "VEHICLE", (255, 170, 0))
    if plate_box is not None:
        x1, y1, x2, y2 = (int(v) for v in plate_box)
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 220, 0), thick)
        label(x1, y1, plate_text or "PLATE", (0, 220, 0))
    return vis


def save_full_frame(frame: np.ndarray, out_dir, cam_id: str, tag_text: str = "",
                    annotated: Optional[np.ndarray] = None,
                    quality: int = 92, ts: Optional[float] = None) -> dict:
    """Save ONE whole-traffic photo at native resolution (+ annotated copy).

    This replaces crop-saving as the evidence photo: the full frame always
    contains the vehicle, can never be a road-only crop, and a single event
    produces exactly one photo pair. Returns {full_path, annotated_path}.
    """
    import cv2
    ts = time.time() if ts is None else ts
    day = time.strftime("%Y%m%d", time.localtime(ts))
    clock = time.strftime("%H%M%S", time.localtime(ts))
    ms = int((ts % 1) * 1000)
    safe = "".join(c for c in (tag_text or "").upper() if c.isalnum()) or "SCENE"
    d = Path(out_dir) / str(cam_id) / day
    d.mkdir(parents=True, exist_ok=True)
    base = f"{clock}{ms:03d}_{safe}"
    out = {"full_path": None, "annotated_path": None}
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if ok:
        p = d / f"{base}_full.jpg"
        p.write_bytes(buf.tobytes())
        out["full_path"] = str(p)
    if annotated is not None:
        ok, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if ok:
            p = d / f"{base}_annotated.jpg"
            p.write_bytes(buf.tobytes())
            out["annotated_path"] = str(p)
    return out


def grab_frame(source: str, attempts: int = 6):
    """Pull ONE fresh full-resolution frame from an RTSP/URL/webcam/file.

    Returns the frame (BGR ndarray at native camera resolution) or None.
    Used by the API when no live worker is holding that camera open.
    """
    import cv2
    is_index = str(source).strip().isdigit()
    cap = None
    try:
        if is_index:
            cap = cv2.VideoCapture(int(source))
        elif "rtsp" in str(source).lower():
            os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = \
                "rtsp_transport;tcp|timeout;8000000"
            params = []
            if hasattr(cv2, "CAP_PROP_OPEN_TIMEOUT_MSEC"):
                params += [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 12000]
            if hasattr(cv2, "CAP_PROP_READ_TIMEOUT_MSEC"):
                params += [cv2.CAP_PROP_READ_TIMEOUT_MSEC, 12000]
            try:
                cap = cv2.VideoCapture(source, cv2.CAP_FFMPEG, params)
            except TypeError:
                cap = cv2.VideoCapture(source, cv2.CAP_FFMPEG)
        else:
            cap = cv2.VideoCapture(source)
        if cap is None or not cap.isOpened():
            return None
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        for _ in range(max(1, attempts)):
            ok, frame = cap.read()
            if ok and frame is not None and frame.size:
                return frame
        return None
    except Exception:
        return None
    finally:
        if cap is not None:
            cap.release()
