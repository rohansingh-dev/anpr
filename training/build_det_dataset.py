"""Build the 8-class Indian ANPR detection dataset (plate + 7 vehicle types).

Sources
  datasets/typed/      27 k images, plates (GT) + vehicles typed by refine_typed_labels.py
  datasets/uvh26/ 5.8 k Bengaluru CCTV frames (UVH-26, CC BY 4.0) with GT vehicle
                      types; plates are NOT annotated there, so they are pseudo-labelled
                      with the current plate detector (det26-s3) at 1280 px, conf >= 0.30,
                      and kept only when the plate centre lies inside a GT vehicle box.
  hard negatives      crops around the field false positives (vests, foliage, asphalt)
                      from training/hardneg/old_events_labels.json, empty label files.

Output  datasets/det8/{images,labels}/{train,val}  (hardlinks; labels written fresh)
        datasets/det8/det8.yaml
Usage   python training/build_det_dataset.py [--plate-conf 0.30] [--no-negatives]
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "datasets/det8"
NAMES = ["plate", "car", "motorcycle", "auto_rickshaw", "tempo", "truck", "bus", "bicycle"]


def link(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def read_rows(p: Path):
    if not p.exists():
        return []
    return [r.split() for r in p.read_text().splitlines() if len(r.split()) >= 5]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plate-conf", type=float, default=0.30)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--no-negatives", action="store_true")
    a = ap.parse_args()
    stats = {"typed": 0, "uvh": 0, "uvh_plates": 0, "negatives": 0}

    # 1. datasets/typed: hardlink images, copy refined labels
    for split in ("train", "val"):
        for img in sorted((ROOT / "datasets/typed/images" / split).glob("*.*")):
            lbl = ROOT / "datasets/typed/labels" / split / (img.stem + ".txt")
            link(img, OUT / "images" / split / img.name)
            (OUT / "labels" / split).mkdir(parents=True, exist_ok=True)
            (OUT / "labels" / split / (img.stem + ".txt")).write_text(lbl.read_text() if lbl.exists() else "")
            stats["typed"] += 1

    # 2. UVH-26 with pseudo-labelled plates
    from ultralytics import YOLO
    det = YOLO(str(ROOT / "runs/detect/det26-s3/weights/best.pt"))
    for split in ("train", "val"):
        imgs = sorted((ROOT / "datasets/uvh26/images" / split).glob("*.jpg"))
        for s in range(0, len(imgs), 8):
            batch = imgs[s:s + 8]
            res = det.predict([str(p) for p in batch], imgsz=a.imgsz, conf=a.plate_conf, iou=0.5, classes=[0],
                              verbose=False, half=True)
            for p, r in zip(batch, res):
                rows = read_rows(ROOT / "datasets/uvh26/labels" / split / (p.stem + ".txt"))
                Hh, Ww = r.orig_shape
                veh = []
                for t in rows:
                    cx, cy, w, h = (float(v) for v in t[1:5])
                    veh.append(((cx - w / 2) * Ww, (cy - h / 2) * Hh, (cx + w / 2) * Ww, (cy + h / 2) * Hh))
                plates = []
                if r.boxes is not None:
                    for b in r.boxes.xyxy.cpu().numpy():
                        x1, y1, x2, y2 = map(float, b)
                        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                        if any(v[0] <= cx <= v[2] and v[1] <= cy <= v[3] for v in veh):
                            plates.append(f"0 {cx / Ww:.6f} {cy / Hh:.6f} {(x2 - x1) / Ww:.6f} {(y2 - y1) / Hh:.6f}")
                link(p, OUT / "images" / split / p.name)
                (OUT / "labels" / split).mkdir(parents=True, exist_ok=True)
                (OUT / "labels" / split / (p.stem + ".txt")).write_text(
                    "\n".join(plates + [" ".join(t) for t in rows]) + "\n")
                stats["uvh"] += 1
                stats["uvh_plates"] += len(plates)
            if s % 400 == 0:
                print(f"uvh {split} {s}/{len(imgs)} plates so far {stats['uvh_plates']}", flush=True)

    # 3. hard negatives: the field false-positive scenes (context crops) with empty labels
    if not a.no_negatives:
        # Only scenes WITHOUT any vehicle: several context crops contain a scooter or a
        # rickshaw whose real plate must not be taught as background.
        coco = YOLO(str(ROOT / "training/weights/yolo26s.pt"))
        field = json.loads((ROOT / "training/hardneg/old_events_labels.json").read_text())
        # Keep the field TEST split (camera .82 from 09:00, as in train_plate_verifier.py) out
        # of training so end-to-end field numbers stay honest.
        ts = {}
        for ev in (ROOT / "evidence/live").glob("*/events.csv"):
            for r in csv.DictReader(open(ev, encoding="utf-8")):
                ts[r["plate_image"]] = r["timestamp"]
        skipped, held_out = 0, 0
        for i, f in enumerate(x for x in field if x["label"] == "fp"):
            stamp = ts.get(f["plate_image"], "")
            hour = int(stamp[11:13]) if len(stamp) >= 13 and stamp[11:13].isdigit() else 0
            if f["camera"] == "103.134.114.82" and hour >= 9:
                held_out += 1
                continue
            src = Path(f["vehicle_image"])
            if not src.exists():
                continue
            im = cv2.imdecode(np.fromfile(str(src), np.uint8), cv2.IMREAD_COLOR)
            if im is None or min(im.shape[:2]) < 64:
                continue
            v1 = det.predict(im, imgsz=640, conf=0.25, classes=[1], verbose=False)[0]
            v2 = coco.predict(im, imgsz=640, conf=0.25, classes=[1, 2, 3, 5, 7], verbose=False)[0]
            if (v1.boxes is not None and len(v1.boxes)) or (v2.boxes is not None and len(v2.boxes)):
                skipped += 1
                continue
            split = "val" if i % 10 == 0 else "train"
            dst = OUT / "images" / split / f"hardneg_{i:04d}.jpg"
            dst.parent.mkdir(parents=True, exist_ok=True)
            cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tofile(str(dst))
            (OUT / "labels" / split / f"hardneg_{i:04d}.txt").write_text("")
            stats["negatives"] += 1
        stats["negatives_skipped_vehicle_present"] = skipped
        stats["negatives_held_out_field_test"] = held_out

    (OUT / "det8.yaml").write_text(
        f"path: {OUT.as_posix()}\ntrain: images/train\nval: images/val\nnames: {NAMES}\n")
    print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    main()
