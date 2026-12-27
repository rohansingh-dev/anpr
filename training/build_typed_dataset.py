"""Build datasets/typed/: plate + Indian vehicle classes for ONE unified detector.

Why: the deployed joint model only says "vehicle", so a second COCO model
(no auto-rickshaw / tempo class) had to run on every frame to guess a type.
One detector that emits plate + Indian vehicle types removes that second
inference and labels autos / tempos / tractors properly.

Label sources (plate rows are copied byte-exact, never touched):
  * vehicle boxes  = existing GT vehicle rows  U  COCO-YOLO (yolo26s.pt)
    detections the GT missed (bike images had motorcycles unlabeled; ~60% of
    scene images had no vehicle rows at all);
  * vehicle TYPE   = CLIP zero-shot on the box crop with Indian-traffic
    prompts, blended with the COCO class as a prior.

Output (images are hard links, no extra disk):
  datasets/typed/images/{train,val}/*.jpg   datasets/typed/labels/{train,val}/*.txt
  datasets/typed/typed.yaml                 datasets/typed/audit.csv (every decision)

Usage:  python training/build_typed_dataset.py [--limit 200]
"""
from __future__ import annotations

import argparse
import csv
import os
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent

CLASSES = ["plate", "car", "motorcycle", "auto_rickshaw", "tempo",
           "truck", "bus", "bicycle", "tractor"]
VEH = CLASSES[1:]

PROMPTS = {
    "car": ["a photo of a car", "a photo of a hatchback car", "a photo of a sedan car",
            "a photo of an SUV", "a photo of a jeep", "a photo of a passenger van",
            "the rear of a car with a number plate"],
    "motorcycle": ["a photo of a motorcycle", "a photo of a motorbike", "a photo of a scooter",
                   "a photo of a person riding a motorcycle", "a photo of a moped",
                   "the rear of a motorcycle with a number plate"],
    "auto_rickshaw": ["a photo of an auto rickshaw", "a photo of a three-wheeled auto rickshaw",
                      "a photo of a tuk-tuk", "a photo of an Indian autorickshaw",
                      "a photo of an electric rickshaw", "a photo of a yellow and green auto rickshaw"],
    "tempo": ["a photo of a small goods carrier mini truck", "a photo of a pickup truck",
              "a photo of a Tata Ace mini truck", "a photo of a three-wheeled cargo tempo",
              "a photo of a light commercial goods vehicle", "a photo of a small delivery truck"],
    "truck": ["a photo of a large truck", "a photo of a heavy lorry", "a photo of a tanker truck",
              "a photo of a tipper dump truck", "a photo of a container truck",
              "a photo of a multi-axle goods truck"],
    "bus": ["a photo of a bus", "a photo of a public transport bus", "a photo of a school bus",
            "a photo of a minibus", "a photo of a coach bus"],
    "bicycle": ["a photo of a bicycle", "a photo of a person riding a bicycle",
                "a photo of a cycle rickshaw"],
    "tractor": ["a photo of a tractor", "a photo of a farm tractor with a trolley",
                "a photo of an agricultural tractor on a road"],
}

# COCO id -> prior over our vehicle classes (COCO confuses autos with car /
# motorcycle and tempos with truck / car, so the prior is deliberately soft).
COCO_IDS = [1, 2, 3, 5, 7]  # bicycle, car, motorcycle, bus, truck
COCO_PRIOR = {
    2: {"car": 0.70, "tempo": 0.10, "auto_rickshaw": 0.15, "truck": 0.05},
    3: {"motorcycle": 0.85, "auto_rickshaw": 0.08, "bicycle": 0.07},
    5: {"bus": 0.90, "truck": 0.10},
    7: {"truck": 0.50, "tempo": 0.40, "car": 0.05, "tractor": 0.05},
    1: {"bicycle": 0.85, "motorcycle": 0.15},
}
W_CLIP = 0.7


def label_path(img: str) -> Path:
    s = img.strip()
    for a, b in (("\\images\\", "\\labels\\"), ("/images/", "/labels/")):
        if a in s:
            return Path(s.replace(a, b)).with_suffix(".txt")
    return Path(s).with_suffix(".txt")


def read_list(p: Path) -> list[str]:
    return [l.strip() for l in p.read_text(encoding="utf-8-sig").splitlines() if l.strip()]


def imread(p: str):
    data = np.fromfile(p, dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


def iou(a, b) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def inside_frac(a, b) -> float:
    """Fraction of box a's area inside box b."""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    return inter / area


class ClipTyper:
    def __init__(self, device: str):
        import open_clip
        self.device = device
        self.model, _, self.pre = open_clip.create_model_and_transforms(
            "ViT-B-16", pretrained="dfn2b", device=device)
        self.model.eval()
        tok = open_clip.get_tokenizer("ViT-B-16")
        feats = []
        with torch.no_grad(), torch.autocast(device_type="cuda", enabled=device == "cuda"):
            for c in VEH:
                t = self.model.encode_text(tok(PROMPTS[c]).to(device)).float()
                t = t / t.norm(dim=-1, keepdim=True)
                m = t.mean(0)
                feats.append(m / m.norm())
        self.text = torch.stack(feats)  # [C, D]

    @torch.no_grad()
    def probs(self, crops_bgr: list[np.ndarray]) -> np.ndarray:
        from PIL import Image
        if not crops_bgr:
            return np.zeros((0, len(VEH)), np.float32)
        x = torch.stack([self.pre(Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB)))
                         for c in crops_bgr]).to(self.device)
        with torch.autocast(device_type="cuda", enabled=self.device == "cuda"):
            f = self.model.encode_image(x).float()
        f = f / f.norm(dim=-1, keepdim=True)
        return (100.0 * f @ self.text.T).softmax(-1).cpu().numpy()


def crop_pad(img, b, pad=0.06):
    H, W = img.shape[:2]
    w, h = b[2] - b[0], b[3] - b[1]
    x1, y1 = int(max(0, b[0] - pad * w)), int(max(0, b[1] - pad * h))
    x2, y2 = int(min(W, b[2] + pad * w)), int(min(H, b[3] + pad * h))
    return img[y1:y2, x1:x2]


def process_split(name, lists, out, coco, typer, limit, audit, stats):
    imgs = []
    for lst in lists:
        imgs += read_list(lst)
    if limit:
        imgs = imgs[:limit]
    (out / "images" / name).mkdir(parents=True, exist_ok=True)
    (out / "labels" / name).mkdir(parents=True, exist_ok=True)
    B = 16
    for s in range(0, len(imgs), B):
        paths = imgs[s:s + B]
        frames = [imread(p) for p in paths]
        ok = [(p, f) for p, f in zip(paths, frames) if f is not None]
        if not ok:
            continue
        res = coco.predict([f for _, f in ok], imgsz=640, conf=0.30, classes=COCO_IDS,
                           agnostic_nms=True, iou=0.6, verbose=False, half=True)
        for (p, img), r in zip(ok, res):
            H, W = img.shape[:2]
            plate_rows, gt_veh = [], []
            lp = label_path(p)
            if lp.exists():
                for row in lp.read_text().splitlines():
                    t = row.split()
                    if len(t) < 5:
                        continue
                    if t[0] == "0":
                        plate_rows.append(row.strip())
                    elif t[0] == "1":
                        cx, cy, w, h = (float(v) for v in t[1:5])
                        gt_veh.append([(cx - w / 2) * W, (cy - h / 2) * H,
                                       (cx + w / 2) * W, (cy + h / 2) * H])
            coco_d = []
            if r.boxes is not None and len(r.boxes):
                for xyxy, c, cf in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy(),
                                       r.boxes.conf.cpu().numpy()):
                    coco_d.append((list(map(float, xyxy)), int(c), float(cf)))
            # candidates: (box, source, coco_cls, coco_conf)
            cands = []
            used = set()
            for g in gt_veh:
                best, bi = None, 0.45
                for k, (cb, cc, cf) in enumerate(coco_d):
                    v = iou(g, cb)
                    if v >= bi:
                        best, bi = k, v
                if best is not None:
                    used.add(best)
                    cands.append((g, "gt", coco_d[best][1], coco_d[best][2]))
                else:
                    cands.append((g, "gt", None, None))
            for k, (cb, cc, cf) in enumerate(coco_d):
                if k in used or cf < 0.50:
                    continue
                if min(cb[2] - cb[0], cb[3] - cb[1]) < 20:
                    continue
                if any(iou(cb, c[0]) >= 0.30 or inside_frac(cb, c[0]) >= 0.7 for c in cands):
                    continue
                cands.append((cb, "coco", cc, cf))
            crops = [crop_pad(img, c[0]) for c in cands]
            keep = [i for i, c in enumerate(crops) if c.size and min(c.shape[:2]) >= 4]
            pr = typer.probs([crops[i] for i in keep])
            rows = list(plate_rows)
            for j, i in enumerate(keep):
                box, src, cc, cf = cands[i]
                prior = np.full(len(VEH), 1.0 / len(VEH), np.float32)
                if cc is not None:
                    prior = np.array([COCO_PRIOR[cc].get(v, 0.0) for v in VEH], np.float32)
                final = W_CLIP * pr[j] + (1 - W_CLIP) * prior
                ci = int(final.argmax())
                cls_name = VEH[ci]
                x1, y1, x2, y2 = (max(0.0, box[0]), max(0.0, box[1]),
                                  min(float(W), box[2]), min(float(H), box[3]))
                if x2 - x1 < 2 or y2 - y1 < 2:
                    continue
                rows.append(f"{ci + 1} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} "
                            f"{(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}")
                top = np.argsort(-pr[j])[:2]
                stats[(name, cls_name, src)] = stats.get((name, cls_name, src), 0) + 1
                audit.writerow([name, "", p, f"{x1:.0f}", f"{y1:.0f}", f"{x2:.0f}", f"{y2:.0f}",
                                src, cc if cc is not None else "", f"{cf:.3f}" if cf else "",
                                VEH[top[0]], f"{pr[j][top[0]]:.3f}", VEH[top[1]],
                                f"{pr[j][top[1]]:.3f}", cls_name, f"{final[ci]:.3f}"])
            src_p = Path(p)
            parent = src_p.parent.name.replace(" ", "_")
            stem = f"{parent}__{src_p.stem}"[:150]
            dst_img = out / "images" / name / (stem + src_p.suffix.lower())
            if not dst_img.exists():
                try:
                    os.link(src_p, dst_img)
                except OSError:
                    shutil.copy2(src_p, dst_img)
            (out / "labels" / name / (stem + ".txt")).write_text(
                "\n".join(rows) + ("\n" if rows else ""))
        done = min(s + B, len(imgs))
        if done % 800 < B or done == len(imgs):
            print(f"[{name}] {done}/{len(imgs)}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "datasets/typed"))
    ap.add_argument("--limit", type=int, default=0, help="per split, for smoke tests")
    a = ap.parse_args()
    # Check before opening anything: a run without its sources would empty the existing audit.csv.
    # They were taken out of the workspace on 2026-12-23; datasets/typed itself is complete.
    lists = [ROOT / "dataset_det2/val_pv.txt", ROOT / "dataset_bikes/det5_bikes_val.txt",
             ROOT / "dataset_bikes/det5_bikes_train.txt", ROOT / "dataset_det2/train_scene.txt"]
    missing = [str(p) for p in lists if not p.exists()]
    if missing:
        sys.exit("source lists not found, nothing was changed: " + ", ".join(missing))
    from ultralytics import YOLO
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    coco = YOLO(str(ROOT / "training/weights/yolo26s.pt"))
    typer = ClipTyper(dev)
    stats: dict = {}
    with open(out / "audit.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["split", "_", "image", "x1", "y1", "x2", "y2", "source", "coco_cls",
                    "coco_conf", "clip_top1", "p1", "clip_top2", "p2", "final", "final_p"])
        process_split("val", [ROOT / "dataset_det2/val_pv.txt",
                              ROOT / "dataset_bikes/det5_bikes_val.txt"],
                      out, coco, typer, a.limit, w, stats)
        process_split("train", [ROOT / "dataset_bikes/det5_bikes_train.txt",
                                ROOT / "dataset_det2/train_scene.txt"],
                      out, coco, typer, a.limit, w, stats)
    (out / "typed.yaml").write_text(
        f"path: {out.as_posix()}\ntrain: images/train\nval: images/val\n"
        f"names: {CLASSES}\n")
    for k in sorted(stats):
        print(k, stats[k])


if __name__ == "__main__":
    sys.exit(main())
