"""Replace the privacy-blurred plates in the UVH-26 frames of datasets/det8 with real plates.

UVH-26 blurs every licence plate (and faces) after annotation, for privacy (UVH-26 paper,
"anonymization"). build_det_dataset.py pseudo-labelled those plate positions with the
old detector, so as-is the new detector would learn "a smooth blurred rectangle on a
vehicle is a plate", which makes it propose plates on random smooth patches.

This script pastes a REAL plate crop (from datasets/typed TRAIN images, never val/test)
into every pseudo-plate box of every uvh_* image in datasets/det8 (train and val):
aspect-matched (single- vs two-row), resized with area interpolation to the box,
brightness matched to the region, lightly blurred to the frame's softness and
feather-blended. Labels are unchanged: those boxes are plates again, and they look
like plates at real CCTV scale.

datasets/det8 images are hardlinks to datasets/uvh26; the link is removed before a
new file is written, so the original UVH-26 files are never modified.

  python training/paste_real_plates.py [--max-sources 8000] [--seed 0]
"""
from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DET8 = ROOT / "datasets/det8"
TYPED = ROOT / "datasets/typed"


def imread(p: Path):
    d = np.fromfile(str(p), np.uint8)
    return cv2.imdecode(d, cv2.IMREAD_COLOR) if d.size else None


def load_sources(max_n: int, rng: random.Random):
    """Real plate crops from datasets/typed TRAIN (class 0), reasonably sharp and large."""
    lbls = sorted((TYPED / "labels/train").glob("*.txt"))
    rng.shuffle(lbls)
    out = []
    for lbl in lbls:
        rows = [r.split() for r in lbl.read_text().splitlines() if r.startswith("0 ")]
        if not rows:
            continue
        img_p = next((TYPED / "images/train" / (lbl.stem + e) for e in (".jpg", ".jpeg", ".png", ".bmp", ".webp")
                      if (TYPED / "images/train" / (lbl.stem + e)).exists()), None)
        if img_p is None:
            continue
        im = imread(img_p)
        if im is None:
            continue
        H, W = im.shape[:2]
        for r in rows:
            cx, cy, w, h = (float(v) for v in r[1:5])
            x1, y1 = int((cx - w / 2) * W), int((cy - h / 2) * H)
            x2, y2 = int((cx + w / 2) * W), int((cy + h / 2) * H)
            x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
            if x2 - x1 < 60 or y2 - y1 < 18:
                continue
            crop = im[y1:y2, x1:x2]
            g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            if cv2.Laplacian(g, cv2.CV_64F).var() < 60:  # skip blurry sources
                continue
            out.append((crop.copy(), (x2 - x1) / (y2 - y1)))
            if len(out) >= max_n:
                return out
    return out


def paste(dst: np.ndarray, box, src: np.ndarray, rng: random.Random):
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    if bw < 6 or bh < 4:
        return False
    s = cv2.resize(src, (bw, bh), interpolation=cv2.INTER_AREA if src.shape[1] > bw else cv2.INTER_LINEAR)
    region = dst[y1:y2, x1:x2]
    # brightness: move the plate's mean luminance towards the region's (the blur keeps the
    # local illumination), keep the plate's own contrast and colour
    s_lab = cv2.cvtColor(s, cv2.COLOR_BGR2LAB).astype(np.float32)
    r_lab = cv2.cvtColor(region, cv2.COLOR_BGR2LAB).astype(np.float32)
    shift = (r_lab[..., 0].mean() - s_lab[..., 0].mean()) * rng.uniform(0.5, 0.9)
    s_lab[..., 0] = np.clip(s_lab[..., 0] + shift, 0, 255)
    s = cv2.cvtColor(s_lab.astype(np.uint8), cv2.COLOR_LAB2BGR)
    # CCTV softness: small plates get a light blur
    if bh < 40 and rng.random() < 0.7:
        s = cv2.GaussianBlur(s, (3, 3), rng.uniform(0.3, 0.9))
    # feathered alpha so there is no hard seam
    a = np.ones((bh, bw), np.float32)
    f = max(1, min(bw, bh) // 12)
    for i in range(f):
        v = (i + 1) / (f + 1)
        a[i, :] = np.minimum(a[i, :], v)
        a[-1 - i, :] = np.minimum(a[-1 - i, :], v)
        a[:, i] = np.minimum(a[:, i], v)
        a[:, -1 - i] = np.minimum(a[:, -1 - i], v)
    a = a[..., None]
    dst[y1:y2, x1:x2] = (a * s + (1 - a) * region).astype(np.uint8)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-sources", type=int, default=8000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    sources = load_sources(a.max_sources, rng)
    if not sources:
        raise SystemExit("no source plates found")
    one_row = [s for s in sources if s[1] >= 2.6]
    two_row = [s for s in sources if s[1] < 2.6]
    print(f"source plates: {len(sources)} ({len(one_row)} single-row, {len(two_row)} two-row)", flush=True)
    stats = {"images": 0, "pasted": 0, "skipped_small": 0}
    for split in ("train", "val"):
        for lbl in sorted((DET8 / "labels" / split).glob("uvh_*.txt")):
            rows = [r.split() for r in lbl.read_text().splitlines() if r.startswith("0 ")]
            if not rows:
                continue
            img_p = DET8 / "images" / split / (lbl.stem + ".jpg")
            im = imread(img_p)
            if im is None:
                continue
            H, W = im.shape[:2]
            n = 0
            for r in rows:
                cx, cy, w, h = (float(v) for v in r[1:5])
                box = (max(0, int(round((cx - w / 2) * W))), max(0, int(round((cy - h / 2) * H))),
                       min(W, int(round((cx + w / 2) * W))), min(H, int(round((cy + h / 2) * H))))
                asp = (box[2] - box[0]) / max(1, box[3] - box[1])
                pool = one_row if asp >= 2.6 and one_row else two_row if two_row else sources
                src = rng.choice(pool)[0]
                if paste(im, box, src, rng):
                    n += 1
                else:
                    stats["skipped_small"] += 1
            if n:
                os.remove(img_p)  # break the hardlink: never write into the datasets/uvh26 originals
                cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tofile(str(img_p))
                stats["images"] += 1
                stats["pasted"] += n
            if stats["images"] % 1000 == 0 and n:
                print(stats, flush=True)
    (DET8 / "PASTED_UVH_PLATES.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    main()
