"""CCTV-scale plate-recall test set: UVH-26 VAL frames (1920x1080 Bengaluru CCTV) with a real
plate pasted over each privacy-blurred plate.

UVH-26 blurs every plate, so it cannot measure plate recall as-is. datasets/det8/labels/val
holds the plate positions found on those frames (old detector, centre inside a GT vehicle).
Here a real plate crop from datasets/typed TRAIN (never val/test) is pasted into every such box
at least --min-w px wide (aspect-matched, brightness-matched, feathered; see
paste_real_plates.py), and the pasted boxes become the ground truth (YOLO class 0).

It is a proxy (pasted plates are sharper and flatter than real ones), useful for comparing
detection modes on small plates in large cluttered frames, not as an absolute accuracy.

  python training/make_pasted_cctv_set.py --out <dir> [--n 500] [--min-w 30]
Writes <dir>/images/*.jpg, <dir>/labels/*.txt, <dir>/list.txt
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
from paste_real_plates import imread, load_sources, paste  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--min-w", type=float, default=30.0)
    ap.add_argument("--seed", type=int, default=11)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    out = Path(a.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)
    sources = load_sources(3000, rng)
    one_row = [s for s in sources if s[1] >= 2.6]
    two_row = [s for s in sources if s[1] < 2.6]
    lbls = sorted((ROOT / "datasets/det8/labels/val").glob("uvh_*.txt"))
    rng.shuffle(lbls)
    made, plates, listing = 0, 0, []
    for lbl in lbls:
        if made >= a.n:
            break
        rows = [r.split() for r in lbl.read_text().splitlines() if r.startswith("0 ")]
        if not rows:
            continue
        im = imread(ROOT / "datasets/uvh26/images/val" / (lbl.stem + ".jpg"))
        if im is None:
            continue
        H, W = im.shape[:2]
        gt = []
        for r in rows:
            cx, cy, w, h = (float(v) for v in r[1:5])
            if w * W < a.min_w:
                continue
            box = (max(0, int(round((cx - w / 2) * W))), max(0, int(round((cy - h / 2) * H))),
                   min(W, int(round((cx + w / 2) * W))), min(H, int(round((cy + h / 2) * H))))
            asp = (box[2] - box[0]) / max(1, box[3] - box[1])
            pool = one_row if asp >= 2.6 and one_row else two_row if two_row else sources
            if paste(im, box, rng.choice(pool)[0], rng):
                x1, y1, x2, y2 = box
                gt.append(f"0 {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}")
        if not gt:
            continue
        dst = out / "images" / (lbl.stem + ".jpg")
        cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tofile(str(dst))
        (out / "labels" / (lbl.stem + ".txt")).write_text("\n".join(gt) + "\n")
        listing.append(str(dst))
        made += 1
        plates += len(gt)
    (out / "list.txt").write_text("\n".join(listing) + "\n", encoding="utf-8")
    print({"images": made, "pasted_plates": plates, "source_plates": len(sources)})


if __name__ == "__main__":
    main()
