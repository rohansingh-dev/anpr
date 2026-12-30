"""Adds photos with labelled plates to the plate detector's training set, laid out as the server shows them.

  python training/add_plate_photos.py --found a.json b.json --out datasets/plate_crops_v2

--found: per photo its path, vehicles and plates as `anpr detect` finds them: [{"p", "v": [[x1, y1, x2, y2, conf]], "pl": [[.., verifier]]}].
The plate labels are the YOLO files next to the photos (images/ -> labels/). --out gets hard links to datasets/plate_crops plus
new pictures: `new9_` (3x3 photos), `new4_` (2x2) and `new1_` (one photo). One in ten originals goes to val as `new..._`;
copies of one original (same name before ".rf.") stay on one side. Rotated copies, and photos where the verifier is sure
of a plate that nobody labelled, are left out.
"""
import argparse
import json
import os
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plate_crops as pc  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OLD = ROOT / "datasets/plate_crops"


def plates_of(photo, W, H):
    f = Path(photo.replace("/images/", "/labels/")).with_suffix(".txt")
    out = []
    for r in f.read_text().splitlines():
        t = [float(x) for x in r.split()]
        if len(t) == 5:
            x, y, w, h = t[1:]
            out.append(((x - w / 2) * W, (y - h / 2) * H, (x + w / 2) * W, (y + h / 2) * H))
        elif len(t) > 6:
            out.append((min(t[1::2]) * W, min(t[2::2]) * H, max(t[1::2]) * W, max(t[2::2]) * H))
    return out


def load(rec, why):
    im = cv2.imdecode(np.fromfile(rec["p"], np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        return None
    H, W = im.shape[:2]
    plates = plates_of(rec["p"], W, H)
    if not plates or any(b[2] - b[0] < 0.85 * (b[3] - b[1]) for b in plates):
        why["no plate, or rotated"] += 1
        return None
    if any(q[4] >= 0.9 and not any(pc.iou(q[:4], b) >= 0.3 for b in plates) for q in rec["pl"]):
        why["a plate without a label"] += 1
        return None
    why["used"] += 1
    return im, plates, [v[:4] for v in rec["v"] if v[4] >= 0.5]


def compose(items, g):
    """g x g photos in one input, with labels (0 plate, 1 vehicle)."""
    out, rows, c = np.full((640, 640, 3), 114, np.uint8), [], 640 // g
    for i, (im, plates, vehicles) in enumerate(items):
        H, W = im.shape[:2]
        x0, y0, s = (i % g) * c, (i // g) * c, (c - (4 if g > 1 else 0)) / max(H, W)
        w, h = max(1, int(W * s)), max(1, int(H * s))
        out[y0:y0 + h, x0:x0 + w] = cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
        for k, boxes in ((0, plates), (1, vehicles)):
            for b in boxes:
                x1, y1, x2, y2 = (min(max(v, 0), m) * s for v, m in zip(b, (W, H, W, H)))
                if x2 - x1 >= 4 and y2 - y1 >= 2:
                    rows.append(f"{k} {(x0 + (x1 + x2) / 2) / 640:.6f} {(y0 + (y1 + y2) / 2) / 640:.6f} {(x2 - x1) / 640:.6f} {(y2 - y1) / 640:.6f}")
    return out, rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--found", nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    rng, by, why = random.Random(0), defaultdict(list), Counter()
    for f in a.found:
        for r in json.load(open(f)):
            by[Path(r["p"]).name.split(".rf.")[0]].append(r)
    names = sorted(by)
    rng.shuffle(names)
    n_val = len(names) // 10
    for split, part in (("val", names[:n_val]), ("train", names[n_val:])):
        for kind in ("images", "labels"):
            (a.out / kind / split).mkdir(parents=True, exist_ok=True)
            for e in os.scandir(OLD / kind / split):
                t = a.out / kind / split / e.name
                if not t.exists():
                    os.link(e.path, t)
        recs = [r for n in part for r in by[n][: 1 if split == "val" else 3]]
        rng.shuffle(recs)
        items = [x for r in recs if (x := load(r, why))]
        jobs = [(g, items[i:i + g * g]) for g, share in ((3, 1.0), (2, 0.5), (1, 0.25)) for i in range(0, int(len(items) * share), g * g)]
        for i, (g, its) in enumerate(jobs):
            im, rows = compose(its, g)
            stem = f"new{g * g}_{i:05d}"
            cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tofile(a.out / "images" / split / f"{stem}.jpg")
            (a.out / "labels" / split / f"{stem}.txt").write_text("\n".join(rows))
        print(split, len(part), "originals,", len(items), "photos,", len(jobs), "new pictures", dict(Counter(g * g for g, _ in jobs)), flush=True)
    print(dict(why))


if __name__ == "__main__":
    main()
