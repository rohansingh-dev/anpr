"""Adds frames of a fixed camera (and the DataCluster photos) to the vehicle detector's training set.

  python training/add_camera_frames.py --found frames.json --empty DIR --pole 1089 226 1524 660 --out datasets/veh7_v2

--found: [{"p": picture, "t": ms, "v": [[x1, y1, x2, y2, conf, type]]}] with every box from conf 0.20 up. --empty: pictures of the
road without traffic (median of many frames), named <camera>_<ms // 600000>.png. Boxes the model is sure of become labels. A
weak box on --pole that looks like the empty road stays in the picture WITHOUT a label: that is the lesson. Other weak boxes
are painted over with road, or the frame is left out when they touch a labelled vehicle. --out gets hard links to datasets/veh7.
"""
import argparse
import glob
import json
import os
import random
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
NAMES = ["car", "motorcycle", "auto_rickshaw", "tempo", "truck", "bus", "bicycle"]
DC = {"two_wheelers": 1, "auto": 2, "car": 0, "vehicle_truck": 4, "concrete_mixer": 4, "truck_tanker": 4, "bus": 5, "bicycle": 6, "tempo": 3}
SURE = 0.55


def read(p):
    return cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)


def part(a, b):
    """Share of the smaller box that the other covers, and IoU."""
    w, h = max(0, min(a[2], b[2]) - max(a[0], b[0])), max(0, min(a[3], b[3]) - max(a[1], b[1]))
    A, B = (a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1])
    return w * h / max(1, min(A, B)), w * h / max(1, A + B - w * h)


def alike(a, b, box):
    x1, y1, x2, y2 = (int(max(0, v)) for v in box[:4])
    u, v = (cv2.resize(cv2.cvtColor(i[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY), (48, 48), interpolation=cv2.INTER_AREA).astype(np.float32) for i in (a, b))
    u, v = u - u.mean(), v - v.mean()
    return float((u * v).sum() / max(1e-3, np.sqrt((u * u).sum() * (v * v).sum())))


def cover(im, box, bg, keep):
    """Replaces a box by the empty road picture, in the brightness around it. The boxes in `keep` are not touched."""
    H, W = im.shape[:2]
    x1, y1, x2, y2 = max(0, int(box[0]) - 8), max(0, int(box[1]) - 8), min(W, int(box[2]) + 8), min(H, int(box[3]) + 8)
    m = np.ones((y2 - y1, x2 - x1), np.float32)
    m[:6], m[-6:], m[:, :6], m[:, -6:] = 0.5, 0.5, 0.5, 0.5
    for k in keep:
        m[max(0, int(k[1]) - y1):max(0, int(k[3]) - y1), max(0, int(k[0]) - x1):max(0, int(k[2]) - x1)] = 0
    old, new = im[y1:y2, x1:x2].astype(np.float32), bg[y1:y2, x1:x2].astype(np.float32)
    new += np.median((im[::16, ::16].astype(np.float32) - bg[::16, ::16]).reshape(-1, 3), 0)
    new += np.random.default_rng(0).normal(0, 2.5, new.shape[:2])[..., None]
    im[y1:y2, x1:x2] = (old * (1 - m[..., None]) + new * m[..., None]).clip(0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--found", required=True)
    ap.add_argument("--empty", required=True)
    ap.add_argument("--pole", type=float, nargs=4, required=True)
    ap.add_argument("--until", type=int, default=0, help="ms: frames and empty pictures from then on are for testing")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    for kind in ("images", "labels"):
        for split in ("train", "val"):
            (a.out / kind / split).mkdir(parents=True, exist_ok=True)
            for e in os.scandir(ROOT / "datasets/veh7" / kind / split):
                t = a.out / kind / split / e.name
                if not t.exists():
                    os.link(e.path, t)
    count, rng = Counter(), random.Random(0)

    def write(stem, im, rows):
        s = 1280 / max(im.shape[:2])
        im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else im
        cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 93])[1].tofile(a.out / "images/train" / f"{stem}.jpg")
        (a.out / "labels/train" / f"{stem}.txt").write_text("\n".join(rows))

    def row(c, b, W, H):
        x1, y1, x2, y2 = max(0, b[0]), max(0, b[1]), min(W, b[2]), min(H, b[3])
        return f"{c} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}"

    empty = {}
    for p in glob.glob(a.empty + "/*.png"):
        cam, k = Path(p).stem.split("_")
        if not a.until or (int(k) + 1) * 600000 <= a.until:
            empty.setdefault(cam, {})[int(k)] = read(p)
    grey = lambda im: float(np.abs(im[::8, ::8, 0].astype(int) - im[::8, ::8, 2]).mean()) < 3
    for r in json.load(open(a.found)):
        if a.until and r["t"] >= a.until:
            continue
        im = read(r["p"])
        near = sorted(empty["ww"], key=lambda k: abs(k * 600000 - r["t"]))
        bg = next((empty["ww"][k] for k in near if empty["ww"][k].shape == im.shape and grey(empty["ww"][k]) == grey(im)), None)
        if bg is None:
            count["no empty picture"] += 1
            continue
        sure, weak, pole = [v for v in r["v"] if v[4] >= SURE], [], 0
        for v in r["v"]:
            if part(v, a.pole)[1] >= 0.5 and v[4] < 0.8 and alike(im, bg, v) >= 0.5:
                pole += 1
                sure = [s for s in sure if s is not v]
            elif v[4] < SURE:
                weak.append(v)
        weak = [w for w in weak if not any(part(w, s)[1] >= 0.5 for s in sure)]  # the same vehicle twice
        if any(part(w, s)[0] > 0.6 for w in weak for s in sure):
            count["left out: doubtful"] += 1
            continue
        for w in weak:
            cover(im, w, bg, sure)
        rows = [row(NAMES.index(s[5]), s, im.shape[1], im.shape[0]) for s in sure if s[5] in NAMES]
        for i in range(3 if pole else 1):
            write(f"cam_{r['t']}_{i}", im, rows)
        count["pole seen as vehicle" if pole else "camera frame"] += 1
        count["labels"] += len(rows)
    for cam, d in empty.items():
        for k, im in d.items():
            for i in range(5):
                j = im.astype(np.float32) * rng.uniform(0.8, 1.2) + np.random.default_rng(k * 10 + i).normal(0, rng.uniform(1, 5), im.shape[:2])[..., None]
                write(f"cam_{cam}_empty_{k}_{i}", j.clip(0, 255).astype(np.uint8), [])
                count["empty road"] += 1
    for x in glob.glob(str(ROOT / "datasets/kaggle_datacluster/*/*.xml")):
        o = [(e.findtext("name"), [float(e.find("bndbox").findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax")]) for e in ET.parse(x).getroot().iter("object")]
        im = read(x[:-4] + ".jpg")
        if im is None or not o or any(n not in DC for n, _ in o):  # tractors are no type of ours
            count["datacluster left out"] += 1
            continue
        write("dc_" + Path(x).stem[:40], im, [row(DC[n], b, im.shape[1], im.shape[0]) for n, b in o])
        count["datacluster"] += 1
    print(dict(count))


if __name__ == "__main__":
    main()
