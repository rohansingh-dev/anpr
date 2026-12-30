"""Collects vehicle crops with a checked colour for train_vehicle_color.py:  python training/build_color.py --own labels.json --skip ids.json

  datasets/color/datacluster/a.zip   DataCluster Labs "vehicle-color-detection-dataset" on Kaggle, page says CC0: Indian vehicles, colour in the label
  datasets/color/julichitai/a.zip    "multilabel-small-car-and-color-dataset" on Kaggle, page says CC0: black, blue and red cars
  --own                              [[event id, colour], ..]: pictures of our own cameras, colours checked by eye
Writes datasets/color/checked.npz (x: 128 px crops, RGB; y: colour number; t: two-wheeler; s: source).
"""
import argparse
import io
import json
import random
import sqlite3
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
N = "white silver grey black red blue green yellow orange brown".split()
PX = 128


def small(im):
    return cv2.resize(im, (PX, PX), interpolation=cv2.INTER_AREA)[..., ::-1]


def datacluster():
    path = ROOT / "datasets/color/datacluster/a.zip"
    names = zipfile.ZipFile(path).namelist()
    jpg = {n[:-4] for n in names if n.endswith(".jpg")}

    def one(n):
        with zipfile.ZipFile(path) as z:
            rows = [(o.findtext("name"), [float(o.find("bndbox").findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax")]) for o in ET.fromstring(z.read(n)).iter("object")]
            rows = [(c.split("_")[0], c.split("_")[-1], b) for c, b in rows if c.split("_")[0] in N]
            if not rows or n[:-4] not in jpg:
                return []
            im = cv2.imdecode(np.frombuffer(z.read(n[:-4] + ".jpg"), np.uint8), cv2.IMREAD_REDUCED_COLOR_2 | cv2.IMREAD_IGNORE_ORIENTATION)
        tree = [max(0, int(v / 2)) for r in rows for v in r[2]]
        out = []
        for i, (c, kind, _) in enumerate(rows):
            x1, y1, x2, y2 = tree[4 * i:4 * i + 4]
            q = im[y1:y2, x1:x2]
            if min(q.shape[:2]) >= 50:
                out.append((small(q), N.index(c), kind in ("bike", "scooty"), 0))
        return out
    with ThreadPoolExecutor(4) as ex:
        return [r for o in ex.map(one, [n for n in names if n.endswith(".xml")]) for r in o]


def web_cars(n=900):
    z = zipfile.ZipFile(ROOT / "datasets/color/julichitai/a.zip")
    out = []
    for name in random.Random(1).sample(sorted(z.namelist()), n):
        im = cv2.imdecode(np.frombuffer(z.read(name), np.uint8), 1)
        c = name.split("/")[0].split()[-1]
        if im is not None and c in N:
            out.append((small(im), N.index(c), False, 1))
    return out


def own(labels, skip):
    db = sqlite3.connect(f"file:{ROOT / 'data/anpr.db'}?mode=ro", uri=True)
    out = []
    for i, c in json.loads(Path(labels).read_text()):
        if i in skip:
            continue
        t, f, b = db.execute("select vehicle_type,full_image,vehicle_bbox from events where id=?", (i,)).fetchone()
        b = json.loads(b)
        b = [b[k] for k in ("x1", "y1", "x2", "y2")] if isinstance(b, dict) else b
        im = cv2.imdecode(np.fromfile(ROOT / "data/evidence" / f, np.uint8), 1)
        x1, y1, x2, y2 = (max(0, int(v)) for v in b)
        out.append((small(im[y1:y2, x1:x2]), N.index(c), t in ("motorcycle", "bicycle"), 2))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--own", required=True)
    ap.add_argument("--skip", default="")
    a = ap.parse_args()
    skip = set(json.loads(Path(a.skip).read_text())) if a.skip else set()
    rows = own(a.own, skip) + datacluster() + web_cars()
    x, y, t, s = (np.array(v) for v in zip(*rows))
    np.savez(ROOT / "datasets/color/checked.npz", x=x, y=y, t=t, s=s)
    for k, name in enumerate(("datacluster", "web cars", "own cameras")):
        print(name, int((s == k).sum()), dict(Counter(N[i] for i in y[s == k])))
