"""Adds datasets/extra and datasets/uvh26_lcv to the 9-type vehicle set.   python training/build_veh_extra.py --found fill.json

--found: {picture: [[x1, y1, x2, y2, conf, type]]} of the present model, for vehicles the publishers left unmarked (conf 0.65 up)
and for telling e-rickshaws from cycle rickshaws. One in ten pictures of the new sets goes to val; pictures that look like one of
those (also mirrored) are left out of train. --skip: names of pictures to leave out, seen by eye.
"""
import argparse
import csv
import json
import os
import random
import shutil
import xml.etree.ElementTree as ET
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

D = Path(__file__).resolve().parent.parent / "datasets"
NAMES = ["car", "motorcycle", "auto_rickshaw", "tempo", "truck", "bus", "bicycle", "tractor", "other"]
PORI = dict(car=0, bike=1, cng=2, easybike=2, leguna=3, truck=4, bus=5, bicycle=6, tractor=7, rickshaw=8, van=8, wheelbarrow=8, horsecart=8, boat=None, launch=None, excavator=8)
ABTD = [0, 5, 4, 1, 8, 8, 6, 3, 2, 0]  # car bus truck bike rickshaw van(pedal cart) bicycle leguna cng emergency
RF = [8, 4, 8]  # excavator, dump truck, wheel loader
MOST = dict(van=300, rickshaw=300, easybike=350, excavators=900)


def inter(a, b):
    i = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    A, B = (a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1])
    return i / max(1, A + B - i), i / max(1, min(A, B))


def look(p):
    im = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_REDUCED_GRAYSCALE_2)
    if im is None:
        return None
    bits = []
    for g in (im, im[:, ::-1]):
        g = cv2.resize(g, (17, 16), interpolation=cv2.INTER_AREA)
        bits.append(np.packbits(g[:, 1:] > g[:, :-1]))
    return bits


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--found", required=True)
    ap.add_argument("--skip", default="")
    ap.add_argument("--out", type=Path, default=D / "veh10")
    a = ap.parse_args()
    found, skip = json.load(open(a.found)), set(open(a.skip).read().split("\n")) if a.skip else set()
    found = {Path(k).as_posix(): v for k, v in found.items()}
    count, rng, items = Counter(), random.Random(0), []
    rows = {r["image"]: r for r in csv.DictReader(open(D / "extra/abtd/raw/metadata.csv", encoding="utf-8-sig"))}
    for key, v in found.items():
        p = D.parent / key
        src = p.relative_to(D / "extra").parts[0]
        if p.name in skip or (src == "abtd" and rows.get(p.name, {}).get("augmented") == "yes"):
            continue
        kind = src if src != "poribohon" else p.name.split("(")[0].split(" ")[0].split("_")[0].lower()
        items.append((kind, p, v))
    rng.shuffle(items)
    n, keep = Counter(), []
    for it in items:
        n[it[0]] += 1
        if n[it[0]] <= MOST.get(it[0], 10**9):
            keep.append(it)
    with ThreadPoolExecutor(4) as ex:
        looks = list(ex.map(lambda it: look(it[1]), keep))

    def labels(kind, p, v):
        im = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)
        H, W = im.shape[:2]
        out = []
        x = p.with_suffix(".xml")
        t = p.with_suffix(".txt") if kind != "excavators" else p.parent.parent / "labels" / f"{p.stem}.txt"
        if x.exists():
            r = ET.parse(x).getroot()
            w = float(r.find("size").findtext("width") or 0) or W
            h = float(r.find("size").findtext("height") or 0) or H
            for o in r.iter("object"):
                c = PORI[o.findtext("name").strip().lower()]
                b = [float(o.find("bndbox").findtext(q)) for q in ("xmin", "ymin", "xmax", "ymax")]
                if c is not None:
                    out.append([c, b[0] * W / w, b[1] * H / h, b[2] * W / w, b[3] * H / h])
        elif t.exists():
            for l in t.read_text().split("\n"):
                q = l.split()
                if len(q) >= 5:
                    c, cx, cy, w, h = int(q[0]), *map(float, q[1:5])
                    out.append([(ABTD if kind == "abtd" else RF)[c], (cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H])
        elif kind != "negatives":
            return None, W, H
        if kind != "negatives":
            if kind == "abtd":
                for o in out:
                    if o[0] == 8 and any(f[5] == "auto_rickshaw" and f[4] >= 0.5 and inter(o[1:], f)[0] >= 0.5 for f in v):
                        o[0] = 2
                        count["night rickshaw is an e-rickshaw"] += 1
            for f in v:
                if f[4] >= 0.65 and f[5] in NAMES[:7] and not any(inter(f, o[1:])[0] > 0.35 or inter(f, o[1:])[1] > 0.6 for o in out):
                    out.append([NAMES.index(f[5]), *f[:4]])
                    count["vehicles added that had no mark"] += 1
        return out, W, H

    if a.out.exists():
        shutil.rmtree(a.out)
    for k in ("images", "labels"):
        for s in ("train", "val"):
            (a.out / k / s).mkdir(parents=True)
            for e in os.scandir(D / "veh9" / k / s):
                os.link(e.path, a.out / k / s / e.name)
    val, new = [], Counter()
    order = sorted(range(len(keep)), key=lambda i: i % 10 != 0 or keep[i][0] == "negatives")  # val first
    for i in order:
        kind, p, v = keep[i]
        if looks[i] is None:
            continue
        is_val = i % 10 == 0 and kind != "negatives"
        if not is_val and val and kind != "negatives":
            V = np.stack(val)
            if min(int(np.unpackbits(V ^ b, axis=1).sum(1).min()) for b in looks[i]) <= 40:
                count["like a val picture, left out"] += 1
                continue
        o, W, H = labels(kind, p, v)
        if o is None or (not o and kind != "negatives"):
            count["no labels"] += 1
            continue
        L = []
        for c, x1, y1, x2, y2 in o:
            x1, x2, y1, y2 = max(0, x1), min(W, x2), max(0, y1), min(H, y2)
            if x2 - x1 > 3 and y2 - y1 > 3:
                L.append(f"{c} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}")
        s = "val" if is_val else "train"
        if is_val:
            val.append(looks[i][0])
        stem = f"x_{kind}_{i}"
        os.link(p, a.out / "images" / s / f"{stem}.jpg")
        (a.out / "labels" / s / f"{stem}.txt").write_text("\n".join(L))
        new[f"{s} {kind}"] += 1
    for p in (D / "uvh26_lcv/labels/train").glob("*.txt"):
        t = a.out / "images/train" / f"{p.stem}.jpg"
        if not t.exists():
            os.link(D / "uvh26_lcv/images/train" / f"{p.stem}.jpg", t)
            (a.out / "labels/train" / f"{p.stem}.txt").write_text("\n".join(f"{int(l.split()[0]) - 1} {l.split(None, 1)[1]}" for l in p.read_text().split("\n") if l.strip()))
            new["train uvh tempo pictures"] += 1
    print(dict(count), dict(sorted(new.items())), sep="\n")
    for s in ("train", "val"):
        c = Counter(NAMES[int(l.split()[0])] for e in os.scandir(a.out / "labels" / s) for l in open(e.path) if l.strip())
        print(s, len(os.listdir(a.out / "images" / s)), "pictures", {k: c[k] for k in NAMES})
    exam = {p.stem for p in (D / "plate_exam/road/images").iterdir()}
    print("exam road pictures in train:", len(exam & {p.stem for p in (a.out / "images/train").iterdir()}))


if __name__ == "__main__":
    main()
