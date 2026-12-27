"""Build datasets/plate_crops/: training images that look like what the server shows the plate model.

The plate model used to learn from whole photos, but the server shows it vehicle crops packed
into 640x640 inputs (plate_crops.py). This makes such inputs from the training images:

  road    the server's own packing of UVH-26 CCTV frames. Most plates there are real and stay as they are
          (road_plates.json: boxes of several models, sorted by eye). The rest was blurred for privacy: a
          real plate from a photo is pasted over every such position. Vehicles with a doubtful position
          are left out instead of teaching "no plate here".
  real    road vehicles with such a real plate, or with something the old models took for a plate
          (EICHER, HORN, phone numbers, grilles) as "not a plate"; 4 or 9 per input.
  far     vehicles from real photos, shrunk to the size they have on a road camera, then enlarged
          the way the server does; 4 or 9 per input. Real plates, nothing pasted.
  single  one vehicle on the whole input, near or far.
  whole   whole photos and frames as before, so that full-frame mode does not get worse.
  empty   road without vehicles, and photos of false alarms from the field cameras.

Held out: images/val of det8 (and near-copies of it, near_copies.json), every 17th UVH-26 training
frame (used to choose the model) and field photos of the test hours. The photos of the final test
(test_photos.txt) are not used at all.

  1. python training/build_plate_crops.py --mine mined.jsonl --images datasets/det8/images/train      (GPU, 7 min)
     python training/build_plate_crops.py --mine mined_val.jsonl --images datasets/det8/images/val
     python training/build_plate_crops.py --mine mined_road.jsonl --images datasets/uvh26/images/train \\
            --plate-model runs/detect/plate-crops-s/weights/best.pt --plate-model runs/detect/det5-bikes/weights/last.pt
     (sort new boxes of mined_road.jsonl by eye into road_plates.json: plate, blurred, other, unsure)
  2. python training/build_plate_crops.py --mined mined.jsonl --mined-road mined_road.jsonl --mined-val mined_val.jsonl
     (--limit 0.02 --out DIR makes a small sample to look at)
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plate_crops as pc  # noqa: E402
from paste_real_plates import paste  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DET8, UVH = ROOT / "datasets/det8", ROOT / "datasets/uvh26"
FIELD = ROOT / "training/hardneg/field_plate_boxes.json"
JUDGED = ROOT / "training/hardneg/road_plates.json"  # {frame: [[x1, y1, x2, y2, "plate" | "blurred" | "other" | "unsure"], ...]}
COUNTS = {"road": 6000, "real": 4500, "far": 3800, "single": 1800, "whole": 2200, "empty": 700}
DEV_COUNTS = {"road": 260, "real": 180, "far": 200, "single": 100, "whole": 140, "empty": 0}
SURE, DOUBT = 0.35, 0.10  # a box nobody labelled: found by the old models at >= SURE, doubtful from DOUBT


# ---------------------------------------------------------------- step 1: run the current models once
def mine(folders, out, plate_models):
    """Per image: the server's vehicles, and every plate-like box of two older models (conf >= DOUBT) with its verifier score."""
    paths = sorted(str(p) for d in folders for p in Path(d).rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png") and not p.name.endswith("_plate.jpg"))
    veh, ver = pc.Net(ROOT / "runs/detect/veh7-n/weights/best.pt", final=True), pc.Verifier()
    nets = {str(p): pc.Net(ROOT / p) for p in plate_models}
    r1 = lambda b: [round(float(v), 1) for v in b]
    with open(out, "w", encoding="utf-8") as fo:
        for i, (f, raw) in enumerate(pc.search(paths, veh, nets, DOUBT)):
            c = [(b, s, n) for n in nets for b, s in f.plates(raw[n], DOUBT, nets[n].plate_ids)]
            v = ver(f.im, [x[0] for x in c])
            fo.write(json.dumps(dict(p=f.path, W=f.W, H=f.H, v=[r1(x[0]) + [round(x[1], 3), x[2]] for x in f.vehicles],
                                     c=[r1(b) + [round(s, 3), n, round(q, 3)] for (b, s, n), q in zip(c, v)])) + "\n")
            if i % 4000 == 0:
                print(i, "of", len(paths), flush=True)


# ---------------------------------------------------------------- step 2: what is on each image
def merge_found(rec, plates):
    """Plate-like boxes of the two old models that match no label: [(box, conf, verifier)]"""
    out = []
    for x1, y1, x2, y2, s, _, v in sorted(rec["c"], key=lambda c: -c[4]):
        b = (x1, y1, x2, y2)
        if v < 0.1 and any(pc.inside_frac(b, o[:4]) >= 0.6 and pc.area(b) > 0.3 * pc.area(o[:4]) for o in rec["v"]):
            continue  # a box around the whole vehicle: a known mistake of the current model, to be unlearned
        if any(pc.iou(b, p) >= 0.2 or pc.center_inside(b, p, 0.1) or pc.center_inside(p, b, 0) for p in plates):
            continue
        if not any(pc.iou(b, o[0]) >= 0.3 or pc.inside_frac(b, o[0]) >= 0.6 for o in out):
            out.append((b, s, v))
    return out


@lru_cache(1)
def judged():
    """Plate-like boxes on the original road frames, sorted by eye."""
    return json.loads(JUDGED.read_text(encoding="utf-8")) if JUDGED.exists() else {}


def host(b, vehicles):
    """The smallest vehicle box that holds this box, or None."""
    return min((v for v in vehicles if pc.inside_frac(b, v) >= 0.7), key=pc.area, default=None)


def plausible(b, vehicles):
    """Could a plate sit here? Wider than tall, on a vehicle, small against it, not in its top quarter."""
    w, h, v = b[2] - b[0], b[3] - b[1], host(b, vehicles)
    if w < 10 or h < 5 or not 0.9 <= w / h <= 6.5 or v is None:
        return False
    return w <= 0.62 * (v[2] - v[0]) and pc.area(b) <= 0.16 * pc.area(v) and (b[1] + b[3]) / 2 >= v[1] + 0.25 * (v[3] - v[1])


def load(rec, road):
    """One image: plates, doubtful boxes, labelled vehicles, stage-1 vehicles (server input)."""
    W, H = rec["W"], rec["H"]
    rows = pc.read_labels(pc.label_file(rec["p"]), W, H)
    plates = [b for c, b in rows if c == 0]
    found = merge_found(rec, plates)
    stage1 = [tuple(v[:4]) for v in rec["v"]]
    vehicles = [b for c, b in rows if c > 0]
    vehicles += [b for b in stage1 if not any(pc.iou(b, o) >= 0.5 for o in vehicles)]
    paste, other = [], []
    if road:
        seen = judged().get(Path(rec["p"]).name, [])
        kind = {k: [tuple(j) for *j, q in seen if q == k] for k in ("plate", "blurred", "other", "unsure")}
        known = lambda b: any(pc.iou(b, j) >= 0.5 for *j, _ in seen)
        clash = lambda b, others: any(pc.iou(b, o) >= 0.1 or pc.center_inside(b, o, 0) or pc.center_inside(o, b, 0) for o in others)
        doubt = list(kind["unsure"])
        for b in kind["blurred"] + [b for b in plates if not known(b)]:
            if clash(b, kind["plate"] + paste):
                continue  # the same plate again
            (paste if plausible(b, vehicles) else doubt).append(b)
        taken = {host(b, vehicles) for b in kind["plate"] + paste}
        for b, s, _ in found:  # best first; a position nobody judged counts only on a vehicle without a plate
            if known(b):
                continue
            if s >= SURE and plausible(b, vehicles) and host(b, vehicles) not in taken:
                paste.append(b)
                taken.add(host(b, vehicles))
            else:
                doubt.append(b)
        plates, more, other = kind["plate"], paste, kind["other"]
    else:     # a real photo: only a near-certain box may become a label
        more = [b for b, s, v in found if s >= 0.6 and v >= 0.9]
        doubt = [b for b, _, _ in found if b not in more]
    return dict(p=rec["p"], W=W, H=H, plates=plates + more, extra=len(more), paste=paste, other=other, doubt=doubt, vehicles=vehicles, stage1=stage1, road=road)


def regions_of(d, rng, jitter=0.03):
    """Vehicle crops as the server cuts them (8 % margin), with a little of the vehicle model's own wobble."""
    out = []
    for b in d["stage1"]:
        w, h = b[2] - b[0], b[3] - b[1]
        if min(w, h) < pc.MIN_VEHICLE_PX or len(out) >= pc.MAX_CROPS:
            continue
        b = tuple(v + rng.gauss(0, jitter) * (w if i % 2 == 0 else h) for i, v in enumerate(b))
        r = pc.expand(b, pc.MARGIN, pc.MARGIN, d["W"], d["H"])
        if r[2] - r[0] > 12 and r[3] - r[1] > 12:
            out.append(r)
    return out


def without_drawn_box(im):
    """Some saved field photos have the old system's green rectangle drawn on them: erase it."""
    b, g, r = (im[..., i].astype(np.int16) for i in range(3))
    m = ((g > 120) & (g - r > 60) & (g - b > 60)).astype(np.uint8)
    lines = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((1, 25), np.uint8)) | cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((25, 1), np.uint8))
    return cv2.inpaint(im, cv2.dilate(lines, np.ones((5, 5), np.uint8)), 3, cv2.INPAINT_TELEA) if lines.any() else im


def doubtful(d, r):
    return any(pc.center_inside(b, r, 0.02) for b in d["doubt"])


# ---------------------------------------------------------------- making pictures
def tilted(im, box, src, rng):
    """Paste with a small tilt and a random edge, as an alternative to paste_real_plates.paste."""
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    if w < 6 or h < 4:
        return False
    H, W = im.shape[:2]
    j = lambda: rng.uniform(-0.09, 0.09) * h
    dst = np.float32([[x1 + j(), y1 + j()], [x2 + j(), y1 + j()], [x2 + j(), y2 + j()], [x1 + j(), y2 + j()]])
    s = cv2.resize(src, (max(8, 2 * w), max(6, 2 * h)), interpolation=cv2.INTER_AREA)
    X1, Y1, X2, Y2 = max(0, x1 - 4), max(0, y1 - 4), min(W, x2 + 4), min(H, y2 + 4)
    m = cv2.getPerspectiveTransform(np.float32([[0, 0], [s.shape[1], 0], [s.shape[1], s.shape[0]], [0, s.shape[0]]]), dst - np.float32([X1, Y1]))
    size = (X2 - X1, Y2 - Y1)
    roi = im[Y1:Y2, X1:X2].astype(np.float32)
    new = cv2.warpPerspective(s, m, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    mask = cv2.warpPerspective(np.full(s.shape[:2], 255, np.uint8), m, size, flags=cv2.INTER_LINEAR).astype(np.float32) / 255
    if rng.random() < 0.6:
        mask = cv2.GaussianBlur(mask, (0, 0), rng.uniform(0.3, 0.9))
    gain = min(max((roi.mean() + 25) / (s.mean() + 25), 0.45), 1.5) ** rng.uniform(0.5, 1.0)
    im[Y1:Y2, X1:X2] = np.clip(roi * (1 - mask[..., None]) + new * gain * mask[..., None], 0, 255).astype(np.uint8)
    return True


def coloured(src, rng):
    """Most collected plates are white; Indian roads also have yellow (commercial), green (electric) and black (rental) ones."""
    x = rng.random()
    if x > 0.32:
        return src
    f = src.astype(np.float32)
    if x < 0.24:    # black on yellow
        f *= np.float32([rng.uniform(0.12, 0.45), rng.uniform(0.75, 0.95), 1.0])
    elif x < 0.29:  # white on green
        f = (255 - f.mean(2, keepdims=True)) * np.float32([rng.uniform(0.3, 0.6), 0.75, rng.uniform(0.15, 0.4)]) + 25
    else:           # yellow on black
        f = (255 - f.mean(2, keepdims=True)) * np.float32([0.25, 0.8, 0.95]) + 10
    return np.clip(f, 0, 255).astype(np.uint8)


def camera(im, rng, strong):
    """Blur, noise, light and compression of a road camera, on the picture before it is enlarged."""
    g = np.random.default_rng(rng.randrange(1 << 30))
    if rng.random() < 0.22 * strong:  # movement
        n = rng.randint(2, 5)
        k = np.zeros((n, n), np.float32)
        cv2.line(k, (0, rng.randint(0, n - 1)), (n - 1, rng.randint(0, n - 1)), 1.0)
        im = cv2.filter2D(im, -1, k / max(k.sum(), 1e-6), borderType=cv2.BORDER_REPLICATE)
    if rng.random() < 0.35 * strong:
        im = cv2.GaussianBlur(im, (0, 0), rng.uniform(0.3, 0.9))
    if rng.random() < 0.5:
        x = np.arange(256) / 255
        im = cv2.LUT(im, np.clip(255 * (rng.uniform(0.75, 1.25) * x ** rng.uniform(0.7, 1.5) + rng.uniform(-0.06, 0.06)), 0, 255).astype(np.uint8))
    if rng.random() < 0.06:
        im = cv2.cvtColor(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    if rng.random() < 0.4 * strong:
        h, w = im.shape[:2]
        n = g.normal(0, rng.uniform(2, 9), (min(h, 256), min(w, 256), 3)).astype(np.float32)
        im = np.clip(im + np.tile(n, (h // n.shape[0] + 1, w // n.shape[1] + 1, 1))[:h, :w], 0, 255).astype(np.uint8)
    if rng.random() < 0.75 * strong:
        im = cv2.imdecode(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(35, 92)])[1], 1)
    return im


def labels_in(cells, plates, vehicles, out):
    """Boxes of each cell in input pixels; slivers of a cut plate are painted over, not taught as background."""
    rows = []
    for reg, x0, y0, w, h in cells:
        if w <= 0 or h <= 0:
            continue
        sx, sy = w / (reg[2] - reg[0]), h / (reg[3] - reg[1])
        for cls, boxes in ((0, plates), (1, vehicles)):
            for b in boxes:
                f = pc.inside_frac(b, reg)
                if f <= 0:
                    continue
                c = (max(b[0], reg[0]), max(b[1], reg[1]), min(b[2], reg[2]), min(b[3], reg[3]))
                q = (x0 + (c[0] - reg[0]) * sx, y0 + (c[1] - reg[1]) * sy, x0 + (c[2] - reg[0]) * sx, y0 + (c[3] - reg[1]) * sy)
                big = q[2] - q[0] >= 6 and q[3] - q[1] >= 3
                if f >= 0.5 and big:
                    rows.append((cls, q))
                elif cls == 0:
                    out[int(q[1]):int(np.ceil(q[3])), int(q[0]):int(np.ceil(q[2]))] = pc.PAD
    return rows


class Maker:
    def __init__(self, sources):
        self.one = [s for s in sources if s.shape[1] >= 2.6 * s.shape[0]]
        self.two = [s for s in sources if s.shape[1] < 2.6 * s.shape[0]]

    def plate_over(self, im, boxes, rng):
        H, W = im.shape[:2]
        for b in boxes:
            q = (max(0, int(round(b[0]))), max(0, int(round(b[1]))), min(W, int(round(b[2]))), min(H, int(round(b[3]))))
            pool = self.one if (q[2] - q[0]) >= 2.6 * max(1, q[3] - q[1]) else self.two
            (paste if rng.random() < 0.5 else tilted)(im, q, coloured(rng.choice(pool), rng), rng)

    def picture(self, d, rng):
        """The image; on road frames with plates pasted over the blurred ones."""
        if not d.get("road"):
            return pc.imread(d["p"])
        im = pc.imread(UVH / "images/train" / Path(d["p"]).name)
        self.plate_over(im, d["paste"], rng)
        return im

    def road(self, job, rng):
        d, few = job
        # some blurred plates were seen by no model: leave out most vehicles without a plate position,
        # or they would teach that a blurry plate is background
        regs = [r for r in regions_of(d, rng) if not doubtful(d, r) and (any(pc.inside_frac(p, r) >= 0.5 for p in d["plates"] + d["other"]) or rng.random() < 0.4)]
        if few:  # a quiet road: one to four vehicles, drawn larger
            regs = [r for r in regs if any(pc.inside_frac(p, r) >= 0.9 for p in d["plates"])] or regs
            rng.shuffle(regs)
            regs = regs[:rng.randint(1, 4)]
        if not regs:
            return
        im = camera(self.picture(d, rng), rng, 0.35)
        for run in pc.plan_regions(regs, min(pc.SIZE / d["W"], pc.SIZE / d["H"]))[0]:
            x, cells = pc.compose(im, [regs[i] for i in run])
            rows = labels_in(cells, d["plates"], d["vehicles"], x)
            if any(c == 0 for c, _ in rows) or rng.random() < 0.3 or any(pc.inside_frac(o, regs[i]) >= 0.5 for o in d["other"] for i in run):
                yield x, rows

    def crop(self, d, r, rng, shrink):
        """One vehicle as its own little camera picture: (picture, plates, vehicles)."""
        im = self.picture(d, rng)
        x1, y1, x2, y2 = int(r[0]), int(r[1]), int(np.ceil(r[2])), int(np.ceil(r[3]))
        c, w, h = im[y1:y2, x1:x2], x2 - x1, y2 - y1
        s = 1.0
        if shrink:  # vehicle widths on real road frames: half of them 60-220 px; the server drops plates under 24 px
            want = min(max(np.exp(rng.gauss(np.log(130), 0.65)), 42), 600)
            p = [b[2] - b[0] for b in d["plates"] if pc.inside_frac(b, r) >= 0.5]
            s = min(1.0, max(want / w, 20 / max(max(p), 1) if p else 0))
            c = cv2.resize(c, (max(8, round(w * s)), max(8, round(h * s))), interpolation=cv2.INTER_AREA)
        c = camera(c, rng, 1.0 if shrink else 0.25 if d.get("road") else 0.5)
        k = lambda b: ((b[0] - x1) * c.shape[1] / w, (b[1] - y1) * c.shape[0] / h, (b[2] - x1) * c.shape[1] / w, (b[3] - y1) * c.shape[0] / h)
        return c, [k(b) for b in d["plates"]], [k(b) for b in d["vehicles"]]

    def pack(self, crops):
        """Like plate_crops.compose, but every cell comes from its own picture."""
        g = pc.grid(len(crops))
        c = pc.SIZE // g
        out, rows = np.full((pc.SIZE, pc.SIZE, 3), pc.PAD, np.uint8), []
        for i, (im, plates, vehicles) in enumerate(crops):
            h, w = im.shape[:2]
            s = pc.cell_scale((0, 0, w, h), g)
            nw, nh = max(1, int(w * s + 0.5)), max(1, int(h * s + 0.5))
            x0, y0 = i % g * c, i // g * c
            out[y0:y0 + nh, x0:x0 + nw] = pc.resize_region(im, (0.0, 0.0, w, h), nw, nh)
            rows += labels_in([((0.0, 0.0, float(w), float(h)), x0, y0, nw, nh)], plates, vehicles, out)
        return out, rows

    def far(self, job, rng):
        yield self.pack([self.crop(d, r, rng, True) for d, r in job])

    def real(self, job, rng):
        yield self.pack([self.crop(d, r, rng, False) for d, r in job])

    def single(self, job, rng):
        d, r = job
        yield self.pack([self.crop(d, r, rng, not d.get("road") and rng.random() < 0.5)])

    def whole(self, d, rng):
        x, s = pc.letterbox(camera(self.picture(d, rng), rng, 0.35))
        cell = [((0.0, 0.0, float(d["W"]), float(d["H"])), 0, 0, d["W"] * s, d["H"] * s)]
        yield x, labels_in(cell, d["plates"], d["vehicles"], x)

    def empty(self, job, rng):
        if isinstance(job, str):  # a false alarm of a field camera, as if it had been cut out as a vehicle
            im = without_drawn_box(pc.imread(job))
            yield self.pack([(camera(im, rng, 0.5), [], [])] * rng.choice((1, 1, 2)))
            return
        d, (x, y) = job
        im = pc.imread(UVH / "images/train" / Path(d["p"]).name)[y:y + 640, x:x + 640]
        yield im.copy(), []


def empty_tiles(frames, rng, n):
    out = []
    for d in rng.sample(frames, len(frames)):
        x, y = rng.randint(0, max(0, d["W"] - 640)), rng.randint(0, max(0, d["H"] - 640))
        t = (x, y, x + 640, y + 640)
        if d["W"] >= 640 and d["H"] >= 640 and not any(pc.inter(b, t) > 0 for b in d["vehicles"] + d["plates"] + d["doubt"] + d["other"]):
            out.append((d, (x, y)))
        if len(out) >= n:
            break
    return out


def plate_sources(photos, rng, n=3500):
    """Sharp real plates (from training photos only) to paste over blurred ones."""
    def one(d):
        im, out = pc.imread(d["p"]), []
        for b in d["plates"][:len(d["plates"]) - d["extra"] or None]:
            x1, y1, x2, y2 = (int(v) for v in pc.clamp(b, d["W"], d["H"]))
            c = im[y1:y2, x1:x2]
            if x2 - x1 >= 60 and y2 - y1 >= 18 and np.abs(c[..., 0].astype(int) - c[..., 2]).mean() < 4:
                continue  # from a grey photo: a grey patch on a colour picture would give the paste away
            if x2 - x1 >= 60 and y2 - y1 >= 18 and x2 - x1 >= 1.1 * (y2 - y1) and cv2.Laplacian(cv2.cvtColor(c, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var() >= 60:
                out.append(c.copy())
        return out
    pick, out = rng.sample(photos, len(photos)), []
    with ThreadPoolExecutor(12) as ex:
        for i in range(0, len(pick), 2000):
            out += [c for r in ex.map(one, pick[i:i + 2000]) for c in r]
            if len(out) >= n:
                break
    return out[:n]


def _start(sources, out, split, seed):
    global _job
    cv2.setNumThreads(1)
    _job = (Maker(sources), out, split, seed)


def _work(a):
    """Write the images of one job; returns the plate widths per image."""
    maker, out, split, seed = _job
    kind, i, job = a
    res, S = [], pc.SIZE
    for j, (x, rows) in enumerate(getattr(maker, kind)(job, random.Random(f"{seed}-{kind}-{i}"))):
        name = f"{kind}_{i:05d}_{j}"
        cv2.imencode(".jpg", x, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tofile(str(out / "images" / split / (name + ".jpg")))
        (out / "labels" / split / (name + ".txt")).write_text("".join(
            "%d %.6f %.6f %.6f %.6f\n" % (c, (b[0] + b[2]) / 2 / S, (b[1] + b[3]) / 2 / S, (b[2] - b[0]) / S, (b[3] - b[1]) / S) for c, b in rows))
        res.append([b[2] - b[0] for c, b in rows if c == 0])
    return res


def make(split, photos, frames, field, sources, counts, out, seed, workers=9):
    rng = random.Random(seed)
    # vehicles in photos that carry a whole plate; and vehicles certainly without one, for variety
    cars, bare = [], []
    for d in photos:
        for r in regions_of(d, rng):
            if doubtful(d, r):
                continue
            seen = [p for p in d["plates"] if pc.inside_frac(p, r) >= 0.9]
            if not seen:
                bare.append((d, r))
            # turned-over cars and the many grey, rotated copies of one collection teach little about roads
            elif all(p[2] - p[0] >= 0.6 * (p[3] - p[1]) for p in seen) and ("V_P_I" not in d["p"] or rng.random() < 0.4):
                cars.append((d, r))
    scenes = {}  # the user's own cameras: few vehicles, many photos of each, so draw a scene first
    for d in field["photos"] + field["bare"]:
        for r in regions_of(d, rng):
            if not d["plates"] or any(pc.inside_frac(p, r) >= 0.9 for p in d["plates"]):
                scenes.setdefault((bool(d["plates"]), d["scene"]), []).append((d, r))
    kinds = sorted({k[0] for k in scenes})
    pick = lambda plate: rng.choice(rng.choice([v for k, v in sorted(scenes.items()) if k[0] == (plate if plate in kinds else kinds[0])]))
    rng.shuffle(cars)
    rng.shuffle(bare)
    n9 = int(counts["far"] * 0.7)
    need = n9 * 9 + (counts["far"] - n9) * 4
    deck = [c for i in range(1 + need // max(1, len(cars))) for c in rng.sample(cars, len(cars))][:need]
    for i in range(0, need, 12):
        deck[i] = rng.choice(bare) if bare else deck[i]
    if scenes:
        for i in range(5, need, 140):
            deck[i] = pick(True)
        for i in range(75, need, 140):
            deck[i] = pick(False)
    far, k = [], 0
    for i in range(counts["far"]):
        n = 9 if i < n9 else 4
        far.append(deck[k:k + n])
        k += n
    # real plates on road cameras, and things that only look like plates: every one of them, again and again
    pool = []
    for d in frames:
        for r in regions_of(d, rng):
            if not doubtful(d, r) and any(pc.inside_frac(b, r) >= 0.9 for b in [p for p in d["plates"] if p not in d["paste"]] + d["other"]):
                pool.append((d, r))
    print(split, len(pool), "road vehicles with a real plate or a look-alike", flush=True)
    draw = lambda n: [x for i in range(1 + n // max(1, len(pool))) for x in rng.sample(pool, len(pool))][:n] if pool else []
    n9 = int(counts["real"] * 0.6)
    deck = draw(n9 * 9 + (counts["real"] - n9) * 4)
    real = [deck[i:i + 9] for i in range(0, n9 * 9, 9)] + [deck[i:i + 4] for i in range(n9 * 9, len(deck), 4)] if pool else []
    near = draw(int(counts["single"] * 0.3))
    good = [d for d in photos if not d["doubt"] and d["plates"]]
    plated = [d for d in frames if d["plates"]]
    jobs = {
        "road": [(d, False) for d in rng.sample(frames, len(frames))] + [(d, True) for d in rng.sample(plated, len(plated))] + [(d, False) for d in rng.sample(plated, len(plated))],
        "real": real,
        "far": far,
        "single": [pick(rng.random() < 0.6) if scenes and rng.random() < 0.08 else rng.choice(cars) for _ in range(counts["single"] - len(near))] + near,
        "whole": rng.sample(good, min(len(good), int(counts["whole"] * 0.85))) + rng.sample([d for d in plated if not d["doubt"]], min(int(counts["whole"] * 0.15), sum(not d["doubt"] for d in plated))),
        "empty": (field["empty"] * 2 + empty_tiles(frames, rng, counts["empty"]))[:counts["empty"] + 2 * len(field["empty"])] if counts["empty"] else [],
    }
    for sub in ("images", "labels"):
        (out / sub / split).mkdir(parents=True, exist_ok=True)
    stats = {}

    with ProcessPoolExecutor(workers, initializer=_start, initargs=(sources, out, split, seed)) as ex:
        for kind, js in jobs.items():
            n, widths, i = 0, [], 0
            while n < counts.get(kind, 0) + (2 * len(field["empty"]) if kind == "empty" else 0) and i < len(js):
                part = [(kind, i + k, j) for k, j in enumerate(js[i:i + 200])]
                for res in ex.map(_work, part, chunksize=8):
                    n += len(res)
                    widths += [w for r in res for w in r]
                i += len(part)
            stats[kind] = dict(images=n, plates=len(widths), plate_px=[int(v) for v in np.percentile(widths, [10, 50, 90])] if widths else [])
            print(split, kind, stats[kind], flush=True)
    return stats


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mine", help="step 1: write vehicles and plate-like boxes of --images to this file")
    ap.add_argument("--images", nargs="+")
    ap.add_argument("--plate-model", action="append", help="checkpoint to search with (repeat; default: the two older ones)")
    ap.add_argument("--mined", help="step 1 output for det8 images/train")
    ap.add_argument("--mined-road", help="step 1 output for the original UVH-26 frames (det8 has plates pasted on them)")
    ap.add_argument("--mined-val", help="the same for det8 images/val (photos for choosing the model)")
    ap.add_argument("--near", default=ROOT / "training/hardneg/near_copies.json", help="names of training photos that are near-copies of held-out ones")
    ap.add_argument("--test", nargs="+", default=[ROOT / "training/hardneg/test_photos.txt"], help="lists of test photos: never used here")
    ap.add_argument("--out", type=Path, default=ROOT / "datasets/plate_crops")
    ap.add_argument("--limit", type=float, default=1.0, help="share of the images to make (for a quick look)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=9, help="processes, about 250 MB each")
    a = ap.parse_args()
    if a.mine:
        return mine(a.images, a.mine, a.plate_model or ["runs/detect/det5-bikes/weights/last.pt", "runs/detect/det26-s3/weights/best.pt"])
    if not a.mined:
        ap.error("step 2 needs --mined")
    t0 = time.time()
    cv2.setNumThreads(1)
    near = set(json.loads(Path(a.near).read_text()))
    test = {Path(l.strip().replace("\\", "/")).name for f in a.test for l in open(f, encoding="utf-8") if l.strip()}
    recs = [json.loads(l) for l in open(a.mined, encoding="utf-8")]
    name = lambda r: Path(r["p"]).name
    frames = [r for r in recs if name(r).startswith("uvh_") and "/det8/" in r["p"].replace("\\", "/")]
    photos = [r for r in recs if not name(r).startswith("uvh_") and "/det8/" in r["p"].replace("\\", "/") and name(r) not in near]
    if a.mined_road:
        road = {name(r): r for r in map(json.loads, open(a.mined_road, encoding="utf-8"))}
        frames = [dict(road[name(r)], p=r["p"]) for r in frames if name(r) in road]
    frames.sort(key=name)
    with ThreadPoolExecutor(12) as ex:
        dev_frames = list(ex.map(lambda r: load(r, True), frames[::17]))
        frames = list(ex.map(lambda r: load(r, True), [r for i, r in enumerate(frames) if i % 17 and name(r) not in near], chunksize=32))
        photos = list(ex.map(lambda r: load(r, False), photos, chunksize=32))
    field = {"photos": [], "bare": [], "empty": []}
    if FIELD.exists():
        for f in json.loads(FIELD.read_text(encoding="utf-8")):
            if f["test"]:
                continue
            path, boxes = str(ROOT / f["image"]), [tuple(b) for b in f["vehicles"]]
            d = dict(p=path, W=f["W"], H=f["H"], scene=f["scene"], plates=[tuple(b) for b in f["plates"]], extra=0, paste=[], other=[], doubt=[], vehicles=boxes, stage1=boxes)
            if f["no_plate"] and not boxes:
                field["empty"].append(path)
            elif not f["drawn_box"]:  # a drawn box around a plate would teach the box, not the plate
                field["photos" if f["plates"] else "bare"].append(d)
    print(f"{len(photos)} photos, {len(frames)} road frames, {sum(len(d['plates']) - len(d['paste']) for d in frames)} real plates, {sum(len(d['paste']) for d in frames)} to paste, {sum(len(d['other']) for d in frames)} look-alikes on them, "
          f"field photos: {len(field['photos'])} with a plate, {len(field['bare'])} vehicles without, {len(field['empty'])} empty ({time.time() - t0:.0f} s)", flush=True)
    if a.out.exists() and a.out.name == "plate_crops":
        for sub in ("images", "labels"):
            shutil.rmtree(a.out / sub, ignore_errors=True)
    sources = plate_sources(photos, random.Random(a.seed))
    print(len(sources), "plates to paste (%.0f s)" % (time.time() - t0), flush=True)
    scale = lambda c: {k: max(1, int(v * a.limit)) if v else 0 for k, v in c.items()}
    stats = {"train": make("train", photos, frames, field, sources, scale(COUNTS), a.out, a.seed, a.workers)}
    if a.mined_val:
        dev = [load(r, False) for r in (json.loads(l) for l in open(a.mined_val, encoding="utf-8")) if not name(r).startswith("uvh_") and name(r) not in test]
        print(len(dev), "photos for choosing the model", flush=True)
        stats["val"] = make("val", dev, dev_frames, {"photos": [], "bare": [], "empty": []}, sources, scale(DEV_COUNTS), a.out, a.seed + 1, a.workers)
    (a.out / "plate_crops.yaml").write_text(f"path: {a.out.as_posix()}\ntrain: images/train\nval: images/val\nnames:\n  0: plate\n  1: vehicle\n", encoding="utf-8")
    (a.out / "stats.json").write_text(json.dumps(stats, indent=1))
    print("done in %.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
