"""Plate verifier: a tiny CNN that answers "is this crop really a number plate?".

Why: field logs showed ~70% of live plate events were false detections (safety vests,
asphalt, leaves, wheels, signboards). The autoregressive OCR then emits its learned
prior (KL07CD7771 x58, KL07J7777 x49 in the logs) which passes the format regex, so
regex checks and multi-frame voting cannot stop it (a static texture gives the SAME
hallucination every frame). The verifier sees the crop the OCR would see, before OCR,
in about 1 ms on CPU.

Road cameras (2026-12-23): the first version had seen road-camera crops only as negatives and
learned "road camera = not a plate": it rejected 54 % of the real plates the detector found on
UVH-26 frames. Now it also trains on boxes from those frames judged by eye (road_plates.json):
real plates on one side; EICHER, HORN, phone numbers, grilles and lights on the other. Real plates
that had slipped into its old negatives were taken out (verifier_relabel.json).

Data (cached in training/hardneg/verifier_cache.npz with the name of the picture that each crop comes from; 6 is cut
from the frames each time). Nothing comes from a picture that is nearly the same as one of the final tests
(near_copies.json).
  positives  GT plate boxes of datasets/typed/train (+ jittered copies)
             real plates from field events (training/hardneg/old_events_labels.json)
  negatives  1. detector false positives on datasets/typed/train (det26-s3, conf >= 0.05,
                no overlap with any GT plate, conf < 0.45)
             2. detector false positives on UNSEEN UVH-26 Bengaluru CCTV frames: plate
                detections whose centre lies outside every annotated vehicle (all 14 UVH
                classes incl. "Others", from the COCO json) -> road, signs, trees, walls
             3. vehicle parts: plate-shaped crops inside GT vehicles that overlap no GT
                plate and no detector plate (grilles, lights, wheels, stickers)
             4. random plate-shaped crops away from plates
             5. field false positives (oversampled)
  road       6. judged boxes on UVH-26 training frames: real plates and look-alikes
Evaluation
  * every 10th photo of datasets/typed (all exports of one photo on the same side)
  * every 17th UVH-26 training frame (the frames build_plate_crops.py holds out as well)
  * field, temporal split: the events of one camera from --field-split-hour on are the test; its
    earlier events and all events of the other cameras train (realistic: a site is calibrated on
    its first hours, then runs)
Output (in --out)
  plate_verifier_eval.onnx/.json/.pt  evaluation run (field test split held out)
  plate_verifier.onnx/.json/.pt       --final: trained on the field test split too
  models/plate_verifier.onnx/.json (since 2026-12-23) is the average of two EVALUATION runs, --seed 17 and
  --seed 1 (runs/plate_verifier/): two --final runs together found 1 to 3 points fewer plates on held-out
  photos and road frames. So the field test in its .json is a real test. Made with
    --measure runs/plate_verifier/start17/plate_verifier_eval.pt runs/plate_verifier/start1/plate_verifier_eval.pt
    --threshold 0.55 --out DIR
  and copied as plate_verifier.*.
  The server reads the threshold from the .json. --threshold sets it: choose it together with the plate
  detector on the held-out road frames (0.05 steps; see "threshold_note" in the .json). Without it the
  threshold keeps --recall of the photo plates and --road-recall of the road plates, which lets too many
  look-alikes through.
  input [N,3,48,144] float RGB 0..1 -> [N,1] probability

Usage: python training/train_plate_verifier.py [--mine-images 9000] [--epochs 24] [--final] [--threshold T] [--out DIR]
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
H, W = 48, 144
SEED = 17
CACHE = ROOT / "training/hardneg/verifier_cache.npz"
UVH = ROOT / "datasets/uvh26"
ROAD = ROOT / "training/hardneg/road_plates.json"          # {frame: [[x1, y1, x2, y2, kind], ...]}
RELABEL = ROOT / "training/hardneg/verifier_relabel.json"  # {array: {"rows": length, "plate" | "unsure": [index]}}
NEAR = ROOT / "training/hardneg/near_copies.json"  # training pictures that are near-copies of test pictures
KINDS = ("pos", "neg_det", "neg_part", "neg_rand", "neg_uvh")  # arrays of the cache; "<kind>_from" = names of the pictures


def imread(p):
    d = np.fromfile(str(p), np.uint8)
    return cv2.imdecode(d, cv2.IMREAD_COLOR) if d.size else None


def expand(b, Wi, Hi, mx=0.12, my=0.18, jitter=0.0, rng=None):
    x1, y1, x2, y2 = b
    w, h = x2 - x1, y2 - y1
    if jitter and rng is not None:
        dx, dy = rng.uniform(-jitter, jitter) * w, rng.uniform(-jitter, jitter) * h
        s = 1 + rng.uniform(-jitter, jitter)
        cx, cy = (x1 + x2) / 2 + dx, (y1 + y2) / 2 + dy
        w, h = w * s, h * s
        x1, y1, x2, y2 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
    x1, y1 = max(0, int(x1 - mx * w)), max(0, int(y1 - my * h))
    x2, y2 = min(Wi, int(x2 + mx * w)), min(Hi, int(y2 + my * h))
    return x1, y1, x2, y2


def to_tile(img_bgr):
    """BGR crop -> RGB 48x144 uint8 (stretch; the Rust runtime does the same)."""
    if img_bgr is None or img_bgr.size == 0 or min(img_bgr.shape[:2]) < 4:
        return None
    return cv2.cvtColor(cv2.resize(img_bgr, (W, H), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)


def crop_tile(im, b, **kw):
    Hi, Wi = im.shape[:2]
    x1, y1, x2, y2 = expand(b, Wi, Hi, **kw)
    return to_tile(im[y1:y2, x1:x2])


def iou(a, b):
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def overlaps(a, b):
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def read_boxes(lbl: Path, Wi, Hi):
    plates, vehicles = [], []
    if lbl.exists():
        for row in lbl.read_text().splitlines():
            t = row.split()
            if len(t) >= 5:
                cx, cy, w, h = (float(v) for v in t[1:5])
                b = ((cx - w / 2) * Wi, (cy - h / 2) * Hi, (cx + w / 2) * Wi, (cy + h / 2) * Hi)
                (plates if t[0] == "0" else vehicles).append(b)
    return plates, vehicles


def rand_plate_box(rng, Wi, Hi, region=None, rel=(0.06, 0.3)):
    if region is None:
        region = (0, 0, Wi, Hi)
    rw, rh = region[2] - region[0], region[3] - region[1]
    bw = rng.uniform(*rel) * rw
    bh = bw / rng.uniform(1.5, 5.0)
    if bw < 12 or bh < 6 or bw > rw or bh > rh:
        return None
    x1 = region[0] + rng.uniform(0, rw - bw)
    y1 = region[1] + rng.uniform(0, rh - bh)
    return (x1, y1, x1 + bw, y1 + bh)


def batched_predict(det, ims, conf):
    return det.predict(ims, imgsz=640, conf=conf, iou=0.6, classes=[0], verbose=False, half=True)


def held_frames():
    """Every 17th UVH-26 training frame, as in build_plate_crops.py."""
    return set(sorted(p.name for p in (ROOT / "datasets/det8/images/train").glob("uvh_*.jpg"))[::17])


def sides(names, held, near):
    """0 = train, 1 = held out, 2 = unused, for each crop by the name of its picture. All exports of one photo (the same
    name before ".rf.") go to one side."""
    def side(n):
        if n.startswith("uvh_"):
            return 1 if n in held else 2 if n in near else 0
        return 2 if n in near else int(zlib.crc32(n.split(".rf.")[0].encode()) % 10 == 0)
    return np.array([side(str(n)) for n in names], np.int8)


def mine_typed(det, n_images, rng):
    """-> pos, neg_det, neg_part, neg_rand: lists of (crop, name of the picture)"""
    imgs = sorted((ROOT / "datasets/typed/images/train").glob("*.*"))
    rng.shuffle(imgs)
    imgs = imgs[:n_images]
    pos, neg_det, neg_part, neg_rand = [], [], [], []
    B = 16
    for s in range(0, len(imgs), B):
        batch = [(p, imread(p)) for p in imgs[s:s + B]]
        batch = [(p, im) for p, im in batch if im is not None]
        if not batch:
            continue
        res = batched_predict(det, [im for _, im in batch], 0.05)
        for (p, im), r in zip(batch, res):
            Hi, Wi = im.shape[:2]
            gts, vehs = read_boxes(ROOT / "datasets/typed/labels/train" / (p.stem + ".txt"), Wi, Hi)
            preds = []
            if r.boxes is not None:
                preds = [(tuple(map(float, b)), float(c)) for b, c in
                         zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy())]
            for g in gts:
                for k in range(2):
                    t = crop_tile(im, g, jitter=0.08 if k else 0.0, rng=rng)
                    if t is not None:
                        pos.append((t, p.name))
            for b, c in preds:
                if c > 0.45 or any(iou(b, g) > 0.05 for g in gts):
                    continue
                t = crop_tile(im, b)
                if t is not None:
                    neg_det.append((t, p.name))
            for v in vehs:  # vehicle parts
                for _ in range(2):
                    b = rand_plate_box(rng, Wi, Hi, region=v, rel=(0.12, 0.45))
                    if b is None or any(overlaps(b, g) for g in gts) or any(overlaps(b, pb) for pb, _ in preds):
                        continue
                    t = crop_tile(im, b, mx=0.0, my=0.0)
                    if t is not None:
                        neg_part.append((t, p.name))
            for _ in range(2):
                b = rand_plate_box(rng, Wi, Hi)
                if b is None or any(overlaps(b, g) for g in gts):
                    continue
                t = crop_tile(im, b, mx=0.0, my=0.0)
                if t is not None:
                    neg_rand.append((t, p.name))
        if (s // B) % 100 == 0:
            print(f"typed {s}/{len(imgs)} pos={len(pos)} det={len(neg_det)} part={len(neg_part)} rand={len(neg_rand)}",
                  flush=True)
    return pos, neg_det, neg_part, neg_rand


def uvh_vehicle_boxes():
    """file stem -> every annotated box (all UVH classes incl. Others), xyxy pixels."""
    out = {}
    for split in ("Train", "Val"):
        p = UVH / f"UVH-26-MV-{split}.json"
        if not p.exists():
            continue
        ann = json.loads(p.read_text())
        name = {im["id"]: Path(im["file_name"]).stem for im in ann["images"]}
        for a in ann["annotations"]:
            x, y, w, h = a["bbox"]
            out.setdefault("uvh_" + name[a["image_id"]], []).append((x, y, x + w, y + h))
    return out


def mine_uvh(det):
    boxes = uvh_vehicle_boxes()
    imgs = sorted((UVH / "images/train").glob("*.jpg"))  # images/val is for testing
    neg = []
    B = 16
    for s in range(0, len(imgs), B):
        batch = [(p, imread(p)) for p in imgs[s:s + B]]
        batch = [(p, im) for p, im in batch if im is not None and p.stem in boxes]
        if not batch:
            continue
        res = batched_predict(det, [im for _, im in batch], 0.08)
        for (p, im), r in zip(batch, res):
            if r.boxes is None:
                continue
            vb = boxes[p.stem]
            for b in r.boxes.xyxy.cpu().numpy():
                b = tuple(map(float, b))
                cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
                inside = False
                for v in vb:
                    mx, my = 0.08 * (v[2] - v[0]), 0.08 * (v[3] - v[1])
                    if v[0] - mx <= cx <= v[2] + mx and v[1] - my <= cy <= v[3] + my:
                        inside = True
                        break
                if inside:
                    continue
                t = crop_tile(im, b)
                if t is not None:
                    neg.append((t, p.name))
        if (s // B) % 50 == 0:
            print(f"uvh {s}/{len(imgs)} neg={len(neg)}", flush=True)
    return neg


def road_data():
    """Crops of the judged boxes on UVH-26 training frames, as the detector would hand them over (+ jittered copies)."""
    held = held_frames()
    copies = set(json.loads(NEAR.read_text())) - held  # nearly the same picture as a test frame

    def one(item):
        name, boxes = item
        im, rng, res = imread(UVH / "images/train" / name), random.Random(name), []
        for *b, kind in boxes:
            if kind not in ("plate", "other") or b[2] - b[0] < 16 or b[3] - b[1] < 6:
                continue
            for k in range(1 if name in held else 2 if kind == "plate" else 3):
                t = crop_tile(im, b, jitter=0.08 if k else 0.0, rng=rng)
                if t is not None:
                    res.append((("te_" if name in held else "tr_") + ("pos" if kind == "plate" else "neg"), t))
        return res

    out = {"tr_pos": [], "tr_neg": [], "te_pos": [], "te_neg": []}
    with ThreadPoolExecutor(8) as ex:
        for res in ex.map(one, sorted((n, b) for n, b in json.loads(ROAD.read_text(encoding="utf-8")).items() if n not in copies), chunksize=16):
            for key, t in res:
                out[key].append(t)
    return out


def field_data(split_hour: int):
    field = json.loads((ROOT / "training/hardneg/old_events_labels.json").read_text())
    ts = {}
    for f in (ROOT / "evidence/live").glob("*/events.csv"):
        for r in csv.DictReader(open(f, encoding="utf-8")):
            ts[r["plate_image"]] = r["timestamp"]
    out = {"tr_pos": [], "tr_neg": [], "te_pos": [], "te_neg": []}
    for f in field:
        if f["label"] == "unsure":
            continue
        t = to_tile(imread(f["plate_image"]))
        if t is None:
            continue
        stamp = ts.get(f["plate_image"], "")
        hour = int(stamp[11:13]) if len(stamp) >= 13 and stamp[11:13].isdigit() else 0
        test = f["camera"] == "103.134.114.82" and hour >= split_hour
        key = ("te_" if test else "tr_") + ("neg" if f["label"] == "fp" else "pos")
        out[key].append(t)
    return out


class Verifier(nn.Module):
    def __init__(self, k=1.0):
        super().__init__()
        c = lambda v: int(round(v * k / 8)) * 8

        def cbr(i, o, s=1):
            return nn.Sequential(nn.Conv2d(i, o, 3, s, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))

        self.f = nn.Sequential(cbr(3, c(16), 2), cbr(c(16), c(32), 2), cbr(c(32), c(48)), cbr(c(48), c(64), 2),
                               cbr(c(64), c(96)), cbr(c(96), c(128), 2), cbr(c(128), c(128)))
        self.head = nn.Linear(2 * c(128), 1)

    def forward(self, x):
        z = self.f(x)
        z = torch.cat([F.adaptive_avg_pool2d(z, 1), F.adaptive_max_pool2d(z, 1)], 1).flatten(1)
        return torch.sigmoid(self.head(z))


def tilt(x: torch.Tensor, around: torch.Tensor | None = None) -> torch.Tensor:
    """Seen from the side: the text runs uphill or downhill through the box; also looser and shifted boxes. What comes
    into view beside the old crop is smeared border, or for half of the crops a piece of `around` (vehicle parts)."""
    n, dev = x.shape[0], x.device
    u = lambda lo, hi: lo + (hi - lo) * torch.rand(n, device=dev)
    s = u(-0.7, 0.7) * (torch.rand(n, device=dev) < 0.75)                 # rise over the whole width, in crop heights
    sx, sy = u(0.85, 1.2), u(0.85, 1.25) * (1 + 2 * s.abs())              # above 1: more surroundings, smaller plate
    a = torch.stack([torch.stack([sx, u(-0.1, 0.1), u(-0.1, 0.1)], 1), torch.stack([s * sy, sy, u(-0.1, 0.1)], 1)], 1)
    grid = F.affine_grid(a, x.shape, align_corners=False)
    y = F.grid_sample(x, grid, padding_mode="border", align_corners=False)
    if around is None or not len(around):
        return y
    old = F.grid_sample(torch.ones_like(x[:, :1]), grid, padding_mode="zeros", align_corners=False)
    other = around[torch.randint(len(around), (n,), device=dev)]
    use = (torch.rand(n, 1, 1, 1, device=dev) < 0.5).float()
    return y * (1 - use) + use * (y * old + other * (1 - old))


def augment(x: torch.Tensor, around: torch.Tensor | None = None) -> torch.Tensor:
    """Tilt, light, low-resolution and blur augmentation on [N,3,H,W] floats in 0..1; `around`: see tilt()."""
    n = x.shape[0]
    dev = x.device
    t = torch.rand(n, device=dev) < 0.45
    if t.any():
        x[t] = tilt(x[t], around)
    lr = torch.rand(n, device=dev) < 0.4  # low-res: field plates are often 30-60 px wide
    if lr.any():
        s = float(np.random.uniform(0.25, 0.7))
        small = F.interpolate(x[lr], scale_factor=s, mode="bilinear", align_corners=False, antialias=True)
        x[lr] = F.interpolate(small, size=(H, W), mode="bilinear", align_corners=False)
    g = 1 + (torch.rand(n, 1, 1, 1, device=dev) - 0.5) * 0.8
    b = (torch.rand(n, 1, 1, 1, device=dev) - 0.5) * 0.4
    x = (x * g + b).clamp(0, 1)
    gray = (torch.rand(n, 1, 1, 1, device=dev) < 0.2).float()
    x = gray * x.mean(1, keepdim=True).expand_as(x) + (1 - gray) * x
    blur = torch.rand(n, device=dev) < 0.3
    if blur.any():
        k = torch.tensor([1, 4, 6, 4, 1], dtype=x.dtype, device=dev)
        k = ((k[:, None] * k[None, :]) / 256).expand(3, 1, 5, 5)
        x[blur] = F.conv2d(F.pad(x[blur], (2, 2, 2, 2), mode="replicate"), k, groups=3)
    noise = (torch.rand(n, 1, 1, 1, device=dev) < 0.3).float()
    return (x + noise * torch.randn_like(x) * 0.04).clamp(0, 1)


def train(X: np.ndarray, Y: np.ndarray, epochs: int, dev: str, width: float = 1.0, seed: int = SEED) -> Verifier:
    torch.manual_seed(seed)
    np.random.seed(seed)
    Xt = torch.from_numpy(X)  # NHWC; turned per batch, a second copy would need 2 GB
    Yt = torch.from_numpy(Y.astype(np.float32))
    if dev == "cuda" and torch.cuda.mem_get_info()[0] > 1.5 * X.nbytes:
        Xt, Yt = Xt.to(dev), Yt.to(dev)
    model = Verifier(width).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    steps = epochs * ((len(Xt) + 255) // 256)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps)
    pos_w = float((Yt == 0).sum() / max(1, int((Yt == 1).sum())))
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xt), device=Xt.device)
        tot = 0.0
        for i in range(0, len(Xt), 256):
            idx = perm[i:i + 256]
            x = Xt[idx].to(dev).permute(0, 3, 1, 2).float() / 255
            y = Yt[idx].to(dev)
            x = augment(x, x[y < 0.5].clone())  # no flips: plates are not mirror-symmetric
            p = model(x).squeeze(1).clamp(1e-6, 1 - 1e-6)
            w = torch.where(y > 0.5, torch.full_like(y, pos_w), torch.ones_like(y))
            loss = F.binary_cross_entropy(p, y, weight=w)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(idx)
        print(f"epoch {ep + 1}/{epochs} loss {tot / len(Xt):.4f}", flush=True)
    return model.eval()


class Together(nn.Module):
    """Several trainings asked at once: the mean of their scores (as log odds) is steadier than any one of them."""

    def __init__(self, parts):
        super().__init__()
        self.parts = nn.ModuleList(parts)

    def forward(self, x):
        p = torch.stack([m(x) for m in self.parts]).clamp(1e-6, 1 - 1e-6)
        return torch.sigmoid((torch.log(p) - torch.log(1 - p)).mean(0))


def together(states):
    """One model from one or more saved state dicts (also from the state dict of a Together)."""
    parts = []
    for st in states:
        n = 1 + max((int(k.split(".")[1]) for k in st if k.startswith("parts.")), default=-1)
        for part in [{k[len(f"parts.{i}."):]: t for k, t in st.items() if k.startswith(f"parts.{i}.")} for i in range(n)] or [st]:
            shapes = {k: t.shape for k, t in part.items()}
            m = next(m for m in (Verifier(k / 8) for k in range(4, 33)) if {k: t.shape for k, t in m.state_dict().items()} == shapes)
            m.load_state_dict(part)
            parts.append(m)
    return parts[0] if len(parts) == 1 else Together(parts)


@torch.no_grad()
def scores(model, arr, dev):
    if len(arr) == 0:
        return np.zeros(0)
    out = []
    for i in range(0, len(arr), 512):
        x = torch.from_numpy(np.ascontiguousarray(arr[i:i + 512])).permute(0, 3, 1, 2).to(dev).float() / 255
        out.append(model(x).squeeze(1).cpu().numpy())
    return np.concatenate(out)


def stack(lst):
    return np.stack(lst).astype(np.uint8) if len(lst) else np.zeros((0, H, W, 3), np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mine-images", type=int, default=9000)
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--width", type=float, default=1.0, help="channel multiplier")
    ap.add_argument("--seed", type=int, default=SEED, help="another random start, for an average of several trainings (--measure A.pt B.pt)")
    ap.add_argument("--recall", type=float, default=0.99, help="per-crop plate recall of the operating point")
    ap.add_argument("--road-recall", type=float, default=0.95, help="the same for held-out road-camera plates")
    ap.add_argument("--threshold", type=float, help="operating point of the server instead of --recall / --road-recall")
    ap.add_argument("--threshold-note", default="", help="how it was chosen, for the .json")
    ap.add_argument("--measure", type=Path, nargs="+", metavar="PT", help="do not train: measure these weights and export them again; several files become one model that averages them")
    ap.add_argument("--field-split-hour", type=int, default=9)
    ap.add_argument("--field-weight", type=int, default=15)
    ap.add_argument("--remine", action="store_true")
    ap.add_argument("--final", action="store_true", help="also train on the field test split, then export")
    ap.add_argument("--out", type=Path, default=ROOT / "models", help="folder for the .onnx, .json and .pt files")
    a = ap.parse_args()
    if a.measure:  # which of the two models it is stands in the file name
        if len({p.name for p in a.measure}) > 1:
            ap.error("--measure: either plate_verifier.pt files or plate_verifier_eval.pt files")
        a.final = a.measure[0].name == "plate_verifier.pt"
    rng = random.Random(SEED)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    if CACHE.exists() and not a.remine:
        z = dict(np.load(CACHE))
    else:
        from ultralytics import YOLO
        det, z = YOLO(str(ROOT / "runs/detect/det26-s3/weights/best.pt")), {}
        for k, crops in zip(KINDS, (*mine_typed(det, a.mine_images, rng), mine_uvh(det))):
            z[k], z[k + "_from"] = stack([t for t, _ in crops]), np.array([n for _, n in crops])
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(CACHE, **z)
        print(f"NOTE: the corrections in {RELABEL.name} are for the previous cache: some new negatives are real plates", flush=True)
    crops = {k: [(z[k], z[k + "_from"])] for k in KINDS}
    if RELABEL.exists() and not a.remine:  # its indices belong to the cached arrays
        for k, v in json.loads(RELABEL.read_text()).items():
            x, names = crops[k][0]
            if v["rows"] != len(x):
                raise SystemExit(f"{RELABEL} belongs to another {CACHE.name}: sort the new neg_det and neg_uvh crops by eye first")
            crops["pos"].append((x[v["plate"]], names[v["plate"]]))
            crops[k] = [tuple(np.delete(q, v["plate"] + v["unsure"], axis=0) for q in (x, names))]
    del z
    near, held = set(json.loads(NEAR.read_text())), held_frames()
    parts = {}
    for k in KINDS:
        x, names = (np.concatenate(v) for v in zip(*crops.pop(k)))
        side = sides(names, held, near)
        parts[k] = x[side == 0], x[side == 1]
        print(f"{k}: {len(parts[k][0])} crops for training, {len(parts[k][1])} held out, {(side == 2).sum()} unused (too much like a test picture)", flush=True)
        del x
    fd = {k: stack(v) for k, v in field_data(a.field_split_hour).items()}
    rd = {k: stack(v) for k, v in road_data().items()}
    print({**{f"road_{k}": len(v) for k, v in rd.items()}, **{f"field_{k}": len(v) for k, v in fd.items()}}, flush=True)
    fw = a.field_weight
    tr_pos = [parts["pos"][0], rd["tr_pos"]] + [fd["tr_pos"]] * fw
    tr_neg = [parts[k][0] for k in ("neg_det", "neg_part", "neg_rand")] + [parts["neg_uvh"][0]] * 2 + [rd["tr_neg"]] + [fd["tr_neg"]] * fw
    if a.final:
        tr_pos += [fd["te_pos"]] * fw
        tr_neg += [fd["te_neg"]] * fw
    n_pos, n_neg = sum(map(len, tr_pos)), sum(map(len, tr_neg))
    if a.measure:
        model = together([torch.load(p, map_location=dev, weights_only=True) for p in a.measure]).to(dev).eval()
    else:
        X = np.concatenate(tr_pos + tr_neg)
        Y = np.concatenate([np.ones(n_pos), np.zeros(n_neg)])
        print(f"training on {n_pos} positive / {n_neg} negative tiles", flush=True)
        model = train(X, Y, a.epochs, dev, a.width, a.seed)
        del X, Y
    del tr_pos, tr_neg

    sp, rp, rn = scores(model, parts["pos"][1], dev), scores(model, rd["te_pos"], dev), scores(model, rd["te_neg"], dev)
    # one threshold for photos and road cameras: keep `recall` of the photo plates and `road_recall` of the road plates
    thr = a.threshold or min(float(np.quantile(sp, 1 - a.recall)), float(np.quantile(rp, 1 - a.road_recall)))
    how = {"threshold_note": a.threshold_note} if a.threshold else {"operating_recall": a.recall, "operating_road_recall": a.road_recall}
    m = {"threshold": round(thr, 4), **how,
         "val_plate_recall": round(float((sp >= thr).mean()), 4),
         "road_plates": len(rp), "road_plate_recall": round(float((rp >= thr).mean()), 4),
         "road_look_alikes": len(rn), "road_look_alikes_rejected": round(float((rn < thr).mean()), 4)}
    for k in ("det", "part", "rand", "uvh"):
        s = scores(model, parts["neg_" + k][1], dev)
        m[f"val_{k}_rejected"] = round(float((s < thr).mean()), 4) if len(s) else None
    if not a.final:
        share = lambda hits: round(float(hits.mean()), 4) if len(hits) else None  # noqa: E731  (a NaN would make the server ignore the file)
        tp, tn = scores(model, fd["te_pos"], dev), scores(model, fd["te_neg"], dev)
        m["field_test"] = {"split": f"one gate camera, its events at/after {a.field_split_hour}:00",
                           "plates": len(tp), "false_positives": len(tn),
                           "at_the_threshold": {"field_plate_recall": share(tp >= thr), "field_fp_rejected": share(tn < thr)}}
        for r in (0.995, 0.99, 0.985, 0.98, 0.97, 0.95):
            t = float(np.quantile(sp, 1 - r))
            m["field_test"][f"at_recall_{r}"] = {
                "threshold": round(t, 4),
                "field_plate_recall": share(tp >= t), "field_fp_rejected": share(tn < t)}
    m["train_counts"] = {"pos": n_pos, "neg": n_neg}
    m["input"] = [1, 3, H, W]
    m["layout"] = "NCHW float32 RGB 0..1; crop = plate box expanded 12% x / 18% y, stretched to 144x48"
    print(json.dumps(m, indent=1), flush=True)
    model.cpu()
    a.out.mkdir(parents=True, exist_ok=True)
    out = a.out / ("plate_verifier.onnx" if a.final else "plate_verifier_eval.onnx")
    torch.save(model.state_dict(), out.with_suffix(".pt"))
    torch.onnx.export(model, torch.zeros(1, 3, H, W), str(out), input_names=["images"], output_names=["prob"],
                      dynamic_axes={"images": {0: "n"}, "prob": {0: "n"}}, opset_version=17, dynamo=False)
    if a.final:
        ev = a.out / "plate_verifier_eval.json"
        ev = json.loads(ev.read_text()) if ev.exists() else {}
        if ev.get("threshold") == m["threshold"]:  # else it belongs to another model
            m["evaluation_run"] = ev
        else:
            print(f"no field test in the .json: {a.out} holds no evaluation run with the threshold {m['threshold']}", flush=True)
    out.with_suffix(".json").write_text(json.dumps(m, indent=1))
    print("wrote", out, flush=True)


if __name__ == "__main__":
    sys.exit(main())
