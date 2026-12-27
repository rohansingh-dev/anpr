"""The server's vehicle-first plate search, repeated in Python for training and fast scoring.

Same steps and constants as anpr-rs/crates/anpr-core (pipeline.rs, detector.rs, imageops.rs):
stage 1 finds vehicles on the whole frame; each vehicle box grows by 8 %; the crops are packed
into 640x640 inputs (one crop, 2x2 or 3x3 cells) and the plate model searches those. Change a
constant here only together with the Rust code.

  python training/plate_crops.py check --server scenes.jsonl
      compare with saved output of the real program (`eval_false_plates.py ... --dump scenes.jsonl`)
  python training/plate_crops.py score --plate old=a.pt --plate new=b.pt --set road=list.txt
      plates found by each model on image lists that have YOLO labels (class 0 = plate)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SIZE, GUTTER, PAD = 640, 4, 114
MARGIN, MIN_VEHICLE_PX, MAX_CROPS, MAX_UPSCALE, MAX_GRID = 0.08, 40.0, 18, 3.0, 3
PLATE_CONF, VEHICLE_CONF, NMS_IOU = 0.35, 0.40, 0.45
MIN_PLATE_W, MIN_PLATE_H, MIN_ASPECT, MAX_ASPECT = 24.0, 8.0, 0.25, 8.0
MIN_INSIDE_CELL, CUT_EDGE, PLATE_CONTAINED, PLATE_DUP_AREA = 0.75, 2.0, 0.8, 2.5


# ---------------------------------------------------------------- geometry (types.rs)
def imread(p):
    d = np.fromfile(str(p), np.uint8)
    return cv2.imdecode(d, cv2.IMREAD_COLOR) if d.size else None


def area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def inter(a, b):
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))


def iou(a, b):
    i = inter(a, b)
    u = area(a) + area(b) - i
    return i / u if u > 0 else 0.0


def inside_frac(a, b):
    """Fraction of `a` that lies inside `b`."""
    s = area(a)
    return inter(a, b) / s if s > 0 else 0.0


def clamp(b, w, h):
    return (min(max(b[0], 0.0), w), min(max(b[1], 0.0), h), min(max(b[2], 0.0), w), min(max(b[3], 0.0), h))


def expand(b, fx, fy, w, h):
    mx, my = fx * max(0.0, b[2] - b[0]), fy * max(0.0, b[3] - b[1])
    return clamp((b[0] - mx, b[1] - my, b[2] + mx, b[3] + my), w, h)


def center_inside(b, o, m):
    cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    mx, my = m * (o[2] - o[0]), m * (o[3] - o[1])
    return o[0] - mx <= cx <= o[2] + mx and o[1] - my <= cy <= o[3] + my


def geometry_ok(b):
    w, h = b[2] - b[0], b[3] - b[1]
    return w >= MIN_PLATE_W and h >= MIN_PLATE_H and MIN_ASPECT <= w / max(h, 1.0) <= MAX_ASPECT


# ---------------------------------------------------------------- crops -> model input (imageops.rs)
def resize_region(im, box, w, h):
    """Plain bilinear sampling of a sub-pixel box, no smoothing when shrinking (as the server)."""
    sx, sy = (box[2] - box[0]) / w, (box[3] - box[1]) / h
    m = np.array([[sx, 0.0, box[0] + 0.5 * sx - 0.5], [0.0, sy, box[1] + 0.5 * sy - 0.5]])
    return cv2.warpAffine(im, m, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)


def letterbox(im):
    """Whole frame, top-left, grey padding. Returns (input, scale)."""
    H, W = im.shape[:2]
    s = min(SIZE / W, SIZE / H)
    nw, nh = min(max(int(W * s + 0.5), 1), SIZE), min(max(int(H * s + 0.5), 1), SIZE)
    out = np.full((SIZE, SIZE, 3), PAD, np.uint8)
    out[:nh, :nw] = resize_region(im, (0.0, 0.0, W, H), nw, nh)
    return out, (nw / W + nh / H) * 0.5


def grid(n):
    g = 1
    while g * g < n:
        g += 1
    return g


def cell_scale(r, g):
    a = max(1, SIZE // g - (GUTTER if g > 1 else 0))
    return min(a / max(r[2] - r[0], 1.0), a / max(r[3] - r[1], 1.0), MAX_UPSCALE)


def plan_regions(regions, min_scale, max_grid=MAX_GRID):
    """(runs, big): regions per model input, and regions too large for any cell."""
    queue, big = [], []
    for i, r in enumerate(regions):
        if r[2] - r[0] < 2.0 or r[3] - r[1] < 2.0:
            continue
        g = next((g for g in range(max_grid, 1, -1) if cell_scale(r, g) >= min_scale * 0.999), None)
        if g:
            queue.append((g, i))
        else:
            big.append(i)
    queue.sort(key=lambda q: q[0])
    runs, k = [], 0
    while k < len(queue):
        cap = queue[k][0] ** 2
        runs.append([i for _, i in queue[k:k + cap]])
        k += cap
    return runs, big


def compose(im, regions):
    """Pack frame regions into one input. Returns (input, cells); a cell is (region, x0, y0, w, h)."""
    out = np.full((SIZE, SIZE, 3), PAD, np.uint8)
    H, W = im.shape[:2]
    g = grid(len(regions))
    c = SIZE // g
    a = max(1, c - (GUTTER if g > 1 else 0))
    cells = []
    for i, reg in enumerate(regions):
        r = clamp(reg, W, H)
        x0, y0 = (i % g) * c, (i // g) * c
        rw, rh = r[2] - r[0], r[3] - r[1]
        if rw < 2.0 or rh < 2.0:
            cells.append((r, x0, y0, 0, 0))
            continue
        s = min(a / rw, a / rh, MAX_UPSCALE)
        nw, nh = min(max(int(rw * s + 0.5), 1), a), min(max(int(rh * s + 0.5), 1), a)
        out[y0:y0 + nh, x0:x0 + nw] = resize_region(im, r, nw, nh)
        cells.append((r, x0, y0, nw, nh))
    return out, cells


def map_to_cell(cells, b, bounds):
    """Model-input box -> (cell index, frame box, cut) or None (detector.rs map_to_cell)."""
    if not (b[2] > b[0] and b[3] > b[1]):
        return None
    cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    for k, (reg, x0, y0, w, h) in enumerate(cells):
        if w > 0 and h > 0 and x0 <= cx < x0 + w and y0 <= cy < y0 + h:
            break
    else:
        return None
    rect = (x0, y0, x0 + w, y0 + h)
    if inside_frac(b, rect) < MIN_INSIDE_CELL:
        return None
    cut = ((reg[0] > bounds[0] + 0.5 and b[0] <= rect[0] + CUT_EDGE) or (reg[1] > bounds[1] + 0.5 and b[1] <= rect[1] + CUT_EDGE)
           or (reg[2] < bounds[2] - 0.5 and b[2] >= rect[2] - CUT_EDGE) or (reg[3] < bounds[3] - 0.5 and b[3] >= rect[3] - CUT_EDGE))
    sx, sy = w / max(reg[2] - reg[0], 1e-6), h / max(reg[3] - reg[1], 1e-6)
    fx = lambda x: reg[0] + (min(max(x, rect[0]), rect[2]) - x0) / sx
    fy = lambda y: reg[1] + (min(max(y, rect[1]), rect[3]) - y0) / sy
    return k, (fx(b[0]), fy(b[1]), fx(b[2]), fy(b[3])), cut


def nms(cands, thr=NMS_IOU, plates=True):
    """cands: (box, conf, ...) -> kept, best first (detector.rs grouped_nms, one group)."""
    keep = []
    for c in sorted(cands, key=lambda c: -c[1]):
        b = c[0]
        if len(keep) >= 300:
            break
        if any(iou(k[0], b) > thr or (plates and inside_frac(b, k[0]) >= PLATE_CONTAINED and area(k[0]) <= PLATE_DUP_AREA * area(b))
               for k in keep):
            continue
        keep.append(c)
    return keep


# ---------------------------------------------------------------- models
class Net:
    """A YOLO checkpoint as the server runs its ONNX export.

    The plate models are exported with the dense (one-to-many) head, anpr_veh7_n with the
    final-box (one-to-one) head: `final=True`. The other head gives different confidences."""

    def __init__(self, path, final=False, device="cuda"):
        import torch
        from ultralytics import YOLO
        y = YOLO(str(path))
        self.torch, self.device, self.names, self.final = torch, device, y.names, final
        self.plate_ids = [k for k, v in y.names.items() if "plate" in v.lower()]
        m = y.model.to(device).eval()
        head = m.model[-1]
        if getattr(head, "one2one_cv2", None) is not None:
            head.end2end = final
        if device != "cpu":
            m.half()
            if hasattr(head, "dfl") and hasattr(head.dfl, "float"):
                head.dfl.float()
            plain = head._inference  # decode boxes in float32: half precision has 0.5 px steps above 512
            up = lambda v: v.float() if torch.is_tensor(v) else [up(t) for t in v] if isinstance(v, (list, tuple)) else v
            head._inference = lambda x: plain({k: up(v) for k, v in x.items()})
        self.m = m

    def __call__(self, inputs, conf, batch=16):
        """Per input an array of (x1, y1, x2, y2, conf, class) with conf >= `conf`."""
        t, out = self.torch, []
        with t.inference_mode():
            for i in range(0, len(inputs), batch):
                x = t.from_numpy(np.stack(inputs[i:i + batch])).to(self.device)[..., [2, 1, 0]].permute(0, 3, 1, 2)
                y = self.m((x.half() if self.device != "cpu" else x.float()) / 255)[0].float()
                if self.final:
                    d = y
                else:
                    s, c = y[:, 4:].max(1)
                    xy, wh = y[:, :2], y[:, 2:4] / 2
                    d = t.cat([xy - wh, xy + wh, s[:, None], c[:, None].float()], 1).permute(0, 2, 1)
                keep = d[..., 4] >= conf
                out += [d[j][keep[j]].cpu().numpy() for j in range(len(d))]
        return out


class Verifier:
    """models/plate_verifier.onnx on the CPU, as verifier.rs feeds it."""

    def __init__(self, path=ROOT / "models/plate_verifier.onnx"):
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = 4
        self.s = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        self.name = self.s.get_inputs()[0].name
        self.dynamic = not isinstance(self.s.get_inputs()[0].shape[0], int)
        self.threshold = json.loads(Path(path).with_suffix(".json").read_text(encoding="utf-8"))["threshold"]

    def __call__(self, im, boxes):
        if not boxes:
            return []
        H, W = im.shape[:2]
        x = np.stack([resize_region(im, expand(b, 0.12, 0.18, W, H), 144, 48)[..., ::-1] for b in boxes])
        x = x.transpose(0, 3, 1, 2).astype(np.float32) / 255
        parts = [x] if self.dynamic else [x[i:i + 1] for i in range(len(x))]
        return [float(v) for p in parts for v in self.s.run(None, {self.name: p})[0].reshape(-1)]


# ---------------------------------------------------------------- the two-stage search (pipeline.rs)
class Frame:
    """One image on its way through the search."""

    def __init__(self, path):
        self.path = str(path)
        self.im = imread(path)
        self.H, self.W = self.im.shape[:2]
        self.lb, self.s = letterbox(self.im)

    def set_vehicles(self, raw, conf=VEHICLE_CONF):
        c = []
        for x1, y1, x2, y2, s, k in raw:
            b = clamp((x1 / self.s, y1 / self.s, x2 / self.s, y2 / self.s), self.W, self.H)
            if s >= conf and b[2] - b[0] >= 1 and b[3] - b[1] >= 1:
                c.append((b, float(s), int(k)))
        self.vehicles = sorted(nms(c, plates=False), key=lambda v: -area(v[0]))
        self.make_inputs()

    def make_inputs(self):
        self.regions = []
        for v in self.vehicles:
            b = v[0]
            if len(self.regions) >= MAX_CROPS:
                break
            if min(b[2] - b[0], b[3] - b[1]) < MIN_VEHICLE_PX:
                continue
            self.regions.append(expand(b, MARGIN, MARGIN, self.W, self.H))
        self.runs, self.big = plan_regions(self.regions, min(SIZE / self.W, SIZE / self.H))
        if len(self.big) == 1:
            self.runs.append([self.big[0]])
            self.big = []
        self.inputs, self.cells = [], []
        for run in self.runs:
            x, cells = compose(self.im, [self.regions[i] for i in run])
            self.inputs.append(x)
            self.cells.append(cells)
        if self.big:
            self.inputs.append(self.lb)

    def plates(self, raw, conf, ids=(0,)):
        """Raw boxes per input -> plates (box, conf) at one confidence threshold."""
        bounds, cands = (0.0, 0.0, self.W, self.H), []
        for run, cells, det in zip(self.runs, self.cells, raw):
            for d in det:
                if d[4] < conf or int(d[5]) not in ids:
                    continue
                m = map_to_cell(cells, [float(v) for v in d[:4]], bounds)
                if m and m[1][2] - m[1][0] >= 1 and m[1][3] - m[1][1] >= 1:
                    cands.append((m[1], float(d[4]), run[m[0]], m[2]))
        # one group per call like the server: overlapping crops may see the same plate twice
        whole = [(c[2], c[0]) for c in cands if not c[3]]
        cands = [c for c in cands if not c[3] or not any(j != c[2] and (inside_frac(c[0], w) >= 0.6 or iou(c[0], w) >= 0.3) for j, w in whole)]
        found = nms(cands)
        if self.big:
            full = []
            for d in raw[len(self.runs)]:
                if d[4] >= conf and int(d[5]) in ids:
                    b = clamp([float(v) / self.s for v in d[:4]], self.W, self.H)
                    if b[2] - b[0] >= 1 and b[3] - b[1] >= 1:
                        full.append((b, float(d[4]), -1, False))
            found += [c for c in nms(full) if any(center_inside(c[0], v[0], max(MARGIN, 0.15)) for v in self.vehicles)]
        return [(c[0], c[1]) for c in nms(found)]


def search(paths, vehicle_net, plate_nets, conf=PLATE_CONF, chunk=48, workers=10):
    """Yield (frame, {name: raw boxes per input}) for every image, in order."""
    load = lambda ps: [f for f in ex.map(Frame, ps)]
    with ThreadPoolExecutor(workers) as ex, ThreadPoolExecutor(1) as ahead:
        parts = [paths[i:i + chunk] for i in range(0, len(paths), chunk)]
        nxt = ahead.submit(load, parts[0]) if parts else None
        for i in range(len(parts)):
            frames = nxt.result()
            nxt = ahead.submit(load, parts[i + 1]) if i + 1 < len(parts) else None
            det = vehicle_net([f.lb for f in frames], VEHICLE_CONF)
            list(ex.map(lambda fd: fd[0].set_vehicles(fd[1]), zip(frames, det)))
            flat = [x for f in frames for x in f.inputs]
            res = {n: (net(flat, conf) if flat else []) for n, net in plate_nets.items()}
            k = 0
            for f in frames:
                e = k + len(f.inputs)
                yield f, {n: r[k:e] for n, r in res.items()}
                k = e


def label_file(img):
    p = Path(img)
    return p.parent.parent.parent / "labels" / p.parent.name / (p.stem + ".txt") if p.parent.parent.name == "images" else p.parent.parent / "labels" / (p.stem + ".txt")


def read_labels(path, W, H):
    """[(class, (x1, y1, x2, y2) in pixels)]"""
    out = []
    p = Path(path)
    for l in p.read_text().splitlines() if p.exists() else []:
        t = l.split()
        if len(t) >= 5:
            cx, cy, w, h = (float(v) for v in t[1:5])
            out.append((int(float(t[0])), ((cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H)))
    return out


# ---------------------------------------------------------------- command line
def current_path(p):
    """Saved lists from before the clean-up of 2026-12-23 name the old folders."""
    p = str(p).replace("\\", "/")
    for old, new in (("dataset_det8/", "datasets/det8/"), ("datasets_ext/uvh26/", "datasets/uvh26/"), ("dataset_typed/", "datasets/typed/")):
        p = p.replace(old, new)
    return p if Path(p).is_absolute() else str(ROOT / p)


def check(a):
    """Do vehicles and plates agree with the saved output of the real program?"""
    want = [json.loads(l) for l in open(a.server, encoding="utf-8")]
    box = lambda d: (d["x1"], d["y1"], d["x2"], d["y2"])
    veh, net = Net(a.vehicle, final=True), Net(a.plate)
    n = {"vehicles": [0, 0, 0], "plates": [0, 0, 0]}
    dconf = {"vehicles": [], "plates": []}
    t0 = time.time()
    per = {}
    for w, (f, raw) in zip(want, search([current_path(w["image"]) for w in want], veh, {"m": net}, PLATE_CONF)):
        got = {"vehicles": [(v[0], v[1]) for v in f.vehicles], "plates": [p for p in f.plates(raw["m"], PLATE_CONF, net.plate_ids) if geometry_ok(p[0])]}  # the server reports only these
        exp = {"vehicles": [(box(v["bbox"]), v["conf"]) for v in w["vehicles"]], "plates": [(box(p["plate_bbox"]), p["plate_conf"]) for p in w["plates"]]}
        for k in n:
            left = list(got[k])
            for b, c in exp[k]:
                j = max(range(len(left)), key=lambda j: iou(left[j][0], b), default=None)
                if j is not None and iou(left[j][0], b) >= 0.8:
                    dconf[k].append(abs(left.pop(j)[1] - c))
                    n[k][0] += 1
                else:
                    n[k][1] += 1
                    per.setdefault((w["set"], k), [0, 0])[0] += 1
            n[k][2] += len(left)
            if left:
                per.setdefault((w["set"], k), [0, 0])[1] += len(left)
    for k, (same, miss, extra) in n.items():
        d = np.array(dconf[k])
        print(f"{k}: {same} the same, {miss} only in the server, {extra} only here; confidence differs by {np.median(d):.4f} (median), {np.percentile(d, 99):.3f} (99 %)")
    print("differences per set (only server, only here):", {f"{s}/{k}": v for (s, k), v in per.items()})
    print(f"{len(want)} images in {time.time() - t0:.0f} s")


def score(a):
    """Share of labelled plates found, through the same gates as the server (size, shape, verifier)."""
    veh, nets, ver = Net(a.vehicle, final=True), {}, Verifier()
    for spec in a.plate:
        name, p = spec.split("=", 1)
        nets[name] = Net(p)
    out = {}
    for spec in a.set:
        sname, lst = spec.split("=", 1)
        paths = [current_path(l.strip()) for l in open(lst, encoding="utf-8") if l.strip()]
        r = {n: dict(gt=0, boxed=0, found=0, images=0, raw=0, kept=0) for n in nets}
        for f, raw in search(paths, veh, nets, a.conf):
            gt = [b for c, b in read_labels(label_file(f.path), f.W, f.H) if c == 0]
            for n, net in nets.items():
                q = r[n]
                p = f.plates(raw[n], a.conf, net.plate_ids)
                ok = [geometry_ok(b) for b, _ in p]
                v = ver(f.im, [b for (b, _), o in zip(p, ok) if o])
                kept = [b for b, s in zip([b for (b, _), o in zip(p, ok) if o], v) if s >= ver.threshold]
                q["images"] += 1
                q["raw"] += len(p)
                q["kept"] += len(kept)
                q["gt"] += len(gt)
                q["boxed"] += sum(any(iou(g, b) >= 0.4 for b, _ in p) for g in gt)
                q["found"] += sum(any(iou(g, b) >= 0.4 for b in kept) for g in gt)
        for n, q in r.items():
            if q["gt"]:
                q["boxed_pct"], q["found_pct"] = round(100 * q["boxed"] / q["gt"], 1), round(100 * q["found"] / q["gt"], 1)
        out[sname] = r
        print(sname, json.dumps(r), flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("--server", required=True)
    c.add_argument("--plate", default=str(ROOT / "runs/detect/plate-crops-s/weights/best_server.pt"))
    s = sub.add_parser("score")
    s.add_argument("--plate", action="append", required=True, help="name=checkpoint.pt (repeat to compare)")
    s.add_argument("--set", action="append", required=True, help="name=list.txt (repeat)")
    s.add_argument("--conf", type=float, default=PLATE_CONF)
    s.add_argument("--out")
    for p in (c, s):
        p.add_argument("--vehicle", default=str(ROOT / "runs/detect/veh7-n/weights/best.pt"))
    a = ap.parse_args()
    (check if a.cmd == "check" else score)(a)


if __name__ == "__main__":
    sys.exit(main())
