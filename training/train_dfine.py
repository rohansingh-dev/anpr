"""Train, measure and export D-FINE detectors (Apache-2.0). Nothing here uses Ultralytics (AGPL-3.0).

  python training/train_dfine.py train --size s --data datasets/plate_crops --names plate,vehicle --name dfine-plate-s
  python training/train_dfine.py train ... --resume                       (continue a run that was stopped)
  python training/train_dfine.py eval --data datasets/plate_crops --names plate,vehicle --onnx models/plate_yolo11s.onnx
  python training/train_dfine.py export --run dfine-plate-s --limit 0.5   (writes runs/dfine/<name>/model.onnx)

Setup: clone https://github.com/Peterande/D-FINE (commit c09540b) into training/third_party/D-FINE, put
dfine_{n,s}_coco.pth of its release "dfinev1.0" into training/third_party/weights, and
pip install faster-coco-eval PyYAML scipy calflops transformers loguru tensorboard. Use only the COCO weights:
the Objects365 ones may not be cleared for commercial use (see the README of D-FINE).

--data is a folder with images/{train,val} and labels/{train,val} (one line per box: class cx cy w h, 0..1).
--main is the class that chooses the best round. It never writes to models/.

The export has one input (1x3xHxW, RGB 0..1) and one output [1, 300, 6]: x1, y1, x2, y2 in input pixels, score,
class. The server reads that format already. --limit is the score that becomes the server's threshold (--server-limit),
chosen on dev pictures, so that no config file changes with the model.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # inherited by the loader processes; saves memory in each

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent.parent
DFINE = ROOT / "training/third_party/D-FINE"
WEIGHTS = ROOT / "training/third_party/weights"
RUNS = ROOT / "runs/dfine"
PAD = 114
# class of ours -> COCO class whose weights it starts from (others start fresh)
START = {"vehicle": 2, "car": 2, "auto_rickshaw": 2, "tempo": 7, "truck": 7, "bus": 5, "motorcycle": 3, "bicycle": 1, "person": 0}


# ---------------------------------------------------------------- data
def imread(p):
    d = np.fromfile(str(p), np.uint8)
    return cv2.imdecode(d, cv2.IMREAD_COLOR) if d.size else None


def letterbox(im, size):
    """Top-left, grey padding, plain bilinear: what the server does (imageops.rs)."""
    h, w = im.shape[:2]
    if (h, w) == (size, size):
        return im, 1.0
    s = min(size / w, size / h)
    nw, nh = max(1, min(size, round(w * s))), max(1, min(size, round(h * s)))
    out = np.full((size, size, 3), PAD, np.uint8)
    out[:nh, :nw] = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return out, s


class Boxes(Dataset):
    def __init__(self, data, split, size, augment, scale=0.15, flip=0.0, night=0.0):
        d = Path(data) / "images" / split
        self.files = sorted(p for p in d.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
        self.labels = Path(data) / "labels" / split
        self.size, self.augment, self.scale, self.flip, self.night = size, augment, scale, flip, night

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        p, n = self.files[i], self.size
        im = imread(p)
        H, W = im.shape[:2]
        f = self.labels / (p.stem + ".txt")
        rows = [r.split()[:5] for r in f.read_text().splitlines() if len(r.split()) >= 5] if f.exists() else []
        a = np.array(rows, np.float32).reshape(-1, 5)
        im, s = letterbox(im, n)
        c = a[:, 0].astype(np.int64)
        xy, wh = a[:, 1:3] * (W * s, H * s), a[:, 3:5] * (W * s, H * s)
        b = np.concatenate([xy - wh / 2, xy + wh / 2], 1)
        if self.augment:
            im, b, c = self.change(im, b, c)
        b = b.clip(0, n)
        ok = ((b[:, 2:] - b[:, :2]) > 1).all(1)
        b, c = b[ok], c[ok]
        out = np.concatenate([(b[:, :2] + b[:, 2:]) / 2, b[:, 2:] - b[:, :2]], 1) / n
        x = torch.from_numpy(im[..., ::-1].transpose(2, 0, 1).copy())
        return x, {"labels": torch.from_numpy(c), "boxes": torch.from_numpy(out.astype(np.float32)), "image_id": torch.tensor(i)}

    def change(self, im, b, c):
        n = self.size
        k, tx, ty = 1 + random.uniform(-self.scale, self.scale), *(random.uniform(-0.05, 0.05) * n for _ in "xy")
        o = (1 - k) * n / 2
        im = cv2.warpAffine(im, np.float32([[k, 0, o + tx], [0, k, o + ty]]), (n, n), flags=cv2.INTER_LINEAR, borderValue=(PAD,) * 3)
        full = b * k + np.float32([o + tx, o + ty] * 2)
        b = full.clip(0, n)
        area = lambda q: (q[:, 2] - q[:, 0]).clip(0) * (q[:, 3] - q[:, 1]).clip(0)
        keep = area(b) > 0.3 * area(full)  # mostly outside: no box
        b, c = b[keep], c[keep]
        if random.random() < self.flip:
            im, b = im[:, ::-1], np.stack([n - b[:, 2], b[:, 1], n - b[:, 0], b[:, 3]], 1)
        if random.random() < self.night:
            return infrared(im), b, c
        g = np.random.uniform(-1, 1, 3) * (0.015, 0.5, 0.35) + 1
        h = cv2.cvtColor(im, cv2.COLOR_BGR2HSV).astype(np.float32) * np.float32([g[0], g[1], g[2]])
        h[..., 0] %= 180
        return cv2.cvtColor(h.clip(0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR), b, c


def infrared(im):
    """A colour picture as a night camera shows it: grey, flat or dark, soft, with noise."""
    w = np.random.dirichlet((2, 2, 2)).astype(np.float32)
    g = (im.astype(np.float32) @ w) / 255
    g = g ** random.uniform(0.7, 2.2)
    lo = random.uniform(0.0, 0.35)
    g = lo + g * random.uniform(0.35, 1.0 - lo)
    if random.random() < 0.5:
        g = cv2.GaussianBlur(g, (0, 0), random.uniform(0.4, 1.2))
    g += np.random.normal(0, random.uniform(0, 0.02), g.shape).astype(np.float32)
    return cv2.cvtColor((g.clip(0, 1) * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


def collate(rows):
    return torch.stack([r[0] for r in rows]), [r[1] for r in rows]


class Batches:
    """Training batches of one round, loaded by threads: a loader process costs 1.3 GB on Windows, a thread nothing.
    The order depends only on the round, so that a stopped round goes on where it was (`start` = steps already done)."""

    def __init__(self, data, batch, threads):
        self.data, self.batch, self.threads = data, batch, max(1, threads)

    def __len__(self):
        return len(self.data) // self.batch

    def round(self, epoch, start, stop):
        from collections import deque
        from concurrent.futures import ThreadPoolExecutor
        order = np.random.RandomState(1000 + epoch).permutation(len(self.data))
        with ThreadPoolExecutor(self.threads) as ex:
            ask = lambda k: [ex.submit(self.data.__getitem__, int(i)) for i in order[k * self.batch:(k + 1) * self.batch]]
            ahead, k = deque(), start
            for i in range(start, stop):
                while k < stop and len(ahead) < 4:
                    ahead.append(ask(k))
                    k += 1
                yield i, collate([f.result() for f in ahead.popleft()])


# ---------------------------------------------------------------- the network
def build(size, classes, pixels):
    """(model, criterion) of D-FINE for our classes, without weights."""
    sys.path.insert(0, str(DFINE))
    from src.core import YAMLConfig
    cfg = YAMLConfig(str(DFINE / f"configs/dfine/custom/dfine_hgnetv2_{size}_custom.yml"), num_classes=classes, eval_spatial_size=[pixels, pixels])
    cfg.yaml_cfg["HGNetv2"]["pretrained"] = False
    return cfg.model, cfg.criterion


def start_weights(model, size, names):
    """COCO weights; the class layers take over the rows of similar COCO classes."""
    src = torch.load(WEIGHTS / f"dfine_{size}_coco.pth", map_location="cpu", weights_only=True)["model"]
    own, fresh = model.state_dict(), []
    for k, v in own.items():
        if k in src and src[k].shape == v.shape:
            own[k] = src[k]
        elif k in src and "score_head" in k or "denoising_class_embed" in k:
            for i, n in enumerate(names):
                if n in START:
                    v[i] = src[k][START[n]]
        else:
            fresh.append(k)
    model.load_state_dict(own)
    print("started from COCO weights; not in them:", [k for k in fresh if "anchors" not in k and "valid_mask" not in k] or "nothing", flush=True)


def decode(out, pixels, top=300):
    """Network output -> [B, top, 6]: x1, y1, x2, y2 (input pixels), score, class."""
    logits, box = out["pred_logits"], out["pred_boxes"]
    nc = logits.shape[-1]
    s, i = torch.topk(logits.sigmoid().flatten(1), top, dim=-1)
    q = torch.div(i, nc, rounding_mode="floor")
    box = box.gather(1, q.unsqueeze(-1).expand(-1, -1, 4))
    xy, wh = box[..., :2], box[..., 2:] / 2
    return torch.cat([(xy - wh) * pixels, (xy + wh) * pixels, s.unsqueeze(-1), (i - q * nc).to(box.dtype).unsqueeze(-1)], -1)


# ---------------------------------------------------------------- measuring
def average_precision(results, truth, names):
    """COCO AP per class: {name: (AP50, AP50-95)}."""
    from faster_coco_eval import COCO, COCOeval_faster
    gt = {"images": [{"id": i, "width": 1, "height": 1} for i in range(len(truth))], "categories": [{"id": i, "name": n} for i, n in enumerate(names)], "annotations": []}
    dt = []
    for i, (boxes, classes) in enumerate(truth):
        for b, c in zip(boxes, classes):
            w, h = float(b[2] - b[0]), float(b[3] - b[1])
            gt["annotations"].append(dict(id=len(gt["annotations"]) + 1, image_id=i, category_id=int(c), bbox=[float(b[0]), float(b[1]), w, h], area=w * h, iscrowd=0))
    for i, d in enumerate(results):
        for r in d.tolist():
            dt.append(dict(image_id=i, category_id=int(r[5]), bbox=[r[0], r[1], r[2] - r[0], r[3] - r[1]], score=r[4]))
    if not dt:
        return {n: (0.0, 0.0) for n in names}
    g = COCO(gt)
    e = COCOeval_faster(g, g.loadRes(dt), "bbox", print_function=lambda *_: None)
    e.evaluate()
    e.accumulate()
    p = e.eval["precision"][:, :, :, 0, -1]  # iou, recall, class
    mean = lambda v: float(v[v > -1].mean()) if (v > -1).any() else float("nan")
    return {n: (round(mean(p[0, :, i]), 4), round(mean(p[:, :, i]), 4)) for i, n in enumerate(names)}


def rest():
    """Leaves the graphics card to a live server on the same computer: waits this many
    milliseconds after every step. The number is in runs/dfine/rest_ms and may be changed
    while training runs; no file = no wait."""
    try:
        ms = min(5000, int(Path("runs/dfine/rest_ms").read_text().strip()))
    except (OSError, ValueError):
        return
    if ms > 0:
        torch.cuda.synchronize()
        time.sleep(ms / 1000)


def truths(targets, pixels):
    out = []
    for t in targets:
        b = t["boxes"].numpy() * pixels
        out.append((np.concatenate([b[:, :2] - b[:, 2:] / 2, b[:, :2] + b[:, 2:] / 2], 1), t["labels"].numpy()))
    return out


@torch.no_grad()
def validate(model, loader, pixels, names):
    model.eval()
    res, tru = [], []
    for x, t in loader:
        with torch.autocast("cuda"):
            o = model(x.cuda().float() / 255)
        res += list(decode({k: o[k].float() for k in ("pred_logits", "pred_boxes")}, pixels).cpu())
        tru += truths(t, pixels)
    return average_precision(res, tru, names)


def nms(d, iou=0.45):
    """Per class, as the server removes overlaps, for models without that step inside."""
    from torchvision.ops import batched_nms
    d = torch.as_tensor(d)
    return d[batched_nms(d[:, :4].float(), d[:, 4].float(), d[:, 5].long(), iou)[:300]]


def operating_points(results, truth, cls, limits, iou=0.4):
    """Per score limit: share of the boxes of one class found (at `iou`, as in the exam), and boxes that hit nothing."""
    from torchvision.ops import box_iou
    rows = []
    for lim in limits:
        found = false = total = 0
        for d, (b, c) in zip(results, truth):
            g, d = torch.as_tensor(b[c == cls]).float(), torch.as_tensor(d)
            d = d[(d[:, 5] == cls) & (d[:, 4] >= lim)][:, :4].float()
            total += len(g)
            if len(d) and len(g):
                m = box_iou(g, d) >= iou
                found += int(m.any(1).sum())
                false += int((~m.any(0)).sum())
            else:
                false += len(d)
        rows.append((lim, round(100 * found / max(total, 1), 1), false))
    return rows


def evaluate(a):
    """The same measure for any ONNX file the server can run, old or new."""
    import onnxruntime as ort
    names, res = a.names.split(","), {}
    for path in a.onnx:
        so = ort.SessionOptions()
        so.intra_op_num_threads = a.threads
        s = ort.InferenceSession(str(ROOT / path), so, providers=["CPUExecutionProvider"])
        n = s.get_inputs()[0].shape[2]
        data = Boxes(ROOT / a.data, a.split, n, False)
        idx = range(0, len(data), a.step)
        out, tru, spent = [], [], 0.0
        for i in idx:
            x, t = data[i]
            t0 = time.perf_counter()
            y = s.run(None, {s.get_inputs()[0].name: x[None].numpy().astype(np.float32) / 255})[0][0]
            spent += time.perf_counter() - t0
            if y.shape[-1] != 6:  # raw head: 4 + classes, N
                c = y[4:].argmax(0)
                sc = y[4:].max(0)
                k = sc > 0.001
                xy, wh = y[:2].T[k], y[2:4].T[k] / 2
                y = np.concatenate([xy - wh, xy + wh, sc[k, None], c[k, None].astype(np.float32)], 1)
            out.append(nms(y) if a.nms else torch.as_tensor(y))
            tru += truths([t], n)
        res[path] = dict(ap=average_precision(out, tru, names), images=len(out), ms=round(1000 * spent / len(out), 1))
        print(path, json.dumps(res[path]), flush=True)
        if a.points:
            print(path, a.points, "(limit, found %, false boxes):", operating_points(out, tru, names.index(a.points), [round(0.05 * k, 2) for k in range(3, 15)]), flush=True)
    return res


# ---------------------------------------------------------------- training
def groups(model, lr, backbone):
    """No weight decay on norms and biases; a slower backbone."""
    g = {}
    for n, p in model.named_parameters():
        if p.requires_grad:
            key = (lr * backbone if "backbone" in n else lr, 0.0 if p.ndim <= 1 else 1e-4)
            g.setdefault(key, []).append(p)
    return [dict(params=p, lr=k[0], base=k[0], weight_decay=k[1]) for k, p in g.items()]


def load_grown(model, state, old, names):
    """Weights of a run with the classes `old`; classes added at the end of `names` start from the truck's (else the first)."""
    if names[:len(old)] != old:
        raise SystemExit(f"--init has other classes: {old}")
    n, m, src = len(old), len(names), old.index("truck") if "truck" in old else 0
    own = model.state_dict()
    for k, v in state.items():
        if v.shape != own[k].shape:  # score heads have a row per class, the denoising embedding one more at the end
            assert v.shape[0] - n == own[k].shape[0] - m and v.shape[1:] == own[k].shape[1:], k
            state[k] = torch.cat([v[:n], v[src:src + 1].repeat(m - n, *[1] * (v.ndim - 1)), v[n:]])
    model.load_state_dict(state)


def train(a):
    names, out = a.names.split(","), RUNS / a.name
    out.mkdir(parents=True, exist_ok=True)
    if (out / "last.pt").exists() and not a.resume:
        raise SystemExit(f"{out} has a run already: use --resume or another --name")
    random.seed(0), np.random.seed(0), torch.manual_seed(0)
    torch.backends.cudnn.benchmark = True
    model, criterion = build(a.size, len(names), a.pixels)
    if a.init:
        c = torch.load(RUNS / a.init / "best.pt", map_location="cpu", weights_only=True)
        load_grown(model, c["ema"] if "ema" in c else c["model"], c["info"]["names"], names)
        del c
    else:
        start_weights(model, a.size, names)
    model, criterion = model.cuda(), criterion.cuda()
    from src.optim.ema import ModelEMA
    ema = ModelEMA(model, decay=0.9998, warmups=1000)
    opt = torch.optim.AdamW(groups(model, a.lr, a.backbone_lr), betas=(0.9, 0.999))
    scaler = torch.amp.GradScaler("cuda")
    cv2.setNumThreads(1)
    tr = Batches(Boxes(ROOT / a.data, "train", a.pixels, True, a.scale, a.flip, a.night), a.batch, a.workers)
    va = DataLoader(Boxes(ROOT / a.data, "val", a.pixels, False), batch_size=a.batch, collate_fn=collate)
    done, first, best, steps = 0, 0, -1.0, len(tr) if not a.max_steps else min(a.max_steps, len(tr))
    if a.resume:
        c = torch.load(out / "last.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(c["model"]), ema.module.load_state_dict(c["ema"]), opt.load_state_dict(c["opt"]), scaler.load_state_dict(c["scaler"])
        ema.updates, first, best = c["updates"], c["epoch"] + 1, c["best"]
        done = c.get("step", 0)  # stopped inside a round
        print(f"goes on at round {first + 1}, step {done}", flush=True)
        del c
    total, warm = steps * a.epochs, min(500, steps // 2)
    info = dict(size=a.size, names=names, pixels=a.pixels, main=a.main)

    def save(epoch, step=0):
        """epoch: the last finished round; step: steps done in the next one."""
        torch.save(dict(model=model.state_dict(), ema=ema.module.state_dict(), opt=opt.state_dict(), scaler=scaler.state_dict(), updates=ema.updates,
                        epoch=epoch, step=step, best=best, info=info), out / "last.tmp")
        os.replace(out / "last.tmp", out / "last.pt")

    log = open(out / "log.jsonl", "a", encoding="utf-8")
    for epoch in range(first, a.epochs):
        model.train(), criterion.train()
        t0, seen, bad = time.time(), 0.0, 0
        start, done = done, 0
        for i, (x, t) in tr.round(epoch, start, steps):
            if i > start and i % 100 == 0:
                save(epoch - 1, i)
            g = epoch * steps + i
            f = min(1.0, (g + 1) / warm) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * g / total)))
            for q in opt.param_groups:
                q["lr"] = q["base"] * f
            x = x.cuda(non_blocking=True).float() / 255
            t = [{k: v.cuda(non_blocking=True) for k, v in r.items()} for r in t]
            with torch.autocast("cuda", cache_enabled=True):
                o = model(x, targets=t)
            with torch.autocast("cuda", enabled=False):
                loss = sum(criterion(o, t, epoch=epoch, step=i, global_step=g, epoch_step=steps).values())
            if not torch.isfinite(loss):
                bad += 1
                opt.zero_grad(set_to_none=True)
                if bad > 20:
                    raise SystemExit("the loss is not a number any more: stopped")
                continue
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            ema.update(model)
            rest()
            seen += float(loss.detach()) if i % 20 == 0 else 0.0
            if i % (200 if steps > 1000 else 50) == 0:
                print(f"round {epoch + 1}/{a.epochs} step {i}/{steps} loss {float(loss.detach()):.2f} {(time.time() - t0) / (i - start + 1):.3f} s/step "
                      f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
        ap = validate(ema.module, va, a.pixels, names)
        score = ap[a.main][1] if a.main else float(np.nanmean([v[1] for v in ap.values()]))
        row = dict(epoch=epoch + 1, loss=round(seen / math.ceil((steps - start) / 20), 3), skipped=bad, ap=ap, score=round(score, 4), minutes=round((time.time() - t0) / 60, 1))
        print(json.dumps(row), flush=True)
        log.write(json.dumps(row) + "\n"), log.flush()
        if score > best:
            best = score
            torch.save(dict(ema=ema.module.state_dict(), info=info, row=row), out / "best.pt")
        save(epoch)


# ---------------------------------------------------------------- export
def export(a):
    import onnx
    if a.coco:  # the unchanged COCO model, for the person filter
        from ast import literal_eval
        names = literal_eval(a.coco_names) if a.coco_names else COCO80
        info = dict(size=a.size, names=names, pixels=a.pixels)
        state = torch.load(WEIGHTS / f"dfine_{a.size}_coco.pth", map_location="cpu", weights_only=True)["model"]
        out = RUNS / f"dfine-coco-{a.size}"
        out.mkdir(parents=True, exist_ok=True)
    else:
        out = RUNS / a.run
        c = torch.load(out / "best.pt", map_location="cpu", weights_only=True)
        info, state = c["info"], c["ema"]
    px = a.pixels or info["pixels"]
    model, _ = build(info["size"], len(info["names"]), px)
    miss = model.load_state_dict({k: v for k, v in state.items() if "anchors" not in k and "valid_mask" not in k}, strict=False)
    if [k for k in miss.missing_keys if "anchors" not in k and "valid_mask" not in k] or miss.unexpected_keys:
        raise SystemExit(f"weights do not fit: {miss}")
    # DirectML gives wrong numbers for a matrix times a 1-D vector, which is how D-FINE writes this sum: same sum, 2-D
    from src.zoo.dfine import dfine_decoder

    def integral(self, x, project):
        shape = x.shape
        x = torch.softmax(x.reshape(-1, self.reg_max + 1), dim=1) @ project.reshape(-1, 1).to(x.device)
        return x.reshape(list(shape[:-1]) + [-1])

    dfine_decoder.Integral.forward = integral
    logit = lambda p: math.log(p / (1 - p))
    shift = torch.zeros(len(info["names"]))
    for i, n in enumerate(info["names"]):
        if not a.only or n in a.only.split(","):
            shift[i] = logit(a.server_limit) - logit(a.limit or a.server_limit)

    # what the exported model answers: --merge tractor=other gives one class with the better score of the two, --drop leaves out
    into = dict(p.split("=") for p in a.merge.split(",") if p)
    names = [n for n in info["names"] if n not in into and n not in a.drop.split(",")]
    cols = [[i for i, n in enumerate(info["names"]) if into.get(n, n) == k] for k in names]

    class Served(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.m = model.eval().deploy()
            self.register_buffer("shift", shift)

        def forward(self, x):
            o = self.m(x)
            s = o["pred_logits"] + self.shift
            if len(names) != s.shape[-1] or into:
                s = torch.cat([s[..., c].amax(-1, keepdim=True) if len(c) > 1 else s[..., c[0]:c[0] + 1] for c in cols], -1)
            return decode({"pred_logits": s, "pred_boxes": o["pred_boxes"]}, px)

    path = out / (a.out or "model.onnx")
    net, x = Served().eval(), torch.rand(1, 3, px, px)
    with torch.no_grad():
        want = net(x).numpy()
        torch.onnx.export(net, (x,), str(path), input_names=["images"], output_names=["detections"], opset_version=17, do_constant_folding=True, dynamo=False)
    m = onnx.load(str(path))
    try:
        import onnxslim
        m = onnxslim.slim(m)
    except ImportError:
        pass
    for k, v in dict(names=str(dict(enumerate(names))), end2end="True", imgsz=f"[{px}, {px}]", license="D-FINE code and start weights: Apache-2.0", architecture=f"D-FINE-{info['size'].upper()}").items():
        p = m.metadata_props.add()
        p.key, p.value = k, v
    onnx.checker.check_model(m)
    onnx.save(m, str(path))
    import onnxruntime as ort
    got = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]).run(None, {"images": x.numpy()})[0]
    print("exported", path, got.shape, f"{path.stat().st_size / 1e6:.1f} MB; largest difference to PyTorch in the scores {np.abs(got[..., 4] - want[..., 4]).max():.5f}")


COCO80 = ("person bicycle car motorcycle airplane bus train truck boat,traffic light,fire hydrant,stop sign,parking meter,bench bird cat dog horse sheep cow elephant bear zebra "
          "giraffe backpack umbrella handbag tie suitcase frisbee skis snowboard,sports ball,kite,baseball bat,baseball glove,skateboard surfboard,tennis racket,bottle,wine glass,"
          "cup fork knife spoon bowl banana apple sandwich orange broccoli carrot,hot dog,pizza donut cake chair couch,potted plant,bed,dining table,toilet tv laptop mouse remote "
          "keyboard,cell phone,microwave oven toaster sink refrigerator book clock vase scissors,teddy bear,hair drier,toothbrush")
TWO = {"traffic light", "fire hydrant", "stop sign", "parking meter", "sports ball", "baseball bat", "baseball glove", "tennis racket", "wine glass", "hot dog", "potted plant",
       "dining table", "cell phone", "teddy bear", "hair drier"}
COCO80 = [n for part in COCO80.split(",") for n in ([part] if part in TWO else part.split())]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t, e, x = (sub.add_parser(n) for n in ("train", "eval", "export"))
    for p in (t, e):
        p.add_argument("--data", required=True)
        p.add_argument("--names", required=True, help="class names in label order, with commas")
    t.add_argument("--name", required=True)
    t.add_argument("--size", choices=("n", "s"), default="s")
    t.add_argument("--main", default="", help="class that chooses the best round (empty: mean of all)")
    t.add_argument("--pixels", type=int, default=640)
    t.add_argument("--epochs", type=int, default=10)
    t.add_argument("--batch", type=int, default=8)
    t.add_argument("--lr", type=float, default=1e-4)
    t.add_argument("--backbone-lr", type=float, default=0.5, help="share of --lr for the backbone")
    t.add_argument("--scale", type=float, default=0.15)
    t.add_argument("--flip", type=float, default=0.0)
    t.add_argument("--workers", type=int, default=4, help="threads that load pictures")
    t.add_argument("--max-steps", type=int, default=0, help="steps per round, for a quick try")
    t.add_argument("--night", type=float, default=0.0, help="share of the pictures turned into grey night pictures")
    t.add_argument("--resume", action="store_true")
    t.add_argument("--init", default="", help="start from the best round of this run instead of the COCO weights")
    e.add_argument("--onnx", action="append", required=True)
    e.add_argument("--split", default="val")
    e.add_argument("--step", type=int, default=1, help="use every n-th picture")
    e.add_argument("--threads", type=int, default=4)
    e.add_argument("--points", default="", help="class to list score limits for, to choose --limit of the export")
    e.add_argument("--no-nms", dest="nms", action="store_false")
    x.add_argument("--run")
    x.add_argument("--coco", action="store_true", help="export the unchanged COCO model")
    x.add_argument("--coco-names", default="")
    x.add_argument("--size", choices=("n", "s"), default="s")
    x.add_argument("--pixels", type=int, default=0)
    x.add_argument("--limit", type=float, default=0.0)
    x.add_argument("--server-limit", type=float, default=0.35)
    x.add_argument("--merge", default="", help="e.g. tractor=other: tractors are answered as other")
    x.add_argument("--drop", default="", help="classes the exported model does not answer")
    x.add_argument("--only", default="", help="classes that --limit applies to (empty: all)")
    x.add_argument("--out", default="")
    a = ap.parse_args()
    {"train": train, "eval": evaluate, "export": export}[a.cmd](a)


if __name__ == "__main__":
    main()
