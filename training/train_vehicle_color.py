"""Trains the small vehicle colour model (models/vehicle_color.onnx) from a large free model.

  python training/train_vehicle_color.py label --out runs/color     (SigLIP 2 names the colour of vehicle crops)
  python training/build_color.py --own ...                          (crops whose colour was checked by eye)
  python training/train_vehicle_color.py train --out runs/color     (small CNNs learn from both; writes vehicle_color.onnx)

The teacher is google/siglip2-base-patch16-256 (Apache-2.0). Crops come from datasets/veh7 (train part) and, with
--events, from pictures of our own cameras in data/evidence. Crops without colour (infrared) are left out: the server says
"unknown" there by itself. --skip is a JSON list of event ids that are kept for testing; events of the same camera within
ten minutes of one are left out too. For two-wheelers the teacher only sees the lower part, not the rider's clothes.
"""
from __future__ import annotations

import argparse
import json
import random
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent.parent
TYPES = ["car", "motorcycle", "auto rickshaw", "small goods vehicle", "truck", "bus", "bicycle"]
OURS = {"auto_rickshaw": 2, "tempo": 3}
COLORS = {"white": ["white"], "silver": ["silver"], "grey": ["grey"], "black": ["black"], "red": ["red", "maroon"], "blue": ["blue"],
          "green": ["green"], "yellow": ["yellow"], "orange": ["orange"], "brown": ["brown"]}
PX = 96


def imread(p):
    return cv2.imdecode(np.fromfile(str(p), np.uint8), 1)


def coloured(im):
    s = im[::max(1, im.shape[0] // 72), ::max(1, im.shape[1] // 96)].astype(int)
    return ((s.max(2) - s.min(2)) > 20).mean() > 0.003


def jobs(a):
    """(picture, [(type, box as shares of the picture or None)])"""
    rng, out, n = random.Random(1), [], 0
    files = sorted((ROOT / "datasets/veh7/labels/train").glob("*.txt"))
    rng.shuffle(files)
    for f in files:
        rows = [list(map(float, l.split()[:5])) for l in f.read_text().splitlines() if l.strip()]
        rows = [(int(r[0]), r[1:]) for r in rows if min(r[3], r[4]) > 0.04]
        rng.shuffle(rows)
        img = next((p for e in (".jpg", ".png", ".jpeg") if (p := ROOT / "datasets/veh7/images/train" / (f.stem + e)).exists()), None)
        if rows and img:
            out.append((img, rows[:4]))
            n += len(rows[:4])
        if n >= a.crops:
            break
    if a.events:
        db = sqlite3.connect(f"file:{ROOT / 'data/anpr.db'}?mode=ro", uri=True)
        ev = db.execute("select id,camera_id,ts_ms,vehicle_type,vehicle_image from events where vehicle_image is not null").fetchall()
        skip = set(json.loads(Path(a.skip).read_text())) if a.skip else set()
        near = {(e[1], e[2] // 600000 + d) for e in ev if e[0] in skip for d in (-1, 0, 1)}
        ev = [e for e in ev if e[0] not in skip and (e[1], e[2] // 600000) not in near]
        rng.shuffle(ev)
        out += [(ROOT / "data/evidence" / e[4], [(OURS.get(e[3], TYPES.index(e[3]) if e[3] in TYPES else 0), None)]) for e in ev[: a.events]]
    return out


def crops(job):
    im, out = None, []
    try:
        im = imread(job[0])
    except OSError:
        pass
    if im is None:
        return out
    H, W = im.shape[:2]
    for t, b in job[1]:
        c = im
        if b:
            x, y, w, h = b
            c = im[max(0, int((y - h / 2) * H)):int((y + h / 2) * H), max(0, int((x - w / 2) * W)):int((x + w / 2) * W)]
        if min(c.shape[:2]) >= 40 and coloured(c):
            look = c[int(0.45 * c.shape[0]):] if t in (1, 6) else c
            out.append((t, cv2.resize(c, (PX, PX), interpolation=cv2.INTER_AREA)[..., ::-1], cv2.resize(look, (256, 256), interpolation=cv2.INTER_AREA)[..., ::-1]))
    return out


@torch.no_grad()
def label(a):
    from transformers import AutoModel, AutoProcessor
    name = "google/siglip2-base-patch16-256"
    m, pr = AutoModel.from_pretrained(name, dtype=torch.float16).cuda().eval(), AutoProcessor.from_pretrained(name)
    unit = lambda e: nn.functional.normalize(getattr(e, "pooler_output", e).float(), dim=-1)
    text = []
    for v in TYPES:
        for words in COLORS.values():
            t = [s for c in words for s in (f"a photo of a {c} {v}", f"a {c} coloured {v} on the road", f"a cctv picture of a {v} painted {c}")]
            e = unit(m.get_text_features(**pr(text=t, padding="max_length", max_length=64, truncation=True, return_tensors="pt").to("cuda")))
            text.append(nn.functional.normalize(e.mean(0), dim=0))
    text = torch.stack(text).view(len(TYPES), len(COLORS), -1)
    X, Y, T, buf, t0 = [], [], [], [], time.time()

    def flush():
        x = torch.from_numpy(np.stack([b[2] for b in buf])).cuda().permute(0, 3, 1, 2).half() / 127.5 - 1
        e, t = unit(m.get_image_features(pixel_values=x)), torch.tensor([b[0] for b in buf], device="cuda")
        Y.append((100 * (text[t] * e[:, None]).sum(-1)).softmax(-1).cpu().numpy().astype(np.float32))
        X.extend(b[1] for b in buf)
        T.extend(b[0] for b in buf)
        buf.clear()

    todo = jobs(a)
    with ThreadPoolExecutor(8) as ex:
        for i in range(0, len(todo), 256):
            for r in ex.map(crops, todo[i:i + 256]):
                buf.extend(r)
                if len(buf) >= 128:
                    flush()
    if buf:
        flush()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    Y = np.concatenate(Y)
    np.savez(out / "labels.npz", x=np.stack(X), y=Y, t=np.array(T))
    print(len(Y), "crops in", round(time.time() - t0), "s;", dict(zip(COLORS, np.bincount(Y.argmax(1), minlength=len(COLORS)).tolist())))


def net():
    def block(i, o, s):
        return nn.Sequential(nn.Conv2d(i, i, 3, s, 1, groups=i, bias=False), nn.BatchNorm2d(i), nn.Conv2d(i, o, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU())
    return nn.Sequential(nn.Conv2d(3, 32, 3, 2, 1, bias=False), nn.BatchNorm2d(32), nn.ReLU(), block(32, 64, 1), block(64, 128, 2), block(128, 128, 1),
                         block(128, 192, 2), block(192, 192, 1), block(192, 256, 2), block(256, 256, 1), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.2),
                         nn.Linear(256, len(COLORS)))


def small(x, own):
    """Random changes: box a little off, blur, and the look of a hazy, shaded street camera (less on our own pictures, which have it already)."""
    n, F = len(x), nn.functional
    r = lambda lo, hi, *s: torch.empty(n, *s, 1, 1, device=x.device).uniform_(lo, hi)
    some = lambda p: torch.rand(n, 1, 1, 1, device=x.device) < p
    own = own[:, None, None, None]
    x = torch.where(some(0.5), x.flip(3), x)
    th = torch.zeros(n, 2, 3, device=x.device)
    th[:, 0, 0], th[:, 1, 1] = r(0.7, 1.12).flatten(), r(0.7, 1.12).flatten()
    th[:, :, 2] = torch.empty(n, 2, device=x.device).uniform_(-0.14, 0.14)
    x = F.grid_sample(x, F.affine_grid(th, x.shape, align_corners=False), padding_mode="border", align_corners=False)
    x = torch.where(some(0.25), F.interpolate(F.avg_pool2d(x, 3), size=PX, mode="bilinear"), x)
    dark, haze = torch.where(own, r(0.6, 1.15, 1), r(0.4, 1.1, 1)), torch.where(own, r(0, 0.12, 1), r(0, 0.28, 1))
    tint = torch.cat([r(0.88, 1.02, 1), r(0.95, 1.03, 1), r(0.98, 1.12, 1)], 1)
    grey = x.mean(1, keepdim=True)
    x = grey + (x - grey) * torch.where(own, r(0.7, 1.25, 1), r(0.45, 1.15, 1))
    ramp = torch.linspace(0, 1, PX, device=x.device)[None, None, :, None]
    sun = 1 + r(0, 0.7, 1) * (ramp < r(0.15, 0.45, 1)).float() * some(0.35)  # sun on the roof, shade below
    return (x * sun * dark * (1 - haze) + haze * tint * 0.95 * r(0.9, 1.1, 3) + torch.randn_like(x) * 0.015).clamp(0, 1)


SHARE = {0: 0.28, 1: 0.04, 2: 0.50, 3: 0.18}  # Indian photos, web cars, own cameras, labels of the large model


def train(a):
    """Three small networks, averaged. The labels of the large model are only used where it can be trusted: it takes white cars in the shade for grey or black."""
    out = Path(a.out)
    d, o = np.load(ROOT / "datasets/color/checked.npz"), np.load(out / "labels.npz")
    top, sure = o["y"].argmax(1), o["y"].max(1)
    keep = (sure > 0.55) & ~np.isin(top, [1, 2]) & ~((top == 3) & (sure < 0.7))
    y = np.concatenate([np.eye(len(COLORS), dtype=np.float32)[d["y"]], o["y"][keep] ** 2 / (o["y"][keep] ** 2).sum(1, keepdims=True)])
    x = np.concatenate([np.stack([cv2.resize(i, (PX, PX), interpolation=cv2.INTER_AREA) for i in d["x"]]), o["x"][keep]])
    src = torch.from_numpy(np.concatenate([d["s"], np.full(keep.sum(), 3)])).cuda()
    x, y = torch.from_numpy(x).cuda().permute(0, 3, 1, 2), torch.from_numpy(y).cuda()
    top, w = y.argmax(1), torch.zeros(len(x)).cuda()
    for s, share in SHARE.items():
        for c in range(len(COLORS)):
            m = (src == s) & (top == c)
            if m.any():
                w[m] = 1 / m.sum().float().sqrt()  # rare colours more often
        w[src == s] *= share / w[src == s].sum()
    nets = []
    for seed in range(3):
        torch.manual_seed(seed)
        m, steps = net().cuda(), a.epochs * 70
        opt = torch.optim.AdamW(m.parameters(), 2e-3, weight_decay=0.03)
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=steps)
        for _ in range(steps):
            m.train()
            k = torch.multinomial(w, 256)
            loss = nn.functional.cross_entropy(m(small(x[k].float() / 255, src[k] == 2)), y[k], label_smoothing=0.05)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sch.step()
        torch.save(m.state_dict(), out / f"net{seed}.pt")
        nets.append(m.eval())
        print("network", seed + 1, "of 3 done", flush=True)
    write(nets, out)


class Mean(nn.Module):
    def __init__(self, nets):
        super().__init__()
        self.nets = nn.ModuleList(nets)

    def forward(self, x):
        return sum(m(x).softmax(1) for m in self.nets) / len(self.nets)


def write(nets, out):
    import onnx
    path = out / "vehicle_color.onnx"
    torch.onnx.export(Mean(nets).cpu().eval(), (torch.rand(1, 3, PX, PX),), str(path), input_names=["images"], output_names=["colors"], opset_version=17, dynamo=False)
    o = onnx.load(str(path))
    for k, v in dict(names=str(dict(enumerate(COLORS))), license="trained for this project").items():
        e = o.metadata_props.add()
        e.key, e.value = k, v
    onnx.save(o, str(path))
    print("wrote", path, f"{path.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("label", "train"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--crops", type=int, default=24000)
    ap.add_argument("--events", type=int, default=0, help="also use this many pictures of our own cameras")
    ap.add_argument("--skip", default="")
    ap.add_argument("--epochs", type=int, default=30)
    a = ap.parse_args()
    {"label": label, "train": train}[a.cmd](a)
