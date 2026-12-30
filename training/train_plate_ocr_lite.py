"""PlateOCR-lite: the small Indian plate reader of the server and the Raspberry Pi.

Model
  CNN stem (depthwise-separable) -> 2-layer transformer encoder over 6x24 tokens -> 14 learned slot queries, 2
  cross-attention decoder layers -> per slot a softmax over [end] + 0-9 + A-Z. Not autoregressive and free of any order,
  so two-row bike plates need no splitting, and there is no language model that could invent a number on a texture.
  Input  x     [N,3,96,192] float RGB 0..1 (plate box expanded 12 % / 18 %, stretched). The first version had 64 rows; the
               server reads the size from the model. A plate seen from the side needs the height: its letters are small.
  Output probs [N,14,37] (index 0 = end)

Data (ocr_plates.py)
  real plates with checked text, the same plates rewritten with other numbers, drawn plates of every Indian layout, and
  pictures without readable text (label "": the reader has to stay silent there instead of guessing)

Test
  Whole numbers are held out: no picture of a test car, under any split, is in the training data. "right" = share of the
  accepted numbers that are correct; a wrong accepted number is worse than none.

Usage
  python training/train_plate_ocr_lite.py --out DIR [--steps 9000]            # DIR/plate_ocr_lite.onnx + .json + .pt
  python training/train_plate_ocr_lite.py --compare old=models/plate_ocr_lite.onnx new=DIR/plate_ocr_lite.onnx
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "training")]
import ocr_plates as P  # noqa: E402
from anpr.postprocess import format_correct, is_valid_indian_plate  # noqa: E402

H, W, SLOTS, CHARS = P.H, P.W, P.SLOTS, P.CHARS
VOCAB = 1 + len(CHARS)
GATE = 0.5  # the server's min_ocr_conf and min_char_prob


# ---------------------------------------------------------------- model
class DWBlock(nn.Module):
    def __init__(self, i, o, stride=1):
        super().__init__()
        self.dw = nn.Conv2d(i, i, 3, stride, 1, groups=i, bias=False)
        self.bn1 = nn.BatchNorm2d(i)
        self.pw = nn.Conv2d(i, o, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(o)
        self.skip = i == o and stride in (1, (1, 1))

    def forward(self, x):
        y = F.relu(self.bn1(self.dw(x)))
        y = self.bn2(self.pw(y))
        return F.relu(y + x) if self.skip else F.relu(y)


class PlateOCRLite(nn.Module):
    """`width` scales the CNN, `d` is the width of the transformer; (128, 1, 64) is the first version of the reader."""

    def __init__(self, d=128, width=1.0, height=H):
        super().__init__()
        c = [int(v * width) for v in (32, 64, 96, 128, 160)]
        self.stem = nn.Sequential(nn.Conv2d(3, c[0], 3, 2, 1, bias=False), nn.BatchNorm2d(c[0]), nn.ReLU())  # 48x96
        self.body = nn.Sequential(
            DWBlock(c[0], c[1], 2),          # 24x48
            DWBlock(c[1], c[1]), DWBlock(c[1], c[2]),
            DWBlock(c[2], c[3], 2),          # 12x24
            DWBlock(c[3], c[3]), DWBlock(c[3], c[4]),
            DWBlock(c[4], c[4], (2, 1)),     # 6x24
            DWBlock(c[4], c[4]),
        )
        self.proj = nn.Linear(c[4], d)
        self.pos = nn.Parameter(torch.zeros(1, height // 16 * 24, d))
        enc = nn.TransformerEncoderLayer(d, 4, 2 * d, 0.1, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(enc, 2, enable_nested_tensor=False)
        self.queries = nn.Parameter(torch.zeros(1, SLOTS, d))
        dec = nn.TransformerDecoderLayer(d, 4, 2 * d, 0.1, batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(dec, 2)
        self.head = nn.Linear(d, VOCAB)
        nn.init.normal_(self.pos, std=0.02)
        nn.init.normal_(self.queries, std=0.02)

    def forward(self, x):  # [N,3,height,192] RGB 0..1
        x = (x - 0.5) / 0.5
        t = self.body(self.stem(x)).flatten(2).transpose(1, 2)  # [N,144,c]
        t = self.encoder(self.proj(t) + self.pos)
        return self.head(self.decoder(self.queries.expand(x.shape[0], -1, -1), t))  # logits [N,14,37]


class Export(nn.Module):
    """Probabilities. `cut` is the certainty that a character needs: exactly that much comes out as 0.5, the server's fixed
    cut-off, and all others move with it. The text that is read stays the same. Nothing gets above TOP, so that a single
    reading never confirms a plate on a live camera (confirm_single_conf = 0.97)."""
    TOP = .97

    def __init__(self, m, cut=GATE):
        super().__init__()
        half = (GATE - (1 - self.TOP) / VOCAB) / self.TOP
        self.m, self.more = m, math.log(cut / (1 - cut) * (1 - half) / half)

    def forward(self, x):
        z = self.m(x)
        top = z.amax(-1, keepdim=True)
        z = torch.where(z >= top, z, torch.minimum(z + self.more, top - .01))
        return torch.softmax(z, -1) * self.TOP + (1 - self.TOP) / VOCAB


# ---------------------------------------------------------------- reading like the server
def decode(p: np.ndarray):
    """Probabilities of one plate [14,37] -> (text, confidence, weakest character) as in anpr-core/src/ocr.rs"""
    ids, top = p.argmax(-1), np.sort(p, -1)[:, ::-1]
    n = next((i for i, v in enumerate(ids) if v == 0), len(ids))
    if n == 0:
        return "", 0.0, 0.0
    base, margin = float(top[:n, 0].mean()), float((top[:n, 0] - top[:n, 1]).mean())
    text = "".join(CHARS[v - 1] for v in ids[:n])
    text, conf = format_correct(text)[0], base * (.5 + .5 * margin)
    return text, (conf if is_valid_indian_plate(text) else min(conf, .49)), float(top[:n, 0].min())


def accepted(read, gate=GATE) -> bool:
    return bool(read[0]) and is_valid_indian_plate(read[0]) and read[1] >= GATE and read[2] >= gate


def start_from(model, path):
    """Load weights; from a reader with another input height the positions are interpolated."""
    w = torch.load(path, map_location="cpu", weights_only=True)
    if w["pos"].shape != model.pos.shape:
        d = w["pos"].shape[-1]
        g = w["pos"].transpose(1, 2).reshape(1, d, -1, 24)
        w["pos"] = F.interpolate(g, (model.pos.shape[1] // 24, 24), mode="bicubic", align_corners=False).flatten(2).transpose(1, 2)
    model.load_state_dict(w)


def onnx_reader(path):
    """The function has the input size of the model as `.size`."""
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    s = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
    run = lambda x: s.run(None, {s.get_inputs()[0].name: x})[0]
    run.size = tuple(s.get_inputs()[0].shape[2:])
    return run


def torch_reader(model, dev, cut=GATE):
    probs = Export(model, cut).eval()

    @torch.no_grad()
    def run(x):
        return probs(torch.from_numpy(x).to(dev)).float().cpu().numpy()
    return run


def read_all(run, tiles, batch=128):
    out = []
    for i in range(0, len(tiles), batch):
        out += [decode(p) for p in run(np.stack(tiles[i:i + batch]).transpose(0, 3, 1, 2).astype(np.float32) / 255)]
    return out


# ---------------------------------------------------------------- held-out plates
SIZES = {"as photographed": None, "90 px": 90, "70 px": 70, "55 px": 55, "45 px": 45}  # plate width; two-row plates 62 % of it


def taps(start, length, n, size, average):
    """Weights [n, size] with which the server mixes the source pixels of one direction (fast_image_resize: Box or Bilinear)."""
    step = length / n
    away = np.arange(size)[None] + .5 - (start + (np.arange(n)[:, None] + .5) * step)  # pixel centre from sample point
    k = ((away > -.5 * max(step, 1)) & (away <= .5 * max(step, 1))).astype(np.float32) if average else np.clip(1 - np.abs(away), 0, None).astype(np.float32)
    return k / k.sum(1, keepdims=True)


def server_crop(im, box, h=H, w=W):
    """stretch_tensor_area of the server (anpr-core/src/imageops.rs), with the fractions of a pixel -> RGB h x w"""
    hh, ww = im.shape[:2]
    x1, y1, x2, y2 = max(0., box[0]), max(0., box[1]), min(float(ww), box[2]), min(float(hh), box[3])
    average = x2 - x1 > w
    a, b, c, d = max(0, int(x1) - 2), min(ww, int(x2) + 3), max(0, int(y1) - 2), min(hh, int(y2) + 3)  # the pixels that count
    t = np.tensordot(taps(y1 - c, y2 - y1, h, d - c, average), im[c:d, a:b, ::-1].astype(np.float32), (1, 0))
    t = np.tensordot(taps(x1 - a, x2 - x1, w, b - a, average), t, (1, 1)).transpose(1, 0, 2)
    return np.clip(np.rint(t), 0, 255).astype(np.uint8)


def server_tile(im, box, width=None, seed=0, size=(H, W)):
    """The crop that the server hands to the reader; `width` = first shrink the picture like a farther camera."""
    hh, ww = im.shape[:2]
    bw, bh = box[2] - box[0], box[3] - box[1]
    if width and width < bw:
        r, k = np.random.default_rng(seed), width / bw
        im = cv2.GaussianBlur(cv2.resize(im, (max(8, round(ww * k)), max(6, round(hh * k))), interpolation=cv2.INTER_AREA), (0, 0), r.uniform(.3, .6))
        im = cv2.imdecode(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, int(r.integers(60, 92))])[1], cv2.IMREAD_COLOR)
        box = [v * k for v in box]
        bw, bh = bw * k, bh * k
    return server_crop(im, (box[0] - .12 * bw, box[1] - .18 * bh, box[2] + .12 * bw, box[3] + .18 * bh), *size)


def held_out(split, real=P.REAL, size=(H, W)):
    """-> {"plates": {size: (tiles, texts, weights)}, "silent": {kind: tiles}}; every car counts once, however many pictures it has"""
    rows = [d for d in map(json.loads, open(real / "labels.jsonl", encoding="utf-8")) if d["split"] == split]
    data = np.memmap(real / "pictures.bin", np.uint8, "r")
    pic = lambda d: cv2.imdecode(np.asarray(data[d["at"]:d["at"] + d["size"]]), cv2.IMREAD_COLOR)
    good = [d for d in rows if d["text"] and d["sure"]]
    n = Counter(d["text"] for d in good)
    ims, plates, silent = [pic(d) for d in good], {}, {}
    for name, w in SIZES.items():
        weights, tiles, texts = [], [], []
        for i, (im, d) in enumerate(zip(ims, good)):
            b, width = d["box"], w and w * (1 if P.rows_of(d["box"]) == 1 else .62)
            if width and width < b[2] - b[0] and (b[3] - b[1]) * width / (b[2] - b[0]) < 8:
                continue  # the server reads no plate that is less than 8 px high
            tiles.append(server_tile(im, b, width, i, size))
            texts.append(d["text"])
            weights.append(1 / n[d["text"]])
        plates[name] = (tiles, texts, np.array(weights))
    for d in rows:
        if not d["text"]:
            silent.setdefault({"road": "road plate, unreadable", "blurred": "plate blurred on purpose"}.get(d["src"], "not a plate"), []).append(server_tile(pic(d), d["box"], size=size))
    return {"plates": plates, "silent": silent}


def field_plates(size=(H, W)):
    """Crops of the field cameras: 35 readable pictures of only 6 cars and 33 unreadable ones. Never trained on. The texts are
    tuples: where people cannot tell a character for sure ("also" in the file), each possible number is right."""
    f = json.loads((ROOT / "training/hardneg/field_ocr_labels.json").read_text())
    load = lambda r: cv2.imdecode(np.fromfile(r["plate_image"], np.uint8), cv2.IMREAD_COLOR) if Path(r["plate_image"]).exists() else None
    tile = lambda c: server_crop(c, (0, 0, c.shape[1], c.shape[0]), *size)
    a = [(load(r), (r["text"], *r.get("also", ()))) for r in f["readable"]]
    b = [load(r) for r in f["unreadable_real_plates"]]
    return [tile(c) for c, _ in a if c is not None], [t for c, t in a if c is not None], [tile(c) for c in b if c is not None]


def score(reads, texts, w, gate=GATE):
    ok = np.array([r[0] == t for r, t in zip(reads, texts)])
    acc = np.array([accepted(r, gate) for r in reads])
    return {"exact": round(float((ok * w).sum() / w.sum()), 4), "accepted": round(float((acc * w).sum() / w.sum()), 4),
            "right": round(float((ok * acc * w).sum() / max((acc * w).sum(), 1e-9)), 4)}


def measure(run, sets, field=None, gate=GATE):
    out = {"plates": {k: score(read_all(run, x), y, w, gate) for k, (x, y, w) in sets["plates"].items()}, "silent": {}}
    for k, x in sets["silent"].items():
        r = read_all(run, x)
        out["silent"][k] = {"pictures": len(x), "given_a_number": sum(accepted(v, gate) for v in r), "no_text": round(sum(not v[0] for v in r) / len(r), 4)}
    if field:
        x, y, u = field
        r, q = read_all(run, x), read_all(run, u)
        acc = [accepted(v, gate) for v in r]
        out["field"] = {"readable": len(x), "exact": sum(v[0] in t for v, t in zip(r, y)), "accepted": sum(acc), "accepted_right": sum(a and v[0] in t for a, v, t in zip(acc, r, y)),
                        "unreadable": len(u), "unreadable_given_a_number": sum(accepted(v, gate) for v in q)}
    return out


def table(name, m):
    print(f"{name}")
    for k, v in m["plates"].items():
        print("   plate %-16s exact %5.1f %%   gets a number %5.1f %%   of these right %5.1f %%" % (k, 100 * v["exact"], 100 * v["accepted"], 100 * v["right"]))
    print("   must stay silent:", "; ".join(f"{k} {v['given_a_number']} of {v['pictures']} got a number" for k, v in m["silent"].items()))
    if "field" in m:
        f = m["field"]
        print(f"   field cameras: {f['exact']} of {f['readable']} exact, {f['accepted_right']} of {f['accepted']} accepted are right, {f['unreadable_given_a_number']} of {f['unreadable']} unreadable got a number", flush=True)


# ---------------------------------------------------------------- training
def reading_loss(logits, y, unsure=.2):
    """Cross entropy (hardly smoothed: that would blur sure and unsure). Where nobody could read the character, the lesson is
    to be unsure: every character should look equally likely."""
    loss = F.cross_entropy(logits.reshape(-1, VOCAB), y.reshape(-1), label_smoothing=0.01, ignore_index=P.IGNORE)
    nobody = y == P.IGNORE
    even = -torch.log_softmax(logits, -1)[..., 1:].mean(-1) * nobody  # 0 = end is no option: a character is there
    return loss + unsure * even.sum() / (~nobody).sum()


def rest():
    """Leave the graphics card to the live cameras for so many milliseconds after each step (runs/dfine/rest_ms, 0 without the file)."""
    f = ROOT / "runs/dfine/rest_ms"
    if f.exists():
        torch.cuda.synchronize()
        time.sleep(float(f.read_text() or 0) / 1000)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, help="folder for the new files; models/ only when it has proved better")
    ap.add_argument("--compare", nargs="+", metavar="name=file.onnx", help="only measure these files on the held-out numbers")
    ap.add_argument("--split", choices=("dev", "test"), default="test", help="with --compare; choose settings on dev, test once")
    ap.add_argument("--steps", type=int, default=9000, help="0 = only export the model of --init, for example with another --cut")
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--d", type=int, default=160)
    ap.add_argument("--width", type=float, default=1.5)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--init", type=Path, help="continue from this .pt")
    ap.add_argument("--cut", type=float, default=GATE, help="certainty that a character needs to be accepted, see Export")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data", type=Path, default=P.REAL, help="folder with labels.jsonl; datasets/ocr_own has our own cameras too")
    ap.add_argument("--test", action="store_true", help="measure the test cars too: once, for the reader that was chosen on the dev cars")
    a = ap.parse_args()
    if a.compare:
        sets = {}
        for spec in a.compare:
            name, path = spec.split("=", 1)
            run = onnx_reader(path)
            if run.size not in sets:
                sets[run.size] = held_out(a.split, size=run.size), field_plates(run.size)
            texts = sets[run.size][0]["plates"]["as photographed"][1]
            table(f"{name}, {a.split}: {len(set(texts))} cars, {len(texts)} pictures", measure(run, *sets[run.size]))
        return
    if not a.out:
        ap.error("--out DIR is needed for training")
    a.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = PlateOCRLite(a.d, a.width).to(dev)
    if a.init:
        start_from(model, a.init)
    if not a.steps:
        if not a.init or torch.load(a.init, map_location="cpu", weights_only=True)["pos"].shape != model.pos.shape:
            ap.error(f"--steps 0 needs --init with a reader of {H} x {W} pixels: another size has to be trained")
        return export(model.eval().cpu(), a)
    ema = torch.optim.swa_utils.AveragedModel(model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(0.999), use_buffers=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps, pct_start=0.08)
    sets = held_out("dev", a.data)
    stream = P.Stream(a.batch, a.workers, a.seed, real=a.data)
    print(f"{sum(p.numel() for p in model.parameters()) / 1e6:.2f} M parameters, {a.steps} steps of {a.batch}", flush=True)
    best, state, t0, tot = -1.0, None, time.time(), []
    try:
        for step in range(1, a.steps + 1):
            x, y = stream.next()
            x = torch.from_numpy(x).to(dev, non_blocking=True).permute(0, 3, 1, 2).float() / 255
            y = torch.from_numpy(y).to(dev, non_blocking=True)
            model.train()
            with torch.autocast(dev, torch.bfloat16, enabled=dev == "cuda"):
                logits = model(x)
            loss = reading_loss(logits.float(), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            ema.update_parameters(model)
            tot.append(loss.detach())
            rest()
            if step % 500 == 0 or step == a.steps:
                m = measure(torch_reader(ema.module, dev), sets)
                v = float(np.mean([x["exact"] for x in m["plates"].values()]))
                print("step %5d  loss %.4f  %.0f pictures/s | dev exact %s | gets a number / right %s | silent wrong %d" % (
                    step, torch.stack(tot).mean().item(), step * a.batch / (time.time() - t0), " ".join("%.1f" % (100 * x["exact"]) for x in m["plates"].values()),
                    " ".join("%.0f/%.0f" % (100 * x["accepted"], 100 * x["right"]) for x in m["plates"].values()), sum(x["given_a_number"] for x in m["silent"].values())), flush=True)
                tot = []
                if v > best:
                    best, state = v, {k: t.detach().cpu().clone() for k, t in ema.module.state_dict().items()}
                    torch.save(state, a.out / "plate_ocr_lite.pt")  # an interrupted run keeps its best step: --steps 0 --init exports it
    finally:
        stream.close()
    model.load_state_dict(state)
    export(model.eval().cpu(), a)


def export(model, a):
    import onnx
    out = a.out / "plate_ocr_lite.onnx"
    torch.save(model.state_dict(), out.with_suffix(".pt"))
    torch.backends.mha.set_fastpath_enabled(False)
    torch.onnx.export(Export(model, a.cut).eval(), torch.zeros(1, 3, H, W), str(out), input_names=["x"], output_names=["probs"], dynamic_axes={"x": {0: "n"}, "probs": {0: "n"}}, opset_version=17, dynamo=False)
    m = onnx.load(str(out))
    for k, v in {"anpr_ocr_head": "slots", "charset": CHARS, "pad_index": "0", "input": f"RGB 0..1 NCHW {H}x{W} stretched", "crop": "plate box expanded 12% x / 18% y"}.items():
        p = m.metadata_props.add()
        p.key, p.value = k, v
    onnx.save(m, str(out))
    x = np.random.default_rng(0).random((2, 3, H, W), np.float32)
    diff = float(np.abs(onnx_reader(out)(x) - torch_reader(model, "cpu", a.cut)(x)).max())
    metrics = {"what": "numbers that were never in any training list; every car counts once; right = share of the accepted numbers that are correct",
               "model": {"d": a.d, "width": a.width, "cut": a.cut, "steps": a.steps}, "onnx_vs_torch": diff}
    if a.init:  # what the weights went through before
        before = a.init.with_suffix(".json")
        metrics["model"]["from"] = json.loads(before.read_text())["model"] if before.exists() else a.init.name
    for split in ("dev", "test") if a.test else ("dev",):
        sets = held_out(split)
        metrics[split] = {"cars": len(set(sets["plates"]["as photographed"][1])), **measure(onnx_reader(out), sets, field_plates() if split == "test" else None)}
        table(split, metrics[split])
    out.with_suffix(".json").write_text(json.dumps(metrics, indent=1))
    print("wrote", out, "difference ONNX / torch %.6f" % diff, flush=True)


if __name__ == "__main__":
    main()
