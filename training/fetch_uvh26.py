"""Fetch a subset of UVH-26 (IISc AIM, CC BY 4.0) and convert it to YOLO format.

UVH-26: 26,646 1080p frames from ~2,800 Bengaluru Safe-City CCTV cameras with 14
Indian vehicle classes (https://huggingface.co/datasets/iisc-aim/UVH-26).
Attribution required (CC BY 4.0): "UVH-26, AIM@IISc".

PNGs (~3.4 MB each) are streamed and re-encoded to JPEG q92 (~0.4 MB) so a
subset fits on a laptop disk. Labels use the majority-voted (MV) annotations,
mapped to our classes (index 0 = plate is filled later by pseudo-labelling):

  Hatchback/Sedan/SUV/MUV/Van -> car        Two-wheeler -> motorcycle
  Three-wheeler -> auto_rickshaw           LCV -> tempo        Truck -> truck
  Bus/Mini-bus/Tempo-traveller -> bus      Bicycle -> bicycle  Others -> dropped

Usage: python training/fetch_uvh26.py --train 8000 --val 800 [--workers 12]
"""
from __future__ import annotations

import argparse
import io
import json
import random
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "datasets" / "uvh26"
BASE = "https://huggingface.co/datasets/iisc-aim/UVH-26/resolve/main"

CLASSES = ["plate", "car", "motorcycle", "auto_rickshaw", "tempo", "truck", "bus", "bicycle"]
UVH_TO_OURS = {
    "Hatchback": "car", "Sedan": "car", "SUV": "car", "MUV": "car", "Van": "car",
    "Two-wheeler": "motorcycle", "Three-wheeler": "auto_rickshaw", "LCV": "tempo",
    "Truck": "truck", "Bus": "bus", "Mini-bus": "bus", "Tempo-traveller": "bus",
    "Bicycle": "bicycle",
}


def fetch(url: str, tries: int = 4) -> bytes:
    last = None
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "dataset-fetch/1.0"})
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except Exception as e:  # network hiccup: back off and retry
            last = e
            time.sleep(1.5 * (k + 1))
    raise RuntimeError(f"{url}: {last}")


def load_ann(split: str) -> dict:
    name = f"UVH-26-MV-{split}.json"
    p = OUT / name
    if not p.exists():
        p.write_bytes(fetch(f"{BASE}/UVH-26-{split}/{name}"))
    return json.loads(p.read_text())


def index_files(split: str) -> dict[str, str]:
    """file_name -> repo path (images are sharded into data/NNN/ folders)."""
    cache = OUT / f"files_{split}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    api = f"https://huggingface.co/api/datasets/iisc-aim/UVH-26/tree/main/UVH-26-{split}/data"
    dirs = [d["path"] for d in json.loads(fetch(api)) if d["type"] == "directory"]
    out = {}
    for d in dirs:
        for f in json.loads(fetch(f"https://huggingface.co/api/datasets/iisc-aim/UVH-26/tree/main/{d}")):
            if f["type"] == "file":
                out[Path(f["path"]).name] = f["path"]
    cache.write_text(json.dumps(out))
    return out


def run_split(split: str, n: int, workers: int, seed: int):
    ann = load_ann(split)
    files = index_files(split)
    cats = {c["id"]: c["name"] for c in ann["categories"]}
    by_img: dict[int, list] = {}
    for a in ann["annotations"]:
        by_img.setdefault(a["image_id"], []).append(a)
    imgs = [im for im in ann["images"] if im["file_name"] in files and im["id"] in by_img]
    random.Random(seed).shuffle(imgs)
    imgs = imgs[:n]
    sub = "train" if split == "Train" else "val"
    idir, ldir = OUT / "images" / sub, OUT / "labels" / sub
    idir.mkdir(parents=True, exist_ok=True)
    ldir.mkdir(parents=True, exist_ok=True)
    done, failed, lock = [0], [0], threading.Lock()
    t0 = time.time()

    def work(im):
        stem = f"uvh_{Path(im['file_name']).stem}"
        jp, lp = idir / f"{stem}.jpg", ldir / f"{stem}.txt"
        if jp.exists() and lp.exists():
            return True
        data = fetch(f"{BASE}/{files[im['file_name']]}")
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError("decode failed")
        H, W = img.shape[:2]
        rows = []
        for a in by_img[im["id"]]:
            ours = UVH_TO_OURS.get(cats[a["category_id"]])
            if ours is None:
                continue
            x, y, w, h = a["bbox"]
            x1, y1 = max(0.0, x), max(0.0, y)
            x2, y2 = min(float(W), x + w), min(float(H), y + h)
            if x2 - x1 < 4 or y2 - y1 < 4:
                continue
            rows.append(f"{CLASSES.index(ours)} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} "
                        f"{(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}")
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        if not ok:
            raise RuntimeError("encode failed")
        tmp = jp.with_suffix(".tmp")
        tmp.write_bytes(buf.tobytes())
        tmp.replace(jp)
        lp.write_text("\n".join(rows) + ("\n" if rows else ""))
        return True

    with ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(work, im) for im in imgs]
        for f in as_completed(futs):
            with lock:
                try:
                    f.result()
                    done[0] += 1
                except Exception as e:
                    failed[0] += 1
                    print("fail:", e, flush=True)
                k = done[0] + failed[0]
                if k % 200 == 0 or k == len(imgs):
                    rate = k / max(1e-6, time.time() - t0)
                    print(f"[{sub}] {k}/{len(imgs)} ok={done[0]} fail={failed[0]} {rate:.1f} img/s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=int, default=8000)
    ap.add_argument("--val", type=int, default=800)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--seed", type=int, default=26)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "ATTRIBUTION.txt").write_text(
        "UVH-26 dataset, AIM@IISc (Indian Institute of Science), CC BY 4.0.\n"
        "https://huggingface.co/datasets/iisc-aim/UVH-26\n"
        "Subset re-encoded to JPEG q92 and labels remapped to ANPR vehicle classes.\n")
    run_split("Val", a.val, a.workers, a.seed)
    run_split("Train", a.train, a.workers, a.seed)


if __name__ == "__main__":
    sys.exit(main())
