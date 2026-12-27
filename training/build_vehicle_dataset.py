"""Build the stage-1 dataset for the vehicle-first pipeline: 7 Indian vehicle types, no plates.

The runtime finds vehicles first and searches for plates only inside them, so the
stage-1 model needs vehicle boxes only. This takes datasets/det8 (see build_det_dataset.py)
and drops its plate rows. That also drops every UVH-26 plate pseudo-label: UVH-26 blurs
plates for privacy, so those labels were blurred rectangles (and grilles/lamps the old
plate detector fired on), which is not what a plate detector should learn.

Images with no vehicle label are left out, except the hardneg_* field scenes (true
empty road): most of them are plate close-ups and rotated/greyscale augmentations of
plate datasets where a vehicle IS visible but was never boxed, and training on them as
"no vehicle" would teach the detector to miss obvious vehicles.

Output  datasets/veh7/{images,labels}/{train,val}  (images hardlinked, labels written fresh)
        datasets/veh7/veh7.yaml   names: car motorcycle auto_rickshaw tempo truck bus bicycle
Usage   python training/build_vehicle_dataset.py
"""
from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "datasets/det8"
OUT = ROOT / "datasets/veh7"
NAMES = ["car", "motorcycle", "auto_rickshaw", "tempo", "truck", "bus", "bicycle"]


def link(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        import shutil
        shutil.copy2(src, dst)


def main():
    if OUT.exists():  # generated output only (hardlinks + label files)
        import shutil
        shutil.rmtree(OUT)
    stats = {"images": 0, "vehicles": 0, "empty": 0, "skipped_unlabelled": 0, "per_class": {n: 0 for n in NAMES}}
    for split in ("train", "val"):
        for lbl in sorted((SRC / "labels" / split).glob("*.txt")):
            img = next((SRC / "images" / split / (lbl.stem + e) for e in (".jpg", ".jpeg", ".png", ".bmp", ".webp")
                        if (SRC / "images" / split / (lbl.stem + e)).exists()), None)
            if img is None:
                continue
            rows = []
            for r in lbl.read_text().splitlines():
                t = r.split()
                if len(t) < 5:
                    continue
                c = int(t[0])
                if c == 0:  # plate
                    continue
                rows.append(" ".join([str(c - 1)] + t[1:5]))
                stats["per_class"][NAMES[c - 1]] += 1
            if not rows and not lbl.stem.startswith("hardneg"):
                stats["skipped_unlabelled"] += 1
                continue
            link(img, OUT / "images" / split / img.name)
            (OUT / "labels" / split).mkdir(parents=True, exist_ok=True)
            (OUT / "labels" / split / (lbl.stem + ".txt")).write_text("\n".join(rows) + ("\n" if rows else ""))
            stats["images"] += 1
            stats["vehicles"] += len(rows)
            stats["empty"] += not rows
    (OUT / "veh7.yaml").write_text(
        f"path: {OUT.as_posix()}\ntrain: images/train\nval: images/val\nnames: {NAMES}\n")
    (OUT / "BUILD_STATS.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
