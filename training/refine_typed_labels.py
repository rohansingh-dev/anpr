"""Make datasets/typed vehicle types conservative (v2 labels).

Visual QA of the CLIP zero-shot labels (training/build_typed_dataset.py) showed
auto_rickshaw ~30% precise and tempo ~50% (jeeps, Omni-style vans, SUVs and
Indonesian minivans leaked in). Ground truth for those classes now comes from
UVH-26 (Indian CCTV, CC BY 4.0), so on OUR plate images a rare class is kept
only when CLIP is very sure AND the COCO detector agrees; otherwise the box falls
back to the COCO class (car/truck/bus/motorcycle/bicycle) or to car. Plate rows
are untouched. The tractor class (11 boxes) is dropped -> 8 classes.

Usage: python training/refine_typed_labels.py   (rewrites datasets/typed/labels/*, keeps a backup)
"""
from __future__ import annotations

import csv
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DS = ROOT / "datasets/typed"
OLD = ["plate", "car", "motorcycle", "auto_rickshaw", "tempo", "truck", "bus", "bicycle", "tractor"]
NEW = ["plate", "car", "motorcycle", "auto_rickshaw", "tempo", "truck", "bus", "bicycle"]
COCO_TO_OURS = {"2": "car", "7": "truck", "5": "bus", "3": "motorcycle", "1": "bicycle"}
RARE_RULES = {
    # class -> (min CLIP prob, COCO classes that may agree; "" = no COCO box)
    "auto_rickshaw": (0.90, {"3", "2", ""}),
    "tempo": (0.85, {"7", ""}),
    "truck": (0.80, {"7", ""}),
}


def stem_for(src: str) -> str:
    p = Path(src)
    return f"{p.parent.name.replace(' ', '_')}__{p.stem}"[:150]


def decide(row: dict) -> str:
    final, p1, coco = row["final"], float(row["p1"] or 0), row["coco_cls"]
    if final == "tractor":
        final = "truck"
    rule = RARE_RULES.get(final)
    if rule is None:
        return final
    min_p, ok_coco = rule
    if row["clip_top1"] == final and p1 >= min_p and coco in ok_coco:
        return final
    return COCO_TO_OURS.get(coco, "car")


def main():
    rows = list(csv.DictReader(open(DS / "audit.csv", encoding="utf-8")))
    by_img: dict[tuple, list] = defaultdict(list)
    for r in rows:
        by_img[(r["split"], stem_for(r["image"]))].append(r)
    backup = DS / "labels_v1_clip"
    if not backup.exists():
        shutil.copytree(DS / "labels", backup)
    stats, mismatch = Counter(), 0
    for (split, stem), recs in by_img.items():
        lp = DS / "labels" / split / f"{stem}.txt"
        src = backup / split / f"{stem}.txt"
        if not src.exists():
            continue
        lines = [l for l in src.read_text().splitlines() if l.strip()]
        plates = [l for l in lines if l.split()[0] == "0"]
        veh = [l for l in lines if l.split()[0] != "0"]
        if len(veh) != len(recs):
            mismatch += 1
            continue
        out = list(plates)
        for line, rec in zip(veh, recs):
            cls = decide(rec)
            stats[(rec["final"], cls)] += 1
            out.append(" ".join([str(NEW.index(cls))] + line.split()[1:]))
        lp.write_text("\n".join(out) + "\n")
    (DS / "typed.yaml").write_text(
        f"path: {DS.as_posix()}\ntrain: images/train\nval: images/val\nnames: {NEW}\n")
    print("label files with row/audit mismatch (left as v1):", mismatch)
    for (a, b), n in sorted(stats.items(), key=lambda kv: -kv[1]):
        print(f"{a:>14} -> {b:<14} {n}")


if __name__ == "__main__":
    sys.exit(main())
