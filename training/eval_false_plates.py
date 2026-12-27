"""Where does "random stuff" get stopped? Runs the production pipeline (`anpr detect --json`)
over image sets and counts, per set, how many images get

  raw   : a plate box from the detector (conf >= detect.plate_conf)
  kept  : a box that survives geometry + plate verifier (read_status != not_a_plate)
  read  : an accepted plate NUMBER (read_status == read)

Sets are given as name=path, where path is a folder of images or a .txt list of image paths.
For the sets named in --plate-gt, images that have a YOLO label file (…/images/… -> …/labels/….txt,
class 0 = plate) also get plate RECALL: a ground-truth plate counts as found when a returned box with
read_status != not_a_plate overlaps it (IoU >= 0.4), and as read when that box is `read`.
--vehicle-gt does the same for sets whose label files hold vehicles only.
Use it on scenes WITHOUT plates (empty road tiles, field false positives) and on scenes
WITH plates (recall), and with different detector configs to compare models.

A set can also be a .json file with boxes that were sorted by eye, such as
training/hardneg/road_plates_test.json: {image name: [[x1, y1, x2, y2, kind], ...]}, kind =
plate, blurred, other or unsure. The images are looked up in --images-dir. Such a set also
gets the number of kept boxes that are no plate; blurred plates and unsure boxes count neither way.

--numbers FILE holds what is written on the plates of some sets: {set name: {image name: [[x1, y1, x2, y2,
number], ...]}}. Those sets also get how many plates were given a number and how many of these are right.

The exam of 2026-12-23, from the project folder (see datasets/plate_exam/README.md):
  python training/eval_false_plates.py --binary anpr-rs/target/release/anpr.exe --config my.toml --out result.json \
      --set frames=training/hardneg/road_plates_test.json --set close=datasets/plate_exam/close.txt \
      --set road=datasets/plate_exam/road/images --set look_alikes=datasets/plate_exam/look_alikes/images \
      --set empty=datasets/plate_exam/empty_road --set field_no_plate=datasets/plate_exam/field_no_plate.txt \
      --plate-gt close,road,look_alikes --numbers datasets/plate_exam/numbers.json
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def images_of(path: Path, images_dir: Path | None = None) -> list[str]:
    if path.suffix == ".json":
        return [str(images_dir / name) for name in json.loads(path.read_text(encoding="utf-8"))]
    if path.is_dir():
        return sorted(str(p) for p in path.iterdir() if p.suffix.lower() in EXTS)
    return [l.strip() for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def program(path: str) -> str:
    """The full path of the program: Windows does not start a relative path that has forward slashes."""
    found = shutil.which(path)
    if not found:
        raise SystemExit(f"program not found: {path}")
    return str(Path(found).resolve())


def run_scenes(binary: str, config: str, imgs: list[str], chunk: int = 80) -> list[dict]:
    out = []
    dec = json.JSONDecoder()
    for i in range(0, len(imgs), chunk):
        part = imgs[i:i + chunk]
        r = subprocess.run([binary, "-c", config, "--log", "error", "detect", "--json", *part],
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
        if r.returncode != 0:
            raise SystemExit(f"anpr detect failed: {r.stderr[-2000:]}")
        s, pos, got = r.stdout, 0, []
        while True:
            while pos < len(s) and s[pos].isspace():
                pos += 1
            if pos >= len(s):
                break
            obj, pos = dec.raw_decode(s, pos)
            got.append(obj)
        if len(got) != len(part):
            raise SystemExit(f"expected {len(part)} scenes, got {len(got)}")
        for img, sc in zip(part, got):
            sc["_image"] = img
            out.append(sc)
    return out


def gt_plates(img: str, all_classes: bool = False):
    p = Path(img)
    parts = list(p.parts)
    if "images" not in parts:
        return None
    i = len(parts) - 1 - parts[::-1].index("images")
    lbl = Path(*parts[:i], "labels", *parts[i + 1:]).with_suffix(".txt")
    if not lbl.exists():
        return None
    out = []
    for r in lbl.read_text().splitlines():
        t = r.split()
        if len(t) >= 5 and (all_classes or t[0] == "0"):
            out.append(tuple(float(v) for v in t[1:5]))
    return out


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def on_searched_vehicle(box, scene) -> bool:
    """Lies in a vehicle crop the plate detector was shown (vehicle box + 8 %, shorter side >= 40 px)."""
    for v in scene.get("vehicles", []):
        b = v.get("vehicle_bbox")
        if not b or min(b["x2"] - b["x1"], b["y2"] - b["y1"]) < 40:
            continue
        mx, my = 0.08 * (b["x2"] - b["x1"]), 0.08 * (b["y2"] - b["y1"])
        w = max(0.0, min(box[2], b["x2"] + mx) - max(box[0], b["x1"] - mx))
        h = max(0.0, min(box[3], b["y2"] + my) - max(box[1], b["y1"] - my))
        if w * h >= 0.75 * (box[2] - box[0]) * (box[3] - box[1]):
            return True
    return False


def judged_recall(scenes: list[dict], truth: dict, min_w: float = 24.0, min_h: float = 8.0) -> dict:
    """Scenes whose plate-like boxes were sorted by eye: plates found and read, and kept boxes that are no plate."""
    def covers(box, others, share=0.1):  # overlaps one of them, or holds most of it
        for o in others:
            w = max(0.0, min(box[2], o[2]) - max(box[0], o[0]))
            h = max(0.0, min(box[3], o[3]) - max(box[1], o[1]))
            if iou(box, o) >= share or w * h >= 0.6 * (o[2] - o[0]) * (o[3] - o[1]):
                return True
        return False

    n = searched = found = read = wrong = 0
    for sc in scenes:
        rows = truth[Path(sc["_image"]).name]
        big = lambda b: b[2] - b[0] >= min_w and b[3] - b[1] >= min_h  # noqa: E731
        plates = [b[:4] for b in rows if b[4] == "plate" and big(b)]
        skip = [b[:4] for b in rows if b[4] in ("blurred", "unsure") or (b[4] == "plate" and not big(b))]
        kept = [(tuple(p["plate_bbox"][k] for k in ("x1", "y1", "x2", "y2")), p["read_status"])
                for p in sc.get("plates", []) if p.get("read_status") != "not_a_plate"]
        for g in plates:
            hits = [st for b, st in kept if iou(g, b) >= 0.4]
            n += 1
            searched += on_searched_vehicle(g, sc)
            found += bool(hits)
            read += "read" in hits
        wrong += sum(not covers(b, plates + skip) for b, _ in kept)
    pct = lambda x, of: round(100.0 * x / max(1, of), 1)  # noqa: E731
    return {"plates": n, "on_a_searched_vehicle_pct": pct(searched, n), "found_pct": pct(found, n),
            "read_pct": pct(read, n), "kept_boxes_that_are_no_plate": wrong}


def numbers_right(scenes: list[dict], truth: dict) -> dict:
    """Plates whose number is known: how many were found, given a number, given the right one.
    A number counts once, however many pictures show it."""
    rows = []
    for sc in scenes:
        boxes = [(tuple(p["plate_bbox"][k] for k in ("x1", "y1", "x2", "y2")), p) for p in sc.get("plates", [])]
        for *g, number in truth.get(Path(sc["_image"]).name, []):
            p = max(((iou(g, b), i) for i, (b, _) in enumerate(boxes)), default=(0.0, -1))
            p = boxes[p[1]][1] if p[0] >= 0.4 else {}
            given = p.get("read_status") == "read"
            right = given and p.get("plate_text") == number
            rows.append((number, p.get("read_status", "not_a_plate") != "not_a_plate", given, right, given and not right))
    times = Counter(r[0] for r in rows)
    pct = lambda i: round(100.0 * sum(r[i] / times[r[0]] for r in rows) / max(1, len(times)), 1)  # noqa: E731
    return {"plates": len(rows), "different_numbers": len(times), "found_pct": pct(1), "given_a_number_pct": pct(2),
            "right_pct": pct(3), "wrong_pct": pct(4)}


def recall(scenes: list[dict]) -> dict | None:
    gt_n = found = read = 0
    for sc in scenes:
        g = gt_plates(sc["_image"])
        if g is None:
            continue
        W, H = sc["image"]["width"], sc["image"]["height"]
        boxes = [((p["plate_bbox"]["x1"], p["plate_bbox"]["y1"], p["plate_bbox"]["x2"], p["plate_bbox"]["y2"]), p["read_status"])
                 for p in sc.get("plates", []) if p.get("read_status") != "not_a_plate"]
        for cx, cy, w, h in g:
            gb = ((cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H)
            gt_n += 1
            hits = [st for b, st in boxes if iou(gb, b) >= 0.4]
            found += bool(hits)
            read += any(st == "read" for st in hits)
    if not gt_n:
        return None
    return {"gt_plates": gt_n, "found_pct": round(100.0 * found / gt_n, 1), "read_pct": round(100.0 * read / gt_n, 1)}


def vehicle_recall(scenes: list[dict], min_w: float = 60.0) -> dict | None:
    """Stage-1 check on sets whose label files hold VEHICLE boxes (UVH-26, every class is a
    vehicle): share of GT vehicles at least `min_w` px wide that some returned vehicle box
    overlaps (IoU >= 0.5)."""
    gt_n = found = 0
    for sc in scenes:
        g = gt_plates(sc["_image"], all_classes=True)
        if g is None:
            continue
        W, H = sc["image"]["width"], sc["image"]["height"]
        vb = [(v["vehicle_bbox"]["x1"], v["vehicle_bbox"]["y1"], v["vehicle_bbox"]["x2"], v["vehicle_bbox"]["y2"])
              for v in sc.get("vehicles", []) if v.get("vehicle_bbox")]
        for cx, cy, w, h in g:
            if w * W < min_w:
                continue
            gb = ((cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H)
            gt_n += 1
            found += any(iou(gb, b) >= 0.5 for b in vb)
    if not gt_n:
        return None
    return {"gt_vehicles_ge_%dpx" % min_w: gt_n, "found_pct": round(100.0 * found / gt_n, 1)}


def summarise(scenes: list[dict], plate_gt: bool = False, vehicle_gt: bool = False) -> dict:
    n = len(scenes)
    raw = kept = read = 0
    boxes = {"raw": 0, "kept": 0, "read": 0}
    reads = []
    for sc in scenes:
        pl = sc.get("plates", [])
        k = [p for p in pl if p.get("read_status") != "not_a_plate"]
        r = [p for p in pl if p.get("read_status") == "read"]
        raw += bool(pl)
        kept += bool(k)
        read += bool(r)
        boxes["raw"] += len(pl)
        boxes["kept"] += len(k)
        boxes["read"] += len(r)
        reads += [(Path(sc["_image"]).name, p.get("plate_text")) for p in r]
    pct = lambda x: round(100.0 * x / max(1, n), 1)  # noqa: E731
    ms = [sc.get("timings_ms", {}) for sc in scenes]
    mean = lambda k: round(sum(m.get(k, 0) for m in ms) / max(1, n), 1)  # noqa: E731
    return {"recall": recall(scenes) if plate_gt else None,
            "vehicle_recall": vehicle_recall(scenes) if vehicle_gt else None, "detect_ms": mean("detect_ms"), "vehicle_ms": mean("vehicle_ms"), "plate_ms": mean("plate_ms"),
            "vehicles_per_image": round(sum(len(sc.get("vehicles", [])) for sc in scenes) / max(1, n), 2),
            "images": n, "images_with_raw_plate_box_pct": pct(raw), "images_with_kept_plate_box_pct": pct(kept),
            "images_with_accepted_number_pct": pct(read), "boxes": boxes, "accepted_numbers": reads[:50],
            "mean_total_ms": round(sum(sc.get("timings_ms", {}).get("total_ms", 0) for sc in scenes) / max(1, n), 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", action="append", required=True, help="name=folder-or-list")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dump", default=None, help="also write every scene (jsonl) here")
    ap.add_argument("--plate-gt", default="", help="comma list of set names whose label files hold plates (class 0)")
    ap.add_argument("--vehicle-gt", default="", help="comma list of set names whose label files hold vehicles only")
    ap.add_argument("--numbers", type=Path, help=".json with the numbers on the plates, per set")
    ap.add_argument("--images-dir", type=Path, default=ROOT / "datasets/uvh26/images/val", help="where the images of .json sets are")
    a = ap.parse_args()
    binary = program(a.binary)
    res = {"config": a.config}
    numbers = json.loads(a.numbers.read_text(encoding="utf-8")) if a.numbers else {}
    dump = open(a.dump, "w", encoding="utf-8") if a.dump else None
    for s in a.set:
        name, path = s.split("=", 1)
        scenes = run_scenes(binary, a.config, images_of(Path(path), a.images_dir))
        res[name] = summarise(scenes, plate_gt=name in a.plate_gt.split(","), vehicle_gt=name in a.vehicle_gt.split(","))
        if path.endswith(".json"):
            res[name]["judged"] = judged_recall(scenes, json.loads(Path(path).read_text(encoding="utf-8")))
        if name in numbers:
            res[name]["numbers"] = numbers_right(scenes, numbers[name])
        if dump:
            for sc in scenes:
                dump.write(json.dumps({"set": name, "image": sc["_image"], "size": sc.get("image"), "plates": sc.get("plates", []),
                                       "vehicles": [{"type": v.get("vehicle_type"), "conf": v.get("vehicle_conf"), "source": v.get("vehicle_type_source"),
                                                     "bbox": v.get("vehicle_bbox")} for v in sc.get("vehicles", [])],
                                       "timings": sc.get("timings_ms")}) + "\n")
        print(name, json.dumps({k: v for k, v in res[name].items() if k != "accepted_numbers"}), flush=True)
    Path(a.out).write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
