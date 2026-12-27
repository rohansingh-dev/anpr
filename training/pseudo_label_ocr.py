"""Real-domain OCR labels without hand labelling: teacher agreement on CCTV plate crops.

The fast PlateOCR-lite student is weak on low-resolution CCTV plates (the field cameras)
because its real training data is small. UVH-26 (Bengaluru CCTV, CC BY 4.0) has thousands
of such plates; build_det_dataset.py already located them (class 0 in datasets/det8 labels).
Two independent teachers (PP-OCRv5 NRTR + CTC fine-tunes) read every crop; a crop gets a
label only when BOTH read the same format-valid plate with confident characters.

  python training/pseudo_label_ocr.py extract            # crops -> datasets/ocr_pseudo/uvh/, list tsv
  (run the teachers: anpr-core example ocr_eval, see datasets/ocr_pseudo/README.txt)
  python training/pseudo_label_ocr.py merge --nrtr a.jsonl --ctc b.jsonl
                                                        # -> datasets/ocr_pseudo/uvh_labels.txt
UVH frames never appear in the OCR test sets (d4 real test, field cameras), so the
evaluation stays honest.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from anpr.postprocess import format_correct, is_valid_indian_plate  # noqa: E402

OUT = ROOT / "datasets/ocr_pseudo"


def extract(min_w: int):
    crops = OUT / "uvh"
    crops.mkdir(parents=True, exist_ok=True)
    rows, n_small = [], 0
    for split in ("train", "val"):
        for lbl in sorted((ROOT / "datasets/det8/labels" / split).glob("uvh_*.txt")):
            plates = [r.split() for r in lbl.read_text().splitlines() if r.startswith("0 ")]
            if not plates:
                continue
            img_p = ROOT / "datasets/det8/images" / split / (lbl.stem + ".jpg")
            im = cv2.imdecode(np.fromfile(str(img_p), np.uint8), cv2.IMREAD_COLOR)
            if im is None:
                continue
            H, W = im.shape[:2]
            for k, p in enumerate(plates):
                cx, cy, w, h = (float(v) for v in p[1:5])
                pw, ph = w * W, h * H
                if pw < min_w:
                    n_small += 1
                    continue
                x1, x2 = cx * W - pw / 2 - 0.12 * pw, cx * W + pw / 2 + 0.12 * pw
                y1, y2 = cy * H - ph / 2 - 0.18 * ph, cy * H + ph / 2 + 0.18 * ph
                c = im[max(0, int(y1)):min(H, int(y2) + 1), max(0, int(x1)):min(W, int(x2) + 1)]
                if c.size == 0:
                    continue
                dst = crops / f"{split}_{lbl.stem}_{k}.jpg"
                cv2.imencode(".jpg", c, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tofile(str(dst))
                rows.append(f"{dst}\t-")
    (OUT / "uvh_list.tsv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    print(json.dumps({"crops": len(rows), "skipped_narrower_than_px": min_w, "skipped": n_small}))


def load(p: Path):
    out = {}
    for line in open(p, encoding="utf-8"):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        out[r["path"]] = r
    return out


def merge(nrtr: Path, ctc: Path, min_char: float):
    a, b = load(nrtr), load(ctc)
    kept, stats = [], {"both_read": 0, "agree": 0, "kept": 0}
    for path, ra in a.items():
        rb = b.get(path)
        if rb is None:
            continue
        stats["both_read"] += 1
        ta, tb = format_correct(ra["text"])[0], format_correct(rb["text"])[0]
        if ta != tb or not is_valid_indian_plate(ta):
            continue
        stats["agree"] += 1
        if min(ra["min"], rb["min"]) < min_char:
            continue
        kept.append(f"{path}\t{ta}")
    stats["kept"] = len(kept)
    (OUT / "uvh_labels.txt").write_text("\n".join(kept) + "\n", encoding="utf-8")
    print(json.dumps(stats))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--min-w", type=int, default=24)
    m = sub.add_parser("merge")
    m.add_argument("--nrtr", type=Path, required=True)
    m.add_argument("--ctc", type=Path, required=True)
    m.add_argument("--min-char", type=float, default=0.5)
    a = ap.parse_args()
    if a.cmd == "extract":
        extract(a.min_w)
    else:
        merge(a.nrtr, a.ctc, a.min_char)


if __name__ == "__main__":
    main()
