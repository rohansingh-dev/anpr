"""Read the hard night plates of our own camera (never trained on).   python training/eval_ocr_own.py dev|test name=file.onnx ..."""
import json
import sys

import cv2
import numpy as np
from train_plate_ocr_lite import P, decode, is_valid_indian_plate, onnx_reader, server_tile

D = P.ROOT / "datasets/ocr_own"
SAME = lambda a, b: len(a) == len(b) and all(x == y or y == "?" for x, y in zip(a, b))


def main():
    rows = [d for d in map(json.loads, open(D / "labels.jsonl", encoding="utf-8")) if d["split"] == sys.argv[1]]
    data = np.memmap(D / "pictures.bin", np.uint8, "r")
    pic = lambda d: cv2.imdecode(np.asarray(data[d["at"]:d["at"] + d["size"]]), cv2.IMREAD_COLOR)
    hard, over = ([d for d in rows if d["src"] == s] for s in ("own-hard", "overlay"))
    tiles = [np.stack([server_tile(pic(d), d["box"]) for d in L]).transpose(0, 3, 1, 2).astype(np.float32) / 255 if L else None for L in (hard, over)]
    one = [(d["box"][2] - d["box"][0]) / (d["box"][3] - d["box"][1]) > 4.2 for d in hard]
    for spec in sys.argv[2:]:
        name, path = spec.split("=", 1)
        run = onnx_reader(path)
        reads = [decode(p) for p in run(tiles[0])]
        ok = [SAME(r[0], d["text"]) for r, d in zip(reads, hard)]
        acc = [is_valid_indian_plate(r[0]) and r[1] >= .5 and r[2] >= .65 for r in reads]
        print(f"{name:12} right {sum(ok)}/{len(ok)}; long thin plates {sum(o for o, t in zip(ok, one) if t)}/{sum(one)}; accepted {sum(acc)}, of these wrong "
              f"{[(r[0], d['text']) for r, d, o, a in zip(reads, hard, ok, acc) if a and not o]}", end="")
        if over:
            q = [decode(p) for p in run(tiles[1])]
            print(f"; date text: {sum(bool(r[0]) for r in q)} of {len(q)} get letters, {sum(is_valid_indian_plate(r[0]) and r[2] >= .65 for r in q)} accepted", end="")
        print()


if __name__ == "__main__":
    main()
