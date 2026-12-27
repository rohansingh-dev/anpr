"""Cut the single characters out of the labelled training plates (datasets/ocr_real), so that ocr_plates.py can write new
numbers on real plates and draw plates in real lettering. Without this the reader partly remembers cars instead of reading.

  python training/cut_characters.py        # writes datasets/ocr_real/characters.bin + characters.jsonl

A plate is used only when exactly as many clean marks are found as its text has characters. Afterwards every character has to
look like the same character on other plates; a plate with two or more odd ones was read in the wrong order and is dropped.
Cells are CELL pixels high, the letters in them CAP; 0..255 = share of ink. For every plate characters.jsonl keeps where its
rows stand in the picture (letter height, base line y + dy * x, start and end of every character) and how its lettering looks
compared with the average ("style": width, boldness, slant).
"""
from __future__ import annotations

import json
import math
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
REAL = ROOT / "datasets/ocr_real"
CELL, CAP, TOP = 74, 60, 5
SAME = ("0ODQ", "1IT7", "8B", "2Z", "5S", "UV", "6G", "C6G", "4A", "MWNH", "EF", "PR", "VY", "KX")  # shapes that may be mistaken for each other


def slope(g, s):
    h, w = g.shape
    return cv2.warpAffine(g, np.float32([[1, 0, 0], [s, 1, -s * w / 2]]), (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def marks(g, dark, n, rows):
    """The n characters of a grey plate picture in reading order, or None. `dark`: dark letters on light ground.
    -> [(marks of a row, letter height, base line)], label picture, ink picture, unevenness"""
    H, W = g.shape
    q = 255 - g if dark else g
    b = cv2.threshold(q, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    _, lab, st, _ = cv2.connectedComponentsWithStats(b, connectivity=4)
    lo, hi = (.36, .88) if rows == 1 else (.18, .47)
    found = [(x, y, w, h, i) for i, (x, y, w, h, a) in enumerate(st) if i and lo * H <= h <= hi * H and .07 * h <= w <= 1.25 * h and a >= .12 * w * h and x > 0 and x + w < W]
    if len(found) < n or n < 2 * rows:
        return None
    parts = [found]
    if rows == 2:
        ys = sorted(y + h / 2 for _, y, _, h, _ in found)
        k = int(np.argmax(np.diff(ys)))
        cut = (ys[k] + ys[k + 1]) / 2
        parts = [[m for m in found if m[1] + m[3] / 2 < cut], [m for m in found if m[1] + m[3] / 2 >= cut]]
    out, uneven = [], 0.0
    for row in parts:
        if len(row) < 2:
            return None
        mh = np.median([m[3] for m in row])
        row = [m for m in row if abs(m[3] - mh) <= .14 * mh]
        if len(row) < 2:
            return None
        base = np.median([m[1] + m[3] for m in row])
        row = sorted(m for m in row if abs(m[1] + m[3] - base) <= .12 * mh)
        gaps = [b[0] - a[0] - a[2] for a, b in zip(row, row[1:])]
        if len(row) < 2 or min(gaps) < -.12 * mh or max(gaps) > 2.4 * mh:
            return None
        uneven += np.std([m[1] + m[3] for m in row]) / mh + np.std([m[3] for m in row]) / mh
        out.append((row, mh, base))
    return (out, lab, q, uneven) if sum(len(r[0]) for r in out) == n else None


def cut(im, box, text):
    """-> [(character, cell)], [row of the plate]; or None when the plate cannot be taken apart safely"""
    w, h = box[2] - box[0], box[3] - box[1]
    ox, oy = max(0, int(box[0] - .04 * w)), max(0, int(box[1] - .06 * h))
    c = im[oy:int(np.ceil(box[3] + .06 * h)), ox:int(np.ceil(box[2] + .04 * w))]
    if min(c.shape[:2]) < 14:
        return None
    best = None
    for rows in (1, 2) if 1.9 < w / h < 3.2 else ((1,) if w / h >= 2.4 else (2,)):
        k = (110 if rows == 1 else 200) / c.shape[0]
        if k > 5.5:
            continue
        g0 = cv2.resize(cv2.cvtColor(c, cv2.COLOR_BGR2GRAY), None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
        for s in (0, .06, -.06, .12, -.12, .19, -.19, .27, -.27):
            g = slope(g0, s)
            for dark in (True, False):
                m = marks(g, dark, len(text), rows)
                if m and (best is None or m[3] < best[0][3]):
                    best = (m, rows, k, s)
            if best and best[0][3] < .05 * rows:
                break
    if best is None or best[0][3] > .11 * best[1]:
        return None
    (parts, lab, q, _), rows, k, s = best
    out, place, todo = [], [], iter(text)
    for row, mh, base in parts:
        if mh / k < 11:
            return None  # letters of less than 11 pixels are too soft
        ink, top = np.median([np.percentile(q[y:y + hh, x:x + ww], 88) for x, y, ww, hh, _ in row]), int(base - mh)
        place.append(dict(h=round(mh / k, 2), y=round(oy + base / k + s * (ox + lab.shape[1] / 2 / k), 2), dy=-s, x=[[round(ox + x / k, 1), round(ox + (x + ww) / k, 1)] for x, _, ww, _, _ in row]))
        for x, y, ww, hh, i in row:
            ys, xs = slice(max(0, y - 2), y + hh + 3), slice(max(0, x - 2), x + ww + 3)
            own = cv2.dilate((lab[ys, xs] == i).astype(np.uint8), np.ones((5, 5), np.uint8))
            paper = np.percentile(q[max(0, y - 2):y + hh + 3, max(0, x - 6):x + ww + 7], 12)
            if ink - paper < 38:
                return None
            a, f = np.clip((q[ys, xs].astype(np.float32) - paper) / (ink - paper), 0, 1) * own * 255, CAP / mh
            a = cv2.resize(a, (max(3, round(a.shape[1] * f)), max(3, round(a.shape[0] * f))), interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_LINEAR)
            cell, o = np.zeros((CELL, a.shape[1] + 2), np.uint8), int(round(TOP + (ys.start - top) * f))
            y0, y1 = max(0, o), min(CELL, o + a.shape[0])
            cell[y0:y1, 1:1 + a.shape[1]] = a[y0 - o:y1 - o]
            out.append((next(todo), cell))
    return out, place


def looks(cell):
    """Width, amount of ink and slant of a character."""
    a = cell.astype(np.float32) / 255
    y, x = np.mgrid[:a.shape[0], :a.shape[1]]
    n = a.sum() + 1e-6
    my, mx = (a * y).sum() / n, (a * x).sum() / n
    return math.log(cell.shape[1]), math.log(n), float((a * (x - mx) * (y - my)).sum() / ((a * (y - my) ** 2).sum() + 1e-6))


def odd_ones(chars, plates, cells, k=9):
    """-> characters that look like something else on the other plates; those, and the least typical ones (damaged)"""
    x = np.stack([cv2.GaussianBlur(cv2.resize(c, (20, 26), interpolation=cv2.INTER_AREA), (0, 0), 1.0).ravel() for c in cells]).astype(np.float32)
    x = np.c_[(x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-3) / np.sqrt(x.shape[1]), .8 * np.array([[c.shape[1] / CAP] for c in cells], np.float32)]
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    chars, plates, bad, typical = np.array(chars), np.array(plates), np.zeros(len(cells), bool), np.zeros(len(cells))
    for i in range(0, len(x), 1024):
        s = x[i:i + 1024] @ x.T
        s[plates[i:i + 1024, None] == plates[None]] = -9
        for j, near in enumerate(np.argpartition(-s, k, 1)[:, :k]):
            c = chars[i + j]
            like = set(c).union(*(g for g in SAME if c in g))
            votes = Counter(chars[near])
            bad[i + j] = votes[c] < 2 if votes.most_common(1)[0][0] in like else True
            typical[i + j] = np.sort(s[j][chars == c])[-6:].mean()
    poor = bad.copy()
    for c in set(chars):
        good = (chars == c) & ~bad
        if good.sum() > 40:
            poor |= good & (typical < np.percentile(typical[good], 5))
    return bad, poor


def _job(d):
    data = np.memmap(REAL / "pictures.bin", np.uint8, "r")
    return cut(cv2.imdecode(np.asarray(data[d["at"]:d["at"] + d["size"]]), cv2.IMREAD_COLOR), d["box"], d["text"])


def main():
    t0 = time.time()
    rows = [d for d in map(json.loads, open(REAL / "labels.jsonl", encoding="utf-8")) if d["split"] == "train" and d["text"] and d["sure"]]
    with ProcessPoolExecutor(6) as ex:
        got = [(d, r) for d, r in zip(rows, ex.map(_job, rows, chunksize=24)) if r]
    flat = [(c, d["text"], cell) for d, (cells, _) in got for c, cell in cells]
    bad, poor = odd_ones(*zip(*flat))
    look, chars = np.array([looks(c) for _, _, c in flat]), np.array([c for c, _, _ in flat])
    for c in set(chars):  # compared with the same character on other plates
        look[chars == c] -= np.median(look[(chars == c) & (~bad | bad[chars == c].all())], 0)
    look /= look[~bad].std(0)
    n, at, kept, i = Counter(), 0, Counter(), 0
    with open(REAL / "characters.bin", "wb") as fb, open(REAL / "characters.jsonl", "w", encoding="utf-8") as fl:
        for d, (cells, place) in got:
            wrong, odd, style = bad[i:i + len(cells)], poor[i:i + len(cells)], look[i:i + len(cells)]
            i += len(cells)
            n["odd characters"] += int(odd.sum())
            if wrong.sum() >= 2 or odd.all():
                n["plates dropped"] += 1
                continue
            row = []
            for (c, a), o in zip(cells, odd):
                row.append([c, -1, 0] if o else [c, at, a.shape[1]])
                if not o:
                    fb.write(a.tobytes())
                    at += a.size
                    kept[c] += 1
            fl.write(json.dumps(dict(plate=d["text"], src=d["src"], picture=d["at"], style=[round(float(v), 3) for v in style[~odd].mean(0)], rows=place, cells=row)) + "\n")
            n["plates kept"] += 1
    print(f"{len(rows)} plates, {len(got)} taken apart; {dict(n)}; {sum(kept.values())} characters, fewest: {sorted(kept.items(), key=lambda x: x[1])[:9]} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    sys.exit(main())
