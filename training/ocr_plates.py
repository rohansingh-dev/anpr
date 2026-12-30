"""Training pictures for the plate reader.

Real plates       datasets/ocr_real: plate + margin, the plate box and the text ("?" = character nobody could read, "" = no
                  readable text: the reader must stay silent)
Rewritten plates  a real plate whose number was painted over and replaced by another one in letters from real plates
                  (cut_characters.py). The same car never shows the same number twice: the reader has to read.
Drawn plates      every Indian layout (one or two rows, HSRP, painted, old, BH, temporary) in many fonts, in real letters
                  and in many colours. They add the layouts and lettering that the real plates lack.
All go through camera(): tilt, distance, blur, light, noise, JPEG and at the end the same stretch() as in the server.

`python training/ocr_plates.py --look OUT.png` draws examples.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from multiprocessing import get_context, shared_memory
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
REAL = ROOT / "datasets/ocr_real"
H, W, SLOTS = 96, 192, 14  # the server reads the input size from the model file
CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
IGNORE = -100  # a character that nobody could read: no loss there
FONT_DIR = Path("C:/Windows/Fonts")
# weight, files. The first group looks like the embossed standard plate (HSRP).
FONTS = ((38, ("bahnschrift.ttf|SemiBold SemiCondensed", "bahnschrift.ttf|Bold SemiCondensed", "bahnschrift.ttf|SemiBold Condensed", "bahnschrift.ttf|Bold Condensed",
               "bahnschrift.ttf|SemiBold", "bahnschrift.ttf|Bold", "bahnschrift.ttf|SemiCondensed", "bahnschrift.ttf|Regular")),
         (40, ("arialbd.ttf", "arial.ttf", "ARIALNB.TTF", "ARIALN.TTF", "ariblk.ttf", "calibrib.ttf", "tahomabd.ttf", "tahoma.ttf", "verdanab.ttf", "verdana.ttf", "trebucbd.ttf",
               "seguisb.ttf", "segoeuib.ttf", "FRADM.TTF", "FRADMCN.TTF", "FRAMDCN.TTF", "framd.ttf", "FRAHV.TTF", "GILB____.TTF", "GILC____.TTF", "GOTHICB.TTF", "micross.ttf",
               "HPSimplified_Rg.ttf", "DUBAI-BOLD.TTF", "DUBAI-MEDIUM.TTF", "corbelb.ttf", "Candarab.ttf", "malgunbd.ttf", "TCB_____.TTF", "LSANSD.TTF", "ERASDEMI.TTF", "REFSAN.TTF")),
         (10, ("impact.ttf", "HATTEN.TTF", "AGENCYB.TTF", "TCCB____.TTF", "TCCEB.TTF", "BRLNSDB.TTF", "ARLRDBD.TTF", "COPRGTB.TTF", "consolab.ttf", "lucon.ttf", "OCRAEXT.TTF")),
         (8, ("timesbd.ttf", "georgiab.ttf", "BOOKOSB.TTF", "cambriab.ttf", "ROCKB.TTF", "ROCK.TTF", "SCHLBKB.TTF", "palab.ttf", "courbd.ttf", "CALISTB.TTF")),
         (4, ("arialbi.ttf", "verdanaz.ttf", "trebucbi.ttf", "calibriz.ttf", "comicbd.ttf", "segoeprb.ttf")))
STATES = "AP AR AS BR CG CH DD DL DN GA GJ HP HR JH JK KA KL LA LD MH ML MN MP MZ NL OD OR PB PY RJ SK TG TN TR TS UK UP WB AN".split()
COMMON = "MH DL KA TN UP GJ HR RJ WB KL AP TS TG PB MP BR".split()
LETTERS = "ABCDEFGHJKLMNPQRSTUVWXYZ"  # I and O are not given out
ANY = "0123456789" + LETTERS
# weight, plate colour, ink colour (RGB)
COLOURS = ((58, (236, 236, 232), (22, 22, 24)), (22, (238, 184, 24), (20, 20, 20)), (6, (30, 130, 70), (240, 240, 235)), (2, (30, 130, 70), (240, 200, 40)),
           (5, (22, 22, 24), (238, 190, 30)), (3, (22, 22, 24), (235, 235, 235)), (2, (236, 236, 232), (190, 30, 30)), (1, (190, 30, 30), (240, 240, 240)), (1, (40, 90, 170), (240, 240, 240)))
PARTS = (.32, .30, .25, .13)  # real, rewritten, drawn, nothing to read
SMALL = ("IND", "INDIA", "GUJARAT", "KARNATAKA", "MARUTI SUZUKI", "HYUNDAI", "BAJAJ", "HERO", "TVS", "HONDA", "MOTORS", "AUTO", "WWW.CARS.IN", "TAXI", "POLICE", "GOVT", "ON DUTY", "SPEED 40")


def stretch(c, h=H, w=W):
    """Nearly the server's stretch_tensor_area, and faster: averaged when the crop is wider than the target, else bilinear.
    (For tests: server_crop in train_plate_ocr_lite.py, which is exact.)"""
    if c.shape[1] <= w:
        return cv2.resize(c, (w, h), interpolation=cv2.INTER_LINEAR)
    c = cv2.resize(c, (w, c.shape[0]), interpolation=cv2.INTER_AREA)
    return cv2.resize(c, (w, h), interpolation=cv2.INTER_AREA if c.shape[0] > h else cv2.INTER_NEAREST_EXACT)


def encode(text: str) -> np.ndarray:
    v = np.zeros(SLOTS, np.int64)
    for i, c in enumerate(text[:SLOTS]):
        v[i] = IGNORE if c == "?" else CHARS.index(c) + 1
    return v


_sheet = []


def noise(r, h, w, c=3):
    """Normal noise, cut out of a prepared sheet: that is much faster than new numbers for every picture."""
    if not _sheet:
        _sheet.append(np.random.default_rng(0).standard_normal((900, 1400, 3)).astype(np.float32))
    s = _sheet[0]
    if h >= s.shape[0] or w >= s.shape[1]:
        return np.random.normal(0, 1, (h, w, c)).astype(np.float32)
    y, x = r.randrange(s.shape[0] - h), r.randrange(s.shape[1] - w)
    return s[y:y + h, x:x + w, :c]


def warp(im, src, dst, size, bend=True):
    """Move the corners `src` to `dst`; without `bend` only turned, scaled and sheared, which is three times faster."""
    if bend:
        return cv2.warpPerspective(im, cv2.getPerspectiveTransform(src, dst), size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return cv2.warpAffine(im, cv2.getAffineTransform(src[:3], dst[:3]), size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def pick(r: random.Random, table):
    return r.choices(table, weights=[t[0] for t in table])[0]


def number(r: random.Random) -> list:
    """Groups of characters as they stand on a plate."""
    digits, letters = (lambda n: "".join(r.choice("0123456789") for _ in range(n))), (lambda n: "".join(r.choice(LETTERS) for _ in range(n)))
    st, k = r.choice(COMMON if r.random() < .5 else STATES), r.random()
    dist = f"{r.randint(1, 60) if r.random() < .8 else r.randint(1, 99):02d}"
    if k < .09:  # any characters: the reader has to look, not to guess from the pattern
        return ["".join(r.choice(ANY) for _ in range(r.randint(1, 4))) for _ in range(r.randint(2, 4))]
    if k < .14:
        return [f"{r.randint(20, 26)}", "BH", digits(4), letters(r.randint(1, 2))]
    if k < .16:
        return [st, dist, "TC", digits(r.randint(2, 4))]
    if k < .24:  # Delhi: the first letter is the kind of vehicle; G (goods) came out as 6 while only C, S, R, L and P were practised
        kind = r.choice("CSRLP") if r.random() < .4 else r.choice("ZVTGGGMEKNYFAHWBQ")
        return ["DL", str(r.randint(1, 16) if r.random() < .5 else 1), kind + letters(r.choices((0, 1, 2), (.1, .5, .4))[0]), digits(4)]
    if k < .28:
        return [st, str(r.randint(1, 9)), letters(r.randint(1, 2)), digits(4)]
    if k < .30:
        return [st, dist, digits(4)]
    no = digits(4) if r.random() < .92 else str(r.randint(1, 999))
    return [st, dist, letters(r.choices((1, 2, 3), (.2, .72, .08))[0]), no]


class Glyphs:
    """Every character of every font, drawn once."""

    def __init__(self):
        from PIL import Image, ImageDraw, ImageFont
        self.table = []
        for weight, files in FONTS:
            fonts = []
            for f in files:
                name, _, var = f.partition("|")
                if not (FONT_DIR / name).exists():
                    continue
                font = ImageFont.truetype(str(FONT_DIR / name), 60)
                if var:
                    try:
                        font.set_variation_by_name(var)
                    except (OSError, ValueError):
                        continue
                top, bottom = font.getbbox("H")[1], font.getbbox("H")[3]
                cell = {}
                for c in CHARS + ".-":
                    w = max(4, int(math.ceil(font.getlength(c))) + 6)
                    im = Image.new("L", (w, bottom - top + 14), 0)
                    ImageDraw.Draw(im).text((3, 5 - top), c, fill=255, font=font)
                    cell[c] = np.asarray(im)
                fonts.append(cell)
            if fonts:
                self.table.append((weight, fonts))
        if not self.table:
            raise SystemExit(f"no fonts found in {FONT_DIR}")

    @staticmethod
    def row(cell, groups, gap, space, sep) -> np.ndarray:
        """One row of characters as a mask; `gap` between characters and `space` between groups in parts of the letter height."""
        h = cell["-"].shape[0]
        parts = []
        for i, g in enumerate(groups):
            if i:
                w = max(1, int(h * space))
                parts.append(np.zeros((h, w), np.uint8))
                if sep:
                    parts += [cell[sep], np.zeros((h, w), np.uint8)]
            for c in g:
                parts.append(cell[c])
                if gap > 0:
                    parts.append(np.zeros((h, max(1, int(h * gap))), np.uint8))
        return np.hstack(parts)


class Letters:
    """Characters of real plates, see cut_characters.py."""

    CELL, CAP, TOP = 74, 60, 5

    def __init__(self, real: Path):
        self.mem = np.memmap(real / "characters.bin", np.uint8, "r")
        self.plates = [json.loads(line) for line in open(real / "characters.jsonl", encoding="utf-8")]
        by = {}
        for p in self.plates:
            for c, at, w in p["cells"]:
                if at >= 0:
                    by.setdefault(c, []).append((at, w, p["style"]))
        self.by = {c: ([x[:2] for x in v], np.array([x[2] for x in v], np.float32)) for c, v in by.items()}
        self.marks = {c: np.zeros((self.CELL, w), np.uint8) for c, w in ((".", 16), ("-", 30))}
        self.marks["."][self.TOP + self.CAP - 12:self.TOP + self.CAP, 2:14] = 255
        self.marks["-"][self.TOP + 26:self.TOP + 34, 2:28] = 255

    def take(self, r, c, style):
        """The character from a plate with lettering like `style`."""
        if c in self.marks:
            return self.marks[c]
        places, styles = self.by.get(c) or self.by[{"O": "0", "I": "1"}[c]]
        near, k = ((styles - style) ** 2).sum(1), min(12, len(places))
        at, w = places[r.choice(np.argpartition(near, k - 1)[:k])]
        return np.asarray(self.mem[at:at + self.CELL * w]).reshape(self.CELL, w)

    def font(self, r):
        """Something like a font: the characters of real plates that look alike."""
        take, style = self.take, np.array(r.choice(self.plates)["style"], np.float32)
        return type("Font", (), {"__getitem__": lambda _, c: take(r, c, style)})()


def renumber(r, old: str) -> str:
    """Another number of the same pattern: letters stay letters, digits stay digits; one time in eight anything goes."""
    if r.random() < .125:
        return "".join(r.choice(ANY) for _ in old)
    new = "".join(r.choice("0123456789" if c.isdigit() else LETTERS) for c in old)
    return (r.choice(COMMON if r.random() < .5 else STATES) + new[2:]) if old[:2] in STATES and r.random() < .75 else new


def rewrite(r, im, plate, letters: Letters):
    """Paint over the number of a real plate and write another one in its place. -> picture, text"""
    text, style = renumber(r, plate["plate"]), np.array(plate["style"], np.float32)
    big = max(row["h"] for row in plate["rows"])
    line = lambda row, v: row["y"] + row["dy"] * v
    ends = [(row, v) for row in plate["rows"] for v in (row["x"][0][0], row["x"][-1][1])]
    left, right = max(0, int(min(v for _, v in ends) - 1.1 * big)), min(im.shape[1], int(max(v for _, v in ends) + 1.1 * big))
    top, bottom = max(0, int(min(line(*e) - e[0]["h"] for e in ends) - .4 * big)), min(im.shape[0], int(max(line(*e) for e in ends) + .4 * big))
    part = im[top:bottom, left:right]  # only the lettering and a little around it
    hh, ww = part.shape[:2]
    new, old, i = np.zeros((hh, ww), np.uint8), np.zeros((hh, ww), np.uint8), 0
    for row in plate["rows"]:
        h, x, n = row["h"], row["x"], len(row["x"])
        cells = [letters.take(r, c, style) for c in text[i:i + n]]
        i, k = i + n, h / letters.CAP
        parts = [cells[0]]
        for c, a, b in zip(cells[1:], x, x[1:]):
            parts += [np.zeros((letters.CELL, max(0, round((b[0] - a[1]) / k) - 2)), np.uint8), c]
        strip, x1, x2 = np.hstack(parts), x[0][0], x[-1][1]
        f = min(1.18, max(.85, (x2 - x1) / (strip.shape[1] * k)))  # as wide as the old row, but no odd letters
        fit = min(1.0, 1.5 * k)  # shrink with averaging first, then place it exactly
        strip = cv2.resize(strip, None, fx=fit, fy=fit, interpolation=cv2.INTER_AREA) if fit < 1 else strip
        kx, ky, x0 = f * k / fit, k / fit, (x1 + x2 - strip.shape[1] * f * k / fit) / 2
        M = np.float32([[kx, 0, x0 - left], [row["dy"] * kx, ky, line(row, x0) - (letters.TOP + letters.CAP) * k - top]])
        new = np.maximum(new, cv2.warpAffine(strip, M, (ww, hh), flags=cv2.INTER_LINEAR))
        m = .13 * h
        area = [[x1 - m, line(row, x1) - h - m], [x2 + m, line(row, x2) - h - m], [x2 + m, line(row, x2) + m], [x1 - m, line(row, x1) + m]]
        cv2.fillPoly(old, [np.int32(np.float32(area) - (left, top))], 255)
    soft = cv2.GaussianBlur(part, (5, 5), .8)
    size, ys, xs = int(big * .55) | 1, *np.nonzero(old)
    ys, xs = ys[::max(1, len(ys) // 1500)], xs[::max(1, len(xs) // 1500)]  # enough pixels to know paper and ink
    v = soft[ys, xs] @ np.float32([.299, .587, .114])
    low, mid, high = np.percentile(v, (4, 50, 96))
    dark = high - mid <= mid - low  # there is more paper than ink
    paper = cv2.morphologyEx(soft, cv2.MORPH_CLOSE if dark else cv2.MORPH_OPEN, np.ones((size, size), np.uint8), borderType=cv2.BORDER_REPLICATE)
    paper = cv2.blur(paper, (max(3, int(.3 * big) | 1),) * 2)
    a, b = part[ys, xs].astype(np.float32), paper[ys, xs].astype(np.float32)
    away = np.abs(a - b).sum(1)
    plain, inked = away <= np.percentile(away, 35), away >= np.percentile(away, 90)
    grain = max(.5, min(6.0, float((a - b)[plain].std())))
    under = paper + (a - b)[plain].mean(0) + noise(r, hh, ww, 1) * grain
    m = cv2.GaussianBlur(old, (0, 0), 1.0)[..., None] * np.float32(1 / 255)
    under = part * (1 - m) + under * m
    m = new[..., None] * np.float32(r.uniform(.88, 1.0) / 255)
    out = im.copy()
    out[top:bottom, left:right] = np.clip(under * (1 - m) + a[inked].mean(0) * m, 0, 255)
    return out, text


def draw_plate(r: random.Random, g: Glyphs, letters: Letters | None = None):
    """-> picture of the plate (RGB), text"""
    groups = number(r)
    real = letters is not None and r.random() < .5
    cell = letters.font(r) if real else r.choice(pick(r, g.table)[1])
    _, paper, ink = pick(r, COLOURS)
    two = r.random() < .48
    gap, space, sep = r.uniform(.05, .22) if real else max(0, r.gauss(.02, .05)), r.choice((.02, .05, .15, .3, .45)), r.choice(".-") if r.random() < .13 else ""
    if two and len(groups) > 2:
        cut = r.choices((2, 3 if len(groups) > 3 else 2), (.75, .25))[0]
        rows = [groups[:cut], groups[cut:]]
        if r.random() < .06 and len(groups[2]) == 2:  # "MH47A / V6753"
            rows = [groups[:2] + [groups[2][0]], [groups[2][1]] + groups[3:]]
    else:
        rows, two = [groups], False
    masks = [g.row(cell, x, gap, space, sep) for x in rows]
    ph = r.randint(76, 98) if two else r.randint(48, 64)  # the tile shows a plate about 70 pixels high
    cap = r.uniform(.27, .38) if two else r.uniform(.48, .74)
    sizes = [cap * ph * (r.uniform(1.0, 1.25) if i and r.random() < .3 else 1.0) for i in range(len(rows))]
    sx = r.uniform(.72, 1.12)
    masks = [cv2.resize(m, (max(6, int(m.shape[1] * s / m.shape[0] * 1.3 * sx)), max(5, int(s * 1.3))), interpolation=cv2.INTER_AREA) for m, s in zip(masks, sizes)]
    strip = int(ph * r.uniform(.14, .30)) if r.random() < .45 else 0
    margin = max(2, int(ph * r.uniform(.04, .30)))
    tw = max(m.shape[1] for m in masks)
    pw = tw + strip + 2 * margin
    lo, hi = (1.15, 2.7) if two else (2.7, 6.8)
    if pw < lo * ph:
        pw = int(lo * ph * r.uniform(1, 1.15))
    elif pw > hi * ph:
        k = (hi * ph - strip - 2 * margin) / tw
        masks = [cv2.resize(m, (max(6, int(m.shape[1] * k)), m.shape[0]), interpolation=cv2.INTER_AREA) for m in masks]
        pw = int(hi * ph)
    mask = np.zeros((ph, pw), np.float32)
    total = sum(m.shape[0] for m in masks)
    free = max(0, ph - total)
    y = int(free * r.uniform(.3, .6)) if not two else int(free * r.uniform(.15, .35))
    centred = r.random() < .75
    for i, m in enumerate(masks):
        x = strip + (max(0, (pw - strip - m.shape[1]) // 2) if centred else margin)
        x, h, w = min(x, max(0, pw - m.shape[1])), min(m.shape[0], ph - y), min(m.shape[1], pw)
        if h > 0:
            mask[y:y + h, x:x + w] = np.maximum(mask[y:y + h, x:x + w], m[:h, :w] / 255.0)
        y += m.shape[0] + (int(free * r.uniform(.2, .5)) if two else 0)
    if r.random() < .15:  # bolder or thinner paint
        k = np.ones((2, 2), np.uint8)
        mask = cv2.dilate(mask, k) if r.random() < .5 else cv2.erode(mask, k)
    jitter = lambda c, s: np.clip(np.array(c, np.float32) + np.random.normal(0, s, 3), 0, 255)
    im = np.empty((ph, pw, 3), np.float32)
    im[:] = jitter(paper, 12)
    if strip:  # hologram and IND
        s = int(strip * .7)
        x, yy = max(1, strip // 6), int(ph * r.uniform(.12, .3))
        im[yy:yy + s, x:x + s] = jitter((150, 160, 190), 30)
        cv2.putText(im, "IND", (x, min(ph - 3, yy + s + int(ph * .22))), cv2.FONT_HERSHEY_SIMPLEX, strip / 62, (40, 60, 150), 1, cv2.LINE_AA)
    if r.random() < .55:  # border
        d, t = r.randint(1, max(1, ph // 24)), r.randint(1, 2)
        cv2.rectangle(im, (d, d), (pw - 1 - d, ph - 1 - d), tuple(float(v) for v in jitter(ink, 15)), t, cv2.LINE_AA)
    if r.random() < .12:  # small lettering that does not belong to the number
        cv2.putText(im, r.choice(SMALL), (int(pw * r.uniform(.05, .5)), ph - 3 if r.random() < .8 else int(ph * .12)), cv2.FONT_HERSHEY_SIMPLEX, ph / 300, tuple(float(v) for v in jitter(ink, 40)), 1, cv2.LINE_AA)
    if r.random() < .4:  # bolts
        for bx in (.2, .8) if r.random() < .7 else (.1, .5, .9):
            cv2.circle(im, (int(pw * bx), int(ph * r.uniform(.06, .2))), r.randint(1, max(2, ph // 26)), tuple(float(v) for v in jitter((90, 90, 90), 60)), -1, cv2.LINE_AA)
    m = mask[..., None] * r.uniform(.82, 1.0)
    im = im * (1 - m) + jitter(ink, 10) * m
    if r.random() < .5:  # dirt and uneven light
        n = cv2.resize(np.random.normal(0, 1, (r.randint(2, 5), r.randint(3, 9))).astype(np.float32), (pw, ph), interpolation=cv2.INTER_CUBIC)
        im *= (1 + r.uniform(.03, .16) * n)[..., None]
    return np.clip(im, 0, 255).astype(np.uint8), "".join("".join(x) for x in rows)


def quad(r, w, h, turn, shear, corner):
    """Corners of a w x h plate after a turn, a shear and a change of view."""
    a, s = math.radians(r.gauss(0, turn)), r.gauss(0, shear)
    p = np.float32([[-w / 2, -h / 2], [w / 2, -h / 2], [w / 2, h / 2], [-w / 2, h / 2]])
    p[:, 1] += p[:, 0] * s * h / w
    p = p @ np.float32([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]])
    return p + np.float32([[r.gauss(0, corner * w), r.gauss(0, corner * h)] for _ in range(4)])


def aslant(r, w, h):
    """Corners of a w x h plate seen from the side: its rows rise or fall and its letters lean."""
    a = math.radians(r.choice((-1, 1)) * r.uniform(5, 26))
    b = a * r.uniform(-.4, 1.0) + math.radians(r.gauss(0, 4))
    x, y = np.float32([math.cos(a), math.sin(a)]), np.float32([-math.sin(b), math.cos(b)]) * r.uniform(.8, 1.1)
    return np.float32([i * w / 2 * x + j * h / 2 * y for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))]) + np.float32([[r.gauss(0, .02 * w), r.gauss(0, .03 * h)] for _ in range(4)])


def turned(r, im, box):
    """The picture with the plate aslant, and the box that a detector would draw then."""
    w, h, cx, cy = box[2] - box[0], box[3] - box[1], (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    q = aslant(r, w, h)
    lo, hi = q.min(0), q.max(0)
    mx, my = .33 * (hi[0] - lo[0]), .42 * (hi[1] - lo[1])
    q = q - lo + np.float32([mx, my])
    size = int(math.ceil(hi[0] - lo[0] + 2 * mx)), int(math.ceil(hi[1] - lo[1] + 2 * my))
    return warp(im, np.float32([[box[0], box[1]], [box[2], box[1]], [box[2], box[3]], [box[0], box[3]]]), q, size, r.random() < .6), (*q.min(0), *q.max(0))


def stream(r, x):
    """What a security camera's video does to a small plate: noise removal smears it, sharpening draws halos around the
    letters, and strong compression leaves blocks and ripples."""
    k = r.random()
    if k < .35:
        x = cv2.medianBlur(x, 3)
    elif k < .8:
        x = cv2.bilateralFilter(x, 5, r.uniform(20, 70), r.uniform(1, 2.5))
    a = r.uniform(.6, 3.2)
    x = cv2.addWeighted(x, 1 + a, cv2.GaussianBlur(x, (0, 0), r.uniform(.7, 1.7)), -a, 0)
    for _ in range(1 if r.random() < .6 else 2):  # two times: frames are predicted from frames
        dx = r.randint(0, 7)  # the blocks do not start at the plate
        y = cv2.copyMakeBorder(x, dx, 0, dx, 0, cv2.BORDER_REPLICATE)
        x = cv2.imdecode(cv2.imencode(".jpg", y, [cv2.IMWRITE_JPEG_QUALITY, r.randint(10, 45)])[1], cv2.IMREAD_COLOR)[dx:, dx:]
    return x


def camera(r, im, box, chars, tilt=1.0, small=.6):
    """Cut the plate like the detector and the server do, after the picture went through a camera. `chars`: characters in the longest row.
    -> tile H x W RGB, pixels per character"""
    bw, bh = box[2] - box[0], box[3] - box[1]
    ex = [np.clip(r.gauss(.12, .045), 0, .32) for _ in range(2)]
    ey = [np.clip(r.gauss(.18, .07), 0, .4) for _ in range(2)]
    x1, x2, y1, y2 = box[0] - ex[0] * bw, box[2] + ex[1] * bw, box[1] - ey[0] * bh, box[3] + ey[1] * bh
    cw, ch = x2 - x1, y2 - y1
    q = quad(r, cw, ch, 3.0 * tilt, .10 * tilt, .018 * tilt) + np.float32([(x1 + x2) / 2, (y1 + y2) / 2])
    w0, h0 = max(12, int(round(cw))), max(8, int(round(ch)))
    k = 1.0
    if r.random() < small:  # farther away: pixels per character, few to many
        k = min(1.0, math.exp(r.uniform(math.log(2.6), math.log(16))) * chars / max(bw, 1))
    over = min(1.0, max(k * 2, 260 / w0))  # no need to warp more pixels than the tile can show
    wa, ha = max(12, int(w0 * over)), max(8, int(h0 * over))
    x = warp(im, q, np.float32([[0, 0], [wa, 0], [wa, ha], [0, ha]]), (wa, ha), r.random() < .5)
    w, h = max(12, int(round(w0 * k))), max(8, int(round(h0 * k)))
    if (w, h) != (wa, ha):
        x = cv2.resize(x, (w, h), interpolation=cv2.INTER_AREA if w < wa else cv2.INTER_LINEAR)
    pitch = w / cw * bw / chars
    s = w / 60  # one step of blur is a part of the plate, not a fixed number of pixels, when the plate is large
    if r.random() < .55:
        x = cv2.GaussianBlur(x, (0, 0), r.uniform(.25, .75) * (max(1, min(3, s)) if r.random() < .5 else 1))
    if r.random() < .16:
        n = r.choice((3, 3, 5)) if w < 120 else r.choice((3, 5, 7, 9))
        kern = np.zeros((n, n), np.float32)
        cv2.line(kern, (0, n // 2 + r.randint(-1, 1)), (n - 1, n // 2), 1, 1) if r.random() < .7 else cv2.line(kern, (n // 2, 0), (n // 2, n - 1), 1, 1)
        x = cv2.filter2D(x, -1, kern / max(kern.sum(), 1), borderType=cv2.BORDER_REPLICATE)
    y = x.astype(np.float32)
    if r.random() < .3:  # shadow or glare on one side
        g = np.linspace(r.uniform(.45, 1), r.uniform(.8, 1.35), w, dtype=np.float32)
        y *= g[None, :, None] if r.random() < .6 else np.linspace(r.uniform(.55, 1), r.uniform(.8, 1.3), h, dtype=np.float32)[:, None, None]
    c, m = r.uniform(.35, 1.35), float(y.mean())
    y = (y - m) * c + m * r.uniform(.45, 1.35) + r.uniform(-12, 12)
    if r.random() < .13:  # a reflection washes out a letter or two
        g = [np.exp(-((np.arange(n, dtype=np.float32) - r.uniform(.12, .88) * n) / (r.uniform(.05, .16) * w)) ** 2 / 2) for n in (h, w)]
        y += (np.float32(r.uniform(190, 250)) - y) * (np.outer(*g) * r.uniform(.35, .85))[..., None].astype(np.float32)
    if r.random() < .10:  # the light of the vehicle itself bleaches the upper or lower part, the letters nearly go under
        edge, soft = r.uniform(.15, .6) * h, r.uniform(.04, .22) * h
        a = 1 / (1 + np.exp((np.arange(h, dtype=np.float32) - edge) / max(soft, .5)))
        a = (a if r.random() < .85 else a[::-1]) * r.uniform(.5, .97)
        side = np.exp(-((np.arange(w, dtype=np.float32) - r.uniform(.1, .9) * w) / (r.uniform(.25, 1.2) * w)) ** 2 / 2)
        y += (np.float32(r.uniform(215, 255)) - y) * np.outer(a, side)[..., None].astype(np.float32)
    if r.random() < .5:
        y *= np.float32([r.uniform(.86, 1.14) for _ in range(3)])
    if r.random() < .2:
        y[:] = (y @ np.float32([.299, .587, .114]))[..., None]
    if r.random() < .6:
        y += noise(r, h, w, 1 if r.random() < .5 else 3) * r.uniform(1, 11)
    x = np.clip(y, 0, 255).astype(np.uint8)
    if r.random() < .06:  # white and black specks
        n = max(1, int(w * h * r.uniform(.002, .03)))
        x[np.random.randint(0, h, n), np.random.randint(0, w, n)] = np.random.choice((0, 255, 255), n)[:, None]
    if r.random() < .36 and w <= 230:
        x = stream(r, x)
    else:
        if r.random() < .3:  # sharpening by the camera
            x = cv2.addWeighted(x, 1.7, cv2.GaussianBlur(x, (0, 0), 1.0), -.7, 0)
        if r.random() < .75:
            x = cv2.imdecode(cv2.imencode(".jpg", x, [cv2.IMWRITE_JPEG_QUALITY, r.randint(28, 95)])[1], cv2.IMREAD_COLOR)
    return stretch(x), pitch


def rows_of(box) -> int:
    return 1 if (box[2] - box[0]) / max(1, box[3] - box[1]) >= 2.4 else 2


class Maker:
    """Endless training pictures. `parts`: share of real, rewritten and drawn plates, and of pictures without readable text."""

    def __init__(self, seed: int, parts=PARTS, real: Path = REAL):
        self.r, self.parts = random.Random(seed), parts
        np.random.seed(seed % (1 << 31))
        cv2.setNumThreads(1)
        rows = [d for d in map(json.loads, open(real / "labels.jsonl", encoding="utf-8")) if d["split"] == "train"]
        self.bytes = np.memmap(real / "pictures.bin", np.uint8, "r")
        self.plates, self.silent = [d for d in rows if d["text"]], [d for d in rows if not d["text"]]
        self.cum = self.shares(self.plates)
        self.glyphs = Glyphs()
        self.letters = Letters(real) if (real / "characters.jsonl").exists() else None
        if self.letters:
            at = {d["at"]: d for d in self.plates}
            self.known = [(at[p["picture"]], p) for p in self.letters.plates]
            self.known_cum = self.shares([d for d, _ in self.known])
        else:
            self.parts = (parts[0] + parts[1], 0, *parts[2:])
        self.kept = {"rewritten": [], "drawn": []}

    def twice(self, kind, make):
        """Rewriting and drawing take longest, so each of these plates goes through camera() about two times, far apart."""
        r, kept = self.r, self.kept[kind]
        if len(kept) >= 150 and r.random() < .5:
            return r.choice(kept)
        new = make()
        if len(kept) < 150:
            kept.append(new)
        else:
            kept[r.randrange(150)] = new
        return new

    @staticmethod
    def shares(plates):
        """Many pictures of one car, or one source, must not dominate; two-row plates (bikes, autos, trucks) and plates seen
        from the side are as frequent as flat ones."""
        count, src = {}, {}
        for d in plates:
            count[d["text"]] = count.get(d["text"], 0) + 1
        w = [count[d["text"]] ** -.6 * (d["text"].count("?") * -.08 + 1) for d in plates]
        for d, v in zip(plates, w):
            src[d["src"]] = src.get(d["src"], 0) + v
        w = np.array([v / src[d["src"]] ** .5 for d, v in zip(plates, w)])
        high = np.array([d["box"][2] - d["box"][0] < 2.4 * (d["box"][3] - d["box"][1]) for d in plates])
        if high.any() and not high.all():
            w[high] *= min(2.5, max(1.0, w[~high].sum() / w[high].sum()))
        w = np.minimum(w, 4 * w.mean()) * [2 if d["src"] == "own-hard" else 1 for d in plates]  # what the reader failed on
        cum = np.cumsum(w)
        return cum / cum[-1]

    def picture(self, d):
        return cv2.cvtColor(cv2.imdecode(self.bytes[d["at"]:d["at"] + d["size"]], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)

    def drawn(self):
        r = self.r
        p, text = draw_plate(r, self.glyphs, self.letters)
        h, w = p.shape[:2]
        q = aslant(r, w, h) if r.random() < .3 else quad(r, w, h, 5.0, .16, .02)
        lo, hi = q.min(0), q.max(0)
        mx, my = .33 * (hi[0] - lo[0]), .42 * (hi[1] - lo[1])
        cw, ch = int(hi[0] - lo[0] + 2 * mx), int(hi[1] - lo[1] + 2 * my)
        q = q - lo + np.float32([mx, my])
        b = self.picture(r.choice(self.silent if self.silent and r.random() < .8 else self.plates))
        b = b[:max(4, int(b.shape[0] * r.uniform(.12, .5)))] if r.random() < .5 else b  # a piece of a vehicle around the plate
        k = r.uniform(1.5, 9)  # soft surroundings: small and enlarged again
        back = cv2.resize(cv2.resize(b, (max(3, int(cw / k)), max(3, int(ch / k))), interpolation=cv2.INTER_AREA), (cw, ch), interpolation=cv2.INTER_LINEAR)
        bend = r.random() < .6
        q[3] = q[3] if bend else q[0] + q[2] - q[1]
        a = np.zeros((ch, cw), np.uint8)
        cv2.fillConvexPoly(a, np.int32(np.round(q * 16)), 255, cv2.LINE_AA, 4)
        a = a.astype(np.float32) / 255
        im = cv2.blendLinear(warp(p, np.float32([[0, 0], [w, 0], [w, h], [0, h]]), q, (cw, ch), bend), back, a, 1 - a)
        box = (*q.min(0), *q.max(0))
        return im, box, text, max(len(text) if h * 2.6 < w else math.ceil(len(text) * .6), 3)

    def rewritten(self):
        d, plate = self.known[int(np.searchsorted(self.known_cum, self.r.random()))]
        im, text = rewrite(self.r, self.picture(d), plate, self.letters)
        return im, d, text, max(len(x["x"]) for x in plate["rows"])

    def sample(self):
        r, k = self.r, self.r.random()
        if k < self.parts[0] + self.parts[1]:
            if k < self.parts[0]:
                d = self.plates[int(np.searchsorted(self.cum, r.random()))]
                im, text = self.picture(d), d["text"]
                n = len(text) if rows_of(d["box"]) == 1 else math.ceil(len(text) * .6)
            else:
                im, d, text, n = self.twice("rewritten", self.rewritten)
            im, box = turned(r, im, d["box"]) if r.random() < .22 else (im, d["box"])
            x, pitch = camera(r, im, box, max(n, 3), .9, .5 if d["src"] != "road" else .08)
        elif k < sum(self.parts[:3]) or not self.silent:
            im, box, text, n = self.twice("drawn", self.drawn)
            x, pitch = camera(r, im, box, n, .5, .8)
        else:
            d = r.choice(self.silent)
            x, _ = camera(r, self.picture(d), d["box"], 8, .9, .15)
            text, pitch = "", 99
        if pitch < 3.0 or x[H // 5:-(H // 5), 24:168].std() < 5:  # nobody can read that: stay silent
            text = ""
        return x, encode(text)


def _work(seed, shm, shape, free, full, parts, real):
    mem = shared_memory.SharedMemory(name=shm)
    x = np.ndarray(shape, np.uint8, buffer=mem.buf)
    m = Maker(seed, parts, Path(real))
    while (slot := free.get()) is not None:
        y = np.empty((shape[1], SLOTS), np.int64)
        for i in range(shape[1]):
            x[slot, i], y[i] = m.sample()
        full.put((slot, y))


class Stream:
    """Batches from several processes. They hold no torch and share the picture file, so each needs only about 150 MB."""

    def __init__(self, batch: int, workers: int = 8, seed: int = 0, parts=PARTS, real: Path = REAL, slots: int = 24):
        ctx = get_context("spawn")
        shape = (slots, batch, H, W, 3)
        self.mem = shared_memory.SharedMemory(create=True, size=int(np.prod(shape)))
        self.x = np.ndarray(shape, np.uint8, buffer=self.mem.buf)
        self.free, self.full = ctx.Queue(), ctx.Queue()
        for i in range(slots):
            self.free.put(i)
        self.jobs = [ctx.Process(target=_work, args=(seed * 1000 + i, self.mem.name, shape, self.free, self.full, parts, str(real)), daemon=True) for i in range(workers)]
        main = sys.modules["__main__"]  # the children must not import the trainer (torch: about 1 GB for each)
        keep = {k: main.__dict__.pop(k) for k in ("__file__", "__spec__") if k in main.__dict__}
        main.__spec__ = None
        try:
            for j in self.jobs:
                j.start()
        finally:
            main.__dict__.update(keep)

    def next(self):
        slot, y = self.full.get(timeout=120)
        x = self.x[slot].copy()
        self.free.put(slot)
        return x, y

    def close(self):
        for j in self.jobs:
            j.terminate()
        for j in self.jobs:
            j.join(5)
        self.mem.close()
        self.mem.unlink()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--look", type=Path, required=True, help="draw examples into this picture")
    ap.add_argument("--real", type=Path, default=REAL)
    ap.add_argument("--part", choices=("mix", "real", "rewritten", "drawn", "silent"), default="mix")
    a = ap.parse_args()
    m = Maker(1, {"mix": PARTS, "real": (1, 0, 0, 0), "rewritten": (0, 1, 0, 0), "drawn": (0, 0, 1, 0), "silent": (0, 0, 0, 1)}[a.part], a.real)
    t0, out = time.time(), []
    for _ in range(80):
        x, y = m.sample()
        t = np.zeros((H + 14, W + 4, 3), np.uint8)
        t[14:, :W] = x[..., ::-1]
        cv2.putText(t, "".join("?" if v == IGNORE else CHARS[v - 1] for v in y if v) or "(silent)", (2, 11), 0, .42, (0, 255, 255), 1, cv2.LINE_AA)
        out.append(t)
    print("%.2f ms per picture" % ((time.time() - t0) / 80 * 1000))
    cv2.imencode(".png", np.vstack([np.hstack(out[i:i + 8]) for i in range(0, 80, 8)]))[1].tofile(str(a.look))


if __name__ == "__main__":
    main()
