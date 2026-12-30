"""Training set for the night: half own pictures with people on foot as a class of their own.   python training/build_veh13.py

"walker" is only for training: it is left out at the export (--drop walker), so that the server never sees it. Own pictures:
  night_own    210 pictures; walkers.json lists the boxes that are people on foot
  night_own2 1,414 pictures; people.json lists people on foot and the wrong "motorcycle" boxes on them
  night_own3   pictures of people the live model called "motorcycle", each checked by eye; class -1 = unclear, painted grey where no clear box is
A picture with a person on foot or another lesson counts 4 times, the others twice. The rest is a part of veh10 of about the same size,
with the rare types first. People in veh10 have no box, which only holds back the class "walker".
"""
import json
import os
import random
import shutil
from pathlib import Path

import cv2

D = Path(__file__).resolve().parent.parent / "datasets"
OUT, PLAIN, LESSON, WALKER = D / "veh13", 2, 4, 9
RARE = {"3", "4", "5", "6", "7", "8"}  # tempo, truck, bus, bicycle, tractor, other


def own():
    """(picture, label lines, has a lesson); a picture in several folders is taken from the newest, which was checked best"""
    third = {p.stem for p in (D / "night_own3/images").glob("*.jpg")}
    second = {p.stem for p in (D / "night_own2/images").glob("*.jpg")}
    w = json.loads((D / "night_own/walkers.json").read_text())
    for p in sorted((D / "night_own/images/train").glob("*.jpg")):
        if p.stem in second | third:
            continue
        lines = (D / "night_own/labels/train" / f"{p.stem}.txt").read_text().splitlines()
        i_w = set(w.get(p.stem, []))
        yield p, [f"{WALKER} " + r.split(" ", 1)[1] if i in i_w else r for i, r in enumerate(lines) if r], bool(i_w)
    people, lessons = (json.loads((D / "night_own2" / f).read_text()) for f in ("people.json", "lessons.json"))
    for p in sorted((D / "night_own2/images").glob("*.jpg")):
        if p.stem in third:
            continue
        e = people.get(p.stem, {"people": [], "drop": []})
        lines = (D / "night_own2/labels" / f"{p.stem}.txt").read_text().splitlines()
        yield p, [r for i, r in enumerate(lines) if r and i not in e["drop"]] + e["people"], bool(e["people"] or lessons[p.stem])
    for p in sorted((D / "night_own3/images").glob("*.jpg")):
        yield p, [r for r in (D / "night_own3/labels" / f"{p.stem}.txt").read_text().splitlines() if r], True


def main():
    random.seed(13)
    if OUT.exists():
        shutil.rmtree(OUT)
    for split in ("train", "val"):
        for k in ("images", "labels"):
            (OUT / k / split).mkdir(parents=True)
    m = n = walkers = 0
    cv2.setNumThreads(2)
    for p, lines, lesson in own():
        im = cv2.imread(str(p))
        h, w = im.shape[:2]
        whole = im.copy()
        for unclear in (True, False):  # grey over the unclear boxes, then the clear ones back on top
            for r in lines:
                if r.startswith("-1 ") == unclear:
                    x, y, bw, bh = (float(v) for v in r.split()[1:])
                    at = slice(max(0, int((y - bh / 2) * h)), int((y + bh / 2) * h)), slice(max(0, int((x - bw / 2) * w)), int((x + bw / 2) * w))
                    im[at] = 114 if unclear else whole[at]
        lines = [r for r in lines if not r.startswith("-1 ")]
        s = 640 / max(h, w)  # shrunk once, the way train_dfine.py does it: saves memory and time
        first = OUT / "images/train" / f"night_{p.stem}_r0.png"
        cv2.imwrite(str(first), cv2.resize(im, (round(w * s), round(h * s)), interpolation=cv2.INTER_LINEAR))
        k = LESSON if lesson else PLAIN
        for i in range(k):
            if i:
                os.link(first, OUT / "images/train" / f"night_{p.stem}_r{i}.png")
            (OUT / "labels/train" / f"night_{p.stem}_r{i}.txt").write_text("\n".join(lines) + "\n")
        n, m, walkers = n + 1, m + k, walkers + sum(r.startswith(f"{WALKER} ") for r in lines)
    rare, plain = [], []
    for e in os.scandir(D / "veh10/images/train"):
        t = D / "veh10/labels/train" / (Path(e.name).stem + ".txt")
        types = {r.split()[0] for r in t.read_text().splitlines() if r} if t.exists() else set()
        (rare if types & RARE else plain).append((e.path, t))
    random.shuffle(rare), random.shuffle(plain)
    part = rare[:m * 2 // 3]
    part += plain[:m - len(part)]
    val = [(e.path, D / "veh10/labels/val" / (Path(e.name).stem + ".txt")) for e in os.scandir(D / "veh10/images/val")]
    for split, rows in (("train", part), ("val", val)):
        for f, t in rows:
            os.link(f, OUT / "images" / split / Path(f).name)
            if t.exists():
                os.link(t, OUT / "labels" / split / t.name)
    print("own pictures", n, "counted as", m, "people on foot", walkers, "| other pictures", len(part), "with rare types", min(len(rare), m * 2 // 3), "| test", len(val))


if __name__ == "__main__":
    main()
