"""datasets/ocr_own = datasets/ocr_real + plates of our own cameras.   python training/build_ocr_own.py CHECKED.json

Own plates: `own-day` and `own-night` are the saved pictures of vehicles whose number was confirmed (two agreeing readings);
`own-hard` are unconfirmed ones read by eye (CHECKED.json: file, truth); `overlay` is the camera's own date and name, where the
reader must stay silent. Numbers of the held-out cars (own-hard dev and test, all held-out cars of ocr_real, the plate exam)
are never in the training part, also not with one character read differently.
"""
import datetime
import json
import random
import re
import shutil
import sqlite3
import sys
import zlib
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
OLD, OUT, EV = ROOT / "datasets/ocr_real", ROOT / "datasets/ocr_own", ROOT / "data/evidence"
KEEP = ROOT / "datasets/ocr_checked/pictures"  # own copies: the server deletes old pictures (max_evidence_gb)


def near(a, b):
    return len(a) == len(b) and sum(x != y and "?" not in (x, y) for x, y in zip(a, b)) <= 1


def main():
    hard = json.load(open(sys.argv[1], encoding="utf-8"))
    OUT.mkdir(exist_ok=True)
    KEEP.mkdir(exist_ok=True)
    for f in ("pictures.bin", "characters.bin", "characters.jsonl"):
        shutil.copyfile(OLD / f, OUT / f)
    rows = [json.loads(x) for x in open(OLD / "labels.jsonl", encoding="utf-8")]
    part = lambda t: (lambda k: "train" if k < 30 else "dev" if k < 55 else "test")(zlib.crc32(t[-4:].encode()) % 100)
    held = {d["text"] for d in rows if d["split"] in ("dev", "test") and d["text"]}
    held |= {h["truth"] for h in hard if h["truth"] and not h.get("more") and part(h["truth"]) != "train"}
    held |= set(re.findall(r"[A-Z]{2}\d{1,2}[A-Z]{0,3}\d{4}", (ROOT / "datasets/plate_exam/numbers.json").read_text()))
    held |= {h["truth"] for h in hard if h.get("check")}  # not-sure plates that only measure (split "check")
    for f in sys.argv[2:]:
        held |= set(json.load(open(f)).values())
    by = {}
    for t in held:
        by.setdefault(len(t), []).append(t)
    kept = lambda t: not any(near(t, u) for u in by.get(len(t), ()))
    out, n = open(OUT / "pictures.bin", "ab"), {}

    def add(jpg, box, text, src, split):
        rows.append(dict(at=out.tell(), size=len(jpg), text=text, src=src, sure="?" not in text, split=split, box=[round(v, 1) for v in box]))
        out.write(jpg)
        n[src, split] = n.get((src, split), 0) + 1

    def plate(file, text, src, split):
        p = KEEP / Path(file).name
        if not p.exists() and (EV / file).exists():
            shutil.copyfile(EV / file, p)
        im = cv2.imread(str(p)) if p.exists() else None
        if im is not None:  # the saved picture is the plate + 15 % left and right, 25 % above and below
            h, w = im.shape[:2]
            add(p.read_bytes(), (w * .15 / 1.3, h * .25 / 1.5, w * 1.15 / 1.3, h * 1.25 / 1.5), text, src, split)

    db = sqlite3.connect(f"file:{(ROOT / 'data/anpr.db').as_posix()}?mode=ro", uri=True)
    got = [r for r in db.execute("select ts_ms, camera_id, plate_text, plate_image from events where plate_image is not null and plate_text is not null "
                                 "and json_extract(extra, '$.plate_status') = 'confirmed' order by ts_ms")]
    seen = {h["file"] for h in hard}  # read by eye: the eye counts, also when it says that the confirmed number is wrong or doubtful
    for i, (ts, cam, text, file) in enumerate(got):
        twin = any(got[j][2] != text and near(got[j][2], text) and abs(got[j][0] - ts) < 600_000 for j in range(max(0, i - 40), min(len(got), i + 40)))
        if file in seen or twin or re.match(r"DL([2-9]\d|19)", text) or not kept(text):  # doubtful, or a held-out car
            continue
        h = datetime.datetime.fromtimestamp(ts / 1000).hour
        plate(file, text, "own-day" if 7 <= h < 18 else "own-night", "train")
    for h in hard:
        if h["truth"]:
            s = "check" if h.get("check") else "train" if h.get("more") else part(h["truth"])  # "more": read after the test cars were chosen
            if s != "train" or kept(h["truth"]):
                plate(h["file"], h["truth"], "own-hard", s)
    r = random.Random(1)
    full = [f for f, in db.execute("select full_image from events where camera_id = 'ww' and full_image is not null order by random() limit 260")]
    for k, f in enumerate(full):
        im = cv2.imread(str(EV / f))
        if im is None:
            continue
        H, W = im.shape[:2]
        for _ in range(2):
            w, h = r.uniform(.07, .2) * W, r.uniform(.022, .045) * H
            x, y = (r.uniform(.72, .97) * W - w * .2, r.uniform(.0, .02) * H) if r.random() < .75 else (r.uniform(0, .1) * W, r.uniform(.955, .975) * H)
            x = min(x, W - w - 1)
            a, b, c, d = int(max(0, x - .3 * w)), int(max(0, y - .4 * h)), int(min(W, x + 1.3 * w)), int(min(H, y + 1.4 * h))
            add(cv2.imencode(".jpg", im[b:d, a:c], [1, 92])[1].tobytes(), (x - a, y - b, x - a + w, min(H, y + h) - b), "", "overlay", "train" if k < 200 else "dev")
    out.close()
    with open(OUT / "labels.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(d) + "\n" for d in rows)
    print(n)


if __name__ == "__main__":
    main()
