"""Training set for 9 vehicle types: datasets/veh7_v2 + tractors, other vehicles and bicycles.   python training/build_veh9.py

Types: car motorcycle auto_rickshaw tempo truck bus bicycle tractor other. Pictures are hard links. Added:
  datasets/uvh26_other    checked by eye (checked.json; unclear pictures are left out), rare types REPEAT times
  datasets/camera_checked own cameras: mistakes seen by eye (pole, people, animals, posters, the date text) stay unlabelled
  datasets/uvh26_bicycle  pictures with bicycles
  datasets/kaggle_datacluster  the photos with tractors
Only pictures of UVH-26's Train part are trained on: the exam uses its Val part. Pictures already here whose "Others" vehicle
had no label are replaced by the checked ones or removed.
"""
import glob
import json
import os
import shutil
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

D = Path(__file__).resolve().parent.parent / "datasets"
OUT, REPEAT = D / "veh9", 4
DC = {"two_wheelers": 1, "auto": 2, "car": 0, "vehicle_truck": 4, "concrete_mixer": 4, "truck_tanker": 4, "bus": 5, "bicycle": 6, "tempo": 3, "tractor": 7}


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    chk = json.load(open(D / "uvh26_other/checked.json"))
    others = {Path(p).stem for p in glob.glob(str(D / "uvh26_other/images/*/*.jpg"))}
    exam = {p.stem for p in (D / "plate_exam/road/images").iterdir()}
    count = Counter()

    def add(split, stem, image, text):
        t = OUT / "images" / split / f"{stem}.jpg"
        if t.exists():
            count["already here"] += 1
            return
        os.link(image, t)
        (OUT / "labels" / split / f"{stem}.txt").write_text(text)

    def shift(text):  # UVH label files count from plate = 0
        return "\n".join(f"{int(l.split()[0]) - 1} {l.split(None, 1)[1]}" for l in text.split("\n") if l.strip())

    for split in ("train", "val"):
        for k in ("images", "labels"):
            (OUT / k / split).mkdir(parents=True)
        for e in os.scandir(D / "veh7_v2/images" / split):
            stem = Path(e.name).stem
            if stem in others:
                count[f"{split}: had an unlabelled other vehicle"] += 1
                continue
            os.link(e.path, OUT / "images" / split / e.name)
            os.link(D / "veh7_v2/labels" / split / f"{stem}.txt", OUT / "labels" / split / f"{stem}.txt")
    for f, text in chk["labels"].items():
        p, text = Path(f), shift(text)
        split = p.parent.name
        rare = any(l.split()[0] in "78" for l in text.split("\n"))
        for i in range(REPEAT if split == "train" and rare else 1):
            add(split, p.stem + (f"_r{i}" if i else ""), D / "uvh26_other/images" / split / f"{p.stem}.jpg", text)
            count[f"{split}: checked other"] += 1
    for stem, n in json.load(open(D / "camera_checked/repeat.json")).items():
        text = (D / "camera_checked/labels" / f"{stem}.txt").read_text()
        for i in range(n):
            add("train", f"{stem}_r{i}", D / "camera_checked/images" / f"{stem}.jpg", text)
            count["own camera, checked"] += 1
    for p in (D / "uvh26_bicycle/labels/train").glob("*.txt"):
        if p.stem not in exam:
            add("train", p.stem, D / "uvh26_bicycle/images/train" / f"{p.stem}.jpg", shift(p.read_text()))
            count["bicycle pictures"] += 1
    for x in glob.glob(str(D / "kaggle_datacluster/*/*.xml")):
        o = [(e.findtext("name"), [float(e.find("bndbox").findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax")]) for e in ET.parse(x).getroot().iter("object")]
        if not any(n == "tractor" for n, _ in o) or any(n not in DC for n, _ in o):
            continue
        im = cv2.imdecode(np.fromfile(x[:-4] + ".jpg", np.uint8), cv2.IMREAD_COLOR)
        H, W = im.shape[:2]
        s = min(1, 1280 / max(H, W))
        text = "\n".join(f"{DC[n]} {(b[0] + b[2]) / 2 / W:.6f} {(b[1] + b[3]) / 2 / H:.6f} {(b[2] - b[0]) / W:.6f} {(b[3] - b[1]) / H:.6f}" for n, b in o)
        for i in range(REPEAT):
            stem = f"dct_{Path(x).stem[:40]}_{i}"
            cv2.imencode(".jpg", cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 93])[1].tofile(OUT / "images/train" / f"{stem}.jpg")
            (OUT / "labels/train" / f"{stem}.txt").write_text(text)
        count["datacluster tractor photos"] += 1
    print(dict(count))
    for split in ("train", "val"):
        c = Counter(l.split()[0] for e in os.scandir(OUT / "labels" / split) for l in open(e.path) if l.strip())
        print(split, len(os.listdir(OUT / "images" / split)), "pictures", {k: c[k] for k in sorted(c)})
    print("exam road pictures in train:", len(exam & {p.stem for p in (OUT / "images/train").iterdir()}))


if __name__ == "__main__":
    main()
