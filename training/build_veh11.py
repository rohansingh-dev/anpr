"""Training set with our own night pictures: datasets/veh10 + datasets/night_own.   python training/build_veh11.py

datasets/night_own holds full pictures of our infrared camera. The boxes were drawn by the model of 29 Dec 2026, the types of
all larger vehicles were checked by eye; unclear vehicles are painted grey. `train` and `test` are from different times of the
evening; `test` is only measured. Pictures of veh10 are hard links; own pictures count REPEAT times.
"""
import os
import shutil
from pathlib import Path

D = Path(__file__).resolve().parent.parent / "datasets"
OUT, REPEAT = D / "veh11", 12


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    n = {}
    for split in ("train", "val"):
        for k in ("images", "labels"):
            (OUT / k / split).mkdir(parents=True)
            for e in os.scandir(D / "veh10" / k / split):
                os.link(e.path, OUT / k / split / e.name)
                n[k, split] = n.get((k, split), 0) + 1
    own = sorted((D / "night_own/images/train").glob("*.jpg"))
    for p in own:
        for i in range(REPEAT):
            os.link(p, OUT / "images/train" / f"night_{p.stem}_r{i}.jpg")
            os.link(D / "night_own/labels/train" / f"{p.stem}.txt", OUT / "labels/train" / f"night_{p.stem}_r{i}.txt")
    print(n, "own night pictures", len(own), "x", REPEAT)


if __name__ == "__main__":
    main()
