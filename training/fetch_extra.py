"""Downloads the additional vehicle sets.   python training/fetch_extra.py poribohon|abtd|excavators|jcb|negatives

poribohon   Poribohon-BD, doi 10.17632/pwyyg8zmk5.2, CC BY 4.0: tractors, carts, rickshaws, mixed street scenes
abtd        Augmented Bangladesh Traffic Dataset, doi 10.17632/2f9jp8bj45.4, CC BY 4.0: night, fog and rain, originals only
excavators  Roboflow 100 excavators-czvg9, CC BY 4.0: excavators, wheel loaders, dump trucks
jcb         DataCluster Labs jcb-image-dataset on Kaggle, page says CC0 (sample of a paid set)
negatives   Open Images V7 validation + test, boxes CC BY 4.0, photos listed there as CC BY 2.0: people, cattle, dogs, toys, without vehicles
"""
import csv
import io
import json
import re
import sys
import time
import urllib.parse
import urllib.request
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

OUT = Path(__file__).resolve().parent.parent / "datasets/extra"


def get(url, tries=5):
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "dataset-fetch/1.0", "Accept": "*/*"}), timeout=90) as r:
                return r.read()
        except Exception as e:
            err = e
            time.sleep(2 * (k + 1))
    raise RuntimeError(f"{url[:90]}: {err}")


def save(job):
    """(url, target): pictures are kept with at most 1600 px and get the ending .jpg."""
    url, t = job
    try:
        pic = t.suffix.lower() in (".jpg", ".jpeg", ".png")
        t = t.with_suffix(".jpg") if pic else t
        if t.exists():
            return "there"
        b = get(url)
        if pic:
            im = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)
            if im is None:
                return "unreadable"
            s = 1600 / max(im.shape[:2])
            if s < 1:
                im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            b = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()
        t.parent.mkdir(parents=True, exist_ok=True)
        t.write_bytes(b)
        return "ok"
    except Exception as e:
        print("fail", str(e)[:150], flush=True)
        return "fail"


def run(jobs, workers):
    n, t0 = Counter(), time.time()
    with ThreadPoolExecutor(workers) as ex:
        for i, r in enumerate(ex.map(save, jobs), 1):
            n[r] += 1
            if i % 500 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} {dict(n)} {i / (time.time() - t0):.1f}/s", flush=True)


def mendeley(i, name, want):
    d = json.loads(get(f"https://data.mendeley.com/public-api/datasets/{i}"))
    out = OUT / name
    out.mkdir(parents=True, exist_ok=True)
    (out / "SOURCE.txt").write_text(f"{d['name']}, doi {d['doi']['id']}, {d['data_licence'].get('short_name', '')} {d['data_licence'].get('url', '')}\n", encoding="utf-8")
    files = d["files"]
    print(name, len(files), "files listed", Counter(re.sub(r"[ _(\d].*", "", f["filename"]).lower() for f in files).most_common(30), flush=True)
    run([(f["content_details"]["download_url"], out / "raw" / f["filename"]) for f in files if want(f["filename"])], 8)


def negatives():
    base, out = "https://storage.googleapis.com/openimages/", OUT / "negatives"
    cls = {a: b for a, b in csv.reader(io.StringIO(get(base + "v7/oidv7-class-descriptions-boxable.csv").decode()))}
    veh = {"Land vehicle", "Vehicle", "Car", "Truck", "Bus", "Motorcycle", "Bicycle", "Van", "Taxi", "Ambulance", "Cart", "Golf cart", "Limousine", "Tank", "Train", "Segway", "Snowplow", "Snowmobile",
           "Wheel", "Tire", "Bicycle wheel", "Unicycle", "Wheelchair", "Vehicle registration plate", "Airplane", "Helicopter", "Boat", "Auto part"}
    quota = {"Cattle": 350, "Bull": 80, "Dog": 150, "Horse": 80, "Goat": 60, "Toy": 100, "Balloon": 60, "Billboard": 60, "Poster": 60, "Street light": 150, "Person": 250, "Man": 250, "Woman": 150}
    jobs = []
    for split, url in (("validation", "v5/validation-annotations-bbox.csv"), ("test", "v5/test-annotations-bbox.csv")):
        seen = {}
        for r in csv.DictReader(io.StringIO(get(base + url).decode())):
            seen.setdefault(r["ImageID"], set()).add(cls.get(r["LabelName"], "?"))
        for k, v in seen.items():
            if v & veh:
                continue
            c = next((c for c in quota if c in v and quota[c] > 0), None)
            if c:
                quota[c] -= 1
                jobs.append((f"https://open-images-dataset.s3.amazonaws.com/{split}/{k}.jpg", out / "raw" / f"{c.replace(' ', '')}_{k}.jpg"))
    run(jobs, 8)


def main():
    k = sys.argv[1]
    if k == "poribohon":
        mendeley("pwyyg8zmk5", k, lambda n: re.match(r"(tractor|horse|wheel|rickshaw|van|mixed|easy)", n.lower()))
    elif k == "abtd":
        mendeley("2f9jp8bj45", k, lambda n: not re.search(r"aug", n.lower()))
    elif k == "excavators":
        i = "LibreYOLO/excavators-czvg9"
        f = [s["rfilename"] for s in json.loads(get(f"https://huggingface.co/api/datasets/{i}"))["siblings"]]
        run([(f"https://huggingface.co/datasets/{i}/resolve/main/{urllib.parse.quote(n)}", OUT / k / n) for n in f if not n.startswith(".")], 6)
    elif k == "jcb":
        z = zipfile.ZipFile(io.BytesIO(get("https://www.kaggle.com/api/v1/datasets/download/dataclusterlabs/jcb-image-dataset")))
        for n in z.namelist():
            t = OUT / k / "raw" / Path(n).name
            t.parent.mkdir(parents=True, exist_ok=True)
            t.write_bytes(z.read(n))
        print(len(z.namelist()), "files", Counter(Path(n).suffix for n in z.namelist()))
    elif k == "negatives":
        negatives()


if __name__ == "__main__":
    main()
