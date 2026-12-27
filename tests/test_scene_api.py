"""Scene, pipeline and colour tests for the Python package `anpr/` (fake models,
no camera or weights). The tests of the old web dashboard's /v1 API were archived
with it in _archive/old_frontend/tests/.

Run:  python -m pytest tests/test_scene_api.py -q
  or: python tests/test_scene_api.py
"""
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from anpr.config import load_config
from anpr.detector import Detection
from anpr.pipeline import ANPRPipeline, PlateEvent
from anpr.scene import detect_scene, dominant_color


class FakeDetector:
    def __init__(self, dets):
        self.dets = dets

    def infer_batch(self, frames, conf=None):
        return [list(self.dets) for _ in frames]


class FakeOCR:
    def __init__(self, text="KA05MN1234", conf=0.92):
        self.text, self.conf = text, conf

    def read_detailed(self, crops):
        return [{"text": self.text, "conf": self.conf}]

    def read_batch(self, crops):
        return [self.text for _ in crops]


def blank(w=1280, h=720):
    return np.zeros((h, w, 3), dtype=np.uint8)


JOINT = [Detection(100, 200, 600, 560, 0.90, 1, "vehicle"),
         Detection(420, 450, 560, 510, 0.88, 0, "plate")]
COCO = [Detection(90, 190, 610, 570, 0.95, 2, "car")]


# ---------------------------------------------------------------- scene core
def test_scene_types_plate_and_boxes():
    scene = detect_scene(blank(), FakeDetector(JOINT), FakeDetector(COCO), FakeOCR())
    assert scene["image"] == {"width": 1280, "height": 720}
    assert scene["counts"] == {"vehicles": 1, "plates": 1, "plates_read": 1}
    v = scene["vehicles"][0]
    assert v["vehicle_type"] == "car" and v["vehicle_type_source"] == "coco_yolo"
    assert v["vehicle_bbox"]["width"] == 500 and v["vehicle_bbox"]["height"] == 360
    assert v["vehicle_bbox"]["x1_norm"] == round(100 / 1280, 4)
    p = v["plate"]
    assert p["plate_text"] == "KA05MN1234" and p["read_status"] == "read" and p["valid_format"]
    assert p["plate_bbox"]["width"] == 140
    assert scene["plates"][0]["vehicle_index"] == 1


def test_scene_heuristic_type_and_orphan_plate_not_invented():
    joint = [Detection(100, 100, 340, 260, 0.9, 1, "vehicle"),   # ar=1.5 -> car (heuristic)
             Detection(900, 100, 980, 180, 0.8, 0, "plate")]      # no vehicle around it
    scene = detect_scene(blank(), FakeDetector(joint), None, FakeOCR("KA05MN1234"))
    assert scene["vehicles"][0]["vehicle_type"] == "car"
    assert scene["vehicles"][0]["vehicle_type_source"] == "heuristic_aspect"
    orphan = scene["vehicles"][1]
    assert orphan["vehicle_type"] == "unknown" and orphan["vehicle_bbox"] is None
    assert orphan["plate"]["plate_text"] == "KA05MN1234"


def test_scene_unreadable_plate_is_flagged_not_hidden():
    scene = detect_scene(blank(), FakeDetector(JOINT), None, FakeOCR("XX00", 0.2))
    p = scene["vehicles"][0]["plate"]
    assert p["read_status"] == "uncertain" and not p["valid_format"]
    assert p["plate_text_raw"] == "XX00"  # surfaced, but flagged


# ------------------------------------------------------------ pipeline fixes
def _checker_frame():
    f = np.indices((720, 1280)).sum(0) % 8 < 4
    img = np.where(f[..., None], 255, 0).astype(np.uint8)
    return np.repeat(img, 3, axis=2)


def _run_pipeline(ocr_text):
    cfg = load_config(ROOT / "configs/default.yaml")
    events = []
    pipe = ANPRPipeline(FakeDetector([]), FakeOCR(ocr_text), cfg,
                        on_event=events.append, store=None)
    frame = _checker_frame()
    plate = Detection(300, 300, 520, 370, 0.9, 0, "plate")
    for _ in range(4):  # moving plate, OCR reads offered every frame
        pipe.process_sample("cam1", frame, [plate])
    early = len(events)
    for _ in range(cfg.track.max_missed + 2):  # vehicle leaves -> track expiry
        pipe.process_sample("cam1", frame, [])
    return early, events


def test_pipeline_valid_read_emits_once():
    early, events = _run_pipeline("KA05MN1234")
    assert early >= 1
    plates = [e for e in events if isinstance(e, PlateEvent)]
    assert len(plates) == 1 and plates[0].valid and plates[0].text == "KA05MN1234"


def test_pipeline_invalid_read_not_emitted_early_but_photo_at_expiry():
    early, events = _run_pipeline("XX00XX0000")
    plates = [e for e in events if isinstance(e, PlateEvent)]
    assert early == 0, "single format-invalid read must not become a plate early"
    assert len(plates) == 1 and not plates[0].valid  # last-chance, honestly flagged


# -------------------------------------------------------------------- colour
def test_dominant_color_synthetic():
    frame = blank(300, 200)
    cv2.rectangle(frame, (50, 40), (250, 170), (0, 0, 220), -1)  # BGR red
    assert dominant_color(frame, (50, 40, 250, 170))["name"] == "red"
    cv2.rectangle(frame, (120, 90), (190, 130), (255, 255, 255), -1)  # white plate
    got = dominant_color(frame, (50, 40, 250, 170), exclude_boxes=[(120, 90, 190, 130)])
    assert got["name"] == "red" and got["hex"] == "#DC0000"
    assert dominant_color(frame, None)["name"] == "unknown"


def test_scene_includes_vehicle_color():
    frame = blank()
    cv2.rectangle(frame, (100, 200), (600, 560), (245, 245, 245), -1)  # white vehicle
    scene = detect_scene(frame, FakeDetector(JOINT), FakeDetector(COCO), FakeOCR())
    v = scene["vehicles"][0]
    assert v["vehicle_color"]["name"] == "white" and v["vehicle_color_name"] == "white"
    assert v["vehicle_color"]["hex"] == "#F5F5F5"


if __name__ == "__main__":
    import inspect
    import tempfile
    for name, fn in sorted(dict(globals()).items()):
        if name.startswith("test_"):
            if "tmp_path" in inspect.signature(fn).parameters:
                with tempfile.TemporaryDirectory() as d:
                    fn(Path(d))
            else:
                fn()
            print(f"ok {name}")
    print("all scene/pipeline tests passed")
