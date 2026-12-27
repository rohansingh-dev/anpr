"""Per-camera ANPR state machine. The cost-saving core.

Frame path (sampler-picked 6-7 fps, NOT full 25fps):
  joint YOLO (plate + vehicle, ONE inference) -> NMS -> size/conf filter
  -> plate track + vehicle track (IoU) -> link plate inside vehicle
  -> plate: save crop if sharp+large -> OCR once per track -> vote -> PlateEvent
  -> vehicle: keep best vehicle crop -> on close with no plate: VehicleEvent
  -> evidence photos saved for re-verification (incl. no-plate vehicles)

Result: OCR runs ~1-3x per vehicle (per ~3s) instead of ~150x
(per-frame). Detector batching across cams amortises YOLO cost.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Optional, Callable
import time
import numpy as np

from .detector import PlateDetector
from .tracker import Tracker, iou as _iou
from .quality import crop_score, to_gray, sharpness, pick_best_crops
from .postprocess import normalise, is_valid_indian_plate, majority_vote, format_correct
from .ocr import PlateOCR
from .vehicle import link
from .store import EvidenceStore


@dataclass
class PlateEvent:
    cam_id: str
    track_id: int
    text: str
    conf_votes: str
    valid: bool
    ts: float
    vehicle_img: Optional[str] = None   # evidence photo for re-verification
    plate_img: Optional[str] = None
    plate_box: Optional[tuple] = None   # x1, y1, x2, y2 in source pixels
    vehicle_box: Optional[tuple] = None


@dataclass
class VehicleEvent:
    """Vehicle with NO readable plate (missing / occluded / too far).
    Photo saved so staff can re-verify manually."""
    cam_id: str
    track_id: int
    text: str = "NOPLATE"
    has_plate: bool = False
    vehicle_img: Optional[str] = None
    ts: float = 0.0
    vehicle_box: Optional[tuple] = None


class ANPRPipeline:
    def __init__(self, detector: PlateDetector, ocr: PlateOCR, cfg,
                 on_event: Optional[Callable] = None,
                 store: Optional[EvidenceStore] = None):
        self.det = detector
        self.ocr = ocr
        self.cfg = cfg
        self.store = store
        self.tracker = Tracker(cfg.track.iou_match, cfg.track.max_missed, cfg.track.min_hits)
        self.vtracker = Tracker(cfg.track.iou_match, cfg.track.max_missed, cfg.track.min_hits)
        self.on_event = on_event or (lambda e: None)

    # ---------- crops ----------
    def _frame_crops(self, frame: np.ndarray, dets):
        P = self.cfg.pipeline
        O = self.cfg.ocr
        H, W = frame.shape[:2]
        for d in dets:
            if d.conf < P.det_conf or d.w < P.min_plate_w or d.h < P.min_plate_h:
                continue
            # Crop with a small margin: detector boxes often clip the first /
            # last character and width-ordered OCR then reads a wrong number.
            mx, my = 0.12 * d.w, 0.18 * d.h
            x1 = int(max(0, d.x1 - mx)); y1 = int(max(0, d.y1 - my))
            x2 = int(min(W, d.x2 + mx)); y2 = int(min(H, d.y2 + my))
            crop = frame[y1:y2, x1:x2]
            if crop.size == 0 or crop.shape[1] < O.min_crop_w:
                continue
            try:
                if sharpness(to_gray(crop)) < O.min_sharpness:
                    continue
            except Exception:
                pass
            yield d, crop, crop_score(crop, d.conf)

    @staticmethod
    def _clip(frame: np.ndarray, box):
        H, W = frame.shape[:2]
        x1, y1 = max(0, int(box.x1)), max(0, int(box.y1))
        x2, y2 = min(W, int(box.x2)), min(H, int(box.y2))
        if x2 <= x1 or y2 <= y1:
            return None
        return frame[y1:y2, x1:x2]

    def _nms(self, dets):
        """Within-frame NMS per class: duplicates must not split tracks."""
        out = []
        for cls in (0, 1):
            keep = []
            for d in sorted([x for x in dets if x.cls == cls], key=lambda x: -x.conf):
                if all(_iou(d, k) < self.cfg.pipeline.det_iou for k in keep):
                    keep.append(d)
            out += keep
        return out

    # ---------- main step ----------
    def process_sample(self, cam_id: str, frame: np.ndarray, dets) -> list:
        events: list = []
        dets = self._nms(dets)
        plates = [d for d in dets if d.cls == 0]
        vehicles = [d for d in dets if d.cls == 1]

        for d, crop, s in self._frame_crops(frame, plates):
            self.tracker_pending = getattr(self, "tracker_pending", [])
            self.tracker_pending.append((d, s, crop))
        live, expired_plates = self.tracker.update(plates)
        pending = getattr(self, "tracker_pending", [])
        self.tracker_pending = []
        for d, s, crop in pending:
            best, bi = None, 0.0
            for t in self.tracker.tracks.values():
                v = _iou(d, t.box)
                if v > bi:
                    best, bi = t, v
            if best is not None and bi > 0.2:
                best.crops.append((s, crop))
                best.crops = sorted(best.crops, key=lambda x: -x[0])[: self.cfg.ocr.crops_per_track * 2]

        # vehicle tracks + best vehicle crop (largest = closest/clearest view)
        V = self.cfg.vehicle
        vlive, vexpired = self.vtracker.update(vehicles)
        for d in vehicles:
            if d.w < V.min_w or d.h < V.min_h:
                continue
            best, bi = None, 0.0
            for t in self.vtracker.tracks.values():
                v = _iou(d, t.box)
                if v > bi:
                    best, bi = t, v
            if best is not None and bi > 0.3:
                crop = self._clip(frame, d)
                if crop is not None and crop.size > 0:
                    old = getattr(best, "best_vehicle", None)
                    if old is None or crop.shape[0] * crop.shape[1] > old.shape[0] * old.shape[1]:
                        best.best_vehicle = crop
                        # Box that produced the saved crop, so the reported
                        # vehicle_box always matches the saved photo.
                        best.best_vehicle_box = (d.x1, d.y1, d.x2, d.y2)

        # link plates -> vehicles (both live and just-expired, same frame)
        links = link(list(self.tracker.tracks.values()) + expired_plates,
                     list(self.vtracker.tracks.values()) + vexpired)

        # Plate OCR when ready. A track is marked done ONLY when an event was
        # actually emitted: marking it after a failed vote (the old behaviour)
        # silently dropped the vehicle with no photo and no retry.
        for t in live:
            if len(t.crops) >= self.cfg.ocr.crops_per_track and not getattr(t, "_ocred", False):
                ev = self._ocr_track(cam_id, t, links.get(t.id))
                if ev:
                    events.append(ev)
                    t._ocred = True
        # plate tracks that died with unread crops -> last-chance OCR
        for t in expired_plates:
            if not getattr(t, "_ocred", False) and t.crops:
                ev = self._ocr_track(cam_id, t, links.get(t.id), last_chance=True)
                if ev:
                    events.append(ev)
                    t._ocred = True

        # vehicle tracks that died with NO plate -> no-plate evidence event
        for v in vexpired:
            if getattr(v, "plate_ids", set()):
                continue  # had a plate, already handled
            if v.hits < self.cfg.track.min_hits:
                continue
            crop = getattr(v, "best_vehicle", None)
            if crop is None:
                continue
            img = None
            if self.store is not None:
                r = self.store.save(cam_id, time.time(), "NOPLATE", v.id, crop,
                                    None, {"reason": "no_plate"}, has_plate=False)
                img = r["vehicle_img"]
            ev = VehicleEvent(cam_id, v.id, vehicle_img=img, ts=time.time(),
                              vehicle_box=(v.box.x1, v.box.y1, v.box.x2, v.box.y2))
            self.on_event(ev)
            events.append(ev)
        return events

    def flush_track(self, cam_id: str, track) -> Optional[PlateEvent]:
        if getattr(track, "_ocred", False) or not track.crops:
            return None
        ev = self._ocr_track(cam_id, track, None, last_chance=True)
        if ev:
            track._ocred = True
        return ev

    def _ocr_track(self, cam_id: str, track, vtrack=None,
                   last_chance: bool = False) -> Optional[PlateEvent]:
        """OCR the track's best crops and emit ONE event per track.

        Early (live) attempts emit only a format-valid read or a vote with
        >= min_agree agreeing reads. A single disagreeing, format-invalid
        read is exactly how "random vehicle numbers" were produced while the
        track was still moving, so it is deferred: more crops arrive, and at
        track expiry (last_chance) the best read is emitted honestly with
        valid=False instead of being dropped or dressed up as a good read.
        """
        best = pick_best_crops(track.crops, self.cfg.ocr.crops_per_track)
        if not best:
            return None
        reads = self.ocr.read_batch(best)
        if not reads:  # no OCR model loaded (mock/test) -> wait for real reads
            return None
        for r in reads:
            if r and r not in track.reads[-self.cfg.ocr.crops_per_track:]:
                track.reads.append(r)
        text, votes = majority_vote(track.reads or [""],
                                    self.cfg.vote.min_agree, self.cfg.vote.use_regex)
        if text is None:
            return None
        corr, _ = format_correct(text)
        valid = is_valid_indian_plate(corr)
        if not last_chance and not valid and votes < self.cfg.vote.min_agree:
            return None  # defer: caller retries with sharper/later crops
        text = corr if valid else normalise(text)
        vimg, pimg = None, None
        vbox = None
        if vtrack is not None:
            vbox = getattr(vtrack, "best_vehicle_box", None) or \
                (vtrack.box.x1, vtrack.box.y1, vtrack.box.x2, vtrack.box.y2)
        if self.store is not None:
            vcrop = getattr(vtrack, "best_vehicle", None) if vtrack is not None else None
            r = self.store.save(cam_id, time.time(), text, track.id, vcrop, best[0],
                                {"votes": f"{votes}/{len(track.reads)}",
                                 "valid": valid, "reads": list(track.reads)},
                                has_plate=True)
            vimg, pimg = r["vehicle_img"], r["plate_img"]
        ev = PlateEvent(cam_id, track.id, text, f"{votes}/{len(track.reads)}",
                        valid, time.time(), vimg, pimg,
                        (track.box.x1, track.box.y1, track.box.x2, track.box.y2),
                        tuple(vbox) if vbox is not None else None)
        self.on_event(ev)
        return ev
