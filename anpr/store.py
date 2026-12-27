"""Evidence store: vehicle + plate photos for re-verification.

Saves per event:
  evidence/<cam>/<YYYYMMDD>/<HHMMSS>_<TEXT|NOPLATE>_t<TRACK>.jpg   vehicle crop
  ..._plate.jpg     plate crop (optional)
  ....json          sidecar: cam, ts, text, valid, boxes, has_plate

Disk is the edge constraint, so: JPEG q80, vehicle crop only (never full
frame unless enabled), retention by age AND total-size cap (oldest first).
`mode="all"` saves every vehicle; `mode="noplate"` saves only no-plate /
unreadable vehicles + all plate reads (edge default).
"""
from __future__ import annotations
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
import numpy as np


@dataclass
class EvidenceCfg:
    dir: str = "evidence"
    jpeg_quality: int = 80
    retention_days: int = 7
    max_gb: float = 10.0
    mode: str = "all"          # all | noplate
    save_plate_crop: bool = True
    save_full_frame: bool = False
    max_vehicle_px: int = 640  # downscale vehicle crop long side before save


def _safe(s: str) -> str:
    s = re.sub(r"[^A-Za-z0-9]+", "", s or "")
    return s or "NOPLATE"


class EvidenceStore:
    def __init__(self, cfg: EvidenceCfg | None = None):
        self.cfg = cfg or EvidenceCfg()
        self.root = Path(self.cfg.dir)
        self.root.mkdir(parents=True, exist_ok=True)
        self._last_purge = 0.0

    def _frame_path(self, cam_id: str, ts: float, text: str, track_id: int, tag: str) -> Path:
        day = time.strftime("%Y%m%d", time.localtime(ts))
        clock = time.strftime("%H%M%S", time.localtime(ts))
        d = self.root / cam_id / day
        d.mkdir(parents=True, exist_ok=True)
        return d / f"{clock}_{_safe(text)}_t{track_id}{tag}.jpg"

    @staticmethod
    def _encode(crop: np.ndarray, quality: int, max_px: int) -> bytes | None:
        try:
            import cv2
        except ImportError:
            return None
        h, w = crop.shape[:2]
        s = min(1.0, max_px / max(h, w))
        if s < 1.0:
            crop = cv2.resize(crop, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, quality])
        return bytes(buf) if ok else None

    def save(self, cam_id: str, ts: float, text: str, track_id: int,
             vehicle_crop: np.ndarray | None, plate_crop: np.ndarray | None = None,
             meta: dict | None = None, has_plate: bool = True) -> dict:
        """Returns {vehicle_img, plate_img, json}. Skips vehicle photo in
        noplate-mode when the vehicle HAS a valid plate (plate crop suffices)."""
        out = {"vehicle_img": None, "plate_img": None, "json": None}
        c = self.cfg
        if c.mode == "noplate" and has_plate and (text and _safe(text) != "NOPLATE"):
            pass  # plate crop + text is enough; skip bulky vehicle photo
        elif vehicle_crop is not None and vehicle_crop.size > 0:
            p = self._frame_path(cam_id, ts, text, track_id, "")
            blob = self._encode(vehicle_crop, c.jpeg_quality, c.max_vehicle_px)
            if blob:
                p.write_bytes(blob)
                out["vehicle_img"] = str(p)
        if c.save_plate_crop and plate_crop is not None and plate_crop.size > 0:
            p = self._frame_path(cam_id, ts, text, track_id, "_plate")
            blob = self._encode(plate_crop, c.jpeg_quality, 320)
            if blob:
                p.write_bytes(blob)
                out["plate_img"] = str(p)
        side = {"cam_id": cam_id, "ts": ts, "text": text or "NOPLATE",
                "track_id": track_id, "has_plate": has_plate}
        if meta:
            side.update(meta)
        jp = self._frame_path(cam_id, ts, text, track_id, "").with_suffix(".json")
        jp.write_text(json.dumps(side, indent=1))
        out["json"] = str(jp)
        self.maybe_purge()
        return out

    def maybe_purge(self, force: bool = False):
        now = time.time()
        if not force and now - self._last_purge < 300:
            return 0
        self._last_purge = now
        files = sorted(self.root.rglob("*.jpg"), key=lambda p: p.stat().st_mtime)
        cutoff = now - self.cfg.retention_days * 86400
        removed = 0
        for p in files:
            if p.stat().st_mtime < cutoff:
                p.unlink(missing_ok=True)
                p.with_suffix(".json").unlink(missing_ok=True)
                removed += 1
        files = sorted(self.root.rglob("*.jpg"), key=lambda p: p.stat().st_mtime)
        total = sum(p.stat().st_size for p in files)
        cap = self.cfg.max_gb * 1e9
        for p in files:
            if total <= cap:
                break
            total -= p.stat().st_size
            p.unlink(missing_ok=True)
            p.with_suffix(".json").unlink(missing_ok=True)
            removed += 1
        return removed
