"""Multi-stream manager: ingest N RTSP cams, ONE shared batched detector.

Key scaling tricks:
- Sample each cam at detect_fps (6); drop everything else at ingest.
  25fps -> 6fps = 4x fewer detector FLOPs, plates don't move fast.
- Per-cam queue depth 2-4 with drop-oldest: a slow cam never blocks others.
- Detector batch = up to `batch_size` frames gathered across cams each tick.
- One OCR worker, batch 8-16 crops across tracks/cams.
- Reconnect with backoff; ROI mask per cam to ignore sky/footpath.
"""
from __future__ import annotations
import queue
import threading
import time
from dataclasses import dataclass
from typing import Dict, List, Callable
import numpy as np

from .config import ANPRConfig
from .detector import PlateDetector
from .ocr import PlateOCR
from .pipeline import ANPRPipeline, PlateEvent
from .sampler import AdaptiveSampler
from .store import EvidenceStore, EvidenceCfg


@dataclass
class StreamSpec:
    cam_id: str
    rtsp: str
    roi: object = None


class StreamManager:
    def __init__(self, cfg: ANPRConfig, detector: PlateDetector, ocr: PlateOCR,
                 on_event: Callable[[PlateEvent], None] | None = None):
        self.cfg = cfg
        self.det = detector
        self.ocr = ocr
        self.on_event = on_event or (lambda e: None)
        self.store = EvidenceStore(EvidenceCfg(**cfg.evidence)) if cfg.evidence else None
        self.pipes: Dict[str, ANPRPipeline] = {}
        self.queues: Dict[str, queue.Queue] = {}
        self.samplers: Dict[str, AdaptiveSampler] = {}
        self.threads: List[threading.Thread] = []
        self.stop = threading.Event()

    def add_cam(self, cam_id: str):
        self.pipes[cam_id] = ANPRPipeline(self.det, self.ocr, self.cfg, self.on_event, self.store)
        self.queues[cam_id] = queue.Queue(maxsize=self.cfg.runtime.queue_per_cam)
        self.samplers[cam_id] = AdaptiveSampler(self.cfg.sampler)

    def push_frame(self, cam_id: str, frame: np.ndarray):
        """Ingest from capture thread: drop-oldest on full (never block)."""
        q = self.queues[cam_id]
        try:
            q.put_nowait(frame)
        except queue.Full:
            try:
                q.get_nowait()
            except queue.Empty:
                pass
            q.put_nowait(frame)

    def tick(self) -> List[PlateEvent]:
        """One scheduler step: gather latest frame per cam, single batched detect."""
        cams, frames = [], []
        for cid, q in self.queues.items():
            latest = None
            while not q.empty():
                try:
                    latest = q.get_nowait()
                except queue.Empty:
                    break
            if latest is not None:
                cams.append(cid)
                frames.append(latest)
        if not frames:
            return []
        B = self.cfg.pipeline.batch_size
        events: List[PlateEvent] = []
        for i in range(0, len(frames), B):
            chunk_c = cams[i: i + B]
            chunk_f = frames[i: i + B]
            det_lists = self.det.infer_batch(chunk_f)
            for cid, fr, dets in zip(chunk_c, chunk_f, det_lists):
                self.samplers[cid].notify(len(dets))  # crowd -> +fps for 2 s
                events += self.pipes[cid].process_sample(cid, fr, dets)
        return events

    # ---- RTSP capture (opencv) ----
    def start_rtsp(self, specs: List[StreamSpec]):
        try:
            import cv2
        except ImportError as e:
            raise RuntimeError("opencv required for RTSP ingest") from e
        for s in specs:
            self.add_cam(s.cam_id)
            t = threading.Thread(target=self._capture, args=(s, cv2), daemon=True)
            t.start()
            self.threads.append(t)
        t = threading.Thread(target=self._loop, daemon=True)
        t.start()
        self.threads.append(t)

    def _capture(self, spec: StreamSpec, cv2):
        # Watch fast (capture_fps, cheap scoring), detect only sampler picks.
        # Highway: 20fps watch -> 6-8 best frames; empty night road -> 2fps.
        sampler = self.samplers[spec.cam_id]
        watch_gap = 1.0 / max(1, self.cfg.sampler.capture_fps)
        last = 0.0
        while not self.stop.is_set():
            cap = cv2.VideoCapture(spec.rtsp)
            while not self.stop.is_set():
                ok, fr = cap.read()
                if not ok:
                    time.sleep(self.cfg.runtime.reconnect_s)
                    break
                now = time.time()
                if now - last < watch_gap:
                    continue
                last = now
                if spec.roi is not None:
                    x1, y1, x2, y2 = spec.roi
                    h, w = fr.shape[:2]
                    fr = fr[int(y1 * h): int(y2 * h), int(x1 * w): int(x2 * w)]
                for picked in sampler.offer(fr, now):
                    self.push_frame(spec.cam_id, picked)
            cap.release()

    def _loop(self):
        while not self.stop.is_set():
            self.tick()
            time.sleep(0.01)
