"""Adaptive frame sampler: pick the BEST `select_fps` frames per second.

Problem: uniform 6fps sampling wastes detector calls on empty road and can
miss the sharpest frame of a fast highway vehicle (motion blur varies a lot
frame-to-frame at 100 km/h).

Solution: watch at `capture_fps` (12-20, cheap), score every frame with
sub-millisecond proxies, emit only the top `select_fps` per 1 s window:
  score = w_sharp * sharpness + w_motion * motion + w_edge * edge_density
    sharpness  = Laplacian variance on 320px gray  -> clearest plates
    motion     = mean abs-diff vs previous frame in ROI -> vehicle present
    edge       = Sobel magnitude mean -> more vehicles = more edges
Empty road (best motion < thresh) -> emit only `idle_fps` (e.g. 2/s).
Crowded feedback (detector saw >=3 boxes) -> temporarily +2 fps.

Cost: ~1 ms/frame CPU at 256px with cv2 (~4 ms numpy fallback) vs ~12 ms
for every YOLO call saved per skipped frame. Memory bounded: only top ~2K
full frames buffered per window.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import time
import numpy as np


@dataclass
class SamplerCfg:
    capture_fps: int = 15
    select_fps: int = 6
    idle_fps: int = 2
    busy_bonus: int = 2          # +fps when detector reports crowd
    busy_boxes: int = 3          # boxes needed to count as crowd
    window_s: float = 1.0
    min_gap_ms: float = 90.0     # min spacing between emitted frames
    motion_thresh: float = 4.0   # below this the road is "empty"
    w_sharp: float = 0.4
    w_motion: float = 0.35
    w_edge: float = 0.25


def _small_gray(frame: np.ndarray, width: int = 256) -> np.ndarray:
    h, w = frame.shape[:2]
    s = width / max(1, w)
    nh = max(1, int(h * s))
    try:
        import cv2
        small = cv2.resize(frame, (width, nh), interpolation=cv2.INTER_LINEAR)
        return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    except ImportError:
        step = max(1, w // width)
        g = frame[::step, ::step]
        if g.ndim == 3:
            g = (0.299 * g[:, :, 2] + 0.587 * g[:, :, 1] + 0.114 * g[:, :, 0]).astype(np.uint8)
        return g


def frame_stats(gray: np.ndarray, prev: np.ndarray | None, roi=None):
    """All proxies on a 320px gray frame. Returns (sharp, motion, edge)."""
    g = gray.astype(np.float32)
    if roi is not None:
        x1, y1, x2, y2 = roi
        h, w = g.shape
        g = g[int(y1 * h): int(y2 * h), int(x1 * w): int(x2 * w)]
    lap = (np.roll(g, 1, 0) + np.roll(g, -1, 0) +
           np.roll(g, 1, 1) + np.roll(g, -1, 1) - 4 * g)[1:-1, 1:-1]
    sharp = float(lap.var())
    gx = np.abs(g[:, 2:] - g[:, :-2])[:, 1:-1]
    gy = np.abs(g[2:, :] - g[:-2, :])[1:-1, :]
    edge = float((gx.mean() + gy.mean()) / 2)
    motion = float(np.abs(g - prev).mean()) if prev is not None else 0.0
    return sharp, motion, edge


class AdaptiveSampler:
    """Per-camera selector. `offer(frame)` buffers; returns emitted frames
    at each window boundary (in timestamp order). Call `notify(nboxes)`
    with detector counts for crowd boost."""

    def __init__(self, cfg: SamplerCfg | None = None, roi=None):
        self.cfg = cfg or SamplerCfg()
        self.roi = roi
        self._prev: np.ndarray | None = None
        self._cands: list = []          # (score, ts, motion, frame)
        self._win_start: float | None = None
        self._boost_until: float = 0.0
        # running normalisers (avoid one bright frame hogging the window)
        self._s_max = 400.0
        self._e_max = 40.0

    def notify(self, nboxes: int):
        if nboxes >= self.cfg.busy_boxes:
            self._boost_until = time.time() + 2.0

    def _target_fps(self) -> int:
        base = self.cfg.select_fps
        if time.time() < self._boost_until:
            base += self.cfg.busy_bonus
        return base

    def offer(self, frame: np.ndarray, ts: float | None = None):
        """Feed every captured frame. Returns list of selected full frames
        (possibly empty) when a window closes."""
        ts = ts if ts is not None else time.time()
        if self._win_start is None:
            self._win_start = ts
        gray = _small_gray(frame)
        sharp, motion, edge = frame_stats(gray, self._prev, self.roi)
        self._prev = gray
        self._s_max = max(self._s_max * 0.999, sharp, 1.0)
        self._e_max = max(self._e_max * 0.999, edge, 1.0)
        score = (self.cfg.w_sharp * min(1.0, sharp / self._s_max) +
                 self.cfg.w_motion * min(1.0, motion / 50.0) +
                 self.cfg.w_edge * min(1.0, edge / self._e_max))
        self._cands.append((score, ts, motion, frame))
        # bound memory: keep only top 2K candidates
        K = self._target_fps()
        if len(self._cands) > 2 * K + 4:
            self._cands.sort(key=lambda c: -c[0])
            del self._cands[2 * K + 4:]
        if ts - self._win_start >= self.cfg.window_s:
            return self._close_window()
        return []

    def _close_window(self):
        K = self._target_fps()
        cands = sorted(self._cands, key=lambda c: -c[0])
        self._cands = []
        self._win_start = None
        if not cands:
            return []
        # idle road -> a couple of evenly spaced frames, nothing more
        if max(c[2] for c in cands) < self.cfg.motion_thresh:
            K = self.cfg.idle_fps
            cands = sorted(cands, key=lambda c: c[1])
            step = max(1, len(cands) // max(1, K))
            return [c[3] for c in cands[::step][:K]]
        # busy: greedy top-score with min time gap (diverse, no bursts)
        gap = self.cfg.min_gap_ms / 1000.0
        picked, picked_ts = [], []
        for score, ts, mo, fr in cands:
            if len(picked) >= K:
                break
            if all(abs(ts - t) >= gap for t in picked_ts):
                picked.append((ts, fr))
                picked_ts.append(ts)
        picked.sort(key=lambda p: p[0])
        return [fr for _, fr in picked]

    def flush(self):
        """Emit remainder at stream end."""
        if self._cands:
            return self._close_window()
        return []
