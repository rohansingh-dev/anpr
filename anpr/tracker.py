"""Minimal IoU tracker (ByteTrack-lite without scipy).

Why not DeepSORT: appearance embeddings cost more than the detector itself
on edge hardware. For ANPR, plates move linearly and slowly at 6fps, so
greedy IoU + missed-frame budget is enough and ~0.05ms/track.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Dict, Optional
import numpy as np


def iou(a, b) -> float:
    ax1, ay1, ax2, ay2 = a.x1, a.y1, a.x2, a.y2
    bx1, by1, bx2, by2 = b.x1, b.y1, b.x2, b.y2
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    ua = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1) + \
         max(0.0, bx2 - bx1) * max(0.0, by2 - by1) - inter
    return inter / ua if ua > 0 else 0.0


@dataclass
class Track:
    id: int
    box: object
    hits: int = 1
    missed: int = 0
    crops: list = field(default_factory=list)   # (score, crop_image)
    reads: list = field(default_factory=list)   # OCR strings
    done: bool = False


class Tracker:
    def __init__(self, iou_match: float = 0.3, max_missed: int = 12, min_hits: int = 2):
        self.iou_match = iou_match
        self.max_missed = max_missed
        self.min_hits = min_hits
        self.tracks: Dict[int, Track] = {}
        self._next = 0

    def update(self, dets) -> tuple:
        """Returns (live_tracks, expired_tracks). Expired = missed budget
        exhausted; caller uses them for close-out actions (OCR flush,
        no-plate vehicle evidence)."""
        # greedy match: sort by conf, attach to best unmatched track
        unmatched = set(self.tracks.keys())
        for d in sorted(dets, key=lambda x: -x.conf):
            best, best_i = None, 0.0
            for tid in list(unmatched):
                v = iou(d, self.tracks[tid].box)
                if v > best_i:
                    best, best_i = tid, v
            if best is not None and best_i >= self.iou_match:
                t = self.tracks[best]
                t.box = d
                t.hits += 1
                t.missed = 0
                unmatched.discard(best)
            else:
                self.tracks[self._next] = Track(self._next, d)
                self._next += 1
        expired = []
        for tid in unmatched:
            t = self.tracks[tid]
            t.missed += 1
            if t.missed > self.max_missed:
                t.done = True
                expired.append(t)
        for t in expired:
            del self.tracks[t.id]
        live = [t for t in self.tracks.values() if t.hits >= self.min_hits]
        return live, expired
