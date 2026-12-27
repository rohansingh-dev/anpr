"""Crop quality gating — the main accuracy-per-watt lever.

OCR is only run on sharp, large, high-conf crops. A Laplacian-variance +
size + detector-confidence score picks top-K per track. Blur gates kill
~40-60% of junk OCR calls on surveillance footage (motion blur, rain).
"""
from __future__ import annotations
import numpy as np


def sharpness(gray: np.ndarray) -> float:
    """Variance of Laplacian without cv2 dependency."""
    g = gray.astype(np.float32)
    lap = (np.roll(g, 1, 0) + np.roll(g, -1, 0) +
           np.roll(g, 1, 1) + np.roll(g, -1, 1) - 4 * g)[1:-1, 1:-1]
    return float(lap.var())


def to_gray(crop: np.ndarray) -> np.ndarray:
    if crop.ndim == 2:
        return crop
    return (0.299 * crop[:, :, 2] + 0.587 * crop[:, :, 1] + 0.114 * crop[:, :, 0]).astype(np.uint8) \
        if crop.shape[2] == 3 else crop[:, :, 0]


def crop_score(crop: np.ndarray, det_conf: float) -> float:
    h, w = crop.shape[:2]
    area = min(1.0, (w * h) / (160.0 * 48.0))
    try:
        s = sharpness(to_gray(crop))
    except Exception:
        s = 0.0
    sharp = min(1.0, s / 200.0)
    return 0.5 * sharp + 0.3 * area + 0.2 * det_conf


def pick_best_crops(cands, k: int = 3):
    """cands: list of (score, crop). Returns top-k by score."""
    return [c for _, c in sorted(cands, key=lambda x: -x[0])[:k]]
