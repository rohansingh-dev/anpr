"""ESPCN-tiny super-resolution front-end for OCR crops (neural restoration).

Why: measured failures concentrate on small/low-sharpness crops (bus night
shot, distant plates). A 20k-param ESPCN x3 upscaler trained self-supervised
(downscaled crop -> original, no labels needed) recovers glyphs before OCR.
Gated: runs ONLY when crop width < 160px or sharpness < threshold, so the
per-vehicle cost stays ~2-4ms on GPU, ~zero otherwise.

Train:  python _archive/python_2026-10/scripts/train_sr.py  (uses dataset-2 + pseudo crops)
Export: torch.onnx (dynamic batch) -> models/sr_x3.onnx
Use:    anpr/superres.py SuperRes.upscale(crop) inside pipeline quality gate
"""
from __future__ import annotations
import torch
import torch.nn as nn


class ESPCN(nn.Module):
    def __init__(self, scale: int = 3, width: int = 64):
        super().__init__()
        self.scale = scale
        self.body = nn.Sequential(
            nn.Conv2d(3, width, 5, padding=2), nn.Tanh(),
            nn.Conv2d(width, width // 2, 3, padding=1), nn.Tanh(),
            nn.Conv2d(width // 2, 3 * scale * scale, 3, padding=1),
            nn.PixelShuffle(scale),
            nn.Sigmoid(),  # output in [0,1] like OCR pipeline input
        )

    def forward(self, x):
        return self.body(x)


class SuperRes:
    """ONNX (preferred) or torch backend. Returns None on any failure so the
    pipeline silently falls back to the raw crop."""

    def __init__(self, weights: str = "models/sr_x3.onnx", min_w: int = 160,
                 min_sharp: float = 90.0):
        self.min_w = min_w
        self.min_sharp = min_sharp
        self.session = None
        self.torch_model = None
        if weights and weights.endswith(".onnx"):
            try:
                import onnxruntime as ort
                from pathlib import Path
                if Path(weights).exists():
                    self.session = ort.InferenceSession(
                        weights, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
            except Exception:
                self.session = None
        elif weights and weights.endswith(".pt"):
            try:
                self.torch_model = ESPCN()
                self.torch_model.load_state_dict(
                    torch.load(weights, map_location="cpu", weights_only=True))
                self.torch_model.eval()
            except Exception:
                self.torch_model = None

    def needed(self, crop) -> bool:
        if crop.shape[1] < self.min_w:
            return True
        try:
            from .quality import sharpness, to_gray
            return sharpness(to_gray(crop)) < self.min_sharp
        except Exception:
            return False

    def upscale(self, crop):
        """BGR uint8 crop -> upscaled BGR uint8 crop (x3), or None to skip."""
        import numpy as np
        if self.session is None and self.torch_model is None:
            return None
        try:
            x = crop.astype("float32").transpose(2, 0, 1) / 255.0
            if self.session is not None:
                import numpy as _np
                y = self.session.run(None, {self.session.get_inputs()[0].name: x[None]})[0][0]
            else:
                with torch.no_grad():
                    y = self.torch_model(torch.from_numpy(x[None])).numpy()[0]
            y = (np.clip(y.transpose(1, 2, 0), 0, 1) * 255).astype("uint8")
            return y
        except Exception:
            return None
