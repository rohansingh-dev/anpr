"""Typed config with yaml loader. No dependency beyond pyyaml."""
from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional
import yaml


@dataclass
class PipelineCfg:
    detect_fps: int = 6
    detect_size: int = 640
    batch_size: int = 16
    min_plate_w: int = 55
    min_plate_h: int = 16
    det_conf: float = 0.35
    det_iou: float = 0.45
    roi: Optional[Any] = None


@dataclass
class TrackCfg:
    iou_match: float = 0.3
    max_missed: int = 12
    min_hits: int = 2


@dataclass
class OcrCfg:
    weights: str = "models/anpr_ocr.onnx"
    batch_size: int = 8
    crops_per_track: int = 3
    min_sharpness: float = 60.0
    min_crop_w: int = 90
    charset: str = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    max_len: int = 12


@dataclass
class VoteCfg:
    window: int = 3
    min_agree: int = 2
    use_regex: bool = True


@dataclass
class SamplerCfg:
    capture_fps: int = 15       # watch rate (cheap scoring only)
    select_fps: int = 6         # detector rate on busy road
    idle_fps: int = 2           # detector rate on empty road
    busy_bonus: int = 2         # +fps for 2 s after crowded detection
    busy_boxes: int = 3
    window_s: float = 1.0
    min_gap_ms: float = 90.0
    motion_thresh: float = 4.0
    w_sharp: float = 0.4
    w_motion: float = 0.35
    w_edge: float = 0.25
    highway: bool = False       # preset switch, see configs


@dataclass
class RuntimeCfg:
    workers_detect: int = 1
    workers_ocr: int = 1
    queue_per_cam: int = 4
    reconnect_s: int = 3
    emit_json: bool = True


@dataclass
class VehicleCfg:
    min_w: int = 80   # px at detect scale; smaller vehicles too far for evidence
    min_h: int = 40


@dataclass
class ANPRConfig:
    pipeline: PipelineCfg = field(default_factory=PipelineCfg)
    track: TrackCfg = field(default_factory=TrackCfg)
    ocr: OcrCfg = field(default_factory=OcrCfg)
    vote: VoteCfg = field(default_factory=VoteCfg)
    sampler: SamplerCfg = field(default_factory=SamplerCfg)
    vehicle: VehicleCfg = field(default_factory=VehicleCfg)
    evidence: dict = field(default_factory=dict)  # -> EvidenceCfg kwargs
    runtime: RuntimeCfg = field(default_factory=RuntimeCfg)


def load_config(path: str | Path) -> ANPRConfig:
    d = yaml.safe_load(Path(path).read_text()) if Path(path).exists() else {}
    cfg = ANPRConfig()
    for section in ("pipeline", "track", "ocr", "vote", "sampler", "vehicle", "runtime"):
        sub = d.get(section, {})
        target = getattr(cfg, section)
        for k, v in sub.items():
            if hasattr(target, k):
                setattr(target, k, v)
    cfg.evidence = d.get("evidence", {})
    if cfg.sampler.highway:  # highway preset: watch faster, pick sharper
        cfg.sampler.capture_fps = max(cfg.sampler.capture_fps, 20)
        cfg.sampler.min_gap_ms = min(cfg.sampler.min_gap_ms, 70.0)
        cfg.sampler.w_motion = 0.45
        cfg.sampler.w_sharp = 0.35
        cfg.sampler.w_edge = 0.20
    return cfg
