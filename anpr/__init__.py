"""ANPR package: YOLO detect -> IoU track -> selective Awiros OCR -> vote."""
from .config import load_config, ANPRConfig
from .sampler import AdaptiveSampler, SamplerCfg
from .vehicle import link, contains
from .store import EvidenceStore, EvidenceCfg
from .detector import PlateDetector, Detection
from .tracker import Tracker, Track
from .quality import sharpness, crop_score, pick_best_crops
from .postprocess import normalise, is_valid_indian_plate, majority_vote
from .ocr import PlateOCR
from .pipeline import ANPRPipeline, PlateEvent
from .server import StreamManager
from .scene import detect_scene, box_dict, draw_scene, save_full_frame, grab_frame, dominant_color

__all__ = [
    "load_config", "ANPRConfig", "AdaptiveSampler", "SamplerCfg",
    "link", "contains", "EvidenceStore", "EvidenceCfg", "PlateDetector", "Detection",
    "Tracker", "Track", "sharpness", "crop_score", "pick_best_crops",
    "normalise", "is_valid_indian_plate", "majority_vote",
    "PlateOCR", "ANPRPipeline", "PlateEvent", "StreamManager",
    "detect_scene", "box_dict", "draw_scene", "save_full_frame", "grab_frame", "dominant_color",
]
