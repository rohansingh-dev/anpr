//! Scene JSON (schema v1): every vehicle and plate in one image, with rectangles in
//! pixels, 0..1 and 0..100 coordinates. Field names match the Python service
//! (`anpr/scene.py`) so existing integrations keep working; new fields are additive.

use serde::Serialize;

use crate::color::VehicleColor;
use crate::gate::ReadStatus;
use crate::types::BBox;

/// One rectangle in three coordinate systems.
#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct BoxDict {
    pub x1: i32,
    pub y1: i32,
    pub x2: i32,
    pub y2: i32,
    pub width: i32,
    pub height: i32,
    pub cx: f32,
    pub cy: f32,
    pub x1_norm: f32,
    pub y1_norm: f32,
    pub x2_norm: f32,
    pub y2_norm: f32,
    pub x1_pct: f32,
    pub y1_pct: f32,
    pub x2_pct: f32,
    pub y2_pct: f32,
}

fn r(v: f32, d: i32) -> f32 {
    let m = 10f32.powi(d);
    (v * m).round() / m
}

impl BoxDict {
    pub fn new(b: &BBox, w: u32, h: u32) -> Self {
        let (x1, y1, x2, y2) = (b.x1.round() as i32, b.y1.round() as i32, b.x2.round() as i32, b.y2.round() as i32);
        let (wf, hf) = (w.max(1) as f32, h.max(1) as f32);
        Self {
            x1,
            y1,
            x2,
            y2,
            width: (x2 - x1).max(0),
            height: (y2 - y1).max(0),
            cx: r((x1 + x2) as f32 / 2.0, 1),
            cy: r((y1 + y2) as f32 / 2.0, 1),
            x1_norm: r(x1 as f32 / wf, 4),
            y1_norm: r(y1 as f32 / hf, 4),
            x2_norm: r(x2 as f32 / wf, 4),
            y2_norm: r(y2 as f32 / hf, 4),
            x1_pct: r(100.0 * x1 as f32 / wf, 2),
            y1_pct: r(100.0 * y1 as f32 / hf, 2),
            x2_pct: r(100.0 * x2 as f32 / wf, 2),
            y2_pct: r(100.0 * y2 as f32 / hf, 2),
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct ScenePlate {
    pub plate_conf: f32,
    pub plate_bbox: BoxDict,
    /// Format-corrected text when valid, else the raw normalised read; `null` when not read.
    pub plate_text: Option<String>,
    pub plate_text_raw: Option<String>,
    pub ocr_conf: Option<f32>,
    /// Weakest character probability of the read.
    pub ocr_min_char_prob: Option<f32>,
    pub valid_format: bool,
    /// `read` | `uncertain` | `unreadable` | `not_a_plate` | `ocr_disabled`
    pub read_status: ReadStatus,
    /// Verifier probability that the box is a real plate (`null` without a verifier).
    pub verifier_score: Option<f32>,
    pub plate_format: Option<String>,
    pub state_code: Option<String>,
    pub state_name: Option<String>,
    pub rto_code: Option<String>,
    pub vehicle_index: Option<usize>,
}

#[derive(Debug, Clone, Serialize)]
pub struct SceneVehicle {
    pub vehicle_index: usize,
    pub vehicle_id: String,
    pub vehicle_type: String,
    /// `detector` (unified Indian model) | `coco_yolo` | `heuristic_aspect` | `plate_only`
    pub vehicle_type_source: &'static str,
    pub vehicle_type_conf: Option<f32>,
    pub vehicle_conf: Option<f32>,
    pub vehicle_color: VehicleColor,
    pub vehicle_color_name: String,
    pub vehicle_bbox: Option<BoxDict>,
    pub plates: Vec<ScenePlate>,
    pub plate: Option<ScenePlate>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ImageSize {
    pub width: u32,
    pub height: u32,
}

#[derive(Debug, Clone, Serialize)]
pub struct Counts {
    pub vehicles: usize,
    pub plates: usize,
    pub plates_read: usize,
    /// Plate-like boxes rejected by the verifier (not plates).
    pub plates_rejected: usize,
}

#[derive(Debug, Clone, Serialize, Default)]
pub struct Timings {
    pub decode_ms: f32,
    /// Both detection stages (`vehicle_ms + plate_ms` in `vehicle_first` mode).
    pub detect_ms: f32,
    pub vehicle_ms: f32,
    pub plate_ms: f32,
    pub verify_ms: f32,
    pub ocr_ms: f32,
    pub color_ms: f32,
    pub total_ms: f32,
}

#[derive(Debug, Clone, Serialize)]
pub struct Scene {
    pub schema_version: u32,
    pub timestamp: String,
    pub ts: f64,
    pub source: String,
    pub image: ImageSize,
    pub counts: Counts,
    pub vehicles: Vec<SceneVehicle>,
    pub plates: Vec<ScenePlate>,
    pub timings_ms: Timings,
    pub notes: Vec<&'static str>,
}

pub const NOTES: &[&str] = &[
    "bbox coordinates are pixels in the ORIGINAL full frame unless suffixed _norm (0..1) or _pct (0..100).",
    "read_status=read is the only state to act on; uncertain reads are shown for review, not_a_plate boxes were rejected by the plate verifier before OCR.",
    "vehicle_type_source=vehicle_detector or detector means the type came from an Indian vehicle detector; coco_yolo / heuristic_aspect are legacy fallbacks.",
    "In vehicle_first mode (default) plates are searched only inside detected vehicles, so a plate never comes without its vehicle.",
];
