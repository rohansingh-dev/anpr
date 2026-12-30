//! `Analyzer`: the models wired together.
//!
//! * `observe`  detections for one frame: vehicles (typed), plates (geometry, static-zone,
//!              motion and verifier gates, vehicle link, OCR quality). Used per frame by
//!              camera workers, then fed to the tracker. In `vehicle_first` mode (default)
//!              vehicles are found first and plates are searched only inside them (all
//!              vehicle crops packed into one plate-detector run); `full_frame` searches
//!              the whole frame for both at once.
//! * `read_plate` OCR + Indian format correction + acceptance gate for one plate box.
//! * `scene`    the stateless single-image API (`POST /api/v1/detect`).

use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

use crate::color::{ColorClassifier, VehicleColor, dominant_color, has_colour};
use crate::detector::{Detector, grouped_nms_indexed, is_plate_class, plan_regions};
use crate::engine::EngineOptions;
use crate::gate::{self, GateConfig, MotionMap, ReadStatus, Reject, StaticZoneConfig, StaticZones};
use crate::imageops::sharpness;
use crate::ocr::{OcrHead, PlateReader};
use crate::scene::{BoxDict, Counts, ImageSize, NOTES, Scene, ScenePlate, SceneVehicle, Timings};
use crate::types::{BBox, Detection, Frame, canonical_vehicle_type};
use crate::verifier::PlateVerifier;

/// How plates are searched.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum DetectMode {
    /// Two stages: find vehicles in the frame, then search for plates ONLY inside the
    /// vehicle crops (packed into one model input). Nothing off a vehicle (signs, shirts,
    /// walls, road texture) can become a plate, and small far plates are seen enlarged.
    #[default]
    VehicleFirst,
    /// One pass over the whole frame (plates and vehicles together). For close-up gate
    /// cameras where the vehicle is not fully in view.
    FullFrame,
}

impl DetectMode {
    pub fn as_str(self) -> &'static str {
        match self {
            DetectMode::VehicleFirst => "vehicle_first",
            DetectMode::FullFrame => "full_frame",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct AnalyzerConfig {
    pub engine: EngineOptions,
    /// Plate detector (class `plate`; may also carry vehicle classes).
    pub detector: PathBuf,
    /// Legacy COCO model used to type vehicles only when `detector` has no type classes.
    pub type_detector: Option<PathBuf>,
    /// Stage-1 vehicle detector for `vehicle_first` (Indian 7-class `anpr_veh7_*.onnx`,
    /// or a COCO model). `None`: vehicles come from `detector` (+ `type_detector`).
    pub vehicle_detector: Option<PathBuf>,
    pub ocr: Option<PathBuf>,
    pub ocr_charset: Option<PathBuf>,
    pub verifier: Option<PathBuf>,
    pub color_model: Option<PathBuf>,
    pub plate_conf: f32,
    pub vehicle_conf: f32,
    pub nms_iou: f32,
    pub detect_mode: DetectMode,
    /// `vehicle_first`: at most this many vehicles (largest first) are searched per frame.
    pub max_vehicle_crops: usize,
    /// `vehicle_first`: vehicles whose shorter side is below this (pixels) are skipped
    /// (their plates are too small to read).
    pub min_vehicle_px: f32,
    /// `vehicle_first`: margin added around each vehicle box (fraction per side).
    pub crop_margin: f32,
    /// `vehicle_first`: vehicle crops packed into one plate-detector run (1 = one run
    /// per vehicle; up to 4 -> 2x2 mosaic; up to 9 -> 3x3).
    pub crops_per_run: usize,
    /// `vehicle_first`: largest enlargement of a small vehicle crop.
    pub max_crop_upscale: f32,
    /// Optional COCO model (with a `person` class) that removes vehicle boxes which are
    /// really a person: models without a person class label a walker as the nearest type.
    pub person_detector: Option<PathBuf>,
    /// Vehicle boxes covering more than this share of the frame (or ROI) are dropped
    /// unless their confidence is at least `big_vehicle_conf`: fog, glare and night noise
    /// make detectors return the whole picture as one "vehicle". 1.0 = off.
    pub max_vehicle_area_frac: f32,
    pub big_vehicle_conf: f32,
    /// A vehicle the vehicle detector is at least this sure of is never removed as "only a
    /// person": the COCO model often misses the motorcycle under a rider. 1.0 = always check.
    pub person_keep_conf: f32,
}

impl Default for AnalyzerConfig {
    fn default() -> Self {
        Self {
            engine: EngineOptions::default(),
            detector: PathBuf::from("models/anpr_det.onnx"),
            type_detector: None,
            vehicle_detector: None,
            ocr: Some(PathBuf::from("models/anpr_ocr_nrtr.onnx")),
            ocr_charset: None,
            verifier: Some(PathBuf::from("models/plate_verifier.onnx")),
            color_model: None,
            plate_conf: 0.35,
            vehicle_conf: 0.40,
            nms_iou: 0.60,
            detect_mode: DetectMode::VehicleFirst,
            max_vehicle_crops: 18,
            min_vehicle_px: 40.0,
            crop_margin: 0.08,
            crops_per_run: 9,
            max_crop_upscale: 3.0,
            person_detector: None,
            max_vehicle_area_frac: 0.6,
            big_vehicle_conf: 0.55,
            person_keep_conf: 0.60,
        }
    }
}

/// A plate that stands still is kept when it sits on a vehicle and the verifier is at least
/// this sure: a stopped or parked vehicle, not a crack or a sign.
const STILL_PLATE_VERIFIER: f32 = 0.90;

/// How long a seen person is remembered (`SiteState::people`).
const PERSON_MEMORY_MS: i64 = 2500;

/// Share of the smaller box covered by the overlap of `a` and `b` (0..1).
fn overlap_of_smaller(a: &BBox, b: &BBox) -> f32 {
    let i = intersect(a, b);
    let inter = (i.x2 - i.x1).max(0.0) * (i.y2 - i.y1).max(0.0);
    let small = a.area().min(b.area());
    if small <= 0.0 { 0.0 } else { inter / small }
}

/// A typed vehicle in one frame.
#[derive(Debug, Clone, Serialize)]
pub struct VehicleObs {
    pub bbox: BBox,
    pub conf: f32,
    pub vehicle_type: String,
    pub type_source: &'static str,
    pub type_conf: Option<f32>,
}

/// A plate candidate in one frame, with every gate's verdict.
#[derive(Debug, Clone, Serialize)]
pub struct PlateObs {
    pub bbox: BBox,
    pub conf: f32,
    pub verifier: Option<f32>,
    /// First gate that rejected it; `None` = accepted candidate.
    pub reject: Option<Reject>,
    /// Index into `FrameObs::vehicles` of the tightest vehicle containing it.
    pub vehicle: Option<usize>,
    /// 0..1 OCR-worthiness (size x focus x verifier).
    pub quality: f32,
    pub motion: Option<f32>,
}

#[derive(Debug, Clone, Serialize, Default)]
pub struct FrameObs {
    pub vehicles: Vec<VehicleObs>,
    pub plates: Vec<PlateObs>,
    /// Both detection stages.
    pub detect_ms: f32,
    /// Stage 1 (vehicles) and stage 2 (plate search) of `detect_ms`.
    pub vehicle_ms: f32,
    pub plate_ms: f32,
    /// Vehicles whose crops were searched for plates (`vehicle_first`).
    pub vehicles_searched: usize,
    pub verify_ms: f32,
}

impl FrameObs {
    pub fn accepted_plates(&self) -> impl Iterator<Item = (usize, &PlateObs)> {
        self.plates.iter().enumerate().filter(|(_, p)| p.reject.is_none())
    }
}

/// Per-camera state for the temporal gates.
#[derive(Debug, Clone)]
pub struct SiteState {
    pub motion: MotionMap,
    pub zones: StaticZones,
    /// People seen lately (time, box): a person walking out of the picture is no longer
    /// recognised once only head and shoulders are in view, and must not become a vehicle.
    pub people: Vec<(i64, BBox)>,
}

impl SiteState {
    pub fn new(zones: StaticZoneConfig) -> Self {
        Self { motion: MotionMap::new(64), zones: StaticZones::new(zones), people: Vec::new() }
    }
}

/// OCR result after format correction and the acceptance gate.
#[derive(Debug, Clone, Serialize)]
pub struct PlateReading {
    /// Corrected text when valid, else the raw normalised read.
    pub text: String,
    pub raw: String,
    pub conf: f32,
    pub min_char_prob: f32,
    pub valid: bool,
    pub status: ReadStatus,
    pub info: anpr_plate::PlateInfo,
}

#[derive(Debug, Clone, Serialize)]
pub struct ModelInfo {
    pub detect_mode: &'static str,
    pub detector: String,
    pub detector_classes: Vec<String>,
    pub detector_input: [usize; 2],
    pub detector_provider: String,
    pub vehicle_detector: Option<String>,
    pub vehicle_detector_classes: Option<Vec<String>>,
    pub vehicle_types_from: &'static str,
    pub ocr: Option<String>,
    pub ocr_head: Option<&'static str>,
    pub ocr_provider: Option<String>,
    pub verifier: Option<String>,
    pub verifier_threshold: Option<f32>,
    pub color: &'static str,
}

/// Options of one `scene` call.
#[derive(Debug, Clone)]
pub struct SceneOptions {
    pub do_ocr: bool,
    pub source: String,
    pub roi: Option<BBox>,
    /// OCR even boxes the verifier rejected (debugging only; they stay `not_a_plate`).
    pub ocr_rejected: bool,
    /// Per-request confidence overrides.
    pub plate_conf: Option<f32>,
    pub vehicle_conf: Option<f32>,
    /// Per-request detection mode; `None` = the configured one.
    pub detect_mode: Option<DetectMode>,
}

impl Default for SceneOptions {
    fn default() -> Self {
        Self { do_ocr: true, source: String::new(), roi: None, ocr_rejected: false, plate_conf: None, vehicle_conf: None, detect_mode: None }
    }
}

pub struct Analyzer {
    pub cfg: AnalyzerConfig,
    det: Detector,
    typer: Option<Detector>,
    typed_detector: bool,
    /// Dedicated vehicle detector: stage 1 of `vehicle_first`, and the vehicle list of
    /// `full_frame` too when configured.
    vdet: Option<Detector>,
    /// `detector` has vehicle classes of its own.
    det_has_vehicles: bool,
    /// Configured default mode (`vehicle_first` falls back to `full_frame` without a
    /// vehicle source); cameras and requests may override it.
    mode: DetectMode,
    ocr: Option<PlateReader>,
    verifier: Option<PlateVerifier>,
    color: Option<ColorClassifier>,
    /// COCO model used only to tell people from vehicles (see `AnalyzerConfig::person_detector`).
    person: Option<Detector>,
}

fn is_plate(d: &Detection) -> bool {
    is_plate_class(d.class_id, &d.label)
}

/// Plate or vehicle class (the classes a plate model's pass keeps before NMS).
fn is_plate_or_vehicle(class_id: usize, label: &str) -> bool {
    is_plate_class(class_id, label) || is_vehicle_label(label)
}

/// The model has typed vehicle classes (car, motorcycle, ...), not just `vehicle`.
fn has_typed_classes(d: &Detector) -> bool {
    d.names().iter().any(|n| canonical_vehicle_type(n).is_some())
}

/// Largest `g` with `g * g <= n` (mosaic grid side for a crops-per-run budget).
fn grid_side(n: usize) -> usize {
    let mut g = 1;
    while (g + 1) * (g + 1) <= n {
        g += 1;
    }
    g
}

fn intersect(a: &BBox, b: &BBox) -> BBox {
    BBox::new(a.x1.max(b.x1), a.y1.max(b.y1), a.x2.min(b.x2), a.y2.min(b.y2))
}

/// Vehicle classes of any detector (Indian types, COCO names, legacy `vehicle`).
fn is_vehicle_label(label: &str) -> bool {
    label.eq_ignore_ascii_case("vehicle") || canonical_vehicle_type(label).is_some()
}

/// Aspect-only legacy fallback (identical thresholds to the Python service).
pub fn heuristic_vehicle_type(b: &BBox) -> &'static str {
    let ar = b.w() / b.h().max(1.0);
    if ar < 0.75 {
        "motorcycle"
    } else if ar < 1.35 {
        "tempo_auto"
    } else if ar < 2.0 {
        "car"
    } else {
        "truck"
    }
}

fn plate_valid(text: &str) -> bool {
    possible_plate(&anpr_plate::format_correct(text).0)
}

/// A valid plate that can exist. The loose rule for old plates takes any state code with four
/// digits at the end; none ever began with five letters: `DLJSCQ0438` is a misread `DL3SCQ0438`.
fn possible_plate(text: &str) -> bool {
    anpr_plate::is_valid(text) && !(text.len() > 4 && text.bytes().take(5).all(|c| c.is_ascii_uppercase()))
}

impl Analyzer {
    pub fn load(cfg: AnalyzerConfig) -> Result<Self> {
        let det = Detector::load(&cfg.detector, &cfg.engine).with_context(|| format!("detector {}", cfg.detector.display()))?;
        let typed_detector = det.names().iter().any(|n| {
            let c = canonical_vehicle_type(n);
            c.is_some() && !n.eq_ignore_ascii_case("vehicle")
        });
        // loaded in both modes: cameras/requests can pick the mode per call
        let vdet = match &cfg.vehicle_detector {
            Some(p) => {
                let d = Detector::load(p, &cfg.engine).with_context(|| format!("vehicle detector {}", p.display()))?;
                if !d.names().iter().any(|n| is_vehicle_label(n)) {
                    anyhow::bail!("vehicle detector {} has no vehicle classes ({:?})", p.display(), d.names());
                }
                Some(d)
            }
            None => None,
        };
        // the COCO typer only types vehicles that come without a type: not needed (and not
        // loaded, to save memory on small boards) when a typed vehicle detector is set
        let vdet_typed = vdet.as_ref().is_some_and(has_typed_classes);
        let typer = match (&cfg.type_detector, typed_detector || vdet_typed) {
            (Some(p), false) => Some(Detector::load(p, &cfg.engine).with_context(|| format!("type detector {}", p.display()))?),
            _ => None,
        };
        let ocr = match &cfg.ocr {
            Some(p) => Some(PlateReader::load(p, cfg.ocr_charset.as_deref(), &cfg.engine).with_context(|| format!("ocr {}", p.display()))?),
            None => None,
        };
        let verifier = match &cfg.verifier {
            Some(p) if p.exists() => Some(PlateVerifier::load(p, &cfg.engine, None).with_context(|| format!("verifier {}", p.display()))?),
            Some(p) => {
                tracing::warn!(path = %p.display(), "plate verifier model not found; false-positive protection is reduced");
                None
            }
            None => None,
        };
        let color = match &cfg.color_model {
            Some(p) => Some(ColorClassifier::load(p, &cfg.engine).with_context(|| format!("colour model {}", p.display()))?),
            None => None,
        };
        if !det.names().is_empty() && !det.names().iter().enumerate().any(|(i, n)| is_plate_class(i, n)) {
            anyhow::bail!(
                "detector {} has no plate class (classes {:?}); models.detector must be the plate model",
                cfg.detector.display(),
                det.names()
            );
        }
        let person = match &cfg.person_detector {
            Some(p) if p.exists() => {
                let d = Detector::load(p, &cfg.engine).with_context(|| format!("person detector {}", p.display()))?;
                if d.has_class("person") {
                    Some(d)
                } else {
                    tracing::warn!(path = %p.display(), "person detector has no `person` class; people may be reported as vehicles");
                    None
                }
            }
            Some(p) => {
                tracing::warn!(path = %p.display(), "person detector model not found; people may be reported as vehicles");
                None
            }
            None => None,
        };
        let det_has_vehicles = det.names().iter().any(|n| is_vehicle_label(n));
        let has_vehicle_source = vdet.is_some() || det_has_vehicles || typer.is_some();
        let mode = if cfg.detect_mode == DetectMode::VehicleFirst && !has_vehicle_source {
            tracing::warn!("detect.mode = vehicle_first needs a vehicle detector (models.vehicle_detector); falling back to full_frame");
            DetectMode::FullFrame
        } else {
            cfg.detect_mode
        };
        Ok(Self { cfg, det, typer, typed_detector, vdet, det_has_vehicles, mode, ocr, verifier, color, person })
    }

    /// The configured default detection mode.
    pub fn detect_mode(&self) -> DetectMode {
        self.mode
    }

    /// A model that finds vehicles is loaded (needed by `vehicle_first`).
    pub fn has_vehicle_source(&self) -> bool {
        self.vdet.is_some() || self.det_has_vehicles || self.typer.is_some()
    }

    /// The mode a call runs in: the requested one (per camera / per request) or the
    /// configured default; `vehicle_first` without a vehicle source runs `full_frame`.
    pub fn effective_mode(&self, requested: Option<DetectMode>) -> DetectMode {
        match requested.unwrap_or(self.mode) {
            DetectMode::VehicleFirst if !self.has_vehicle_source() => DetectMode::FullFrame,
            m => m,
        }
    }

    pub fn info(&self) -> ModelInfo {
        let (h, w) = self.det.input_size();
        ModelInfo {
            detect_mode: self.mode.as_str(),
            detector: self.det.path().display().to_string(),
            detector_classes: self.det.names().to_vec(),
            detector_input: [h, w],
            detector_provider: self.det.provider().to_string(),
            vehicle_detector: self.vdet.as_ref().map(|d| d.path().display().to_string()),
            vehicle_detector_classes: self.vdet.as_ref().map(|d| d.names().to_vec()),
            vehicle_types_from: if let Some(v) = &self.vdet {
                if v.has_class("person") {
                    "coco_yolo"
                } else if has_typed_classes(v) {
                    "vehicle_detector"
                } else if self.typer.is_some() {
                    "coco_yolo"
                } else {
                    "heuristic_aspect"
                }
            } else if self.typed_detector {
                "detector"
            } else if self.typer.is_some() {
                "coco_yolo"
            } else {
                "heuristic_aspect"
            },
            ocr: self.ocr.as_ref().map(|o| o.path().display().to_string()),
            ocr_head: self.ocr.as_ref().map(|o| match o.head() {
                OcrHead::Nrtr => "nrtr",
                OcrHead::Ctc => "ctc",
                OcrHead::Slots => "slots",
            }),
            ocr_provider: self.ocr.as_ref().map(|o| o.provider().to_string()),
            verifier: self.verifier.as_ref().and(self.cfg.verifier.as_ref()).map(|p| p.display().to_string()),
            verifier_threshold: self.verifier.as_ref().map(|v| v.threshold()),
            color: if self.color.is_some() { "classifier" } else { "hsv_heuristic" },
        }
    }

    pub fn has_ocr(&self) -> bool {
        self.ocr.is_some()
    }
    pub fn has_verifier(&self) -> bool {
        self.verifier.is_some()
    }

    fn type_vehicles(&self, frame: &Frame<'_>, roi: Option<BBox>, dets: &[Detection], vconf: f32) -> Result<Vec<VehicleObs>> {
        if !self.typed_detector {
            return self.type_generic(frame, roi, dets, vconf);
        }
        let mut out: Vec<VehicleObs> = Vec::new();
        for d in dets.iter().filter(|d| is_vehicle_label(&d.label) && d.conf >= vconf) {
            if let Some(t) = canonical_vehicle_type(&d.label) {
                out.push(VehicleObs { bbox: d.bbox, conf: d.conf, vehicle_type: t.to_string(), type_source: "detector", type_conf: Some(d.conf) });
            }
        }
        // biggest first (stable indices for linking)
        out.sort_by(|a, b| b.bbox.area().total_cmp(&a.bbox.area()));
        Ok(out)
    }

    /// Untyped (`vehicle`) boxes typed by the COCO typer (IoU match), else by aspect ratio;
    /// COCO vehicles no generic box covers are added. Biggest first.
    fn type_generic(&self, frame: &Frame<'_>, roi: Option<BBox>, dets: &[Detection], vconf: f32) -> Result<Vec<VehicleObs>> {
        let mut out: Vec<VehicleObs> = Vec::new();
        let generic: Vec<&Detection> = dets.iter().filter(|d| is_vehicle_label(&d.label) && d.conf >= vconf).collect();
        let coco: Vec<Detection> = match &self.typer {
            // classes filtered BEFORE NMS: a rider's `person` box must not suppress the bike
            Some(t) => t.detect_classes(frame, roi, vconf, self.cfg.nms_iou, |_, l| {
                matches!(l, "car" | "truck" | "bus" | "motorcycle" | "bicycle" | "train")
            })?,
            None => Vec::new(),
        };
        let mut used = vec![false; coco.len()];
        for g in &generic {
            let best = coco.iter().enumerate().map(|(i, c)| (i, g.bbox.iou(&c.bbox))).max_by(|a, b| a.1.total_cmp(&b.1));
            match best {
                Some((i, iou)) if iou >= 0.25 => {
                    used[i] = true;
                    out.push(VehicleObs {
                        bbox: g.bbox,
                        conf: g.conf,
                        vehicle_type: coco[i].label.clone(),
                        type_source: "coco_yolo",
                        type_conf: Some(coco[i].conf),
                    });
                }
                _ => out.push(VehicleObs {
                    bbox: g.bbox,
                    conf: g.conf,
                    vehicle_type: heuristic_vehicle_type(&g.bbox).to_string(),
                    type_source: "heuristic_aspect",
                    type_conf: None,
                }),
            }
        }
        for (i, c) in coco.iter().enumerate() {
            if !used[i] && !generic.iter().any(|g| g.bbox.iou(&c.bbox) >= 0.3) {
                out.push(VehicleObs { bbox: c.bbox, conf: c.conf, vehicle_type: c.label.clone(), type_source: "coco_yolo", type_conf: Some(c.conf) });
            }
        }
        // biggest first (stable indices for linking)
        out.sort_by(|a, b| b.bbox.area().total_cmp(&a.bbox.area()));
        Ok(out)
    }

    /// Detect + type + gate one frame. `site` enables the temporal gates (motion, static
    /// zones) for camera streams; pass `None` for single images.
    pub fn observe(&self, frame: &Frame<'_>, roi: Option<BBox>, gate: &GateConfig, site: Option<(&mut SiteState, i64)>) -> Result<FrameObs> {
        self.observe_with(frame, roi, gate, site, None, None)
    }

    /// `observe` with optional plate / vehicle confidence overrides.
    pub fn observe_with(
        &self,
        frame: &Frame<'_>,
        roi: Option<BBox>,
        gate: &GateConfig,
        site: Option<(&mut SiteState, i64)>,
        plate_conf: Option<f32>,
        vehicle_conf: Option<f32>,
    ) -> Result<FrameObs> {
        self.observe_full(frame, roi, gate, site, plate_conf, vehicle_conf, None)
    }

    /// `observe` with every per-call option: confidence overrides and the detection mode
    /// (`None` = the configured one; cameras pass theirs).
    #[allow(clippy::too_many_arguments)]
    pub fn observe_full(
        &self,
        frame: &Frame<'_>,
        roi: Option<BBox>,
        gate: &GateConfig,
        site: Option<(&mut SiteState, i64)>,
        plate_conf: Option<f32>,
        vehicle_conf: Option<f32>,
        mode: Option<DetectMode>,
    ) -> Result<FrameObs> {
        let t0 = Instant::now();
        let pconf = plate_conf.unwrap_or(self.cfg.plate_conf).clamp(0.01, 0.99);
        let vconf = vehicle_conf.unwrap_or(self.cfg.vehicle_conf).clamp(0.01, 0.99);
        let (fw, fh) = (frame.width as f32, frame.height as f32);
        let nms = self.cfg.nms_iou;
        let mode = self.effective_mode(mode);
        let margin = self.cfg.crop_margin.clamp(0.0, 0.5);
        // plate -> vehicle link tolerance (a crop reaches `margin` beyond its vehicle)
        let link_m = if mode == DetectMode::VehicleFirst { margin.max(0.15) } else { 0.15 };
        let mut vehicle_ms = 0.0f32;
        let mut searched = 0usize;
        let mut site = site;
        // plates, each with the vehicle whose crop found it (vehicle_first mosaic runs)
        let (vehicles, plate_dets): (Vec<VehicleObs>, Vec<(Option<usize>, Detection)>) = match mode {
            DetectMode::FullFrame => {
                let dets = self.det.detect_classes(frame, roi, pconf.min(vconf), nms, is_plate_or_vehicle)?;
                let vehicles = match &self.vdet {
                    Some(vd) => self.vehicles_from(vd, frame, roi, vconf)?,
                    None => self.type_vehicles(frame, roi, &dets, vconf)?,
                };
                let vehicles = self.clean_vehicles(frame, roi, vehicles, site.as_mut().map(|(s, t)| (&mut **s, *t)))?;
                (vehicles, dets.into_iter().filter(|d| is_plate(d) && d.conf >= pconf).map(|d| (None, d)).collect())
            }
            DetectMode::VehicleFirst => {
                // stage 1: vehicles over the frame (ROI). When the plate model also has vehicle
                // classes, that one pass yields full-frame plate boxes too (used below).
                let (vehicles, stage1_plates): (Vec<VehicleObs>, Option<Vec<Detection>>) = if let Some(vd) = &self.vdet {
                    (self.vehicles_from(vd, frame, roi, vconf)?, None)
                } else if self.det_has_vehicles {
                    let dets = self.det.detect_classes(frame, roi, pconf.min(vconf), nms, is_plate_or_vehicle)?;
                    let vehicles = self.type_vehicles(frame, roi, &dets, vconf)?;
                    (vehicles, Some(dets.into_iter().filter(|d| is_plate(d) && d.conf >= pconf).collect()))
                } else {
                    (self.type_vehicles(frame, roi, &[], vconf)?, None)
                };
                let vehicles = self.clean_vehicles(frame, roi, vehicles, site.as_mut().map(|(s, t)| (&mut **s, *t)))?;
                vehicle_ms = t0.elapsed().as_secs_f32() * 1000.0;

                // stage 2: plates are searched only inside vehicles (crops clipped to the ROI)
                let bounds = roi.map(|r| r.clamp(fw, fh)).filter(|r| r.w() >= 2.0 && r.h() >= 2.0).unwrap_or_else(|| frame.full_box());
                let mut owners: Vec<usize> = Vec::new();
                let mut regions: Vec<BBox> = Vec::new();
                for (i, v) in vehicles.iter().enumerate() {
                    if regions.len() >= self.cfg.max_vehicle_crops.max(1) {
                        break;
                    }
                    if v.bbox.w().min(v.bbox.h()) < self.cfg.min_vehicle_px {
                        continue;
                    }
                    let r = intersect(&v.bbox.expand(margin, margin, fw, fh), &bounds);
                    if r.x2 - r.x1 >= 2.0 && r.y2 - r.y1 >= 2.0 {
                        owners.push(i);
                        regions.push(r);
                    }
                }
                searched = regions.len();
                // Never draw a crop smaller than one full-frame pass would: small, far vehicles
                // are packed into 2x2/3x3 mosaics (and enlarged); near, large ones are served by
                // a full-frame pass (free when stage 1 already ran the plate model).
                let (in_h, in_w) = self.det.input_size();
                let s_ff = (in_w as f32 / bounds.w().max(1.0)).min(in_h as f32 / bounds.h().max(1.0));
                let mut plan = plan_regions(&regions, in_h, in_w, grid_side(self.cfg.crops_per_run.clamp(1, 16)), self.cfg.max_crop_upscale, s_ff);
                // one near vehicle: its own crop run costs the same single inference as a
                // full-frame pass and draws it at least as large; several: one full-frame pass
                if stage1_plates.is_none() && plan.big.len() == 1 {
                    plan.runs.push(vec![plan.big[0]]);
                    plan.big.clear();
                }
                // NMS index: 0 = full-frame pass, k + 1 = found in vehicle k's crop
                let mut found: Vec<(usize, Detection)> = Vec::new();
                if !plan.runs.is_empty() {
                    for (ri, d) in self.det.detect_regions(frame, &regions, &plan.runs, &bounds, pconf, nms, self.cfg.max_crop_upscale, is_plate_class)? {
                        found.push((owners[ri] + 1, d));
                    }
                }
                let full = match stage1_plates {
                    Some(p) => p,
                    None if !plan.big.is_empty() => self.det.detect_classes(frame, roi, pconf, nms, is_plate_class)?,
                    None => Vec::new(),
                };
                // full-frame boxes count only when they sit on a vehicle
                for d in full {
                    if vehicles.iter().any(|v| d.bbox.center_inside(&v.bbox, link_m)) {
                        found.push((0, d));
                    }
                }
                let merged = grouped_nms_indexed(found, nms);
                (vehicles, merged.into_iter().map(|(o, d)| (o.checked_sub(1), d)).collect())
            }
        };
        // The crop a plate was found in says nothing: it shows the neighbours too.
        let boxes: Vec<BBox> = vehicles.iter().map(|v| v.bbox).collect();
        let mut plates: Vec<PlateObs> = plate_dets
            .iter()
            .map(|(_, d)| {
                let link = vehicle_of_plate(&d.bbox, &boxes);
                PlateObs { bbox: d.bbox, conf: d.conf, verifier: None, reject: gate::check_geometry(&d.bbox, gate), vehicle: link, quality: 0.0, motion: None }
            })
            .collect();
        let detect_ms = t0.elapsed().as_secs_f32() * 1000.0;
        let plate_ms = if mode == DetectMode::VehicleFirst { (detect_ms - vehicle_ms).max(0.0) } else { 0.0 };

        // Plates that stand still but sit on a vehicle: the verifier decides below.
        let mut still: Vec<Option<Reject>> = vec![None; plates.len()];
        let can_verify = gate.use_verifier && self.verifier.is_some();
        if let Some((site, ts_ms)) = site {
            site.motion.update(frame);
            let boxes: Vec<BBox> = plates.iter().map(|p| p.bbox).collect();
            let statics = if gate.static_zones { site.zones.observe(ts_ms, &boxes) } else { vec![false; boxes.len()] };
            for ((p, is_static), still) in plates.iter_mut().zip(statics).zip(still.iter_mut()) {
                if p.reject.is_some() {
                    continue;
                }
                let on_vehicle = can_verify && p.vehicle.is_some();
                if is_static {
                    *(if on_vehicle { &mut *still } else { &mut p.reject }) = Some(Reject::StaticZone);
                    continue;
                }
                if gate.min_motion > 0.0 && site.motion.warmed_up() {
                    let m = site.motion.activity(&p.bbox);
                    p.motion = Some(m);
                    if m < gate.min_motion {
                        *(if on_vehicle { &mut *still } else { &mut p.reject }) = Some(Reject::NoMotion);
                    }
                }
            }
        }

        let t1 = Instant::now();
        if gate.use_verifier {
            if let Some(v) = &self.verifier {
                let idx: Vec<usize> = plates.iter().enumerate().filter(|(_, p)| p.reject.is_none()).map(|(i, _)| i).collect();
                let boxes: Vec<BBox> = idx.iter().map(|&i| plates[i].bbox).collect();
                let scores = v.score(frame, &boxes)?;
                let thr = gate.verifier_threshold.unwrap_or(v.threshold());
                for (&i, s) in idx.iter().zip(scores) {
                    plates[i].verifier = Some(s);
                    if s < thr {
                        plates[i].reject = Some(Reject::NotAPlate);
                    } else if s < STILL_PLATE_VERIFIER {
                        plates[i].reject = still[i];
                    }
                }
            }
        }
        let verify_ms = t1.elapsed().as_secs_f32() * 1000.0;
        for p in plates.iter_mut() {
            if p.reject.is_none() && gate.require_vehicle && p.vehicle.is_none() {
                p.reject = Some(Reject::NoVehicle);
            }
            if p.reject.is_none() {
                let q_size = ((p.bbox.w() - 24.0) / 116.0).clamp(0.0, 1.0);
                let q_sharp = (sharpness(frame, &p.bbox) / 400.0).clamp(0.0, 1.0);
                let q_ver = p.verifier.map(|s| s.clamp(0.0, 1.0).sqrt()).unwrap_or(1.0);
                p.quality = (0.15 + 0.85 * (0.6 * q_size + 0.4 * q_sharp)) * q_ver * p.conf.clamp(0.0, 1.0).sqrt();
            }
        }
        Ok(FrameObs { vehicles, plates, detect_ms, vehicle_ms, plate_ms, vehicles_searched: searched, verify_ms })
    }

    /// Drops vehicle boxes that are not vehicles: near-whole-picture boxes of modest
    /// confidence (fog, glare, night noise), and boxes that are a person with no vehicle
    /// under them (needs `person_detector`). Order (biggest first) is kept.
    fn clean_vehicles(&self, frame: &Frame<'_>, roi: Option<BBox>, mut vehicles: Vec<VehicleObs>, memory: Option<(&mut SiteState, i64)>) -> Result<Vec<VehicleObs>> {
        let (fw, fh) = (frame.width as f32, frame.height as f32);
        let bounds = roi.map(|r| r.clamp(fw, fh)).filter(|r| r.w() >= 2.0 && r.h() >= 2.0).unwrap_or_else(|| frame.full_box());
        let max_frac = self.cfg.max_vehicle_area_frac;
        if max_frac < 1.0 {
            let limit = max_frac.max(0.05) * bounds.area().max(1.0);
            vehicles.retain(|v| v.bbox.clamp(fw, fh).area() <= limit || v.conf >= self.cfg.big_vehicle_conf);
        }
        // Every box is checked, whatever its shape: a person cut off by the picture's edge
        // (only head and shoulders in view) gives a square or wide box.
        let Some(pd) = &self.person else { return Ok(vehicles) };
        // Cameras look for people in every picture (to remember them); single pictures
        // only when there is a vehicle box to check.
        if vehicles.is_empty() && memory.is_none() {
            return Ok(vehicles);
        }
        let coco = pd.detect_classes(frame, roi, 0.25, self.cfg.nms_iou, |_, l| {
            matches!(l, "person" | "car" | "truck" | "bus" | "motorcycle" | "bicycle")
        })?;
        let people: Vec<&Detection> = coco.iter().filter(|d| d.label == "person").collect();
        // where people were in the last moments (cameras only)
        let mut recent: Vec<BBox> = Vec::new();
        if let Some((site, now)) = memory {
            site.people.retain(|(t, _)| (0..=PERSON_MEMORY_MS).contains(&(now - *t)));
            recent = site.people.iter().map(|(_, b)| *b).collect();
            site.people.extend(people.iter().map(|p| (now, p.bbox)));
        }
        if people.is_empty() && recent.is_empty() {
            return Ok(vehicles);
        }
        let machines: Vec<&Detection> = coco.iter().filter(|d| d.label != "person").collect();
        vehicles.retain(|v| {
            if v.conf >= self.cfg.person_keep_conf {
                return true;
            }
            let is_person = people.iter().any(|p| overlap_of_smaller(&v.bbox, &p.bbox) >= 0.6 && v.bbox.iou(&p.bbox) >= 0.4)
                // most of the box is where a person just was (a car next to a person is not)
                || recent.iter().any(|p| {
                    let i = intersect(&v.bbox, p);
                    (i.x2 - i.x1).max(0.0) * (i.y2 - i.y1).max(0.0) >= 0.5 * v.bbox.area()
                });
            // a rider: the COCO model also sees the bike / car under the person
            let has_machine = machines.iter().any(|m| overlap_of_smaller(&v.bbox, &m.bbox) >= 0.5);
            !is_person || has_machine
        });
        Ok(vehicles)
    }

    /// Vehicles from the dedicated vehicle detector, typed, biggest first.
    fn vehicles_from(&self, vd: &Detector, frame: &Frame<'_>, roi: Option<BBox>, vconf: f32) -> Result<Vec<VehicleObs>> {
        let coco = vd.has_class("person");
        let dets = vd.detect_classes(frame, roi, vconf, self.cfg.nms_iou, |_, l| is_vehicle_label(l))?;
        if !has_typed_classes(vd) {
            return self.type_generic(frame, roi, &dets, vconf);
        }
        let mut out: Vec<VehicleObs> = dets
            .iter()
            .map(|d| match canonical_vehicle_type(&d.label) {
                Some(t) => VehicleObs {
                    bbox: d.bbox,
                    conf: d.conf,
                    vehicle_type: t.to_string(),
                    type_source: if coco { "coco_yolo" } else { "vehicle_detector" },
                    type_conf: Some(d.conf),
                },
                None => VehicleObs {
                    bbox: d.bbox,
                    conf: d.conf,
                    vehicle_type: heuristic_vehicle_type(&d.bbox).to_string(),
                    type_source: "heuristic_aspect",
                    type_conf: None,
                },
            })
            .collect();
        out.sort_by(|a, b| b.bbox.area().total_cmp(&a.bbox.area()));
        Ok(out)
    }

    /// OCR one plate box (expanded like training) + Indian format correction + gate.
    pub fn read_plate(&self, frame: &Frame<'_>, plate: &BBox, gate: &GateConfig) -> Result<Option<PlateReading>> {
        let Some(ocr) = &self.ocr else { return Ok(None) };
        let region = plate.expand(0.12, 0.18, frame.width as f32, frame.height as f32);
        if region.w() < 16.0 || region.h() < 6.0 {
            return Ok(None);
        }
        let r = ocr.read(frame, &region, &plate_valid)?;
        let raw = anpr_plate::normalise(&r.text);
        if raw.is_empty() {
            return Ok(Some(PlateReading {
                text: String::new(),
                raw,
                conf: 0.0,
                min_char_prob: 0.0,
                valid: false,
                status: ReadStatus::Unreadable,
                info: anpr_plate::parse(""),
            }));
        }
        let (corr, _) = anpr_plate::format_correct(&raw);
        let valid = possible_plate(&corr);
        let text = if valid { corr } else { raw.clone() };
        let status = gate::accept_read(valid, r.conf, r.min_char_prob, text.len(), gate);
        let info = anpr_plate::parse(&text);
        Ok(Some(PlateReading { text, raw, conf: r.conf, min_char_prob: r.min_char_prob, valid, status, info }))
    }

    pub fn color(&self, frame: &Frame<'_>, vehicle: &BBox, plates: &[BBox]) -> VehicleColor {
        if !has_colour(frame) {
            return VehicleColor::unknown();
        }
        if let Some(c) = &self.color {
            match c.classify(frame, vehicle) {
                Ok(v) => return v,
                Err(e) => tracing::debug!("colour classifier failed: {e:#}"),
            }
        }
        dominant_color(frame, vehicle, plates)
    }

    /// Stateless whole-image analysis (`POST /api/v1/detect`).
    pub fn scene(&self, frame: &Frame<'_>, opts: &SceneOptions, gate: &GateConfig) -> Result<Scene> {
        let t0 = Instant::now();
        // Single images: no temporal gates, and no vehicle requirement unless asked.
        let obs = self.observe_full(frame, opts.roi, gate, None, opts.plate_conf, opts.vehicle_conf, opts.detect_mode)?;
        let (w, h) = (frame.width, frame.height);
        let mut timings = Timings {
            detect_ms: obs.detect_ms,
            vehicle_ms: obs.vehicle_ms,
            plate_ms: obs.plate_ms,
            verify_ms: obs.verify_ms,
            ..Default::default()
        };

        let t_ocr = Instant::now();
        let mut plate_objs: Vec<(ScenePlate, Option<usize>, BBox)> = Vec::new();
        let mut order: Vec<usize> = (0..obs.plates.len()).collect();
        order.sort_by(|&a, &b| obs.plates[b].conf.total_cmp(&obs.plates[a].conf));
        let mut rejected = 0usize;
        for i in order {
            let p = &obs.plates[i];
            // geometry failures are not reported at all (too small to be useful)
            if matches!(p.reject, Some(Reject::TooSmall) | Some(Reject::BadAspect)) {
                continue;
            }
            let not_plate = matches!(p.reject, Some(Reject::NotAPlate) | Some(Reject::NoVehicle));
            if not_plate {
                rejected += 1;
            }
            let mut sp = ScenePlate {
                plate_conf: (p.conf * 10_000.0).round() / 10_000.0,
                plate_bbox: BoxDict::new(&p.bbox, w, h),
                plate_text: None,
                plate_text_raw: None,
                ocr_conf: None,
                ocr_min_char_prob: None,
                valid_format: false,
                read_status: if not_plate { ReadStatus::NotAPlate } else { ReadStatus::Unreadable },
                verifier_score: p.verifier.map(|s| (s * 10_000.0).round() / 10_000.0),
                plate_format: None,
                state_code: None,
                state_name: None,
                rto_code: None,
                vehicle_index: None,
            };
            if !opts.do_ocr || self.ocr.is_none() {
                if !not_plate {
                    sp.read_status = ReadStatus::OcrDisabled;
                }
            } else if !not_plate || opts.ocr_rejected {
                if let Some(rd) = self.read_plate(frame, &p.bbox, gate)? {
                    if !rd.text.is_empty() {
                        sp.plate_text = Some(rd.text.clone());
                        sp.plate_text_raw = Some(rd.raw.clone());
                        sp.ocr_conf = Some((rd.conf * 10_000.0).round() / 10_000.0);
                        sp.ocr_min_char_prob = Some((rd.min_char_prob * 10_000.0).round() / 10_000.0);
                        sp.valid_format = rd.valid;
                        if rd.valid {
                            sp.plate_format = serde_json::to_value(rd.info.format).ok().and_then(|v| v.as_str().map(String::from));
                            sp.state_code = rd.info.state_code.clone();
                            sp.state_name = rd.info.state_name.map(String::from);
                            sp.rto_code = rd.info.rto_code.clone();
                        }
                    }
                    if !not_plate {
                        sp.read_status = rd.status;
                    }
                }
            }
            plate_objs.push((sp, p.vehicle, p.bbox));
        }
        timings.ocr_ms = t_ocr.elapsed().as_secs_f32() * 1000.0;

        let t_col = Instant::now();
        let mut vehicles: Vec<SceneVehicle> = Vec::new();
        for (vi, v) in obs.vehicles.iter().enumerate() {
            let mine: Vec<&(ScenePlate, Option<usize>, BBox)> = plate_objs.iter().filter(|(_, owner, _)| *owner == Some(vi)).collect();
            let excl: Vec<BBox> = mine.iter().map(|(_, _, b)| *b).collect();
            let color = self.color(frame, &v.bbox, &excl);
            let plates: Vec<ScenePlate> = mine.iter().map(|(p, _, _)| p.clone()).collect();
            vehicles.push(SceneVehicle {
                vehicle_index: 0,
                vehicle_id: String::new(),
                vehicle_type: v.vehicle_type.clone(),
                vehicle_type_source: v.type_source,
                vehicle_type_conf: v.type_conf.map(|c| (c * 10_000.0).round() / 10_000.0),
                vehicle_conf: Some((v.conf * 10_000.0).round() / 10_000.0),
                vehicle_color_name: color.name.clone(),
                vehicle_color: color,
                vehicle_bbox: Some(BoxDict::new(&v.bbox, w, h)),
                plate: plates.first().cloned(),
                plates,
            });
        }
        timings.color_ms = t_col.elapsed().as_secs_f32() * 1000.0;
        // orphan plates (no vehicle box): reported, never given an invented vehicle box.
        // Rejected (not_a_plate) orphans are listed only in the flat `plates` array.
        let mut flat_extra: Vec<ScenePlate> = Vec::new();
        for (p, owner, _) in plate_objs.iter().filter(|(_, o, _)| o.is_none()) {
            let _ = owner;
            if p.read_status == ReadStatus::NotAPlate {
                flat_extra.push(p.clone());
                continue;
            }
            vehicles.push(SceneVehicle {
                vehicle_index: 0,
                vehicle_id: String::new(),
                vehicle_type: "unknown".into(),
                vehicle_type_source: "plate_only",
                vehicle_type_conf: None,
                vehicle_conf: None,
                vehicle_color: VehicleColor::unknown(),
                vehicle_color_name: "unknown".into(),
                vehicle_bbox: None,
                plates: vec![p.clone()],
                plate: Some(p.clone()),
            });
        }
        for (i, v) in vehicles.iter_mut().enumerate() {
            v.vehicle_index = i + 1;
            v.vehicle_id = format!("veh_{}", i + 1);
            for p in v.plates.iter_mut() {
                p.vehicle_index = Some(i + 1);
            }
            v.plate = v.plates.first().cloned();
        }
        let mut flat: Vec<ScenePlate> = vehicles.iter().flat_map(|v| v.plates.iter().cloned()).collect();
        flat.extend(flat_extra);
        let now = chrono::Utc::now();
        timings.total_ms = t0.elapsed().as_secs_f32() * 1000.0;
        Ok(Scene {
            schema_version: 1,
            timestamp: now.to_rfc3339_opts(chrono::SecondsFormat::Millis, true),
            ts: now.timestamp_millis() as f64 / 1000.0,
            source: opts.source.clone(),
            image: ImageSize { width: w, height: h },
            counts: Counts {
                vehicles: vehicles.len(),
                plates: flat.iter().filter(|p| p.read_status != ReadStatus::NotAPlate).count(),
                plates_read: flat.iter().filter(|p| p.read_status == ReadStatus::Read).count(),
                plates_rejected: rejected,
            },
            vehicles,
            plates: flat,
            timings_ms: timings,
            notes: NOTES.to_vec(),
        })
    }
}

/// Annotated copy of `frame` with the scene's boxes (vehicles orange, read plates green,
/// uncertain plates yellow, rejected boxes not drawn).
pub fn draw_scene(frame: &Frame<'_>, scene: &Scene) -> crate::types::RgbImage {
    use crate::imageops::annotate;
    let mut img = crate::types::RgbImage { width: frame.width, height: frame.height, data: frame.data.to_vec() };
    for v in &scene.vehicles {
        if let Some(b) = &v.vehicle_bbox {
            let bb = BBox::new(b.x1 as f32, b.y1 as f32, b.x2 as f32, b.y2 as f32);
            let mut label = v.vehicle_type.to_uppercase();
            if v.vehicle_color_name != "unknown" {
                label = format!("{} {}", v.vehicle_color_name.to_uppercase(), label);
            }
            annotate(&mut img, &bb, &label, [255, 170, 0]);
        }
        for p in &v.plates {
            let b = &p.plate_bbox;
            let bb = BBox::new(b.x1 as f32, b.y1 as f32, b.x2 as f32, b.y2 as f32);
            let (txt, col) = match (&p.plate_text, p.read_status) {
                (Some(t), ReadStatus::Read) => (t.clone(), [0, 220, 0]),
                (Some(t), _) => (format!("{t}?"), [255, 210, 0]),
                (None, _) => ("PLATE".to_string(), [255, 210, 0]),
            };
            annotate(&mut img, &bb, &txt, col);
        }
    }
    img
}

/// Part of a vehicle's height, from the top, where its own plate is not expected.
const NO_PLATE_ABOVE: f32 = 0.35;

/// The vehicle a plate belongs to: one whose box contains its centre. A plate even slightly
/// outside a box is that of a neighbour. Of several, one that has the plate at a usual height
/// goes first (behind the head of a rider is the plate of the car behind), then the smallest.
fn vehicle_of_plate(plate: &BBox, vehicles: &[BBox]) -> Option<usize> {
    let (_, cy) = plate.center();
    let key = |v: &BBox| (cy < v.y1 + NO_PLATE_ABOVE * v.h(), v.area());
    vehicles
        .iter()
        .enumerate()
        .filter(|(_, v)| plate.center_inside(v, 0.0))
        .min_by(|a, b| {
            let (a, b) = (key(a.1), key(b.1));
            a.0.cmp(&b.0).then(a.1.total_cmp(&b.1))
        })
        .map(|(i, _)| i)
}

#[cfg(test)]
mod link_tests {
    use super::{BBox, plate_valid, vehicle_of_plate};

    #[test]
    fn a_misread_with_five_letters_in_front_is_no_plate() {
        assert!(!plate_valid("DLJSCQ0438"));
        for t in ["DL3SCQ0438", "DLY4321", "MHA1234", "KA1234", "25BH9152B", "DL1RZ5714"] {
            assert!(plate_valid(t), "{t}");
        }
    }

    #[test]
    fn a_plate_belongs_to_the_vehicle_around_it() {
        // two rickshaws side by side, as recorded: the plate is 4% right of the left one
        let left = BBox::new(1004.8, 98.9, 1814.7, 793.9);
        let right = BBox::new(1740.0, 440.0, 2600.0, 1350.0);
        let plate = BBox::new(1848.1, 728.2, 1920.1, 784.9);
        assert_eq!(vehicle_of_plate(&plate, &[left, right]), Some(1));
        assert_eq!(vehicle_of_plate(&plate, &[left]), None, "its own vehicle was not seen");
        // a scooter in front of a car: the plate at the rider's head is the car's
        let (car, scooter) = (BBox::new(100.0, 100.0, 700.0, 600.0), BBox::new(300.0, 350.0, 480.0, 800.0));
        assert_eq!(vehicle_of_plate(&BBox::new(350.0, 420.0, 430.0, 445.0), &[car, scooter]), Some(0));
        assert_eq!(vehicle_of_plate(&BBox::new(350.0, 570.0, 430.0, 595.0), &[car, scooter]), Some(1));
    }
}
