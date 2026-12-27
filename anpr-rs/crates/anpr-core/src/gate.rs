//! False-positive defence: everything that decides whether a detected "plate" and the OCR
//! text read from it may be reported as a real number plate.
//!
//! Field evidence (old Python service, camera 103.134.114.82): 238 of 342 plate events
//! (70 %) were not plates (asphalt, leaves, a safety vest, wheels, grilles), and the OCR
//! "read" them as KL07CD7771 / KL07J7777 ... which pass the Indian format regex. A
//! static texture produces the same hallucination every frame, so voting alone cannot
//! help. The layers here, cheapest first:
//!
//! 1. geometry    min size + aspect range of the box                       (free)
//! 2. static zone a box that sits at the same spot for minutes is scenery  (free)
//! 3. motion      the box must overlap recent pixel change (cameras)       (~0.2 ms/frame)
//! 4. verifier    CNN "is this a plate?" on the crop, before OCR           (<1 ms/crop)
//! 5. vehicle     plate centre inside a detected vehicle (overview cams)   (free)
//! 6. OCR accept  valid Indian format + calibrated conf + weakest char     (free)
//! 7. confirm     >= 2 agreeing reads over time, or one near-certain read on a verified,
//!                vehicle-linked plate. Only confirmed plates fire webhooks / alerts.

use serde::{Deserialize, Serialize};

use crate::types::{BBox, Frame};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct GateConfig {
    /// Minimum plate box size in pixels.
    pub min_plate_w: f32,
    pub min_plate_h: f32,
    /// Allowed w/h range of the plate box (GT plates: 1st..99th percentile 0.27..5.4).
    pub min_aspect: f32,
    pub max_aspect: f32,
    /// Use the verifier model when it is loaded.
    pub use_verifier: bool,
    /// Override the verifier operating threshold (else the model's json).
    pub verifier_threshold: Option<f32>,
    /// Plate centre must lie inside a detected vehicle (overview cameras). Gate/close-up
    /// cameras where the vehicle fills the frame should set this false.
    pub require_vehicle: bool,
    /// OCR acceptance.
    pub min_ocr_conf: f32,
    pub min_char_prob: f32,
    pub require_valid_format: bool,
    /// Camera pipelines: minimum fraction of the (expanded) plate box with recent motion.
    /// 0 disables the check.
    pub min_motion: f32,
    /// Camera pipelines: learn and suppress static false-positive spots.
    pub static_zones: bool,
    /// Confirmation: agreeing valid reads needed, or one read at >= `confirm_single_conf`
    /// on a verified (>= `confirm_single_verifier`) plate linked to a vehicle.
    pub confirm_min_support: usize,
    pub confirm_single_conf: f32,
    pub confirm_single_verifier: f32,
    /// Agreeing reads only confirm a plate that MOVED (or grew) during its track or that
    /// sits on a detected vehicle: a static texture (crack, sign, painted text) read the
    /// same way every frame never qualifies.
    pub confirm_require_moved_or_vehicle: bool,
}

impl Default for GateConfig {
    fn default() -> Self {
        Self {
            min_plate_w: 24.0,
            min_plate_h: 8.0,
            min_aspect: 0.25,
            max_aspect: 8.0,
            use_verifier: true,
            verifier_threshold: None,
            require_vehicle: false,
            min_ocr_conf: 0.50,
            // 0.5: at 0.3 the large OCR still gave 3 of 33 unreadable field plates a number
            min_char_prob: 0.50,
            require_valid_format: true,
            min_motion: 0.02,
            static_zones: true,
            confirm_min_support: 2,
            confirm_single_conf: 0.97,
            confirm_single_verifier: 0.90,
            confirm_require_moved_or_vehicle: true,
        }
    }
}

/// Why a plate candidate was dropped (reported in debug output and metrics).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Reject {
    TooSmall,
    BadAspect,
    StaticZone,
    NoMotion,
    NotAPlate,
    NoVehicle,
}

impl Reject {
    pub fn as_str(&self) -> &'static str {
        match self {
            Reject::TooSmall => "too_small",
            Reject::BadAspect => "bad_aspect",
            Reject::StaticZone => "static_zone",
            Reject::NoMotion => "no_motion",
            Reject::NotAPlate => "not_a_plate",
            Reject::NoVehicle => "no_vehicle",
        }
    }
}

/// Geometry check (layer 1).
pub fn check_geometry(b: &BBox, cfg: &GateConfig) -> Option<Reject> {
    if b.w() < cfg.min_plate_w || b.h() < cfg.min_plate_h {
        return Some(Reject::TooSmall);
    }
    let ar = b.w() / b.h().max(1.0);
    if ar < cfg.min_aspect || ar > cfg.max_aspect {
        return Some(Reject::BadAspect);
    }
    None
}

/// OCR acceptance (layer 6) -> `read_status` of the public schema.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReadStatus {
    /// Trustworthy single-image read.
    Read,
    /// Text exists but fails a check; surfaced, flagged, never alerted on.
    Uncertain,
    /// OCR produced nothing usable.
    Unreadable,
    /// Not OCR'd: the verifier says this box is not a number plate.
    NotAPlate,
    /// OCR disabled by request/config.
    OcrDisabled,
}

pub fn accept_read(valid_format: bool, conf: f32, min_char_prob: f32, text_len: usize, cfg: &GateConfig) -> ReadStatus {
    if text_len == 0 {
        return ReadStatus::Unreadable;
    }
    if (cfg.require_valid_format && !valid_format) || conf < cfg.min_ocr_conf || min_char_prob < cfg.min_char_prob {
        return ReadStatus::Uncertain;
    }
    ReadStatus::Read
}

/// Event-level plate status (layer 7).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PlateStatus {
    /// Safe to act on: webhooks, watchlist alerts, exports.
    Confirmed,
    /// Shown for review only.
    Unconfirmed,
    /// No plate text for this vehicle.
    None,
}

impl PlateStatus {
    pub fn as_str(&self) -> &'static str {
        match self {
            PlateStatus::Confirmed => "confirmed",
            PlateStatus::Unconfirmed => "unconfirmed",
            PlateStatus::None => "none",
        }
    }
}

/// Evidence gathered for one vehicle/track.
#[derive(Debug, Clone, Copy, Default)]
pub struct ConfirmInput {
    pub has_text: bool,
    pub vote_valid: bool,
    /// Accepted (ReadStatus::Read) reads that agree with the voted text.
    pub support: usize,
    /// Highest accepted single-read confidence for the voted text.
    pub best_conf: f32,
    /// Highest verifier score seen for this track's plate (1.0 when no verifier).
    pub best_verifier: f32,
    pub linked_vehicle: bool,
    /// The plate's box moved / changed size during the track (see [`plate_moved`]).
    pub plate_moved: bool,
}

/// Did a plate track move: centre shift >= half the plate height, or size change >= 15 %.
pub fn plate_moved(first: &BBox, last: &BBox) -> bool {
    let (c0, c1) = (first.center(), last.center());
    let shift = ((c1.0 - c0.0).powi(2) + (c1.1 - c0.1).powi(2)).sqrt();
    let h = first.h().max(last.h()).max(1.0);
    let grow = (last.h().max(1.0) / first.h().max(1.0)).max(last.w().max(1.0) / first.w().max(1.0));
    let shrink = (first.h().max(1.0) / last.h().max(1.0)).max(first.w().max(1.0) / last.w().max(1.0));
    shift >= 0.5 * h || grow >= 1.15 || shrink >= 1.15
}

pub fn confirm(e: &ConfirmInput, cfg: &GateConfig) -> PlateStatus {
    if !e.has_text {
        return PlateStatus::None;
    }
    if !e.vote_valid {
        return PlateStatus::Unconfirmed;
    }
    if e.support >= cfg.confirm_min_support.max(1) && (!cfg.confirm_require_moved_or_vehicle || e.linked_vehicle || e.plate_moved) {
        return PlateStatus::Confirmed;
    }
    if e.support >= 1 && e.best_conf >= cfg.confirm_single_conf && e.best_verifier >= cfg.confirm_single_verifier && e.linked_vehicle {
        return PlateStatus::Confirmed;
    }
    PlateStatus::Unconfirmed
}

// ---------------------------------------------------------------------------------------
// Layer 2: static false-positive zones (per camera)

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct StaticZoneConfig {
    /// Same spot = IoU above this with the zone box.
    pub iou: f32,
    /// A spot seen at least `min_hits` times spanning `min_duration_ms` becomes static.
    pub min_hits: u32,
    pub min_duration_ms: i64,
    /// Forget a zone after this long without a hit (parked car left, light changed).
    pub expire_ms: i64,
    pub max_zones: usize,
}

impl Default for StaticZoneConfig {
    fn default() -> Self {
        Self { iou: 0.6, min_hits: 15, min_duration_ms: 45_000, expire_ms: 600_000, max_zones: 256 }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct Zone {
    pub bbox: BBox,
    pub hits: u32,
    pub first_ms: i64,
    pub last_ms: i64,
}

impl Zone {
    pub fn is_static(&self, cfg: &StaticZoneConfig) -> bool {
        self.hits >= cfg.min_hits && self.last_ms - self.first_ms >= cfg.min_duration_ms
    }
}

/// Learns spots where "plates" keep appearing without moving: scenery (painted text,
/// tiles, foliage, posters) or parked vehicles that were already read.
#[derive(Debug, Clone, Default)]
pub struct StaticZones {
    cfg: StaticZoneConfig,
    zones: Vec<Zone>,
}

impl StaticZones {
    pub fn new(cfg: StaticZoneConfig) -> Self {
        Self { cfg, zones: Vec::new() }
    }

    /// Record this frame's plate boxes; returns `true` per box that lies in a static zone.
    pub fn observe(&mut self, ts_ms: i64, plates: &[BBox]) -> Vec<bool> {
        self.zones.retain(|z| ts_ms - z.last_ms <= self.cfg.expire_ms);
        let mut out = Vec::with_capacity(plates.len());
        for b in plates {
            let best = self
                .zones
                .iter_mut()
                .map(|z| (z.bbox.iou(b), z))
                .filter(|(i, _)| *i >= self.cfg.iou)
                .max_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
            match best {
                Some((_, z)) => {
                    if ts_ms > z.last_ms {
                        z.hits += 1;
                        z.last_ms = ts_ms;
                    }
                    // slow EMA so a zone follows sub-pixel jitter but not a moving car
                    let a = 0.1;
                    z.bbox = BBox::new(
                        z.bbox.x1 * (1.0 - a) + b.x1 * a,
                        z.bbox.y1 * (1.0 - a) + b.y1 * a,
                        z.bbox.x2 * (1.0 - a) + b.x2 * a,
                        z.bbox.y2 * (1.0 - a) + b.y2 * a,
                    );
                    out.push(z.is_static(&self.cfg));
                }
                None => {
                    if self.zones.len() >= self.cfg.max_zones {
                        // evict the stalest non-static zone
                        if let Some(i) = self
                            .zones
                            .iter()
                            .enumerate()
                            .filter(|(_, z)| !z.is_static(&self.cfg))
                            .min_by_key(|(_, z)| z.last_ms)
                            .map(|(i, _)| i)
                        {
                            self.zones.swap_remove(i);
                        }
                    }
                    if self.zones.len() < self.cfg.max_zones {
                        self.zones.push(Zone { bbox: *b, hits: 1, first_ms: ts_ms, last_ms: ts_ms });
                    }
                    out.push(false);
                }
            }
        }
        out
    }

    pub fn static_zones(&self) -> Vec<Zone> {
        self.zones.iter().filter(|z| z.is_static(&self.cfg)).cloned().collect()
    }
    pub fn clear(&mut self) {
        self.zones.clear();
    }
}

// ---------------------------------------------------------------------------------------
// Layer 3: motion map (per camera)

/// Coarse grey-level change map with decay. A plate on a moving vehicle overlaps recent
/// motion; a texture on the road does not.
#[derive(Debug, Clone)]
pub struct MotionMap {
    gw: usize,
    gh: usize,
    prev: Vec<f32>,
    heat: Vec<f32>,
    /// grey-level delta (0..255) counted as change
    pub pixel_delta: f32,
    /// heat multiplier per update (0.8 => ~2 s memory at 5 fps)
    pub decay: f32,
    src_w: u32,
    src_h: u32,
}

impl MotionMap {
    pub fn new(grid_w: usize) -> Self {
        Self {
            gw: grid_w.clamp(16, 256),
            gh: 0,
            prev: Vec::new(),
            heat: Vec::new(),
            pixel_delta: 14.0,
            decay: 0.8,
            src_w: 0,
            src_h: 0,
        }
    }

    /// Update with a new frame (block-average downscale, no allocation after warm-up).
    pub fn update(&mut self, f: &Frame<'_>) {
        let gw = self.gw;
        let gh = ((f.height as usize * gw) / f.width.max(1) as usize).clamp(8, 256);
        if gh != self.gh || f.width != self.src_w || f.height != self.src_h {
            self.gh = gh;
            self.prev.clear();
            self.heat = vec![0.0; gw * gh];
            self.src_w = f.width;
            self.src_h = f.height;
        }
        let mut cur = vec![0f32; gw * gh];
        let (bw, bh) = (f.width as usize / gw, f.height as usize / gh);
        let (bw, bh) = (bw.max(1), bh.max(1));
        let step = ((bw * bh) / 16).max(1); // sub-sample big blocks
        for gy in 0..gh {
            for gx in 0..gw {
                let (x0, y0) = (gx * f.width as usize / gw, gy * f.height as usize / gh);
                let (mut s, mut n) = (0f32, 0f32);
                let mut k = 0usize;
                for y in y0..(y0 + bh).min(f.height as usize) {
                    for x in x0..(x0 + bw).min(f.width as usize) {
                        k += 1;
                        if k % step != 0 {
                            continue;
                        }
                        let i = (y * f.width as usize + x) * 3;
                        s += 0.299 * f.data[i] as f32 + 0.587 * f.data[i + 1] as f32 + 0.114 * f.data[i + 2] as f32;
                        n += 1.0;
                    }
                }
                cur[gy * gw + gx] = if n > 0.0 { s / n } else { 0.0 };
            }
        }
        if self.prev.len() == cur.len() {
            for i in 0..cur.len() {
                let changed = (cur[i] - self.prev[i]).abs() >= self.pixel_delta;
                self.heat[i] = if changed { 1.0 } else { self.heat[i] * self.decay };
            }
        }
        self.prev = cur;
    }

    /// Fraction of grid cells under `b` (grown by 50 % of its size, since the vehicle
    /// around a plate moves even when the plate's own texture is flat) with recent motion.
    pub fn activity(&self, b: &BBox) -> f32 {
        if self.heat.is_empty() || self.src_w == 0 {
            return 1.0; // no history yet: do not block
        }
        let g = b.expand(0.5, 0.5, self.src_w as f32, self.src_h as f32);
        let sx = self.gw as f32 / self.src_w as f32;
        let sy = self.gh as f32 / self.src_h as f32;
        let (x1, x2) = ((g.x1 * sx).floor() as usize, ((g.x2 * sx).ceil() as usize).min(self.gw));
        let (y1, y2) = ((g.y1 * sy).floor() as usize, ((g.y2 * sy).ceil() as usize).min(self.gh));
        let (mut hot, mut n) = (0usize, 0usize);
        for y in y1..y2 {
            for x in x1..x2 {
                n += 1;
                if self.heat[y * self.gw + x] > 0.3 {
                    hot += 1;
                }
            }
        }
        if n == 0 { 0.0 } else { hot as f32 / n as f32 }
    }

    pub fn warmed_up(&self) -> bool {
        !self.prev.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn geometry() {
        let c = GateConfig::default();
        assert_eq!(check_geometry(&BBox::new(0.0, 0.0, 10.0, 5.0), &c), Some(Reject::TooSmall));
        assert_eq!(check_geometry(&BBox::new(0.0, 0.0, 300.0, 30.0), &c), Some(Reject::BadAspect));
        assert_eq!(check_geometry(&BBox::new(0.0, 0.0, 120.0, 30.0), &c), None);
    }

    #[test]
    fn confirmation_rules() {
        let c = GateConfig::default();
        let mut e = ConfirmInput { has_text: true, vote_valid: true, support: 1, best_conf: 0.9, best_verifier: 0.99, linked_vehicle: true, plate_moved: false };
        assert_eq!(confirm(&e, &c), PlateStatus::Unconfirmed); // one ordinary read
        e.best_conf = 0.98;
        assert_eq!(confirm(&e, &c), PlateStatus::Confirmed); // one near-certain verified read
        e.linked_vehicle = false;
        assert_eq!(confirm(&e, &c), PlateStatus::Unconfirmed); // but no vehicle around it
        e.support = 2;
        assert_eq!(confirm(&e, &c), PlateStatus::Unconfirmed); // agreeing reads of a static, vehicle-less box
        e.plate_moved = true;
        assert_eq!(confirm(&e, &c), PlateStatus::Confirmed); // ...but a moving plate is real
        e.plate_moved = false;
        e.linked_vehicle = true;
        assert_eq!(confirm(&e, &c), PlateStatus::Confirmed); // ...and so is one on a vehicle
        e.vote_valid = false;
        assert_eq!(confirm(&e, &c), PlateStatus::Unconfirmed);
        e.has_text = false;
        assert_eq!(confirm(&e, &c), PlateStatus::None);
    }

    #[test]
    fn moved_detects_shift_and_growth() {
        let a = BBox::new(100.0, 100.0, 160.0, 120.0);
        assert!(!plate_moved(&a, &BBox::new(102.0, 101.0, 162.0, 121.0))); // jitter
        assert!(plate_moved(&a, &BBox::new(100.0, 115.0, 160.0, 135.0))); // moved down 15 px (h 20)
        assert!(plate_moved(&a, &BBox::new(95.0, 97.0, 165.0, 123.0))); // approaching: grew 17 %
    }

    #[test]
    fn static_zone_learns_and_expires() {
        let mut z = StaticZones::new(StaticZoneConfig { min_hits: 5, min_duration_ms: 4_000, expire_ms: 10_000, ..Default::default() });
        let b = BBox::new(100.0, 100.0, 160.0, 120.0);
        let mut last = vec![];
        for i in 0..6 {
            last = z.observe(i * 1000, &[b]);
        }
        assert_eq!(last, vec![true]);
        // a moving plate elsewhere is not static
        assert_eq!(z.observe(6000, &[BBox::new(400.0, 300.0, 460.0, 320.0)]), vec![false]);
        // after expiry the zone is forgotten
        assert_eq!(z.observe(30_000, &[b]), vec![false]);
    }

    #[test]
    fn motion_map_sees_change() {
        let (w, h) = (128u32, 96u32);
        let a = vec![100u8; (w * h * 3) as usize];
        let mut b = a.clone();
        for y in 40..60 {
            for x in 60..90 {
                let i = ((y * w + x) * 3) as usize;
                b[i..i + 3].copy_from_slice(&[250, 250, 250]);
            }
        }
        let mut m = MotionMap::new(32);
        m.update(&Frame::new(w, h, &a).unwrap());
        m.update(&Frame::new(w, h, &b).unwrap());
        assert!(m.activity(&BBox::new(65.0, 45.0, 85.0, 55.0)) > 0.3);
        assert!(m.activity(&BBox::new(2.0, 2.0, 12.0, 8.0)) < 0.01);
    }
}
