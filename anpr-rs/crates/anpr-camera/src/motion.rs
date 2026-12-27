//! Cheap motion gate: decides which frames are worth running the detector on.
//!
//! Each frame is reduced to a small grey image (`downscale_width` wide, strided box
//! averaging, ~1 ms even on a Raspberry Pi), compared with a slowly adapting background, and
//! split into 4x4-pixel cells. A cell counts as changed when at least a quarter of its pixels
//! differ from the background by more than `pixel_delta` after compensating the global
//! brightness shift (median difference — auto-exposure, clouds and IR switching do not
//! trigger). The motion score is the fraction of changed cells inside the ROI.

use serde::{Deserialize, Serialize};

use crate::frame::VideoFrame;

/// Side of a motion cell, in downscaled pixels.
const CELL: usize = 4;
/// A cell is changed when at least this percentage of its pixels changed.
const CELL_CHANGED_PCT: usize = 25;
/// Source samples per axis averaged into one downscaled pixel (bounded cost per frame).
const SAMPLES_PER_AXIS: usize = 4;
/// Background time constant: a vehicle that stops is absorbed after roughly 3x this.
const BG_TAU_MS: f32 = 4_000.0;
/// Frame interval assumed when timestamps do not advance.
const DEFAULT_DT_MS: f32 = 167.0;
/// Longest frame interval used for background adaptation.
const MAX_DT_MS: i64 = 60_000;
const MIN_DOWNSCALE_WIDTH: u32 = 16;
const MAX_DOWNSCALE_WIDTH: u32 = 1_280;
const DEFAULT_DOWNSCALE_WIDTH: u32 = 160;
const DEFAULT_THRESHOLD: f32 = 0.004;
/// Histogram bins for frame-minus-background differences in -255..=255.
const DIFF_BINS: usize = 511;

/// Motion-gate settings (`[stream] motion = {...}` in `anpr.toml`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct MotionConfig {
    /// Gate frames by motion. When `false` every frame is analysed. Default `true`.
    pub enabled: bool,
    /// Fraction (0..1) of changed ROI cells that counts as motion. Default 0.004.
    pub threshold: f32,
    /// Grey-level difference (0..255) above which a pixel counts as changed. Default 18.
    pub pixel_delta: u8,
    /// Analyse at least one frame per this many ms even without motion (stopped vehicles,
    /// liveness). `<= 0` disables the keepalive. Default 2000.
    pub keepalive_ms: i64,
    /// Width of the internal grey image (16..=1280). Default 160.
    pub downscale_width: u32,
}

impl Default for MotionConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            threshold: DEFAULT_THRESHOLD,
            pixel_delta: 18,
            keepalive_ms: 2_000,
            downscale_width: DEFAULT_DOWNSCALE_WIDTH,
        }
    }
}

/// Per-camera motion gate. Feed it every frame in order with [`check`](MotionGate::check).
#[derive(Debug)]
pub struct MotionGate {
    cfg: MotionConfig,
    model: Option<Model>,
    last_analysed_ms: Option<i64>,
    last_score: f32,
}

/// Source pixel range `[start, end)` averaged into one output pixel, sampled every `step`.
#[derive(Debug, Clone, Copy)]
struct Span {
    start: usize,
    end: usize,
    step: usize,
}

/// Region of the downscaled image, `[x0, x1) x [y0, y1)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Rect {
    x0: usize,
    y0: usize,
    x1: usize,
    y1: usize,
}

#[derive(Debug)]
struct Model {
    src_w: u32,
    src_h: u32,
    w: usize,
    h: usize,
    cols: Vec<Span>,
    rows: Vec<Span>,
    background: Vec<f32>,
    current: Vec<u8>,
    diff: Vec<i16>,
    hist: Vec<u32>,
    last_ts: i64,
}

impl MotionGate {
    /// New gate; the first frame it sees is always analysed.
    pub fn new(cfg: MotionConfig) -> Self {
        Self {
            cfg,
            model: None,
            last_analysed_ms: None,
            last_score: 0.0,
        }
    }

    /// The settings this gate was created with.
    pub fn config(&self) -> &MotionConfig {
        &self.cfg
    }

    /// Score returned by the last [`check`](MotionGate::check).
    pub fn last_score(&self) -> f32 {
        self.last_score
    }

    /// Forgets the background; the next frame is treated as the first one.
    pub fn reset(&mut self) {
        self.model = None;
        self.last_analysed_ms = None;
        self.last_score = 0.0;
    }

    /// Decides whether `frame` should be analysed. `roi` is normalised `[x1, y1, x2, y2]`
    /// (0..1); `None`, non-finite or empty ROIs mean the whole frame.
    ///
    /// Returns `(analyse_this_frame, motion_score)` where the score is the fraction of changed
    /// cells in the ROI. `analyse` is also `true` for the first frame (and after a resolution
    /// change), when `keepalive_ms` passed since the last analysed frame, when the clock went
    /// backwards, for malformed frames (never hide data) and when `enabled == false` (the score
    /// is then not computed and reported as 0).
    pub fn check(&mut self, frame: &VideoFrame, roi: Option<[f32; 4]>) -> (bool, f32) {
        let ts = frame.ts_ms;
        if !self.cfg.enabled || !frame.is_valid() {
            self.last_analysed_ms = Some(ts);
            self.last_score = 0.0;
            return (true, 0.0);
        }
        let target_w = self.downscale_width().min(frame.width);
        let reusable = self
            .model
            .as_ref()
            .is_some_and(|m| m.src_w == frame.width && m.src_h == frame.height && m.w == target_w as usize);
        let model = match self.model.as_mut() {
            Some(model) if reusable => model,
            _ => {
                let mut model = Model::new(frame.width, frame.height, target_w);
                model.downscale(&frame.data);
                model.background = model.current.iter().map(|&v| f32::from(v)).collect();
                model.last_ts = ts;
                self.model = Some(model);
                self.last_analysed_ms = Some(ts);
                self.last_score = 0.0;
                return (true, 0.0);
            }
        };
        model.downscale(&frame.data);
        let rect = roi_rect(roi, model.w, model.h);
        let score = model.score(rect, self.cfg.pixel_delta);
        model.adapt(ts);

        let keepalive_due = self.cfg.keepalive_ms > 0
            && self
                .last_analysed_ms
                .is_none_or(|last| ts < last || ts.saturating_sub(last) >= self.cfg.keepalive_ms);
        let threshold = if self.cfg.threshold.is_finite() { self.cfg.threshold } else { DEFAULT_THRESHOLD };
        let analyse = score >= threshold || keepalive_due;
        if analyse {
            self.last_analysed_ms = Some(ts);
        }
        self.last_score = score;
        (analyse, score)
    }

    fn downscale_width(&self) -> u32 {
        match self.cfg.downscale_width {
            0 => DEFAULT_DOWNSCALE_WIDTH,
            w => w.clamp(MIN_DOWNSCALE_WIDTH, MAX_DOWNSCALE_WIDTH),
        }
    }
}

impl Model {
    fn new(src_w: u32, src_h: u32, target_w: u32) -> Self {
        let w = target_w.max(1) as usize;
        let h = ((u64::from(src_h) * w as u64 + u64::from(src_w) / 2) / u64::from(src_w.max(1))).max(1);
        let h = usize::try_from(h).unwrap_or(1);
        let pixels = w * h;
        Self {
            src_w,
            src_h,
            w,
            h,
            cols: spans(src_w as usize, w),
            rows: spans(src_h as usize, h),
            background: vec![0.0; pixels],
            current: vec![0; pixels],
            diff: vec![0; pixels],
            hist: vec![0; DIFF_BINS],
            last_ts: 0,
        }
    }

    /// Strided box-average downscale of RGB24 `data` into the grey `current` image.
    fn downscale(&mut self, data: &[u8]) {
        let stride = self.src_w as usize * 3;
        for (oy, row) in self.rows.iter().enumerate() {
            let out_row = &mut self.current[oy * self.w..(oy + 1) * self.w];
            for (out, col) in out_row.iter_mut().zip(&self.cols) {
                let (mut r, mut g, mut b, mut n) = (0u32, 0u32, 0u32, 0u32);
                let mut y = row.start;
                while y < row.end {
                    let base = y * stride;
                    let mut x = col.start;
                    while x < col.end {
                        let i = base + x * 3;
                        if let Some(px) = data.get(i..i + 3) {
                            r += u32::from(px[0]);
                            g += u32::from(px[1]);
                            b += u32::from(px[2]);
                            n += 1;
                        }
                        x += col.step;
                    }
                    y += row.step;
                }
                // BT.601 luma in fixed point; at most 7x7 samples so no overflow.
                *out = if n == 0 { 0 } else { ((77 * r + 150 * g + 29 * b) / (256 * n)).min(255) as u8 };
            }
        }
    }

    /// Fraction of changed cells inside `rect`, after removing the median brightness shift.
    fn score(&mut self, rect: Rect, pixel_delta: u8) -> f32 {
        self.hist.fill(0);
        let mut count = 0u32;
        for y in rect.y0..rect.y1 {
            for x in rect.x0..rect.x1 {
                let i = y * self.w + x;
                let d = (f32::from(self.current[i]) - self.background[i]).round() as i32;
                let d = d.clamp(-255, 255);
                self.diff[i] = d as i16;
                self.hist[(d + 255) as usize] += 1;
                count += 1;
            }
        }
        if count == 0 {
            return 0.0;
        }
        let half = count.div_ceil(2);
        let mut cumulative = 0u32;
        let mut offset = 0i32;
        for (bin, &c) in self.hist.iter().enumerate() {
            cumulative += c;
            if cumulative >= half {
                offset = bin as i32 - 255;
                break;
            }
        }

        let delta = i32::from(pixel_delta);
        let (mut changed_cells, mut cells) = (0u32, 0u32);
        for cy in rect.y0 / CELL..rect.y1.div_ceil(CELL) {
            let ys = (cy * CELL).max(rect.y0);
            let ye = ((cy + 1) * CELL).min(rect.y1);
            for cx in rect.x0 / CELL..rect.x1.div_ceil(CELL) {
                let xs = (cx * CELL).max(rect.x0);
                let xe = ((cx + 1) * CELL).min(rect.x1);
                if ys >= ye || xs >= xe {
                    continue;
                }
                let mut changed = 0usize;
                for y in ys..ye {
                    let row = &self.diff[y * self.w + xs..y * self.w + xe];
                    changed += row.iter().filter(|&&d| (i32::from(d) - offset).abs() > delta).count();
                }
                let total = (ye - ys) * (xe - xs);
                cells += 1;
                if changed > 0 && changed * 100 >= total * CELL_CHANGED_PCT {
                    changed_cells += 1;
                }
            }
        }
        if cells == 0 { 0.0 } else { changed_cells as f32 / cells as f32 }
    }

    /// Exponential background update with a time constant of `BG_TAU_MS`.
    fn adapt(&mut self, ts: i64) {
        let dt = if ts > self.last_ts {
            ts.saturating_sub(self.last_ts).min(MAX_DT_MS) as f32
        } else {
            DEFAULT_DT_MS
        };
        let alpha = 1.0 - (-dt / BG_TAU_MS).exp();
        for (bg, &cur) in self.background.iter_mut().zip(&self.current) {
            *bg += alpha * (f32::from(cur) - *bg);
        }
        self.last_ts = ts;
    }
}

/// Splits `src` source pixels into `out` spans with bounded sampling.
fn spans(src: usize, out: usize) -> Vec<Span> {
    let (src64, out64) = (src as u64, out.max(1) as u64);
    (0..out)
        .map(|o| {
            let start = (o as u64 * src64 / out64) as usize;
            let end = (((o as u64 + 1) * src64 / out64) as usize).max(start + 1).min(src.max(1));
            let step = ((end - start) / SAMPLES_PER_AXIS).max(1);
            Span { start, end, step }
        })
        .collect()
}

/// Normalised ROI to a pixel rectangle of a `w x h` image; invalid ROIs mean the full image.
fn roi_rect(roi: Option<[f32; 4]>, w: usize, h: usize) -> Rect {
    let full = Rect { x0: 0, y0: 0, x1: w, y1: h };
    let Some([x1, y1, x2, y2]) = roi else {
        return full;
    };
    if ![x1, y1, x2, y2].iter().all(|v| v.is_finite()) {
        return full;
    }
    let (x1, x2) = (x1.clamp(0.0, 1.0), x2.clamp(0.0, 1.0));
    let (y1, y2) = (y1.clamp(0.0, 1.0), y2.clamp(0.0, 1.0));
    if x2 <= x1 || y2 <= y1 || w == 0 || h == 0 {
        return full;
    }
    let to_range = |a: f32, b: f32, n: usize| {
        let start = ((a * n as f32).floor() as usize).min(n - 1);
        let end = ((b * n as f32).ceil() as usize).min(n).max(start + 1);
        (start, end)
    };
    let (x0, x1) = to_range(x1, x2, w);
    let (y0, y1) = to_range(y1, y2, h);
    Rect { x0, y0, x1, y1 }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;

    const W: u32 = 320;
    const H: u32 = 240;

    /// Deterministic per-pixel noise source.
    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u32 {
            self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            (self.0 >> 33) as u32
        }
    }

    fn frame_with(ts_ms: i64, mut paint: impl FnMut(u32, u32) -> [u8; 3]) -> VideoFrame {
        let mut data = Vec::with_capacity((W * H * 3) as usize);
        for y in 0..H {
            for x in 0..W {
                data.extend_from_slice(&paint(x, y));
            }
        }
        VideoFrame {
            camera_id: Arc::from("test"),
            seq: 0,
            ts_ms,
            width: W,
            height: H,
            data: Arc::new(data),
        }
    }

    /// Grey road with a textured 48x40 "vehicle" whose left edge is at `x0`.
    fn scene(ts_ms: i64, vehicle_x: Option<u32>) -> VideoFrame {
        frame_with(ts_ms, |x, y| match vehicle_x {
            Some(x0) if (x0..x0 + 48).contains(&x) && (100..140).contains(&y) => {
                if (x / 8 + y / 8) % 2 == 0 { [230, 230, 240] } else { [20, 20, 30] }
            }
            _ => [100, 100, 100],
        })
    }

    fn gate(keepalive_ms: i64) -> MotionGate {
        MotionGate::new(MotionConfig { keepalive_ms, ..MotionConfig::default() })
    }

    #[test]
    fn first_frame_is_analysed_then_static_scene_is_not() {
        let mut g = gate(60_000);
        assert_eq!(g.check(&scene(0, None), None), (true, 0.0));
        for i in 1..20 {
            let (analyse, score) = g.check(&scene(i * 166, None), None);
            assert!(!analyse, "static frame {i} analysed (score {score})");
            assert_eq!(score, 0.0);
        }
    }

    #[test]
    fn moving_vehicle_triggers_motion() {
        let mut g = gate(60_000);
        g.check(&scene(0, None), None);
        g.check(&scene(166, None), None);
        let mut triggered = 0;
        for i in 0..10 {
            let (analyse, score) = g.check(&scene(332 + i * 166, Some(20 + i as u32 * 25)), None);
            assert!(score > 0.004, "frame {i}: score {score}");
            triggered += usize::from(analyse);
        }
        assert_eq!(triggered, 10);
        assert!(g.last_score() > 0.0);
    }

    #[test]
    fn sensor_noise_does_not_trigger() {
        let mut g = gate(60_000);
        let mut rng = Lcg(7);
        for i in 0..30 {
            let f = frame_with(i * 166, |_, _| {
                let v = (100 + (rng.next() % 21) as i32 - 10) as u8; // +-10 grey levels per pixel
                [v, v, v]
            });
            let (analyse, score) = g.check(&f, None);
            if i > 0 {
                assert!(!analyse, "noise frame {i} analysed (score {score})");
            }
        }
    }

    #[test]
    fn global_brightness_change_does_not_trigger() {
        let mut g = gate(60_000);
        g.check(&scene(0, None), None);
        for (i, level) in [100u8, 130, 160, 90].iter().enumerate() {
            let f = frame_with(166 * (i as i64 + 1), |_, _| [*level; 3]);
            let (analyse, score) = g.check(&f, None);
            assert!(!analyse, "exposure step to {level} analysed (score {score})");
        }
    }

    #[test]
    fn motion_outside_roi_is_ignored_and_inside_counts() {
        let mut g = gate(60_000);
        let right_half = Some([0.5, 0.0, 1.0, 1.0]);
        g.check(&scene(0, None), right_half);
        // vehicle stays in the left half (x < 160)
        for i in 1..6 {
            let (analyse, score) = g.check(&scene(i * 166, Some(10 + i as u32 * 15)), right_half);
            assert!(!analyse, "left-half motion analysed (score {score})");
        }
        let mut g = gate(60_000);
        g.check(&scene(0, None), right_half);
        let (analyse, score) = g.check(&scene(166, Some(200)), right_half);
        assert!(analyse && score > 0.004, "right-half motion missed (score {score})");
    }

    #[test]
    fn keepalive_forces_periodic_analysis() {
        let mut g = gate(2_000);
        let analysed: Vec<i64> = (0..=12)
            .map(|i| i * 500)
            .filter(|&ts| g.check(&scene(ts, None), None).0)
            .collect();
        assert_eq!(analysed, [0, 2_000, 4_000, 6_000]);
        // keepalive disabled
        let mut g = gate(0);
        let count = (0..=12).filter(|i| g.check(&scene(i * 500, None), None).0).count();
        assert_eq!(count, 1);
    }

    #[test]
    fn clock_going_backwards_forces_analysis() {
        let mut g = gate(60_000);
        g.check(&scene(10_000, None), None);
        assert!(!g.check(&scene(10_166, None), None).0);
        assert!(g.check(&scene(5_000, None), None).0);
        assert!(!g.check(&scene(5_166, None), None).0);
    }

    #[test]
    fn disabled_gate_analyses_everything() {
        let mut g = MotionGate::new(MotionConfig { enabled: false, ..MotionConfig::default() });
        for i in 0..5 {
            assert_eq!(g.check(&scene(i * 166, None), None), (true, 0.0));
        }
    }

    #[test]
    fn resolution_change_and_reset_restart_the_model() {
        let mut g = gate(60_000);
        g.check(&scene(0, None), None);
        assert!(!g.check(&scene(166, None), None).0);
        let small = VideoFrame { width: 160, height: 120, data: Arc::new(vec![100; 160 * 120 * 3]), ..scene(332, None) };
        assert_eq!(g.check(&small, None), (true, 0.0));
        assert!(!g.check(&VideoFrame { ts_ms: 500, ..small.clone() }, None).0);
        g.reset();
        assert!(g.check(&VideoFrame { ts_ms: 700, ..small }, None).0);
    }

    #[test]
    fn malformed_frames_and_rois_never_panic() {
        let mut g = gate(60_000);
        let broken = VideoFrame { data: Arc::new(vec![0; 10]), ..scene(0, None) };
        assert_eq!(g.check(&broken, None), (true, 0.0));
        let empty = VideoFrame { width: 0, height: 0, data: Arc::new(Vec::new()), ..scene(0, None) };
        assert_eq!(g.check(&empty, None), (true, 0.0));
        let tiny = VideoFrame { width: 1, height: 1, data: Arc::new(vec![1, 2, 3]), ..scene(0, None) };
        assert!(g.check(&tiny, None).0);
        assert!(!g.check(&VideoFrame { ts_ms: 10, ..tiny.clone() }, Some([0.0, 0.0, 1.0, 1.0])).0);
        for roi in [
            [f32::NAN, 0.0, 1.0, 1.0],
            [0.9, 0.9, 0.1, 0.1],
            [-5.0, -5.0, 5.0, 5.0],
            [0.5, 0.5, 0.5, 0.5],
            [1.0, 1.0, 1.0, 1.0],
            [0.999, 0.999, 1.0, 1.0],
        ] {
            let (_, score) = g.check(&scene(1_000, Some(100)), Some(roi));
            assert!((0.0..=1.0).contains(&score), "{roi:?} -> {score}");
        }
    }

    #[test]
    fn roi_rect_mapping() {
        assert_eq!(roi_rect(None, 160, 90), Rect { x0: 0, y0: 0, x1: 160, y1: 90 });
        assert_eq!(roi_rect(Some([0.0, 0.25, 1.0, 1.0]), 160, 90), Rect { x0: 0, y0: 22, x1: 160, y1: 90 });
        assert_eq!(roi_rect(Some([0.5, 0.5, 0.5, 0.9]), 160, 90), Rect { x0: 0, y0: 0, x1: 160, y1: 90 });
        assert_eq!(roi_rect(Some([1.0, 0.0, 1.0, 1.0]), 160, 90), Rect { x0: 0, y0: 0, x1: 160, y1: 90 });
        let r = roi_rect(Some([0.999, 0.999, 1.0, 1.0]), 160, 90);
        assert!(r.x1 > r.x0 && r.y1 > r.y0 && r.x1 <= 160 && r.y1 <= 90);
    }

    #[test]
    fn spans_cover_the_source_with_bounded_samples() {
        for (src, out) in [(1920, 160), (320, 160), (160, 160), (100, 160), (7, 3), (1, 1)] {
            let s = spans(src, out);
            assert_eq!(s.len(), out);
            for span in &s {
                assert!(span.start < span.end && span.end <= src.max(1));
                assert!((span.end - span.start).div_ceil(span.step) <= 2 * SAMPLES_PER_AXIS);
            }
        }
    }
}
