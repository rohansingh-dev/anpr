//! Box motion model, association cost/gate and the tracker's monotonic clock.
//!
//! Frames reach the tracker at irregular intervals: motion gating skips quiet frames, so
//! consecutive analysed frames can be 100-2000 ms apart. Everything here therefore works
//! in milliseconds. Velocities are pixels (or log-size) per millisecond, predictions
//! extrapolate by the real elapsed time, and the association gate widens with it.

use crate::geometry::BBox;

/// Longest horizon a box is extrapolated over; beyond it the prediction stays put.
pub(crate) const MAX_PREDICT_MS: i64 = 3_000;
/// Fastest centre motion accepted into a velocity estimate, in box diagonals per second.
const MAX_SPEED_DIAG_PER_S: f32 = 6.0;
/// Fastest scale change accepted into a velocity estimate, as `|d ln(size)|` per second.
const MAX_SCALE_RATE_PER_S: f32 = 1.5;
/// Weight of a new velocity measurement in the exponential smoothing.
const VELOCITY_ALPHA: f32 = 0.6;
/// Largest predicted scale change (`ln 2`: at most double or half the size).
const MAX_LOG_SCALE: f32 = std::f32::consts::LN_2;
/// Largest allowed centre distance in normalised units, whatever the elapsed time.
const MAX_REACH: f32 = 3.0;
/// Expected travel (normalised units) from which a velocity gives the motion direction.
const MIN_DIRECTED_TRAVEL: f32 = 0.3;
/// How far (normalised units) behind its last observed position a moving object may be
/// found: it can stop, but it does not reverse.
const BACK_MARGIN: f32 = 0.35;
/// Weight of cross-track displacement relative to along-track displacement for moving
/// objects: vehicles speed up and brake far more than they move sideways.
const CROSS_WEIGHT: f32 = 2.0;
/// A box this close (pixels) to the frame border is cut by it: its size says little.
const BORDER_PX: f32 = 2.0;

/// Constant-velocity state of one box: the last observed box, when it was seen and the
/// smoothed velocity of its centre and of its (isotropic) log-size.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Kinematics {
    bbox: BBox,
    t: i64,
    vx: f32,
    vy: f32,
    vs: f32,
    has_velocity: bool,
}

impl Kinematics {
    /// First observation.
    pub(crate) fn new(bbox: BBox, t: i64) -> Self {
        Self { bbox, t, vx: 0.0, vy: 0.0, vs: 0.0, has_velocity: false }
    }

    /// Last observed box.
    pub(crate) fn bbox(&self) -> BBox {
        self.bbox
    }

    /// Milliseconds since the last observation (never negative).
    pub(crate) fn elapsed(&self, t: i64) -> i64 {
        t.saturating_sub(self.t).max(0)
    }

    /// What the gate needs to know about the motion up to time `t`.
    pub(crate) fn motion(&self, t: i64) -> Motion {
        Motion { dt_ms: self.elapsed(t), velocity: self.has_velocity.then_some((self.vx, self.vy)) }
    }

    /// How far (in box diagonals) the object will have gone at time `t` if it drives on.
    pub(crate) fn travel(&self, t: i64) -> f32 {
        if !self.has_velocity {
            return 0.0;
        }
        self.vx.hypot(self.vy) * self.elapsed(t).min(MAX_PREDICT_MS) as f32 / self.bbox.diagonal().max(1.0)
    }

    /// Folds in an observation at time `t`. The velocity is measured over the real gap
    /// since the previous observation (however many frames were skipped), clamped to a
    /// plausible speed, and smoothed.
    pub(crate) fn observe(&mut self, bbox: BBox, t: i64) {
        let dt = t.saturating_sub(self.t);
        if dt > 0 {
            let dt = dt as f32;
            let (cx0, cy0) = self.bbox.center();
            let (cx1, cy1) = bbox.center();
            let diag = (0.5 * (self.bbox.diagonal() + bbox.diagonal())).max(1.0);
            let vmax = MAX_SPEED_DIAG_PER_S * diag / 1000.0;
            let smax = MAX_SCALE_RATE_PER_S / 1000.0;
            let ivx = ((cx1 - cx0) / dt).clamp(-vmax, vmax);
            let ivy = ((cy1 - cy0) / dt).clamp(-vmax, vmax);
            let (a0, a1) = (self.bbox.area(), bbox.area());
            let ivs = if a0 > 0.0 && a1 > 0.0 { (0.5 * (a1 / a0).ln() / dt).clamp(-smax, smax) } else { 0.0 };
            let alpha = if self.has_velocity { VELOCITY_ALPHA } else { 1.0 };
            self.vx = alpha * ivx + (1.0 - alpha) * self.vx;
            self.vy = alpha * ivy + (1.0 - alpha) * self.vy;
            self.vs = alpha * ivs + (1.0 - alpha) * self.vs;
            self.has_velocity = true;
            self.t = t;
            if !(self.vx.is_finite() && self.vy.is_finite() && self.vs.is_finite()) {
                self.vx = 0.0;
                self.vy = 0.0;
                self.vs = 0.0;
                self.has_velocity = false;
            }
        }
        self.bbox = bbox;
    }

    /// Box extrapolated to time `t` (at most [`MAX_PREDICT_MS`] ahead).
    pub(crate) fn predict(&self, t: i64) -> BBox {
        if !self.has_velocity {
            return self.bbox;
        }
        let dt = self.elapsed(t).min(MAX_PREDICT_MS) as f32;
        let (cx, cy) = self.bbox.center();
        let scale = (self.vs * dt).clamp(-MAX_LOG_SCALE, MAX_LOG_SCALE).exp();
        BBox::from_center(cx + self.vx * dt, cy + self.vy * dt, self.bbox.w() * scale, self.bbox.h() * scale)
    }

    /// Absorbs another state of the same object, keeping the more recent one.
    pub(crate) fn newer(a: Option<Self>, b: Option<Self>) -> Option<Self> {
        match (a, b) {
            (Some(x), Some(y)) => Some(if y.t > x.t { y } else { x }),
            (x, y) => x.or(y),
        }
    }
}

/// A track's motion since its box was last observed.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Motion {
    /// Milliseconds since the last observation.
    pub(crate) dt_ms: i64,
    /// Smoothed centre velocity in pixels per millisecond, once measured.
    pub(crate) velocity: Option<(f32, f32)>,
}

/// How a detection is compared with a track's predicted box.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Gate {
    /// IoU that always passes the gate.
    pub(crate) iou_match: f32,
    /// Multiplier on the distance normaliser: 1 for vehicles; larger for plates, which
    /// move many of their own diagonals per second.
    pub(crate) scale_mult: f32,
    /// Multiplier on the allowed reach: 1 normally, below 1 for stricter decisions
    /// (low-confidence second pass, merges).
    pub(crate) strictness: f32,
    /// Frame size (0 if unknown), to recognise boxes cut by the border.
    pub(crate) frame: (u32, u32),
}

/// Association cost (`0..=1`, lower is better) of detection `det` against `pred`, a
/// track's box predicted from `motion`; `None` outside the gate.
///
/// cost = `0.6 * (1 - IoU) + 0.4 * min(1, d / reach)`. `d` is the distance between the
/// centres in units of the boxes' mean diagonal; for an object moving clearly enough to
/// have a direction, cross-track displacement counts [`CROSS_WEIGHT`] times. `reach`, the
/// allowed distance, grows with the elapsed time (more for tracks without a velocity
/// estimate yet). The gate passes when the IoU reaches `iou_match`, or when `d <= reach`,
/// a moving object is not found behind where it was last seen, and the sizes differ by
/// less than a factor that also grows with the elapsed time (not checked for boxes cut
/// by the frame border, whose size is unknown).
pub(crate) fn match_cost(pred: &BBox, det: &BBox, motion: Motion, gate: Gate) -> Option<f32> {
    let iou = pred.iou(det);
    let scale = (0.5 * (pred.diagonal() + det.diagonal()) * gate.scale_mult).max(1.0);
    let dt_ms = motion.dt_ms.clamp(0, MAX_PREDICT_MS);
    let dt_s = dt_ms as f32 / 1000.0;
    let ((pcx, pcy), (dcx, dcy)) = (pred.center(), det.center());
    let (dx, dy) = ((dcx - pcx) / scale, (dcy - pcy) / scale);
    let mut dist = dx.hypot(dy);
    let mut plausible = true;
    if let Some((vx, vy)) = motion.velocity {
        let speed = vx.hypot(vy);
        let travel = speed * dt_ms as f32 / scale;
        if speed > 0.0 && travel >= MIN_DIRECTED_TRAVEL {
            let (ux, uy) = (vx / speed, vy / speed);
            let along = dx * ux + dy * uy;
            let cross = (dx * uy - dy * ux).abs();
            plausible = along >= -(travel + BACK_MARGIN);
            dist = along.hypot(CROSS_WEIGHT * cross);
        }
    }
    let reach = if motion.velocity.is_some() { 0.5 + 0.75 * dt_s } else { 0.6 + 1.25 * dt_s };
    let reach = (reach.min(MAX_REACH) * gate.strictness).max(0.05);
    let (fw, fh) = gate.frame;
    let cut = |b: &BBox| b.border_gap(fw, fh).is_some_and(|g| g <= BORDER_PX);
    let max_ratio = if cut(pred) || cut(det) {
        f32::INFINITY
    } else if motion.velocity.is_some() {
        (1.3 + 0.3 * dt_s).min(2.0)
    } else {
        (1.6 + 0.8 * dt_s).min(3.0)
    };
    let overlap_ok = iou > 0.0 && iou >= gate.iou_match;
    let near_ok = plausible && dist <= reach && pred.size_ratio(det) <= max_ratio;
    if !(overlap_ok || near_ok) || !dist.is_finite() {
        return None;
    }
    Some(0.6 * (1.0 - iou) + 0.4 * (dist / reach).min(1.0))
}

/// Backward step of the input timestamps treated as a clock reset rather than jitter.
const BACKWARD_JUMP_MS: i64 = 5_000;

/// Monotonic tracker time built from caller timestamps.
///
/// Small backward steps (out-of-order calls) hold the clock still; a large backward jump
/// (wall clock set back) is absorbed into an offset so durations keep counting from where
/// they were. Arithmetic saturates, so extreme timestamps never overflow.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Clock {
    last_raw: Option<i64>,
    offset: i64,
    now: i64,
}

impl Clock {
    /// Feeds a caller timestamp; returns the monotonic time.
    pub(crate) fn advance(&mut self, raw: i64) -> i64 {
        match self.last_raw {
            None => self.now = raw,
            Some(prev) => {
                if raw < prev.saturating_sub(BACKWARD_JUMP_MS) {
                    self.offset = self.offset.saturating_add(prev.saturating_sub(raw));
                }
                self.now = self.now.max(raw.saturating_add(self.offset));
            }
        }
        self.last_raw = Some(raw);
        self.now
    }

    /// Current monotonic time (the value of the last [`advance`](Self::advance)).
    pub(crate) fn now(&self) -> i64 {
        self.now
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const VEHICLE: Gate = Gate { iou_match: 0.25, scale_mult: 1.0, strictness: 1.0, frame: (1280, 720) };

    fn still(dt_ms: i64) -> Motion {
        Motion { dt_ms, velocity: None }
    }

    fn car(x: f32) -> BBox {
        BBox::new(x, 400.0, x + 200.0, 520.0)
    }

    #[test]
    fn prediction_scales_with_elapsed_time() {
        let mut k = Kinematics::new(car(100.0), 0);
        assert_eq!(k.predict(5_000), car(100.0)); // no velocity yet: stays put
        k.observe(car(300.0), 1_000); // 0.2 px/ms
        assert!(k.motion(1_000).velocity.is_some());
        let p = k.predict(1_500);
        assert!((p.x1 - 400.0).abs() < 1e-3, "{p:?}");
        let p = k.predict(3_000);
        assert!((p.x1 - 700.0).abs() < 1e-3, "{p:?}");
        // Horizon cap: 3 s at most.
        let p = k.predict(60_000);
        assert!((p.x1 - 900.0).abs() < 1e-3, "{p:?}");
        // Asking for the past never extrapolates backwards.
        assert_eq!(k.predict(0), car(300.0));
    }

    #[test]
    fn velocity_is_smoothed_and_clamped() {
        let mut k = Kinematics::new(car(0.0), 0);
        k.observe(car(1.0e6), 10); // absurd jump: clamped to 6 diagonals per second
        let p = k.predict(1_010);
        let moved = p.x1 - 1.0e6;
        let diag = car(0.0).diagonal();
        assert!(moved <= 6.0 * diag + 1.0, "{moved}");
        // Same-instant observation keeps the velocity.
        let before = k;
        k.observe(car(1.0e6), 10);
        assert_eq!(k.predict(500), before.predict(500));
    }

    #[test]
    fn growing_box_predicts_growth() {
        let mut k = Kinematics::new(BBox::from_center(500.0, 300.0, 100.0, 60.0), 0);
        k.observe(BBox::from_center(500.0, 320.0, 120.0, 72.0), 500);
        let p = k.predict(1_000);
        assert!(p.w() > 130.0 && p.w() < 160.0, "{p:?}");
        assert!(p.center().1 > 330.0, "{p:?}");
    }

    #[test]
    fn gate_widens_with_time() {
        // 250 px apart, no overlap: rejected 100 ms later, accepted 1 s later.
        let (a, b) = (car(10.0), car(260.0));
        assert!(match_cost(&a, &b, still(100), VEHICLE).is_none());
        let c = match_cost(&a, &b, still(1_000), VEHICLE).expect("within reach after 1 s");
        assert!(c > 0.6 && c <= 1.0, "{c}");
        // Perfect overlap: cost 0, any time.
        let moving = Motion { dt_ms: 0, velocity: Some((0.2, 0.0)) };
        assert_eq!(match_cost(&a, &a, moving, VEHICLE), Some(0.0));
        // Very different sizes do not match on distance alone...
        let small = BBox::from_center(110.0, 460.0, 30.0, 30.0);
        assert!(match_cost(&a, &small, still(1_000), VEHICLE).is_none());
        // ...unless one of the boxes is cut by the frame border.
        let sliver = BBox::new(1268.0, 400.0, 1280.0, 520.0);
        let entered = BBox::new(1000.0, 400.0, 1200.0, 520.0);
        assert!(match_cost(&sliver, &entered, still(1_000), VEHICLE).is_some());
        // Stricter gate rejects what the normal one accepts.
        let strict = Gate { strictness: 0.3, ..VEHICLE };
        assert!(match_cost(&a, &b, still(1_000), strict).is_none());
    }

    #[test]
    fn moving_objects_are_gated_along_their_path() {
        // Predicted at x = 500 after moving right at 0.2 px/ms for 1 s (from x = 300).
        let pred = car(500.0);
        let motion = Motion { dt_ms: 1_000, velocity: Some((0.2, 0.0)) };
        // Ahead of or a little short of the prediction: fine (speeding up, braking).
        assert!(match_cost(&pred, &car(700.0), motion, VEHICLE).is_some());
        assert!(match_cost(&pred, &car(330.0), motion, VEHICLE).is_some());
        // Well behind where it was last seen: it does not reverse.
        assert!(match_cost(&pred, &car(150.0), motion, VEHICLE).is_none());
        // The same distance sideways costs more than along the path, and too far sideways
        // is rejected.
        let along = match_cost(&pred, &car(640.0), motion, VEHICLE).expect("along the path");
        let side = BBox::new(500.0, 540.0, 700.0, 660.0); // 140 px below
        let across = match_cost(&pred, &side, motion, VEHICLE).expect("a little sideways");
        assert!(across > along, "{across} vs {along}");
        let far_side = BBox::new(500.0, 600.0, 700.0, 720.0);
        assert!(match_cost(&pred, &far_side, motion, VEHICLE).is_none());
        // A slow object has no reliable direction: isotropic.
        let crawl = Motion { dt_ms: 1_000, velocity: Some((0.01, 0.0)) };
        assert!(match_cost(&pred, &car(380.0), crawl, VEHICLE).is_some());
        // With a velocity, sizes must agree more closely than without.
        let bigger = BBox::from_center(780.0, 460.0, 300.0, 180.0);
        assert!(match_cost(&pred, &bigger, Motion { dt_ms: 300, velocity: Some((0.2, 0.0)) }, VEHICLE).is_none());
        assert!(match_cost(&pred, &bigger, still(300), VEHICLE).is_some());
    }

    #[test]
    fn plates_use_a_wider_distance_scale() {
        let p0 = BBox::new(100.0, 100.0, 160.0, 120.0);
        let p1 = BBox::new(180.0, 110.0, 240.0, 130.0); // 80 px away, ~1.3 plate diagonals
        let plate = Gate { scale_mult: 3.0, ..VEHICLE };
        assert!(match_cost(&p0, &p1, still(166), VEHICLE).is_none());
        assert!(match_cost(&p0, &p1, still(166), plate).is_some());
    }

    #[test]
    fn clock_is_monotonic_and_survives_jumps() {
        let mut c = Clock::default();
        assert_eq!(c.advance(10_000), 10_000);
        assert_eq!(c.advance(9_800), 10_000); // jitter: hold
        assert_eq!(c.advance(10_100), 10_100);
        // Wall clock set back an hour: time continues from where it was.
        assert_eq!(c.advance(10_100 - 3_600_000), 10_100);
        assert_eq!(c.advance(10_600 - 3_600_000), 10_600);
        assert_eq!(c.now(), 10_600);
        // Extreme values saturate instead of overflowing.
        let mut c = Clock::default();
        c.advance(i64::MIN);
        assert_eq!(c.advance(i64::MAX), i64::MAX);
        let mut c = Clock::default();
        c.advance(i64::MAX);
        assert!(c.advance(i64::MIN) >= i64::MAX - 1);
    }
}
