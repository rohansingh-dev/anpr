//! Direction of travel from a track's box path: centroid displacement across the image
//! and the trend of the box size (growing = approaching).
//!
//! The displacement is measured between the start and the end of the path, so it holds
//! for a vehicle that drives up and then waits at a barrier as well as for one still
//! moving. Movement thresholds are small fractions of the box size with a pixel floor for
//! detector jitter: an early (confident) event of a slow vehicle, emitted about a second
//! into its track, still gets its direction. The smoothed velocity of the motion model is
//! not used: measured over frame gaps of 100-200 ms, a few pixels of jitter already look
//! like walking speed.

use crate::{geometry::BBox, types::Direction};

/// Samples kept per path. When full, every other sample is dropped, so memory is bounded
/// and the path still spans the whole track.
const MAX_SAMPLES: usize = 48;
/// A track seen for at least this long without moving is `Stationary`; a shorter one
/// without movement is `Unknown`.
const STATIONARY_MIN_MS: i64 = 3_000;
/// A box this close to the frame border (pixels) may be cut off, so its size is not used
/// for the size trend.
const BORDER_PX: f32 = 2.0;

/// What counts as movement for one kind of box.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Thresholds {
    /// Centre shift, as a fraction of the box width (across) or height (up and down).
    shift: f32,
    /// Smallest centre shift in pixels (detector jitter).
    min_px: f32,
    /// `|ln(linear size change)|` that counts as approaching or receding.
    log_scale: f32,
}

/// Vehicle boxes: 6 % of the box size or 4 px; 8 % growth or shrinkage.
pub(crate) const VEHICLE: Thresholds = Thresholds { shift: 0.06, min_px: 4.0, log_scale: 0.076_961 };
/// Plate boxes are about a quarter of their vehicle's width and jitter relatively more:
/// 18 % of the box size or 6 px; 12 % growth or shrinkage.
pub(crate) const PLATE: Thresholds = Thresholds { shift: 0.18, min_px: 6.0, log_scale: 0.113_329 };

#[derive(Debug, Clone, Copy, PartialEq)]
struct Sample {
    t: i64,
    cx: f32,
    cy: f32,
    w: f32,
    h: f32,
    clipped: bool,
}

/// Time-ordered centres and sizes of one kind of box (vehicle or plate) of a track.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct Path {
    samples: Vec<Sample>,
}

impl Path {
    /// Appends the box observed at tracker time `t`.
    pub(crate) fn push(&mut self, t: i64, b: &BBox, frame_w: u32, frame_h: u32) {
        if self.samples.len() >= MAX_SAMPLES {
            self.thin();
        }
        let (cx, cy) = b.center();
        let clipped = b.border_gap(frame_w, frame_h).is_some_and(|gap| gap < BORDER_PX);
        self.samples.push(Sample { t, cx, cy, w: b.w(), h: b.h(), clipped });
    }

    /// Number of samples.
    pub(crate) fn len(&self) -> usize {
        self.samples.len()
    }

    /// Adds another path of the same object (merged tracks), keeping time order.
    pub(crate) fn merge(&mut self, other: &Path) {
        if other.samples.is_empty() {
            return;
        }
        self.samples.extend_from_slice(&other.samples);
        self.samples.sort_by_key(|s| s.t);
        while self.samples.len() > MAX_SAMPLES {
            self.thin();
        }
    }

    /// Keeps the first sample and every other one after it.
    fn thin(&mut self) {
        let mut k = 0usize;
        self.samples.retain(|_| {
            let keep = k % 2 == 0;
            k += 1;
            keep
        });
    }

    /// Direction over the whole path, judged with the movement thresholds `th`.
    ///
    /// The mean of the first and of the last few samples (up to 3 each) are compared:
    /// the horizontal shift relative to the box width, the vertical shift relative to the
    /// box height, and the change of linear size (from boxes not cut off by the frame
    /// border). The strongest signal, relative to its movement threshold, decides.
    /// Vertical motion counts as approaching (down the image) or receding (up), the usual
    /// view of a camera mounted above the road. Without any significant motion the track
    /// is `Stationary` once it spans [`STATIONARY_MIN_MS`], else `Unknown`.
    pub(crate) fn direction(&self, th: Thresholds) -> Direction {
        let n = self.samples.len();
        let (Some(first), Some(last)) = (self.samples.first(), self.samples.last()) else {
            return Direction::Unknown;
        };
        if n < 2 {
            return Direction::Unknown;
        }
        let k = (n / 3).clamp(1, 3);
        let (head, tail) = (self.samples.get(..k).unwrap_or(&[]), self.samples.get(n - k..).unwrap_or(&[]));
        let dx = mean(tail, |s| s.cx) - mean(head, |s| s.cx);
        let dy = mean(tail, |s| s.cy) - mean(head, |s| s.cy);
        let w_ref = (0.5 * (mean(head, |s| s.w) + mean(tail, |s| s.w))).max(1.0);
        let h_ref = (0.5 * (mean(head, |s| s.h) + mean(tail, |s| s.h))).max(1.0);
        let lateral = dx.abs() / (th.shift * w_ref).max(th.min_px);
        let vertical = dy.abs() / (th.shift * h_ref).max(th.min_px);
        let log_scale = self.log_scale_trend(k);
        let depth = log_scale.abs() / th.log_scale;
        if !(lateral.is_finite() && vertical.is_finite() && depth.is_finite()) {
            return Direction::Unknown;
        }
        if lateral < 1.0 && vertical < 1.0 && depth < 1.0 {
            let span = last.t.saturating_sub(first.t);
            return if span >= STATIONARY_MIN_MS { Direction::Stationary } else { Direction::Unknown };
        }
        if lateral >= vertical && lateral >= depth {
            if dx > 0.0 { Direction::LeftToRight } else { Direction::RightToLeft }
        } else if depth >= vertical {
            if log_scale > 0.0 { Direction::Approaching } else { Direction::Receding }
        } else if dy > 0.0 {
            Direction::Approaching
        } else {
            Direction::Receding
        }
    }

    /// `ln(last size / first size)` from unclipped samples (0 when fewer than two).
    fn log_scale_trend(&self, k: usize) -> f32 {
        let unclipped = self.samples.iter().filter(|s| !s.clipped).count();
        if unclipped < 2 {
            return 0.0;
        }
        let m = k.min(unclipped / 2).max(1);
        let area = |s: &Sample| s.w * s.h;
        let first: f32 = self.samples.iter().filter(|s| !s.clipped).take(m).map(area).sum();
        let last: f32 = self.samples.iter().rev().filter(|s| !s.clipped).take(m).map(area).sum();
        if first > 0.0 && last > 0.0 {
            let v = 0.5 * (last / first).ln();
            if v.is_finite() { v } else { 0.0 }
        } else {
            0.0
        }
    }
}

fn mean(samples: &[Sample], f: impl Fn(&Sample) -> f32) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    samples.iter().map(f).sum::<f32>() / samples.len() as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    const W: u32 = 1280;
    const H: u32 = 720;

    fn path(boxes: &[BBox], step_ms: i64) -> Path {
        let mut p = Path::default();
        for (i, b) in boxes.iter().enumerate() {
            p.push(i as i64 * step_ms, b, W, H);
        }
        p
    }

    fn moving(n: usize, f: impl Fn(f32) -> BBox) -> Vec<BBox> {
        (0..n).map(|i| f(i as f32)).collect()
    }

    #[test]
    fn lateral_motion() {
        let ltr = moving(10, |i| BBox::new(100.0 + 40.0 * i, 300.0, 300.0 + 40.0 * i, 420.0));
        assert_eq!(path(&ltr, 166).direction(VEHICLE), Direction::LeftToRight);
        let rtl: Vec<BBox> = ltr.iter().rev().copied().collect();
        assert_eq!(path(&rtl, 166).direction(VEHICLE), Direction::RightToLeft);
    }

    #[test]
    fn approaching_and_receding_by_size() {
        // Grows and moves down: approaching (typical overhead ANPR view).
        let grow = moving(8, |i| BBox::from_center(640.0, 300.0 + 15.0 * i, 100.0 + 20.0 * i, 60.0 + 12.0 * i));
        assert_eq!(path(&grow, 200).direction(VEHICLE), Direction::Approaching);
        let shrink: Vec<BBox> = grow.iter().rev().copied().collect();
        assert_eq!(path(&shrink, 200).direction(VEHICLE), Direction::Receding);
        // Pure growth without displacement.
        let zoom = moving(6, |i| BBox::from_center(640.0, 360.0, 100.0 + 30.0 * i, 60.0 + 18.0 * i));
        assert_eq!(path(&zoom, 200).direction(VEHICLE), Direction::Approaching);
    }

    #[test]
    fn vertical_motion_without_size_change() {
        let down = moving(6, |i| BBox::from_center(640.0, 200.0 + 30.0 * i, 120.0, 60.0));
        assert_eq!(path(&down, 200).direction(VEHICLE), Direction::Approaching);
        let up: Vec<BBox> = down.iter().rev().copied().collect();
        assert_eq!(path(&up, 200).direction(VEHICLE), Direction::Receding);
    }

    #[test]
    fn stationary_and_unknown() {
        let still = moving(8, |i| BBox::new(500.0 + (i % 2.0), 300.0, 700.0, 420.0));
        assert_eq!(path(&still, 500).direction(VEHICLE), Direction::Stationary);
        // Too short to call stationary.
        assert_eq!(path(&still[..3], 100).direction(VEHICLE), Direction::Unknown);
        assert_eq!(path(&still[..1], 100).direction(VEHICLE), Direction::Unknown);
        assert_eq!(Path::default().direction(VEHICLE), Direction::Unknown);
        // Two seconds without moving is not yet "stationary": a car that is about to move
        // off (or crawling) must not be reported as parked by an early event.
        assert_eq!(path(&still[..5], 500).direction(VEHICLE), Direction::Unknown);
    }

    #[test]
    fn slow_vehicles_get_a_direction_within_a_second() {
        // Regression: early (confident) events come about a second into a track; the old
        // half-a-box threshold labelled slow vehicles "stationary" or "unknown" then.
        // 80 px/s, 200 px box, 500 ms and 166 ms frames.
        for step in [500i64, 166] {
            let n = (1_000 / step + 1) as usize;
            let ltr = moving(n, |i| BBox::new(100.0 + 0.08 * step as f32 * i, 300.0, 300.0 + 0.08 * step as f32 * i, 420.0));
            assert_eq!(path(&ltr, step).direction(VEHICLE), Direction::LeftToRight, "step {step}");
            let rtl: Vec<BBox> = ltr.iter().rev().copied().collect();
            assert_eq!(path(&rtl, step).direction(VEHICLE), Direction::RightToLeft, "step {step}");
        }
        // 40 px/s with a 320 px box (a car creeping towards a barrier), 1 s at 6 fps.
        let creep = moving(7, |i| BBox::new(300.0 + 6.64 * i, 300.0, 620.0 + 6.64 * i, 500.0));
        assert_eq!(path(&creep, 166).direction(VEHICLE), Direction::LeftToRight);
        // Slowly approaching: 10 % growth and 15 px down in one second.
        let near = moving(7, |i| {
            let s = 1.0 + 0.1 * i / 6.0;
            BBox::from_center(640.0, 300.0 + 2.5 * i, 200.0 * s, 120.0 * s)
        });
        assert_eq!(path(&near, 166).direction(VEHICLE), Direction::Approaching);
    }

    #[test]
    fn detector_jitter_is_not_movement() {
        // +-3 px centre jitter and +-3 % size jitter around a parked 300x180 box.
        let jitter = [0.0f32, 3.0, -2.0, 1.0, -3.0, 2.0, 0.0, -1.0, 3.0, -2.0];
        let parked = moving(10, |i| {
            let j = jitter[i as usize];
            BBox::from_center(600.0 + j, 400.0 - j, 300.0 * (1.0 + 0.01 * j), 180.0 * (1.0 - 0.01 * j))
        });
        assert_eq!(path(&parked, 500).direction(VEHICLE), Direction::Stationary);
        assert_eq!(path(&parked[..4], 500).direction(VEHICLE), Direction::Unknown);
        // A small plate box jitters by a couple of pixels too.
        let plate = moving(10, |i| {
            let j = jitter[i as usize];
            BBox::from_center(640.0 + j, 500.0 + 0.6 * j, 80.0, 26.0)
        });
        assert_eq!(path(&plate, 500).direction(PLATE), Direction::Stationary);
        // ...while a plate moving 30 px in a second has a direction.
        let moving_plate = moving(7, |i| BBox::from_center(640.0 - 5.0 * i, 500.0, 80.0, 26.0));
        assert_eq!(path(&moving_plate, 166).direction(PLATE), Direction::RightToLeft);
    }

    #[test]
    fn boxes_cut_by_the_border_do_not_fake_growth() {
        // Entering from the left edge: the visible box widens while the car moves right.
        let entering = moving(6, |i| BBox::new(0.0, 300.0, 40.0 + 40.0 * i, 420.0));
        assert_eq!(path(&entering, 166).direction(VEHICLE), Direction::LeftToRight);
    }

    #[test]
    fn thinning_keeps_the_whole_span() {
        let mut p = Path::default();
        for i in 0..500 {
            p.push(i * 10, &BBox::new(i as f32, 0.0, i as f32 + 50.0, 50.0), W, H);
        }
        assert!(p.len() <= MAX_SAMPLES);
        assert_eq!(p.samples[0].t, 0);
        assert_eq!(p.samples[p.len() - 1].t, 4_990);
        assert!(p.samples.windows(2).all(|w| w[0].t <= w[1].t));
        assert_eq!(p.direction(VEHICLE), Direction::LeftToRight);
    }

    #[test]
    fn merge_interleaves_by_time() {
        let mut a = Path::default();
        let mut b = Path::default();
        for i in 0..40 {
            let bx = BBox::new(10.0 * i as f32, 0.0, 10.0 * i as f32 + 60.0, 40.0);
            if i % 2 == 0 { a.push(i * 100, &bx, W, H) } else { b.push(i * 100, &bx, W, H) }
        }
        a.merge(&b);
        assert!(a.len() <= MAX_SAMPLES);
        assert!(a.samples.windows(2).all(|w| w[0].t <= w[1].t));
        assert_eq!(a.direction(VEHICLE), Direction::LeftToRight);
        a.merge(&Path::default());
    }
}
