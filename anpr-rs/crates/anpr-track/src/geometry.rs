//! Axis-aligned boxes in original frame pixels.

use serde::{Deserialize, Serialize};

/// Largest coordinate magnitude [`BBox::sanitized`] keeps when the frame size is unknown.
/// It keeps every derived quantity (areas, distances, IoU) finite in `f32`.
pub const MAX_COORD: f32 = 1.0e6;

/// Smallest width and height, in pixels, of a box the tracker accepts.
pub const MIN_SIDE: f32 = 0.5;

/// Axis-aligned box `[x1, y1, x2, y2]` in original frame pixels.
///
/// A well-formed box has `x1 <= x2` and `y1 <= y2`. The helpers never panic and never
/// return NaN: an inverted or non-finite box has zero width, height and area, and an IoU
/// of 0 with anything.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Default)]
pub struct BBox {
    /// Left edge.
    pub x1: f32,
    /// Top edge.
    pub y1: f32,
    /// Right edge.
    pub x2: f32,
    /// Bottom edge.
    pub y2: f32,
}

/// `v` if finite, else 0.
fn finite_or_zero(v: f32) -> f32 {
    if v.is_finite() { v } else { 0.0 }
}

impl BBox {
    /// Box from its corners.
    #[must_use]
    pub const fn new(x1: f32, y1: f32, x2: f32, y2: f32) -> Self {
        Self { x1, y1, x2, y2 }
    }

    /// Box from `[x1, y1, x2, y2]`.
    #[must_use]
    pub const fn from_array(a: [f32; 4]) -> Self {
        Self::new(a[0], a[1], a[2], a[3])
    }

    /// `[x1, y1, x2, y2]`.
    #[must_use]
    pub const fn as_array(&self) -> [f32; 4] {
        [self.x1, self.y1, self.x2, self.y2]
    }

    /// Box of size `w x h` centred on `(cx, cy)` (negative sizes count as 0).
    #[must_use]
    pub fn from_center(cx: f32, cy: f32, w: f32, h: f32) -> Self {
        let (hw, hh) = (0.5 * w.max(0.0), 0.5 * h.max(0.0));
        Self::new(cx - hw, cy - hh, cx + hw, cy + hh)
    }

    /// Width; 0 for an inverted or non-finite box.
    #[must_use]
    pub fn w(&self) -> f32 {
        finite_or_zero(self.x2 - self.x1).max(0.0)
    }

    /// Height; 0 for an inverted or non-finite box.
    #[must_use]
    pub fn h(&self) -> f32 {
        finite_or_zero(self.y2 - self.y1).max(0.0)
    }

    /// Area (`w * h`).
    #[must_use]
    pub fn area(&self) -> f32 {
        finite_or_zero(self.w() * self.h())
    }

    /// Centre point `(cx, cy)`.
    #[must_use]
    pub fn center(&self) -> (f32, f32) {
        (0.5 * (self.x1 + self.x2), 0.5 * (self.y1 + self.y2))
    }

    /// Length of the diagonal.
    #[must_use]
    pub fn diagonal(&self) -> f32 {
        finite_or_zero(self.w().hypot(self.h()))
    }

    /// Distance between the two centres; 0 when either box is non-finite.
    #[must_use]
    pub fn center_distance(&self, other: &BBox) -> f32 {
        let (ax, ay) = self.center();
        let (bx, by) = other.center();
        finite_or_zero((ax - bx).hypot(ay - by))
    }

    /// Intersection over union in `0..=1`; 0 when the union is empty or not finite.
    #[must_use]
    pub fn iou(&self, other: &BBox) -> f32 {
        let iw = (self.x2.min(other.x2) - self.x1.max(other.x1)).max(0.0);
        let ih = (self.y2.min(other.y2) - self.y1.max(other.y1)).max(0.0);
        let inter = iw * ih;
        let union = self.area() + other.area() - inter;
        if !inter.is_finite() || !union.is_finite() || union <= 0.0 {
            return 0.0;
        }
        (inter / union).clamp(0.0, 1.0)
    }

    /// `(x, y)` lies inside the box or on its edge.
    #[must_use]
    pub fn contains_point(&self, x: f32, y: f32) -> bool {
        x >= self.x1 && x <= self.x2 && y >= self.y1 && y <= self.y2
    }

    /// Every coordinate is finite.
    #[must_use]
    pub fn is_finite(&self) -> bool {
        self.x1.is_finite() && self.y1.is_finite() && self.x2.is_finite() && self.y2.is_finite()
    }

    /// The box grown by `frac` of its size on every side (shrunk for negative `frac`).
    #[must_use]
    pub fn expanded(&self, frac: f32) -> BBox {
        let (cx, cy) = self.center();
        let k = (1.0 + 2.0 * frac).max(0.0);
        BBox::from_center(cx, cy, self.w() * k, self.h() * k)
    }

    /// The box made usable for tracking, or `None` when that is impossible.
    ///
    /// Swapped corners are reordered. The box is clipped to a `frame_w x frame_h` frame,
    /// or to `±`[`MAX_COORD`] when the frame size is 0 (unknown). `None` comes back when a
    /// coordinate is not finite or the clipped box is thinner than [`MIN_SIDE`].
    #[must_use]
    pub fn sanitized(&self, frame_w: u32, frame_h: u32) -> Option<BBox> {
        if !self.is_finite() {
            return None;
        }
        let (lo_x, hi_x) = if frame_w > 0 { (0.0, frame_w as f32) } else { (-MAX_COORD, MAX_COORD) };
        let (lo_y, hi_y) = if frame_h > 0 { (0.0, frame_h as f32) } else { (-MAX_COORD, MAX_COORD) };
        let x1 = self.x1.min(self.x2).clamp(lo_x, hi_x);
        let x2 = self.x1.max(self.x2).clamp(lo_x, hi_x);
        let y1 = self.y1.min(self.y2).clamp(lo_y, hi_y);
        let y2 = self.y1.max(self.y2).clamp(lo_y, hi_y);
        (x2 - x1 >= MIN_SIDE && y2 - y1 >= MIN_SIDE).then_some(BBox::new(x1, y1, x2, y2))
    }

    /// Linear size ratio of two boxes (`sqrt` of the area ratio), always `>= 1`; a very
    /// large number when either box is empty.
    #[must_use]
    pub(crate) fn size_ratio(&self, other: &BBox) -> f32 {
        let (a, b) = (self.area(), other.area());
        if a <= 0.0 || b <= 0.0 {
            return f32::MAX;
        }
        let r = (a / b).sqrt();
        if r.is_finite() && r > 0.0 { r.max(1.0 / r) } else { f32::MAX }
    }

    /// Fraction of the box's area inside a `frame_w x frame_h` frame; `None` when the frame
    /// size is unknown or the box is empty.
    #[must_use]
    pub(crate) fn visible_fraction(&self, frame_w: u32, frame_h: u32) -> Option<f32> {
        let area = self.area();
        if frame_w == 0 || frame_h == 0 || !(area > 0.0 && area.is_finite()) {
            return None;
        }
        let iw = (self.x2.min(frame_w as f32) - self.x1.max(0.0)).max(0.0);
        let ih = (self.y2.min(frame_h as f32) - self.y1.max(0.0)).max(0.0);
        let frac = iw * ih / area;
        frac.is_finite().then(|| frac.clamp(0.0, 1.0))
    }

    /// Distance, in pixels, from the box to the nearest frame border; `None` when the frame
    /// size is unknown.
    #[must_use]
    pub(crate) fn border_gap(&self, frame_w: u32, frame_h: u32) -> Option<f32> {
        if frame_w == 0 || frame_h == 0 {
            return None;
        }
        let gap = self
            .x1
            .min(self.y1)
            .min(frame_w as f32 - self.x2)
            .min(frame_h as f32 - self.y2);
        Some(finite_or_zero(gap))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const EPS: f32 = 1e-5;

    #[test]
    fn visible_fraction_of_boxes_leaving_the_frame() {
        let b = BBox::new(-50.0, 0.0, 50.0, 10.0);
        assert!((b.visible_fraction(100, 100).unwrap_or(-1.0) - 0.5).abs() < EPS);
        assert_eq!(BBox::new(10.0, 10.0, 20.0, 20.0).visible_fraction(100, 100), Some(1.0));
        assert_eq!(BBox::new(-30.0, 10.0, -10.0, 20.0).visible_fraction(100, 100), Some(0.0));
        assert_eq!(BBox::new(150.0, 150.0, 200.0, 200.0).visible_fraction(100, 100), Some(0.0));
        assert_eq!(b.visible_fraction(0, 100), None);
        assert_eq!(BBox::new(5.0, 5.0, 5.0, 9.0).visible_fraction(100, 100), None);
    }

    #[test]
    fn size_helpers() {
        let b = BBox::new(10.0, 20.0, 40.0, 60.0);
        assert_eq!((b.w(), b.h(), b.area()), (30.0, 40.0, 1200.0));
        assert_eq!(b.center(), (25.0, 40.0));
        assert!((b.diagonal() - 50.0).abs() < EPS);
        assert_eq!(BBox::from_array(b.as_array()), b);
        assert_eq!(BBox::from_center(25.0, 40.0, 30.0, 40.0), b);
    }

    #[test]
    fn iou_cases() {
        let a = BBox::new(0.0, 0.0, 10.0, 10.0);
        assert!((a.iou(&a) - 1.0).abs() < EPS);
        assert_eq!(a.iou(&BBox::new(20.0, 20.0, 30.0, 30.0)), 0.0);
        // Touching edges: no overlap.
        assert_eq!(a.iou(&BBox::new(10.0, 0.0, 20.0, 10.0)), 0.0);
        // Half overlap: 50 / 150.
        let b = BBox::new(5.0, 0.0, 15.0, 10.0);
        assert!((a.iou(&b) - 1.0 / 3.0).abs() < EPS);
        assert!((a.iou(&b) - b.iou(&a)).abs() < EPS);
    }

    #[test]
    fn degenerate_boxes_are_safe() {
        let nan = BBox::new(f32::NAN, 0.0, 10.0, 10.0);
        let inf = BBox::new(0.0, 0.0, f32::INFINITY, 10.0);
        let inverted = BBox::new(10.0, 10.0, 0.0, 0.0);
        let ok = BBox::new(0.0, 0.0, 10.0, 10.0);
        for b in [nan, inf, inverted, BBox::default()] {
            let iou = b.iou(&ok);
            assert!((0.0..=1.0).contains(&iou), "{b:?} -> {iou}");
            assert!(b.w().is_finite() && b.h().is_finite() && b.area().is_finite());
            assert!(b.diagonal().is_finite() && b.center_distance(&ok).is_finite());
        }
        assert_eq!(inverted.area(), 0.0);
        assert!(!nan.contains_point(5.0, 5.0));
        assert!(!ok.contains_point(f32::NAN, 5.0));
    }

    #[test]
    fn contains_point_is_inclusive() {
        let b = BBox::new(0.0, 0.0, 10.0, 10.0);
        assert!(b.contains_point(0.0, 10.0) && b.contains_point(5.0, 5.0));
        assert!(!b.contains_point(10.1, 5.0));
    }

    #[test]
    fn sanitized_orders_clips_and_rejects() {
        let swapped = BBox::new(50.0, 40.0, 10.0, 20.0);
        assert_eq!(swapped.sanitized(100, 100), Some(BBox::new(10.0, 20.0, 50.0, 40.0)));
        // Clipped to the frame.
        assert_eq!(
            BBox::new(-20.0, -5.0, 30.0, 500.0).sanitized(100, 100),
            Some(BBox::new(0.0, 0.0, 30.0, 100.0))
        );
        // Entirely outside the frame, too thin, or not finite.
        assert_eq!(BBox::new(200.0, 10.0, 300.0, 50.0).sanitized(100, 100), None);
        assert_eq!(BBox::new(10.0, 10.0, 10.2, 50.0).sanitized(100, 100), None);
        assert_eq!(BBox::new(f32::NAN, 0.0, 1.0, 1.0).sanitized(100, 100), None);
        // Unknown frame size: only the coordinate bound applies.
        assert_eq!(
            BBox::new(-1.0e9, 0.0, 10.0, 10.0).sanitized(0, 0),
            Some(BBox::new(-MAX_COORD, 0.0, 10.0, 10.0))
        );
    }

    #[test]
    fn size_ratio_and_border_gap() {
        let a = BBox::new(0.0, 0.0, 10.0, 10.0);
        let b = BBox::new(0.0, 0.0, 20.0, 20.0);
        assert!((a.size_ratio(&b) - 2.0).abs() < EPS && (b.size_ratio(&a) - 2.0).abs() < EPS);
        assert_eq!(a.size_ratio(&BBox::default()), f32::MAX);
        assert_eq!(BBox::new(5.0, 6.0, 90.0, 97.0).border_gap(100, 100), Some(3.0));
        assert_eq!(a.border_gap(0, 100), None);
        let grown = a.expanded(0.5);
        assert_eq!((grown.w(), grown.h(), grown.center()), (20.0, 20.0, (5.0, 5.0)));
    }
}
