//! Vehicle colour.
//!
//! Default: HSV histogram vote over the vehicle box with the plate (and a margin) masked
//! out; exact port of `anpr/scene.py::dominant_color` (OpenCV HSV scale H 0..179).
//! Optional: an ONNX colour classifier (`models/vehicle_color.onnx`, NCHW RGB 0..1, with
//! `names` metadata) which replaces the heuristic when configured.

use std::path::Path;

use anyhow::Result;
use fast_image_resize::images::{Image, ImageRef};
use fast_image_resize::{FilterType, PixelType, ResizeAlg, ResizeOptions, Resizer};
use serde::Serialize;

use crate::detector::parse_names;
use crate::engine::{EngineOptions, Model, OptLevel};
use crate::imageops::{ChannelOrder, stretch_tensor};
use crate::types::{BBox, Frame};

pub const COLORS: &[&str] = &[
    "white", "silver", "grey", "black", "red", "blue", "green", "yellow", "orange", "brown", "maroon", "purple", "pink",
    "cyan", "gold", "unknown",
];

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct VehicleColor {
    pub name: String,
    /// Mean colour of the winning pixels, `#RRGGBB`.
    pub hex: Option<String>,
    /// Fraction of vehicle pixels in the winning bin (heuristic) or class probability (model).
    pub share: f32,
    /// `hsv_heuristic` | `classifier`
    pub source: &'static str,
}

impl VehicleColor {
    pub fn unknown() -> Self {
        Self { name: "unknown".into(), hex: None, share: 0.0, source: "hsv_heuristic" }
    }
}

const BINS: [Option<&str>; 16] = [
    Some("white"),
    Some("silver"),
    Some("grey"),
    Some("black"),
    Some("red"),
    Some("blue"),
    Some("green"),
    Some("yellow"),
    None,
    Some("orange"),
    Some("brown"),
    Some("maroon"),
    Some("purple"),
    Some("pink"),
    None,
    Some("cyan"),
];

/// RGB -> OpenCV 8-bit HSV (H 0..179, S/V 0..255).
#[inline]
pub fn rgb_to_hsv(r: u8, g: u8, b: u8) -> (i32, i32, i32) {
    let (r, g, b) = (r as f32, g as f32, b as f32);
    let v = r.max(g).max(b);
    let mn = r.min(g).min(b);
    let d = v - mn;
    let s = if v > 0.0 { d / v * 255.0 } else { 0.0 };
    let mut h = if d == 0.0 {
        0.0
    } else if v == r {
        60.0 * (g - b) / d
    } else if v == g {
        120.0 + 60.0 * (b - r) / d
    } else {
        240.0 + 60.0 * (r - g) / d
    };
    if h < 0.0 {
        h += 360.0;
    }
    ((h / 2.0).round() as i32 % 180, s.round() as i32, v.round() as i32)
}

/// HSV -> bin index into `BINS` (same rules as Python `_color_name`).
#[inline]
pub fn hsv_bin(h: i32, s: i32, v: i32) -> usize {
    // White at 170+ (not 200): a white body at night or in fog rarely reaches 200 and was
    // reported grey; silver and black move with it.
    if s < 45 {
        return if v >= 170 {
            0
        } else if v <= 60 {
            3
        } else if s < 25 && v >= 125 {
            1
        } else {
            2
        };
    }
    if h < 8 || h >= 172 {
        return if v < 95 { 11 } else { 4 };
    }
    if h < 22 {
        return if v < 115 { 10 } else { 9 };
    }
    match h {
        22..=34 => 7,
        35..=84 => 6,
        85..=97 => 15,
        98..=134 => 5,
        135..=157 => 12,
        _ => 13, // 158..=171
    }
}

/// False for black-and-white pictures (infrared night mode): vehicle colours cannot be known
/// there, and infrared brightness says nothing about the paint. Looks at about 7,000 pixels.
pub fn has_colour(frame: &Frame<'_>) -> bool {
    let (w, h) = (frame.width as usize, frame.height as usize);
    let (sx, sy) = ((w / 96).max(1), (h / 72).max(1));
    let (mut n, mut coloured) = (0u32, 0u32);
    for y in (0..h).step_by(sy) {
        for x in (0..w).step_by(sx) {
            let p = &frame.data[(y * w + x) * 3..][..3];
            n += 1;
            coloured += u32::from(p[0].max(p[1]).max(p[2]) - p[0].min(p[1]).min(p[2]) > 20);
        }
    }
    coloured as f32 > 0.001 * n as f32
}

/// Dominant colour inside `vehicle` with `exclude` boxes (plates) masked out (+15 % margin).
pub fn dominant_color(frame: &Frame<'_>, vehicle: &BBox, exclude: &[BBox]) -> VehicleColor {
    let unknown = VehicleColor::unknown();
    let b = vehicle.clamp(frame.width as f32, frame.height as f32);
    let (x1, y1) = (b.x1.round() as i64, b.y1.round() as i64);
    let (x2, y2) = (b.x2.round() as i64, b.y2.round() as i64);
    if x2 - x1 < 8 || y2 - y1 < 8 {
        return unknown;
    }
    let (cw, ch) = ((x2 - x1) as u32, (y2 - y1) as u32);
    let (sw, sh) = (cw.min(160), ch.min(160));
    // INTER_AREA-like downscale of the vehicle crop.
    let Ok(src) = ImageRef::new(frame.width, frame.height, frame.data, PixelType::U8x3) else { return unknown };
    let mut dst = Image::new(sw, sh, PixelType::U8x3);
    let opts = ResizeOptions::new()
        .resize_alg(ResizeAlg::Convolution(FilterType::Box))
        .crop(x1 as f64, y1 as f64, cw as f64, ch as f64);
    if Resizer::new().resize(&src, &mut dst, &opts).is_err() {
        return unknown;
    }
    let px = dst.buffer();
    // Mask in small-image coordinates (nearest mapping of the excluded rectangles).
    let mut keep = vec![true; (sw * sh) as usize];
    for e in exclude {
        let (mx, my) = (0.15 * e.w(), 0.15 * e.h());
        let ex1 = ((e.x1 - mx) as i64 - x1).max(0) as f32 * sw as f32 / cw as f32;
        let ey1 = ((e.y1 - my) as i64 - y1).max(0) as f32 * sh as f32 / ch as f32;
        let ex2 = (((e.x2 + mx) as i64 - x1).min(cw as i64)) as f32 * sw as f32 / cw as f32;
        let ey2 = (((e.y2 + my) as i64 - y1).min(ch as i64)) as f32 * sh as f32 / ch as f32;
        if ex2 <= ex1 || ey2 <= ey1 {
            continue;
        }
        for y in (ey1.floor() as u32)..(ey2.ceil() as u32).min(sh) {
            for x in (ex1.floor() as u32)..(ex2.ceil() as u32).min(sw) {
                keep[(y * sw + x) as usize] = false;
            }
        }
    }
    // Only the body: drop the outer side bands (road, background) and the top band (roof
    // edge, sky); the bottom band is mostly road and shadow.
    let (bx1, bx2) = ((sw as f32 * 0.12) as u32, (sw as f32 * 0.88).ceil() as u32);
    let (by1, by2) = ((sh as f32 * 0.20) as u32, (sh as f32 * 0.92).ceil() as u32);
    if bx2 > bx1 + 4 && by2 > by1 + 4 {
        for y in 0..sh {
            for x in 0..sw {
                if x < bx1 || x >= bx2 || y < by1 || y >= by2 {
                    keep[(y * sw + x) as usize] = false;
                }
            }
        }
    }
    let kept = keep.iter().filter(|k| **k).count();
    if kept < 20 || (kept as f32) < 0.05 * keep.len() as f32 {
        return unknown;
    }
    let mut counts = [0u32; 16];
    let mut sums = [[0u64; 3]; 16];
    for (i, p) in px.chunks_exact(3).enumerate() {
        if !keep[i] {
            continue;
        }
        let (h, s, v) = rgb_to_hsv(p[0], p[1], p[2]);
        let c = hsv_bin(h, s, v);
        counts[c] += 1;
        sums[c][0] += p[0] as u64;
        sums[c][1] += p[1] as u64;
        sums[c][2] += p[2] as u64;
    }
    counts[8] = 0;
    counts[14] = 0;
    let (mut win, mut n) = counts.iter().enumerate().max_by_key(|(_, c)| **c).map(|(i, c)| (i, *c)).unwrap_or((0, 0));
    // Windows, tyres and shadow are dark on every car: "black" only when dark pixels are
    // most of the body, otherwise the best other colour.
    if win == 3 && (n as f32) < 0.65 * kept as f32 {
        if let Some((i, c)) = counts.iter().enumerate().filter(|(i, c)| *i != 3 && **c > 0).max_by_key(|(_, c)| **c) {
            win = i;
            n = *c;
        }
    }
    let Some(name) = BINS[win] else { return unknown };
    if n == 0 {
        return unknown;
    }
    let s = sums[win];
    let hex = format!("#{:02X}{:02X}{:02X}", s[0] / n as u64, s[1] / n as u64, s[2] / n as u64);
    VehicleColor { name: name.into(), hex: Some(hex), share: n as f32 / kept as f32, source: "hsv_heuristic" }
}

/// Below this the colour model is wrong more often than right (87 hand-labelled vehicles): "unknown".
const MIN_COLOUR_PROB: f32 = 0.4;

/// Optional learned colour classifier.
pub struct ColorClassifier {
    model: Model,
    names: Vec<String>,
    in_h: usize,
    in_w: usize,
}

impl ColorClassifier {
    pub fn load(path: impl AsRef<Path>, opts: &EngineOptions) -> Result<Self> {
        let model = Model::load(path.as_ref(), opts, OptLevel::All)?;
        let (in_h, in_w) = model.input_hw().unwrap_or((96, 96));
        let mut names = model.metadata.get("names").map(|s| parse_names(s)).unwrap_or_default();
        if names.is_empty() {
            names = COLORS.iter().map(|s| s.to_string()).collect();
        }
        Ok(Self { model, names, in_h, in_w })
    }

    pub fn classify(&self, frame: &Frame<'_>, vehicle: &BBox) -> Result<VehicleColor> {
        let t = stretch_tensor(frame, vehicle, self.in_h, self.in_w, ChannelOrder::Rgb)?;
        let (_, out) = self.model.run(t.view())?;
        let n = out.len().min(self.names.len());
        if n == 0 {
            return Ok(VehicleColor::unknown());
        }
        // Accept logits or probabilities.
        let mx = out[..n].iter().cloned().fold(f32::MIN, f32::max);
        let is_prob = out[..n].iter().all(|v| (0.0..=1.0).contains(v)) && (out[..n].iter().sum::<f32>() - 1.0).abs() < 0.05;
        let probs: Vec<f32> = if is_prob {
            out[..n].to_vec()
        } else {
            let e: Vec<f32> = out[..n].iter().map(|v| (v - mx).exp()).collect();
            let s: f32 = e.iter().sum();
            e.into_iter().map(|v| v / s).collect()
        };
        let (i, p) = probs.iter().enumerate().fold((0, 0.0f32), |a, (i, &p)| if p > a.1 { (i, p) } else { a });
        if p < MIN_COLOUR_PROB {
            return Ok(VehicleColor { source: "classifier", ..VehicleColor::unknown() });
        }
        Ok(VehicleColor { name: self.names[i].clone(), hex: None, share: p, source: "classifier" })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hsv_matches_opencv_samples() {
        // values checked against cv2.cvtColor(..., COLOR_RGB2HSV)
        assert_eq!(rgb_to_hsv(255, 0, 0), (0, 255, 255));
        assert_eq!(rgb_to_hsv(0, 255, 0), (60, 255, 255));
        assert_eq!(rgb_to_hsv(0, 0, 255), (120, 255, 255));
        assert_eq!(rgb_to_hsv(255, 255, 255), (0, 0, 255));
        assert_eq!(rgb_to_hsv(128, 64, 0), (15, 255, 128));
    }

    #[test]
    fn infrared_pictures_have_no_colour() {
        let grey: Vec<u8> = (0..200 * 100u32).flat_map(|i| [(i % 251) as u8; 3]).collect();
        assert!(!has_colour(&Frame::new(200, 100, &grey).unwrap()));
        let mut day = grey;
        for p in day.chunks_exact_mut(3).take(2000) {
            p.copy_from_slice(&[180, 40, 40]);
        }
        assert!(has_colour(&Frame::new(200, 100, &day).unwrap()));
    }

    #[test]
    fn solid_colours() {
        let mk = |c: [u8; 3]| {
            let data: Vec<u8> = std::iter::repeat_n(c, 64 * 48).flatten().collect();
            let f = Frame::new(64, 48, &data).unwrap();
            dominant_color(&f, &BBox::new(0.0, 0.0, 64.0, 48.0), &[]).name
        };
        assert_eq!(mk([250, 250, 250]), "white");
        assert_eq!(mk([10, 10, 10]), "black");
        assert_eq!(mk([200, 20, 20]), "red");
        assert_eq!(mk([20, 40, 200]), "blue");
        assert_eq!(mk([230, 200, 20]), "yellow");
        // a white car at night / in fog
        assert_eq!(mk([182, 186, 196]), "white");
    }

    #[test]
    fn white_car_with_dark_windows_and_road_around() {
        // 100 x 80 box: grey road at the sides and bottom, dark windscreen on top, white body
        let (w, h) = (100u32, 80u32);
        let mut data = Vec::with_capacity((w * h * 3) as usize);
        for y in 0..h {
            for x in 0..w {
                let c: [u8; 3] = if x < 10 || x >= 90 || y >= 74 {
                    [120, 120, 125]
                } else if y < 40 {
                    [25, 25, 30]
                } else {
                    [190, 192, 200]
                };
                data.extend_from_slice(&c);
            }
        }
        let f = Frame::new(w, h, &data).unwrap();
        assert_eq!(dominant_color(&f, &BBox::new(0.0, 0.0, w as f32, h as f32), &[]).name, "white");
    }
}
