//! Core value types shared by every stage.

use serde::{Deserialize, Serialize};

/// Axis-aligned box in pixel coordinates of the ORIGINAL frame.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct BBox {
    pub x1: f32,
    pub y1: f32,
    pub x2: f32,
    pub y2: f32,
}

impl BBox {
    pub const fn new(x1: f32, y1: f32, x2: f32, y2: f32) -> Self {
        Self { x1, y1, x2, y2 }
    }
    pub fn w(&self) -> f32 {
        (self.x2 - self.x1).max(0.0)
    }
    pub fn h(&self) -> f32 {
        (self.y2 - self.y1).max(0.0)
    }
    pub fn area(&self) -> f32 {
        self.w() * self.h()
    }
    pub fn center(&self) -> (f32, f32) {
        ((self.x1 + self.x2) * 0.5, (self.y1 + self.y2) * 0.5)
    }
    pub fn intersection(&self, o: &BBox) -> f32 {
        let iw = (self.x2.min(o.x2) - self.x1.max(o.x1)).max(0.0);
        let ih = (self.y2.min(o.y2) - self.y1.max(o.y1)).max(0.0);
        iw * ih
    }
    pub fn iou(&self, o: &BBox) -> f32 {
        let inter = self.intersection(o);
        let u = self.area() + o.area() - inter;
        if u > 0.0 { inter / u } else { 0.0 }
    }
    /// Fraction of `self` that lies inside `o`.
    pub fn inside_frac(&self, o: &BBox) -> f32 {
        let a = self.area();
        if a > 0.0 { self.intersection(o) / a } else { 0.0 }
    }
    /// Centre of `self` inside `o` grown by `margin_frac` of `o`'s size.
    pub fn center_inside(&self, o: &BBox, margin_frac: f32) -> bool {
        let (cx, cy) = self.center();
        let (mx, my) = (margin_frac * o.w(), margin_frac * o.h());
        cx >= o.x1 - mx && cx <= o.x2 + mx && cy >= o.y1 - my && cy <= o.y2 + my
    }
    pub fn clamp(&self, w: f32, h: f32) -> BBox {
        BBox {
            x1: self.x1.clamp(0.0, w),
            y1: self.y1.clamp(0.0, h),
            x2: self.x2.clamp(0.0, w),
            y2: self.y2.clamp(0.0, h),
        }
    }
    /// Grow by a fraction of the box size on each side, clamped to the frame.
    pub fn expand(&self, mx_frac: f32, my_frac: f32, w: f32, h: f32) -> BBox {
        let (mx, my) = (mx_frac * self.w(), my_frac * self.h());
        BBox { x1: self.x1 - mx, y1: self.y1 - my, x2: self.x2 + mx, y2: self.y2 + my }.clamp(w, h)
    }
    pub fn as_array(&self) -> [f32; 4] {
        [self.x1, self.y1, self.x2, self.y2]
    }
    /// Normalised `[x1,y1,x2,y2]` (0..1) -> pixel box.
    pub fn from_norm(r: [f32; 4], w: u32, h: u32) -> BBox {
        let (w, h) = (w as f32, h as f32);
        BBox {
            x1: r[0].clamp(0.0, 1.0) * w,
            y1: r[1].clamp(0.0, 1.0) * h,
            x2: r[2].clamp(0.0, 1.0) * w,
            y2: r[3].clamp(0.0, 1.0) * h,
        }
    }
    pub fn is_valid(&self) -> bool {
        self.x1.is_finite() && self.y1.is_finite() && self.x2.is_finite() && self.y2.is_finite() && self.w() >= 1.0 && self.h() >= 1.0
    }
}

/// One detector output.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Detection {
    pub bbox: BBox,
    pub conf: f32,
    pub class_id: usize,
    /// Class name from the model metadata (`plate`, `car`, `auto_rickshaw`, COCO names, ...).
    pub label: String,
}

/// Borrowed, tightly packed RGB24 frame.
#[derive(Debug, Clone, Copy)]
pub struct Frame<'a> {
    pub width: u32,
    pub height: u32,
    pub data: &'a [u8],
}

impl<'a> Frame<'a> {
    /// Wrap an RGB24 buffer; fails when the length does not match `w*h*3`.
    pub fn new(width: u32, height: u32, data: &'a [u8]) -> anyhow::Result<Self> {
        let need = width as usize * height as usize * 3;
        if width == 0 || height == 0 || data.len() != need {
            anyhow::bail!("frame buffer is {} bytes, expected {need} for {width}x{height} RGB", data.len());
        }
        Ok(Self { width, height, data })
    }
    pub fn full_box(&self) -> BBox {
        BBox::new(0.0, 0.0, self.width as f32, self.height as f32)
    }
    #[inline]
    pub fn px(&self, x: u32, y: u32) -> [u8; 3] {
        let i = (y as usize * self.width as usize + x as usize) * 3;
        [self.data[i], self.data[i + 1], self.data[i + 2]]
    }
}

/// Owned RGB24 image.
#[derive(Debug, Clone)]
pub struct RgbImage {
    pub width: u32,
    pub height: u32,
    pub data: Vec<u8>,
}

impl RgbImage {
    pub fn view(&self) -> Frame<'_> {
        Frame { width: self.width, height: self.height, data: &self.data }
    }
}

/// Vehicle classes of the unified Indian detector (index 0 of the model is `plate`).
pub const VEHICLE_TYPES: &[&str] = &["car", "motorcycle", "auto_rickshaw", "tempo", "truck", "bus", "bicycle", "other"];

/// Map any detector / COCO label to the public vehicle type vocabulary.
pub fn canonical_vehicle_type(label: &str) -> Option<&'static str> {
    let l = label.trim().to_ascii_lowercase();
    Some(match l.as_str() {
        "car" | "hatchback" | "sedan" | "suv" | "muv" | "van" | "jeep" => "car",
        "motorcycle" | "motorbike" | "two-wheeler" | "two_wheeler" | "scooter" | "bike" => "motorcycle",
        "auto_rickshaw" | "auto" | "autorickshaw" | "three-wheeler" | "three_wheeler" | "e_rickshaw" => "auto_rickshaw",
        "tempo" | "lcv" | "pickup" | "mini_truck" => "tempo",
        "truck" | "lorry" => "truck",
        "bus" | "mini-bus" | "minibus" | "tempo-traveller" => "bus",
        "bicycle" | "cycle" => "bicycle",
        // tractors, construction machines, carts, cycle rickshaws, quads, trams and trains
        "other" | "others" | "tractor" | "tractor_with_trailer" | "combine_harvester" | "excavator" | "jcb" | "bulldozer" | "road_roller" | "forklift" | "cycle_rickshaw" | "handcart"
        | "animal_cart" | "atv" | "tram" | "train" => "other",
        _ => return None,
    })
}
