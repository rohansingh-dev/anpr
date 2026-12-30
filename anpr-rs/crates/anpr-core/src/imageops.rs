//! Image utilities: decode/encode, SIMD resize (OpenCV-like bilinear), model tensors,
//! sharpness, and dependency-free annotation drawing.

use anyhow::{Context, Result, anyhow, bail};
use fast_image_resize::images::{Image, ImageRef};
use fast_image_resize::{FilterType, PixelType, ResizeAlg, ResizeOptions, Resizer};
use ndarray::Array4;

use crate::types::{BBox, Frame, RgbImage};

/// Largest accepted input dimension (guards against decompression bombs).
pub const MAX_DIM: u32 = 8192;

/// Decode JPEG/PNG/BMP/WebP bytes to RGB24, applying EXIF orientation (phone photos).
pub fn decode_image(bytes: &[u8]) -> Result<RgbImage> {
    use image::{DynamicImage, ImageDecoder, ImageReader};
    let mut reader = ImageReader::new(std::io::Cursor::new(bytes)).with_guessed_format().context("reading image")?;
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(MAX_DIM);
    limits.max_image_height = Some(MAX_DIM);
    limits.max_alloc = Some(512 * 1024 * 1024);
    reader.limits(limits);
    let mut decoder = reader.into_decoder().map_err(|e| anyhow!("unsupported or corrupt image: {e}"))?;
    let orientation = decoder.orientation().ok();
    let mut img = DynamicImage::from_decoder(decoder).map_err(|e| anyhow!("decode failed: {e}"))?;
    if let Some(o) = orientation {
        img.apply_orientation(o);
    }
    let rgb = img.into_rgb8();
    let (width, height) = rgb.dimensions();
    if width == 0 || height == 0 {
        bail!("empty image");
    }
    Ok(RgbImage { width, height, data: rgb.into_raw() })
}

/// Encode an RGB frame as baseline JPEG.
pub fn encode_jpeg(frame: &Frame<'_>, quality: u8) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(frame.data.len() / 8);
    // Three times as fast as the encoder of `image` at the same quality.
    if let (Ok(w), Ok(h)) = (u16::try_from(frame.width), u16::try_from(frame.height)) {
        let mut enc = jpeg_encoder::Encoder::new(&mut out, quality.clamp(30, 100));
        // Small pictures of plates (high quality) keep their full colour detail.
        enc.set_sampling_factor(if quality >= 90 { jpeg_encoder::SamplingFactor::R_4_4_4 } else { jpeg_encoder::SamplingFactor::R_4_2_0 });
        enc.encode(frame.data, w, h, jpeg_encoder::ColorType::Rgb).context("jpeg encode")?;
        return Ok(out);
    }
    let mut enc = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, quality.clamp(30, 100));
    enc.encode(frame.data, frame.width, frame.height, image::ExtendedColorType::Rgb8).context("jpeg encode")?;
    Ok(out)
}

/// Resize `region` of `frame` to exactly `out_w x out_h` RGB (OpenCV INTER_LINEAR-like).
pub fn resize_region(frame: &Frame<'_>, region: &BBox, out_w: u32, out_h: u32) -> Result<Vec<u8>> {
    resize_region_alg(frame, region, out_w, out_h, ResizeAlg::Interpolation(FilterType::Bilinear))
}

/// [`resize_region`] with an explicit resampling algorithm.
pub fn resize_region_alg(frame: &Frame<'_>, region: &BBox, out_w: u32, out_h: u32, alg: ResizeAlg) -> Result<Vec<u8>> {
    if out_w == 0 || out_h == 0 {
        bail!("zero output size");
    }
    let r = region.clamp(frame.width as f32, frame.height as f32);
    if r.w() < 1.0 || r.h() < 1.0 {
        bail!("empty region");
    }
    // The crop box must satisfy left + width <= image width in f64 (fast_image_resize checks
    // it). `r.w()` is rounded in f32, so x1 + w could land a hair past the right edge of a box
    // clamped to the frame (vehicle crops at the border). f32 endpoints converted to f64 and
    // subtracted are exact, so left + width == x2 <= width here.
    let (left, top) = (r.x1 as f64, r.y1 as f64);
    let (width, height) = (r.x2 as f64 - left, r.y2 as f64 - top);
    let src = ImageRef::new(frame.width, frame.height, frame.data, PixelType::U8x3).map_err(|e| anyhow!("src image: {e:?}"))?;
    let mut dst = Image::new(out_w, out_h, PixelType::U8x3);
    let opts = ResizeOptions::new().resize_alg(alg).crop(left, top, width, height);
    Resizer::new().resize(&src, &mut dst, &opts).map_err(|e| anyhow!("resize: {e:?}"))?;
    Ok(dst.into_vec())
}

/// Copy a crop (no resampling).
pub fn crop(frame: &Frame<'_>, b: &BBox) -> Option<RgbImage> {
    let r = b.clamp(frame.width as f32, frame.height as f32);
    let (x1, y1) = (r.x1.floor() as u32, r.y1.floor() as u32);
    let (x2, y2) = (r.x2.ceil() as u32, r.y2.ceil() as u32);
    if x2 <= x1 || y2 <= y1 {
        return None;
    }
    let (w, h) = (x2 - x1, y2 - y1);
    let mut data = Vec::with_capacity((w * h * 3) as usize);
    let stride = frame.width as usize * 3;
    for y in y1..y2 {
        let s = y as usize * stride + x1 as usize * 3;
        data.extend_from_slice(&frame.data[s..s + w as usize * 3]);
    }
    Some(RgbImage { width: w, height: h, data })
}

/// Letterbox geometry: model coords -> frame coords is `x / scale + offset_x`.
#[derive(Debug, Clone, Copy)]
pub struct Letterbox {
    pub scale: f32,
    pub offset_x: f32,
    pub offset_y: f32,
}

impl Letterbox {
    pub fn to_frame(&self, x: f32, y: f32) -> (f32, f32) {
        (x / self.scale + self.offset_x, y / self.scale + self.offset_y)
    }
}

/// YOLO input: keep aspect, place at top-left, pad with 114 (Ultralytics value),
/// NCHW f32 RGB in 0..1. `region` restricts the input to an ROI of the frame.
pub fn letterbox_tensor(frame: &Frame<'_>, region: &BBox, in_h: usize, in_w: usize) -> Result<(Array4<f32>, Letterbox)> {
    let r = region.clamp(frame.width as f32, frame.height as f32);
    if r.w() < 2.0 || r.h() < 2.0 {
        bail!("region too small");
    }
    let s = (in_w as f32 / r.w()).min(in_h as f32 / r.h());
    let nw = ((r.w() * s).round() as usize).clamp(1, in_w);
    let nh = ((r.h() * s).round() as usize).clamp(1, in_h);
    let small = resize_region(frame, &r, nw as u32, nh as u32)?;
    let mut t = Array4::<f32>::from_elem((1, 3, in_h, in_w), 114.0 / 255.0);
    {
        let plane = in_h * in_w;
        let buf = t.as_slice_mut().ok_or_else(|| anyhow!("tensor not contiguous"))?;
        for y in 0..nh {
            let row = &small[y * nw * 3..(y + 1) * nw * 3];
            let base = y * in_w;
            for x in 0..nw {
                let p = &row[x * 3..x * 3 + 3];
                buf[base + x] = p[0] as f32 / 255.0;
                buf[plane + base + x] = p[1] as f32 / 255.0;
                buf[2 * plane + base + x] = p[2] as f32 / 255.0;
            }
        }
    }
    // Real scale per axis after rounding (keeps boxes exact at the edges).
    let scale = ((nw as f32 / r.w()) + (nh as f32 / r.h())) * 0.5;
    Ok((t, Letterbox { scale, offset_x: r.x1, offset_y: r.y1 }))
}

/// Where one frame region went in a crop mosaic (see [`mosaic_tensor`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MosaicCell {
    /// The frame region packed into this cell (clamped to the frame).
    pub region: BBox,
    /// Content rectangle in model-input pixels (`w == 0` when the region was empty).
    pub x0: f32,
    pub y0: f32,
    pub w: f32,
    pub h: f32,
}

impl MosaicCell {
    /// Model-input point -> frame point.
    pub fn to_frame(&self, x: f32, y: f32) -> (f32, f32) {
        let sx = self.w / self.region.w().max(1e-6);
        let sy = self.h / self.region.h().max(1e-6);
        (self.region.x1 + (x - self.x0) / sx.max(1e-6), self.region.y1 + (y - self.y0) / sy.max(1e-6))
    }
    /// Content rectangle in model-input pixels.
    pub fn rect(&self) -> BBox {
        BBox::new(self.x0, self.y0, self.x0 + self.w, self.y0 + self.h)
    }
    pub fn contains(&self, x: f32, y: f32) -> bool {
        self.w > 0.0 && self.h > 0.0 && x >= self.x0 && x < self.x0 + self.w && y >= self.y0 && y < self.y0 + self.h
    }
}

/// Grid side for `n` regions: the smallest `g` with `g * g >= n`.
pub fn mosaic_grid(n: usize) -> usize {
    let mut g = 1;
    while g * g < n {
        g += 1;
    }
    g
}

/// Pack frame regions (vehicle crops) into ONE model input so a single inference searches
/// all of them: a `g x g` grid (`g` from [`mosaic_grid`]), grey 114 background, a
/// `gutter`-pixel gap between cells, each region resized with its aspect kept (at most
/// `max_upscale` times enlarged) and placed top-left in its cell. Returns the NCHW f32 RGB
/// 0..1 tensor and, per region in the same order, where it went.
pub fn mosaic_tensor(
    frame: &Frame<'_>,
    regions: &[BBox],
    in_h: usize,
    in_w: usize,
    gutter: usize,
    max_upscale: f32,
) -> Result<(Array4<f32>, Vec<MosaicCell>)> {
    if regions.is_empty() {
        bail!("no regions");
    }
    let g = mosaic_grid(regions.len());
    let (cw, ch) = (in_w / g, in_h / g);
    let gutter = if g > 1 { gutter } else { 0 };
    let (aw, ah) = (cw.saturating_sub(gutter).max(1), ch.saturating_sub(gutter).max(1));
    let mut t = Array4::<f32>::from_elem((1, 3, in_h, in_w), 114.0 / 255.0);
    let plane = in_h * in_w;
    let mut cells = Vec::with_capacity(regions.len());
    {
        let buf = t.as_slice_mut().ok_or_else(|| anyhow!("tensor not contiguous"))?;
        for (i, reg) in regions.iter().enumerate() {
            let r = reg.clamp(frame.width as f32, frame.height as f32);
            let (x0, y0) = ((i % g) * cw, (i / g) * ch);
            if r.w() < 2.0 || r.h() < 2.0 {
                cells.push(MosaicCell { region: r, x0: x0 as f32, y0: y0 as f32, w: 0.0, h: 0.0 });
                continue;
            }
            let s = (aw as f32 / r.w()).min(ah as f32 / r.h()).min(max_upscale.max(0.01));
            let nw = ((r.w() * s).round() as usize).clamp(1, aw);
            let nh = ((r.h() * s).round() as usize).clamp(1, ah);
            let small = match resize_region(frame, &r, nw as u32, nh as u32) {
                Ok(v) => v,
                Err(e) => {
                    // one bad crop must not cost the frame its other vehicles
                    tracing::warn!(region = ?r, "mosaic crop skipped: {e:#}");
                    cells.push(MosaicCell { region: r, x0: x0 as f32, y0: y0 as f32, w: 0.0, h: 0.0 });
                    continue;
                }
            };
            for y in 0..nh {
                let row = &small[y * nw * 3..(y + 1) * nw * 3];
                let base = (y0 + y) * in_w + x0;
                for x in 0..nw {
                    let p = &row[x * 3..x * 3 + 3];
                    buf[base + x] = p[0] as f32 / 255.0;
                    buf[plane + base + x] = p[1] as f32 / 255.0;
                    buf[2 * plane + base + x] = p[2] as f32 / 255.0;
                }
            }
            cells.push(MosaicCell { region: r, x0: x0 as f32, y0: y0 as f32, w: nw as f32, h: nh as f32 });
        }
    }
    Ok((t, cells))
}

/// Channel order of a model input.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChannelOrder {
    Rgb,
    Bgr,
}

fn write_chw(buf: &mut [f32], px: &[u8], w: usize, h: usize, full_w: usize, full_h: usize, order: ChannelOrder) {
    let plane = full_w * full_h;
    let (c0, c2) = match order {
        ChannelOrder::Rgb => (0usize, 2usize),
        ChannelOrder::Bgr => (2usize, 0usize),
    };
    for y in 0..h {
        for x in 0..w {
            let p = &px[(y * w + x) * 3..(y * w + x) * 3 + 3];
            let o = y * full_w + x;
            buf[c0 * plane + o] = p[0] as f32 / 255.0;
            buf[plane + o] = p[1] as f32 / 255.0;
            buf[c2 * plane + o] = p[2] as f32 / 255.0;
        }
    }
}

/// PaddleOCR-style text-line tensor: resize to height `h` keeping aspect (width <= `w`),
/// zero-pad on the right, NCHW f32 0..1. `order` = Bgr for Paddle-trained recognisers.
pub fn text_line_tensor(frame: &Frame<'_>, region: &BBox, h: usize, w: usize, order: ChannelOrder) -> Result<Array4<f32>> {
    let r = region.clamp(frame.width as f32, frame.height as f32);
    if r.w() < 2.0 || r.h() < 2.0 {
        bail!("crop too small");
    }
    let ratio = h as f32 / r.h();
    let nw = ((r.w() * ratio) as usize).clamp(1, w);
    let px = resize_region(frame, &r, nw as u32, h as u32)?;
    let mut t = Array4::<f32>::zeros((1, 3, h, w));
    let buf = t.as_slice_mut().ok_or_else(|| anyhow!("tensor not contiguous"))?;
    write_chw(buf, &px, nw, h, w, h, order);
    Ok(t)
}

/// Stretch `region` to exactly `h x w`, NCHW f32 0..1 (verifier / classifiers).
pub fn stretch_tensor(frame: &Frame<'_>, region: &BBox, h: usize, w: usize, order: ChannelOrder) -> Result<Array4<f32>> {
    let px = resize_region(frame, region, w as u32, h as u32)?;
    let mut t = Array4::<f32>::zeros((1, 3, h, w));
    let buf = t.as_slice_mut().ok_or_else(|| anyhow!("tensor not contiguous"))?;
    write_chw(buf, &px, w, h, w, h, order);
    Ok(t)
}

/// Stretched crop like [`stretch_tensor`], but area-averaged when shrinking (OpenCV
/// `INTER_AREA` when the crop is wider than the target, else bilinear): the PlateOCR-lite
/// training preprocessing.
pub fn stretch_tensor_area(frame: &Frame<'_>, region: &BBox, h: usize, w: usize, order: ChannelOrder) -> Result<Array4<f32>> {
    let r = region.clamp(frame.width as f32, frame.height as f32);
    let alg = if r.w() > w as f32 { ResizeAlg::Convolution(FilterType::Box) } else { ResizeAlg::Interpolation(FilterType::Bilinear) };
    let px = resize_region_alg(frame, region, w as u32, h as u32, alg)?;
    let mut t = Array4::<f32>::zeros((1, 3, h, w));
    let buf = t.as_slice_mut().ok_or_else(|| anyhow!("tensor not contiguous"))?;
    write_chw(buf, &px, w, h, w, h, order);
    Ok(t)
}

/// Variance of the Laplacian on a grey crop rescaled to height 48 (focus measure, ~0.1 ms).
pub fn sharpness(frame: &Frame<'_>, region: &BBox) -> f32 {
    let r = region.clamp(frame.width as f32, frame.height as f32);
    if r.w() < 4.0 || r.h() < 4.0 {
        return 0.0;
    }
    let th = 48usize;
    let tw = ((r.w() * th as f32 / r.h()) as usize).clamp(8, 256);
    let Ok(px) = resize_region(frame, &r, tw as u32, th as u32) else { return 0.0 };
    let g: Vec<f32> = px.chunks_exact(3).map(|p| 0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32).collect();
    let (mut s, mut s2, mut n) = (0.0f64, 0.0f64, 0usize);
    for y in 1..th - 1 {
        for x in 1..tw - 1 {
            let i = y * tw + x;
            let l = 4.0 * g[i] - g[i - 1] - g[i + 1] - g[i - tw] - g[i + tw];
            s += l as f64;
            s2 += (l * l) as f64;
            n += 1;
        }
    }
    if n == 0 {
        return 0.0;
    }
    let mean = s / n as f64;
    ((s2 / n as f64) - mean * mean).max(0.0) as f32
}

// ---------------------------------------------------------------------------------------
// Drawing (annotated evidence). Pure Rust, no font files: a 5x7 bitmap font scaled up.

const GLYPHS: &[(char, [u8; 7])] = &[
    ('A', [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11]),
    ('B', [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E]),
    ('C', [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E]),
    ('D', [0x1E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x1E]),
    ('E', [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F]),
    ('F', [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10]),
    ('G', [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F]),
    ('H', [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11]),
    ('I', [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E]),
    ('J', [0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0C]),
    ('K', [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11]),
    ('L', [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F]),
    ('M', [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11]),
    ('N', [0x11, 0x11, 0x19, 0x15, 0x13, 0x11, 0x11]),
    ('O', [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E]),
    ('P', [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10]),
    ('Q', [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D]),
    ('R', [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11]),
    ('S', [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E]),
    ('T', [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04]),
    ('U', [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E]),
    ('V', [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04]),
    ('W', [0x11, 0x11, 0x11, 0x15, 0x15, 0x15, 0x0A]),
    ('X', [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11]),
    ('Y', [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04]),
    ('Z', [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F]),
    ('0', [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E]),
    ('1', [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E]),
    ('2', [0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F]),
    ('3', [0x1F, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0E]),
    ('4', [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02]),
    ('5', [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E]),
    ('6', [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E]),
    ('7', [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08]),
    ('8', [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E]),
    ('9', [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C]),
    ('.', [0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C]),
    (':', [0x00, 0x0C, 0x0C, 0x00, 0x0C, 0x0C, 0x00]),
    ('-', [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00]),
    ('_', [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1F]),
    ('%', [0x18, 0x19, 0x02, 0x04, 0x08, 0x13, 0x03]),
    ('/', [0x00, 0x01, 0x02, 0x04, 0x08, 0x10, 0x00]),
    ('#', [0x0A, 0x0A, 0x1F, 0x0A, 0x1F, 0x0A, 0x0A]),
    ('(', [0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02]),
    (')', [0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08]),
    ('?', [0x0E, 0x11, 0x01, 0x02, 0x04, 0x00, 0x04]),
    (' ', [0x00; 7]),
];

fn glyph(c: char) -> [u8; 7] {
    let c = c.to_ascii_uppercase();
    GLYPHS.iter().find(|(g, _)| *g == c).map(|(_, b)| *b).unwrap_or(GLYPHS[GLYPHS.len() - 2].1)
}

#[inline]
fn put(img: &mut RgbImage, x: i64, y: i64, c: [u8; 3]) {
    if x >= 0 && y >= 0 && (x as u32) < img.width && (y as u32) < img.height {
        let i = (y as usize * img.width as usize + x as usize) * 3;
        img.data[i..i + 3].copy_from_slice(&c);
    }
}

/// Filled rectangle (clipped).
pub fn fill_rect(img: &mut RgbImage, x1: i64, y1: i64, x2: i64, y2: i64, c: [u8; 3]) {
    let (x1, x2) = (x1.max(0), x2.min(img.width as i64));
    let (y1, y2) = (y1.max(0), y2.min(img.height as i64));
    for y in y1..y2 {
        for x in x1..x2 {
            put(img, x, y, c);
        }
    }
}

/// True when a quarter or more of the picture is the flat grey (128 in Y, U and V) a video
/// decoder paints where data is missing (lost H.265 packets). Every pixel there is exactly the
/// same; a real grey road, also in infrared, has noise. Looks at about 7,000 places.
pub fn looks_damaged(frame: &Frame<'_>) -> bool {
    let (w, h) = (frame.width as usize, frame.height as usize);
    if w < 64 || h < 64 {
        return false;
    }
    let at = |x: usize, y: usize| <[u8; 3]>::try_from(&frame.data[(y * w + x) * 3..][..3]).unwrap_or_default();
    let (mut n, mut flat) = (0u32, 0u32);
    for y in (0..h - 9).step_by((h / 72).max(1)) {
        for x in (0..w - 9).step_by((w / 96).max(1)) {
            let p = at(x, y);
            n += 1;
            let grey = p[0].abs_diff(p[1]) <= 1 && p[1].abs_diff(p[2]) <= 1 && (126..=132).contains(&p[1]);
            flat += u32::from(grey && [(3, 0), (0, 3), (9, 0), (0, 9), (9, 9)].iter().all(|(dx, dy)| at(x + dx, y + dy) == p));
        }
    }
    flat as f32 >= 0.25 * n as f32
}

/// Rectangle outline with `t` px thickness.
pub fn draw_rect(img: &mut RgbImage, b: &BBox, c: [u8; 3], t: u32) {
    let (x1, y1, x2, y2) = (b.x1 as i64, b.y1 as i64, b.x2 as i64, b.y2 as i64);
    let t = t.max(1) as i64;
    fill_rect(img, x1, y1, x2, y1 + t, c);
    fill_rect(img, x1, y2 - t, x2, y2, c);
    fill_rect(img, x1, y1, x1 + t, y2, c);
    fill_rect(img, x2 - t, y1, x2, y2, c);
}

/// Text label on a filled background box anchored at (x, y) = top-left of the label.
/// Returns the label height in px.
pub fn draw_label(img: &mut RgbImage, x: i64, y: i64, text: &str, fg: [u8; 3], bg: [u8; 3], scale: u32) -> i64 {
    let s = scale.max(1) as i64;
    let n = text.chars().count() as i64;
    let (w, h) = (n * 6 * s + 2 * s, 9 * s);
    fill_rect(img, x, y, x + w, y + h, bg);
    for (k, ch) in text.chars().enumerate() {
        let g = glyph(ch);
        let ox = x + s + k as i64 * 6 * s;
        for (row, bits) in g.iter().enumerate() {
            for col in 0..5 {
                if bits & (0x10 >> col) != 0 {
                    fill_rect(img, ox + col * s, y + s + row as i64 * s, ox + (col + 1) * s, y + s + (row as i64 + 1) * s, fg);
                }
            }
        }
    }
    h
}

/// Box + label above it (or inside when at the top edge). Scales with frame width.
pub fn annotate(img: &mut RgbImage, b: &BBox, label: &str, color: [u8; 3]) {
    let t = (img.width / 640).max(2);
    let scale = (img.width / 600).clamp(2, 6);
    draw_rect(img, b, color, t);
    let lh = 9 * scale as i64;
    let y = if b.y1 as i64 - lh - 2 >= 0 { b.y1 as i64 - lh - 2 } else { b.y1 as i64 + t as i64 };
    draw_label(img, b.x1 as i64, y, label, [0, 0, 0], color, scale);
}

/// Box + label below it (above when there is no room), kept inside the picture's width.
pub fn annotate_below(img: &mut RgbImage, b: &BBox, label: &str, color: [u8; 3]) {
    let t = (img.width / 640).max(2);
    let scale = (img.width / 600).clamp(2, 6);
    draw_rect(img, b, color, t);
    let (lw, lh) = ((label.chars().count() as i64 * 6 + 2) * scale as i64, 9 * scale as i64);
    let below = b.y2 as i64 + 2;
    let y = if below + lh <= img.height as i64 { below } else { (b.y1 as i64 - lh - 2).max(0) };
    let x = (b.x1 as i64).min(img.width as i64 - lw).max(0);
    draw_label(img, x, y, label, [0, 0, 0], color, scale);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_video_data_is_recognised_but_a_grey_road_is_not() {
        let (w, h) = (320u32, 180u32);
        // a grey road with the noise every camera has
        let road: Vec<u8> = (0..w * h).flat_map(|i| [(128 + (i.wrapping_mul(2_654_435_761) >> 30)) as u8; 3]).collect();
        assert!(!looks_damaged(&Frame::new(w, h, &road).unwrap()));
        let mut half = road.clone();
        half[(w * h * 3 / 2) as usize..].fill(130);
        assert!(looks_damaged(&Frame::new(w, h, &half).unwrap()));
        let white = vec![255u8; (w * h * 3) as usize];
        assert!(!looks_damaged(&Frame::new(w, h, &white).unwrap()));
    }

    #[test]
    fn crops_touching_the_frame_edge_resize() {
        let (w, h) = (1920u32, 1080u32);
        let data = vec![128u8; (w * h * 3) as usize];
        let frame = Frame { width: w, height: h, data: &data };
        // fractional left/top + right/bottom exactly on the edge: f32 x2 - x1 rounds up
        for &(x1, y1) in &[(0.1f32, 0.3f32), (1234.567, 777.77), (1919.0, 1079.0), (3.3, 0.7)] {
            let b = BBox::new(x1, y1, w as f32, h as f32);
            assert!(resize_region(&frame, &b, 64, 32).is_ok(), "{b:?}");
        }
        let regions = [BBox::new(1500.3, 600.1, 2000.0, 1200.0), BBox::new(-5.0, -5.0, 100.7, 80.2), BBox::new(10.0, 10.0, 10.5, 10.5)];
        let (t, cells) = mosaic_tensor(&frame, &regions, 640, 640, 4, 3.0).expect("mosaic");
        assert_eq!(t.shape(), &[1, 3, 640, 640]);
        assert_eq!(cells.len(), 3);
        assert!(cells[0].w > 0.0 && cells[1].w > 0.0);
        assert_eq!(cells[2].w, 0.0); // sub-2-px region is left empty, not an error
        // content stays inside its 320 px cell (2x2 grid, 4 px gutter)
        assert!(cells[0].w <= 316.0 && cells[0].h <= 316.0);
        assert!(cells[1].x0 == 320.0 && cells[1].x0 + cells[1].w <= 640.0);
    }
}
