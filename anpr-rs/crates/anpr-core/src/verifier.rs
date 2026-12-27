//! Plate verifier: tiny CNN (two of ~0.36 M params averaged in one file, ~1 ms/crop on CPU) that scores
//! "is this detected box really a number plate?" BEFORE OCR runs. It exists because an
//! OCR model shown a road/foliage/vest crop still emits a plausible plate string (its
//! language prior), and that string passes the format regex.
//!
//! Model contract (training/train_plate_verifier.py): input `[N,3,48,144]` float RGB
//! 0..1, crop = plate box expanded 12 % in x / 18 % in y, stretched; output `[N,1]`
//! probability. The operating threshold comes from the sibling `.json` unless overridden.

use std::path::Path;

use anyhow::{Result, anyhow};
use ndarray::Array4;

use crate::engine::{EngineOptions, Model, OptLevel};
use crate::imageops::resize_region;
use crate::types::{BBox, Frame};

pub struct PlateVerifier {
    model: Model,
    in_h: usize,
    in_w: usize,
    threshold: f32,
}

impl std::fmt::Debug for PlateVerifier {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PlateVerifier").field("model", &self.model).field("threshold", &self.threshold).finish()
    }
}

/// Expansion used at training time.
pub fn verifier_crop(b: &BBox, fw: f32, fh: f32) -> BBox {
    b.expand(0.12, 0.18, fw, fh)
}

impl PlateVerifier {
    /// `threshold`: explicit operating point; `None` reads `<model>.json` `threshold`
    /// (falls back to 0.5).
    pub fn load(path: impl AsRef<Path>, opts: &EngineOptions, threshold: Option<f32>) -> Result<Self> {
        let path = path.as_ref();
        let model = Model::load(path, opts, OptLevel::All)?;
        let (in_h, in_w) = model.input_hw().unwrap_or((48, 144));
        let threshold = match threshold {
            Some(t) => t,
            None => std::fs::read_to_string(path.with_extension("json"))
                .ok()
                .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
                .and_then(|v| v.get("threshold").and_then(|t| t.as_f64()))
                .map(|t| t as f32)
                .unwrap_or(0.5),
        };
        Ok(Self { model, in_h, in_w, threshold })
    }

    pub fn threshold(&self) -> f32 {
        self.threshold
    }
    pub fn provider(&self) -> &str {
        &self.model.provider
    }

    /// Probability per plate box (same order). Runs one batched inference when the model
    /// has a dynamic batch axis, else one run per crop.
    pub fn score(&self, frame: &Frame<'_>, plates: &[BBox]) -> Result<Vec<f32>> {
        if plates.is_empty() {
            return Ok(Vec::new());
        }
        let dynamic = self.model.input_shape.first().map(|d| *d < 0).unwrap_or(false);
        let (fw, fh) = (frame.width as f32, frame.height as f32);
        let chunk = if dynamic { 16 } else { 1 };
        let mut out = Vec::with_capacity(plates.len());
        for group in plates.chunks(chunk) {
            let mut t = Array4::<f32>::zeros((group.len(), 3, self.in_h, self.in_w));
            let plane = self.in_h * self.in_w;
            let buf = t.as_slice_mut().ok_or_else(|| anyhow!("tensor not contiguous"))?;
            for (i, b) in group.iter().enumerate() {
                let r = verifier_crop(b, fw, fh);
                let base = i * 3 * plane;
                match resize_region(frame, &r, self.in_w as u32, self.in_h as u32) {
                    Ok(px) => {
                        for (k, p) in px.chunks_exact(3).enumerate() {
                            buf[base + k] = p[0] as f32 / 255.0;
                            buf[base + plane + k] = p[1] as f32 / 255.0;
                            buf[base + 2 * plane + k] = p[2] as f32 / 255.0;
                        }
                    }
                    Err(_) => {} // degenerate box: zeros -> low score
                }
            }
            let (_, probs) = self.model.run(t.view())?;
            if probs.len() < group.len() {
                return Err(anyhow!("verifier returned {} scores for {} crops", probs.len(), group.len()));
            }
            out.extend_from_slice(&probs[..group.len()]);
        }
        Ok(out)
    }
}
