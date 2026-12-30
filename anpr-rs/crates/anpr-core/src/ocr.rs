//! Plate OCR for PaddleOCR-exported recognisers (port of `anpr/ocr.py`).
//!
//! * NRTR head: output `[1, T, V]` probabilities, charset file with `blank, <unk>, <s>, </s>`
//!   + characters; greedy read until `</s>`.
//! * CTC head: output `[1, T, C]` (blank = 0), charset = dict lines (+ space).
//! * Slots head (PlateOCR-lite, `training/train_plate_ocr_lite.py`): output `[N, 14, 37]`
//!   probabilities, one character per slot, pad = 0, charset in the model metadata
//!   (`anpr_ocr_head=slots`). Input is the stretched RGB crop at the size the model file asks for
//!   (96x192 since 2026-12-23, 64x192 before); ~4 ms on one CPU core.
//!
//! Preprocessing matches training: BGR, height 48 keep-aspect, width <= 320, zero pad
//! right, 0..1. Confidence = mean char probability x certainty (top1-top2 margin for CTC);
//! format-invalid reads are capped below 0.5 so they can never count as confident.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow, bail};

use crate::engine::{EngineOptions, Model, OptLevel};
use crate::imageops::{ChannelOrder, stretch_tensor_area, text_line_tensor};
use crate::types::{BBox, Frame};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OcrHead {
    Nrtr,
    Ctc,
    Slots,
}

/// One OCR result for one crop.
#[derive(Debug, Clone, Default)]
pub struct OcrRead {
    /// Normalised text (A-Z0-9 only).
    pub text: String,
    /// Raw decoded string before normalisation.
    pub raw: String,
    /// Calibrated confidence 0..1 (< 0.5 when the text is not a valid Indian format).
    pub conf: f32,
    /// Uncapped mean character probability.
    pub mean_char_prob: f32,
    /// Weakest character probability.
    pub min_char_prob: f32,
    /// True when a two-row plate was read as two halves.
    pub split_rows: bool,
}

pub struct PlateReader {
    model: Model,
    head: OcrHead,
    tokens: Vec<String>,
    in_h: usize,
    in_w: usize,
}

impl std::fmt::Debug for PlateReader {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PlateReader").field("model", &self.model).field("head", &self.head).finish()
    }
}

fn read_lines(p: &Path) -> Result<Vec<String>> {
    let s = std::fs::read_to_string(p).with_context(|| format!("charset {}", p.display()))?;
    Ok(s.lines().map(|l| l.trim_end_matches(['\r', '\n']).to_string()).collect())
}

impl PlateReader {
    /// `charset`: NRTR token file (`*_charset.txt`) or CTC dict (`en_dict.txt`). When
    /// `None`, `<model stem>_charset.txt` next to the model is used.
    pub fn load(model_path: impl AsRef<Path>, charset: Option<&Path>, opts: &EngineOptions) -> Result<Self> {
        let model_path = model_path.as_ref();
        let cs_path: PathBuf = match charset {
            Some(p) => p.to_path_buf(),
            None => {
                let stem = model_path.file_stem().and_then(|s| s.to_str()).unwrap_or("ocr");
                model_path.with_file_name(format!("{stem}_charset.txt"))
            }
        };
        // Basic optimisation: the PP-OCR graphs gain nothing from level-3 rewrites and load slower.
        let model = Model::load(model_path, opts, OptLevel::Basic)?;
        if model.metadata.get("anpr_ocr_head").map(|v| v == "slots").unwrap_or(false) {
            let cs = model.metadata.get("charset").cloned().unwrap_or_else(|| "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ".into());
            let tokens: Vec<String> = cs.chars().map(|c| c.to_string()).collect();
            let (in_h, in_w) = model.input_hw().unwrap_or((64, 192));
            return Ok(Self { model, head: OcrHead::Slots, tokens, in_h, in_w });
        }
        let lines = read_lines(&cs_path)?;
        let head = if lines.iter().any(|l| l == "</s>") { OcrHead::Nrtr } else { OcrHead::Ctc };
        let tokens = match head {
            OcrHead::Nrtr | OcrHead::Slots => lines,
            OcrHead::Ctc => {
                let mut v: Vec<String> = lines.into_iter().filter(|l| !l.is_empty()).collect();
                if !v.iter().any(|t| t == " ") {
                    v.push(" ".into()); // use_space_char=True at train time
                }
                v
            }
        };
        if tokens.is_empty() {
            bail!("empty OCR charset {}", cs_path.display());
        }
        let (in_h, in_w) = model.input_hw().unwrap_or((48, 320));
        Ok(Self { model, head, tokens, in_h, in_w })
    }

    pub fn head(&self) -> OcrHead {
        self.head
    }
    pub fn provider(&self) -> &str {
        &self.model.provider
    }
    pub fn path(&self) -> &Path {
        &self.model.path
    }

    /// Read the plate inside `region` (already expanded by the caller).
    pub fn read(&self, frame: &Frame<'_>, region: &BBox, is_valid: &dyn Fn(&str) -> bool) -> Result<OcrRead> {
        match self.head {
            OcrHead::Nrtr => self.read_nrtr(frame, region, is_valid),
            OcrHead::Ctc => self.read_ctc(frame, region, is_valid),
            OcrHead::Slots => self.read_slots(frame, region, is_valid),
        }
    }

    /// One run of a "slots" model: (slots, vocab, probabilities).
    fn slots(&self, frame: &Frame<'_>, region: &BBox) -> Result<(usize, usize, Vec<f32>)> {
        let t = stretch_tensor_area(frame, region, self.in_h, self.in_w, ChannelOrder::Rgb)?;
        let (shape, p) = self.model.run(t.view())?;
        let (slots, vocab) = match shape.as_slice() {
            [1, s, v] | [s, v] => (*s as usize, *v as usize),
            _ => return Err(anyhow!("unexpected OCR output shape {shape:?}")),
        };
        if slots == 0 || p.len() < slots * vocab || vocab != self.tokens.len() + 1 {
            bail!("OCR output {shape:?} does not match the {}-character charset", self.tokens.len());
        }
        Ok((slots, vocab, p))
    }

    fn read_slots(&self, frame: &Frame<'_>, region: &BBox, is_valid: &dyn Fn(&str) -> bool) -> Result<OcrRead> {
        let (slots, vocab, mut p) = self.slots(frame, region)?;
        if argmax(&p[..vocab]).0 != 0 {
            // Three slightly different cut-outs, averaged: a letter that changes with a pixel
            // more or less (R/P, D/C on small plates) loses confidence or is outvoted.
            let (dx, dy) = (0.03 * region.w(), 0.04 * region.h());
            let views = [
                BBox::new(region.x1 + dx, region.y1 + dy, region.x2 + dx, region.y2 + dy),
                BBox::new(region.x1 - dx, region.y1 - dy, region.x2 - dx, region.y2 - dy),
            ];
            for v in &views {
                let (_, _, q) = self.slots(frame, &v.clamp(frame.width as f32, frame.height as f32))?;
                p.iter_mut().zip(&q).for_each(|(a, b)| *a += b);
            }
            p.iter_mut().for_each(|a| *a /= (1 + views.len()) as f32);
        }
        delhi_letter(&mut p, vocab, &self.tokens);
        let (mut raw, mut cs, mut ms) = (String::new(), Vec::new(), Vec::new());
        for k in 0..slots {
            let row = &p[k * vocab..(k + 1) * vocab];
            let (id, p1) = argmax(row);
            if id == 0 {
                break; // pad: end of plate
            }
            let p2 = row.iter().enumerate().filter(|(i, _)| *i != id).map(|(_, v)| *v).fold(0.0f32, f32::max);
            raw.push_str(&self.tokens[id - 1]);
            cs.push(p1);
            ms.push(p1 - p2);
        }
        Ok(finish(raw, &cs, &ms, is_valid, false))
    }

    fn infer(&self, frame: &Frame<'_>, region: &BBox) -> Result<(usize, usize, Vec<f32>)> {
        let t = text_line_tensor(frame, region, self.in_h, self.in_w, ChannelOrder::Bgr)?;
        let (shape, data) = self.model.run(t.view())?;
        let (steps, vocab) = match shape.as_slice() {
            [1, t, v] | [t, v] => (*t as usize, *v as usize),
            _ => return Err(anyhow!("unexpected OCR output shape {shape:?}")),
        };
        if data.len() < steps * vocab {
            bail!("short OCR output");
        }
        Ok((steps, vocab, data))
    }

    fn read_nrtr(&self, frame: &Frame<'_>, region: &BBox, is_valid: &dyn Fn(&str) -> bool) -> Result<OcrRead> {
        let (steps, vocab, p) = self.infer(frame, region)?;
        let mut raw = String::new();
        let mut cs = Vec::new();
        for t in 0..steps {
            let row = &p[t * vocab..(t + 1) * vocab];
            let (id, prob) = argmax(row);
            let Some(tok) = self.tokens.get(id) else { continue };
            match tok.as_str() {
                "</s>" => break,
                "blank" | "<unk>" | "<s>" | "" => continue,
                _ => {}
            }
            raw.push_str(tok);
            cs.push(prob);
        }
        let raw = raw.trim().to_uppercase();
        Ok(finish(raw, &cs, &[], is_valid, false))
    }

    fn ctc_greedy(&self, steps: usize, vocab: usize, data: &[f32]) -> (String, Vec<f32>, Vec<f32>, Vec<f32>) {
        // Probabilities (export ends with softmax) or logits -> per-row probabilities.
        let (mx, mn) = data[..steps * vocab].iter().fold((f32::MIN, f32::MAX), |(a, b), &v| (a.max(v), b.min(v)));
        let mut probs = data[..steps * vocab].to_vec();
        for t in 0..steps {
            let row = &mut probs[t * vocab..(t + 1) * vocab];
            if mx > 1.0 || mn < 0.0 {
                let m = row.iter().cloned().fold(f32::MIN, f32::max);
                let mut s = 0.0;
                for v in row.iter_mut() {
                    *v = (*v - m).exp();
                    s += *v;
                }
                row.iter_mut().for_each(|v| *v /= s.max(1e-12));
            } else {
                let s: f32 = row.iter().sum();
                row.iter_mut().for_each(|v| *v /= s.max(1e-12));
            }
        }
        let (mut out, mut cs, mut ms) = (String::new(), Vec::new(), Vec::new());
        let mut prev = usize::MAX;
        for t in 0..steps {
            let row = &probs[t * vocab..(t + 1) * vocab];
            let (id, p1) = argmax(row);
            let p2 = row.iter().enumerate().filter(|(i, _)| *i != id).map(|(_, v)| *v).fold(0.0f32, f32::max);
            if id != prev && id != 0 && id <= self.tokens.len() {
                out.push_str(&self.tokens[id - 1]);
                cs.push(p1);
                ms.push(p1 - p2);
            }
            prev = id;
        }
        (out, cs, ms, probs)
    }

    fn read_ctc(&self, frame: &Frame<'_>, region: &BBox, is_valid: &dyn Fn(&str) -> bool) -> Result<OcrRead> {
        let (steps, vocab, data) = self.infer(frame, region)?;
        let (text, cs, ms, probs) = self.ctc_greedy(steps, vocab, &data);
        let mut best = finish(text, &cs, &ms, is_valid, false);
        if !is_valid(&best.text) {
            // Level 2: prefix beam search over the same probabilities (free), format-aware.
            let chars: Vec<char> = self.tokens.iter().map(|t| t.chars().next().unwrap_or(' ')).collect();
            if let Some((bt, bc)) = beam_read(&probs, steps, vocab, &chars, is_valid, 12) {
                let bn = normalise_ascii(&bt);
                if is_valid(&bn) || bc > best.conf {
                    let valid = is_valid(&bn);
                    best = OcrRead {
                        text: bn,
                        raw: bt,
                        conf: if valid { bc } else { bc.min(0.49) },
                        mean_char_prob: bc,
                        min_char_prob: bc,
                        split_rows: false,
                    };
                }
            }
        }
        // Level 3: two-row plates read top/bottom (a width-ordered CTC interleaves rows).
        let (w, h) = (region.w(), region.h());
        if !is_valid(&best.text) && w / h.max(1.0) < 2.4 && h >= 30.0 {
            let mid = region.y1 + h / 2.0;
            let ov = (h / 10.0).max(4.0);
            let top = BBox::new(region.x1, region.y1, region.x2, mid + ov);
            let bot = BBox::new(region.x1, mid - ov, region.x2, region.y2);
            let (s1, v1, d1) = self.infer(frame, &top)?;
            let (s2, v2, d2) = self.infer(frame, &bot)?;
            let (t1, c1, m1, _) = self.ctc_greedy(s1, v1, &d1);
            let (mut t2, c2, m2, _) = self.ctc_greedy(s2, v2, &d2);
            if !t1.is_empty() && !t2.is_empty() && t1.chars().last() == t2.chars().next() {
                t2 = t2.chars().skip(1).collect();
            }
            let combo = format!("{t1}{t2}");
            let cn = normalise_ascii(&combo);
            if is_valid(&cn) || (!cn.is_empty() && best.text.is_empty()) {
                let cs: Vec<f32> = c1.into_iter().chain(c2).collect();
                let ms: Vec<f32> = m1.into_iter().chain(m2).collect();
                best = finish(combo, &cs, &ms, is_valid, true);
            }
        }
        Ok(best)
    }
}

/// Delhi's districts end at 18: after `DL2` to `DL9` comes the category letter, never a digit.
/// `DL95CK0289` is `DL9SCK0289`, so the fourth place is read among the letters only.
fn delhi_letter(p: &mut [f32], vocab: usize, tokens: &[String]) {
    if p.len() < 4 * vocab {
        return;
    }
    let at = |k: usize| match argmax(&p[k * vocab..(k + 1) * vocab]).0 {
        0 => "",
        id => tokens[id - 1].as_str(),
    };
    let digit = |t: &str| t.bytes().all(|c| c.is_ascii_digit()) && !t.is_empty();
    if at(0) != "D" || at(1) != "L" || !digit(at(2)) || matches!(at(2), "0" | "1") || !digit(at(3)) {
        return;
    }
    let row = &mut p[3 * vocab..4 * vocab];
    row[0] = 0.0;
    for (v, t) in row[1..].iter_mut().zip(tokens) {
        if digit(t) {
            *v = 0.0;
        }
    }
    let sum: f32 = row.iter().sum();
    if sum > 0.0 {
        row.iter_mut().for_each(|v| *v /= sum);
    }
}

fn argmax(row: &[f32]) -> (usize, f32) {
    row.iter().enumerate().fold((0, f32::MIN), |(bi, bv), (i, &v)| if v > bv { (i, v) } else { (bi, bv) })
}

fn normalise_ascii(s: &str) -> String {
    s.chars().filter(|c| c.is_ascii_alphanumeric()).map(|c| c.to_ascii_uppercase()).collect()
}

/// `calibrated_conf` from the Python service: mean top-1 prob x (0.5 + 0.5 x margin);
/// invalid-format text is capped at 0.49.
fn finish(raw: String, cs: &[f32], ms: &[f32], is_valid: &dyn Fn(&str) -> bool, split: bool) -> OcrRead {
    let text = normalise_ascii(&raw);
    if cs.is_empty() {
        return OcrRead { text, raw, ..Default::default() };
    }
    let base = cs.iter().sum::<f32>() / cs.len() as f32;
    let cert = if ms.is_empty() { 1.0 } else { ms.iter().sum::<f32>() / ms.len() as f32 };
    let mut conf = base * (0.5 + 0.5 * cert.clamp(0.0, 1.0));
    if !is_valid(&text) {
        conf = conf.min(0.49);
    }
    OcrRead {
        text,
        raw,
        conf,
        mean_char_prob: base,
        min_char_prob: cs.iter().cloned().fold(f32::MAX, f32::min),
        split_rows: split,
    }
}

/// CTC prefix beam search (Hannun et al.) over per-step probabilities; returns the best
/// format-valid beam, else the best beam, with a per-char geometric-mean confidence.
pub fn beam_read(
    probs: &[f32],
    steps: usize,
    vocab: usize,
    chars: &[char],
    is_valid: &dyn Fn(&str) -> bool,
    width: usize,
) -> Option<(String, f32)> {
    const NEG: f64 = -1e30;
    fn lse(a: f64, b: f64) -> f64 {
        if a <= NEG {
            return b;
        }
        if b <= NEG {
            return a;
        }
        let m = a.max(b);
        m + (-(a - b).abs()).exp().ln_1p()
    }
    let mut beams: HashMap<String, (f64, f64)> = HashMap::from([(String::new(), (0.0, NEG))]);
    for t in 0..steps {
        let row = &probs[t * vocab..(t + 1) * vocab];
        let mut next: HashMap<String, (f64, f64)> = HashMap::new();
        for (prefix, &(pb, pnb)) in &beams {
            for c in 0..vocab.min(chars.len() + 1) {
                let p = (row[c] as f64 + 1e-12).ln();
                if c == 0 {
                    let e = next.entry(prefix.clone()).or_insert((NEG, NEG));
                    e.0 = lse(e.0, lse(pb, pnb) + p);
                    continue;
                }
                let ch = chars[c - 1];
                let last = prefix.chars().last();
                let mut np = prefix.clone();
                np.push(ch);
                if last == Some(ch) {
                    // repeat without blank collapses into the same prefix
                    let e = next.entry(prefix.clone()).or_insert((NEG, NEG));
                    e.1 = lse(e.1, pnb + p);
                    let e2 = next.entry(np).or_insert((NEG, NEG));
                    e2.1 = lse(e2.1, pb + p);
                } else {
                    let e = next.entry(np).or_insert((NEG, NEG));
                    e.1 = lse(e.1, lse(pb, pnb) + p);
                }
            }
        }
        let mut v: Vec<(String, (f64, f64))> = next.into_iter().collect();
        v.sort_by(|a, b| lse(b.1.0, b.1.1).partial_cmp(&lse(a.1.0, a.1.1)).unwrap_or(std::cmp::Ordering::Equal));
        v.truncate(width);
        beams = v.into_iter().collect();
    }
    let mut ranked: Vec<(String, f64)> = beams.into_iter().map(|(k, (a, b))| (k, lse(a, b))).collect();
    ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    let conf = |t: &str, lp: f64| ((lp / t.chars().count().max(1) as f64).exp().min(1.0)) as f32;
    for (t, lp) in &ranked {
        if !t.is_empty() && is_valid(&normalise_ascii(t)) {
            return Some((t.clone(), conf(t, *lp)));
        }
    }
    ranked.into_iter().find(|(t, _)| !t.is_empty()).map(|(t, lp)| {
        let c = conf(&t, lp);
        (t, c)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_delhi_plate_has_a_letter_after_a_one_digit_district() {
        let tokens: Vec<String> = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ".chars().map(|c| c.to_string()).collect();
        let vocab = tokens.len() + 1;
        let id = |c: char| tokens.iter().position(|t| t.starts_with(c)).expect("known") + 1;
        // every place certain, but the fourth is 60 % `5`, 30 % `S`, 10 % `B`
        let read = |text: &str| {
            let mut p = vec![0.0f32; 14 * vocab];
            for (k, c) in text.chars().enumerate() {
                p[k * vocab + id(c)] = 1.0;
            }
            for (c, v) in [(text.chars().nth(3).expect("4"), 0.6), ('S', 0.3), ('B', 0.1)] {
                p[3 * vocab + id(c)] = v;
            }
            delhi_letter(&mut p, vocab, &tokens);
            let (k, v) = argmax(&p[3 * vocab..4 * vocab]);
            (tokens[k - 1].clone(), v)
        };
        let (c, v) = read("DL95CK0289");
        assert_eq!(c, "S");
        assert!((v - 0.75).abs() < 1e-5, "{v}");
        assert_eq!(read("DL15CK0289").0, "5", "district 15 exists");
        assert_eq!(read("HR55CK0289").0, "5", "other states have such districts");
    }

    #[test]
    fn beam_prefers_valid() {
        // 3 steps, vocab = blank + 'A' + 'B'
        let chars = ['A', 'B'];
        let probs = [0.1, 0.5, 0.4, 0.9, 0.05, 0.05, 0.1, 0.4, 0.5];
        let valid = |s: &str| s == "AB";
        let (t, _) = beam_read(&probs, 3, 3, &chars, &valid, 8).unwrap();
        assert_eq!(t, "AB");
    }

    #[test]
    fn finish_caps_invalid() {
        let r = finish("xx".into(), &[0.99, 0.99], &[], &|_| false, false);
        assert!(r.conf <= 0.49);
        let r = finish("KA01AB1234".into(), &[0.9, 0.9], &[], &|_| true, false);
        assert!((r.conf - 0.9).abs() < 1e-6);
    }
}
