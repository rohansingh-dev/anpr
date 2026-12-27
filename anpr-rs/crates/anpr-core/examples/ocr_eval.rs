//! OCR a list of plate crops: `ocr_eval <list.tsv: path<TAB>label> <ocr.onnx> [charset|-] [device]`.
//! Prints one JSON line per crop (text, mean/min char prob, calibrated conf, ms).
use anpr_core::ocr::PlateReader;
use anpr_core::{EngineOptions, Frame, imageops};
use std::io::BufRead;
use std::path::PathBuf;

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 3 {
        anyhow::bail!("usage: ocr_eval <list.tsv> <ocr.onnx> [charset|-] [device]");
    }
    let cs = a.get(3).filter(|s| s.as_str() != "-").map(PathBuf::from);
    let opts = EngineOptions { device: a.get(4).cloned().unwrap_or_else(|| "cpu".into()), ..Default::default() };
    let r = PlateReader::load(&a[2], cs.as_deref(), &opts)?;
    let any = |_: &str| true;
    for line in std::io::BufReader::new(std::fs::File::open(&a[1])?).lines() {
        let line = line?;
        let mut it = line.split('\t');
        let (Some(path), label) = (it.next(), it.next().unwrap_or("")) else { continue };
        let Ok(bytes) = std::fs::read(path) else { continue };
        let Ok(img) = imageops::decode_image(&bytes) else { continue };
        let f = Frame::new(img.width, img.height, &img.data)?;
        let t = std::time::Instant::now();
        let o = r.read(&f, &f.full_box(), &any)?;
        let ms = t.elapsed().as_secs_f32() * 1000.0;
        println!("{}", serde_json::json!({"path": path, "label": label, "text": o.text, "mean": o.mean_char_prob, "min": o.min_char_prob, "conf": o.conf, "ms": ms}));
    }
    Ok(())
}
