//! Whole-image analysis from the command line (parity / smoke test).
//! cargo run -p anpr-core --example scene -- <image> <detector.onnx> [ocr.onnx|-] [verifier.onnx|-] [coco.onnx|-] [device] [out.jpg]
use anpr_core::{Analyzer, AnalyzerConfig, EngineOptions, Frame, GateConfig, SceneOptions, draw_scene, imageops};
use std::path::PathBuf;

fn opt(a: Option<&String>) -> Option<PathBuf> {
    a.filter(|s| s.as_str() != "-").map(PathBuf::from)
}

fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt().with_env_filter(std::env::var("RUST_LOG").unwrap_or_else(|_| "warn".into())).init();
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 3 {
        anyhow::bail!("usage: scene <image> <detector.onnx> [ocr|-] [verifier|-] [coco|-] [device] [out.jpg]");
    }
    let cfg = AnalyzerConfig {
        engine: EngineOptions { device: a.get(6).cloned().unwrap_or_else(|| "cpu".into()), ..Default::default() },
        detector: PathBuf::from(&a[2]),
        ocr: opt(a.get(3)),
        verifier: opt(a.get(4)),
        type_detector: opt(a.get(5)),
        ..Default::default()
    };
    let t = std::time::Instant::now();
    let an = Analyzer::load(cfg)?;
    eprintln!("loaded in {:.0} ms: {}", t.elapsed().as_secs_f32() * 1000.0, serde_json::to_string(&an.info())?);
    let bytes = std::fs::read(&a[1])?;
    let img = imageops::decode_image(&bytes)?;
    let frame = Frame::new(img.width, img.height, &img.data)?;
    let gate = GateConfig::default();
    let opts = SceneOptions { source: a[1].clone(), ..Default::default() };
    let _ = an.scene(&frame, &opts, &gate)?; // warm-up
    let scene = an.scene(&frame, &opts, &gate)?;
    println!("{}", serde_json::to_string_pretty(&scene)?);
    if let Some(out) = a.get(7) {
        let vis = draw_scene(&frame, &scene);
        std::fs::write(out, imageops::encode_jpeg(&vis.view(), 88)?)?;
    }
    Ok(())
}
