//! Smoke test: load a model, run it N times, print output shape + latency.
//! cargo run -p anpr-core --example probe --release -- <model.onnx> [device] [runs]
use anpr_core::engine::{EngineOptions, Model, OptLevel};
use ndarray::Array4;

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let path = args.get(1).expect("model path");
    let device = args.get(2).cloned().unwrap_or_else(|| "auto".into());
    let runs: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(10);
    let lvl = match args.get(4).map(|s| s.as_str()) { Some("basic") => OptLevel::Basic, Some("ext") => OptLevel::Extended, _ => OptLevel::All };
    let opts = EngineOptions { device, ..Default::default() };
    let t0 = std::time::Instant::now();
    let m = Model::load(path, &opts, lvl)?;
    println!("loaded in {:?}: {:?} metadata keys {:?}", t0.elapsed(), m, m.metadata.keys().collect::<Vec<_>>());
    let shape: Vec<usize> = m.input_shape.iter().map(|&d| if d > 0 { d as usize } else { 640 }).collect();
    let x = Array4::<f32>::from_elem((shape[0], shape[1], shape[2], shape[3]), 0.5);
    let (s, _) = m.run(x.view())?;
    let t = std::time::Instant::now();
    for _ in 0..runs {
        m.run(x.view())?;
    }
    println!("output {:?}; mean latency {:.2} ms on {}", s, t.elapsed().as_secs_f64() * 1000.0 / runs as f64, m.provider);
    Ok(())
}
