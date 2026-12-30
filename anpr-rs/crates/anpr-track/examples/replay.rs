//! Runs recorded detections through the tracker and prints what became of every vehicle:
//! `cargo run --release -p anpr-track --example replay -- detections.json [settings.json] > out.json`
//!
//! Input: `{"w":..,"h":..,"frames":[{"ts":ms,"v":[[x1,y1,x2,y2,conf,"type"],..],"p":[[x1,y1,x2,y2,conf,quality,vehicle|null,"text"|null,read_conf],..]},..]}`
use anpr_track::{BBox, PlateDet, PlateRead, Tracker, TrackerConfig, VehicleDet};
use serde_json::{Value, json};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let read = |p: &str| -> Value { serde_json::from_str(&std::fs::read_to_string(p).expect("file")).expect("json") };
    let d = read(&a[1]);
    let cfg: TrackerConfig = a.get(2).map_or_else(TrackerConfig::default, |p| serde_json::from_value(read(p)).expect("settings"));
    let (w, h) = (d["w"].as_u64().unwrap() as u32, d["h"].as_u64().unwrap() as u32);
    let f = |v: &Value| v.as_f64().unwrap_or(0.0) as f32;
    let bx = |v: &Value| BBox { x1: f(&v[0]), y1: f(&v[1]), x2: f(&v[2]), y2: f(&v[3]) };
    let mut t = Tracker::new(cfg);
    let (mut frames, mut events, mut last) = (Vec::new(), Vec::new(), 0);
    let ev = |e: anpr_track::VehicleEvent| json!({"id": e.track_id, "first": e.first_seen_ms, "last": e.last_seen_ms, "class": e.vehicle_class, "plate": e.plate.map(|p| p.text), "hits": e.hits, "merged": e.merged_tracks, "whole": e.whole_vehicle, "best_ts": e.best_ts_ms, "box": e.vehicle_bbox.map(|b| [b.x1, b.y1, b.x2, b.y2]), "plate_in_photo": e.plate_bbox.is_some()});
    for fr in d["frames"].as_array().unwrap() {
        let ts = fr["ts"].as_i64().unwrap();
        let v: Vec<VehicleDet> = fr["v"].as_array().unwrap().iter().map(|v| VehicleDet { bbox: bx(v), conf: f(&v[4]), class_name: v[5].as_str().unwrap().into(), class_conf: f(&v[4]), color: None }).collect();
        let rows = fr["p"].as_array().unwrap();
        let p: Vec<PlateDet> = rows.iter().map(|p| PlateDet { bbox: bx(p), conf: f(&p[4]), quality: f(&p[5]), vehicle: p[6].as_u64().map(|i| i as usize) }).collect();
        let assoc = t.update(ts, w, h, &v, &p);
        let reads: Vec<(usize, PlateRead)> = t.plan_ocr(&assoc, &p).into_iter().filter_map(|i| Some((i, PlateRead { text: rows[i][7].as_str()?.into(), conf: f(&rows[i][8]), valid: true }))).collect();
        t.add_reads(ts, &assoc, &reads);
        frames.push(json!(assoc.vehicle_tracks));
        events.extend(t.take_events(ts).into_iter().map(ev));
        last = ts;
    }
    events.extend(t.flush(last + 1).into_iter().map(ev));
    println!("{}", json!({"frames": frames, "events": events, "stats": format!("{:?}", t.stats())}));
}
