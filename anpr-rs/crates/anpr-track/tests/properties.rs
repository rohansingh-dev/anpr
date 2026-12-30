//! Randomised property tests (deterministic seeds): arbitrary and hostile input never
//! panics, the association always matches the input, no track ever emits twice, and in
//! simulated traffic every plate is reported at most once.

use std::collections::{HashMap, HashSet};

use anpr_track::{
    BBox, NO_TRACK, PlateDet, PlateRead, Tracker, TrackerConfig, VehicleDet, VehicleEvent,
};

/// SplitMix64.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn below(&mut self, n: u64) -> u64 {
        if n == 0 { 0 } else { self.next() % n }
    }
    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
    fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.unit()
    }
    fn chance(&mut self, p: f32) -> bool {
        self.unit() < p
    }
    fn pick<'a, T>(&mut self, items: &'a [T]) -> &'a T {
        &items[self.below(items.len() as u64) as usize]
    }
}

/// Mostly ordinary values, sometimes anything an upstream bug could produce.
fn wild(rng: &mut Rng, lo: f32, hi: f32) -> f32 {
    match rng.below(20) {
        0 => f32::NAN,
        1 => f32::INFINITY,
        2 => f32::NEG_INFINITY,
        3 => -rng.range(0.0, 1.0e9),
        4 => rng.range(1.0e6, 1.0e30),
        5 => 0.0,
        _ => rng.range(lo, hi),
    }
}

fn random_box(rng: &mut Rng, w: f32, h: f32) -> BBox {
    if rng.chance(0.1) {
        return BBox::new(wild(rng, -50.0, w + 50.0), wild(rng, -50.0, h + 50.0), wild(rng, -50.0, w + 50.0), wild(rng, -50.0, h + 50.0));
    }
    let bw = rng.range(4.0, 400.0);
    let bh = rng.range(4.0, 300.0);
    let x = rng.range(-20.0, w);
    let y = rng.range(-20.0, h);
    if rng.chance(0.05) { BBox::new(x + bw, y + bh, x, y) } else { BBox::new(x, y, x + bw, y + bh) }
}

const CLASSES: &[&str] = &["car", "motorcycle", "auto_rickshaw", "tempo", "truck", "bus", "bicycle", "tractor", "unknown", "", "  CAR ", "ünïcødé🚗", "a-very-long-class-name-that-goes-on-and-on-and-on-forever"];
const TEXTS: &[&str] = &["KA05MN1234", "KA05MN1284", "ka 05 mn 1234", "MH12AB5678", "21BH2345AA", "DL3CAB1234", "", "   ", "---", "ÄÖÜ", "😀😀", "0O0O0O0O", "X", "KA05MN12345678901234567890123456789012345678901234567890"];

fn check_event(ev: &VehicleEvent) {
    assert_ne!(ev.track_id, NO_TRACK);
    assert!(ev.first_seen_ms <= ev.last_seen_ms, "{ev:?}");
    assert!(ev.vehicle_class_conf.is_finite() && (0.0..=1.0).contains(&ev.vehicle_class_conf), "{ev:?}");
    assert!(!ev.vehicle_class.is_empty());
    if let Some(p) = &ev.plate {
        assert!(!p.text.is_empty() && p.text.bytes().all(|b| b.is_ascii_uppercase() || b.is_ascii_digit()), "{p:?}");
        assert!(p.score.is_finite() && (0.0..=1.0).contains(&p.score), "{p:?}");
        assert!(p.support <= p.total && p.total >= 1, "{p:?}");
    }
    if let Some((_, conf)) = &ev.color {
        assert!(conf.is_finite() && (0.0..=1.0).contains(conf));
    }
    for (text, conf) in &ev.plate_reads {
        assert!(!text.is_empty() && conf.is_finite() && (0.0..=1.0).contains(conf));
    }
    for b in [ev.vehicle_bbox, ev.plate_bbox].into_iter().flatten() {
        assert!(b.is_finite() && b.x1 <= b.x2 && b.y1 <= b.y2, "{b:?}");
    }
}

fn random_config(rng: &mut Rng) -> TrackerConfig {
    match rng.below(4) {
        0 => TrackerConfig::default(),
        1 => TrackerConfig {
            min_hits: 1,
            max_ocr_per_track: 8,
            max_track_age_ms: 3_000,
            dedupe_window_ms: 0,
            min_missed_frames: 0,
            ..TrackerConfig::default()
        },
        _ => TrackerConfig {
            iou_match: wild(rng, 0.0, 1.0),
            low_conf: wild(rng, 0.0, 1.0),
            high_conf: wild(rng, 0.0, 1.0),
            max_missed_ms: rng.below(5_000) as i64 - 1_000,
            min_hits: rng.below(4) as u32,
            max_ocr_per_track: rng.below(10) as u32,
            min_plate_quality: wild(rng, 0.0, 1.0),
            confident_score: wild(rng, 0.0, 1.0),
            dedupe_window_ms: rng.below(60_000) as i64 - 5_000,
            max_track_age_ms: rng.below(20_000) as i64 - 1_000,
            emit_without_plate: rng.chance(0.5),
            min_vehicle_area_frac: wild(rng, 0.0, 0.2),
            min_missed_frames: rng.below(4) as u32,
            single_read_conf: wild(rng, 0.5, 1.0),
            reread_interval_ms: rng.below(3_000) as i64 - 500,
            verify_interval_ms: rng.below(5_000) as i64 - 500,
            single_hit_conf: wild(rng, 0.0, 1.0),
            no_plate_conf: if rng.chance(0.5) { 0.0 } else { rng.range(0.0, 1.0) },
        },
    }
}

#[test]
fn hostile_input_never_panics_and_no_track_emits_twice() {
    for seed in 0..48u64 {
        let mut rng = Rng(seed);
        let mut tracker = Tracker::new(random_config(&mut rng));
        let mut emitted: HashSet<u64> = HashSet::new();
        // Largest track id handed out so far (ids only grow).
        let mut max_id = 0u64;
        let mut ts: i64 = if rng.chance(0.2) { i64::MAX - 10_000 } else { 1_700_000_000_000 };
        for _ in 0..250 {
            ts = match rng.below(25) {
                0 => ts.saturating_sub(rng.below(10_000_000) as i64),
                1 => ts.saturating_add(rng.below(10_000_000) as i64),
                2 => i64::MIN,
                3 => i64::MAX,
                _ => ts.saturating_add(rng.below(2_000) as i64),
            };
            let (fw, fh) = *rng.pick(&[(1280u32, 720u32), (1280, 720), (1920, 1080), (0, 0), (1, 1), (u32::MAX, u32::MAX)]);
            let (wf, hf) = (if fw == 0 { 1280.0 } else { fw.min(4000) as f32 }, if fh == 0 { 720.0 } else { fh.min(4000) as f32 });
            let nv = if rng.chance(0.03) { 300 } else { rng.below(8) as usize };
            let np = if rng.chance(0.03) { 300 } else { rng.below(8) as usize };
            let vehicles: Vec<VehicleDet> = (0..nv)
                .map(|_| VehicleDet {
                    bbox: random_box(&mut rng, wf, hf),
                    conf: wild(&mut rng, 0.0, 1.0),
                    class_name: (*rng.pick(CLASSES)).to_owned(),
                    class_conf: wild(&mut rng, 0.0, 1.0),
                    color: rng.chance(0.3).then(|| ((*rng.pick(&["white", "red", ""])).to_owned(), wild(&mut rng, 0.0, 1.0))),
                })
                .collect();
            let plates: Vec<PlateDet> = (0..np)
                .map(|_| PlateDet {
                    bbox: random_box(&mut rng, wf, hf),
                    conf: wild(&mut rng, 0.0, 1.0),
                    quality: wild(&mut rng, 0.0, 1.0),
                    vehicle: rng.chance(0.6).then(|| rng.below(nv as u64 + 3) as usize),
                })
                .collect();
            let assoc = tracker.update(ts, fw, fh, &vehicles, &plates);
            assert_eq!(assoc.vehicle_tracks.len(), vehicles.len());
            assert_eq!(assoc.plate_tracks.len(), plates.len());
            let live: HashSet<u64> = assoc.vehicle_tracks.iter().chain(&assoc.plate_tracks).copied().collect();
            max_id = max_id.max(live.iter().copied().max().unwrap_or(0));
            assert!(assoc.evidence_improved.iter().all(|id| live.contains(id)), "{assoc:?}");
            assert!(assoc.merged.iter().all(|(gone, keep)| gone != keep && live.contains(keep)));
            assert!(tracker.active_tracks() <= 1024);

            let plan = tracker.plan_ocr(&assoc, &plates);
            let unique: HashSet<usize> = plan.iter().copied().collect();
            assert_eq!(unique.len(), plan.len());
            assert!(plan.iter().all(|&k| k < plates.len() && assoc.plate_tracks[k] != NO_TRACK));
            let tracks: HashSet<u64> = plan.iter().map(|&k| assoc.plate_tracks[k]).collect();
            assert_eq!(tracks.len(), plan.len(), "one OCR per track and frame");

            let mut reads: Vec<(usize, PlateRead)> = Vec::new();
            for &k in &plan {
                if rng.chance(0.8) {
                    let text = (*rng.pick(TEXTS)).to_owned();
                    reads.push((k, PlateRead { text, conf: wild(&mut rng, 0.0, 1.0), valid: rng.chance(0.7) }));
                }
            }
            if rng.chance(0.1) {
                // Unplanned and out-of-range indices.
                let k = rng.below(plates.len() as u64 + 5) as usize;
                reads.push((k, PlateRead { text: (*rng.pick(TEXTS)).to_owned(), conf: 0.9, valid: true }));
            }
            let improved = tracker.add_reads(ts, &assoc, &reads);
            // This frame's tracks, or tracks split off by a conflicting read (new ids).
            assert!(improved.iter().all(|id| live.contains(id) || *id > max_id), "{improved:?} {live:?}");
            max_id = max_id.max(improved.iter().copied().max().unwrap_or(0));
            let poll = if rng.chance(0.1) { ts.saturating_add(rng.below(100_000) as i64) } else { ts };
            for ev in tracker.take_events(poll) {
                check_event(&ev);
                assert!(emitted.insert(ev.track_id), "track {} emitted twice (seed {seed})", ev.track_id);
            }
            if rng.chance(0.01) {
                for ev in tracker.flush(ts) {
                    check_event(&ev);
                    assert!(emitted.insert(ev.track_id), "track {} emitted twice (seed {seed})", ev.track_id);
                }
                assert_eq!(tracker.active_tracks(), 0);
            }
        }
        for ev in tracker.flush(ts) {
            check_event(&ev);
            assert!(emitted.insert(ev.track_id), "track {} emitted twice (seed {seed})", ev.track_id);
        }
        assert_eq!(tracker.active_tracks(), 0);
        let stats = tracker.stats();
        assert_eq!(stats.events_emitted as usize, emitted.len() + stats.events_dropped as usize);
    }
}

/// Synthetic vehicle crossing the frame.
struct SimVehicle {
    plate: String,
    class: &'static str,
    enter_ms: i64,
    x: f32,
    y: f32,
    vx: f32, // px per ms
    vy: f32,
    w: f32,
    h: f32,
    growth: f32, // relative size change per ms
}

impl SimVehicle {
    fn box_at(&self, t: i64) -> Option<BBox> {
        let dt = (t - self.enter_ms) as f32;
        if dt < 0.0 {
            return None;
        }
        let s = (1.0 + self.growth * dt).clamp(0.3, 3.0);
        let (cx, cy) = (self.x + self.vx * dt, self.y + self.vy * dt);
        let b = BBox::from_center(cx, cy, self.w * s, self.h * s);
        let visible = b.x2 > 0.0 && b.x1 < 1280.0 && b.y2 > 0.0 && b.y1 < 720.0;
        visible.then_some(b)
    }
}

fn plate_text(rng: &mut Rng, i: usize) -> String {
    let states = ["KA", "MH", "DL", "TN", "UP", "GJ", "RJ", "HR"];
    let letters = b"ABCDEFGHJKLMNPRSTUVWXYZ";
    let l1 = letters[rng.below(letters.len() as u64) as usize] as char;
    let l2 = letters[rng.below(letters.len() as u64) as usize] as char;
    format!("{}{:02}{l1}{l2}{:04}", states[i % states.len()], 1 + rng.below(98), 1000 + (i * 37 + rng.below(9) as usize) % 9000)
}

#[test]
fn simulated_traffic_reports_each_plate_at_most_once() {
    let mut total_vehicles = 0usize;
    let mut total_reported = 0usize;
    for seed in 0..24u64 {
        let mut rng = Rng(10_000 + seed);
        let mut vehicles: Vec<SimVehicle> = Vec::new();
        let duration = 90_000i64;
        let mut enter = 0i64;
        let mut i = 0usize;
        while enter < duration - 15_000 {
            let lane = rng.below(3);
            let speed = rng.range(0.08, 0.35);
            let (x, vx, vy, growth) = match rng.below(3) {
                0 => (-100.0, speed, rng.range(-0.01, 0.01), 0.0),
                1 => (1380.0, -speed, rng.range(-0.01, 0.01), 0.0),
                _ => (rng.range(300.0, 900.0), rng.range(-0.02, 0.02), speed * 0.4, 0.0002),
            };
            vehicles.push(SimVehicle {
                plate: plate_text(&mut rng, i),
                class: *rng.pick(&["car", "truck", "bus", "motorcycle", "auto_rickshaw"]),
                enter_ms: enter,
                x,
                y: if growth > 0.0 { 150.0 } else { 200.0 + 170.0 * lane as f32 },
                vx,
                vy,
                w: rng.range(140.0, 260.0),
                h: rng.range(100.0, 170.0),
                growth,
            });
            enter += 1_500 + rng.below(6_000) as i64;
            i += 1;
        }
        let mut tracker = Tracker::new(TrackerConfig::default());
        let mut events: Vec<VehicleEvent> = Vec::new();
        let mut readable: HashMap<String, usize> = HashMap::new();
        let mut t = 0i64;
        while t < duration {
            // Motion gating: analysed frames 100-2000 ms apart.
            t += 100 + rng.below(1_900) as i64;
            let mut dets = Vec::new();
            let mut plates = Vec::new();
            let mut truth = Vec::new();
            for v in &vehicles {
                let Some(b) = v.box_at(t) else { continue };
                let vi = (!rng.chance(0.1)).then(|| {
                    dets.push(VehicleDet {
                        bbox: b,
                        conf: rng.range(0.4, 0.95),
                        class_name: v.class.to_owned(),
                        class_conf: rng.range(0.5, 0.95),
                        color: None,
                    });
                    dets.len() - 1
                });
                if rng.chance(0.75) {
                    let (cx, _) = b.center();
                    let pw = b.w() * 0.3;
                    let pb = BBox::new(cx - pw / 2.0, b.y2 - b.h() * 0.25, cx + pw / 2.0, b.y2 - b.h() * 0.1);
                    let quality = rng.range(0.1, 0.9);
                    plates.push(PlateDet { bbox: pb, conf: rng.range(0.4, 0.95), quality, vehicle: vi });
                    truth.push(v.plate.clone());
                    if quality >= 0.15 {
                        *readable.entry(v.plate.clone()).or_default() += 1;
                    }
                }
            }
            let assoc = tracker.update(t, 1280, 720, &dets, &plates);
            let reads: Vec<(usize, PlateRead)> = tracker
                .plan_ocr(&assoc, &plates)
                .into_iter()
                .map(|k| (k, PlateRead { text: truth[k].clone(), conf: rng.range(0.6, 0.99), valid: true }))
                .collect();
            tracker.add_reads(t, &assoc, &reads);
            events.extend(tracker.take_events(t));
        }
        events.extend(tracker.flush(t + 10_000));
        let mut ids = HashSet::new();
        let mut texts: HashMap<String, usize> = HashMap::new();
        for ev in &events {
            check_event(ev);
            assert!(ids.insert(ev.track_id), "seed {seed}: track {} emitted twice", ev.track_id);
            if let Some(p) = &ev.plate {
                // an event that takes the place of an earlier, uncertain one is no second report
                match ev.same_as {
                    Some(of) => assert!(events.iter().any(|e| e.track_id == of && e.plate.as_ref().is_some_and(|q| q.text == p.text)), "seed {seed}"),
                    None => *texts.entry(p.text.clone()).or_default() += 1,
                }
            }
        }
        for (text, n) in &texts {
            assert_eq!(*n, 1, "seed {seed}: plate {text} reported {n} times: {events:#?}");
            assert!(vehicles.iter().any(|v| &v.plate == text), "seed {seed}: invented plate {text}");
        }
        let well_seen: Vec<&String> = readable.iter().filter(|(_, n)| **n >= 3).map(|(p, _)| p).collect();
        total_vehicles += well_seen.len();
        total_reported += well_seen.iter().filter(|p| texts.contains_key(**p)).count();
    }
    // Recall over vehicles whose plate was readable in at least three frames.
    assert!(total_vehicles > 100, "{total_vehicles}");
    let recall = total_reported as f32 / total_vehicles as f32;
    assert!(recall >= 0.97, "recall {recall} ({total_reported}/{total_vehicles})");
}
