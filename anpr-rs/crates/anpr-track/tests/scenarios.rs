//! End-to-end scenarios through the public API, driven the way the server drives the
//! tracker: `update` -> `plan_ocr` -> OCR -> `add_reads` -> `take_events` per frame.

use std::collections::HashMap;

use anpr_track::{
    BBox, Direction, EmitReason, FrameAssoc, NO_TRACK, PlateDet, PlateRead, SkipReason, TrackSplit, Tracker, TrackerConfig,
    VehicleDet, VehicleEvent,
};

const W: u32 = 1280;
const H: u32 = 720;
const FPS6: i64 = 166;

/// The bookkeeping of a caller that, like the server's camera worker, logs every OCR read
/// under the track id `FrameAssoc` gave the plate, and confirms a plate at emission from
/// that log alone: two accepted reads agreeing with the voted text, or one accepted read
/// of confidence `>= 0.97`.
#[derive(Default)]
struct ReadLog {
    reads: HashMap<u64, Vec<(String, f32, bool)>>,
}

impl ReadLog {
    fn record(&mut self, assoc: &FrameAssoc, reads: &[(usize, PlateRead)]) {
        for (k, r) in reads {
            if let Some(&id) = assoc.plate_tracks.get(*k) {
                self.reads.entry(id).or_default().push((anpr_plate::normalise(&r.text), r.conf, r.valid));
            }
        }
    }

    /// Takes the event's log (as the worker does) and tells whether it confirms the plate.
    fn confirms(&mut self, ev: &VehicleEvent) -> bool {
        let log = self.reads.remove(&ev.track_id).unwrap_or_default();
        let Some(plate) = &ev.plate else { return false };
        let agreeing: Vec<f32> = log
            .iter()
            .filter(|(t, _, ok)| *ok && (t == &plate.text || anpr_plate::ocr_distance(t, &plate.text) <= 0.3))
            .map(|(_, conf, _)| *conf)
            .collect();
        agreeing.len() >= 2 || agreeing.iter().any(|&c| c >= 0.97)
    }
}

fn car_box(x: f32, y: f32) -> BBox {
    BBox::new(x, y, x + 200.0, y + 120.0)
}

/// Plate box in the lower middle of a vehicle box.
fn plate_in(v: &BBox) -> BBox {
    let (cx, _) = v.center();
    BBox::new(cx - 35.0, v.y2 - 30.0, cx + 35.0, v.y2 - 8.0)
}

fn vehicle(b: BBox, class: &str) -> VehicleDet {
    VehicleDet { bbox: b, conf: 0.9, class_name: class.into(), class_conf: 0.85, color: None }
}

/// A plate seen in a frame and what OCR returns for it.
#[derive(Clone)]
struct PlateSpec {
    bbox: BBox,
    quality: f32,
    text: String,
    conf: f32,
    /// Link the plate to the object's vehicle detection (when it has one).
    link: bool,
}

fn plate(bbox: BBox, quality: f32, text: &str, conf: f32) -> PlateSpec {
    PlateSpec { bbox, quality, text: text.to_owned(), conf, link: true }
}

/// One object in a synthetic frame.
#[derive(Clone, Default)]
struct Obj {
    vehicle: Option<VehicleDet>,
    plate: Option<PlateSpec>,
}

fn obj(vehicle: Option<VehicleDet>, plate: Option<PlateSpec>) -> Obj {
    Obj { vehicle, plate }
}

/// Drives a tracker like the camera worker does and records everything. Every early
/// (confident) event is checked against a [`ReadLog`]: the caller must be able to confirm
/// it from the reads it logged under the event's track id.
struct Sim {
    tracker: Tracker,
    events: Vec<VehicleEvent>,
    ocr_calls: usize,
    log: ReadLog,
}

impl Sim {
    fn new(cfg: TrackerConfig) -> Self {
        Self { tracker: Tracker::new(cfg), events: Vec::new(), ocr_calls: 0, log: ReadLog::default() }
    }

    /// One analysed frame; returns the association and the plate indices that were read.
    fn frame(&mut self, ts: i64, objs: &[Obj]) -> (FrameAssoc, Vec<usize>) {
        let mut vehicles = Vec::new();
        let mut plates = Vec::new();
        let mut ocr = Vec::new();
        for o in objs {
            let vi = o.vehicle.as_ref().map(|v| {
                vehicles.push(v.clone());
                vehicles.len() - 1
            });
            if let Some(p) = &o.plate {
                plates.push(PlateDet {
                    bbox: p.bbox,
                    conf: 0.8,
                    quality: p.quality,
                    vehicle: if p.link { vi } else { None },
                });
                ocr.push((p.text.clone(), p.conf));
            }
        }
        let assoc = self.tracker.update(ts, W, H, &vehicles, &plates);
        assert_eq!(assoc.vehicle_tracks.len(), vehicles.len());
        assert_eq!(assoc.plate_tracks.len(), plates.len());
        let plan = self.tracker.plan_ocr(&assoc, &plates);
        let reads: Vec<(usize, PlateRead)> = plan
            .iter()
            .map(|&k| {
                let (text, conf) = &ocr[k];
                (k, PlateRead { text: text.clone(), conf: *conf, valid: anpr_plate::is_valid(text) })
            })
            .collect();
        self.ocr_calls += reads.len();
        self.log.record(&assoc, &reads);
        self.tracker.add_reads(ts, &assoc, &reads);
        let events = self.tracker.take_events(ts);
        self.collect(events);
        (assoc, plan)
    }

    /// No frame analysed; the worker only polls for events.
    fn idle(&mut self, ts: i64) {
        let events = self.tracker.take_events(ts);
        self.collect(events);
    }

    fn finish(&mut self, ts: i64) {
        let events = self.tracker.flush(ts);
        self.collect(events);
    }

    fn collect(&mut self, events: Vec<VehicleEvent>) {
        for ev in events {
            let confirmed = self.log.confirms(&ev);
            if ev.reason == EmitReason::Confident {
                assert!(confirmed, "early event the caller cannot confirm from its read log: {ev:#?}");
            }
            assert_eq!(ev.plate_reads.len(), ev.plate_reads_accepted.len());
            self.events.push(ev);
        }
    }

    fn plate_texts(&self) -> Vec<Option<String>> {
        self.events.iter().map(|e| e.plate.as_ref().map(|p| p.text.clone())).collect()
    }
}

/// Analysed empty frames every `step` ms in `[from, to)`.
fn empty_frames(sim: &mut Sim, from: i64, to: i64, step: i64) {
    let mut t = from;
    while t < to {
        sim.frame(t, &[]);
        t += step;
    }
}

fn assert_unique_track_ids(events: &[VehicleEvent]) {
    let mut ids: Vec<u64> = events.iter().map(|e| e.track_id).collect();
    ids.sort_unstable();
    let before = ids.len();
    ids.dedup();
    assert_eq!(before, ids.len(), "a track emitted twice: {events:#?}");
}

// ---- SPEC scenarios ----------------------------------------------------------------------

#[test]
fn single_vehicle_crossing() {
    let mut sim = Sim::new(TrackerConfig::default());
    let mut ids = Vec::new();
    let mut last_ts = 0;
    for i in 0..21 {
        let ts = i * FPS6;
        let v = car_box(40.0 + 50.0 * i as f32, 400.0);
        // Low OCR confidence: never confident, so the event comes at the end of the track.
        let p = plate(plate_in(&v), 0.30 + 0.02 * i as f32, "KA05MN1234", 0.5);
        let (assoc, _) = sim.frame(ts, &[obj(Some(vehicle(v, "car")), Some(p))]);
        assert_eq!(assoc.vehicle_tracks[0], assoc.plate_tracks[0], "plate joins its vehicle's track");
        ids.push(assoc.vehicle_tracks[0]);
        last_ts = ts;
    }
    assert!(ids.iter().all(|&id| id == ids[0] && id != NO_TRACK), "{ids:?}");
    assert!(sim.events.is_empty(), "nothing before the vehicle leaves");
    empty_frames(&mut sim, last_ts + FPS6, last_ts + 2_500, FPS6);
    assert_eq!(sim.events.len(), 1, "{:#?}", sim.events);
    let ev = &sim.events[0];
    assert_eq!(ev.reason, EmitReason::TrackEnded);
    assert_eq!(ev.track_id, ids[0]);
    assert_eq!(ev.plate.as_ref().map(|p| p.text.as_str()), Some("KA05MN1234"));
    assert_eq!(ev.direction, Direction::LeftToRight);
    assert_eq!(ev.vehicle_class, "car");
    assert!((ev.vehicle_class_conf - 0.85).abs() < 1e-4);
    assert_eq!((ev.first_seen_ms, ev.last_seen_ms, ev.hits), (0, last_ts, 21));
    // Budget: 4 attempts, each on a better crop; the best read is the last one (frame 3).
    assert_eq!((ev.ocr_attempts, sim.ocr_calls, ev.plate_reads.len()), (4, 4, 4));
    assert_eq!(ev.best_ts_ms, 3 * FPS6);
    let v3 = car_box(40.0 + 150.0, 400.0);
    assert_eq!(ev.vehicle_bbox, Some(v3));
    assert_eq!(ev.plate_bbox, Some(plate_in(&v3)));
    sim.finish(10_000);
    assert_eq!(sim.events.len(), 1);
    assert_eq!(sim.tracker.active_tracks(), 0);
}

#[test]
fn two_vehicles_crossing_paths() {
    let mut sim = Sim::new(TrackerConfig::default());
    let mut a_ids = Vec::new();
    let mut b_ids = Vec::new();
    for i in 0..24 {
        let ts = i * FPS6;
        let a = car_box(100.0 + 40.0 * i as f32, 300.0);
        let b = car_box(1000.0 - 40.0 * i as f32, 330.0);
        // Plates become readable only around the crossing (frames 9-14).
        let q = if (9..15).contains(&i) { 0.30 + 0.05 * (i - 9) as f32 } else { 0.05 };
        let oa = obj(Some(vehicle(a, "car")), Some(plate(plate_in(&a), q, "KA05MN1234", 0.6)));
        let ob = obj(Some(vehicle(b, "truck")), Some(plate(plate_in(&b), q, "MH12AB5678", 0.6)));
        // Alternate the detection order: identity must not depend on it.
        let (assoc, _) = if i % 2 == 0 { sim.frame(ts, &[oa, ob]) } else { sim.frame(ts, &[ob, oa]) };
        let (ia, ib) = if i % 2 == 0 { (0, 1) } else { (1, 0) };
        a_ids.push(assoc.vehicle_tracks[ia]);
        b_ids.push(assoc.vehicle_tracks[ib]);
        assert_eq!(assoc.plate_tracks[ia], assoc.vehicle_tracks[ia]);
        assert_eq!(assoc.plate_tracks[ib], assoc.vehicle_tracks[ib]);
    }
    assert!(a_ids.iter().all(|&id| id == a_ids[0]), "A kept its id: {a_ids:?}");
    assert!(b_ids.iter().all(|&id| id == b_ids[0]), "B kept its id: {b_ids:?}");
    assert_ne!(a_ids[0], b_ids[0]);
    empty_frames(&mut sim, 24 * FPS6, 24 * FPS6 + 2_500, FPS6);
    sim.finish(20_000);
    assert_eq!(sim.events.len(), 2, "{:#?}", sim.events);
    for ev in &sim.events {
        let (text, dir, class) = if ev.track_id == a_ids[0] {
            ("KA05MN1234", Direction::LeftToRight, "car")
        } else {
            ("MH12AB5678", Direction::RightToLeft, "truck")
        };
        assert_eq!(ev.plate.as_ref().map(|p| p.text.as_str()), Some(text));
        assert!(ev.plate_reads.iter().all(|(t, _)| t == text), "reads mixed: {:?}", ev.plate_reads);
        assert_eq!((ev.direction, ev.vehicle_class.as_str()), (dir, class));
    }
}

#[test]
fn gaps_of_one_second() {
    // 250 px per second: consecutive boxes do not even overlap. One frame misses it.
    let mut sim = Sim::new(TrackerConfig::default());
    let mut ids = Vec::new();
    for i in 0..5 {
        let ts = i * 1_000;
        let v = car_box(250.0 * i as f32, 360.0);
        let objs = if i == 2 { vec![] } else { vec![obj(Some(vehicle(v, "car")), None)] };
        let (assoc, _) = sim.frame(ts, &objs);
        ids.extend(assoc.vehicle_tracks);
    }
    assert_eq!(ids.len(), 4);
    assert!(ids.iter().all(|&id| id == ids[0]), "{ids:?}");
    assert_eq!(sim.tracker.active_tracks(), 1);
    empty_frames(&mut sim, 5_000, 8_000, 1_000);
    assert_eq!(sim.events.len(), 1, "{:#?}", sim.events);
    let ev = &sim.events[0];
    assert_eq!((ev.hits, ev.reason, ev.direction), (4, EmitReason::TrackEnded, Direction::LeftToRight));
    assert_eq!(ev.plate, None);
    // The first box touches the edge of the picture; of the whole ones, all equal, the first is kept.
    assert_eq!((ev.best_ts_ms, ev.vehicle_bbox), (1_000, Some(car_box(250.0, 360.0))));
}

#[test]
fn plate_only_track() {
    // Close-up gate camera: plates only, growing as the vehicle approaches.
    let mut sim = Sim::new(TrackerConfig::default());
    let mut ids = Vec::new();
    for i in 0..8 {
        let ts = i * 250;
        let s = 1.0 + 0.06 * i as f32;
        let b = BBox::from_center(640.0, 300.0 + 12.0 * i as f32, 80.0 * s, 26.0 * s);
        let (assoc, _) = sim.frame(ts, &[obj(None, Some(plate(b, 0.4 + 0.05 * i as f32, "KA05MN1234", 0.9)))]);
        ids.push(assoc.plate_tracks[0]);
    }
    assert!(ids.iter().all(|&id| id == ids[0] && id != NO_TRACK));
    // Two agreeing 0.9 reads are confident: early emit on the second frame.
    assert_eq!(sim.events.len(), 1);
    let ev = &sim.events[0];
    assert_eq!(ev.reason, EmitReason::Confident);
    assert_eq!(ev.plate.as_ref().map(|p| (p.text.as_str(), p.support)), Some(("KA05MN1234", 2)));
    assert_eq!((ev.vehicle_class.as_str(), ev.vehicle_bbox), ("unknown", None));
    assert!(ev.plate_bbox.is_some());
    empty_frames(&mut sim, 2_000, 5_000, 250);
    sim.finish(6_000);
    assert_eq!(sim.events.len(), 1);
}

#[test]
fn plate_only_track_without_read_emits_nothing() {
    let mut sim = Sim::new(TrackerConfig::default());
    for i in 0..6 {
        let b = BBox::from_center(640.0, 300.0 + 5.0 * i as f32, 90.0, 28.0);
        // Quality below min_plate_quality: never read.
        sim.frame(i * 200, &[obj(None, Some(plate(b, 0.05, "KA05MN1234", 0.9)))]);
    }
    empty_frames(&mut sim, 1_200, 4_000, 200);
    sim.finish(5_000);
    assert!(sim.events.is_empty(), "{:#?}", sim.events);
    assert_eq!(sim.ocr_calls, 0);
    assert_eq!(sim.tracker.stats().tracks_discarded, 1);
}

#[test]
fn plate_only_track_is_upgraded_when_its_vehicle_appears() {
    let mut sim = Sim::new(TrackerConfig::default());
    let mut plate_id = NO_TRACK;
    for i in 0..10 {
        let ts = i * 200;
        let v = car_box(500.0, 200.0 + 20.0 * i as f32);
        let p = plate(plate_in(&v), 0.3 + 0.05 * i as f32, "KA05MN1234", 0.5);
        let objs = if i < 3 { vec![obj(None, Some(p))] } else { vec![obj(Some(vehicle(v, "car")), Some(p))] };
        let (assoc, _) = sim.frame(ts, &objs);
        if i == 0 {
            plate_id = assoc.plate_tracks[0];
        } else {
            assert_eq!(assoc.plate_tracks[0], plate_id, "frame {i}");
        }
        if i >= 3 {
            assert_eq!(assoc.vehicle_tracks[0], plate_id, "vehicle joins the plate's track");
            assert!(assoc.merged.is_empty(), "the new vehicle track never surfaced: {:?}", assoc.merged);
        }
    }
    empty_frames(&mut sim, 2_000, 4_500, 200);
    assert_eq!(sim.events.len(), 1, "{:#?}", sim.events);
    let ev = &sim.events[0];
    assert_eq!((ev.track_id, ev.vehicle_class.as_str()), (plate_id, "car"));
    assert_eq!(ev.plate.as_ref().map(|p| p.text.as_str()), Some("KA05MN1234"));
    assert_eq!(ev.direction, Direction::Approaching);
}

#[test]
fn plate_only_track_merges_into_existing_vehicle_track() {
    let mut sim = Sim::new(TrackerConfig::default());
    let (mut vehicle_id, mut plate_id) = (NO_TRACK, NO_TRACK);
    for i in 0..8 {
        let ts = i * 200;
        let v = car_box(500.0, 200.0 + 15.0 * i as f32);
        let mut p = plate(plate_in(&v), 0.3 + 0.05 * i as f32, "KA05MN1234", 0.5);
        p.link = i >= 3; // the caller's containment link only works from frame 3 on
        let (assoc, _) = sim.frame(ts, &[obj(Some(vehicle(v, "car")), Some(p))]);
        match i {
            0..=2 => {
                if i == 0 {
                    (vehicle_id, plate_id) = (assoc.vehicle_tracks[0], assoc.plate_tracks[0]);
                    assert_ne!(vehicle_id, plate_id, "unlinked plate starts its own track");
                }
                assert_eq!((assoc.vehicle_tracks[0], assoc.plate_tracks[0]), (vehicle_id, plate_id));
            }
            3 => {
                // The plate-only track holds the reads (and their evidence frame): it survives.
                assert_eq!(assoc.merged, vec![(vehicle_id, plate_id)]);
                assert_eq!((assoc.vehicle_tracks[0], assoc.plate_tracks[0]), (plate_id, plate_id));
            }
            _ => assert_eq!((assoc.vehicle_tracks[0], assoc.plate_tracks[0]), (plate_id, plate_id)),
        }
    }
    assert_eq!(sim.tracker.active_tracks(), 1);
    empty_frames(&mut sim, 1_600, 4_000, 200);
    assert_eq!(sim.events.len(), 1, "{:#?}", sim.events);
    let ev = &sim.events[0];
    assert_eq!((ev.track_id, ev.vehicle_class.as_str()), (plate_id, "car"));
    assert_eq!(ev.merged_tracks, vec![vehicle_id]);
    assert_eq!(ev.first_seen_ms, 0);
    assert_eq!(sim.tracker.stats().tracks_merged, 1);
}

#[test]
fn early_confident_emit_then_no_duplicate_at_end() {
    let mut sim = Sim::new(TrackerConfig::default());
    for i in 0..16 {
        let v = car_box(100.0 + 40.0 * i as f32, 380.0);
        let p = plate(plate_in(&v), 0.4 + 0.03 * i as f32, "KA05MN1234", 0.95);
        sim.frame(i * FPS6, &[obj(Some(vehicle(v, "car")), Some(p))]);
        if i == 1 {
            assert_eq!(sim.events.len(), 1, "confident after two agreeing reads");
        }
    }
    assert_eq!(sim.ocr_calls, 2, "OCR stops once the vote is confident");
    empty_frames(&mut sim, 16 * FPS6, 16 * FPS6 + 3_000, FPS6);
    sim.idle(60_000);
    sim.finish(61_000);
    assert_eq!(sim.events.len(), 1, "{:#?}", sim.events);
    let ev = &sim.events[0];
    assert_eq!(ev.reason, EmitReason::Confident);
    assert_eq!(ev.last_seen_ms, FPS6);
    let vote = ev.plate.as_ref().expect("plate");
    assert!(vote.valid && vote.score >= 0.85 && vote.support == 2, "{vote:?}");
    assert_eq!(sim.tracker.stats().events_emitted, 1);
}

/// Vehicle drives to a barrier (frames 0-9), waits (10-19), is hidden for 3 s, then is
/// detected again at the same spot (35-49) and finally drives off.
fn barrier_run(sim: &mut Sim, text: Option<&'static str>, t0: i64) -> i64 {
    let step = 200;
    let mut t = t0;
    let frame = |sim: &mut Sim, t: i64, y: f32, q: f32| {
        let v = car_box(540.0, y);
        let p = text.map(|txt| plate(plate_in(&v), q, txt, 0.95));
        sim.frame(t, &[obj(Some(vehicle(v, "car")), p)]);
    };
    for i in 0..20 {
        let y = 200.0 + 20.0 * (i.min(10) as f32);
        frame(sim, t, y, 0.3 + 0.03 * i.min(10) as f32);
        t += step;
    }
    for _ in 20..35 {
        sim.frame(t, &[]);
        t += step;
    }
    for _ in 35..50 {
        frame(sim, t, 400.0, 0.6);
        t += step;
    }
    for i in 0..10 {
        frame(sim, t, 400.0 + 25.0 * i as f32, 0.6);
        t += step;
    }
    t
}

#[test]
fn dedupe_of_a_stopped_vehicle() {
    let mut sim = Sim::new(TrackerConfig::default());
    let t = barrier_run(&mut sim, Some("KA05MN1234"), 0);
    empty_frames(&mut sim, t, t + 3_000, 200);
    sim.finish(t + 4_000);
    assert_eq!(sim.plate_texts(), vec![Some("KA05MN1234".to_owned())], "{:#?}", sim.events);
    let stats = sim.tracker.stats();
    assert!(stats.tracks_created >= 2, "the track really broke: {stats:?}");
    assert_eq!(stats.events_suppressed, 1);
}

#[test]
fn dedupe_of_a_stopped_vehicle_without_plate() {
    let mut sim = Sim::new(TrackerConfig::default());
    let t = barrier_run(&mut sim, None, 0);
    empty_frames(&mut sim, t, t + 3_000, 200);
    sim.finish(t + 4_000);
    assert_eq!(sim.events.len(), 1, "{:#?}", sim.events);
    assert_eq!(sim.events[0].plate, None);
    assert_eq!(sim.tracker.stats().events_suppressed, 1);
}

#[test]
fn one_letter_misread_seconds_later_is_the_same_vehicle() {
    // The track breaks and the vehicle is picked up again elsewhere in the picture.
    let pass = |second: &'static str, gap: i64| {
        let mut sim = Sim::new(TrackerConfig::default());
        let mut t = 0;
        for (x0, text) in [(100.0, "DL3SQA1234"), (900.0, second)] {
            for i in 0..6 {
                let v = car_box(x0 + 12.0 * i as f32, 380.0);
                sim.frame(t, &[obj(Some(vehicle(v, "motorcycle")), Some(plate(plate_in(&v), 0.6, text, 0.95)))]);
                t += FPS6;
            }
            empty_frames(&mut sim, t, t + gap, FPS6);
            t += gap;
        }
        sim.finish(t + 4_000);
        sim.events.len()
    };
    assert_eq!(pass("DL3SDA1234", 3_000), 1, "Q read as D");
    assert_eq!(pass("DL3SQA1235", 3_000), 2, "another number is another vehicle");
    assert_eq!(pass("DL3SDA1234", 15_000), 2, "much later it may be another vehicle");
}

#[test]
fn dedupe_keeps_different_plates_and_expires() {
    let mut sim = Sim::new(TrackerConfig::default());
    let t = barrier_run(&mut sim, Some("KA05MN1234"), 0);
    // Another vehicle stops at the same barrier shortly after: a different plate.
    let t = barrier_run(&mut sim, Some("MH12AB5678"), t + 2_000);
    // The first vehicle comes back after the dedupe window.
    let t = barrier_run(&mut sim, Some("KA05MN1234"), t + 31_000);
    empty_frames(&mut sim, t, t + 3_000, 200);
    sim.finish(t + 4_000);
    let texts = sim.plate_texts();
    assert_eq!(
        texts,
        vec![Some("KA05MN1234".into()), Some("MH12AB5678".into()), Some("KA05MN1234".into())],
        "{:#?}",
        sim.events
    );
    assert_unique_track_ids(&sim.events);
}

#[test]
fn no_plate_vehicle_event() {
    let run = |cfg: TrackerConfig| {
        let mut sim = Sim::new(cfg);
        for i in 0..12 {
            // A truck crossing right to left, getting a little larger.
            let v = BBox::from_center(1000.0 - 60.0 * i as f32, 360.0, 260.0 + 4.0 * i as f32, 180.0);
            sim.frame(i * FPS6, &[obj(Some(vehicle(v, "truck")), None)]);
        }
        empty_frames(&mut sim, 12 * FPS6, 12 * FPS6 + 2_500, FPS6);
        sim.finish(10_000);
        sim.events
    };
    let events = run(TrackerConfig::default());
    assert_eq!(events.len(), 1, "{events:#?}");
    let ev = &events[0];
    assert_eq!((ev.plate.as_ref(), ev.plate_bbox, ev.reason), (None, None, EmitReason::TrackEnded));
    assert_eq!((ev.vehicle_class.as_str(), ev.direction), ("truck", Direction::RightToLeft));
    // Evidence: the largest vehicle box (the last frame).
    let last = BBox::from_center(1000.0 - 660.0, 360.0, 260.0 + 44.0, 180.0);
    assert_eq!((ev.best_ts_ms, ev.vehicle_bbox), (11 * FPS6, Some(last)));
    assert!(run(TrackerConfig { emit_without_plate: false, ..TrackerConfig::default() }).is_empty());
    // A 304x180 box covers 5.9 % of 1280x720: filtered at 10 %, kept at 5 %.
    assert!(run(TrackerConfig { min_vehicle_area_frac: 0.10, ..TrackerConfig::default() }).is_empty());
    assert_eq!(run(TrackerConfig { min_vehicle_area_frac: 0.05, ..TrackerConfig::default() }).len(), 1);
}

#[test]
fn vote_fixes_one_wrong_character() {
    let mut sim = Sim::new(TrackerConfig::default());
    let script = [("KA05MN1234", 0.90), ("KA05MN1284", 0.95), ("KA05MN1234", 0.85)];
    for i in 0..10 {
        let v = car_box(200.0 + 30.0 * i as f32, 380.0);
        let (text, conf) = script[(i as usize).min(2)];
        let q = 0.4 + 0.1 * (i.min(2) as f32); // better crops only in the first three frames
        sim.frame(i * FPS6, &[obj(Some(vehicle(v, "car")), Some(plate(plate_in(&v), q, text, conf)))]);
    }
    assert_eq!(sim.ocr_calls, 3);
    empty_frames(&mut sim, 10 * FPS6, 10 * FPS6 + 2_500, FPS6);
    assert_eq!(sim.events.len(), 1, "{:#?}", sim.events);
    let ev = &sim.events[0];
    let vote = ev.plate.as_ref().expect("plate");
    assert_eq!(vote.text, "KA05MN1234");
    assert_eq!((vote.support, vote.total, vote.valid), (2, 3, true));
    assert!(vote.score < 0.85, "2-vs-1 is not a confident vote: {vote:?}");
    assert_eq!(ev.reason, EmitReason::TrackEnded);
    let reads: Vec<&str> = ev.plate_reads.iter().map(|(t, _)| t.as_str()).collect();
    assert_eq!(reads, vec!["KA05MN1234", "KA05MN1284", "KA05MN1234"]);
}

// ---- further behaviour -------------------------------------------------------------------

#[test]
fn low_confidence_detections_continue_but_never_start_tracks() {
    let mut tracker = Tracker::new(TrackerConfig::default());
    let det = |x: f32, conf: f32| VehicleDet { conf, ..vehicle(car_box(x, 300.0), "car") };
    let a = tracker.update(0, W, H, &[det(100.0, 0.9)], &[]);
    let id = a.vehicle_tracks[0];
    tracker.update(200, W, H, &[det(130.0, 0.9)], &[]);
    // 0.2 is between low_conf (0.15) and high_conf (0.30): second pass only.
    let a = tracker.update(400, W, H, &[det(160.0, 0.2), det(900.0, 0.2), det(500.0, 0.1)], &[]);
    assert_eq!(a.vehicle_tracks, vec![id, NO_TRACK, NO_TRACK]);
    assert_eq!(tracker.active_tracks(), 1);
    assert_eq!(tracker.stats().detections_ignored, 2);
}

#[test]
fn max_age_forces_one_event_for_a_parked_vehicle() {
    let cfg = TrackerConfig { max_track_age_ms: 5_000, ..TrackerConfig::default() };
    let mut sim = Sim::new(cfg);
    let v = car_box(600.0, 300.0);
    let mut t = 0;
    while t <= 12_000 {
        sim.frame(t, &[obj(Some(vehicle(v, "car")), None)]);
        if t < 5_000 {
            assert!(sim.events.is_empty());
        }
        t += 500;
    }
    assert_eq!(sim.events.len(), 1, "{:#?}", sim.events);
    assert_eq!((sim.events[0].reason, sim.events[0].direction), (EmitReason::MaxAge, Direction::Stationary));
    assert_eq!(sim.events[0].last_seen_ms, 5_000);
    // The track was force-closed (SPEC) at 5 s and its successor at 10.5 s; the vehicle,
    // still in view, continues as a new track whose event is a duplicate.
    let stats = sim.tracker.stats();
    assert_eq!((stats.tracks_aged_out, stats.events_suppressed), (2, 1), "{stats:?}");
    assert_eq!(sim.tracker.active_tracks(), 1);
    empty_frames(&mut sim, t, t + 3_000, 500);
    sim.finish(t + 4_000);
    assert_eq!(sim.events.len(), 1, "{:#?}", sim.events);
    assert_eq!(sim.tracker.active_tracks(), 0);
    assert_eq!(sim.tracker.stats().events_suppressed, 2);
}

#[test]
fn stationary_vehicle_survives_motion_gate_keepalive_gaps() {
    // Nothing moves, so only keepalive frames (every 2 s) are analysed; the worker polls
    // take_events every 500 ms in between.
    let mut sim = Sim::new(TrackerConfig::default());
    let v = car_box(600.0, 300.0);
    let mut ids = Vec::new();
    for k in 0..10 {
        let t = k * 2_000;
        let (assoc, _) = sim.frame(t, &[obj(Some(vehicle(v, "car")), None)]);
        ids.push(assoc.vehicle_tracks[0]);
        for poll in 1..4 {
            sim.idle(t + poll * 500);
        }
    }
    assert!(ids.iter().all(|&id| id == ids[0]), "{ids:?}");
    assert!(sim.events.is_empty());
    // It leaves: two analysed frames without it end the track.
    sim.frame(20_000, &[]);
    sim.frame(22_000, &[]);
    assert_eq!(sim.events.len(), 1, "{:#?}", sim.events);
    assert_eq!(sim.events[0].direction, Direction::Stationary);
}

#[test]
fn stalled_camera_still_ends_tracks() {
    let mut sim = Sim::new(TrackerConfig::default());
    for i in 0..4 {
        sim.frame(i * 200, &[obj(Some(vehicle(car_box(300.0 + 20.0 * i as f32, 300.0), "car")), None)]);
    }
    // No analysed frame at all afterwards: the stale rule (4 x max_missed_ms) applies.
    sim.idle(5_000);
    assert!(sim.events.is_empty());
    sim.idle(7_000);
    assert_eq!(sim.events.len(), 1);
}

#[test]
fn ocr_budget_quality_and_unreadable_plates() {
    let mut tracker = Tracker::new(TrackerConfig::default());
    let mut planned_total = 0;
    for i in 0..10 {
        let ts = i * 300;
        let v = car_box(300.0 + 10.0 * i as f32, 300.0);
        let vehicles = [vehicle(v, "car")];
        // Two plates linked to the same vehicle (duplicate detection): one OCR per track.
        let pb = plate_in(&v);
        let plates = [
            PlateDet { bbox: pb, conf: 0.8, quality: 0.3 + 0.1 * i as f32, vehicle: Some(0) },
            PlateDet { bbox: pb, conf: 0.7, quality: 0.2 + 0.1 * i as f32, vehicle: Some(0) },
        ];
        let assoc = tracker.update(ts, W, H, &vehicles, &plates);
        let plan = tracker.plan_ocr(&assoc, &plates);
        assert!(plan.len() <= 1);
        if let Some(&k) = plan.first() {
            assert_eq!(k, 0, "the better crop is chosen");
        }
        planned_total += plan.len();
        // OCR yields nothing: alternate between an empty read and no read at all.
        let reads: Vec<(usize, PlateRead)> = if i % 2 == 0 {
            plan.iter().map(|&k| (k, PlateRead { text: " -- ".into(), conf: 0.2, valid: false })).collect()
        } else {
            Vec::new()
        };
        assert!(tracker.add_reads(ts, &assoc, &reads).is_empty());
    }
    assert_eq!(planned_total, 4, "budget of 4 attempts, failures included");
    assert_eq!(tracker.stats().ocr_failures, 4);
}

#[test]
fn ocr_waits_for_a_better_crop_or_a_confirmation_interval() {
    let mut tracker = Tracker::new(TrackerConfig::default());
    let mut plan_at = Vec::new();
    for i in 0..12 {
        let ts = i * 200;
        let v = car_box(300.0, 300.0);
        let vehicles = [vehicle(v, "car")];
        let plates = [PlateDet { bbox: plate_in(&v), conf: 0.8, quality: 0.5, vehicle: Some(0) }];
        let assoc = tracker.update(ts, W, H, &vehicles, &plates);
        let plan = tracker.plan_ocr(&assoc, &plates);
        let reads: Vec<(usize, PlateRead)> = plan
            .iter()
            .map(|&k| (k, PlateRead { text: "KA05MN1234".into(), conf: 0.8, valid: true }))
            .collect();
        if !plan.is_empty() {
            plan_at.push(ts);
        }
        tracker.add_reads(ts, &assoc, &reads);
        tracker.take_events(ts);
    }
    // First read at once; same-quality crops only after the 1 s confirmation interval;
    // then two agreeing reads make the vote confident and OCR stops.
    assert_eq!(plan_at, vec![0, 1_000]);
    let disabled = TrackerConfig { reread_interval_ms: 0, ..TrackerConfig::default() };
    let mut tracker = Tracker::new(disabled);
    let mut planned = 0;
    for i in 0..12 {
        let v = car_box(300.0, 300.0);
        let plates = [PlateDet { bbox: plate_in(&v), conf: 0.8, quality: 0.5, vehicle: Some(0) }];
        let assoc = tracker.update(i * 200, W, H, &[vehicle(v, "car")], &plates);
        let plan = tracker.plan_ocr(&assoc, &plates);
        planned += plan.len();
        let reads: Vec<_> =
            plan.iter().map(|&k| (k, PlateRead { text: "KA05MN1234".into(), conf: 0.8, valid: true })).collect();
        tracker.add_reads(i * 200, &assoc, &reads);
    }
    assert_eq!(planned, 1);
}

/// A plate that is cut off at first is still read when it comes into full view after the
/// quick reads are spent.
#[test]
fn a_plate_that_comes_into_full_view_late_is_confirmed() {
    let run = |shown_from: i64| {
        let mut tracker = Tracker::new(TrackerConfig { reread_interval_ms: 150, max_ocr_per_track: 8, ..TrackerConfig::default() });
        let (mut events, mut reads_done) = (Vec::new(), 0);
        for i in 0..60 {
            let ts = i * FPS6;
            let v = car_box(300.0, 300.0);
            let plates = [PlateDet { bbox: plate_in(&v), conf: 0.8, quality: 0.6, vehicle: Some(0) }];
            let assoc = tracker.update(ts, W, H, &[vehicle(v, "car")], &plates);
            let read = if i >= shown_from { PlateRead { text: "DL9CAK3215".into(), conf: 0.9, valid: true } } else { PlateRead { text: "AK3215".into(), conf: 0.45, valid: false } };
            let reads: Vec<_> = tracker.plan_ocr(&assoc, &plates).into_iter().map(|k| (k, read.clone())).collect();
            reads_done += reads.len();
            tracker.add_reads(ts, &assoc, &reads);
            events.extend(tracker.take_events(ts));
        }
        events.extend(tracker.flush(60 * FPS6));
        assert_eq!(events.len(), 1);
        (events[0].plate.clone().unwrap().text, reads_done)
    };
    let (text, reads) = run(20);
    assert_eq!(text, "DL9CAK3215");
    assert!(reads <= 14, "stops once two reads agree: {reads}");
    let (text, reads) = run(1_000);
    assert_eq!(text, "AK3215");
    assert!((9..=8 + 60 / 3).contains(&reads), "at a third of the pace: {reads}");
}

/// The vehicle was reported with an uncertain plate; seen again, the plate is certain.
#[test]
fn a_certain_plate_takes_the_place_of_an_uncertain_one() {
    let run = |valid: [bool; 2]| {
        let mut tracker = Tracker::new(TrackerConfig { reread_interval_ms: 150, max_ocr_per_track: 8, ..TrackerConfig::default() });
        let (mut events, mut ts) = (Vec::new(), 0);
        for ok in valid {
            for _ in 0..8 {
                let v = car_box(300.0, 300.0);
                let plates = [PlateDet { bbox: plate_in(&v), conf: 0.8, quality: 0.6, vehicle: Some(0) }];
                let assoc = tracker.update(ts, W, H, &[vehicle(v, "car")], &plates);
                let reads: Vec<_> =
                    tracker.plan_ocr(&assoc, &plates).into_iter().map(|k| (k, PlateRead { text: "DL9CAK3215".into(), conf: 0.8, valid: ok })).collect();
                tracker.add_reads(ts, &assoc, &reads);
                events.extend(tracker.take_events(ts));
                ts += FPS6;
            }
            for _ in 0..20 {
                tracker.update(ts, W, H, &[], &[]);
                events.extend(tracker.take_events(ts));
                ts += FPS6;
            }
        }
        events.iter().map(|e| (e.track_id, e.same_as)).collect::<Vec<_>>()
    };
    let twice = run([false, true]);
    assert_eq!(twice.len(), 2, "{twice:?}");
    assert_eq!((twice[0].1, twice[1].1), (None, Some(twice[0].0)));
    assert_eq!(run([false, false]).len(), 1, "still uncertain: a repeat");
    assert_eq!(run([true, true]).len(), 1, "already certain: a repeat");
    assert_eq!(run([true, false]).len(), 1);
}

#[test]
fn a_vehicle_driving_away_gets_its_confirming_read_from_a_softer_picture() {
    let plan_at = |qualities: &[f32]| {
        let cfg = TrackerConfig { reread_interval_ms: 150, max_ocr_per_track: 8, ..TrackerConfig::default() };
        let mut tracker = Tracker::new(cfg);
        let mut at = Vec::new();
        for (i, &quality) in qualities.iter().enumerate() {
            let ts = i as i64 * 166;
            let v = car_box(300.0, 300.0);
            let plates = [PlateDet { bbox: plate_in(&v), conf: 0.8, quality, vehicle: Some(0) }];
            let assoc = tracker.update(ts, W, H, &[vehicle(v, "car")], &plates);
            let plan = tracker.plan_ocr(&assoc, &plates);
            let reads: Vec<_> =
                plan.iter().map(|&k| (k, PlateRead { text: "KA05MN1234".into(), conf: 0.8, valid: true })).collect();
            if !plan.is_empty() {
                at.push(i);
            }
            tracker.add_reads(ts, &assoc, &reads);
        }
        at
    };
    assert_eq!(plan_at(&[0.8, 0.6, 0.55, 0.5]), vec![0, 1], "read again at once, then confirmed");
    assert_eq!(plan_at(&[0.8, 0.4, 0.3, 0.2]), vec![0], "much worse pictures are not worth a read");
}

#[test]
fn rear_vehicle_plate_wrongly_linked_to_front_vehicle_stays_with_its_track() {
    let mut tracker = Tracker::new(TrackerConfig::default());
    // Front vehicle A (big, near the camera) and rear vehicle B, both driving down.
    let a_box = |i: f32| BBox::new(400.0, 300.0 + 10.0 * i, 800.0, 600.0 + 10.0 * i);
    let b_box = |i: f32| BBox::new(500.0, 150.0 + 10.0 * i, 700.0, 330.0 + 10.0 * i);
    let a_plate = |i: f32| BBox::new(560.0, 560.0 + 10.0 * i, 640.0, 585.0 + 10.0 * i);
    let b_plate = |i: f32| BBox::new(570.0, 300.0 + 10.0 * i, 630.0, 318.0 + 10.0 * i);
    let mut ids = (NO_TRACK, NO_TRACK);
    for i in 0..6 {
        let f = i as f32;
        let vehicles = [vehicle(a_box(f), "car"), vehicle(b_box(f), "car")];
        // From frame 3 on the caller links B's plate to A (its centre is inside both
        // boxes and A's box was chosen), and A's own plate is not detected.
        let plates = if i < 3 {
            vec![
                PlateDet { bbox: a_plate(f), conf: 0.8, quality: 0.5, vehicle: Some(0) },
                PlateDet { bbox: b_plate(f), conf: 0.8, quality: 0.5, vehicle: Some(1) },
            ]
        } else {
            vec![PlateDet { bbox: b_plate(f), conf: 0.8, quality: 0.5, vehicle: Some(0) }]
        };
        let assoc = tracker.update(i * 200, W, H, &vehicles, &plates);
        if i == 0 {
            ids = (assoc.vehicle_tracks[0], assoc.vehicle_tracks[1]);
        }
        assert_eq!((assoc.vehicle_tracks[0], assoc.vehicle_tracks[1]), ids);
        let b_plate_track = if i < 3 { assoc.plate_tracks[1] } else { assoc.plate_tracks[0] };
        assert_eq!(b_plate_track, ids.1, "frame {i}: B's plate stays on B");
    }
}

#[test]
fn flush_emits_open_tracks_exactly_once() {
    let mut sim = Sim::new(TrackerConfig::default());
    for i in 0..5 {
        let a = car_box(100.0 + 30.0 * i as f32, 100.0);
        let b = car_box(800.0, 400.0);
        sim.frame(
            i * FPS6,
            &[
                obj(Some(vehicle(a, "car")), Some(plate(plate_in(&a), 0.3 + 0.1 * i as f32, "DL3CAB1234", 0.5))),
                obj(Some(vehicle(b, "bus")), None),
            ],
        );
    }
    assert!(sim.events.is_empty());
    sim.finish(5 * FPS6);
    assert_eq!(sim.events.len(), 2, "{:#?}", sim.events);
    assert!(sim.events.iter().all(|e| e.reason == EmitReason::Flush));
    assert!(sim.tracker.flush(5 * FPS6).is_empty());
    assert!(sim.tracker.take_events(100_000).is_empty());
    assert_eq!(sim.tracker.active_tracks(), 0);
    assert_unique_track_ids(&sim.events);
}

#[test]
fn events_wait_for_take_events() {
    let mut tracker = Tracker::new(TrackerConfig::default());
    for i in 0..4 {
        tracker.update(i * 200, W, H, &[vehicle(car_box(200.0 + 20.0 * i as f32, 300.0), "car")], &[]);
    }
    // The track ends inside update() calls; nothing is lost until take_events.
    for i in 4..20 {
        tracker.update(i * 200, W, H, &[], &[]);
    }
    assert_eq!(tracker.active_tracks(), 0);
    let events = tracker.take_events(4_000);
    assert_eq!(events.len(), 1);
    assert!(tracker.take_events(4_100).is_empty());
}

#[test]
fn backward_clock_jump_keeps_tracking() {
    let mut sim = Sim::new(TrackerConfig::default());
    let mut ids = Vec::new();
    for i in 0..10i64 {
        // Wall clock set back by an hour after frame 4.
        let ts = if i < 5 { 1_000_000 + i * 200 } else { 1_000_000 - 3_600_000 + i * 200 };
        let v = car_box(100.0 + 40.0 * i as f32, 300.0);
        let (assoc, _) = sim.frame(ts, &[obj(Some(vehicle(v, "car")), None)]);
        ids.push(assoc.vehicle_tracks[0]);
    }
    assert!(ids.iter().all(|&id| id == ids[0]), "{ids:?}");
    sim.finish(1_000_000 - 3_600_000 + 5_000);
    assert_eq!(sim.events.len(), 1);
}

#[test]
fn evidence_frames_are_announced() {
    let mut tracker = Tracker::new(TrackerConfig::default());
    let mut announced: Vec<(i64, u64)> = Vec::new();
    for i in 0..6i64 {
        let ts = i * 200;
        // Approaching: the box grows each frame until frame 3, then shrinks.
        let s = 1.0 + 0.2 * (i.min(3) as f32) - 0.1 * ((i - 3).max(0) as f32);
        let v = BBox::from_center(640.0, 360.0, 200.0 * s, 120.0 * s);
        let assoc = tracker.update(ts, W, H, &[vehicle(v, "car")], &[]);
        announced.extend(assoc.evidence_improved.iter().map(|&id| (ts, id)));
    }
    let id = announced[0].1;
    assert_eq!(announced, vec![(0, id), (200, id), (400, id), (600, id)]);
    let events = tracker.flush(2_000);
    assert_eq!(events[0].best_ts_ms, 600);
}

#[test]
fn vehicle_entering_where_another_left_gets_its_own_track() {
    let mut sim = Sim::new(TrackerConfig::default());
    // A drives out to the left in the lower lane.
    let mut a_ids = Vec::new();
    for i in 0..5 {
        let v = BBox::from_center(400.0 - 100.0 * i as f32, 420.0, 200.0, 120.0);
        let (assoc, _) = sim.frame(i * 400, &[obj(Some(vehicle(v, "car")), None)]);
        a_ids.push(assoc.vehicle_tracks[0]);
    }
    assert!(a_ids.iter().all(|&id| id == a_ids[0]));
    sim.frame(2_000, &[]);
    // B enters from the left in the upper lane shortly after.
    let mut b_ids = Vec::new();
    for i in 0..6 {
        let v = BBox::from_center(-55.0 + 100.0 * i as f32, 300.0, 200.0, 120.0);
        let (assoc, _) = sim.frame(2_400 + i * 400, &[obj(Some(vehicle(v, "car")), None)]);
        b_ids.push(assoc.vehicle_tracks[0]);
    }
    assert!(b_ids.iter().all(|&id| id == b_ids[0]), "{b_ids:?}");
    assert_ne!(a_ids[0], b_ids[0], "B must not inherit A's track");
    empty_frames(&mut sim, 4_800, 8_000, 400);
    assert_eq!(sim.events.len(), 2, "{:#?}", sim.events);
    assert_eq!(sim.events[0].direction, Direction::RightToLeft);
    assert_eq!(sim.events[1].direction, Direction::LeftToRight);
}

#[test]
fn plate_keeps_the_track_while_the_vehicle_detector_misses() {
    // The car brakes to a stop while the vehicle detector misses it (frames 3-7); only its
    // plate is seen. Constant velocity alone would predict it far past where it stopped.
    let xs = [0.0, 150.0, 300.0, 400.0, 430.0, 430.0, 430.0, 430.0, 430.0, 430.0];
    let mut sim = Sim::new(TrackerConfig::default());
    let mut ids = Vec::new();
    for (i, &x) in xs.iter().enumerate() {
        let v = BBox::new(100.0 + x, 300.0, 300.0 + x, 420.0);
        let p = plate(plate_in(&v), 0.1, "KA05MN1234", 0.9); // not readable: geometry only
        let seen = !(3..8).contains(&i);
        let (assoc, _) = sim.frame(i as i64 * 500, &[obj(seen.then(|| vehicle(v, "car")), Some(p))]);
        ids.push(if seen { assoc.vehicle_tracks[0] } else { assoc.plate_tracks[0] });
    }
    assert!(ids.iter().all(|&id| id == ids[0] && id != NO_TRACK), "{ids:?}");
    sim.finish(6_000);
    assert_eq!(sim.events.len(), 1, "{:#?}", sim.events);
}

/// The barrier lane of the identity-check scenario: car A waits at the barrier (frames
/// 0-9, 500 ms apart) and is reported; when it leaves, car B pulls into exactly the same
/// spot between two frames (10-29), so the geometry alone cannot tell them apart. The
/// identity check of frame 8 misreads A's plate by one character.
fn barrier_swap(sim: &mut Sim) -> Vec<(i64, FrameAssoc, Vec<usize>, Vec<TrackSplit>)> {
    let spot = car_box(540.0, 400.0);
    let mut frames = Vec::new();
    for i in 0..30i64 {
        let ts = i * 500;
        let (text, class) = match i {
            8 => ("KA05MN1294", "car"),
            0..=9 => ("KA05MN1234", "car"),
            _ => ("MH12AB5678", "suv"),
        };
        let (assoc, plan) = sim.frame(ts, &[obj(Some(vehicle(spot, class)), Some(plate(plate_in(&spot), 0.6, text, 0.95)))]);
        frames.push((ts, assoc, plan, sim.tracker.last_splits().to_vec()));
    }
    sim.finish(20_000);
    frames
}

#[test]
fn identity_check_splits_a_track_that_jumped_to_another_vehicle() {
    // Identity checking is opt-in.
    let mut sim = Sim::new(TrackerConfig { verify_interval_ms: 3_000, ..TrackerConfig::default() });
    let frames = barrier_swap(&mut sim);
    let a_track = frames[0].1.vehicle_tracks[0];
    let ocr_at: Vec<i64> = frames.iter().filter(|f| !f.2.is_empty()).map(|f| f.0).collect();
    // A: a read and its confirming re-read 1 s later (confident, reported), identity
    // checks 3 s later (misread by one character: agrees) and then 6 s later (backed off),
    // which reads B's plate. B: two re-reads of its own, 1 s apart.
    assert_eq!(ocr_at, vec![0, 1_000, 4_000, 10_000, 11_000, 12_000]);
    let (_, assoc, _, splits) = &frames[20];
    // The frame's association still shows A for B's plate; `last_splits` tells where it
    // went, and only in that frame.
    assert_eq!(assoc.plate_tracks, vec![a_track]);
    assert_eq!(splits.len(), 1, "{splits:?}");
    let b_track = splits[0].to;
    assert_eq!(splits[0], TrackSplit { plate_index: 0, from: a_track, to: b_track });
    assert!(b_track > a_track);
    for (i, (_, assoc, _, splits)) in frames.iter().enumerate() {
        assert!(i == 20 || splits.is_empty(), "frame {i}: {splits:?}");
        let expected = if i <= 20 { a_track } else { b_track };
        assert_eq!(assoc.vehicle_tracks, vec![expected], "frame {i}");
    }
    let texts: Vec<(u64, &str, EmitReason)> = sim
        .events
        .iter()
        .map(|e| (e.track_id, e.plate.as_ref().map_or("", |p| p.text.as_str()), e.reason))
        .collect();
    assert_eq!(
        texts,
        vec![(a_track, "KA05MN1234", EmitReason::Confident), (b_track, "MH12AB5678", EmitReason::Confident)],
        "{:#?}",
        sim.events
    );
    // Regression (review): B's early event waits for two reads made under B's own id, so
    // a caller logging reads by the ids of `FrameAssoc` (the server) can confirm it (the
    // `Sim` asserts that for every early event); the split read still votes.
    let b = &sim.events[1];
    assert_eq!(b.plate.as_ref().map(|p| p.support), Some(3));
    assert_eq!((b.last_seen_ms, b.first_seen_ms, b.best_ts_ms), (12_000, 10_000, 10_000));
    assert_eq!(b.vehicle_class, "suv");
    let stats = sim.tracker.stats();
    assert_eq!((stats.tracks_split, stats.identity_checks), (1, 2), "{stats:?}");
}

#[test]
fn blurred_guesses_do_not_split_a_car_from_its_right_number() {
    // Seen live: glare gave `GJ02CT6929` for `UP82AT6929` in the first pictures (not accepted);
    // the first clear picture then started a second vehicle.
    let run = |first: &str| {
        let cfg = TrackerConfig { verify_interval_ms: 500, reread_interval_ms: 150, max_ocr_per_track: 8, ..TrackerConfig::default() };
        let mut tracker = Tracker::new(cfg);
        let mut events = Vec::new();
        for i in 0..14i64 {
            let ts = i * 166;
            let v = car_box(300.0, 300.0);
            let plates = [PlateDet { bbox: plate_in(&v), conf: 0.8, quality: 0.6, vehicle: Some(0) }];
            let assoc = tracker.update(ts, W, H, &[vehicle(v, "car")], &plates);
            let plan = tracker.plan_ocr(&assoc, &plates);
            let read = if i < 4 {
                PlateRead { text: first.into(), conf: 0.45, valid: false }
            } else {
                PlateRead { text: "UP82AT6929".into(), conf: 0.93, valid: true }
            };
            let reads: Vec<_> = plan.iter().map(|&k| (k, read.clone())).collect();
            tracker.add_reads(ts, &assoc, &reads);
            events.extend(tracker.take_events(ts));
        }
        events.extend(tracker.flush(20_000));
        let texts: Vec<String> = events.iter().filter_map(|e| e.plate.as_ref().map(|p| p.text.clone())).collect();
        (tracker.stats().tracks_split, texts)
    };
    assert_eq!(run("GJ02CT6929"), (0, vec!["UP82AT6929".to_owned()]));
    // Guesses with another number altogether: still another vehicle.
    assert_eq!(run("GJ02CT1538").0, 1);
}

#[test]
fn identity_checks_are_off_by_default() {
    // The SPEC planning rule: once the plate is confident there is no more OCR. In the
    // barrier lane above B then silently inherits A's track (the price of the default;
    // enable `verify_interval_ms` where vehicles can swap between two analysed frames).
    let mut sim = Sim::new(TrackerConfig::default());
    let frames = barrier_swap(&mut sim);
    let ocr_at: Vec<i64> = frames.iter().filter(|f| !f.2.is_empty()).map(|f| f.0).collect();
    assert_eq!(ocr_at, vec![0, 1_000]);
    assert!(frames.iter().all(|f| f.3.is_empty()));
    assert_eq!(sim.plate_texts(), vec![Some("KA05MN1234".to_owned())]);
    let stats = sim.tracker.stats();
    assert_eq!((stats.tracks_split, stats.identity_checks), (0, 0), "{stats:?}");
}

#[test]
fn config_defaults_serde_and_sanitising() {
    let cfg: TrackerConfig = serde_json::from_str("{}").expect("empty table");
    assert_eq!(cfg, TrackerConfig::default());
    let cfg: TrackerConfig =
        serde_json::from_str(r#"{"min_hits": 3, "dedupe_window_ms": 5000, "unknown_key": 1}"#).expect("partial");
    assert_eq!((cfg.min_hits, cfg.dedupe_window_ms, cfg.max_missed_ms), (3, 5_000, 1_500));
    assert!(TrackerConfig::default().validate().is_ok());
    // The server's construction.
    let server = TrackerConfig { min_vehicle_area_frac: 0.002, ..Default::default() };
    assert_eq!(server.sanitized(), server);

    let bad = TrackerConfig {
        iou_match: f32::NAN,
        low_conf: 0.5,
        high_conf: 0.2,
        max_missed_ms: -5,
        min_hits: 0,
        max_ocr_per_track: 1_000,
        confident_score: 7.0,
        ..TrackerConfig::default()
    };
    let problems = bad.validate().expect_err("invalid");
    for key in ["iou_match", "max_missed_ms", "min_hits", "max_ocr_per_track", "confident_score", "high_conf"] {
        assert!(problems.contains(key), "{key} missing from {problems}");
    }
    let fixed = bad.sanitized();
    assert!(fixed.validate().is_ok(), "{:?}", fixed.validate());
    assert_eq!((fixed.iou_match, fixed.max_missed_ms, fixed.min_hits), (0.25, 0, 1));
    assert_eq!((fixed.high_conf, fixed.confident_score, fixed.max_ocr_per_track), (0.5, 1.0, 64));
    // A tracker accepts it and works.
    let mut tracker = Tracker::new(bad);
    tracker.update(0, W, H, &[vehicle(car_box(10.0, 10.0), "car")], &[]);
    tracker.flush(1);
}

#[test]
fn events_serialise_like_the_server_expects() {
    let mut sim = Sim::new(TrackerConfig::default());
    for i in 0..3 {
        let v = car_box(100.0 + 40.0 * i as f32, 300.0);
        let p = plate(plate_in(&v), 0.3 + 0.1 * i as f32, "KA05MN1234", 0.6);
        sim.frame(i * FPS6, &[obj(Some(vehicle(v, "auto_rickshaw")), Some(p))]);
    }
    sim.finish(1_000);
    let ev = sim.events.first().expect("event");
    // 80 px in a third of a second: clearly moving, even this early.
    assert_eq!(ev.direction, Direction::LeftToRight);
    assert_eq!(serde_json::to_value(Direction::Unknown).ok(), Some(serde_json::json!("unknown")));
    assert_eq!(serde_json::to_value(EmitReason::TrackEnded).ok(), Some(serde_json::json!("track_ended")));
    assert_eq!(serde_json::to_value(Direction::LeftToRight).ok(), Some(serde_json::json!("left_to_right")));
    let json = serde_json::to_value(ev).expect("serialise");
    assert_eq!(json["reason"], "flush");
    assert_eq!(json["direction"], "left_to_right");
    assert_eq!(json["vehicle_class"], "auto_rickshaw");
    assert_eq!(json["plate"]["text"], "KA05MN1234");
    assert_eq!(json["plate_reads_accepted"], serde_json::json!([true, true, true]));
    let back: VehicleEvent = serde_json::from_value(json.clone()).expect("round trip");
    assert_eq!(&back, ev);
    // Events serialised before the additions to the contract still deserialise.
    let mut old = json;
    for key in ["hits", "ocr_attempts", "merged_tracks", "plate_reads_accepted"] {
        old.as_object_mut().expect("object").remove(key);
    }
    let back: VehicleEvent = serde_json::from_value(old).expect("contract fields only");
    assert_eq!((back.hits, back.ocr_attempts), (0, 0));
    assert!(back.merged_tracks.is_empty() && back.plate_reads_accepted.is_empty());
    assert_eq!(back.plate_reads, ev.plate_reads);
    // Code that builds events itself can rely on `Default`.
    let built = VehicleEvent { track_id: 7, ..VehicleEvent::default() };
    assert_eq!((built.direction, built.reason, built.plate), (Direction::Unknown, EmitReason::TrackEnded, None));
}

#[test]
fn colour_majority_is_reported() {
    let mut tracker = Tracker::new(TrackerConfig::default());
    let colours = [("white", 0.9), ("silver", 0.6), ("white", 0.8), ("white", 0.7), ("silver", 0.95)];
    for (i, (c, conf)) in colours.iter().enumerate() {
        let v = VehicleDet { color: Some(((*c).into(), *conf)), ..vehicle(car_box(100.0 + 30.0 * i as f32, 300.0), "car") };
        tracker.update(i as i64 * 200, W, H, &[v], &[]);
    }
    let events = tracker.flush(2_000);
    let (name, conf) = events[0].color.clone().expect("colour");
    assert_eq!(name, "white");
    assert!((conf - 2.4 / 5.0).abs() < 1e-5, "{conf}");
}

#[test]
fn tracker_is_send() {
    fn assert_send<T: Send + 'static>() {}
    assert_send::<Tracker>();
    assert_send::<VehicleEvent>();
}

// ---- regressions found in review -----------------------------------------------------------

/// `cars` parked vehicles with readable plates, analysed only on motion-gate keepalive
/// frames (every 2 s) for `minutes`, the worker polling `take_events` every 500 ms in
/// between. Returns the most OCR calls and identity checks spent in one frame after the
/// first two frames (every new track's first read and its confirming re-read).
fn parked_cars(sim: &mut Sim, cars: usize, minutes: i64) -> (usize, u64) {
    let objs: Vec<Obj> = (0..cars)
        .map(|i| {
            let (x, y) = (20.0 + 210.0 * (i % 6) as f32, 20.0 + 140.0 * (i / 6) as f32);
            let v = BBox::new(x, y, x + 180.0, y + 110.0);
            let text = format!("KA{:02}AB{:04}", i + 1, 1000 + i);
            obj(Some(vehicle(v, "car")), Some(plate(plate_in(&v), 0.6, &text, 0.95)))
        })
        .collect();
    let (mut max_ocr, mut max_checks) = (0, 0);
    let mut t = 0;
    while t < minutes * 60_000 {
        let (ocr_before, checks_before) = (sim.ocr_calls, sim.tracker.stats().identity_checks);
        sim.frame(t, &objs);
        if t >= 4_000 {
            max_ocr = max_ocr.max(sim.ocr_calls - ocr_before);
            max_checks = max_checks.max(sim.tracker.stats().identity_checks - checks_before);
        }
        for poll in 1..4 {
            sim.idle(t + poll * 500);
        }
        t += 2_000;
    }
    (max_ocr, max_checks)
}

#[test]
fn ocr_stays_bounded_for_parked_vehicles() {
    // Regression (review): identity checks were on by default, outside the OCR budget and
    // synchronised across tracks: one parked car cost 151 OCR calls in 10 minutes, 30
    // parked cars ~15 per analysed frame (2280 in 5 minutes).
    // Default: OCR only until the plate is confident, i.e. a read and its confirming
    // re-read per track, and a track per `max_track_age_ms` (2 min) while parked.
    let mut sim = Sim::new(TrackerConfig::default());
    assert_eq!(parked_cars(&mut sim, 1, 10), (1, 0));
    assert_eq!((sim.ocr_calls, sim.tracker.stats().tracks_created), (10, 5));
    assert_eq!(sim.plate_texts(), vec![Some("KA01AB1000".to_owned())], "reported once");
    // Opt-in identity checks back off (3, 6, 12, 24, 48 s) while they agree.
    let mut sim = Sim::new(TrackerConfig { verify_interval_ms: 3_000, ..TrackerConfig::default() });
    parked_cars(&mut sim, 1, 10);
    assert!(sim.ocr_calls <= 40, "{}", sim.ocr_calls);
    assert_eq!(sim.plate_texts(), vec![Some("KA01AB1000".to_owned())]);
    // 30 parked cars, 5 minutes. Tracks reaching max age are closed one per frame, so
    // their successors' reads are spread out too.
    let mut sim = Sim::new(TrackerConfig::default());
    let (max_ocr, _) = parked_cars(&mut sim, 30, 5);
    let stats = sim.tracker.stats();
    assert_eq!(sim.events.len(), 30);
    assert!(max_ocr <= 2, "{max_ocr} OCR calls in one frame");
    assert!(sim.ocr_calls as u64 <= 2 * stats.tracks_created, "{} {stats:?}", sim.ocr_calls);
    // With identity checks: at most one check per frame on top.
    let mut sim = Sim::new(TrackerConfig { verify_interval_ms: 3_000, ..TrackerConfig::default() });
    let (max_ocr, max_checks) = parked_cars(&mut sim, 30, 5);
    let stats = sim.tracker.stats();
    assert_eq!(sim.events.len(), 30);
    assert_eq!(max_checks, 1);
    assert!(max_ocr <= 3, "{max_ocr} OCR calls in one frame");
    assert!(stats.identity_checks <= stats.frames, "{stats:?}");
    assert!(sim.ocr_calls as u64 <= 2 * stats.tracks_created + stats.frames, "{} {stats:?}", sim.ocr_calls);
}

#[test]
fn early_events_of_slow_vehicles_report_their_direction() {
    // Regression (review): movement had to reach half a box over the observed span, so
    // early (confident) events, about a second into a track, labelled slow vehicles at
    // gates "stationary" (or "unknown"). The first case is the reviewer's: 80 px/s, a
    // 200 px box, 500 ms frames (was Stationary) and 166 ms frames (was Unknown).
    for (speed, w, step) in [(80.0f32, 200.0f32, 500i64), (80.0, 200.0, FPS6), (40.0, 320.0, FPS6), (25.0, 320.0, 500)] {
        for ltr in [true, false] {
            let mut sim = Sim::new(TrackerConfig::default());
            let mut t = 0;
            while t <= 3_000 {
                let dx = speed * t as f32 / 1_000.0;
                let x = if ltr { 300.0 + dx } else { W as f32 - 300.0 - w - dx };
                let v = BBox::new(x, 300.0, x + w, 300.0 + 0.6 * w);
                sim.frame(t, &[obj(Some(vehicle(v, "car")), Some(plate(plate_in(&v), 0.6, "KA05MN1234", 0.95)))]);
                t += step;
            }
            let case = format!("{speed} px/s, {w} px box, {step} ms frames, ltr {ltr}");
            assert_eq!(sim.events.len(), 1, "{case}: {:#?}", sim.events);
            let ev = &sim.events[0];
            assert_eq!(ev.reason, EmitReason::Confident, "{case}");
            assert!(ev.last_seen_ms <= 1_200, "{case}: emitted at {}", ev.last_seen_ms);
            let want = if ltr { Direction::LeftToRight } else { Direction::RightToLeft };
            assert_eq!(ev.direction, want, "{case}");
        }
    }
    // A single very confident read is confident at once: the event comes after two frames
    // (a sixth of a second), too early to see a slow vehicle move. Unknown, never
    // Stationary, which needs three seconds without movement.
    let mut sim = Sim::new(TrackerConfig::default());
    for i in 0..3 {
        let x = 300.0 + 0.04 * (i * FPS6) as f32;
        let v = BBox::new(x, 300.0, x + 320.0, 492.0);
        sim.frame(i * FPS6, &[obj(Some(vehicle(v, "car")), Some(plate(plate_in(&v), 0.6, "KA05MN1234", 0.98)))]);
    }
    assert_eq!(sim.events.len(), 1, "{:#?}", sim.events);
    let ev = &sim.events[0];
    assert_eq!((ev.reason, ev.hits, ev.direction), (EmitReason::Confident, 2, Direction::Unknown));
}

#[test]
fn plate_readable_only_after_max_age_is_still_reported() {
    // Regression (review): a MaxAge emission kept the track alive but silent, so a plate
    // that became readable afterwards (slow queue, occluded plate) was never read. Now
    // the track is closed (SPEC) and the vehicle continues as a new track, whose event is
    // reported because it brings a plate the MaxAge event lacked.
    let got = |sim: &Sim| -> Vec<(EmitReason, Option<String>, Direction)> {
        sim.events.iter().map(|e| (e.reason, e.plate.as_ref().map(|p| p.text.clone()), e.direction)).collect()
    };
    // Parked car, max age 10 s, plate readable from 12 s.
    let mut sim = Sim::new(TrackerConfig { max_track_age_ms: 10_000, ..TrackerConfig::default() });
    let v = car_box(540.0, 300.0);
    let mut t = 0;
    while t <= 30_000 {
        let q = if t < 12_000 { 0.05 } else { 0.8 };
        sim.frame(t, &[obj(Some(vehicle(v, "car")), Some(plate(plate_in(&v), q, "KA05MN1234", 0.95)))]);
        t += 500;
    }
    empty_frames(&mut sim, t, t + 3_000, 500);
    sim.finish(t + 4_000);
    assert_eq!(
        got(&sim),
        vec![
            (EmitReason::MaxAge, None, Direction::Stationary),
            (EmitReason::Confident, Some("KA05MN1234".to_owned()), Direction::Unknown),
        ],
        "{:#?}",
        sim.events
    );
    assert!(sim.events[1].first_seen_ms > sim.events[0].last_seen_ms);
    assert_eq!(sim.events[1].best_ts_ms, 12_000);
    // The next generation (from 21 s) re-reads the plate once more and is a duplicate.
    assert_eq!(sim.ocr_calls, 4);
    assert_eq!(sim.tracker.stats().events_suppressed, 1);

    // The reviewer's queue: a car creeping 4.4 px/s through a 135 s queue whose plate is
    // readable only from 125 s on (default max age: 2 minutes).
    let mut sim = Sim::new(TrackerConfig::default());
    let mut t = 0;
    while t <= 135_000 {
        let v = car_box(100.0 + 0.0044 * t as f32, 300.0);
        let q = if t < 125_000 { 0.05 } else { 0.8 };
        sim.frame(t, &[obj(Some(vehicle(v, "car")), Some(plate(plate_in(&v), q, "KA05MN1234", 0.95)))]);
        t += 500;
    }
    empty_frames(&mut sim, t, t + 3_000, 500);
    sim.finish(t + 4_000);
    assert_eq!(
        got(&sim),
        vec![
            (EmitReason::MaxAge, None, Direction::LeftToRight),
            (EmitReason::Confident, Some("KA05MN1234".to_owned()), Direction::LeftToRight),
        ],
        "{:#?}",
        sim.events
    );
    assert_eq!(sim.events[0].last_seen_ms, 120_000);
}

#[test]
fn distinct_vehicle_without_plate_at_the_same_spot_is_reported() {
    // Regression (review): a plate-less track starting on the last box of any vehicle
    // emitted within the last 30 s was suppressed, whatever its class or size. Car A
    // (plate read) waits at a barrier for 5 s and leaves; `gap` ms after its last sighting
    // another vehicle without a readable plate waits at the same spot for 5 s.
    let run = |second: BBox, class: &str, gap: i64| {
        let mut sim = Sim::new(TrackerConfig::default());
        let a = car_box(540.0, 400.0);
        let mut t = 0;
        while t <= 5_000 {
            sim.frame(t, &[obj(Some(vehicle(a, "car")), Some(plate(plate_in(&a), 0.6, "KA05MN1234", 0.95)))]);
            t += 500;
        }
        let start = 5_000 + gap;
        empty_frames(&mut sim, t, start, 500);
        let mut t = start;
        while t <= start + 5_000 {
            sim.frame(t, &[obj(Some(vehicle(second, class)), None)]);
            t += 500;
        }
        empty_frames(&mut sim, t, t + 3_000, 500);
        sim.finish(t + 4_000);
        let got: Vec<(String, Option<String>)> =
            sim.events.iter().map(|e| (e.vehicle_class.clone(), e.plate.as_ref().map(|p| p.text.clone()))).collect();
        (got, sim.tracker.stats().events_suppressed)
    };
    let a_event = ("car".to_owned(), Some("KA05MN1234".to_owned()));
    // The reviewer's bus, 4 s later: it overlaps A's last box (IoU 0.70) and is only 1.2
    // times as large, but it is a bus.
    let bus = BBox::new(525.0, 370.0, 755.0, 520.0);
    assert!(bus.iou(&car_box(540.0, 400.0)) > 0.69);
    assert_eq!(run(bus, "bus", 4_000), (vec![a_event.clone(), ("bus".to_owned(), None)], 0));
    // A car 1.3 times as large (IoU 0.59).
    let larger = BBox::from_center(640.0, 460.0, 260.0, 156.0);
    assert_eq!(run(larger, "car", 4_000), (vec![a_event.clone(), ("car".to_owned(), None)], 0));
    // A car like A, 8 s later: beyond max(4 x max_missed_ms, 5 s).
    assert_eq!(run(car_box(540.0, 400.0), "car", 8_000), (vec![a_event.clone(), ("car".to_owned(), None)], 0));
    // ... while within that window it is taken for A itself (a broken track).
    assert_eq!(run(car_box(540.0, 400.0), "car", 4_000), (vec![a_event], 1));
}

#[test]
fn non_finite_plate_quality_costs_no_ocr_attempt() {
    // Regression (review): `update` cached a +inf quality as 1.0 while `plan_ocr` skipped
    // it, so `add_reads` booked a phantom failed attempt at quality 1.0 and normal crops
    // were never planned again.
    for bad in [f32::INFINITY, f32::NAN, f32::NEG_INFINITY] {
        let mut tracker = Tracker::new(TrackerConfig::default());
        let mut planned = Vec::new();
        for i in 0..6i64 {
            let v = car_box(300.0 + 10.0 * i as f32, 300.0);
            let quality = if i < 4 { bad } else { 0.8 };
            let plates = [PlateDet { bbox: plate_in(&v), conf: 0.8, quality, vehicle: Some(0) }];
            let assoc = tracker.update(i * 200, W, H, &[vehicle(v, "car")], &plates);
            let plan = tracker.plan_ocr(&assoc, &plates);
            let reads: Vec<(usize, PlateRead)> = plan
                .iter()
                .map(|&k| (k, PlateRead { text: "KA05MN1234".into(), conf: 0.8, valid: true }))
                .collect();
            tracker.add_reads(i * 200, &assoc, &reads);
            planned.push(plan);
        }
        assert_eq!(planned, vec![vec![], vec![], vec![], vec![], vec![0], vec![]], "{bad}");
        assert_eq!((tracker.stats().ocr_failures, tracker.stats().ocr_reads), (0, 1), "{bad}");
        let events = tracker.flush(5_000);
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].ocr_attempts, 1, "{bad}");
    }
}

#[test]
fn early_event_after_a_merge_waits_for_the_survivors_own_reads() {
    // Regression (review): reads that came with a merged track made the survivor's vote
    // confident at once, but a caller logging reads by the ids of `FrameAssoc` (the
    // server ignores `merged`) held only the survivor's own read and could not confirm
    // the early event (the `Sim` asserts that it can).
    // A car's plate (A) is linked to it, and a second plate-like box on it (B) starts a
    // plate-only track; both are read once. From frame 3 on, the caller links B to the
    // car: the plate-only track holds the better read evidence and survives.
    let mut sim = Sim::new(TrackerConfig::default());
    let (mut car, mut plate_only) = (NO_TRACK, NO_TRACK);
    for i in 0..8i64 {
        let v = car_box(500.0, 200.0 + 15.0 * i as f32);
        let (cx, _) = v.center();
        let b = plate(BBox::new(cx - 35.0, v.y1 + 10.0, cx + 35.0, v.y1 + 32.0), 0.6, "KA05MN1234", 0.9);
        let objs = if i < 3 {
            vec![obj(Some(vehicle(v, "car")), Some(plate(plate_in(&v), 0.5, "KA05MN1234", 0.9))), obj(None, Some(b))]
        } else {
            vec![obj(Some(vehicle(v, "car")), Some(b))]
        };
        let (assoc, plan) = sim.frame(i * 200, &objs);
        match i {
            0 => {
                (car, plate_only) = (assoc.vehicle_tracks[0], assoc.plate_tracks[1]);
                assert_ne!(car, plate_only);
                assert_eq!(plan.len(), 2, "both tracks read their plate");
            }
            3 => assert_eq!(assoc.merged, vec![(car, plate_only)]),
            _ => {}
        }
        if i < 5 {
            assert!(sim.events.is_empty(), "frame {i}: {:#?}", sim.events);
        }
    }
    // The survivor's own re-read, 1 s after its first read, makes it confident.
    assert_eq!(sim.events.len(), 1, "{:#?}", sim.events);
    let ev = &sim.events[0];
    assert_eq!((ev.track_id, ev.reason, ev.last_seen_ms), (plate_only, EmitReason::Confident, 1_000));
    assert_eq!(ev.merged_tracks, vec![car]);
    assert_eq!(ev.plate.as_ref().map(|p| p.support), Some(3), "the merged read still votes");
    assert_eq!(ev.plate_reads_accepted, vec![true, true, true]);
}

/// Labels on a running picture: what is known about a car while it drives past.
#[test]
fn a_view_follows_the_track_until_it_ends() {
    let mut sim = Sim::new(TrackerConfig::default());
    let mut id = NO_TRACK;
    let mut known = Vec::new();
    for i in 0..12 {
        let b = car_box(100.0 + 20.0 * i as f32, 200.0);
        let p = plate(plate_in(&b), 0.5 + 0.02 * i as f32, "KA05MN1234", 0.95);
        let (assoc, _) = sim.frame(i * FPS6, &[obj(Some(vehicle(b, "car")), Some(p))]);
        id = assoc.vehicle_tracks[0];
        let view = sim.tracker.view(id).expect("the car is in view");
        assert_eq!(view.vehicle_class.map(|(class, _)| class), Some("car"));
        known.push((view.plate.map(|p| p.text.clone()), view.confident, view.reported));
    }
    assert!(!known[0].1 && !known[0].2, "one picture settles nothing");
    assert_eq!(known.last(), Some(&(Some("KA05MN1234".to_owned()), true, true)), "settled, and reported early");
    assert!(known.windows(2).all(|w| w[0].1 <= w[1].1), "a settled plate stays settled");
    assert_eq!(sim.events.len(), 1);
    sim.tracker.take_events(12 * FPS6 + 60_000);
    assert!(sim.tracker.view(id).is_none(), "the car is gone");
    assert!(sim.tracker.view(NO_TRACK).is_none());
}

/// Two motorcycles without a readable plate, one after the other through the same place:
/// both are reported. (Live 2026-12-29: the second one was taken for the first.)
#[test]
fn next_vehicle_at_the_same_place_is_reported() {
    let run = |speed: f32| {
        let mut sim = Sim::new(TrackerConfig::default());
        let mut t = 0;
        for _ in 0..2 {
            for i in 0..8 {
                // the last box of the first one is where the second one starts
                let v = car_box(300.0 + speed * (i - 7) as f32, 380.0);
                sim.frame(t, &[obj(Some(vehicle(v, "motorcycle")), None)]);
                t += FPS6;
            }
            empty_frames(&mut sim, t, t + 2_500, FPS6);
            t += 2_500;
            if speed == 0.0 {
                continue;
            }
            for i in 0..8 {
                let v = car_box(300.0 + speed * i as f32, 380.0);
                sim.frame(t, &[obj(Some(vehicle(v, "motorcycle")), None)]);
                t += FPS6;
            }
            empty_frames(&mut sim, t, t + 9_000, FPS6);
            t += 9_000;
        }
        sim.finish(t + 4_000);
        sim.events.len()
    };
    assert_eq!(run(25.0), 4, "four vehicles drove through");
    assert_eq!(run(0.0), 1, "one that stood still and was hidden for a moment");
}

/// The second vehicle starts where the first was a moment ago, and both are then in view.
#[test]
fn vehicles_seen_side_by_side_are_two() {
    let mut sim = Sim::new(TrackerConfig::default());
    let mut t = 0;
    let mut show = |sim: &mut Sim, xs: &[f32]| {
        let o: Vec<_> = xs.iter().map(|&x| obj(Some(vehicle(car_box(x, 380.0), "car")), None)).collect();
        sim.frame(t, &o);
        t += FPS6;
    };
    for _ in 0..8 {
        show(&mut sim, &[300.0]);
    }
    for _ in 0..8 {
        show(&mut sim, &[300.0, 900.0]);
    }
    sim.finish(20_000);
    assert_eq!(sim.events.len(), 2);
}

/// A car disappears and a motorcycle turns up beside its place: two events, not one.
#[test]
fn another_type_does_not_continue_a_track() {
    let mut sim = Sim::new(TrackerConfig::default());
    let mut t = 0;
    for _ in 0..6 {
        sim.frame(t, &[obj(Some(vehicle(car_box(500.0, 380.0), "car")), None)]);
        t += FPS6;
    }
    for _ in 0..6 {
        sim.frame(t, &[obj(Some(vehicle(car_box(640.0, 380.0), "motorcycle")), None)]);
        t += FPS6;
    }
    sim.finish(t + 4_000);
    assert_eq!(sim.events.len(), 2);
}

/// The detector changes its mind about one vehicle at the same place: still one event.
#[test]
fn a_changed_type_at_the_same_place_is_one_vehicle() {
    let mut sim = Sim::new(TrackerConfig::default());
    for (i, class) in ["car", "car", "car", "tempo", "car", "tempo", "car"].into_iter().enumerate() {
        sim.frame(i as i64 * FPS6, &[obj(Some(vehicle(car_box(500.0 + 10.0 * i as f32, 380.0), class)), None)]);
    }
    sim.finish(8_000);
    assert_eq!(sim.events.len(), 1);
}

/// In a queue one vehicle is hidden and the next one shows up most of a length further back.
#[test]
fn the_vehicle_behind_a_hidden_one_is_reported() {
    let mut sim = Sim::new(TrackerConfig::default());
    let mut t = 0;
    for _ in 0..6 {
        sim.frame(t, &[obj(Some(vehicle(car_box(900.0, 380.0), "car")), None)]);
        t += FPS6;
    }
    empty_frames(&mut sim, t, t + 3 * FPS6, FPS6);
    t += 3 * FPS6;
    let w = car_box(0.0, 0.0).w();
    for _ in 0..6 {
        sim.frame(t, &[obj(Some(vehicle(car_box(900.0 - 0.9 * w, 380.0), "car")), None)]);
        t += FPS6;
    }
    sim.finish(t + 4_000);
    assert_eq!(sim.events.len(), 2);
}

/// A fast motorcycle that is called a bicycle for a moment stays one vehicle.
#[test]
fn motorcycle_called_bicycle_is_one_vehicle() {
    let mut sim = Sim::new(TrackerConfig::default());
    let w = car_box(0.0, 0.0).w();
    for (i, class) in ["motorcycle", "motorcycle", "motorcycle", "bicycle", "bicycle", "motorcycle"].into_iter().enumerate() {
        sim.frame(i as i64 * FPS6, &[obj(Some(vehicle(car_box(200.0 + 0.7 * w * i as f32, 380.0), class)), None)]);
    }
    sim.finish(8_000);
    assert_eq!(sim.events.len(), 1);
}

/// With everything saved, each number is in an event or on the check list with its reason.
#[test]
fn every_number_is_accounted_for() {
    let cfg = TrackerConfig { single_hit_conf: 0.0, ..TrackerConfig::default() };
    let mut t = Tracker::new(cfg);
    let (mut saved, mut skipped) = (Vec::new(), Vec::new());
    let car = |x: f32| vehicle(car_box(x, 380.0), "car");
    for i in 0..200_i64 {
        let ts = i * FPS6;
        // one parked car that is hidden now and then, one glimpse every 20 pictures
        let mut v = if i % 40 < 28 { vec![car(300.0)] } else { vec![] };
        if i % 20 == 3 {
            v.push(car(1_300.0));
        }
        t.update(ts, 1920, 1080, &v, &[]);
        saved.extend(t.take_events(ts).into_iter().map(|e| e.track_id));
        skipped.extend(t.take_skipped());
    }
    saved.extend(t.flush(60_000).into_iter().map(|e| e.track_id));
    skipped.extend(t.take_skipped());
    assert!(skipped.iter().all(|(_, why)| matches!(why, SkipReason::Repeat(of) if saved.contains(of))), "{skipped:?}");
    let mut all: Vec<u64> = saved.iter().copied().chain(skipped.iter().map(|(e, _)| e.track_id)).collect();
    all.sort_unstable();
    assert_eq!(all, (1..t.next_id()).collect::<Vec<_>>());
    assert!(!skipped.is_empty() && saved.len() > 5);
}

/// The scooter's plate is first read as that of the auto behind it: both vehicles are reported.
#[test]
fn a_neighbours_plate_does_not_hide_a_vehicle() {
    for front in ["motorcycle", "car"] {
        let mut sim = Sim::new(TrackerConfig::default());
        let behind = car_box(700.0, 300.0);
        let mine = car_box(300.0, 500.0);
        let read = |b: &BBox| Some(plate(plate_in(b), 0.8, "DL10AA1366", 0.95));
        let mut t = 0;
        for i in 0..24 {
            let auto = obj(Some(vehicle(behind, "auto_rickshaw")), if i < 6 { read(&behind) } else { None });
            let scooter = obj(Some(vehicle(mine, front)), if i >= 8 { read(&mine) } else { None });
            sim.frame(t, &[auto, scooter]);
            t += FPS6;
        }
        sim.finish(t + 4_000);
        assert_eq!(sim.events.len(), 2, "{front}");
    }
}

/// A vehicle can be saved in the first picture it is seen in, and only once.
#[test]
fn a_vehicle_is_known_at_first_sight() {
    let mut t = Tracker::new(TrackerConfig { single_hit_conf: 0.0, ..TrackerConfig::default() });
    let car = vehicle(car_box(300.0, 380.0), "car");
    let id = t.update(0, 1920, 1080, std::slice::from_ref(&car), &[]).vehicle_tracks[0];
    assert_eq!(t.glimpse(id).expect("known at once").vehicle_class, "car");
    t.update(FPS6, 1920, 1080, &[car], &[]);
    assert_eq!(t.flush(10_000).len(), 1);
    assert!(t.glimpse(id).is_none());
}

/// A plate first seen inside the box of the car beside its own (that one was not detected
/// yet) goes to its own car as soon as that is seen and the other box no longer holds it.
#[test]
fn a_plate_goes_to_the_vehicle_around_it() {
    let mut t = Tracker::new(TrackerConfig::default());
    let middle = car_box(420.0, 400.0);
    let on_middle = |vehicle| PlateDet { bbox: plate_in(&middle), conf: 0.8, quality: 0.5, vehicle: Some(vehicle) };
    let mut right = 0;
    for i in 0..3 {
        right = t.update(i * FPS6, 1920, 1080, &[vehicle(car_box(500.0, 400.0), "car")], &[on_middle(0)]).vehicle_tracks[0];
    }
    let cars = [vehicle(car_box(560.0, 400.0), "car"), vehicle(middle, "car")];
    let a = t.update(3 * FPS6, 1920, 1080, &cars, &[on_middle(1)]);
    assert_eq!(a.vehicle_tracks[0], right);
    assert_eq!(a.plate_tracks[0], a.vehicle_tracks[1]);
}

/// The photo shows the whole vehicle, also when a cut-off view is larger and has the better
/// read; the plate of that read is given as well.
#[test]
fn the_photo_shows_the_whole_vehicle() {
    let mut t = Tracker::new(TrackerConfig::default());
    let mut out = Vec::new();
    let mut photo = Vec::new();
    for i in 0..5_i64 {
        let y = 900.0 - 60.0 * i as f32;
        let b = BBox::new(600.0, y, 900.0, (y + 300.0).min(1080.0));
        let p = PlateDet { bbox: BBox::new(700.0, y + 100.0, 780.0, y + 125.0), conf: 0.8, quality: 0.9 - 0.1 * i as f32, vehicle: Some(0) };
        let a = t.update(i * FPS6, 1920, 1080, &[vehicle(b, "car")], &[p]);
        photo.extend(a.photo_improved.iter().map(|_| i));
        t.add_reads(i * FPS6, &a, &[(0, PlateRead { text: "DL1CAB1234".into(), conf: 0.95, valid: true })]);
        out.extend(t.take_events(i * FPS6));
    }
    assert_eq!(out.len(), 1, "waits for the whole vehicle, then reports at once");
    let e = &out[0];
    assert!(e.whole_vehicle && e.is_photo && e.read_plate_bbox.is_some() && e.plate_bbox.is_some());
    assert!(e.vehicle_bbox.unwrap().y2 < 1080.0);
    assert_eq!(e.best_ts_ms, photo.last().unwrap() * FPS6);
}

/// Without a plate only clear vehicles are reported; with one, all are.
#[test]
fn unclear_vehicles_without_a_plate_are_left_out() {
    let run = |conf: f32, x: f32, frames: i64, read: bool| {
        let mut t = Tracker::new(TrackerConfig { no_plate_conf: 0.6, ..TrackerConfig::default() });
        let b = car_box(x, 380.0);
        let v = VehicleDet { class_conf: conf, ..vehicle(b, "car") };
        for i in 0..frames {
            let p = PlateDet { bbox: plate_in(&b), conf: 0.8, quality: 0.8, vehicle: Some(0) };
            let a = t.update(i * FPS6, 1920, 1080, std::slice::from_ref(&v), if read { std::slice::from_ref(&p) } else { &[] });
            if read {
                t.add_reads(i * FPS6, &a, &[(0, PlateRead { text: "DL1CAB1234".into(), conf: 0.9, valid: true })]);
            }
        }
        (t.flush(60_000).len(), t.take_skipped().len())
    };
    assert_eq!(run(0.8, 300.0, 3, false), (1, 0), "clear and whole");
    assert_eq!(run(0.4, 300.0, 3, false), (0, 1), "unclear: on the check list");
    assert_eq!(run(0.8, 0.0, 3, false), (0, 1), "a glimpse at the edge");
    assert_eq!(run(0.8, 0.0, 12, false), (1, 0), "at the edge, but long enough");
    assert_eq!(run(0.4, 0.0, 3, true).0, 1, "a plate is always reported");
}
