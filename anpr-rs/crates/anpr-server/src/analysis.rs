//! What turns the pictures of one camera into vehicles and events: motion gate -> detection
//! and false-positive gates -> tracker -> OCR where it still helps -> confirmation ->
//! evidence, database, live messages and webhooks.
//!
//! Used by the camera threads (`worker.rs`: the server reads the stream itself) and by
//! pictures sent to the API one after another (`live.rs`), so both give the same results.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::Instant;

use anpr_camera::{MotionGate, VideoFrame};
use anpr_core::gate::{self, ConfirmInput, PlateStatus, ReadStatus};
use anpr_core::imageops::{crop, decode_image, encode_jpeg};
use anpr_core::{BBox, Frame, FrameObs, GateConfig, RgbImage, SiteState};
use anpr_store::EventRecord;
use anpr_track::{FrameAssoc, PlateDet, PlateRead, Tracker, VehicleDet, VehicleEvent, VoteResult};
use axum::body::Bytes;
use parking_lot::Mutex;
use serde::Serialize;
use serde_json::{Value, json};

use crate::config::CameraSpec;
use crate::finding::{Finding, draw, pixels, short};
use crate::state::AppState;

/// Sent pictures above this size are compressed again before they are kept.
const MAX_PACKED: usize = 3_000_000;
/// The colour is looked at again when the vehicle box has grown by this factor.
const COLOR_AGAIN: f32 = 1.5;

/// A picture that is kept for a while: as it came from ffmpeg, or still compressed as it
/// was sent, which takes a tenth of the memory.
#[derive(Clone)]
pub enum Picture {
    Raw(VideoFrame),
    Packed(Bytes),
}

impl Picture {
    /// A sent picture; `pixels` are its decoded pixels.
    pub fn packed(sent: Bytes, pixels: &RgbImage) -> Self {
        if sent.len() > MAX_PACKED
            && let Ok(small) = encode_jpeg(&pixels.view(), 90)
        {
            return Self::Packed(small.into());
        }
        Self::Packed(sent)
    }

    pub fn open(&self) -> anyhow::Result<RgbImage> {
        match self {
            Self::Raw(f) => Ok(RgbImage { width: f.width, height: f.height, data: f.data.to_vec() }),
            Self::Packed(bytes) => decode_image(bytes),
        }
    }

    /// The picture as JPEG; one that was sent as JPEG is passed on unchanged.
    fn jpeg(&self, opened: &RgbImage, quality: u8) -> anyhow::Result<Bytes> {
        match self {
            Self::Packed(bytes) if is_jpeg(bytes) => Ok(bytes.clone()),
            _ => Ok(encode_jpeg(&opened.view(), quality)?.into()),
        }
    }
}

/// Last analysed picture with what was found in it, for whoever looks at the camera.
pub struct Preview {
    picture: Picture,
    findings: Vec<Finding>,
    /// Compressed once for all viewers: without and with boxes.
    jpegs: Mutex<[Option<Bytes>; 2]>,
}

/// The place where a camera leaves its last picture.
pub type LastPicture = Arc<Mutex<Option<Arc<Preview>>>>;

impl Preview {
    pub fn new(picture: Picture, findings: Vec<Finding>) -> Arc<Self> {
        Arc::new(Self { picture, findings, jpegs: Default::default() })
    }

    /// The JPEG if it is there already; making it is work like analysing a picture.
    pub fn ready(&self, boxes: bool) -> Option<Bytes> {
        self.jpegs.try_lock()?[usize::from(boxes)].clone()
    }

    pub fn jpeg(&self, boxes: bool) -> anyhow::Result<Bytes> {
        let mut jpegs = self.jpegs.lock();
        let ready = &mut jpegs[usize::from(boxes)];
        if ready.is_none() {
            *ready = Some(match &self.picture {
                Picture::Packed(sent) if !boxes && is_jpeg(sent) => sent.clone(),
                picture => {
                    let mut img = picture.open()?;
                    if boxes {
                        draw(&mut img, &self.findings);
                    }
                    encode_jpeg(&img.view(), 80)?.into()
                }
            });
        }
        Ok(ready.clone().unwrap_or_default())
    }
}

fn is_jpeg(bytes: &[u8]) -> bool {
    bytes.starts_with(&[0xff, 0xd8, 0xff])
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct WorkerStats {
    pub frames: u64,
    pub analysed: u64,
    pub events: u64,
    pub confirmed: u64,
    pub unconfirmed: u64,
    pub rejected_candidates: u64,
    pub last_event_ms: Option<i64>,
    pub avg_analyse_ms: f32,
}

/// What is remembered about one track beyond what the tracker knows.
#[derive(Default)]
struct TrackNotes {
    reads: Vec<(String, f32, bool)>,
    best_verifier: f32,
    linked: bool,
    /// First / latest plate box of the track (static-texture test).
    first_plate: Option<BBox>,
    last_plate: Option<BBox>,
    /// Colour, and the size of the vehicle box it was seen in.
    color: Option<(String, f32)>,
    /// Plate, score and verdict of the event this track has given.
    given: Option<(String, f32, PlateStatus)>,
}

/// What was seen in one analysed picture.
pub struct Look {
    pub findings: Vec<Finding>,
    pub detect_ms: f32,
    pub ocr_ms: f32,
}

/// What became of a picture.
pub enum Seen {
    Analysed(Look),
    /// Nothing moved, so it was not analysed.
    Still,
    /// It should have been analysed but was not allowed to.
    NotAllowed,
}

/// Writes events of a camera (pictures, database row, live messages) on its own thread,
/// in order, so the analysis thread never waits for JPEG encoding or the disk.
struct EventWriter {
    tx: Option<std::sync::mpsc::Sender<Box<dyn FnOnce() + Send>>>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl EventWriter {
    fn new(camera: &str) -> Self {
        let (tx, rx) = std::sync::mpsc::channel::<Box<dyn FnOnce() + Send>>();
        let thread = std::thread::Builder::new()
            .name(format!("anpr-save-{camera}"))
            .spawn(move || {
                for job in rx {
                    job();
                }
            })
            .inspect_err(|e| tracing::error!(camera, "event writer thread not started: {e}"))
            .ok();
        Self { tx: thread.as_ref().map(|_| tx), thread }
    }

    /// Runs `job` on the writer thread, or here when there is none.
    fn run(&self, job: Box<dyn FnOnce() + Send>) {
        match &self.tx {
            Some(tx) => {
                if let Err(e) = tx.send(job) {
                    (e.0)();
                }
            }
            None => job(),
        }
    }
}

impl Drop for EventWriter {
    /// Waits until every queued event is written (camera stopping).
    fn drop(&mut self) {
        self.tx.take();
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

pub struct CameraAnalysis {
    state: Arc<AppState>,
    pub spec: CameraSpec,
    /// Company the camera belongs to; empty = the operator.
    owner: String,
    /// Store events with their pictures and announce them; `false`: only return them.
    pub save: bool,
    /// Look at vehicle colours in every picture, not only for events.
    colors: bool,
    /// Keep the last picture for a preview.
    keep_preview: bool,
    /// Camera name in the metrics.
    label: String,
    gate: GateConfig,
    motion: MotionGate,
    tracker: Tracker,
    site: SiteState,
    tracks: HashMap<u64, TrackNotes>,
    evidence: HashMap<u64, Picture>,
    last: Option<Picture>,
    stats: Arc<Mutex<WorkerStats>>,
    preview: LastPicture,
    /// Cameras only (`for_camera`): events are written off the analysis thread.
    writer: Option<EventWriter>,
}

pub fn gate_for(spec: &CameraSpec, base: &GateConfig) -> GateConfig {
    let mut g = base.clone();
    if let Some(v) = spec.require_vehicle {
        g.require_vehicle = v;
    }
    if let Some(v) = spec.min_motion {
        g.min_motion = v;
    }
    if let Some(v) = spec.static_zones {
        g.static_zones = v;
    }
    g
}

pub fn roi_px(roi: Option<[f32; 4]>, w: u32, h: u32) -> Option<BBox> {
    roi.map(|r| BBox::from_norm(r, w, h)).filter(|b| b.w() >= 32.0 && b.h() >= 32.0)
}

fn tb(b: &BBox) -> anpr_track::BBox {
    anpr_track::BBox { x1: b.x1, y1: b.y1, x2: b.x2, y2: b.y2 }
}
fn cb(b: &anpr_track::BBox) -> BBox {
    BBox::new(b.x1, b.y1, b.x2, b.y2)
}

impl CameraAnalysis {
    /// For a camera the server reads itself.
    pub fn for_camera(state: Arc<AppState>, spec: CameraSpec, stats: Arc<Mutex<WorkerStats>>, preview: LastPicture) -> Self {
        let keep_preview = state.cfg.stream.preview;
        let label = spec.id.clone();
        let writer = EventWriter::new(&spec.id);
        let mut me = Self::new(state, spec, label, false, keep_preview, 1, stats, preview);
        me.writer = Some(writer);
        me
    }

    /// For pictures sent to the API. The metrics count them per company, not per camera:
    /// callers choose the camera names, and a name in the metrics is never forgotten.
    /// `first_track`: number of the first vehicle, so that callers never see one twice.
    pub fn for_live(state: Arc<AppState>, spec: CameraSpec, first_track: u64, stats: Arc<Mutex<WorkerStats>>, preview: LastPicture) -> Self {
        let label = match state.directory.owner_of(&spec.id) {
            Some(m) => format!("{}.live", m.id()),
            None => "live".into(),
        };
        Self::new(state, spec, label, true, true, first_track, stats, preview)
    }

    #[allow(clippy::too_many_arguments)]
    fn new(
        state: Arc<AppState>,
        spec: CameraSpec,
        label: String,
        colors: bool,
        keep_preview: bool,
        first_track: u64,
        stats: Arc<Mutex<WorkerStats>>,
        preview: LastPicture,
    ) -> Self {
        Self {
            owner: state.directory.owner_of(&spec.id).map(|m| m.id()).unwrap_or_default(),
            save: true,
            colors,
            keep_preview,
            label,
            gate: gate_for(&spec, &state.cfg.gate),
            motion: MotionGate::new(spec.motion.clone().unwrap_or_else(|| state.cfg.stream.motion.clone())),
            tracker: Tracker::new(state.cfg.stream.tracker.clone()).numbered_from(first_track),
            site: SiteState::new(state.cfg.static_zones.clone()),
            tracks: HashMap::new(),
            evidence: HashMap::new(),
            last: None,
            stats,
            preview,
            writer: None,
            spec,
            state,
        }
    }

    /// Takes the next picture. `allowed` is asked once something has moved in it.
    pub fn picture(&mut self, vf: &VideoFrame, pic: Picture, allowed: impl FnOnce() -> bool) -> anyhow::Result<Seen> {
        self.state.metrics.frames.with_label_values(&[self.label.as_str()]).inc();
        self.stats.lock().frames += 1;
        let (moved, _score) = self.motion.check(vf, self.spec.roi);
        let seen = if !moved {
            Ok(Seen::Still)
        } else if !allowed() {
            Ok(Seen::NotAllowed)
        } else {
            self.analyse(vf, &pic).map(Seen::Analysed)
        };
        self.last = Some(pic);
        seen
    }

    /// The number the next vehicle will get.
    pub fn next_track(&self) -> u64 {
        self.tracker.next_id()
    }

    /// Events of the vehicles that are finished at `now_ms`. Call it after every picture,
    /// and now and then while none arrive.
    pub fn finished(&mut self, now_ms: i64) -> Vec<Value> {
        let events = self.tracker.take_events(now_ms);
        let given = self.give(events);
        // Tracks that ended without an event; each one holds a whole picture.
        let tracker = &self.tracker;
        self.tracks.retain(|tid, _| tracker.view(*tid).is_some());
        self.evidence.retain(|tid, _| tracker.view(*tid).is_some());
        given
    }

    /// Ends every track and returns the events that were still open.
    pub fn flush(&mut self, now_ms: i64) -> Vec<Value> {
        let events = self.tracker.flush(now_ms);
        self.give(events)
    }

    fn analyse(&mut self, vf: &VideoFrame, pic: &Picture) -> anyhow::Result<Look> {
        let t0 = Instant::now();
        let state = self.state.clone();
        let frame = Frame::new(vf.width, vf.height, &vf.data)?;
        let roi = roi_px(self.spec.roi, vf.width, vf.height);
        let obs = state.analyzer.observe_full(&frame, roi, &self.gate, Some((&mut self.site, vf.ts_ms)), None, None, self.spec.detect_mode)?;
        state.metrics.stage_seconds.with_label_values(&["detect"]).observe(obs.detect_ms as f64 / 1000.0);
        state.metrics.stage_seconds.with_label_values(&["verify"]).observe(obs.verify_ms as f64 / 1000.0);
        state.metrics.analysed.with_label_values(&[self.label.as_str()]).inc();

        let vehicles: Vec<VehicleDet> = obs
            .vehicles
            .iter()
            .map(|v| VehicleDet { bbox: tb(&v.bbox), conf: v.conf, class_name: v.vehicle_type.clone(), class_conf: v.type_conf.unwrap_or(v.conf), color: None })
            .collect();
        let mut plate_obs_idx = Vec::new();
        let mut plates: Vec<PlateDet> = Vec::new();
        let mut rejected = 0u64;
        for (i, p) in obs.plates.iter().enumerate() {
            match p.reject {
                Some(r) => {
                    rejected += 1;
                    state.metrics.plates_rejected.with_label_values(&[r.as_str()]).inc();
                }
                None => {
                    plate_obs_idx.push(i);
                    plates.push(PlateDet { bbox: tb(&p.bbox), conf: p.conf, quality: p.quality, vehicle: p.vehicle });
                }
            }
        }
        let assoc = self.tracker.update(vf.ts_ms, vf.width, vf.height, &vehicles, &plates);
        for (k, tid) in assoc.plate_tracks.iter().enumerate() {
            let p = &obs.plates[plate_obs_idx[k]];
            let e = self.tracks.entry(*tid).or_default();
            e.best_verifier = e.best_verifier.max(p.verifier.unwrap_or(1.0));
            e.linked |= p.vehicle.is_some();
            if e.first_plate.is_none() {
                e.first_plate = Some(p.bbox);
            }
            e.last_plate = Some(p.bbox);
        }
        for tid in &assoc.vehicle_tracks {
            self.tracks.entry(*tid).or_default().linked = true;
        }
        for tid in &assoc.evidence_improved {
            self.evidence.insert(*tid, pic.clone());
        }
        // OCR only where the tracker says it can still improve the vote
        let plan = self.tracker.plan_ocr(&assoc, &plates);
        let t_ocr = Instant::now();
        let mut reads: Vec<(usize, PlateRead)> = Vec::new();
        for idx in plan {
            let pbox = &obs.plates[plate_obs_idx[idx]].bbox;
            if let Some(r) = state.analyzer.read_plate(&frame, pbox, &self.gate)? {
                if r.text.is_empty() {
                    continue;
                }
                let accepted = r.status == ReadStatus::Read;
                if let Some(tid) = assoc.plate_tracks.get(idx) {
                    self.tracks.entry(*tid).or_default().reads.push((r.text.clone(), r.conf, accepted));
                }
                // uncertain reads still count, but as invalid (low weight) votes
                reads.push((idx, PlateRead { text: r.text, conf: if accepted { r.conf } else { r.conf.min(0.45) }, valid: accepted && r.valid }));
            }
        }
        let ocr = t_ocr.elapsed();
        if !reads.is_empty() {
            state.metrics.stage_seconds.with_label_values(&["ocr"]).observe(ocr.as_secs_f64());
        }
        for tid in self.tracker.add_reads(vf.ts_ms, &assoc, &reads) {
            self.evidence.insert(tid, pic.clone());
        }
        let findings = if self.keep_preview { self.findings(&frame, &obs, &plate_obs_idx, &assoc) } else { Vec::new() };
        if self.keep_preview {
            *self.preview.lock() = Some(Preview::new(pic.clone(), findings.clone()));
        }
        let ms = t0.elapsed().as_secs_f32() * 1000.0;
        let mut st = self.stats.lock();
        st.analysed += 1;
        st.rejected_candidates += rejected;
        st.avg_analyse_ms = if st.analysed == 1 { ms } else { st.avg_analyse_ms * 0.95 + ms * 0.05 };
        Ok(Look { findings, detect_ms: obs.detect_ms + obs.verify_ms, ocr_ms: ocr.as_secs_f32() * 1000.0 })
    }

    /// The vehicles in this picture with everything known about them so far.
    fn findings(&mut self, frame: &Frame<'_>, obs: &FrameObs, plate_obs_idx: &[usize], assoc: &FrameAssoc) -> Vec<Finding> {
        let (w, h) = (frame.width, frame.height);
        // The best plate box of each track in this picture.
        let mut plate_of: HashMap<u64, usize> = HashMap::new();
        for (k, &tid) in assoc.plate_tracks.iter().enumerate() {
            let i = plate_obs_idx[k];
            if tid != anpr_track::NO_TRACK && plate_of.get(&tid).is_none_or(|&j| obs.plates[i].conf > obs.plates[j].conf) {
                plate_of.insert(tid, i);
            }
        }
        let mut out = Vec::with_capacity(obs.vehicles.len());
        let mut listed: HashSet<u64> = HashSet::new();
        for (v, &tid) in obs.vehicles.iter().zip(&assoc.vehicle_tracks) {
            if tid == anpr_track::NO_TRACK || !listed.insert(tid) {
                continue;
            }
            let plate_box = plate_of.get(&tid).map(|&i| obs.plates[i].bbox);
            let color = if self.colors { self.color_of(frame, tid, &v.bbox, plate_box.as_ref()) } else { None };
            // The class of the whole track does not flicker like that of a single picture.
            let class = self.tracker.view(tid).and_then(|t| t.vehicle_class).map(|(c, conf)| (c.to_string(), conf));
            let (vehicle, conf) = class.unwrap_or_else(|| (v.vehicle_type.clone(), v.type_conf.unwrap_or(v.conf)));
            out.push(self.finding(tid, vehicle, Some(conf), color, Some(pixels(&v.bbox, w, h)), plate_box.map(|b| pixels(&b, w, h))));
        }
        // Plates without a vehicle around them (close-up cameras).
        let mut alone: Vec<(u64, usize)> = plate_of.into_iter().filter(|(tid, _)| !listed.contains(tid)).collect();
        alone.sort_unstable();
        for (tid, i) in alone {
            let (vehicle, conf) = match self.tracker.view(tid).and_then(|t| t.vehicle_class) {
                Some((c, conf)) => (c.to_string(), Some(conf)),
                None => ("unknown".to_string(), None),
            };
            out.push(self.finding(tid, vehicle, conf, None, None, Some(pixels(&obs.plates[i].bbox, w, h))));
        }
        out
    }

    fn finding(&self, tid: u64, vehicle: String, conf: Option<f32>, color: Option<String>, vehicle_box: Option<[i32; 4]>, plate_box: Option<[i32; 4]>) -> Finding {
        let (plate, status) = self.known_plate(tid, plate_box.is_some());
        let info = plate.as_ref().map(|(t, _)| anpr_plate::parse(t));
        Finding {
            confidence: plate.as_ref().map(|(_, c)| short(*c)),
            plate: plate.map(|(t, _)| t),
            status,
            state: info.as_ref().and_then(|i| i.state_code.clone()),
            state_name: info.as_ref().and_then(|i| i.state_name),
            plate_box,
            vehicle,
            vehicle_confidence: conf.map(short),
            color,
            vehicle_box,
            track_id: Some(tid),
        }
    }

    /// The plate of a track as far as it is known. `confirmed` is only said by the same rule
    /// that decides about events, so a label never promises more than the event will.
    fn known_plate(&self, tid: u64, in_view: bool) -> (Option<(String, f32)>, &'static str) {
        let notes = self.tracks.get(&tid);
        if let Some((text, score, status)) = notes.and_then(|n| n.given.as_ref()) {
            return (Some((text.clone(), *score)), if *status == PlateStatus::Confirmed { "confirmed" } else { "reading" });
        }
        let view = self.tracker.view(tid);
        match view.and_then(|v| v.plate).filter(|p| !p.text.is_empty()) {
            Some(p) => {
                let settled = view.is_some_and(|v| v.confident)
                    && notes.is_some_and(|n| self.verdict(Some(p), n, n.linked).0 == PlateStatus::Confirmed);
                (Some((p.text.clone(), p.score)), if settled { "confirmed" } else { "reading" })
            }
            None => (None, if in_view { "reading" } else { "none" }),
        }
    }

    /// The vehicle's colour, looked at when the track is new and again when it has come
    /// closer; plates and their surroundings do not count.
    fn color_of(&mut self, frame: &Frame<'_>, tid: u64, vehicle: &BBox, plate: Option<&BBox>) -> Option<String> {
        let area = vehicle.w() * vehicle.h();
        let notes = self.tracks.entry(tid).or_default();
        if notes.color.as_ref().is_none_or(|(_, seen)| area > seen * COLOR_AGAIN) {
            let plates: Vec<BBox> = plate.into_iter().copied().collect();
            notes.color = Some((self.state.analyzer.color(frame, vehicle, &plates).name, area));
        }
        notes.color.as_ref().map(|(name, _)| name.clone()).filter(|c| c != "unknown")
    }

    /// Whether the plate can be relied on, and what that is based on.
    fn verdict(&self, plate: Option<&VoteResult>, notes: &TrackNotes, vehicle: bool) -> (PlateStatus, ConfirmInput) {
        let (support, best_conf) = match plate {
            Some(p) => notes
                .reads
                .iter()
                .filter(|(t, _, ok)| *ok && anpr_plate::supports(t, &p.text))
                .fold((0usize, 0f32), |(n, c), (_, conf, _)| (n + 1, c.max(*conf))),
            None => (0, 0.0),
        };
        let input = ConfirmInput {
            has_text: plate.is_some(),
            vote_valid: plate.is_some_and(|p| p.valid),
            support,
            best_conf,
            best_verifier: if self.state.analyzer.has_verifier() { notes.best_verifier } else { 1.0 },
            linked_vehicle: vehicle,
            plate_moved: match (&notes.first_plate, &notes.last_plate) {
                (Some(a), Some(b)) => gate::plate_moved(a, b),
                _ => false,
            },
        };
        (gate::confirm(&input, &self.gate), input)
    }

    fn give(&mut self, events: Vec<VehicleEvent>) -> Vec<Value> {
        let mut out = Vec::with_capacity(events.len());
        for ev in events {
            let tid = ev.track_id;
            let notes = self.tracks.remove(&tid).unwrap_or_default();
            let pic = self.evidence.remove(&tid).or_else(|| self.last.clone());
            let status = match self.emit(&ev, &notes, pic) {
                Ok(Some((event, status))) => {
                    out.push(event);
                    status
                }
                Ok(None) => continue,
                Err(e) => {
                    tracing::warn!(camera = %self.spec.id, "event dropped: {e:#}");
                    continue;
                }
            };
            // An early event: the vehicle is still in view and keeps its plate.
            if self.tracker.view(tid).is_some() {
                let given = ev.plate.as_ref().map(|p| (p.text.clone(), p.score, status));
                self.tracks.insert(tid, TrackNotes { given, color: notes.color, linked: notes.linked, ..Default::default() });
            }
        }
        out
    }

    /// Makes the event of a finished vehicle; `None` for a track that was none.
    fn emit(&mut self, ev: &VehicleEvent, notes: &TrackNotes, pic: Option<Picture>) -> anyhow::Result<Option<(Value, PlateStatus)>> {
        let state = self.state.clone();
        let cam = self.spec.id.clone();
        let plate = ev.plate.as_ref().filter(|p| !p.text.is_empty());
        // plate-only tracks that never produced a read are noise, not vehicles
        if plate.is_none() && (ev.vehicle_class == "unknown" || ev.vehicle_bbox.is_none()) {
            return Ok(None);
        }
        let (status, ci) = self.verdict(plate, notes, notes.linked || ev.vehicle_bbox.is_some());
        let confirmed = status == PlateStatus::Confirmed;

        let mut img = pic.as_ref().and_then(|p| p.open().ok());
        let vbox = ev.vehicle_bbox.as_ref().map(cb);
        let pbox = ev.plate_bbox.as_ref().map(cb);
        let color = match (&img, &vbox) {
            (Some(i), Some(vb)) => Some(state.analyzer.color(&i.view(), vb, &pbox.into_iter().collect::<Vec<_>>())).filter(|c| c.name != "unknown"),
            _ => None,
        };
        let info = plate.map(|p| anpr_plate::parse(&p.text));
        let mut rec = EventRecord {
            id: format!("evt_{}", uuid::Uuid::new_v4().simple()),
            camera_id: cam.clone(),
            source: "live".into(),
            ts_ms: ev.best_ts_ms,
            plate_text: plate.map(|p| p.text.clone()),
            plate_raw: notes.reads.iter().max_by(|a, b| a.1.total_cmp(&b.1)).map(|r| r.0.clone()),
            plate_conf: plate.map(|p| p.score),
            plate_valid: plate.is_some_and(|p| p.valid),
            plate_format: info.as_ref().filter(|i| i.valid).and_then(|i| serde_json::to_value(i.format).ok()).and_then(|v| v.as_str().map(String::from)),
            state_code: info.as_ref().and_then(|i| i.state_code.clone()),
            vehicle_type: ev.vehicle_class.clone(),
            vehicle_type_conf: Some(ev.vehicle_class_conf),
            vehicle_color: color.as_ref().map(|c| c.name.clone()),
            vehicle_color_conf: color.as_ref().map(|c| c.share),
            direction: serde_json::to_value(ev.direction).ok().and_then(|v| v.as_str().map(String::from)),
            votes: plate.map_or(0, |p| p.support as u32),
            reads: plate.map_or(notes.reads.len() as u32, |p| p.total as u32),
            vehicle_bbox: vbox.map(|b| b.as_array()),
            plate_bbox: pbox.map(|b| b.as_array()),
            image_w: img.as_ref().map_or(0, |i| i.width),
            image_h: img.as_ref().map_or(0, |i| i.height),
            extra: json!({
                "plate_status": status.as_str(),
                "accepted_reads": ci.support,
                "verifier": if state.analyzer.has_verifier() { Some(notes.best_verifier) } else { None },
                "linked_vehicle": ci.linked_vehicle,
                "plate_moved": ci.plate_moved,
                "track_id": ev.track_id,
                "first_seen_ms": ev.first_seen_ms,
                "last_seen_ms": ev.last_seen_ms,
                "emit_reason": ev.reason,
                "state_name": info.as_ref().and_then(|i| i.state_name),
                "plate_reads": ev.plate_reads,
            }),
            ..Default::default()
        };

        let evidence = self.save && (confirmed || plate.is_none() || state.cfg.stream.save_unconfirmed_evidence);
        if let (true, Some(writer)) = (self.save, &self.writer) {
            // Camera: the answer is only counted, so it is given now; pictures, row and
            // messages follow on the writer thread.
            if rec.ts.is_empty() {
                rec.ts = chrono::DateTime::from_timestamp_millis(rec.ts_ms).map(|t| t.to_rfc3339_opts(chrono::SecondsFormat::Millis, true)).unwrap_or_default();
            }
            let payload = state.event_json(&rec);
            self.count_event(status, rec.ts_ms);
            let (owner, plate_text) = (self.owner.clone(), plate.map(|p| p.text.clone()));
            let job_state = state.clone();
            writer.run(Box::new(move || {
                let state = job_state;
                let mut rec = rec;
                if let (Some(pic), Some(mut img), true) = (pic, img, evidence) {
                    save_pictures(&state, &mut rec, &pic, &mut img, plate_text.as_deref(), confirmed);
                }
                match state.store.insert_event_for(&owner, &mut rec) {
                    Ok(()) => {
                        let payload = state.event_json(&rec);
                        announce(&state, &rec.camera_id, &payload, confirmed, !rec.watchlist_hits.is_empty());
                        tracing::info!(camera = %rec.camera_id, plate = ?rec.plate_text, status = status.as_str(), vehicle = %rec.vehicle_type, "event");
                    }
                    Err(e) => {
                        state.store.discard_pictures(&rec);
                        tracing::warn!(camera = %rec.camera_id, "event dropped: {e:#}");
                    }
                }
            }));
            return Ok(Some((payload, status)));
        }
        if let (Some(pic), Some(img), true) = (&pic, &mut img, evidence) {
            save_pictures(&state, &mut rec, pic, img, plate.map(|p| p.text.as_str()), confirmed);
        }
        let stored = if self.save {
            match state.store.insert_event_for(&self.owner, &mut rec) {
                Ok(()) => true,
                Err(e) => {
                    state.store.discard_pictures(&rec);
                    if !self.colors {
                        return Err(e);
                    }
                    // Whoever sent the picture still gets the vehicle in the answer.
                    tracing::error!(camera = %cam, "event could not be stored: {e:#}");
                    false
                }
            }
        } else {
            if let Some(text) = &rec.plate_text {
                rec.watchlist_hits = state.store.watch_check_for(&self.owner, text).unwrap_or_default();
            }
            false
        };
        if rec.ts.is_empty() {
            rec.ts = chrono::DateTime::from_timestamp_millis(rec.ts_ms).map(|t| t.to_rfc3339_opts(chrono::SecondsFormat::Millis, true)).unwrap_or_default();
        }
        self.count_event(status, rec.ts_ms);
        let payload = state.event_json(&rec);
        if stored {
            announce(&state, &cam, &payload, confirmed, !rec.watchlist_hits.is_empty());
        }
        tracing::info!(camera = %cam, plate = ?rec.plate_text, status = status.as_str(), vehicle = %rec.vehicle_type, "event");
        Ok(Some((payload, status)))
    }
}

impl CameraAnalysis {
    fn count_event(&self, status: PlateStatus, ts_ms: i64) {
        self.state.metrics.events.with_label_values(&[self.label.as_str(), status.as_str()]).inc();
        let mut st = self.stats.lock();
        st.events += 1;
        st.last_event_ms = Some(ts_ms);
        match status {
            PlateStatus::Confirmed => st.confirmed += 1,
            PlateStatus::Unconfirmed => st.unconfirmed += 1,
            PlateStatus::None => {}
        }
    }
}

/// Plates among events, for the usage counters.
pub fn plates_in(events: &[Value]) -> u32 {
    let n = events.iter().filter(|e| e.get("plate_status").and_then(Value::as_str) == Some("confirmed")).count();
    u32::try_from(n).unwrap_or(u32::MAX)
}

/// Live messages and webhooks for a stored event.
fn announce(state: &AppState, cam: &str, payload: &Value, confirmed: bool, watched: bool) {
    if !confirmed {
        state.publish("vehicle", cam, payload);
        return;
    }
    state.publish("plate", cam, payload);
    state.webhooks.enqueue("plate", cam, payload);
    if watched {
        state.publish("alert", cam, payload);
        state.webhooks.enqueue("alert", cam, payload);
    }
}

/// Saves the pictures of an event; one that cannot be written is left out. Draws on `img`.
fn save_pictures(state: &AppState, rec: &mut EventRecord, pic: &Picture, img: &mut RgbImage, plate: Option<&str>, confirmed: bool) {
    let cfg = &state.cfg.stream;
    let q = cfg.jpeg_quality;
    let as_box = |b: [f32; 4]| BBox::new(b[0], b[1], b[2], b[3]);
    let (vbox, pbox) = (rec.vehicle_bbox.map(as_box), rec.plate_bbox.map(as_box));
    let save = |rec: &EventRecord, kind: &str, jpeg: anyhow::Result<Bytes>| {
        let saved = jpeg.and_then(|j| state.store.save_evidence(&rec.camera_id, rec.ts_ms, &rec.id, kind, &j));
        saved.inspect_err(|e| tracing::warn!(camera = %rec.camera_id, "{kind} picture not saved: {e:#}")).ok()
    };
    rec.full_image = save(rec, "full", pic.jpeg(img, q));
    if cfg.save_plate_crop {
        let (w, h) = (img.width as f32, img.height as f32);
        if let Some(c) = pbox.and_then(|b| crop(&img.view(), &b.expand(0.15, 0.25, w, h))) {
            rec.plate_image = save(rec, "plate", encode_jpeg(&c.view(), 92).map(Bytes::from));
        }
        if let Some(c) = vbox.and_then(|b| crop(&img.view(), &b)) {
            rec.vehicle_image = save(rec, "vehicle", encode_jpeg(&c.view(), q).map(Bytes::from));
        }
    }
    if cfg.save_annotated {
        let (w, h) = (img.width, img.height);
        let found = Finding {
            plate: plate.map(String::from),
            status: if confirmed { "confirmed" } else { "reading" },
            confidence: None,
            state: None,
            state_name: None,
            plate_box: pbox.filter(|_| plate.is_some()).map(|b| pixels(&b, w, h)),
            vehicle: rec.vehicle_type.clone(),
            vehicle_confidence: None,
            color: rec.vehicle_color.clone(),
            vehicle_box: vbox.map(|b| pixels(&b, w, h)),
            track_id: None,
        };
        draw(img, &[found]);
        rec.annotated_image = save(rec, "annotated", encode_jpeg(&img.view(), q).map(Bytes::from));
    }
}
