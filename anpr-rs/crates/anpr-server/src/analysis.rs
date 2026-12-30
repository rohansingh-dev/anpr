//! What turns the pictures of one camera into vehicles and events: motion gate -> detection
//! and false-positive gates -> tracker -> OCR where it still helps -> confirmation ->
//! evidence, database, live messages and webhooks.
//!
//! Used by the camera threads (`worker.rs`: the server reads the stream itself) and by
//! pictures sent to the API one after another (`live.rs`), so both give the same results.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use anpr_camera::{MotionGate, VideoFrame};
use anpr_core::gate::{self, ConfirmInput, PlateStatus, ReadStatus};
use anpr_core::imageops::{crop, decode_image, encode_jpeg};
use anpr_core::{BBox, Frame, FrameObs, GateConfig, RgbImage, SiteState};
use anpr_store::EventRecord;
use anpr_track::{FrameAssoc, PlateDet, PlateRead, SkipReason, Tracker, VehicleDet, VehicleEvent, VoteResult};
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

/// The event of a vehicle still in view.
struct OpenEvent {
    id: String,
    /// Plate it was last written with, and the time of the picture.
    plate: Option<String>,
    at_ms: i64,
    /// Its photo shows the whole vehicle.
    whole: bool,
}

struct Unsure {
    id: String,
    first_seen_ms: i64,
    last_seen_ms: i64,
}

/// The pictures kept of one vehicle.
struct Shots {
    read: Option<Picture>,
    photo: Option<Picture>,
}

impl Shots {
    /// The picture for the event, and the one with its plate when that is another.
    fn of(self, ev: &VehicleEvent, last: Option<Picture>) -> (Option<Picture>, Option<Picture>) {
        if ev.is_photo { (self.photo.or(last), self.read.filter(|_| ev.read_plate_bbox.is_some())) } else { (self.read.or(last), None) }
    }
}

/// What is remembered about one track beyond what the tracker knows.
#[derive(Clone, Default)]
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
    /// Jobs not done yet.
    waiting: Arc<AtomicUsize>,
    tx: Option<std::sync::mpsc::Sender<Box<dyn FnOnce() + Send>>>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl EventWriter {
    fn new(camera: &str) -> Self {
        let (tx, rx) = std::sync::mpsc::channel::<Box<dyn FnOnce() + Send>>();
        let waiting = Arc::new(AtomicUsize::new(0));
        let left = waiting.clone();
        let thread = std::thread::Builder::new()
            .name(format!("anpr-save-{camera}"))
            .spawn(move || {
                for job in rx {
                    job();
                    left.fetch_sub(1, Ordering::Relaxed);
                }
            })
            .inspect_err(|e| tracing::error!(camera, "event writer thread not started: {e}"))
            .ok();
        Self { waiting, tx: thread.as_ref().map(|_| tx), thread }
    }

    /// Runs `job` on the writer thread, or here when there is none.
    fn run(&self, job: Box<dyn FnOnce() + Send>) {
        match &self.tx {
            Some(tx) => {
                self.waiting.fetch_add(1, Ordering::Relaxed);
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
    /// Best photo of each vehicle; `evidence` is the picture its plate was read best in.
    photos: HashMap<u64, Picture>,
    /// Vehicles saved at first sight and not finished yet, by track.
    open: HashMap<u64, OpenEvent>,
    /// Finished events whose plate was not certain, by track: a later, certain sighting takes their place.
    unsure: HashMap<u64, Unsure>,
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

/// Where the vehicle numbers of a camera go on after a restart.
pub fn first_number(state: &AppState, camera: &str) -> u64 {
    state.store.next_vehicle_number(camera).unwrap_or_else(|e| {
        tracing::error!(camera, "vehicle numbers start at 1 again: {e:#}");
        1
    })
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
        let first_track = first_number(&state, &spec.id);
        let mut me = Self::new(state, spec, label, false, keep_preview, first_track, stats, preview);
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
            photos: HashMap::new(),
            open: HashMap::new(),
            unsure: HashMap::new(),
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
        // Half-decoded video must not be read, saved or shown.
        if Frame::new(vf.width, vf.height, &vf.data).is_ok_and(|f| anpr_core::imageops::looks_damaged(&f)) {
            tracing::debug!(camera = %self.spec.id, "damaged picture skipped");
            return Ok(Seen::Still);
        }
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
        self.note_skipped();
        self.save_in_view();
        // Tracks that ended without an event; each one holds a whole picture.
        let tracker = &self.tracker;
        self.tracks.retain(|tid, _| tracker.view(*tid).is_some());
        self.evidence.retain(|tid, _| tracker.view(*tid).is_some());
        self.photos.retain(|tid, _| tracker.view(*tid).is_some_and(|v| !v.reported));
        given
    }

    /// Ends every track and returns the events that were still open.
    pub fn flush(&mut self, now_ms: i64) -> Vec<Value> {
        let events = self.tracker.flush(now_ms);
        let given = self.give(events);
        self.note_skipped();
        self.drop_unfinished();
        given
    }

    /// Cameras: saves each vehicle as soon as its plate is confirmed (one without a confirmed
    /// plate is saved when it is finished), and again when more is known. Its event is replaced by the final one when the vehicle is finished; nobody
    /// is notified before that, only the dashboard shows it.
    fn save_in_view(&mut self) {
        let Some(writer) = self.writer.as_ref().filter(|_| self.save) else { return };
        // Finished vehicles come first: each waiting job holds a whole picture.
        if writer.waiting.load(Ordering::Relaxed) > MAX_WAITING {
            self.drop_unfinished();
            return;
        }
        let mut ids: Vec<u64> = self.evidence.keys().copied().collect();
        ids.sort_unstable();
        for tid in ids {
            // One that takes the place of a saved vehicle does so when it is finished.
            let Some(ev) = self.tracker.glimpse(tid).filter(|ev| ev.same_as.is_none()) else { continue };
            let plate = ev.plate.as_ref().map(|p| p.text.clone()).filter(|t| !t.is_empty());
            let same = |o: &OpenEvent| (o.plate == plate || plate.is_none()) && (o.whole || !ev.whole_vehicle);
            if self.open.get(&tid).is_some_and(|o| same(o) || ev.last_seen_ms - o.at_ms < 1_000) {
                continue;
            }
            let notes = self.tracks.get(&tid).cloned().unwrap_or_default();
            let linked = notes.linked || ev.vehicle_bbox.is_some();
            if !self.open.contains_key(&tid) && self.verdict(ev.plate.as_ref(), &notes, linked).0 != PlateStatus::Confirmed {
                continue;
            }
            let pic = Shots { read: self.evidence.get(&tid).cloned(), photo: self.photos.get(&tid).cloned() }.of(&ev, None);
            let id = self.open.get(&tid).map_or_else(new_event_id, |o| o.id.clone());
            self.open.insert(tid, OpenEvent { id, plate, at_ms: ev.last_seen_ms, whole: ev.whole_vehicle });
            if let Err(e) = self.emit(&ev, &notes, pic, true) {
                tracing::warn!(camera = %self.spec.id, "vehicle in view not saved: {e:#}");
            }
        }
        self.drop_unfinished();
    }

    /// Takes back what was saved at first sight of a track that turned out to be a vehicle
    /// already saved (merged into it, or recognised by its plate).
    fn drop_unfinished(&mut self) {
        let tracker = &self.tracker;
        let gone: Vec<u64> = self.open.keys().copied().filter(|tid| tracker.view(*tid).is_none_or(|v| v.reported)).collect();
        for tid in gone {
            let (Some(open), Some(writer)) = (self.open.remove(&tid), &self.writer) else { continue };
            let (state, cam) = (self.state.clone(), self.spec.id.clone());
            writer.run(Box::new(move || match state.store.remove_event(&open.id) {
                Ok(_) => state.publish("seen", &cam, &json!({"id": open.id, "camera_id": cam, "removed": true})),
                Err(e) => tracing::warn!(camera = %cam, "repeated vehicle stays saved: {e:#}"),
            }));
        }
    }

    /// Vehicle numbers without an event go on a check list with a picture and the reason:
    /// `<data_dir>/unsaved/<day>/list.csv`. It is for whoever runs the server; nothing reads it.
    fn note_skipped(&mut self) {
        let skipped = self.tracker.take_skipped();
        let Some(writer) = self.writer.as_ref().filter(|_| self.save) else { return };
        for (ev, why) in skipped {
            let (why, of) = match why {
                SkipReason::Repeat(of) => ("repeat", of.to_string()),
                SkipReason::Unqualified if ev.vehicle_bbox.is_none() => ("no_vehicle", String::new()),
                SkipReason::Unqualified => ("left_out", String::new()),
            };
            let kept = if ev.is_photo { &self.photos } else { &self.evidence };
            let pic = kept.get(&ev.track_id).cloned();
            let (dir, cam) = (self.state.cfg.data_dir().join("unsaved"), self.spec.id.clone());
            writer.run(Box::new(move || {
                if let Err(e) = write_skipped(&dir, &cam, &ev, why, &of, pic.as_ref()) {
                    tracing::warn!(camera = %cam, "check list of unsaved vehicles: {e:#}");
                }
            }));
        }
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
        for tid in &assoc.photo_improved {
            self.photos.insert(*tid, pic.clone());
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
            let pic = Shots { read: self.evidence.remove(&tid), photo: self.photos.remove(&tid) }.of(&ev, self.last.clone());
            let status = match self.emit(&ev, &notes, pic, false) {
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

    /// Makes the event of a finished vehicle, or of one still `in_view`; `None` for a track
    /// that was none.
    fn emit(&mut self, ev: &VehicleEvent, notes: &TrackNotes, (pic, read_pic): (Option<Picture>, Option<Picture>), in_view: bool) -> anyhow::Result<Option<(Value, PlateStatus)>> {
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
        let known = if in_view { self.open.get(&ev.track_id).map(|o| o.id.clone()) } else { self.open.remove(&ev.track_id).map(|o| o.id) };
        let before = ev.same_as.filter(|_| known.is_none() && !in_view).and_then(|of| Some((of, self.unsure.remove(&of)?)));
        let mut rec = EventRecord {
            id: known.or_else(|| before.as_ref().map(|(_, b)| b.id.clone())).unwrap_or_else(new_event_id),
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
                "whole_vehicle": ev.whole_vehicle,
                "first_seen_ms": ev.first_seen_ms,
                "last_seen_ms": ev.last_seen_ms,
                "emit_reason": ev.reason,
                "state_name": info.as_ref().and_then(|i| i.state_name),
                "plate_reads": ev.plate_reads,
            }),
            ..Default::default()
        };

        if in_view {
            rec.extra["in_view"] = json!(true);
            rec.extra["emit_reason"] = Value::Null;
        }
        if let Some((of, b)) = &before {
            rec.extra["track_id"] = json!(of);
            rec.extra["first_seen_ms"] = json!(b.first_seen_ms);
        }
        if self.save && !in_view && plate.is_some() && !confirmed {
            let window = self.state.cfg.stream.tracker.dedupe_window_ms;
            self.unsure.retain(|_, u| ev.last_seen_ms - u.last_seen_ms <= window * 4);
            self.unsure.insert(ev.track_id, Unsure { id: rec.id.clone(), first_seen_ms: ev.first_seen_ms, last_seen_ms: ev.last_seen_ms });
        }

        let plate_shot = read_pic.zip(ev.read_plate_bbox.as_ref().map(cb));
        let evidence = self.save && (confirmed || plate.is_none() || state.cfg.stream.save_unconfirmed_evidence);
        if let (true, Some(writer)) = (self.save, &self.writer) {
            // Camera: the answer is only counted, so it is given now; pictures, row and
            // messages follow on the writer thread.
            if rec.ts.is_empty() {
                rec.ts = chrono::DateTime::from_timestamp_millis(rec.ts_ms).map(|t| t.to_rfc3339_opts(chrono::SecondsFormat::Millis, true)).unwrap_or_default();
            }
            let payload = state.event_json(&rec);
            if !in_view {
                self.count_event(status, rec.ts_ms);
            }
            let (owner, plate_text) = (self.owner.clone(), plate.map(|p| p.text.clone()));
            let job_state = state.clone();
            writer.run(Box::new(move || {
                let state = job_state;
                let mut rec = rec;
                if let (Some(pic), Some(mut img), true) = (pic, img, evidence) {
                    if in_view {
                        save_crops(&state, &mut rec, &img, plate_shot);
                    } else {
                        save_pictures(&state, &mut rec, &pic, &mut img, plate_shot, plate_text.as_deref(), confirmed);
                    }
                }
                match state.store.replace_event_for(&owner, &mut rec) {
                    Ok(()) if in_view => state.publish("seen", &rec.camera_id, &state.event_json(&rec)),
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
            save_pictures(&state, &mut rec, pic, img, plate_shot, plate.map(|p| p.text.as_str()), confirmed);
        }
        let stored = if self.save {
            let stored = if before.is_some() { state.store.replace_event_for(&self.owner, &mut rec) } else { state.store.insert_event_for(&self.owner, &mut rec) };
            match stored {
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
fn new_event_id() -> String {
    format!("evt_{}", uuid::Uuid::new_v4().simple())
}

/// Vehicles still in view are not saved while more jobs than this wait for the disk.
const MAX_WAITING: usize = 6;

/// Days the check list of unsaved vehicles is kept.
const UNSAVED_DAYS: i64 = 7;

fn write_skipped(dir: &std::path::Path, cam: &str, ev: &VehicleEvent, why: &str, of: &str, pic: Option<&Picture>) -> anyhow::Result<()> {
    use std::io::Write;
    let time = chrono::DateTime::from_timestamp_millis(ev.best_ts_ms).unwrap_or_default().with_timezone(&chrono::Local);
    let day = dir.join(time.format("%Y-%m-%d").to_string());
    if !day.is_dir() {
        std::fs::create_dir_all(&day)?;
        let oldest = (time - chrono::Duration::days(UNSAVED_DAYS)).format("%Y-%m-%d").to_string();
        for old in std::fs::read_dir(dir)?.flatten() {
            let name = old.file_name().to_string_lossy().into_owned();
            if chrono::NaiveDate::parse_from_str(&name, "%Y-%m-%d").is_ok() && name < oldest {
                std::fs::remove_dir_all(old.path())?;
            }
        }
    }
    let mut file = String::new();
    if let (Some(pic), Some(b)) = (pic, ev.vehicle_bbox.or(ev.plate_bbox)) {
        let img = pic.open()?;
        if let Some(c) = crop(&img.view(), &cb(&b)) {
            file = format!("{cam}_{}_{why}.jpg", ev.track_id);
            std::fs::write(day.join(&file), encode_jpeg(&c.view(), 80)?)?;
        }
    }
    let list = day.join("list.csv");
    let fresh = !list.exists();
    let mut out = std::fs::OpenOptions::new().create(true).append(true).open(list)?;
    if fresh {
        writeln!(out, "time,camera_id,number,reason,saved_as,vehicle_type,confidence,pictures,plate,file")?;
    }
    let plate = ev.plate.as_ref().map_or("", |p| p.text.as_str());
    let line = format!("{},{cam},{},{why},{of},{},{:.2},{},{plate},{file}\n", time.format("%H:%M:%S"), ev.track_id, ev.vehicle_class, ev.vehicle_class_conf, ev.hits);
    out.write_all(line.as_bytes())?;
    Ok(())
}

fn keep_picture(state: &AppState, rec: &EventRecord, kind: &str, jpeg: anyhow::Result<Bytes>) -> Option<String> {
    let saved = jpeg.and_then(|j| state.store.save_evidence(&rec.camera_id, rec.ts_ms, &rec.id, kind, &j));
    saved.inspect_err(|e| tracing::warn!(camera = %rec.camera_id, "{kind} picture not saved: {e:#}")).ok()
}

/// The small pictures of the vehicle and its plate. `plate_shot`: the picture the plate was
/// read in and its place there, when that is not `img`.
fn save_crops(state: &AppState, rec: &mut EventRecord, img: &RgbImage, plate_shot: Option<(Picture, BBox)>) {
    let cfg = &state.cfg.stream;
    if !cfg.save_plate_crop {
        return;
    }
    let as_box = |b: [f32; 4]| BBox::new(b[0], b[1], b[2], b[3]);
    let (w, h) = (img.width as f32, img.height as f32);
    let near = |i: &RgbImage, b: BBox| crop(&i.view(), &b.expand(0.15, 0.25, i.width as f32, i.height as f32));
    let read = plate_shot.and_then(|(p, b)| near(&p.open().ok()?, b));
    if let Some(c) = read.or_else(|| near(img, as_box(rec.plate_bbox?))) {
        rec.plate_image = keep_picture(state, rec, "plate", encode_jpeg(&c.view(), 92).map(Bytes::from));
    }
    if let Some(c) = rec.vehicle_bbox.and_then(|b| crop(&img.view(), &as_box(b).expand(0.04, 0.04, w, h))) {
        rec.vehicle_image = keep_picture(state, rec, "vehicle", encode_jpeg(&c.view(), cfg.jpeg_quality).map(Bytes::from));
    }
}

fn save_pictures(state: &AppState, rec: &mut EventRecord, pic: &Picture, img: &mut RgbImage, plate_shot: Option<(Picture, BBox)>, plate: Option<&str>, confirmed: bool) {
    let cfg = &state.cfg.stream;
    let q = cfg.jpeg_quality;
    let as_box = |b: [f32; 4]| BBox::new(b[0], b[1], b[2], b[3]);
    let (vbox, pbox) = (rec.vehicle_bbox.map(as_box), rec.plate_bbox.map(as_box));
    save_crops(state, rec, img, plate_shot);
    // The two large pictures are compressed side by side.
    let clean = cfg.save_annotated.then(|| img.clone());
    let full = |i: &RgbImage| pic.jpeg(i, q);
    let mut annotated = None;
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
            track_id: rec.extra.get("track_id").and_then(Value::as_u64),
        };
        draw(img, &[found]);
        annotated = Some(&*img);
    }
    let (full, annotated) = match (&clean, annotated) {
        (Some(clean), Some(marked)) => std::thread::scope(|s| {
            let marked = s.spawn(|| encode_jpeg(&marked.view(), q).map(Bytes::from));
            (full(clean), Some(marked.join().unwrap_or_else(|_| Err(anyhow::anyhow!("encoder stopped")))))
        }),
        _ => (full(img), None),
    };
    rec.full_image = keep_picture(state, rec, "full", full);
    rec.annotated_image = annotated.and_then(|a| keep_picture(state, rec, "annotated", a));
}
