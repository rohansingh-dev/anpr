//! Cameras the server reads itself: ffmpeg frames into [`CameraAnalysis`], one std thread
//! per camera; inference calls are synchronous (ORT sessions are shared).
//!
//! Their pictures wait for their turn like those sent to the API, and those of a company
//! count against its pictures of the day.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use anpr_camera::{CameraConfig, CameraHandle, CameraState, CameraStatus, DropCounter, VideoFrame};
use anpr_store::address_allowed;
use parking_lot::Mutex;
use serde_json::json;

use crate::access::{Charge, Member, Refusal};
use crate::analysis::{CameraAnalysis, LastPicture, Picture, Preview, Seen, WorkerStats, plates_in};
use crate::cameras::COMPANY_SIZE;
use crate::config::CameraSpec;
use crate::gate::Gate;
use crate::load::Slot;
use crate::state::AppState;

pub struct CameraWorker {
    pub spec: CameraSpec,
    stop: AtomicBool,
    thread: Mutex<Option<JoinHandle<()>>>,
    handle: Mutex<Option<CameraHandle>>,
    /// The way to a company's camera.
    gate: Option<Gate>,
    preview: LastPicture,
    pub stats: Arc<Mutex<WorkerStats>>,
    /// The company's pictures of the day are used up.
    paused: AtomicBool,
}

/// How ffmpeg reaches a camera: one of a company only through the gate, which has to stay
/// open as long as ffmpeg runs.
pub fn way_to(spec: &CameraSpec, state: &AppState) -> anyhow::Result<(CameraConfig, Option<Gate>)> {
    let mut cfg = camera_config(spec, state);
    let owner = state.directory.owner_of(&spec.id);
    cfg.fit = owner.is_some().then_some(COMPANY_SIZE);
    let gate = match owner {
        Some(m) if Gate::is_for(&spec.url) => {
            let gate = Gate::open(&spec.url, move |ip| address_allowed(ip, m.reach()))?;
            gate.apply(&mut cfg);
            Some(gate)
        }
        _ => None,
    };
    Ok((cfg, gate))
}

/// A camera that sends nothing for this long is connected again: every second without
/// pictures is vehicles missed.
const SILENT_MS: u64 = 4_000;

pub fn camera_config(spec: &CameraSpec, state: &AppState) -> CameraConfig {
    CameraConfig {
        id: spec.id.clone(),
        url: spec.url.clone(),
        fps: spec.fps.unwrap_or(state.cfg.stream.fps),
        width: spec.width,
        height: spec.height,
        rtsp_transport: spec.rtsp_transport.clone(),
        hwaccel: spec.hwaccel.clone(),
        ffmpeg_path: state.cfg.stream.ffmpeg_path.clone(),
        realtime: spec.realtime,
        loop_file: spec.loop_file,
        read_timeout_ms: SILENT_MS,
        connect_timeout_ms: 20_000,
        reconnect_initial_ms: 300,
        ..CameraConfig::default()
    }
}

/// Frames that may wait for analysis (about 2 s at 12 fps).
const FRAME_QUEUE: usize = 24;

impl CameraWorker {
    pub fn start(spec: CameraSpec, state: Arc<AppState>) -> anyhow::Result<Arc<Self>> {
        let (cfg, gate) = way_to(&spec, &state)?;
        let worker = Arc::new(Self {
            spec: spec.clone(),
            stop: AtomicBool::new(false),
            thread: Mutex::new(None),
            handle: Mutex::new(None),
            gate,
            preview: LastPicture::default(),
            stats: Arc::new(Mutex::new(WorkerStats::default())),
            paused: AtomicBool::new(false),
        });
        // Every frame is analysed in order; the queue absorbs the bursts when vehicles pass
        // (a fast vehicle may be in one frame only). Frames are dropped only when the queue
        // is full, and those drops show up in the camera's `frames_dropped`.
        let (tx, rx) = crossbeam_channel::bounded::<VideoFrame>(FRAME_QUEUE);
        let drops = DropCounter::new();
        let lost = drops.clone();
        let handle = CameraHandle::start_with_drop_counter(cfg, drops, move |f| {
            if tx.try_send(f).is_err() {
                lost.incr();
            }
        })?;
        *worker.handle.lock() = Some(handle);
        let w = worker.clone();
        let t = std::thread::Builder::new().name(format!("anpr-cam-{}", spec.id)).spawn(move || run(&w, &state, &rx))?;
        *worker.thread.lock() = Some(t);
        Ok(worker)
    }

    pub fn status(&self) -> Option<CameraStatus> {
        let mut status = self.handle.lock().as_ref().map(|h| h.status())?;
        if let Some(gate) = &self.gate {
            // ffmpeg only knows the gate; people want to read about their camera.
            status.last_error = status.last_error.map(|e| gate.explain(&e));
            if let CameraState::Failed { error } = &mut status.state {
                *error = gate.explain(error);
            }
        }
        Some(status)
    }

    /// Why pictures arrive but are not analysed.
    pub fn paused(&self) -> Option<&'static str> {
        self.paused.load(Ordering::Relaxed).then_some("daily_limit")
    }

    pub fn latest_frame(&self) -> Option<VideoFrame> {
        self.handle.lock().as_ref().and_then(|h| h.latest_frame())
    }

    /// The last analysed picture, or the latest one while nothing is analysed.
    pub fn last_picture(&self) -> Option<Arc<Preview>> {
        let last = self.preview.lock().clone();
        last.or_else(|| Some(Preview::new(Picture::Raw(self.latest_frame()?), Vec::new())))
    }

    /// Permission to analyse the next picture: one of the company's day, and a place.
    fn turn(&self, state: &AppState, owner: Option<&Arc<Member>>) -> Option<(Option<Charge>, Slot)> {
        let charge = owner.map(Member::charge).transpose();
        self.paused.store(matches!(charge, Err(Refusal::DailyLimit { .. })), Ordering::Relaxed);
        let charge = charge.ok()?;
        let slot = state.load.camera_slot(&owner.map(|m| m.id()).unwrap_or_default(), &self.stop)?;
        Some((charge, slot))
    }

    /// Stop ffmpeg + the analysis thread (flushes open tracks as events).
    pub fn stop(&self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(h) = self.handle.lock().take() {
            h.stop();
        }
        if let Some(t) = self.thread.lock().take() {
            let _ = t.join();
        }
    }
}

fn run(w: &CameraWorker, state: &Arc<AppState>, rx: &crossbeam_channel::Receiver<VideoFrame>) {
    let mut analysis = CameraAnalysis::for_camera(state.clone(), w.spec.clone(), w.stats.clone(), w.preview.clone());
    let mut last_state = String::new();
    let mut last_status_check: Option<Instant> = None;
    let cam = w.spec.id.as_str();
    let owner = state.directory.owner_of(cam);
    while !w.stop.load(Ordering::SeqCst) {
        if last_status_check.is_none_or(|t| t.elapsed() >= Duration::from_secs(2)) {
            last_status_check = Some(Instant::now());
            if let Some(st) = w.status() {
                let name = serde_json::to_value(&st.state).ok().and_then(|v| v.get("state").and_then(|s| s.as_str()).map(String::from)).unwrap_or_default();
                state.metrics.cameras_streaming.with_label_values(&[cam]).set(i64::from(name == "streaming"));
                if name != last_state {
                    last_state = name;
                    state.publish("camera", cam, &json!({"camera_id": cam, "status": st}));
                }
            }
        }
        match rx.recv_timeout(Duration::from_millis(500)) {
            Ok(first) => {
                let frame = first;
                let mut turn = None;
                let seen = analysis.picture(&frame, Picture::Raw(frame.clone()), || {
                    turn = w.turn(state, owner.as_ref());
                    turn.is_some()
                });
                let mut worked = 0.0;
                match seen {
                    Ok(Seen::Analysed(look)) => {
                        worked = look.detect_ms + look.ocr_ms;
                        state.load.took(worked);
                        if let Some((Some(charge), _)) = turn.take() {
                            charge.keep();
                        }
                    }
                    Ok(Seen::Still | Seen::NotAllowed) => {}
                    Err(e) => tracing::warn!(camera = cam, "analysis failed: {e:#}"),
                }
                drop(turn);
                let events = analysis.finished(frame.ts_ms);
                if let Some(m) = &owner {
                    m.add_work(u64::from(plates_in(&events)), worked.round() as u64);
                }
            }
            Err(crossbeam_channel::RecvTimeoutError::Timeout) => count(&owner, &analysis.finished(chrono::Utc::now().timestamp_millis())),
            Err(crossbeam_channel::RecvTimeoutError::Disconnected) => break,
        }
    }
    count(&owner, &analysis.flush(chrono::Utc::now().timestamp_millis()));
}

/// Counts the plates of a company's camera.
fn count(owner: &Option<Arc<Member>>, events: &[serde_json::Value]) {
    if let Some(m) = owner {
        m.add_work(u64::from(plates_in(events)), 0);
    }
}
