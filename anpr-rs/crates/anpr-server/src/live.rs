//! Cameras whose pictures are sent to the API one after another (`POST /v1/live`): the
//! caller has the video, this server has the model.
//!
//! One [`LiveCamera`] per camera name keeps what a running video needs (tracks, reads,
//! motion). It starts with the first picture and ends after a minute without one, or when
//! the caller ends it; vehicles that were still open then become events. Those nobody has
//! been told about wait for the next answer of that camera, also when it starts again.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;
use std::time::Instant;

use anpr_camera::VideoFrame;
use axum::Json;
use axum::extract::{Path, Query, Request, State};
use axum::http::{StatusCode, header};
use axum::response::{IntoResponse, Response};
use parking_lot::{Mutex, RwLock};
use serde::Serialize;
use serde_json::{Value, json};
use tokio::sync::{Mutex as TurnLock, OwnedMutexGuard};

use crate::access::Caller;
use crate::analysis::{CameraAnalysis, LastPicture, Picture, Seen, WorkerStats, plates_in};
use crate::api::FrameQuery;
use crate::cameras::last_picture;
use crate::config::CameraSpec;
use crate::finding::Finding;
use crate::http::{ApiError, ApiResult, blocking};
use crate::load::LONGEST_WAIT;
use crate::picture::{self, Options, Sent};
use crate::state::AppState;

type S = Arc<AppState>;

/// A live camera ends this long after its last picture.
const IDLE_MS: i64 = 60_000;
/// Live cameras of all callers together; one company gets at most half of them.
const MAX_LIVE: usize = 256;
/// Events kept for an answer that has not been fetched.
const MAX_WAITING_EVENTS: usize = 500;
/// What is left of cameras that have ended: for how long, of how many cameras of one
/// company, and the most events of each.
const LEFT_MS: i64 = 24 * 3_600_000;
const MAX_LEFT: usize = 200;
const MAX_LEFT_EVENTS: usize = 100;
/// A time further back than this is a video that started again, not a late picture.
const RESTART_MS: i64 = 10_000;
/// 2000-01-01: smaller numbers are not Unix time in milliseconds.
const EARLIEST_MS: i64 = 946_684_800_000;
/// How far a camera's clock may be ahead.
const AHEAD_MS: i64 = 10 * 60_000;
/// A clock that has shown the same time for this long stands still.
const STOPPED_MS: i64 = 10_000;
/// Plates narrower than this are hard to read.
const GOOD_PLATE_PX: i32 = 100;

pub struct LiveCameras {
    cams: RwLock<HashMap<String, Arc<LiveCamera>>>,
    left: Mutex<HashMap<String, Left>>,
}

/// What is left of a camera that has ended, for when it starts again.
struct Left {
    company: Option<String>,
    /// Events that no answer has carried.
    events: Vec<Value>,
    next_track: u64,
    ended_ms: i64,
}

pub struct LiveCamera {
    id: String,
    company: Option<String>,
    /// Held while a picture of this camera is analysed; `None` once the camera has ended.
    work: Arc<TurnLock<Option<Work>>>,
    facts: Mutex<Facts>,
    /// Events that no answer has carried yet.
    waiting: Mutex<VecDeque<Value>>,
    stats: Arc<Mutex<WorkerStats>>,
    preview: LastPicture,
}

struct Work {
    analysis: CameraAnalysis,
    clock: Clock,
}

/// The right to analyse the next picture of a camera. A camera that has not had a readable
/// picture when it ends is gone again, so that rubbish does not take places.
struct Turn {
    state: S,
    cam: Arc<LiveCamera>,
    work: OwnedMutexGuard<Option<Work>>,
}

impl Drop for Turn {
    fn drop(&mut self) {
        if self.cam.facts.lock().frames == 0 {
            self.state.live.remove(&self.cam);
            // Whoever waits for this camera starts a new one.
            *self.work = None;
        }
    }
}

/// The time of a camera's pictures: as sent with them, but always moving on at about the
/// right speed, because speeds and pauses are measured with it.
#[derive(Default)]
struct Clock {
    /// Time given to the last picture.
    last: Option<i64>,
    /// The last `ts_ms` that was sent, and when it arrived first.
    sent: Option<i64>,
    sent_at: i64,
    /// When the last picture arrived, by this server's clock.
    arrived: i64,
}

#[derive(Debug, PartialEq)]
enum Moment {
    At(i64),
    /// Taken before the last picture.
    Late,
    /// The video has started again.
    StartedAgain,
}

impl Clock {
    fn place(&self, taken: Option<i64>, arrived: i64) -> Moment {
        let Some(last) = self.last else { return Moment::At(taken.unwrap_or(arrived)) };
        let passed = (arrived - self.arrived).max(1);
        let t = match (taken, self.sent) {
            (Some(t), before) if t < before.unwrap_or(last) - RESTART_MS => return Moment::StartedAgain,
            (Some(t), Some(before)) if t < before => return Moment::Late,
            // A clock that only knows seconds: they were taken one after the other all the
            // same, and within that second, however slowly they are sent.
            (Some(t), Some(before)) if t == before => {
                let on = last + passed.min(250);
                if arrived - self.sent_at > STOPPED_MS { on } else { on.min(t + 999) }
            }
            // After estimates the time given can be far ahead of the one sent. It then goes on
            // at half speed until they meet; standing still would lose vehicles.
            (Some(t), before) if last - t > 1_000 => last + (t - before.unwrap_or(t)) / 2,
            (Some(t), _) => t,
            // One picture without a time among others that have one.
            (None, Some(_)) => last + passed,
            (None, None) => arrived.max(last + passed / 2),
        };
        Moment::At(t.max(last + 1))
    }

    fn set(&mut self, at: i64, taken: Option<i64>, arrived: i64) {
        let sent_at = if taken.is_some() && taken != self.sent { arrived } else { self.sent_at };
        *self = Self { last: Some(at), sent: taken.or(self.sent), sent_at, arrived };
    }
}

/// What lists and answers show, readable while a picture is analysed.
#[derive(Default)]
struct Facts {
    first_ms: i64,
    last_ms: i64,
    frames: u64,
    width: u32,
    height: u32,
    avg_ms: f32,
    findings: Vec<Finding>,
    arrivals: VecDeque<Instant>,
    plate_widths: VecDeque<i32>,
}

/// What became of one picture.
struct Looked {
    frame: u64,
    skipped: Option<&'static str>,
    warning: Option<&'static str>,
    width: u32,
    height: u32,
    results: Vec<Finding>,
    decode_ms: f32,
    detect_ms: f32,
    ocr_ms: f32,
}

#[derive(Serialize)]
struct Size {
    width: u32,
    height: u32,
}

#[derive(Serialize)]
struct Answer<'a> {
    ok: bool,
    camera_id: &'a str,
    frame: u64,
    analysed: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    skipped: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    warning: Option<&'static str>,
    image: Size,
    results: Vec<Finding>,
    events: Vec<Value>,
    timing_ms: Value,
}

fn now_ms() -> i64 {
    chrono::Utc::now().timestamp_millis()
}

/// The time a picture was taken as far as it can be believed, and what was wrong with it.
fn believable(sent: Option<i64>, now: i64) -> (Option<i64>, Option<&'static str>) {
    match sent {
        Some(t) if t < EARLIEST_MS => (None, Some("ts_ms is not Unix time in milliseconds; the server's time is used")),
        Some(t) if t > now + AHEAD_MS => (None, Some("ts_ms is in the future; the server's time is used")),
        t => (t, None),
    }
}

impl LiveCamera {
    fn new(state: &S, id: &str, first_track: u64) -> Arc<Self> {
        let stats: Arc<Mutex<WorkerStats>> = Default::default();
        let preview = LastPicture::default();
        let work = Work { analysis: analysis_for(state, id, first_track, &stats, &preview), clock: Clock::default() };
        let now = now_ms();
        Arc::new(Self {
            id: id.into(),
            company: state.directory.owner_of(id).map(|m| m.id()),
            work: Arc::new(TurnLock::new(Some(work))),
            facts: Mutex::new(Facts { first_ms: now, last_ms: now, ..Default::default() }),
            waiting: Default::default(),
            stats,
            preview,
        })
    }

    /// Analyses the next picture. Blocking.
    fn look(&self, state: &S, work: &mut Work, sent: Sent, o: &Options, arrived: i64) -> ApiResult<Looked> {
        let (taken, warning) = believable(o.ts_ms, arrived);
        let moment = work.clock.place(taken, arrived);
        if moment == Moment::Late {
            return Ok(self.skip("out_of_order", warning));
        }
        let t0 = Instant::now();
        let bytes = sent.bytes()?;
        let img = picture::unpack(&bytes)?;
        let decode_ms = t0.elapsed().as_secs_f32() * 1000.0;
        let (width, height) = (img.width, img.height);
        let kept = Picture::packed(bytes, &img);
        let (frame, resized) = {
            let mut facts = self.facts.lock();
            let resized = facts.width != 0 && (facts.width, facts.height) != (width, height);
            (facts.width, facts.height) = (width, height);
            facts.frames += 1;
            if resized {
                facts.plate_widths.clear();
            }
            (facts.frames, resized)
        };
        // Boxes of the old size mean nothing in the new one.
        if resized || moment == Moment::StartedAgain {
            self.start_again(state, work);
        }
        let ts = match moment {
            Moment::At(t) => t,
            _ => taken.unwrap_or(arrived),
        };
        work.clock.set(ts, taken, arrived);
        let vf = VideoFrame { camera_id: Arc::from(self.id.as_str()), seq: frame, ts_ms: ts, width, height, data: Arc::new(img.data) };
        let a = &mut work.analysis;
        a.save = o.save.unwrap_or(true);
        a.spec.roi = o.roi;
        a.spec.detect_mode = o.detect_mode;
        let seen = a.picture(&vf, kept, || true);
        let events = a.finished(ts);
        self.keep(events);
        let seen = seen.map_err(ApiError::from)?;

        let mut facts = self.facts.lock();
        let (skipped, detect_ms, ocr_ms) = match seen {
            Seen::Analysed(l) => {
                for f in &l.findings {
                    if let Some(b) = f.plate_box {
                        facts.plate_widths.push_back(b[2] - b[0]);
                    }
                }
                let extra = facts.plate_widths.len().saturating_sub(60);
                facts.plate_widths.drain(..extra);
                facts.findings = l.findings;
                let ms = t0.elapsed().as_secs_f32() * 1000.0;
                facts.avg_ms = if facts.avg_ms == 0.0 { ms } else { facts.avg_ms * 0.95 + ms * 0.05 };
                (None, l.detect_ms, l.ocr_ms)
            }
            Seen::Still | Seen::NotAllowed => (Some("no_motion"), 0.0, 0.0),
        };
        Ok(Looked { frame, skipped, warning, width, height, results: facts.findings.clone(), decode_ms, detect_ms, ocr_ms })
    }

    fn skip(&self, why: &'static str, warning: Option<&'static str>) -> Looked {
        let mut facts = self.facts.lock();
        facts.frames += 1;
        Looked {
            frame: facts.frames,
            skipped: Some(why),
            warning,
            width: facts.width,
            height: facts.height,
            results: facts.findings.clone(),
            decode_ms: 0.0,
            detect_ms: 0.0,
            ocr_ms: 0.0,
        }
    }

    /// Ends all tracks and begins with an empty memory.
    fn start_again(&self, state: &S, work: &mut Work) {
        let events = work.analysis.flush(work.clock.last.unwrap_or_else(now_ms));
        self.keep(events);
        let (save, next) = (work.analysis.save, work.analysis.next_track());
        work.analysis = analysis_for(state, &self.id, next, &self.stats, &self.preview);
        work.analysis.save = save;
        work.clock = Clock::default();
    }

    fn keep(&self, events: Vec<Value>) {
        let mut waiting = self.waiting.lock();
        waiting.extend(events);
        let extra = waiting.len().saturating_sub(MAX_WAITING_EVENTS);
        waiting.drain(..extra);
    }

    fn take_events(&self) -> Vec<Value> {
        self.waiting.lock().drain(..).collect()
    }

    pub fn json(&self) -> Value {
        let analysed = self.stats.lock().analysed;
        let events = self.stats.lock().events;
        let f = self.facts.lock();
        let fps = match (f.arrivals.front(), f.arrivals.back()) {
            (Some(a), Some(b)) if f.arrivals.len() > 1 => (f.arrivals.len() - 1) as f32 / (*b - *a).as_secs_f32().max(0.001),
            _ => 0.0,
        };
        let plate = middle(&f.plate_widths);
        let advice = plate
            .filter(|w| *w < GOOD_PLATE_PX && f.plate_widths.len() >= 5)
            .map(|w| format!("Plates are only about {w} pixels wide; zoom in until they are {GOOD_PLATE_PX} or more."));
        json!({
            "camera_id": self.id, "company": self.company, "frames": f.frames, "analysed": analysed, "events": events,
            "fps": (fps * 10.0).round() / 10.0, "width": f.width, "height": f.height,
            "first_ms": f.first_ms, "last_ms": f.last_ms, "avg_ms": (f.avg_ms * 10.0).round() / 10.0,
            "vehicles_now": f.findings.len(), "plate_width_px": plate, "advice": advice,
        })
    }
}

fn analysis_for(state: &S, id: &str, first_track: u64, stats: &Arc<Mutex<WorkerStats>>, preview: &LastPicture) -> CameraAnalysis {
    let spec = CameraSpec { id: id.into(), ..Default::default() };
    CameraAnalysis::for_live(state.clone(), spec, first_track, stats.clone(), preview.clone())
}

/// How many cameras a company has besides `id`; one that is registered and also live is one.
pub fn others<'a>(registered: &'a [String], live: impl Iterator<Item = &'a String>, id: &str) -> usize {
    registered.iter().chain(live).filter(|c| *c != id).collect::<HashSet<_>>().len()
}

fn middle(widths: &VecDeque<i32>) -> Option<i32> {
    let mut v: Vec<i32> = widths.iter().copied().collect();
    v.sort_unstable();
    v.get(v.len() / 2).copied()
}

impl LiveCameras {
    pub fn new() -> Self {
        Self { cams: Default::default(), left: Default::default() }
    }

    pub fn get(&self, id: &str) -> Option<Arc<LiveCamera>> {
        self.cams.read().get(id).cloned()
    }

    /// Live cameras whose id starts with `prefix` (`None` = all), by id.
    pub fn list(&self, prefix: Option<&str>) -> Vec<Arc<LiveCamera>> {
        let mut v: Vec<_> = self.cams.read().values().filter(|c| prefix.is_none_or(|p| c.id.starts_with(p))).cloned().collect();
        v.sort_by(|a, b| a.id.cmp(&b.id));
        v
    }

    /// Names of the live cameras that start with `prefix`.
    pub fn names(&self, prefix: &str) -> Vec<String> {
        self.cams.read().keys().filter(|id| id.starts_with(prefix)).cloned().collect()
    }

    fn remove(&self, cam: &Arc<LiveCamera>) {
        let mut map = self.cams.write();
        if map.get(&cam.id).is_some_and(|c| Arc::ptr_eq(c, cam)) {
            map.remove(&cam.id);
        }
    }

    /// Ends a camera: what was still open becomes events, which wait for whoever asks.
    /// With `store = false` they are not kept in the database. Blocking.
    fn finish(&self, state: &AppState, cam: &Arc<LiveCamera>, mut work: OwnedMutexGuard<Option<Work>>, store: bool) {
        if let Some(w) = work.as_mut() {
            w.analysis.save &= store;
            let events = w.analysis.flush(w.clock.last.unwrap_or_else(now_ms));
            cam.keep(events);
            let events = cam.take_events();
            if let Some(m) = state.directory.owner_of(&cam.id) {
                m.add_work(u64::from(plates_in(&events)), 0);
            }
            self.leave(&cam.id, Left { company: cam.company.clone(), events, next_track: w.analysis.next_track(), ended_ms: now_ms() });
            tracing::info!(camera = %cam.id, frames = cam.facts.lock().frames, "live camera ended");
        }
        // In this order: a picture that has waited finds what is left and starts from there.
        self.remove(cam);
        *work = None;
    }

    fn leave(&self, id: &str, mut new: Left) {
        let mut left = self.left.lock();
        if let Some(before) = left.remove(id) {
            new.events.splice(0..0, before.events);
        }
        let extra = new.events.len().saturating_sub(MAX_LEFT_EVENTS);
        new.events.drain(..extra);
        let same = left.iter().filter(|(_, l)| l.company == new.company);
        if same.clone().count() >= MAX_LEFT
            && let Some(oldest) = same.min_by_key(|(_, l)| l.ended_ms).map(|(id, _)| id.clone())
        {
            left.remove(&oldest);
        }
        left.insert(id.into(), new);
    }

    /// Events of a camera from before it ended that no answer has carried.
    fn left_events(&self, id: &str) -> Vec<Value> {
        self.left.lock().get_mut(id).map(|l| std::mem::take(&mut l.events)).unwrap_or_default()
    }

    /// Forgets what is left of the cameras of a company that is removed.
    pub fn forget(&self, prefix: &str) {
        self.left.lock().retain(|id, _| !id.starts_with(prefix));
    }

    /// The right to analyse the camera's next picture; starts the camera when needed.
    async fn enter(&self, state: &S, caller: &Caller, id: &str) -> ApiResult<Turn> {
        // More than once: a camera can end while its next picture waits.
        for _ in 0..20 {
            let cam = match self.get(id) {
                Some(c) => c,
                None => self.open(state, caller, id).await?,
            };
            {
                let mut facts = cam.facts.lock();
                facts.last_ms = now_ms();
                if facts.arrivals.len() >= 32 {
                    facts.arrivals.pop_front();
                }
                facts.arrivals.push_back(Instant::now());
            }
            let Ok(work) = tokio::time::timeout(LONGEST_WAIT, cam.work.clone().lock_owned()).await else { break };
            if work.is_some() {
                return Ok(Turn { state: state.clone(), cam, work });
            }
        }
        Err(ApiError::busy())
    }

    async fn open(&self, state: &S, caller: &Caller, id: &str) -> ApiResult<Arc<LiveCamera>> {
        if state.workers.read().contains_key(id) {
            return Err(ApiError::conflict(format!("the server already reads the camera '{id}' itself; use another camera_id for pictures you send")));
        }
        let owner = state.directory.owner_of(id);
        let (_adding, registered) = match &owner {
            Some(m) => (Some(m.adding().await), state.registered_cameras(&m.prefix()).await?),
            None => (None, Vec::new()),
        };
        let mut map = self.cams.write();
        if let Some(c) = map.get(id) {
            return Ok(c.clone());
        }
        caller.check()?;
        let full = |n: usize| {
            ApiError::new(StatusCode::TOO_MANY_REQUESTS, "camera_limit", format!("{n} cameras are in use, which is the most allowed; a live camera ends one minute after its last picture"))
                .retry_after(60)
        };
        if map.len() >= MAX_LIVE {
            return Err(full(MAX_LIVE));
        }
        if let Some(m) = &owner {
            let (prefix, allowed) = (m.prefix(), m.info().max_cameras as usize);
            let live = map.keys().filter(|k| k.starts_with(&prefix)).count();
            if allowed > 0 && others(&registered, map.keys().filter(|k| k.starts_with(&prefix)), id) >= allowed {
                return Err(full(allowed));
            }
            if live >= MAX_LIVE / 2 {
                return Err(full(MAX_LIVE / 2));
            }
        }
        let first_track = self.left.lock().get(id).map_or(1, |l| l.next_track).max(crate::analysis::first_number(state, id));
        let cam = LiveCamera::new(state, id, first_track);
        map.insert(id.into(), cam.clone());
        tracing::info!(camera = id, "live camera started");
        Ok(cam)
    }

    /// Ends the cameras that have not sent a picture for a minute.
    pub async fn end_idle(&self, state: &S) {
        let now = now_ms();
        self.left.lock().retain(|_, l| now - l.ended_ms < LEFT_MS);
        let idle: Vec<_> = self.cams.read().values().filter(|c| now - c.facts.lock().last_ms > IDLE_MS).cloned().collect();
        for cam in idle {
            // Not free: a picture is being analysed at this moment.
            let Ok(work) = cam.work.clone().try_lock_owned() else { continue };
            // Ending the others took a while; this one may be sending again.
            if now_ms() - cam.facts.lock().last_ms <= IDLE_MS {
                continue;
            }
            let st = state.clone();
            let _ = tokio::task::spawn_blocking(move || st.live.finish(&st, &cam, work, true)).await;
        }
    }

    /// Ends every camera whose id starts with `prefix` (all with an empty one); with
    /// `store = false` what was still open is dropped. Blocking.
    pub fn end_all(&self, state: &AppState, prefix: &str, store: bool) {
        for cam in self.list(Some(prefix)) {
            let work = cam.work.clone().blocking_lock_owned();
            self.finish(state, &cam, work, store);
        }
    }
}

fn find(state: &AppState, caller: &Caller, id: &str) -> ApiResult<Arc<LiveCamera>> {
    let id = caller.full_id(id);
    state.live.get(&id).filter(|c| caller.owns(&c.id)).ok_or_else(|| ApiError::not_found(format!("no live camera '{id}'; it starts with its first picture and ends one minute after the last")))
}

// ---------------------------------------------------------------------------------------
// HTTP

/// `POST /v1/live`: the next picture of a camera.
pub async fn post(State(state): State<S>, caller: Caller, req: Request) -> ApiResult<Response> {
    let started = Instant::now();
    let arrived = now_ms();
    let ticket = state.load.ticket(caller.member()).ok_or_else(ApiError::busy)?;
    let (options, sent) = picture::receive(&state, &caller, req).await?;
    let id = state.camera_id_of(&caller, options.camera_id.as_deref())?;
    let charge = caller.charge()?;
    let mut turn = state.live.enter(&state, &caller, &id).await?;
    let slot = state.load.slot(ticket).await.ok_or_else(ApiError::busy)?;
    let (cam, who) = (turn.cam.clone(), caller.clone());
    let looked = blocking(move || {
        let _slot = slot;
        who.check().map_err(ApiError::from)?;
        let work = turn.work.as_mut().ok_or_else(ApiError::busy)?;
        let looked = turn.cam.look(&turn.state, work, sent, &options, arrived)?;
        if looked.skipped.is_none() {
            charge.keep();
        }
        Ok(looked)
    })
    .await?;

    // Taken here and not on the blocking thread: when the caller has hung up meanwhile, the
    // events stay for the next answer.
    let new = cam.take_events();
    let worked = looked.decode_ms + looked.detect_ms + looked.ocr_ms;
    if looked.skipped.is_none() {
        state.load.took(worked);
    }
    caller.tally.set(u32::from(looked.skipped.is_none()), plates_in(&new), worked);
    // Those from before the camera ended come first; they are counted already.
    let mut events = state.live.left_events(&cam.id);
    events.extend(new);
    let round = |v: f32| (v * 10.0).round() / 10.0;
    Ok(Json(Answer {
        ok: true,
        camera_id: &cam.id,
        frame: looked.frame,
        analysed: looked.skipped.is_none(),
        skipped: looked.skipped,
        warning: looked.warning,
        image: Size { width: looked.width, height: looked.height },
        results: looked.results,
        events,
        timing_ms: json!({
            "decode": round(looked.decode_ms), "detect": round(looked.detect_ms), "ocr": round(looked.ocr_ms),
            "total": round(started.elapsed().as_secs_f32() * 1000.0),
        }),
    })
    .into_response())
}

pub async fn list(State(state): State<S>, caller: Caller) -> Json<Value> {
    let cams: Vec<Value> = state.live.list(caller.prefix().as_deref()).iter().map(|c| c.json()).collect();
    Json(json!({"ok": true, "cameras": cams}))
}

pub async fn get(State(state): State<S>, caller: Caller, Path(id): Path<String>) -> ApiResult<Json<Value>> {
    Ok(Json(json!({"ok": true, "camera": find(&state, &caller, &id)?.json()})))
}

/// `GET /v1/live/{id}/frame.jpg`: the last analysed picture with its boxes.
pub async fn frame(State(state): State<S>, caller: Caller, Path(id): Path<String>, Query(q): Query<FrameQuery>) -> ApiResult<Response> {
    let preview = find(&state, &caller, &id)?.preview.lock().clone().ok_or_else(|| ApiError::not_found("no picture yet"))?;
    let jpeg = last_picture(&state, caller.member(), preview, q.boxes()).await?;
    Ok(([(header::CONTENT_TYPE, "image/jpeg"), (header::CACHE_CONTROL, "no-store")], jpeg).into_response())
}

/// `DELETE /v1/live/{id}`: ends the camera now and returns what was still open.
pub async fn end(State(state): State<S>, caller: Caller, Path(id): Path<String>) -> ApiResult<Json<Value>> {
    let cam = find(&state, &caller, &id)?;
    let (st, c) = (state.clone(), cam.clone());
    // On its own, so that the last vehicles are stored even when the caller hangs up now.
    let ended = tokio::spawn(async move {
        let work = c.work.clone().lock_owned().await;
        blocking(move || {
            st.live.finish(&st, &c, work, true);
            Ok(())
        })
        .await
    });
    ended.await.map_err(ApiError::internal)??;
    Ok(Json(json!({"ok": true, "events": state.live.left_events(&cam.id)})))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn times_that_cannot_be_right_are_replaced() {
        let now = 1_798_000_000_000;
        assert_eq!(believable(None, now), (None, None));
        assert_eq!(believable(Some(now - 7 * 86_400_000), now), (Some(now - 7 * 86_400_000), None), "a recording from last week");
        assert_eq!(believable(Some(now + 60_000), now), (Some(now + 60_000), None));
        for wrong in [0, 40, 1_798_000_000, now + 5 * 3_600_000] {
            let (t, warning) = believable(Some(wrong), now);
            assert!(t.is_none() && warning.is_some(), "{wrong}");
        }
    }

    /// Times given to pictures `(ts_ms, arrived)`; `None` for one that came too late.
    fn times(pictures: &[(Option<i64>, i64)]) -> Vec<Option<i64>> {
        let mut clock = Clock::default();
        let mut given = Vec::new();
        for &(taken, arrived) in pictures {
            given.push(match clock.place(taken, arrived) {
                Moment::At(t) => Some(t),
                Moment::Late => None,
                Moment::StartedAgain => {
                    clock = Clock::default();
                    taken
                }
            });
            if let Some(Some(t)) = given.last() {
                clock.set(*t, taken, arrived);
            }
        }
        given
    }

    #[test]
    fn the_time_always_moves_on() {
        let s = |t: i64| 1_798_000_000_000 + t;
        assert_eq!(times(&[(Some(s(0)), 5), (Some(s(200)), 9), (Some(s(100)), 9), (Some(s(400)), 9)]), [Some(s(0)), Some(s(200)), None, Some(s(400))]);
        assert_eq!(times(&[(None, s(0)), (None, s(200)), (None, s(200)), (None, s(100))]), [Some(s(0)), Some(s(200)), Some(s(201)), Some(s(202))]);
        // Five pictures a second from a camera whose clock only knows seconds.
        let seconds: Vec<_> = (0..12).map(|n| (Some(s(n / 5 * 1000)), s(n * 200 + 7_000))).collect();
        assert_eq!(times(&seconds), (0..12).map(|n| Some(s(n * 200))).collect::<Vec<_>>());
        // Pictures that arrive in one bunch, or after a pause with the same time.
        assert_eq!(times(&[(Some(s(0)), 5), (Some(s(0)), 5), (Some(s(0)), 60_005), (Some(s(100)), 60_005)]), [Some(s(0)), Some(s(1)), Some(s(251)), Some(s(252))]);
        // The video starts again; also when its first picture came without a time.
        assert_eq!(times(&[(Some(s(60_000)), 5), (Some(s(0)), 9), (Some(s(40)), 9)]), [Some(s(60_000)), Some(s(0)), Some(s(40))]);
        assert_eq!(times(&[(None, s(90_000)), (Some(s(0)), 9), (Some(s(40)), 9)]), [Some(s(90_000)), Some(s(0)), Some(s(40))]);
        assert_eq!(times(&[(None, s(2_000)), (Some(s(0)), 9), (Some(s(40)), 9)]), [Some(s(2_000)), Some(s(2_001)), Some(s(2_021))], "a clock that is a little behind");
    }

    #[test]
    fn the_time_never_stands_still() {
        let s = |t: i64| 1_798_000_000_000 + t;
        let hour = 3_600_000;
        // A recording of an hour ago, five pictures a second; one of them without a time.
        let one_missing: Vec<_> = (0..60).map(|n| ((n != 3).then(|| s(n * 200 - hour)), s(n * 200 + n % 3 * 30))).collect();
        for (n, t) in times(&one_missing).into_iter().enumerate() {
            let real = s(n as i64 * 200 - hour);
            assert!(t.is_some_and(|t| (t - real).abs() < 100), "picture {n}: {t:?} instead of {real}");
        }
        // A clock that runs ahead further than is believed: from there on the arrival counts.
        let ahead: Vec<_> = (0..60).map(|n| ((n < 10).then(|| s(n * 200 + AHEAD_MS)), s(n * 200))).collect();
        assert_eq!(times(&ahead), (0..60).map(|n| Some(s(n * 200 + AHEAD_MS))).collect::<Vec<_>>());
        // Whole seconds, ten pictures in each, sent at four pictures a second.
        let slow: Vec<_> = (0..200).map(|n| (Some(s(n / 10 * 1000)), s(n * 250))).collect();
        for (n, t) in times(&slow).into_iter().enumerate() {
            let second = s(n as i64 / 10 * 1000);
            assert!(t.is_some_and(|t| (0..1_100).contains(&(t - second))), "picture {n}: {t:?} in the second {second}");
        }
        // A clock that has stopped, and one that goes on after that.
        let mut stopped: Vec<_> = (0..200).map(|n| (Some(s(0)), s(n * 200))).collect();
        stopped.extend((1..201).map(|n| (Some(s(n * 200)), s(40_000 + n * 200))));
        let given: Vec<i64> = times(&stopped).into_iter().flatten().collect();
        assert_eq!(given.len(), 400);
        assert!(given[199] > s(25_000), "goes on with the pictures that arrive: {}", given[199] - s(0));
        assert!(given.windows(2).skip(60).all(|w| (90..=250).contains(&(w[1] - w[0]))), "and never stands still");
        // This server's clock is set back by an hour.
        let back: Vec<_> = (0..20).map(|n| (None, s(n * 200 - if n < 10 { 0 } else { hour }))).collect();
        let given: Vec<i64> = times(&back).into_iter().flatten().collect();
        assert!(given.windows(2).skip(10).all(|w| w[1] - w[0] >= 100));
    }

    #[test]
    fn a_camera_counts_once() {
        let names = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        let (registered, live) = (names(&["acme.a", "acme.b"]), names(&["acme.b", "acme.c"]));
        assert_eq!(others(&registered, live.iter(), "acme.d"), 3);
        assert_eq!(others(&registered, live.iter(), "acme.b"), 2);
        assert_eq!(others(&[], [].iter(), "acme.b"), 0);
    }

    #[test]
    fn what_is_left_of_ended_cameras_is_limited() {
        let live = LiveCameras::new();
        let left = |company: &str, events: usize, ended_ms: i64| Left {
            company: Some(company.into()),
            events: (0..events).map(|n| json!(n)).collect(),
            next_track: 7,
            ended_ms,
        };
        live.leave("beta.gate", left("beta", 1, 0));
        for n in 0..250 {
            live.leave(&format!("acme.{n}"), left("acme", 1, n));
        }
        assert_eq!(live.left.lock().len(), MAX_LEFT + 1, "one company does not push out what is left of another");
        assert!(live.left_events("acme.0").is_empty() && live.left_events("acme.249").len() == 1);
        assert!(live.left_events("acme.249").is_empty(), "each event once");
        live.leave("acme.249", left("acme", 80, 900));
        live.leave("acme.249", left("acme", 90, 901));
        let events = live.left_events("acme.249");
        assert_eq!((events.len(), &events[0], &events[99]), (MAX_LEFT_EVENTS, &json!(70), &json!(89)), "the newest");
        live.forget("acme.");
        assert_eq!(live.left.lock().keys().collect::<Vec<_>>(), ["beta.gate"]);
    }

    #[test]
    fn middle_plate_width() {
        assert_eq!(middle(&VecDeque::new()), None);
        assert_eq!(middle(&VecDeque::from([90, 10, 80])), Some(80));
    }
}
