//! Live camera worker.
//!
//! Threads per camera:
//! * **supervisor** — probes the source, starts ffmpeg, runs the watchdog, reconnects with
//!   exponential backoff + jitter, and kills/reaps ffmpeg on stop;
//! * **reader** (one per ffmpeg session) — reads exactly `w*h*3` bytes per frame from ffmpeg's
//!   stdout and calls the sink;
//! * **stderr** (one per session) — captures ffmpeg error lines (credential-scrubbed) into
//!   `last_error`.
//!
//! Sink protocol: the reader announces a delivery (`Progress::enter_sink`) *before* it checks
//! whether its session was closed, and the supervisor closes a session *before* it looks at
//! that announcement. So after teardown the supervisor either sees the old reader inside the
//! sink — and then waits for it before starting the next session — or the old reader sees the
//! closed session and never calls the sink again. Hence the sink is never called concurrently,
//! and a blocked sink costs at most one thread per camera.

use std::collections::VecDeque;
use std::fmt;
use std::io::{self, Read};
use std::panic::{self, AssertUnwindSafe};
use std::process::{ChildStdout, ExitStatus, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use parking_lot::{Condvar, Mutex};
use serde::{Deserialize, Serialize};
use tracing::{debug, error, info, warn};

use crate::backoff::Backoff;
use crate::config::{CameraConfig, HwMode, TransportMode};
use crate::error::CameraError;
use crate::ffmpeg::{self, ProbeInfo};
use crate::frame::{VideoFrame, now_ms};
use crate::mask::{Scrubber, mask_args, password_encoding_hint};
use crate::process::{self, KILL_WAIT, join_bounded, last_lines};
use crate::source::Source;

/// Supervisor wake-up interval while a session runs (watchdog resolution).
const TICK: Duration = Duration::from_millis(100);
/// Time an ffmpeg that closed its output gets to exit on its own (to read its exit code).
const NATURAL_EXIT_WAIT: Duration = Duration::from_millis(1_500);
/// Time session threads get to finish once ffmpeg is gone.
const SESSION_JOIN_WAIT: Duration = Duration::from_millis(1_000);
/// [`CameraHandle::stop`] returns after at most this long (SPEC: <= 3 s).
const STOP_WAIT: Duration = Duration::from_millis(2_900);
/// A session that streamed at least this long resets the reconnect backoff.
const HEALTHY_SESSION: Duration = Duration::from_secs(10);
/// Backwards wall-clock steps up to this size are held (timestamps stay monotonic); larger
/// corrections are followed.
const MAX_CLOCK_STEP_BACK_MS: i64 = 2_000;
/// Timestamps may run this far ahead of the wall clock to stay strictly increasing when several
/// frames arrive within the same millisecond; beyond it consecutive frames share a timestamp.
const MAX_TS_LEAD_MS: i64 = 250;
/// Status refresh interval while the supervisor waits for a blocked sink to return.
const SINK_WAIT_REFRESH: Duration = Duration::from_secs(1);
/// Raw-pipe throughput above which a "set width/height" warning is logged.
const PIPE_WARN_BYTES_PER_SEC: f64 = 120e6;
/// ffmpeg stderr lines kept per session for error reports.
const STDERR_TAIL_LINES: usize = 16;
/// Frame buffers kept for reuse by the reader (avoids page-faulting a fresh multi-MB buffer
/// per frame).
const BUFFER_POOL_SIZE: usize = 3;

type SinkFn = dyn Fn(VideoFrame) + Send + Sync + 'static;

/// Connection state of a camera worker, serialised as `{"state": "<name>", ...}`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum CameraState {
    /// Probing / starting ffmpeg / waiting for the first frame.
    Connecting,
    /// Frames are being delivered.
    Streaming,
    /// The last session ended or failed; the next attempt starts after `retry_in_ms`.
    Backoff {
        /// Delay before the next connection attempt, in milliseconds.
        retry_in_ms: u64,
    },
    /// The worker stopped: on request, or a non-looping file reached its end.
    Stopped,
    /// Permanent failure that retrying cannot fix (bad URL, missing or undecodable file).
    Failed {
        /// Credential-free description of the failure.
        error: String,
    },
}

impl CameraState {
    /// Short state name: `connecting`, `streaming`, `backoff`, `stopped` or `failed`.
    pub fn name(&self) -> &'static str {
        match self {
            CameraState::Connecting => "connecting",
            CameraState::Streaming => "streaming",
            CameraState::Backoff { .. } => "backoff",
            CameraState::Stopped => "stopped",
            CameraState::Failed { .. } => "failed",
        }
    }

    /// `true` while frames are flowing.
    pub fn is_streaming(&self) -> bool {
        matches!(self, CameraState::Streaming)
    }

    /// `true` once the worker will not produce frames any more (`Stopped` / `Failed`).
    pub fn is_terminal(&self) -> bool {
        matches!(self, CameraState::Stopped | CameraState::Failed { .. })
    }
}

impl fmt::Display for CameraState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CameraState::Backoff { retry_in_ms } => write!(f, "backoff (retry in {retry_in_ms} ms)"),
            CameraState::Failed { error } => write!(f, "failed: {error}"),
            other => f.write_str(other.name()),
        }
    }
}

/// Health snapshot of a camera worker (cheap to take; safe to expose through the API).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CameraStatus {
    /// Current connection state.
    pub state: CameraState,
    /// Measured frame rate over the last four expected frame intervals (at least 5 s, so slow
    /// analysis rates such as one frame every 10 s are measured too). 0 when not streaming,
    /// before the second frame of a connection, and when no frame arrived for three expected
    /// intervals (at least 2 s).
    pub fps_in: f32,
    /// Frames delivered to the sink since start.
    pub frames_total: u64,
    /// Frames lost: a truncated frame at the end of a connection, plus drops reported through
    /// a [`DropCounter`] (e.g. a full downstream queue). In unwinding builds a panicking sink
    /// also loses (and counts) its frame; with `panic = "abort"` (the workspace release
    /// profile) a panic in the sink terminates the process instead.
    pub frames_dropped: u64,
    /// ffmpeg restarts after the first connection attempt.
    pub reconnects: u64,
    /// Timestamp (epoch ms) of the last delivered frame.
    pub last_frame_ms: Option<i64>,
    /// Most recent error (ffmpeg stderr line, watchdog or exit reason); credential-free. Kept
    /// after recovery as a diagnostic; check `state` for current health.
    pub last_error: Option<String>,
    /// Output frame width (0 until known).
    pub width: u32,
    /// Output frame height (0 until known).
    pub height: u32,
}

/// Shared counter of frames dropped downstream of the camera, e.g. when the sink's bounded
/// queue is full. Clone it into the sink closure and pass it to
/// [`CameraHandle::start_with_drop_counter`]; the count shows up in
/// [`CameraStatus::frames_dropped`].
#[derive(Debug, Clone, Default)]
pub struct DropCounter(Arc<AtomicU64>);

impl DropCounter {
    /// A counter starting at zero.
    pub fn new() -> Self {
        Self::default()
    }

    /// Records one dropped frame.
    pub fn incr(&self) {
        self.add(1);
    }

    /// Records `n` dropped frames.
    pub fn add(&self, n: u64) {
        self.0.fetch_add(n, Ordering::Relaxed);
    }

    /// Frames recorded so far.
    pub fn get(&self) -> u64 {
        self.0.load(Ordering::Relaxed)
    }
}

/// Arrival-rate meter over a sliding window sized for the expected rate.
#[derive(Debug)]
struct FpsMeter {
    arrivals: VecDeque<Instant>,
    /// Arrivals older than this are ignored: `max(5 s, 4 expected intervals)`, so slow analysis
    /// rates still have two arrivals to measure between frames.
    window: Duration,
    /// No arrival for this long reports 0: `max(2 s, 3 expected intervals)`.
    stale_after: Duration,
}

impl FpsMeter {
    const MIN_WINDOW: Duration = Duration::from_secs(5);
    const WINDOW_INTERVALS: f64 = 4.0;
    const MIN_STALE: Duration = Duration::from_secs(2);
    const STALE_INTERVALS: f64 = 3.0;
    /// Bound of both durations (an `fps` of `MIN_FPS` means 100 s per frame).
    const MAX_SPAN_SECS: f64 = 3_600.0;
    const CAPACITY: usize = 64;

    fn new(expected_fps: f32) -> Self {
        let interval = if expected_fps.is_finite() && expected_fps > 0.0 { 1.0 / f64::from(expected_fps) } else { 0.0 };
        let span = |intervals: f64| Duration::from_secs_f64((interval * intervals).min(Self::MAX_SPAN_SECS));
        Self {
            arrivals: VecDeque::with_capacity(Self::CAPACITY),
            window: Self::MIN_WINDOW.max(span(Self::WINDOW_INTERVALS)),
            stale_after: Self::MIN_STALE.max(span(Self::STALE_INTERVALS)),
        }
    }

    fn record(&mut self, at: Instant) {
        if self.arrivals.len() == Self::CAPACITY {
            self.arrivals.pop_front();
        }
        self.arrivals.push_back(at);
    }

    fn clear(&mut self) {
        self.arrivals.clear();
    }

    fn rate(&self, now: Instant) -> f32 {
        let Some(&last) = self.arrivals.back() else {
            return 0.0;
        };
        if now.saturating_duration_since(last) > self.stale_after {
            return 0.0;
        }
        let mut recent = self
            .arrivals
            .iter()
            .filter(|&&t| now.saturating_duration_since(t) <= self.window);
        let Some(&first) = recent.next() else {
            return 0.0;
        };
        let intervals = recent.count();
        let span = last.saturating_duration_since(first).as_secs_f32();
        if intervals > 0 && span > 0.0 { intervals as f32 / span } else { 0.0 }
    }
}

/// Frame timestamps: the wall-clock arrival time, made monotonic (see [`VideoFrame::ts_ms`]).
///
/// It tracks the latest wall-clock reading separately from the last timestamp handed out, so
/// its own +1 ms steps (frames within one millisecond) can never be mistaken for a wall-clock
/// correction, and the lead they build up is bounded by [`MAX_TS_LEAD_MS`].
#[derive(Debug)]
struct TsClock {
    /// Last timestamp handed out.
    last: i64,
    /// Latest wall-clock reading (held while the clock is behind it after a small step back).
    wall: i64,
}

impl TsClock {
    const UNSET: i64 = i64::MIN;

    fn new() -> Self {
        Self {
            last: Self::UNSET,
            wall: Self::UNSET,
        }
    }

    /// Timestamp for a frame arriving at wall-clock time `now` (epoch ms).
    fn next(&mut self, now: i64) -> i64 {
        let ts = if self.last == Self::UNSET || self.wall.saturating_sub(now) > MAX_CLOCK_STEP_BACK_MS {
            // First frame, or the wall clock was set back by more than the tolerance: follow it.
            self.wall = now;
            now
        } else {
            self.wall = self.wall.max(now);
            if self.wall > self.last {
                self.wall
            } else if self.last.saturating_sub(self.wall) < MAX_TS_LEAD_MS {
                self.last.saturating_add(1)
            } else {
                self.last
            }
        };
        self.last = ts;
        ts
    }
}

#[derive(Debug)]
struct StatusInner {
    state: CameraState,
    frames_total: u64,
    frames_dropped: u64,
    reconnects: u64,
    last_frame_ms: Option<i64>,
    last_error: Option<String>,
    width: u32,
    height: u32,
    fps: FpsMeter,
}

/// State shared by the handle and the worker threads.
struct Shared {
    cfg: CameraConfig,
    camera_id: Arc<str>,
    masked_url: String,
    scrubber: Scrubber,
    /// Advice appended to connection errors when ffmpeg cannot parse the URL's password.
    url_hint: Option<String>,
    stop: AtomicBool,
    /// Wake-up generation counter for `cv` (bumped by `stop()` and by exiting readers).
    signal: Mutex<u64>,
    cv: Condvar,
    status: Mutex<StatusInner>,
    latest: Mutex<Option<VideoFrame>>,
    child_pid: AtomicU32,
    seq: AtomicU64,
    clock: Mutex<TsClock>,
    drops: DropCounter,
}

impl Shared {
    fn new(cfg: CameraConfig, drops: DropCounter) -> Self {
        let status = StatusInner {
            state: CameraState::Connecting,
            frames_total: 0,
            frames_dropped: 0,
            reconnects: 0,
            last_frame_ms: None,
            last_error: None,
            width: cfg.width.unwrap_or(0),
            height: cfg.height.unwrap_or(0),
            fps: FpsMeter::new(cfg.fps),
        };
        Self {
            camera_id: Arc::from(cfg.id.as_str()),
            masked_url: cfg.masked_url(),
            scrubber: Scrubber::for_url(&cfg.url),
            url_hint: password_encoding_hint(&cfg.url),
            cfg,
            stop: AtomicBool::new(false),
            signal: Mutex::new(0),
            cv: Condvar::new(),
            status: Mutex::new(status),
            latest: Mutex::new(None),
            child_pid: AtomicU32::new(0),
            seq: AtomicU64::new(0),
            clock: Mutex::new(TsClock::new()),
            drops,
        }
    }

    fn stopping(&self) -> bool {
        self.stop.load(Ordering::SeqCst)
    }

    fn notify(&self) {
        {
            let mut generation = self.signal.lock();
            *generation = generation.wrapping_add(1);
        }
        self.cv.notify_all();
    }

    fn generation(&self) -> u64 {
        *self.signal.lock()
    }

    /// Waits up to `timeout` unless a notification arrived since `seen` or stop was requested.
    fn wait(&self, seen: &mut u64, timeout: Duration) {
        let mut generation = self.signal.lock();
        if *generation == *seen && !self.stopping() {
            let _ = self.cv.wait_for(&mut generation, timeout);
        }
        *seen = *generation;
    }

    /// Sleeps `duration`, waking early on stop. Returns `true` when stop was requested.
    fn sleep(&self, duration: Duration) -> bool {
        let deadline = Instant::now() + duration;
        let mut seen = self.generation();
        loop {
            if self.stopping() {
                return true;
            }
            let now = Instant::now();
            if now >= deadline {
                return false;
            }
            self.wait(&mut seen, deadline - now);
        }
    }

    fn set_state(&self, state: CameraState) {
        let mut status = self.status.lock();
        if status.state != state {
            debug!(camera = %self.camera_id, state = %state, "camera state");
            status.state = state;
        }
    }

    /// Stores `message` as `last_error`. Messages are built from scrubbed parts already; they
    /// are scrubbed once more here so that no code path can publish a credential.
    fn record_error(&self, message: &str) {
        let message = self.scrubber.scrub(message);
        self.status.lock().last_error = Some(message);
    }

    fn fail(&self, message: String) {
        let message = self.scrubber.scrub(&message);
        error!(camera = %self.camera_id, url = %self.masked_url, error = %message, "camera failed permanently");
        let mut status = self.status.lock();
        status.last_error = Some(message.clone());
        status.state = CameraState::Failed { error: message };
    }

    /// Monotonic arrival timestamp for the next frame (see [`TsClock`]).
    fn next_ts(&self) -> i64 {
        self.clock.lock().next(now_ms())
    }
}

/// Handle to a running camera worker. Dropping it stops the worker like
/// [`stop`](Self::stop) does (a blocking call of up to 3 s).
///
/// `CameraHandle` is `Send + Sync`; keep it in a map behind a lock and call
/// [`status`](Self::status) / [`latest_frame`](Self::latest_frame) from any thread.
pub struct CameraHandle {
    shared: Arc<Shared>,
    supervisor: Option<JoinHandle<()>>,
}

impl fmt::Debug for CameraHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CameraHandle")
            .field("id", &self.shared.camera_id)
            .field("url", &self.shared.masked_url)
            .field("state", &self.shared.status.lock().state)
            .finish()
    }
}

impl CameraHandle {
    /// Spawns the supervisor (and, per ffmpeg session, reader + stderr) threads.
    ///
    /// `sink` runs on the reader thread for every frame, in order, and is never called
    /// concurrently with itself. It must be fast: push into a bounded queue (`try_send`) and
    /// return. While the sink blocks, ffmpeg is paused (back-pressure):
    /// * local files simply wait for it (no frame is skipped);
    /// * a live source is disconnected once the sink has blocked for `read_timeout_ms`
    ///   (`last_error` says so), and the camera reconnects only after the sink has returned —
    ///   a stuck sink therefore never multiplies threads or opens extra camera sessions.
    ///
    /// The sink must not panic: with `panic = "abort"` (the workspace release profile) a
    /// panic terminates the process. In unwinding builds a panicking sink only loses its frame
    /// (counted in [`CameraStatus::frames_dropped`]).
    ///
    /// Returns an error only for invalid non-URL settings (fps, size, transport, hwaccel,
    /// ffmpeg path) or when threads cannot be created; a bad URL never fails here — the camera
    /// goes to [`CameraState::Failed`], unreachable sources to [`CameraState::Backoff`].
    pub fn start(cfg: CameraConfig, sink: impl Fn(VideoFrame) + Send + Sync + 'static) -> anyhow::Result<Self> {
        Self::start_with_drop_counter(cfg, DropCounter::new(), sink)
    }

    /// Like [`start`](Self::start); `drops` (cloned into the sink) is added to
    /// [`CameraStatus::frames_dropped`] so downstream queue overflows are visible per camera.
    pub fn start_with_drop_counter(
        cfg: CameraConfig,
        drops: DropCounter,
        sink: impl Fn(VideoFrame) + Send + Sync + 'static,
    ) -> anyhow::Result<Self> {
        cfg.validate_settings()?;
        let source = Source::parse(&cfg.url);
        let shared = Arc::new(Shared::new(cfg, drops));
        let source = match source {
            Ok(source) => source,
            Err(e) => {
                shared.fail(e.to_string());
                return Ok(Self { shared, supervisor: None });
            }
        };
        if let Some(hint) = &shared.url_hint {
            warn!(camera = %shared.camera_id, url = %shared.masked_url, "{hint}");
        }
        let sink: Arc<SinkFn> = Arc::new(sink);
        let worker = Arc::clone(&shared);
        let supervisor = thread::Builder::new()
            .name(thread_name(&shared.camera_id, ""))
            .spawn(move || supervisor_main(&worker, &source, &sink))?;
        info!(camera = %shared.camera_id, url = %shared.masked_url, fps = shared.cfg.fps, "camera worker started");
        Ok(Self {
            shared,
            supervisor: Some(supervisor),
        })
    }

    /// Current health snapshot.
    pub fn status(&self) -> CameraStatus {
        let now = Instant::now();
        let status = self.shared.status.lock();
        let fps_in = if status.state.is_streaming() { status.fps.rate(now) } else { 0.0 };
        CameraStatus {
            state: status.state.clone(),
            fps_in,
            frames_total: status.frames_total,
            frames_dropped: status.frames_dropped.saturating_add(self.shared.drops.get()),
            reconnects: status.reconnects,
            last_frame_ms: status.last_frame_ms,
            last_error: status.last_error.clone(),
            width: status.width,
            height: status.height,
        }
    }

    /// Most recent frame (kept after disconnects; check `ts_ms` for freshness). Cheap: the
    /// pixel buffer is shared, not copied.
    pub fn latest_frame(&self) -> Option<VideoFrame> {
        self.shared.latest.lock().clone()
    }

    /// The configuration this worker was started with.
    pub fn config(&self) -> &CameraConfig {
        &self.shared.cfg
    }

    /// Camera id (same as `config().id`).
    pub fn id(&self) -> &str {
        &self.shared.camera_id
    }

    /// Process id of the running ffmpeg, if a session is active (diagnostics).
    pub fn ffmpeg_pid(&self) -> Option<u32> {
        match self.shared.child_pid.load(Ordering::SeqCst) {
            0 => None,
            pid => Some(pid),
        }
    }

    /// `true` while the supervisor thread is alive (not stopped, failed or finished).
    pub fn is_running(&self) -> bool {
        self.supervisor.as_ref().is_some_and(|h| !h.is_finished())
    }

    /// Stops the worker: kills ffmpeg and joins the threads, returning within 3 s. Blocking
    /// call: from async code use `spawn_blocking`.
    ///
    /// A reader thread that is stuck inside a blocking sink cannot be joined without waiting
    /// for the sink, which would break the 3 s bound; it is detached instead. There is at most
    /// one such thread per camera, it delivers no further frames, and it exits as soon as the
    /// sink returns.
    pub fn stop(mut self) {
        self.shutdown();
    }

    fn shutdown(&mut self) {
        let Some(supervisor) = self.supervisor.take() else {
            return;
        };
        self.shared.stop.store(true, Ordering::SeqCst);
        self.shared.notify();
        let deadline = Instant::now() + STOP_WAIT;
        while !supervisor.is_finished() && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(5));
        }
        if supervisor.is_finished() {
            if supervisor.join().is_err() {
                error!(camera = %self.shared.camera_id, "camera supervisor panicked");
            }
        } else {
            warn!(camera = %self.shared.camera_id, "camera worker did not stop within 3 s; detaching it");
        }
        let mut status = self.shared.status.lock();
        if !matches!(status.state, CameraState::Failed { .. }) {
            status.state = CameraState::Stopped;
        }
        info!(camera = %self.shared.camera_id, "camera worker stopped");
    }
}

impl Drop for CameraHandle {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// RTSP transport for the next attempt; `auto` alternates TCP/UDP every two failed attempts
/// and sticks to whatever delivered frames.
#[derive(Debug)]
struct TransportPicker {
    mode: Option<TransportMode>,
    use_udp: bool,
    failures: u32,
}

impl TransportPicker {
    fn new(mode: TransportMode, rtsp: bool) -> Self {
        Self {
            mode: rtsp.then_some(mode),
            use_udp: false,
            failures: 0,
        }
    }

    fn current(&self) -> Option<&str> {
        match self.mode.as_ref()? {
            TransportMode::Fixed(t) => Some(t),
            TransportMode::Auto => Some(if self.use_udp { "udp" } else { "tcp" }),
        }
    }

    fn on_success(&mut self) {
        self.failures = 0;
    }

    /// Returns `true` when the transport was switched.
    fn on_failure(&mut self) -> bool {
        if self.mode != Some(TransportMode::Auto) {
            return false;
        }
        self.failures += 1;
        if self.failures % 2 == 0 {
            self.use_udp = !self.use_udp;
            return true;
        }
        false
    }
}

/// Reconnect policy applied after a lost session: RTSP transport alternation (`auto`), backoff
/// reset after a healthy session, and the delay before the next attempt.
#[derive(Debug)]
struct Reconnect {
    backoff: Backoff,
    transport: TransportPicker,
}

impl Reconnect {
    /// RTSP transport for the next attempt (`None` for other sources).
    fn transport(&self) -> Option<&str> {
        self.transport.current()
    }

    /// Records a lost session that delivered `frames` frames over `streamed`; returns the delay
    /// before the next attempt and whether the RTSP transport was switched.
    fn after_lost(&mut self, frames: u64, streamed: Duration) -> (Duration, bool) {
        let switched = if frames > 0 {
            self.transport.on_success();
            false
        } else {
            self.transport.on_failure()
        };
        if streamed >= HEALTHY_SESSION {
            self.backoff.reset();
        }
        (self.backoff.next_delay(), switched)
    }
}

/// Reader thread of an ended session that was still inside the sink at teardown. It delivers
/// nothing more (its session is closed); the next session waits until it has left the sink.
#[derive(Debug)]
struct PendingReader {
    handle: JoinHandle<ReaderExit>,
    progress: Arc<Progress>,
    started: Instant,
}

impl PendingReader {
    /// `true` once the reader can no longer call the sink: finished, or outside the sink (a
    /// closed session never enters it again).
    fn released(&self) -> bool {
        self.handle.is_finished() || self.progress.in_sink_since().is_none()
    }

    /// How long the reader has been inside the sink.
    fn blocked_for(&self) -> Duration {
        self.progress
            .in_sink_since()
            .map_or(Duration::ZERO, |entered| self.started.elapsed().saturating_sub(entered))
    }
}

/// What the supervisor learned across sessions.
#[derive(Debug, Default)]
struct SessionCtx {
    /// Cached probe result (native size survives reconnects; forced `scale` keeps the layout).
    native: Option<ProbeInfo>,
    /// The codec could not be determined (v4l2m2m falls back to software).
    codec_unknown: bool,
    /// Hardware decoding failed to start; use software decoding from now on.
    hw_disabled: bool,
    /// The raw-pipe bandwidth warning was logged (once per camera, not per reconnect).
    bandwidth_warned: bool,
    /// Reader of the previous session that is still inside a blocked sink.
    pending_reader: Option<PendingReader>,
}

#[derive(Debug)]
enum SessionOutcome {
    /// Stop was requested.
    Stopped,
    /// A non-looping file played to its end.
    Finished,
    /// Retrying cannot help.
    Fatal(String),
    /// Connection lost or never established; retry after backoff.
    Lost { frames: u64, streamed: Duration, error: String },
}

fn lost(error: impl Into<String>) -> SessionOutcome {
    SessionOutcome::Lost {
        frames: 0,
        streamed: Duration::ZERO,
        error: error.into(),
    }
}

fn supervisor_main(shared: &Arc<Shared>, source: &Source, sink: &Arc<SinkFn>) {
    // Turns an internal panic into a `Failed` camera in unwinding builds; with
    // `panic = "abort"` (the workspace release profile) any panic ends the process instead.
    let run = panic::catch_unwind(AssertUnwindSafe(|| supervise(shared, source, sink)));
    shared.child_pid.store(0, Ordering::SeqCst);
    if let Err(payload) = run {
        let message = payload
            .downcast_ref::<&str>()
            .map(|s| (*s).to_owned())
            .or_else(|| payload.downcast_ref::<String>().cloned())
            .unwrap_or_else(|| "unknown panic".to_owned());
        shared.fail(format!("internal error in camera worker: {message}"));
    }
}

fn supervise(shared: &Arc<Shared>, source: &Source, sink: &Arc<SinkFn>) {
    let cfg = &shared.cfg;
    let mode = cfg.transport_mode().unwrap_or(TransportMode::Fixed("tcp".into()));
    let mut reconnect = Reconnect {
        backoff: Backoff::new(cfg.reconnect_initial_ms, cfg.reconnect_max_ms),
        transport: TransportPicker::new(mode, source.is_rtsp()),
    };
    let mut ctx = SessionCtx::default();
    let mut attempts: u64 = 0;
    while !shared.stopping() {
        if wait_for_pending_reader(shared, &mut ctx) {
            break;
        }
        if attempts > 0 {
            shared.status.lock().reconnects += 1;
        }
        attempts += 1;
        shared.set_state(CameraState::Connecting);
        match run_session(shared, source, &mut ctx, reconnect.transport(), sink) {
            SessionOutcome::Stopped => break,
            SessionOutcome::Finished => {
                info!(camera = %shared.camera_id, "end of file reached; camera stopped");
                shared.set_state(CameraState::Stopped);
                return;
            }
            SessionOutcome::Fatal(error) => {
                shared.fail(error);
                return;
            }
            SessionOutcome::Lost { frames, streamed, error } => {
                let error = match &shared.url_hint {
                    Some(hint) if frames == 0 => format!("{error} ({hint})"),
                    _ => error,
                };
                let error = shared.scrubber.scrub(&error);
                shared.record_error(&error);
                let (delay, switched) = reconnect.after_lost(frames, streamed);
                if switched {
                    info!(camera = %shared.camera_id, transport = reconnect.transport().unwrap_or("?"), "switching RTSP transport");
                }
                let retry_in_ms = u64::try_from(delay.as_millis()).unwrap_or(u64::MAX);
                warn!(
                    camera = %shared.camera_id,
                    url = %shared.masked_url,
                    retry_in_ms,
                    error = %error,
                    "camera connection lost; reconnecting"
                );
                shared.set_state(CameraState::Backoff { retry_in_ms });
                if shared.sleep(delay) {
                    break;
                }
            }
        }
    }
    shared.set_state(CameraState::Stopped);
}

/// Waits until the reader of the previous session can no longer call the sink, so that the
/// sink never runs twice at once and blocked readers cannot pile up across reconnects. The
/// camera stays in `Backoff` with an explanatory `last_error` meanwhile. Returns `true` when
/// stop was requested (the reader is then detached; it exits when the sink returns).
fn wait_for_pending_reader(shared: &Shared, ctx: &mut SessionCtx) -> bool {
    let Some(pending) = ctx.pending_reader.take() else {
        return false;
    };
    let mut seen = shared.generation();
    let mut warned = false;
    loop {
        if pending.released() {
            if pending.handle.is_finished() && pending.handle.join().is_err() {
                error!(camera = %shared.camera_id, "frame reader panicked");
            }
            info!(camera = %shared.camera_id, "frame sink returned; reconnecting");
            return false;
        }
        if shared.stopping() {
            return true;
        }
        let message = format!(
            "frame sink blocked for {:.0} s; the camera reconnects once it returns",
            pending.blocked_for().as_secs_f64()
        );
        if !std::mem::replace(&mut warned, true) {
            warn!(camera = %shared.camera_id, "{message}");
        }
        shared.record_error(&message);
        shared.set_state(CameraState::Backoff {
            retry_in_ms: u64::try_from(SINK_WAIT_REFRESH.as_millis()).unwrap_or(u64::MAX),
        });
        shared.wait(&mut seen, SINK_WAIT_REFRESH);
    }
}

/// Converts a duration since session start into a stored stamp (ms + 1; 0 means "none").
fn stamp(since_start: Duration) -> u64 {
    u64::try_from(since_start.as_millis()).unwrap_or(u64::MAX - 1).saturating_add(1)
}

/// Inverse of [`stamp`].
fn unstamp(value: u64) -> Option<Duration> {
    value.checked_sub(1).map(Duration::from_millis)
}

/// Session-scoped progress shared between the reader and the supervisor. Times are stamps
/// (see [`stamp`]) relative to the session start.
#[derive(Debug, Default)]
struct Progress {
    frames: AtomicU64,
    /// First / last frame arrival.
    first_ms: AtomicU64,
    last_ms: AtomicU64,
    /// Last sign of life of the reader: a frame arrival or a return from the sink.
    activity_ms: AtomicU64,
    /// When the reader entered the sink; 0 while it is outside.
    sink_since_ms: AtomicU64,
    /// Set when the supervisor ends the session: the reader delivers no further frames.
    closed: AtomicBool,
}

impl Progress {
    fn mark(&self, since_start: Duration) {
        let ms = stamp(since_start);
        let _ = self.first_ms.compare_exchange(0, ms, Ordering::SeqCst, Ordering::SeqCst);
        self.last_ms.store(ms, Ordering::SeqCst);
        self.activity_ms.store(ms, Ordering::SeqCst);
        self.frames.fetch_add(1, Ordering::SeqCst);
    }

    /// Announces a delivery; must precede the reader's `is_closed` check (see module docs).
    fn enter_sink(&self, since_start: Duration) {
        self.sink_since_ms.store(stamp(since_start), Ordering::SeqCst);
    }

    fn leave_sink(&self, since_start: Duration) {
        self.activity_ms.store(stamp(since_start), Ordering::SeqCst);
        self.sink_since_ms.store(0, Ordering::SeqCst);
    }

    /// When the reader entered the sink, while it is inside.
    fn in_sink_since(&self) -> Option<Duration> {
        unstamp(self.sink_since_ms.load(Ordering::SeqCst))
    }

    fn frames(&self) -> u64 {
        self.frames.load(Ordering::SeqCst)
    }

    /// Last frame arrival or sink return.
    fn last_activity(&self) -> Option<Duration> {
        unstamp(self.activity_ms.load(Ordering::SeqCst))
    }

    fn streamed(&self) -> Duration {
        let first = self.first_ms.load(Ordering::SeqCst);
        let last = self.last_ms.load(Ordering::SeqCst);
        Duration::from_millis(last.saturating_sub(first))
    }

    fn close(&self) {
        self.closed.store(true, Ordering::SeqCst);
    }

    fn is_closed(&self) -> bool {
        self.closed.load(Ordering::SeqCst)
    }
}

/// Last stderr lines of a session.
#[derive(Debug, Default)]
struct StderrTail {
    lines: VecDeque<String>,
    /// What is wrong, when a line says it clearly; those after it often do not.
    cause: Option<String>,
}

impl StderrTail {
    fn push(&mut self, line: String) {
        if self.lines.len() == STDERR_TAIL_LINES {
            self.lines.pop_front();
        }
        self.lines.push_back(line);
    }

    fn text(&self) -> String {
        self.lines.iter().map(String::as_str).collect::<Vec<_>>().join("\n")
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SessionEnd {
    Stop,
    ReaderDone,
    /// No frame for the read timeout (or, before the first frame, the connect timeout).
    Stall { had_frames: bool },
    /// A live source was paused by a sink that did not return for the read timeout.
    SinkBlocked(Duration),
}

/// How the reader thread ended.
#[derive(Debug)]
enum ReaderExit {
    Eof,
    Partial(usize),
    Error(String),
    Closed,
}

/// Probe-derived knowledge and output geometry for one session.
fn plan_size(
    shared: &Shared,
    source: &Source,
    input: &ffmpeg::Input,
    ctx: &mut SessionCtx,
    transport: Option<&str>,
    hw: &HwMode,
) -> Result<(u32, u32), SessionOutcome> {
    let cfg = &shared.cfg;
    let need_size = (cfg.width.is_none() || cfg.height.is_none()) && ctx.native.is_none();
    let need_codec = *hw == HwMode::V4l2m2m
        && !ctx.hw_disabled
        && !ctx.codec_unknown
        && ctx.native.as_ref().is_none_or(|n| n.codec.is_none());
    if need_size || need_codec {
        let cancel = || shared.stopping();
        match ffmpeg::probe(cfg, input, transport, cfg.connect_timeout(), &shared.scrubber, &cancel) {
            Ok(info) => {
                info!(
                    camera = %shared.camera_id,
                    width = info.width,
                    height = info.height,
                    codec = info.codec.as_deref().unwrap_or("?"),
                    "probed source"
                );
                ctx.codec_unknown = info.codec.is_none();
                ctx.native = Some(info);
            }
            Err(CameraError::Cancelled) => return Err(SessionOutcome::Stopped),
            Err(e) if need_size => {
                let message = format!("could not determine the frame size: {e}");
                return Err(match (source, &e) {
                    (Source::File(_), CameraError::Ffmpeg(_)) => SessionOutcome::Fatal(message),
                    _ => lost(message),
                });
            }
            Err(e) => {
                warn!(camera = %shared.camera_id, error = %e, "codec detection failed; using software decoding");
                ctx.codec_unknown = true;
            }
        }
    }
    let native = ctx.native.as_ref().map(|n| (n.width, n.height));
    let size = ffmpeg::output_size(cfg.width, cfg.height, native).and_then(|size| ffmpeg::fit(size, cfg.fit));
    let Some((width, height)) = size else {
        return Err(lost("frame size unknown"));
    };
    if let Err(e) = ffmpeg::check_frame_size(width, height) {
        return Err(SessionOutcome::Fatal(e.to_string()));
    }
    Ok((width, height))
}

fn run_session(
    shared: &Arc<Shared>,
    source: &Source,
    ctx: &mut SessionCtx,
    transport: Option<&str>,
    sink: &Arc<SinkFn>,
) -> SessionOutcome {
    let cfg = &shared.cfg;
    if let Err(e) = ffmpeg::check_local_file(source) {
        return SessionOutcome::Fatal(e.to_string());
    }
    let cancel = || shared.stopping();
    let input = match ffmpeg::resolve_input(source, cfg, cfg.connect_timeout(), &cancel) {
        Ok(input) => input,
        Err(CameraError::Cancelled) => return SessionOutcome::Stopped,
        Err(e) => return lost(e.to_string()),
    };
    let hw = cfg.hw_mode().unwrap_or(HwMode::Software);
    let (width, height) = match plan_size(shared, source, &input, ctx, transport, &hw) {
        Ok(size) => size,
        Err(outcome) => return outcome,
    };
    let Some(frame_len) = VideoFrame::expected_len(width, height) else {
        return SessionOutcome::Fatal(format!("frame size {width}x{height} overflows"));
    };
    {
        let mut status = shared.status.lock();
        status.width = width;
        status.height = height;
        status.fps.clear();
    }
    let bytes_per_sec = frame_len as f64 * f64::from(cfg.fps);
    if bytes_per_sec > PIPE_WARN_BYTES_PER_SEC && !ctx.bandwidth_warned {
        ctx.bandwidth_warned = true;
        warn!(
            camera = %shared.camera_id,
            width,
            height,
            fps = cfg.fps,
            "raw frame bandwidth is {:.0} MB/s; set width/height or use the camera's sub-stream",
            bytes_per_sec / 1e6
        );
    }

    let (hwaccel, decoder) = match (&hw, ctx.hw_disabled) {
        (_, true) | (HwMode::Software, _) => (None, None),
        (HwMode::Hwaccel(name), _) => (Some(name.as_str()), None),
        (HwMode::V4l2m2m, _) => (
            None,
            ctx.native.as_ref().and_then(|n| n.codec.as_deref()).and_then(ffmpeg::v4l2m2m_decoder),
        ),
    };
    let hw_active = hwaccel.is_some() || decoder.is_some();
    let args = ffmpeg::stream_args(cfg, &input, transport, hwaccel, decoder, width, height);
    debug!(camera = %shared.camera_id, command = %mask_args(&args, &shared.scrubber).join(" "), "starting ffmpeg");

    let mut command = process::helper_command(&cfg.ffmpeg_path, cfg.http_proxy.as_deref());
    command.args(&args).stdout(Stdio::piped()).stderr(Stdio::piped());
    let mut child = match process::spawn(&mut command, &cfg.ffmpeg_path) {
        Ok(child) => child,
        Err(e) => return lost(e.to_string()),
    };
    let (Some(stdout), Some(stderr)) = (child.take_stdout(), child.take_stderr()) else {
        return lost("ffmpeg pipes are unavailable");
    };
    shared.child_pid.store(child.pid(), Ordering::SeqCst);

    let tail = Arc::new(Mutex::new(StderrTail::default()));
    let stderr_thread = {
        let shared = Arc::clone(shared);
        let tail = Arc::clone(&tail);
        process::spawn_line_reader(thread_name(&shared.camera_id, "err"), stderr, move |line| {
            // Scrub first, then shorten: a cut could otherwise split a credential so that the
            // scrubber no longer recognizes it.
            let clean = process::clip(&shared.scrubber.scrub(line), process::MAX_STORED_LINE);
            debug!(camera = %shared.camera_id, "ffmpeg: {clean}");
            shared.record_error(&clean);
            let mut tail = tail.lock();
            if let Some(e) = ffmpeg::too_large(&shared.cfg, &clean) {
                tail.cause = Some(e.to_string());
            }
            tail.push(clean);
        })
    };
    let stderr_thread = match stderr_thread {
        Ok(handle) => handle,
        Err(e) => {
            shared.child_pid.store(0, Ordering::SeqCst);
            return lost(format!("could not start the ffmpeg stderr reader: {e}"));
        }
    };

    let progress = Arc::new(Progress::default());
    let started = Instant::now();
    let mut seen = shared.generation();
    let reader = {
        let job = ReaderJob {
            shared: Arc::clone(shared),
            progress: Arc::clone(&progress),
            sink: Arc::clone(sink),
            width,
            height,
            frame_len,
            started,
        };
        thread::Builder::new()
            .name(thread_name(&shared.camera_id, "read"))
            .spawn(move || job.run(stdout))
    };
    let reader = match reader {
        Ok(handle) => handle,
        Err(e) => {
            child.kill_and_reap(KILL_WAIT);
            shared.child_pid.store(0, Ordering::SeqCst);
            join_bounded(stderr_thread, SESSION_JOIN_WAIT);
            return lost(format!("could not start the frame reader: {e}"));
        }
    };

    // Watchdog loop.
    let read_timeout = cfg.read_timeout();
    let first_frame_timeout = cfg.connect_timeout();
    let mut slow_sink_warned = false;
    let end = loop {
        if shared.stopping() {
            break SessionEnd::Stop;
        }
        if reader.is_finished() {
            break SessionEnd::ReaderDone;
        }
        let elapsed = started.elapsed();
        if let Some(entered) = progress.in_sink_since() {
            // ffmpeg is paused by the consumer, not stalled. A file just waits; a live source
            // is let go after the read timeout (no stale backlog, no camera session held open).
            let busy = elapsed.saturating_sub(entered);
            if busy >= read_timeout {
                if !input.file {
                    break SessionEnd::SinkBlocked(busy);
                }
                if !std::mem::replace(&mut slow_sink_warned, true) {
                    warn!(
                        camera = %shared.camera_id,
                        busy_s = busy.as_secs_f32(),
                        "frame sink is slow; file playback waits for it"
                    );
                }
            }
            let left = read_timeout.saturating_sub(busy);
            shared.wait(&mut seen, if left.is_zero() { TICK } else { TICK.min(left) });
            continue;
        }
        let (idle, limit) = match progress.last_activity() {
            Some(at) => (elapsed.saturating_sub(at), read_timeout),
            None => (elapsed, first_frame_timeout),
        };
        if idle >= limit {
            break SessionEnd::Stall {
                had_frames: progress.frames() > 0,
            };
        }
        shared.wait(&mut seen, TICK.min(limit - idle));
    };

    // Teardown: no further deliveries, ffmpeg gone, threads joined (bounded).
    progress.close();
    let exit_status = match end {
        SessionEnd::ReaderDone => child
            .wait_timeout(NATURAL_EXIT_WAIT)
            .or_else(|| child.kill_and_reap(KILL_WAIT)),
        SessionEnd::Stop | SessionEnd::Stall { .. } | SessionEnd::SinkBlocked(_) => child.kill_and_reap(KILL_WAIT),
    };
    drop(child);
    shared.child_pid.store(0, Ordering::SeqCst);
    let reader_exit = if process::wait_finished(&reader, SESSION_JOIN_WAIT) {
        reader.join().ok()
    } else if progress.in_sink_since().is_some() {
        // Still inside the sink: it delivers nothing more (the session is closed), but the next
        // session must not call the sink while it is there. The supervisor waits for it.
        ctx.pending_reader = Some(PendingReader {
            handle: reader,
            progress: Arc::clone(&progress),
            started,
        });
        None
    } else {
        // Blocked reading a pipe whose ffmpeg would not die; it can never reach the sink again.
        warn!(camera = %shared.camera_id, "frame reader did not finish; detaching it");
        None
    };
    join_bounded(stderr_thread, SESSION_JOIN_WAIT);

    let frames = progress.frames();
    let streamed = progress.streamed();
    let stderr_text = tail.lock().text();
    let cause = tail.lock().cause.take();
    let stderr_tail = cause.unwrap_or_else(|| last_lines(&stderr_text, 3));
    let with_tail = |message: String| {
        if stderr_tail.is_empty() { message } else { format!("{message}: {stderr_tail}") }
    };

    if hw_active && frames == 0 && end != SessionEnd::Stop && looks_like_hw_failure(&stderr_text) {
        ctx.hw_disabled = true;
        warn!(camera = %shared.camera_id, "hardware decoding failed to start; falling back to software decoding");
        return SessionOutcome::Lost {
            frames,
            streamed,
            error: with_tail("hardware decoding failed; retrying with software decoding".into()),
        };
    }

    match end {
        SessionEnd::Stop => SessionOutcome::Stopped,
        SessionEnd::SinkBlocked(busy) => SessionOutcome::Lost {
            frames,
            streamed,
            error: format!(
                "frame sink blocked for {:.1} s (it must return quickly); ffmpeg stopped, the camera \
                 reconnects once the sink returns",
                busy.as_secs_f32()
            ),
        },
        SessionEnd::Stall { had_frames: true } => SessionOutcome::Lost {
            frames,
            streamed,
            error: with_tail(format!(
                "stream stalled: no frame for {:.1} s, ffmpeg restarted",
                read_timeout.as_secs_f32()
            )),
        },
        SessionEnd::Stall { had_frames: false } => SessionOutcome::Lost {
            frames,
            streamed,
            error: with_tail(format!(
                "no video received within {:.1} s, ffmpeg restarted",
                first_frame_timeout.as_secs_f32()
            )),
        },
        SessionEnd::ReaderDone => {
            let is_file = matches!(source, Source::File(_));
            if is_file && !cfg.loop_file && frames > 0 {
                if !exit_status.is_some_and(|s| s.success()) {
                    warn!(camera = %shared.camera_id, error = %stderr_tail, "file playback ended with an error");
                }
                return SessionOutcome::Finished;
            }
            let message = with_tail(describe_exit(exit_status, reader_exit.as_ref(), frames));
            if is_file && frames == 0 {
                SessionOutcome::Fatal(message)
            } else {
                SessionOutcome::Lost { frames, streamed, error: message }
            }
        }
    }
}

/// Thread name for a camera's worker threads. Camera ids come from user input: control
/// characters (an interior NUL would make the thread spawn fail) are replaced and long ids
/// shortened.
fn thread_name(id: &str, role: &str) -> String {
    let id: String = id.chars().take(24).map(|c| if c.is_control() { '_' } else { c }).collect();
    if role.is_empty() { format!("cam-{id}") } else { format!("cam-{id}-{role}") }
}

fn describe_exit(status: Option<ExitStatus>, reader: Option<&ReaderExit>, frames: u64) -> String {
    let code = match status {
        Some(s) => match s.code() {
            Some(code) => format!("exit code {code}"),
            None => "terminated by a signal".to_owned(),
        },
        None => "did not exit".to_owned(),
    };
    let what = if frames == 0 { "ffmpeg ended before delivering video" } else { "ffmpeg stream ended" };
    let detail = match reader {
        Some(ReaderExit::Error(e)) => format!("; read error: {e}"),
        Some(ReaderExit::Partial(n)) => format!("; truncated frame ({n} bytes) discarded"),
        _ => String::new(),
    };
    format!("{what} ({code}){detail}")
}

fn looks_like_hw_failure(stderr: &str) -> bool {
    const PATTERNS: &[&str] = &[
        "hwaccel",
        "hardware",
        "device creation failed",
        "no device available",
        "failed setup for format",
        "error while opening decoder",
        "v4l2",
        "cuda",
        "qsv",
        "vaapi",
        "d3d11",
        "dxva",
        "videotoolbox",
        "nvdec",
        "cuvid",
        "drm",
    ];
    let lower = stderr.to_ascii_lowercase();
    PATTERNS.iter().any(|p| lower.contains(p))
}

/// Everything the reader thread needs.
struct ReaderJob {
    shared: Arc<Shared>,
    progress: Arc<Progress>,
    sink: Arc<SinkFn>,
    width: u32,
    height: u32,
    frame_len: usize,
    started: Instant,
}

impl ReaderJob {
    fn run(self, mut stdout: ChildStdout) -> ReaderExit {
        let exit = self.read_loop(&mut stdout);
        self.shared.notify();
        exit
    }

    fn read_loop(&self, stdout: &mut ChildStdout) -> ReaderExit {
        let shared = &self.shared;
        let mut pool = BufferPool::new(self.frame_len);
        let mut first = true;
        loop {
            let mut buf = pool.take();
            match read_frame(stdout, &mut buf) {
                Ok(ReadStatus::Full) => {}
                Ok(ReadStatus::Eof) => return ReaderExit::Eof,
                Ok(ReadStatus::Partial(n)) => {
                    if !self.progress.is_closed() {
                        shared.status.lock().frames_dropped += 1;
                    }
                    return ReaderExit::Partial(n);
                }
                Err(e) => return ReaderExit::Error(e.to_string()),
            }
            // Announce the delivery before checking `closed` (see the module docs): either the
            // supervisor sees this reader in the sink and waits, or this reader sees the
            // closed session and delivers nothing.
            self.progress.enter_sink(self.started.elapsed());
            if self.progress.is_closed() || shared.stopping() {
                self.progress.leave_sink(self.started.elapsed());
                return ReaderExit::Closed;
            }
            let arrived = Instant::now();
            let ts_ms = shared.next_ts();
            let seq = shared.seq.fetch_add(1, Ordering::SeqCst) + 1;
            let data = Arc::new(buf);
            pool.keep(&data);
            let frame = VideoFrame {
                camera_id: Arc::clone(&shared.camera_id),
                seq,
                ts_ms,
                width: self.width,
                height: self.height,
                data,
            };
            self.progress.mark(arrived.saturating_duration_since(self.started));
            {
                let mut status = shared.status.lock();
                status.frames_total += 1;
                status.last_frame_ms = Some(ts_ms);
                status.fps.record(arrived);
                if first {
                    status.state = CameraState::Streaming;
                }
            }
            if first {
                first = false;
                info!(camera = %shared.camera_id, width = self.width, height = self.height, "camera streaming");
            }
            *shared.latest.lock() = Some(frame.clone());
            // Only effective in unwinding builds; with `panic = "abort"` a sink panic ends the
            // process (documented on `CameraHandle::start`).
            let delivered = panic::catch_unwind(AssertUnwindSafe(|| (*self.sink)(frame)));
            self.progress.leave_sink(self.started.elapsed());
            if delivered.is_err() {
                error!(camera = %shared.camera_id, seq, "frame sink panicked; frame dropped");
                shared.status.lock().frames_dropped += 1;
            }
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
enum ReadStatus {
    Full,
    Eof,
    Partial(usize),
}

/// Fills `buf` completely, or reports a clean EOF / a truncated frame.
fn read_frame(reader: &mut impl Read, buf: &mut [u8]) -> io::Result<ReadStatus> {
    let mut filled = 0;
    while filled < buf.len() {
        match reader.read(&mut buf[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) if e.kind() == io::ErrorKind::BrokenPipe => break,
            Err(e) => return Err(e),
        }
    }
    Ok(match filled {
        0 if !buf.is_empty() => ReadStatus::Eof,
        n if n == buf.len() => ReadStatus::Full,
        n => ReadStatus::Partial(n),
    })
}

/// Recycles frame buffers once every consumer has dropped them.
struct BufferPool {
    len: usize,
    recent: VecDeque<Arc<Vec<u8>>>,
}

impl BufferPool {
    fn new(len: usize) -> Self {
        Self {
            len,
            recent: VecDeque::with_capacity(BUFFER_POOL_SIZE),
        }
    }

    fn take(&mut self) -> Vec<u8> {
        let free = self
            .recent
            .iter()
            .position(|b| Arc::strong_count(b) == 1 && Arc::weak_count(b) == 0);
        if let Some(buf) = free.and_then(|i| self.recent.remove(i)) {
            match Arc::try_unwrap(buf) {
                Ok(buf) if buf.len() == self.len => return buf,
                Ok(_) => {}
                Err(shared) => self.recent.push_back(shared),
            }
        }
        vec![0; self.len]
    }

    fn keep(&mut self, buf: &Arc<Vec<u8>>) {
        if self.recent.len() == BUFFER_POOL_SIZE {
            self.recent.pop_front();
        }
        self.recent.push_back(Arc::clone(buf));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn handle_and_frame_types_are_thread_safe() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<CameraHandle>();
        assert_send_sync::<VideoFrame>();
        assert_send_sync::<CameraStatus>();
        assert_send_sync::<DropCounter>();
        fn assert_send<T: Send>() {}
        assert_send::<crate::MotionGate>();
    }

    #[test]
    fn state_serialises_with_a_state_tag() {
        let json = |s: &CameraState| serde_json::to_string(s).unwrap_or_default();
        assert_eq!(json(&CameraState::Streaming), r#"{"state":"streaming"}"#);
        assert_eq!(json(&CameraState::Backoff { retry_in_ms: 1500 }), r#"{"state":"backoff","retry_in_ms":1500}"#);
        assert_eq!(json(&CameraState::Failed { error: "x".into() }), r#"{"state":"failed","error":"x"}"#);
        let back: CameraState = serde_json::from_str(r#"{"state":"backoff","retry_in_ms":7}"#)
            .unwrap_or(CameraState::Stopped);
        assert_eq!(back, CameraState::Backoff { retry_in_ms: 7 });
        assert_eq!(CameraState::Backoff { retry_in_ms: 5 }.to_string(), "backoff (retry in 5 ms)");
        assert!(CameraState::Failed { error: String::new() }.is_terminal());
        assert!(!CameraState::Connecting.is_terminal());
    }

    #[test]
    fn status_serialises_all_fields() {
        let status = CameraStatus {
            state: CameraState::Streaming,
            fps_in: 6.0,
            frames_total: 10,
            frames_dropped: 1,
            reconnects: 2,
            last_frame_ms: Some(1),
            last_error: None,
            width: 1280,
            height: 720,
        };
        let value: serde_json::Value = serde_json::to_value(&status).unwrap_or_default();
        assert_eq!(value["state"]["state"], "streaming");
        assert_eq!(value["width"], 1280);
        assert_eq!(value["reconnects"], 2);
        assert!(value["last_error"].is_null());
    }

    #[test]
    fn fps_meter_measures_and_decays() {
        let mut meter = FpsMeter::new(5.0);
        let t0 = Instant::now();
        assert_eq!(meter.rate(t0), 0.0);
        for i in 0..11 {
            meter.record(t0 + Duration::from_millis(200 * i));
        }
        let now = t0 + Duration::from_millis(2_000);
        assert!((meter.rate(now) - 5.0).abs() < 0.01, "{}", meter.rate(now));
        assert_eq!(meter.rate(now + Duration::from_secs(10)), 0.0, "stale stream reports 0");
        meter.clear();
        assert_eq!(meter.rate(now), 0.0);
    }

    #[test]
    fn fps_meter_measures_slow_rates_between_frames() {
        // One frame every 10 s / 4 s: a fixed 5 s window would see a single arrival and say 0.
        for fps in [0.1f32, 0.25, 0.01] {
            let mut meter = FpsMeter::new(fps);
            let interval = Duration::from_secs_f64(1.0 / f64::from(fps));
            let t0 = Instant::now();
            assert_eq!(meter.rate(t0), 0.0, "no frames yet");
            meter.record(t0);
            assert_eq!(meter.rate(t0 + interval / 2), 0.0, "one frame is not a rate");
            for i in 1..4u32 {
                meter.record(t0 + interval * i);
            }
            let last = t0 + interval * 3;
            for fraction in [0.0, 0.25, 0.5, 0.99, 1.5, 2.5, 2.99] {
                let rate = meter.rate(last + interval.mul_f64(fraction));
                assert!((rate - fps).abs() <= fps * 0.01, "fps {fps}, {fraction} intervals after a frame: {rate}");
            }
            assert_eq!(meter.rate(last + interval * 4), 0.0, "fps {fps}: stale after 3 missed frames");
        }
    }

    #[test]
    fn timestamps_stay_monotonic_and_close_to_the_wall_clock_under_bursts() {
        // ~7 frames per millisecond for 2 s (non-real-time decoding at 240 fps): the timestamps
        // must neither run away from the wall clock nor jump back when they get too far ahead.
        let mut clock = TsClock::new();
        let base = 1_700_000_000_000i64;
        let mut previous = i64::MIN;
        for i in 0..14_000i64 {
            let now = base + i / 7;
            let ts = clock.next(now);
            assert!(ts >= previous, "frame {i}: timestamp went back from {previous} to {ts}");
            assert!(ts - now <= MAX_TS_LEAD_MS, "frame {i}: {} ms ahead of the wall clock", ts - now);
            previous = ts;
        }
        // After the burst the wall clock is followed again.
        let later = base + 2_000 + MAX_TS_LEAD_MS + 1;
        assert_eq!(clock.next(later), later);
    }

    #[test]
    fn timestamps_are_strictly_increasing_at_normal_rates() {
        let mut clock = TsClock::new();
        let a = clock.next(10_000);
        assert_eq!(a, 10_000);
        assert_eq!(clock.next(10_000), a + 1, "same millisecond");
        assert_eq!(clock.next(10_000), a + 2);
        assert_eq!(clock.next(10_166), 10_166, "the wall clock is followed");
        // a small backward step (NTP) is held, still strictly increasing
        assert_eq!(clock.next(9_700), 10_167);
        assert_eq!(clock.next(9_866), 10_168);
        assert_eq!(clock.next(10_300), 10_300, "caught up");
        // a large correction is followed, as is a forward jump
        assert_eq!(clock.next(5_000), 5_000);
        assert_eq!(clock.next(5_000), 5_001);
        assert_eq!(clock.next(90_000), 90_000);
    }

    #[test]
    fn reconnect_policy_switches_transport_and_resets_backoff_after_healthy_sessions() {
        let mut reconnect = Reconnect {
            backoff: Backoff::with_seed(1_000, 30_000, 11),
            transport: TransportPicker::new(TransportMode::Auto, true),
        };
        let ms = Duration::from_millis;
        assert_eq!(reconnect.transport(), Some("tcp"));
        let (first, switched) = reconnect.after_lost(0, Duration::ZERO);
        assert!(!switched && first >= ms(500) && first <= ms(1_000), "{first:?}");
        let (second, switched) = reconnect.after_lost(0, Duration::ZERO);
        assert!(switched, "two failed attempts switch auto to udp");
        assert_eq!(reconnect.transport(), Some("udp"));
        assert!(second >= ms(1_000) && second <= ms(2_000), "{second:?}");
        for _ in 0..5 {
            reconnect.after_lost(0, Duration::ZERO);
        }
        let transport = reconnect.transport().map(str::to_owned);
        // A short session that delivered frames keeps the transport, but not the backoff.
        let (short, switched) = reconnect.after_lost(20, ms(3_000));
        assert!(!switched && short >= ms(15_000), "{short:?}");
        assert_eq!(reconnect.transport().map(str::to_owned), transport);
        // A healthy session starts over at the initial delay.
        let (reset, _) = reconnect.after_lost(600, HEALTHY_SESSION);
        assert!(reset <= ms(1_000), "{reset:?}");
        // Without RTSP there is no transport to switch.
        let mut file = Reconnect {
            backoff: Backoff::with_seed(100, 200, 1),
            transport: TransportPicker::new(TransportMode::Auto, false),
        };
        assert_eq!(file.transport(), None);
        assert!(!file.after_lost(0, Duration::ZERO).1 && !file.after_lost(0, Duration::ZERO).1);
    }

    #[test]
    fn progress_tracks_sink_occupancy_and_activity() {
        let progress = Progress::default();
        assert_eq!((progress.in_sink_since(), progress.last_activity()), (None, None));
        progress.mark(Duration::from_millis(40));
        progress.enter_sink(Duration::from_millis(41));
        assert_eq!(progress.in_sink_since(), Some(Duration::from_millis(41)));
        assert_eq!(progress.last_activity(), Some(Duration::from_millis(40)));
        progress.leave_sink(Duration::from_millis(5_000));
        assert_eq!(progress.in_sink_since(), None);
        assert_eq!(progress.last_activity(), Some(Duration::from_millis(5_000)), "a slow sink is not a stall");
        assert_eq!(progress.frames(), 1);
        // time zero is a valid stamp, distinct from "never"
        progress.enter_sink(Duration::ZERO);
        assert_eq!(progress.in_sink_since(), Some(Duration::ZERO));
    }

    #[test]
    fn read_frame_reports_full_eof_and_partial() {
        let mut buf = [0u8; 4];
        let mut data = io::Cursor::new(vec![1u8, 2, 3, 4, 5, 6]);
        assert_eq!(read_frame(&mut data, &mut buf).ok(), Some(ReadStatus::Full));
        assert_eq!(buf, [1, 2, 3, 4]);
        assert_eq!(read_frame(&mut data, &mut buf).ok(), Some(ReadStatus::Partial(2)));
        assert_eq!(read_frame(&mut data, &mut buf).ok(), Some(ReadStatus::Eof));
    }

    #[test]
    fn buffer_pool_reuses_only_unshared_buffers() {
        let mut pool = BufferPool::new(8);
        let a = Arc::new(pool.take());
        pool.keep(&a);
        let a_ptr = a.as_ptr();
        // still referenced by `a`: a fresh buffer is allocated
        let b = pool.take();
        assert_ne!(b.as_ptr(), a_ptr);
        drop(a);
        let reused = pool.take();
        assert_eq!(reused.as_ptr(), a_ptr);
        assert_eq!(reused.len(), 8);
    }

    #[test]
    fn transport_picker_alternates_only_in_auto_mode() {
        let mut auto = TransportPicker::new(TransportMode::Auto, true);
        assert_eq!(auto.current(), Some("tcp"));
        assert!(!auto.on_failure());
        assert!(auto.on_failure());
        assert_eq!(auto.current(), Some("udp"));
        auto.on_success();
        assert!(!auto.on_failure());
        assert_eq!(auto.current(), Some("udp"), "a transport that worked is kept");
        let mut fixed = TransportPicker::new(TransportMode::Fixed("udp".into()), true);
        for _ in 0..5 {
            assert!(!fixed.on_failure());
        }
        assert_eq!(fixed.current(), Some("udp"));
        assert_eq!(TransportPicker::new(TransportMode::Auto, false).current(), None);
    }

    #[test]
    fn invalid_settings_fail_start_but_bad_urls_fail_the_camera() {
        let bad_fps = CameraConfig { fps: 0.0, url: "0".into(), ..CameraConfig::default() };
        assert!(CameraHandle::start(bad_fps, |_| {}).is_err());

        let bad_url = CameraConfig { url: "gopher://u:topsecret@x/".into(), ..CameraConfig::default() };
        let handle = CameraHandle::start(bad_url, |_| {}).unwrap_or_else(|e| panic!("start: {e}"));
        let status = handle.status();
        match &status.state {
            CameraState::Failed { error } => {
                assert!(error.contains("unsupported url scheme"), "{error}");
                assert!(!error.contains("topsecret"));
            }
            other => panic!("expected Failed, got {other:?}"),
        }
        assert!(!handle.is_running());
        assert!(handle.latest_frame().is_none());
        assert_eq!(handle.id(), "camera");
        let started = Instant::now();
        handle.stop();
        assert!(started.elapsed() < Duration::from_millis(500));
    }

    #[test]
    fn missing_file_fails_without_retrying() {
        let cfg = CameraConfig { url: "no/such/clip.mp4".into(), width: Some(64), height: Some(48), ..CameraConfig::default() };
        let handle = CameraHandle::start(cfg, |_| {}).unwrap_or_else(|e| panic!("start: {e}"));
        let deadline = Instant::now() + Duration::from_secs(5);
        while !handle.status().state.is_terminal() && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(10));
        }
        let status = handle.status();
        assert!(matches!(status.state, CameraState::Failed { .. }), "{status:?}");
        assert_eq!(status.reconnects, 0);
        assert!(format!("{handle:?}").contains("Failed"));
        handle.stop();
    }

    #[test]
    fn published_errors_are_scrubbed() {
        let cfg = CameraConfig {
            url: "rtsp://admin:Hunter2024@10.0.0.1/user=admin&password=Other5678&channel=1".into(),
            ..CameraConfig::default()
        };
        let shared = Shared::new(cfg, DropCounter::new());
        shared.record_error("ffmpeg: rtsp://admin:Hunter2024@10.0.0.1/user=admin&password=Other5678&channel=1 failed");
        let error = shared.status.lock().last_error.clone().unwrap_or_default();
        assert_eq!(error, "ffmpeg: rtsp://admin:***@10.0.0.1/user=admin&password=***&channel=1 failed");
        shared.fail("cannot open Hunter2024 / Other5678".into());
        let status = shared.status.lock();
        let state = format!("{:?} {:?}", status.state, status.last_error);
        assert!(!state.contains("Hunter2024") && !state.contains("Other5678"), "{state}");
        assert!(matches!(&status.state, CameraState::Failed { error } if error == "cannot open *** / ***"), "{state}");
    }

    #[test]
    fn shared_timestamps_track_the_wall_clock() {
        let shared = Shared::new(CameraConfig::default(), DropCounter::new());
        let before = now_ms();
        let a = shared.next_ts();
        let b = shared.next_ts();
        assert!(a >= before && b > a && b - now_ms() <= MAX_TS_LEAD_MS);
    }

    #[test]
    fn drop_counter_is_reported_in_status() {
        let drops = DropCounter::new();
        let cfg = CameraConfig { url: "gopher://x".into(), ..CameraConfig::default() };
        let handle = CameraHandle::start_with_drop_counter(cfg, drops.clone(), |_| {})
            .unwrap_or_else(|e| panic!("start: {e}"));
        drops.incr();
        drops.add(2);
        assert_eq!(handle.status().frames_dropped, 3);
    }

    #[test]
    fn thread_names_are_sanitised() {
        assert_eq!(thread_name("gate1", ""), "cam-gate1");
        assert_eq!(thread_name("gate1", "read"), "cam-gate1-read");
        assert_eq!(thread_name("a\0b\nc", "err"), "cam-a_b_c-err");
        assert_eq!(thread_name(&"x".repeat(100), "").len(), 4 + 24);
        assert_eq!(thread_name("कैमरा-१", ""), "cam-कैमरा-१", "non-ASCII ids are kept");
    }

    #[test]
    fn hostile_camera_ids_do_not_break_start() {
        let cfg = CameraConfig {
            id: "gate\0one\n".into(),
            url: "no/such/clip.mp4".into(),
            ..CameraConfig::default()
        };
        let handle = CameraHandle::start(cfg, |_| {}).unwrap_or_else(|e| panic!("start: {e}"));
        let deadline = Instant::now() + Duration::from_secs(5);
        while !handle.status().state.is_terminal() && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(10));
        }
        assert!(matches!(handle.status().state, CameraState::Failed { .. }));
        assert_eq!(handle.id(), "gate\0one\n");
        handle.stop();
    }

    #[test]
    fn hw_failure_detection() {
        assert!(looks_like_hw_failure("[h264_v4l2m2m @ 0x1] Could not find a valid device"));
        assert!(looks_like_hw_failure("Device creation failed: -12."));
        assert!(!looks_like_hw_failure("rtsp://cam: Connection refused"));
    }

    #[test]
    fn exit_descriptions() {
        assert_eq!(describe_exit(None, None, 0), "ffmpeg ended before delivering video (did not exit)");
        let partial = describe_exit(None, Some(&ReaderExit::Partial(10)), 3);
        assert!(partial.starts_with("ffmpeg stream ended") && partial.contains("truncated frame (10 bytes)"));
    }
}
