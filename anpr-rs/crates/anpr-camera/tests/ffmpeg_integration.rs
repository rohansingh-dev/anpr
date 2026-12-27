//! Integration tests against real ffmpeg processes.
//!
//! Short synthetic clips (lavfi `testsrc` = moving pattern, `color` = static) are generated
//! once per test run into cargo's integration-test temp dir (`CARGO_TARGET_TMPDIR`). Fake
//! cameras are local TCP sockets: one that accepts and never answers (hung camera), RTSP/HTTP
//! servers answering `404` or rejecting the RTSP transport, and a raw MPEG-TS server that sends
//! a clip and then goes silent (stream stalling after video). Every test is skipped with a
//! message when ffmpeg is not on PATH.

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, PoisonError};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anpr_camera::{
    CameraConfig, CameraError, CameraHandle, CameraState, MotionConfig, MotionGate, VideoFrame, grab_frame,
    probe_size,
};
use crossbeam_channel::Receiver;

struct Clips {
    /// 320x240, 10 fps, 2 s, moving test pattern.
    moving: PathBuf,
    /// 320x240, 10 fps, 2 s, flat grey.
    still: PathBuf,
    /// `moving` with 90-degree display-rotation metadata (None if this ffmpeg cannot write it).
    rotated: Option<PathBuf>,
    /// MPEG-TS bytes of a 320x240, 10 fps, 10 s moving pattern, served by fake network cameras.
    /// Live inputs run with `-fflags nobuffer`, which discards the ~5 s ffmpeg reads while
    /// probing, so one connection yields about 20 frames at 5 fps.
    burst: Arc<Vec<u8>>,
}

fn ffmpeg_available() -> bool {
    Command::new("ffmpeg")
        .arg("-version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

/// Runs ffmpeg to create `dir/name` in container `format` atomically (temp file + rename);
/// reuses an existing file.
fn make_file(dir: &Path, name: &str, format: &str, args: &[&str]) -> Option<PathBuf> {
    let path = dir.join(name);
    if path.metadata().is_ok_and(|m| m.len() > 0) {
        return Some(path);
    }
    let tmp = dir.join(format!("{name}.{}.tmp", std::process::id()));
    let status = Command::new("ffmpeg")
        .args(["-hide_banner", "-loglevel", "error", "-nostdin", "-y"])
        .args(args)
        .args(["-f", format])
        .arg(&tmp)
        .status()
        .ok()?;
    if !status.success() {
        let _ = std::fs::remove_file(&tmp);
        return None;
    }
    std::fs::rename(&tmp, &path).ok()?;
    Some(path)
}

fn clips() -> Option<&'static Clips> {
    static CLIPS: OnceLock<Option<Clips>> = OnceLock::new();
    CLIPS
        .get_or_init(|| {
            if !ffmpeg_available() {
                eprintln!("ffmpeg not found on PATH: skipping ffmpeg integration tests");
                return None;
            }
            let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("anpr-camera-it");
            std::fs::create_dir_all(&dir).expect("create clip directory");
            let encode = ["-c:v", "mpeg4", "-q:v", "3", "-g", "10"];
            let moving_args = [&["-f", "lavfi", "-i", "testsrc=size=320x240:rate=10", "-t", "2"][..], &encode].concat();
            let moving = make_file(&dir, "moving.mp4", "mp4", &moving_args).expect("generate testsrc clip");
            let still_args = [&["-f", "lavfi", "-i", "color=c=gray:size=320x240:rate=10", "-t", "2"][..], &encode].concat();
            let still = make_file(&dir, "still.mp4", "mp4", &still_args).expect("generate color clip");
            let moving_str = moving.to_string_lossy().into_owned();
            let rotated = make_file(
                &dir,
                "rotated.mp4",
                "mp4",
                &["-display_rotation:v:0", "90", "-i", &moving_str, "-c", "copy"],
            );
            if rotated.is_none() {
                eprintln!("this ffmpeg cannot write rotation metadata: rotation checks skipped");
            }
            let burst_args = [&["-f", "lavfi", "-i", "testsrc=size=320x240:rate=10", "-t", "10"][..], &encode].concat();
            let burst_path = make_file(&dir, "burst10.ts", "mpegts", &burst_args).expect("generate MPEG-TS clip");
            let burst = Arc::new(std::fs::read(&burst_path).expect("read MPEG-TS clip"));
            Some(Clips { moving, still, rotated, burst })
        })
        .as_ref()
}

fn file_cfg(id: &str, path: &Path) -> CameraConfig {
    CameraConfig {
        id: id.into(),
        url: path.to_string_lossy().into_owned(),
        ..CameraConfig::default()
    }
}

fn start(cfg: CameraConfig) -> (CameraHandle, Receiver<(Instant, VideoFrame)>) {
    let (tx, rx) = crossbeam_channel::unbounded();
    let handle = CameraHandle::start(cfg, move |frame| {
        let _ = tx.send((Instant::now(), frame));
    })
    .expect("camera start");
    (handle, rx)
}

fn wait_until(timeout: Duration, mut condition: impl FnMut() -> bool) -> bool {
    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        if condition() {
            return true;
        }
        thread::sleep(Duration::from_millis(20));
    }
    condition()
}

/// Plays a file without pacing and returns every delivered frame.
fn decode_all(cfg: CameraConfig) -> Vec<VideoFrame> {
    let (camera, rx) = start(CameraConfig { realtime: false, ..cfg });
    assert!(
        wait_until(Duration::from_secs(20), || camera.status().state == CameraState::Stopped),
        "file did not finish: {:?}",
        camera.status()
    );
    camera.stop();
    rx.try_iter().map(|(_, frame)| frame).collect()
}

fn process_alive(pid: u32) -> bool {
    if cfg!(windows) {
        Command::new("tasklist")
            .args(["/FI", &format!("PID eq {pid}"), "/NH", "/FO", "CSV"])
            .output()
            .is_ok_and(|out| String::from_utf8_lossy(&out.stdout).contains(&format!("\"{pid}\"")))
    } else {
        Command::new("kill")
            .args(["-0", &pid.to_string()])
            .stderr(Stdio::null())
            .status()
            .is_ok_and(|s| s.success())
    }
}

#[derive(Clone)]
enum Reply {
    /// Accept and never answer (a hung camera).
    Silent,
    /// Answer every RTSP request with `404 Not Found`.
    RtspNotFound,
    /// Answer every HTTP request with `404 Not Found`.
    HttpNotFound,
    /// Answer OPTIONS and DESCRIBE, record the `Transport` header of every SETUP and reject it
    /// with `461 Unsupported Transport`.
    RtspRejectSetup(Arc<Mutex<Vec<String>>>),
    /// Send these bytes on every connection, then keep the connection open without sending
    /// more (a camera whose stream stalls after delivering video).
    Burst(Arc<Vec<u8>>),
}

/// Local TCP endpoint standing in for a misbehaving camera.
struct FakeServer {
    port: u16,
    stop: Arc<AtomicBool>,
    thread: Option<thread::JoinHandle<()>>,
}

impl FakeServer {
    fn start(reply: Reply) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind fake server");
        listener.set_nonblocking(true).expect("non-blocking listener");
        let port = listener.local_addr().expect("local addr").port();
        let stop = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&stop);
        let thread = thread::spawn(move || {
            let mut held: Vec<TcpStream> = Vec::new();
            while !flag.load(Ordering::SeqCst) {
                match listener.accept() {
                    Ok((stream, _)) => match &reply {
                        Reply::Silent => held.push(stream),
                        Reply::Burst(data) => {
                            let (data, flag) = (Arc::clone(data), Arc::clone(&flag));
                            thread::spawn(move || send_then_hold(stream, &data, &flag));
                        }
                        other => {
                            let other = other.clone();
                            thread::spawn(move || answer(stream, &other));
                        }
                    },
                    Err(_) => thread::sleep(Duration::from_millis(20)),
                }
            }
        });
        Self { port, stop, thread: Some(thread) }
    }
}

impl Drop for FakeServer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

/// Answers the requests of one connection according to `reply` (RTSP / HTTP replies only).
fn answer(mut stream: TcpStream, reply: &Reply) {
    let _ = stream.set_nonblocking(false);
    let _ = stream.set_read_timeout(Some(Duration::from_secs(3)));
    let mut request = Vec::new();
    let mut buf = [0u8; 2048];
    loop {
        match stream.read(&mut buf) {
            Ok(0) | Err(_) => return,
            Ok(n) => request.extend_from_slice(&buf[..n]),
        }
        while let Some(end) = request.windows(4).position(|w| w == b"\r\n\r\n") {
            let text = String::from_utf8_lossy(&request[..end + 4]).into_owned();
            request.drain(..end + 4);
            let cseq = header(&text, "CSeq").unwrap_or("0");
            let response = match reply {
                Reply::HttpNotFound => "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".to_owned(),
                Reply::RtspRejectSetup(transports) => match text.split_whitespace().next().unwrap_or("") {
                    "DESCRIBE" => {
                        let sdp = "v=0\r\no=- 0 0 IN IP4 127.0.0.1\r\ns=fake\r\nc=IN IP4 127.0.0.1\r\nt=0 0\r\n\
                                   m=video 0 RTP/AVP 96\r\na=rtpmap:96 H264/90000\r\na=control:track1\r\n";
                        format!(
                            "RTSP/1.0 200 OK\r\nCSeq: {cseq}\r\nContent-Type: application/sdp\r\nContent-Length: {}\r\n\r\n{sdp}",
                            sdp.len()
                        )
                    }
                    "SETUP" => {
                        let transport = header(&text, "Transport").unwrap_or_default().to_owned();
                        transports.lock().unwrap_or_else(PoisonError::into_inner).push(transport);
                        format!("RTSP/1.0 461 Unsupported Transport\r\nCSeq: {cseq}\r\n\r\n")
                    }
                    _ => format!("RTSP/1.0 200 OK\r\nCSeq: {cseq}\r\nPublic: OPTIONS, DESCRIBE, SETUP, PLAY, TEARDOWN\r\n\r\n"),
                },
                _ => format!("RTSP/1.0 404 Not Found\r\nCSeq: {cseq}\r\n\r\n"),
            };
            if stream.write_all(response.as_bytes()).is_err() || matches!(reply, Reply::HttpNotFound) {
                return;
            }
        }
    }
}

/// Value of the first `name` header of a request (name compared case-insensitively).
fn header<'a>(request: &'a str, name: &str) -> Option<&'a str> {
    request.lines().find_map(|line| {
        let (key, value) = line.split_once(':')?;
        key.trim().eq_ignore_ascii_case(name).then(|| value.trim())
    })
}

/// Writes `data`, then keeps the connection open and silent until the server stops.
fn send_then_hold(mut stream: TcpStream, data: &[u8], stop: &AtomicBool) {
    let _ = stream.set_nonblocking(false);
    if stream.write_all(data).is_err() {
        return;
    }
    while !stop.load(Ordering::SeqCst) {
        thread::sleep(Duration::from_millis(50));
    }
}

/// Raw MPEG-TS camera config pointing at a [`Reply::Burst`] server.
fn burst_cfg(id: &str, server: &FakeServer) -> CameraConfig {
    CameraConfig {
        id: id.into(),
        url: format!("tcp://127.0.0.1:{}", server.port),
        fps: 5.0,
        width: Some(160),
        height: Some(120),
        read_timeout_ms: 1_000,
        reconnect_initial_ms: 100,
        reconnect_max_ms: 200,
        ..CameraConfig::default()
    }
}

/// A sink the test can hold closed; counts calls and the most simultaneous calls seen.
#[derive(Default)]
struct Gate {
    closed: Mutex<bool>,
    changed: Condvar,
    calls: AtomicUsize,
    active: AtomicUsize,
    max_active: AtomicUsize,
}

impl Gate {
    fn set_closed(&self, closed: bool) {
        *self.closed.lock().unwrap_or_else(PoisonError::into_inner) = closed;
        self.changed.notify_all();
    }

    /// The sink body: blocks while the gate is closed.
    fn pass(&self) {
        let active = self.active.fetch_add(1, Ordering::SeqCst) + 1;
        self.max_active.fetch_max(active, Ordering::SeqCst);
        self.calls.fetch_add(1, Ordering::SeqCst);
        let mut closed = self.closed.lock().unwrap_or_else(PoisonError::into_inner);
        while *closed {
            closed = self.changed.wait(closed).unwrap_or_else(PoisonError::into_inner);
        }
        drop(closed);
        self.active.fetch_sub(1, Ordering::SeqCst);
    }

    fn calls(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }

    fn active(&self) -> usize {
        self.active.load(Ordering::SeqCst)
    }

    fn max_active(&self) -> usize {
        self.max_active.load(Ordering::SeqCst)
    }
}

/// `true` once the camera's `last_error` contains `needle`.
fn reports_error(camera: &CameraHandle, timeout: Duration, needle: &str) -> bool {
    wait_until(timeout, || camera.status().last_error.as_deref().is_some_and(|e| e.contains(needle)))
}

fn wall_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| i64::try_from(d.as_millis()).unwrap_or(i64::MAX))
}

#[test]
fn delivers_frames_at_the_requested_rate_and_size() {
    let Some(clips) = clips() else { return };
    // Looping realtime playback behaves like a live camera: a steady 5 fps out of a 10 fps source.
    let cfg = CameraConfig { fps: 5.0, realtime: true, loop_file: true, ..file_cfg("rate", &clips.moving) };
    let (camera, rx) = start(cfg);

    let first = rx.recv_timeout(Duration::from_secs(15)).expect("first frame");
    let window_end = first.0 + Duration::from_secs(3);
    let mut frames = vec![first];
    while let Some(left) = window_end.checked_duration_since(Instant::now()) {
        match rx.recv_timeout(left) {
            Ok(item) => frames.push(item),
            Err(_) => break,
        }
    }
    let status = camera.status();
    assert_eq!(status.state, CameraState::Streaming, "{status:?}");
    assert!((3.5..=7.0).contains(&status.fps_in), "measured fps_in {}", status.fps_in);
    assert_eq!((status.width, status.height), (320, 240));
    assert_eq!(status.reconnects, 0, "looping must not look like a reconnect");
    assert_eq!(status.frames_dropped, 0);
    assert!(camera.ffmpeg_pid().is_some());
    assert!(camera.is_running());
    camera.stop();
    frames.extend(rx.try_iter());
    assert!(frames.len() as u64 >= status.frames_total);

    // Skip the start-up burst (ffmpeg reads the first 0.5 s of a file at once), then expect ~5 fps.
    let steady: Vec<Instant> = frames.iter().map(|(t, _)| *t).filter(|t| *t <= window_end).skip(3).collect();
    assert!(steady.len() >= 8, "only {} frames in the measurement window", steady.len());
    let span = steady[steady.len() - 1].duration_since(steady[0]).as_secs_f32();
    let rate = (steady.len() - 1) as f32 / span;
    assert!((3.5..=7.0).contains(&rate), "delivery rate {rate:.2} fps over {span:.2} s");

    for (i, (_, frame)) in frames.iter().enumerate() {
        assert_eq!((frame.width, frame.height), (320, 240));
        assert_eq!(frame.data.len(), 320 * 240 * 3);
        assert!(frame.is_valid());
        assert_eq!(frame.seq, i as u64 + 1, "sequence numbers are contiguous");
        assert_eq!(&*frame.camera_id, "rate");
    }
    assert!(frames.windows(2).all(|w| w[0].1.ts_ms <= w[1].1.ts_ms), "timestamps never decrease");
}

#[test]
fn file_playback_ends_cleanly() {
    let Some(clips) = clips() else { return };
    let (camera, rx) = start(CameraConfig { fps: 5.0, realtime: false, ..file_cfg("eof", &clips.moving) });
    assert!(
        wait_until(Duration::from_secs(20), || camera.status().state == CameraState::Stopped),
        "end of file not reached: {:?}",
        camera.status()
    );
    assert!(wait_until(Duration::from_secs(2), || !camera.is_running()));
    let frames: Vec<VideoFrame> = rx.try_iter().map(|(_, f)| f).collect();
    // 2 s of video at fps=5 -> 10 frames.
    assert!((9..=11).contains(&frames.len()), "got {} frames", frames.len());
    let status = camera.status();
    assert_eq!(status.frames_total, frames.len() as u64);
    assert_eq!((status.reconnects, status.frames_dropped), (0, 0));
    assert_eq!(status.fps_in, 0.0);
    assert_eq!(status.last_error, None);
    assert_eq!(status.last_frame_ms, frames.last().map(|f| f.ts_ms));
    assert_eq!(camera.latest_frame().map(|f| f.seq), frames.last().map(|f| f.seq));
    assert_eq!(camera.ffmpeg_pid(), None);
    camera.stop();
}

#[test]
fn scales_output_and_keeps_the_aspect_ratio() {
    let Some(clips) = clips() else { return };
    let both = decode_all(CameraConfig {
        fps: 10.0,
        width: Some(160),
        height: Some(90),
        ..file_cfg("scaled", &clips.moving)
    });
    assert!((18..=22).contains(&both.len()), "got {} frames", both.len());
    assert!(both.iter().all(|f| (f.width, f.height) == (160, 90) && f.is_valid()));

    // Only the width: the height comes from the probed 4:3 source, rounded to even.
    let width_only = decode_all(CameraConfig { fps: 5.0, width: Some(160), ..file_cfg("aspect", &clips.moving) });
    assert!(!width_only.is_empty());
    assert!(width_only.iter().all(|f| (f.width, f.height) == (160, 120) && f.is_valid()));
}

#[test]
fn pictures_that_are_too_large_are_scaled_down_or_refused() {
    let Some(clips) = clips() else { return };
    // ffmpeg counts the edges of its buffers too: 448 x 280 for a picture of 320 x 240.
    let small = CameraConfig { fps: 5.0, fit: Some((304, 228)), ..file_cfg("fit", &clips.moving) };
    let frames = decode_all(small.clone());
    assert!(!frames.is_empty() && frames.iter().all(|f| (f.width, f.height) == (304, 228) && f.is_valid()));

    let limit = Some((180, 120));
    for cfg in [small.clone(), CameraConfig { width: Some(160), height: Some(120), ..small }] {
        let cfg = CameraConfig { fit: limit, ..cfg };
        let says = "choose a stream with at most 180 x 120 pixels";
        let (camera, rx) = start(cfg.clone());
        assert!(reports_error(&camera, Duration::from_secs(20), says), "{:?}", camera.status());
        camera.stop();
        assert_eq!(rx.try_iter().count(), 0, "decoded all the same");
        let error = grab_frame(&cfg, 10_000).expect_err("too large").to_string();
        assert!(error.contains(says), "{error}");
    }
}

#[test]
fn motion_gate_detects_motion_in_testsrc_but_not_in_a_static_clip() {
    let Some(clips) = clips() else { return };
    let gate_cfg = MotionConfig { keepalive_ms: 60_000, ..MotionConfig::default() };

    let moving = decode_all(CameraConfig { fps: 5.0, ..file_cfg("moving", &clips.moving) });
    assert!(moving.len() >= 8, "got {} frames", moving.len());
    let mut gate = MotionGate::new(gate_cfg.clone());
    let results: Vec<(bool, f32)> = moving.iter().map(|f| gate.check(f, None)).collect();
    assert!(results[0].0, "first frame is always analysed");
    let with_motion = results[1..].iter().filter(|(analyse, score)| *analyse && *score >= 0.004).count();
    assert!(with_motion * 10 >= (results.len() - 1) * 8, "motion in only {with_motion} frames: {results:?}");

    let still = decode_all(CameraConfig { fps: 5.0, ..file_cfg("still", &clips.still) });
    assert!(still.len() >= 8, "got {} frames", still.len());
    let mut gate = MotionGate::new(gate_cfg);
    let results: Vec<(bool, f32)> = still.iter().map(|f| gate.check(f, None)).collect();
    assert!(results[0].0);
    assert!(
        results[1..].iter().all(|(analyse, score)| !analyse && *score < 0.004),
        "static clip triggered: {results:?}"
    );
}

#[test]
fn stop_terminates_ffmpeg_within_three_seconds() {
    let Some(clips) = clips() else { return };
    let cfg = CameraConfig { fps: 5.0, realtime: true, loop_file: true, ..file_cfg("stop", &clips.moving) };
    let (camera, rx) = start(cfg);
    rx.recv_timeout(Duration::from_secs(15)).expect("first frame");
    let pid = camera.ffmpeg_pid().expect("ffmpeg pid while streaming");
    assert!(process_alive(pid), "ffmpeg {pid} should be running");

    let started = Instant::now();
    camera.stop();
    let took = started.elapsed();
    assert!(took < Duration::from_secs(3), "stop() took {took:?}");
    assert!(wait_until(Duration::from_secs(2), || !process_alive(pid)), "ffmpeg {pid} survived stop()");

    while rx.try_recv().is_ok() {}
    thread::sleep(Duration::from_millis(300));
    assert!(rx.try_recv().is_err(), "a frame was delivered after stop()");
}

#[test]
fn watchdog_restarts_a_stalled_stream() {
    if clips().is_none() {
        return;
    }
    let server = FakeServer::start(Reply::Silent);
    let cfg = CameraConfig {
        id: "stalled".into(),
        url: format!("rtsp://127.0.0.1:{}/stream", server.port),
        fps: 5.0,
        width: Some(320),
        height: Some(240),
        read_timeout_ms: 1_000,
        reconnect_initial_ms: 200,
        reconnect_max_ms: 400,
        ..CameraConfig::default()
    };
    let (camera, _rx) = start(cfg);
    assert!(wait_until(Duration::from_secs(5), || camera.ffmpeg_pid().is_some()), "ffmpeg never started");
    let first_pid = camera.ffmpeg_pid().expect("pid");

    // No frame within 2 x read_timeout -> killed, backoff, reconnect.
    assert!(
        wait_until(Duration::from_secs(10), || camera.status().reconnects >= 1),
        "no reconnect: {:?}",
        camera.status()
    );
    let status = camera.status();
    let error = status.last_error.clone().unwrap_or_default();
    assert!(error.contains("no video received"), "last_error: {error}");
    assert_eq!(status.frames_total, 0);
    assert!(!status.state.is_streaming());
    assert!(wait_until(Duration::from_secs(3), || !process_alive(first_pid)), "stalled ffmpeg {first_pid} not killed");

    let started = Instant::now();
    camera.stop();
    assert!(started.elapsed() < Duration::from_secs(3), "stop() took {:?}", started.elapsed());
}

#[test]
fn probe_and_grab_report_native_size_scaling_and_rotation() {
    let Some(clips) = clips() else { return };
    let cfg = file_cfg("probe", &clips.moving);
    assert_eq!(probe_size(&cfg, 10_000).expect("probe"), (320, 240));

    let frame = grab_frame(&cfg, 10_000).expect("grab");
    assert_eq!((frame.width, frame.height, frame.seq), (320, 240, 0));
    assert!(frame.is_valid());
    assert_eq!(&*frame.camera_id, "probe");

    let scaled = grab_frame(&CameraConfig { width: Some(160), ..cfg.clone() }, 10_000).expect("scaled grab");
    assert_eq!((scaled.width, scaled.height), (160, 120));
    // width/height are output settings: probe_size still reports the native size
    assert_eq!(probe_size(&CameraConfig { width: Some(64), height: Some(64), ..cfg }, 10_000).expect("probe"), (320, 240));

    if let Some(rotated) = &clips.rotated {
        let cfg = file_cfg("rotated", rotated);
        assert_eq!(probe_size(&cfg, 10_000).expect("probe rotated"), (240, 320));
        let frame = grab_frame(&cfg, 10_000).expect("grab rotated");
        assert_eq!((frame.width, frame.height), (240, 320));
        // the stream path agrees with the probe (no squeezed frames)
        let frames = decode_all(CameraConfig { fps: 5.0, ..cfg });
        assert!(!frames.is_empty() && frames.iter().all(|f| (f.width, f.height) == (240, 320)));
    }
}

#[test]
fn probe_and_grab_time_out_on_an_unresponsive_camera() {
    if clips().is_none() {
        return;
    }
    let server = FakeServer::start(Reply::Silent);
    let cfg = CameraConfig {
        url: format!("rtsp://admin:Hidden4321@127.0.0.1:{}/stream", server.port),
        ..CameraConfig::default()
    };
    let check = |what: &str, result: anyhow::Result<()>, took: Duration| {
        let err = result.expect_err("must time out");
        assert!(took < Duration::from_secs(5), "{what} took {took:?}");
        assert!(matches!(err.downcast_ref::<CameraError>(), Some(CameraError::Timeout(_))), "{what}: {err:#}");
        assert!(!format!("{err:#}").contains("Hidden4321"), "{what} leaked the password: {err:#}");
    };
    let started = Instant::now();
    let probed = probe_size(&cfg, 1_500).map(|_| ());
    check("probe_size", probed, started.elapsed());
    let started = Instant::now();
    let grabbed = grab_frame(&cfg, 1_500).map(|_| ());
    check("grab_frame", grabbed, started.elapsed());
}

#[test]
fn connection_errors_never_leak_credentials() {
    if clips().is_none() {
        return;
    }
    // ffmpeg prints the full input URL (password and token included) when a server answers
    // 404; none of it may reach status, errors or logs.
    const SECRETS: [&str; 2] = ["SuperSecret123", "tok98765"];
    for (reply, scheme, known_size) in [(Reply::RtspNotFound, "rtsp", true), (Reply::HttpNotFound, "http", false)] {
        let server = FakeServer::start(reply);
        let cfg = CameraConfig {
            id: format!("leak-{scheme}"),
            url: format!("{scheme}://admin:SuperSecret123@127.0.0.1:{}/stream?token=tok98765", server.port),
            width: known_size.then_some(320),
            height: known_size.then_some(240),
            read_timeout_ms: 2_000,
            reconnect_initial_ms: 200,
            reconnect_max_ms: 400,
            ..CameraConfig::default()
        };
        let (camera, _rx) = start(cfg.clone());
        assert!(
            wait_until(Duration::from_secs(10), || {
                let s = camera.status();
                s.reconnects >= 1 && s.last_error.as_deref().is_some_and(|e| e.contains("404"))
            }),
            "{scheme}: the 404 was not reported: {:?}",
            camera.status()
        );
        let status = camera.status();
        assert!(!status.state.is_streaming() && !status.state.is_terminal(), "{status:?}");
        let rendered = format!("{status:?} {} {camera:?}", serde_json::to_string(&status).unwrap_or_default());
        assert!(rendered.contains("***"), "{scheme}: expected a masked URL in {rendered}");
        for secret in SECRETS {
            assert!(!rendered.contains(secret), "{scheme}: credentials leaked: {rendered}");
        }
        camera.stop();

        let grab_err = grab_frame(&cfg, 5_000).expect_err("404 must fail");
        let probe_err = probe_size(&cfg, 5_000).expect_err("404 must fail");
        for (what, err) in [("grab_frame", grab_err), ("probe_size", probe_err)] {
            let text = format!("{err:#} {err:?}");
            assert!(text.contains("404"), "{scheme} {what}: {text}");
            for secret in SECRETS {
                assert!(!text.contains(secret), "{scheme} {what} leaked credentials: {text}");
            }
        }
    }
}

#[test]
fn missing_ffmpeg_binary_backs_off_instead_of_failing() {
    let Some(clips) = clips() else { return };
    let cfg = CameraConfig {
        ffmpeg_path: "anpr-no-such-ffmpeg".into(),
        width: Some(320),
        height: Some(240),
        reconnect_initial_ms: 100,
        reconnect_max_ms: 200,
        ..file_cfg("no-ffmpeg", &clips.moving)
    };
    let (camera, _rx) = start(cfg);
    assert!(
        wait_until(Duration::from_secs(5), || camera.status().reconnects >= 2),
        "{:?}",
        camera.status()
    );
    let status = camera.status();
    assert!(
        status.last_error.as_deref().is_some_and(|e| e.contains("could not start 'anpr-no-such-ffmpeg'")),
        "{status:?}"
    );
    assert!(!status.state.is_terminal());
    camera.stop();
}

#[test]
fn watchdog_restarts_a_stream_that_stalls_after_delivering_video() {
    let Some(clips) = clips() else { return };
    let server = FakeServer::start(Reply::Burst(Arc::clone(&clips.burst)));
    let (camera, rx) = start(burst_cfg("stall-after-video", &server));
    let first = rx.recv_timeout(Duration::from_secs(10)).expect("video from the first connection");

    // The clip ends but the connection stays open: the watchdog must notice and reconnect.
    assert!(
        reports_error(&camera, Duration::from_secs(10), "stream stalled"),
        "stall not detected: {:?}",
        camera.status()
    );
    let before = camera.status().frames_total;
    assert!(before >= 5, "only {before} frames before the stall");
    assert!(
        wait_until(Duration::from_secs(10), || {
            let status = camera.status();
            status.reconnects >= 1 && status.frames_total > before
        }),
        "video did not resume after the reconnect: {:?}",
        camera.status()
    );
    let started = Instant::now();
    camera.stop();
    assert!(started.elapsed() < Duration::from_secs(3), "stop() took {:?}", started.elapsed());

    let seqs: Vec<u64> = std::iter::once(first).chain(rx.try_iter()).map(|(_, f)| f.seq).collect();
    assert!(seqs.windows(2).all(|w| w[1] == w[0] + 1), "sequence numbers continue across reconnects: {seqs:?}");
}

#[test]
fn a_blocked_sink_pauses_a_live_camera_without_piling_up_threads() {
    let Some(clips) = clips() else { return };
    let server = FakeServer::start(Reply::Burst(Arc::clone(&clips.burst)));
    let gate = Arc::new(Gate::default());
    gate.set_closed(true);
    let sink_gate = Arc::clone(&gate);
    let camera = CameraHandle::start(burst_cfg("blocked-sink", &server), move |_frame| sink_gate.pass()).expect("camera start");

    // The first frame blocks the sink. After read_timeout the live source is let go, and no new
    // session (no second reader, no second sink call) starts while the sink is still blocked.
    // (On a loaded machine the first connection may time out before its first frame, so
    // reconnects are counted from the moment the sink blocked.)
    assert!(wait_until(Duration::from_secs(15), || gate.calls() == 1), "no frame: {:?}", camera.status());
    let reconnects = camera.status().reconnects;
    assert!(
        reports_error(&camera, Duration::from_secs(10), "sink"),
        "blocked sink not reported: {:?}",
        camera.status()
    );
    assert!(wait_until(Duration::from_secs(3), || camera.ffmpeg_pid().is_none()), "ffmpeg kept running");
    thread::sleep(Duration::from_millis(2_500)); // many backoff periods
    let status = camera.status();
    assert_eq!(gate.calls(), 1, "the sink was called again while blocked");
    assert_eq!(status.reconnects, reconnects, "reconnected while the sink was blocked: {status:?}");
    assert!(matches!(status.state, CameraState::Backoff { .. }), "{status:?}");
    assert!(status.last_error.as_deref().is_some_and(|e| e.contains("sink")), "{status:?}");
    assert_eq!(camera.ffmpeg_pid(), None);

    // Once the sink returns, the camera reconnects and video flows again.
    gate.set_closed(false);
    assert!(
        wait_until(Duration::from_secs(15), || gate.calls() > 3 && camera.status().reconnects > reconnects),
        "no video after the sink returned: {} calls, {:?}",
        gate.calls(),
        camera.status()
    );

    // stop() while the sink blocks again: bounded, and nothing is delivered afterwards.
    gate.set_closed(true);
    assert!(wait_until(Duration::from_secs(10), || gate.active() == 1), "the sink was not entered again");
    let started = Instant::now();
    camera.stop();
    assert!(started.elapsed() < Duration::from_secs(3), "stop() took {:?}", started.elapsed());
    let calls = gate.calls();
    gate.set_closed(false);
    thread::sleep(Duration::from_millis(500));
    assert_eq!(gate.calls(), calls, "a frame was delivered after stop()");
    assert_eq!(gate.max_active(), 1, "the sink was called concurrently");
}

#[test]
fn a_slow_sink_delays_file_playback_without_losing_frames() {
    let Some(clips) = clips() else { return };
    let (tx, rx) = crossbeam_channel::unbounded();
    let calls = Arc::new(AtomicUsize::new(0));
    let counter = Arc::clone(&calls);
    // The sink stalls once for longer than the read timeout (a live source would be let go).
    let cfg = CameraConfig { fps: 5.0, realtime: false, read_timeout_ms: 2_000, ..file_cfg("slow-sink", &clips.moving) };
    let camera = CameraHandle::start(cfg, move |frame| {
        let arrived = wall_ms();
        if counter.fetch_add(1, Ordering::SeqCst) == 2 {
            thread::sleep(Duration::from_millis(2_600));
        }
        let _ = tx.send((arrived, frame));
    })
    .expect("camera start");
    assert!(
        wait_until(Duration::from_secs(20), || camera.status().state == CameraState::Stopped),
        "file did not finish: {:?}",
        camera.status()
    );
    let status = camera.status();
    camera.stop();
    let frames: Vec<(i64, VideoFrame)> = rx.try_iter().collect();
    assert!((9..=11).contains(&frames.len()), "got {} frames", frames.len());
    assert_eq!((status.reconnects, status.frames_dropped), (0, 0), "{status:?}");
    assert_eq!(status.frames_total, frames.len() as u64);
    for (i, (arrived, frame)) in frames.iter().enumerate() {
        assert_eq!(frame.seq, i as u64 + 1, "sequence numbers are contiguous");
        // Taken just before the sink call: close to the wall clock, never far ahead of it.
        assert!(frame.ts_ms - arrived <= 250 && arrived - frame.ts_ms < 1_000, "ts {} vs wall {arrived}", frame.ts_ms);
    }
    assert!(frames.windows(2).all(|w| w[0].1.ts_ms < w[1].1.ts_ms), "timestamps strictly increase");
}

#[test]
fn auto_transport_alternates_tcp_and_udp_on_failures() {
    if clips().is_none() {
        return;
    }
    let transports = Arc::new(Mutex::new(Vec::new()));
    let server = FakeServer::start(Reply::RtspRejectSetup(Arc::clone(&transports)));
    let cfg = CameraConfig {
        id: "auto-transport".into(),
        url: format!("rtsp://127.0.0.1:{}/stream", server.port),
        rtsp_transport: "auto".into(),
        width: Some(320),
        height: Some(240),
        read_timeout_ms: 2_000,
        reconnect_initial_ms: 100,
        reconnect_max_ms: 200,
        ..CameraConfig::default()
    };
    let (camera, _rx) = start(cfg);
    let seen = || transports.lock().unwrap_or_else(PoisonError::into_inner).clone();
    assert!(
        wait_until(Duration::from_secs(20), || seen().len() >= 5),
        "SETUP requests: {:?}, status: {:?}",
        seen(),
        camera.status()
    );
    let status = camera.status();
    camera.stop();
    let kinds: Vec<&str> = seen()[..5]
        .iter()
        .map(|t| if t.contains("TCP") || t.contains("interleaved") { "tcp" } else { "udp" })
        .collect();
    assert_eq!(kinds, ["tcp", "tcp", "udp", "udp", "tcp"], "SETUP transports: {:?}", seen());
    assert!(status.reconnects >= 4 && !status.state.is_terminal(), "{status:?}");
}

#[test]
fn path_credentials_and_unencoded_passwords_never_leak() {
    if clips().is_none() {
        return;
    }
    let server = FakeServer::start(Reply::RtspNotFound);
    let port = server.port;
    let cases = [
        // XMEye / Dahua style: credentials in the path; ffmpeg prints the URL with the 404.
        (
            format!("rtsp://127.0.0.1:{port}/user=admin&password=PathSecret77&channel=1&stream=0.sdp?real_stream"),
            ["PathSecret77", "PathSecret77"],
            "404",
        ),
        // Unencoded '#': ffmpeg cannot parse the URL and prints it whole; the error explains
        // how to encode the password.
        (format!("rtsp://admin:Pa#ss1234@127.0.0.1:{port}/stream"), ["Pa#ss1234", "ss1234"], "%23"),
    ];
    for (url, secrets, expected) in cases {
        let cfg = CameraConfig {
            id: "leak-url".into(),
            url,
            width: Some(320),
            height: Some(240),
            read_timeout_ms: 2_000,
            reconnect_initial_ms: 200,
            reconnect_max_ms: 400,
            ..CameraConfig::default()
        };
        let (camera, _rx) = start(cfg.clone());
        assert!(
            wait_until(Duration::from_secs(10), || {
                let s = camera.status();
                s.reconnects >= 1 && s.last_error.as_deref().is_some_and(|e| e.contains(expected))
            }),
            "'{expected}' not reported: {:?}",
            camera.status()
        );
        let status = camera.status();
        let rendered = format!(
            "{status:?} {} {camera:?} {:?}",
            serde_json::to_string(&status).unwrap_or_default(),
            camera.config()
        );
        assert!(rendered.contains("***"), "expected a masked URL in {rendered}");
        for secret in secrets {
            assert!(!rendered.contains(secret), "credentials leaked: {rendered}");
        }
        camera.stop();

        let grabbed = grab_frame(&cfg, 5_000).map(|_| ());
        let probed = probe_size(&cfg, 5_000).map(|_| ());
        for (what, result) in [("grab_frame", grabbed), ("probe_size", probed)] {
            let err = result.expect_err("must fail");
            let text = format!("{err:#} {err:?}");
            assert!(text.contains(expected), "{what}: {text}");
            for secret in secrets {
                assert!(!text.contains(secret), "{what} leaked credentials: {text}");
            }
        }
    }
}
