//! # anpr-camera — camera ingestion for the ANPR service
//!
//! Every camera runs as an `ffmpeg` child process that decodes the source, reduces it to the
//! analysis rate with the `fps` filter, scales it and writes raw RGB24 frames to a pipe. A
//! supervisor thread (re)starts ffmpeg with exponential backoff + jitter, a watchdog kills an
//! ffmpeg that stops delivering frames, and a reader thread hands every frame to a sink
//! closure. Plain std threads and child processes: no async runtime required.
//!
//! ```no_run
//! use anpr_camera::{CameraConfig, CameraHandle, MotionConfig, MotionGate};
//!
//! # fn main() -> anyhow::Result<()> {
//! let (tx, rx) = crossbeam_channel::bounded(4);
//! let cfg = CameraConfig {
//!     id: "gate1".into(),
//!     url: "rtsp://user:pass@192.168.1.20:554/Streaming/Channels/102".into(),
//!     fps: 6.0,
//!     ..CameraConfig::default()
//! };
//! let camera = CameraHandle::start(cfg, move |frame| {
//!     let _ = tx.try_send(frame); // never block the reader thread
//! })?;
//! let mut gate = MotionGate::new(MotionConfig::default());
//! for frame in rx.iter().take(100) {
//!     let (analyse, _score) = gate.check(&frame, Some([0.0, 0.3, 1.0, 1.0]));
//!     if analyse { /* run the detector */ }
//! }
//! println!("{:?}", camera.status());
//! camera.stop();
//! # Ok(())
//! # }
//! ```
//!
//! ## Sources ([`CameraConfig::url`])
//!
//! | URL | Source |
//! |---|---|
//! | `rtsp://user:pass@host:554/path`, `rtsps://...` | IP camera / NVR (`rtsp_transport`: tcp, udp or auto) |
//! | `http(s)://...` | MJPEG (timestamped on arrival) or HLS / progressive video |
//! | `rtmp://`, `rtmps://`, `srt://`, `udp://`, `tcp://`, `rist://` | other network streams |
//! | `C:\clips\gate.mp4`, `/home/pi/gate.mp4`, `file:///...` | local file (`realtime`, `loop_file`) |
//! | `0`, `1`, ... | webcam index: DirectShow (Windows), `/dev/videoN` (Linux), AVFoundation (macOS) |
//! | `dshow://<name or index>` | Windows DirectShow device |
//! | `v4l2:///dev/video0` | Linux V4L2 device |
//! | `avfoundation://<index>` | macOS capture device |
//!
//! Frame size: `width`/`height` from the config, otherwise probed once with `ffprobe`
//! ([`probe_size`]) and cached; ffmpeg always gets an explicit `scale`, so a camera that
//! changes resolution mid-stream cannot desynchronise the raw pipe.
//!
//! ## Robustness
//! * ffmpeg runs with `-nostdin`, without a console window on Windows, and is killed on
//!   [`CameraHandle::stop`], on drop, and by the OS if the service dies (Windows job object,
//!   Linux parent-death signal).
//! * Watchdog: no frame for `read_timeout_ms` (first frame: twice that) → ffmpeg is killed and
//!   restarted; reconnect delays grow exponentially with jitter up to `reconnect_max_ms`.
//! * `auto` RTSP transport alternates TCP/UDP on repeated failures; failed hardware decoding
//!   falls back to software decoding.
//! * The sink is called in order and never concurrently. A sink that blocks pauses ffmpeg:
//!   files wait for it, live sources are disconnected after `read_timeout_ms` and reconnect
//!   once it returns (see [`CameraHandle::start`]), so a stuck consumer never multiplies
//!   threads or camera sessions.
//! * Passwords never appear in logs, status, errors or `Debug` output ([`mask_url`]): URL
//!   user-info (also with unencoded `@ / # ?` in the password), secret query/path parameters
//!   (`password=`, `pwd=`, `token=`, XMEye/Dahua `/user=..&password=..` paths, ...) and the
//!   literal password text wherever ffmpeg echoes it.
//! * Panics: internal and sink panics are caught in unwinding builds (the camera fails or the
//!   frame is dropped). The workspace release profile uses `panic = "abort"`, where any panic
//!   ends the process — the code avoids panicking on external input, and sinks must not panic.
//!
//! ## Low-power devices (Raspberry Pi and similar)
//! * Use the camera's sub-stream or set `width`/`height` (e.g. 1280x720): raw RGB at 1080p
//!   is ~37 MB/s through the pipe at 6 fps.
//! * `hwaccel = "v4l2m2m"` decodes H.264/HEVC on the SoC's hardware decoder.
//! * Keep [`MotionGate`] enabled: an empty road then costs ~1 ms per frame instead of a
//!   detector run.
//! * Raspberry Pi camera modules (libcamera): run
//!   `rpicam-vid -t 0 --inline --listen -o tcp://0.0.0.0:8888` and use
//!   `url = "tcp://127.0.0.1:8888"`.
//! * For snapshot-style low rates on long-GOP streams, `extra_input_args = ["-skip_frame",
//!   "nokey"]` decodes key frames only.
#![warn(missing_docs)]

mod backoff;
mod camera;
mod config;
mod error;
mod ffmpeg;
mod frame;
mod mask;
mod motion;
mod process;
mod source;

pub use backoff::Backoff;
pub use camera::{CameraHandle, CameraState, CameraStatus, DropCounter};
pub use config::{CameraConfig, MAX_DIMENSION, MAX_FPS, MAX_PIXELS, MIN_FPS};
pub use error::CameraError;
pub use ffmpeg::{ffprobe_path, grab_frame, probe_size};
pub use frame::VideoFrame;
pub use mask::mask_url;
pub use motion::{MotionConfig, MotionGate};
pub use source::SourceKind;
