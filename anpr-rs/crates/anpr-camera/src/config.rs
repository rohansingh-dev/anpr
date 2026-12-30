//! Camera configuration and its validation.

use std::fmt;
use std::time::Duration;

use serde::{Deserialize, Serialize};

use crate::error::CameraError;
use crate::mask::{Scrubber, mask_args, mask_url};
use crate::source::{Source, SourceKind};

/// Largest accepted output width or height, in pixels.
pub const MAX_DIMENSION: u32 = 16_384;
/// Largest accepted output frame area, in pixels (8K UHD is about 33 MP).
pub const MAX_PIXELS: u64 = 50_000_000;
/// Lowest accepted analysis rate (one frame every 100 s).
pub const MIN_FPS: f32 = 0.01;
/// Highest accepted analysis rate.
pub const MAX_FPS: f32 = 240.0;

const DEFAULT_READ_TIMEOUT_MS: u64 = 10_000;
const MIN_READ_TIMEOUT_MS: u64 = 500;
const RTSP_TRANSPORTS: &[&str] = &["tcp", "udp", "udp_multicast", "http", "https"];
const SOFTWARE_ALIASES: &[&str] = &["", "none", "off", "no", "cpu", "software", "sw"];

/// Configuration of one camera ingest worker.
///
/// Every field has a default (`#[serde(default)]`), so a minimal TOML/JSON entry is just
/// `{ id = "gate1", url = "rtsp://..." }`.
///
/// `Debug` output is safe to log: the URL is masked ([`mask_url`]) and values of secret-looking
/// `extra_input_args` options (`-headers`, `-passphrase`, ...) are hidden. Serialization keeps
/// the real URL (it is needed to persist the camera); never send it to API clients.
#[derive(Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct CameraConfig {
    /// Stable camera identifier, copied into every [`VideoFrame`](crate::VideoFrame).
    pub id: String,
    /// Source: `rtsp://`, `rtsps://`, `http(s)://` (MJPEG/HLS), `rtmp(s)://`, `srt://`,
    /// `udp://`, `tcp://`, a file path or `file://` URL, `dshow://<name|index>` (Windows),
    /// `v4l2:///dev/video0` (Linux), `avfoundation://<index>` (macOS) or a bare webcam index
    /// such as `"0"`. May contain credentials: log [`masked_url`](CameraConfig::masked_url) only.
    pub url: String,
    /// Analysis frames per second delivered to the sink (ffmpeg `fps` filter). Default 6.0.
    pub fps: f32,
    /// Output width. `None` keeps the native width, or derives it from `height` keeping the
    /// aspect ratio (rounded to an even number).
    pub width: Option<u32>,
    /// Output height; see `width`.
    pub height: Option<u32>,
    /// Largest picture to hand out as (width, height), also lying on its side. Larger ones are
    /// scaled down, and a source with more than twice as many pixels is refused: decoding it
    /// can take gigabytes. `None`: only the general limits.
    pub fit: Option<(u32, u32)>,
    /// RTSP transport: `"tcp"` (default), `"udp"`, `"udp_multicast"`, `"http"`, `"https"` or
    /// `"auto"` (TCP first, alternating TCP/UDP after repeated connection failures).
    pub rtsp_transport: String,
    /// Hardware decoding. `None` / `"none"` = software; `"auto"`, `"cuda"`, `"qsv"`,
    /// `"d3d11va"`, `"dxva2"`, `"vaapi"`, `"videotoolbox"`, `"drm"`, ... are passed as
    /// `-hwaccel`; `"v4l2m2m"` (Raspberry Pi and other ARM boards) selects the matching
    /// `<codec>_v4l2m2m` decoder. If hardware decoding fails to start, the worker falls back
    /// to software decoding automatically.
    pub hwaccel: Option<String>,
    /// ffmpeg executable: a name on `PATH` or a full path. `ffprobe` is looked up next to it
    /// (see [`ffprobe_path`](crate::ffprobe_path)).
    pub ffmpeg_path: String,
    /// Local files: read at native speed (`-re`) so a clip behaves like a live camera.
    pub realtime: bool,
    /// Local files: loop forever (`-stream_loop -1`).
    pub loop_file: bool,
    /// Watchdog: ffmpeg is killed and restarted when no frame arrives for this long (ms).
    /// 0 means the default (10000); never shorter than 500 ms or three frame intervals.
    /// The first frame of a connection may take twice as long.
    pub read_timeout_ms: u64,
    /// Longest wait for the first frame of a connection in ms (0 = twice the read timeout).
    pub connect_timeout_ms: u64,
    /// First reconnect delay in ms (default 1000, minimum 100).
    pub reconnect_initial_ms: u64,
    /// Reconnect delay cap in ms (default 30000). Delays grow exponentially with jitter.
    pub reconnect_max_ms: u64,
    /// Proxy for `http://` and `https://` sources and everywhere they lead (redirects,
    /// playlists), as `http://host:port`: ffmpeg then opens none of these connections itself.
    /// `None`: what the environment of this process says.
    pub http_proxy: Option<String>,
    /// Extra ffmpeg input options placed just before `-i`, after the built-in ones so they can
    /// override them, e.g. `["-input_format", "mjpeg", "-video_size", "1280x720"]`.
    pub extra_input_args: Vec<String>,
}

impl Default for CameraConfig {
    fn default() -> Self {
        Self {
            id: "camera".into(),
            url: String::new(),
            fps: 6.0,
            width: None,
            height: None,
            fit: None,
            rtsp_transport: "tcp".into(),
            hwaccel: None,
            ffmpeg_path: "ffmpeg".into(),
            realtime: true,
            loop_file: false,
            read_timeout_ms: DEFAULT_READ_TIMEOUT_MS,
            connect_timeout_ms: 0,
            reconnect_initial_ms: 1_000,
            reconnect_max_ms: 30_000,
            http_proxy: None,
            extra_input_args: Vec::new(),
        }
    }
}

impl fmt::Debug for CameraConfig {
    /// Field-by-field like a derived `Debug`, with credentials masked.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let scrubber = Scrubber::for_url(&self.url);
        f.debug_struct("CameraConfig")
            .field("id", &self.id)
            .field("url", &self.masked_url())
            .field("fps", &self.fps)
            .field("width", &self.width)
            .field("height", &self.height)
            .field("rtsp_transport", &self.rtsp_transport)
            .field("hwaccel", &self.hwaccel)
            .field("fit", &self.fit)
            .field("ffmpeg_path", &self.ffmpeg_path)
            .field("realtime", &self.realtime)
            .field("loop_file", &self.loop_file)
            .field("read_timeout_ms", &self.read_timeout_ms)
            .field("connect_timeout_ms", &self.connect_timeout_ms)
            .field("reconnect_initial_ms", &self.reconnect_initial_ms)
            .field("reconnect_max_ms", &self.reconnect_max_ms)
            .field("http_proxy", &self.http_proxy.as_deref().map(mask_url))
            .field("extra_input_args", &mask_args(&self.extra_input_args, &scrubber))
            .finish()
    }
}

/// RTSP transport policy.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum TransportMode {
    /// Alternate between TCP and UDP after repeated failures.
    Auto,
    /// Always use this transport.
    Fixed(String),
}

/// Hardware-decoding policy.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum HwMode {
    /// Software decoding.
    Software,
    /// `-hwaccel <name>`.
    Hwaccel(String),
    /// `<codec>_v4l2m2m` decoder (needs the codec name from a probe).
    V4l2m2m,
}

impl CameraConfig {
    /// Validates every field, including URL syntax, without touching network, devices or
    /// files. Use it to reject API input with a 4xx before storing a camera.
    pub fn validate(&self) -> Result<(), CameraError> {
        self.validate_settings()?;
        Source::parse(&self.url).map(|_| ())
    }

    /// Validates everything except the URL (URL problems surface as a `Failed` camera state).
    pub(crate) fn validate_settings(&self) -> Result<(), CameraError> {
        if !self.fps.is_finite() || !(MIN_FPS..=MAX_FPS).contains(&self.fps) {
            return Err(CameraError::InvalidConfig(format!(
                "fps must be between {MIN_FPS} and {MAX_FPS} (got {})",
                self.fps
            )));
        }
        for (name, value) in [("width", self.width), ("height", self.height)] {
            if let Some(v) = value {
                if v == 0 || v > MAX_DIMENSION {
                    return Err(CameraError::InvalidConfig(format!(
                        "{name} must be between 1 and {MAX_DIMENSION} (got {v})"
                    )));
                }
            }
        }
        if let (Some(w), Some(h)) = (self.width, self.height) {
            if u64::from(w) * u64::from(h) > MAX_PIXELS {
                return Err(CameraError::InvalidConfig(format!(
                    "{w}x{h} exceeds the {MAX_PIXELS}-pixel frame limit"
                )));
            }
        }
        self.transport_mode()?;
        self.hw_mode()?;
        if self.ffmpeg_path.trim().is_empty() {
            return Err(CameraError::InvalidConfig("ffmpeg_path is empty".into()));
        }
        let mut texts = self.extra_input_args.iter().chain(&self.http_proxy).chain([&self.ffmpeg_path]);
        if texts.any(|a| a.contains('\0')) {
            return Err(CameraError::InvalidConfig("ffmpeg_path / http_proxy / extra_input_args contain a NUL byte".into()));
        }
        Ok(())
    }

    /// Category of the configured source, or the URL error.
    pub fn source_kind(&self) -> Result<SourceKind, CameraError> {
        Source::parse(&self.url).map(|s| s.kind())
    }

    /// The URL with credentials masked: safe to log and to return to API clients.
    pub fn masked_url(&self) -> String {
        mask_url(&self.url)
    }

    /// Effective watchdog timeout: `read_timeout_ms` (0 = 10 s, minimum 500 ms), but never
    /// shorter than three frame intervals at the configured `fps`.
    pub fn read_timeout(&self) -> Duration {
        let base = if self.read_timeout_ms == 0 {
            DEFAULT_READ_TIMEOUT_MS
        } else {
            self.read_timeout_ms.max(MIN_READ_TIMEOUT_MS)
        };
        let three_frames_ms = if self.fps.is_finite() && self.fps > 0.0 {
            // Float-to-int casts saturate, so tiny fps values cannot overflow.
            (3000.0 / f64::from(self.fps)).ceil() as u64
        } else {
            0
        };
        Duration::from_millis(base.max(three_frames_ms))
    }

    /// Budget for connecting, probing and receiving the first frame: twice
    /// [`read_timeout`](CameraConfig::read_timeout) (slow RTSP handshakes, long GOPs).
    pub fn connect_timeout(&self) -> Duration {
        match self.connect_timeout_ms {
            0 => self.read_timeout().saturating_mul(2),
            ms => Duration::from_millis(ms).max(self.read_timeout()),
        }
    }

    pub(crate) fn transport_mode(&self) -> Result<TransportMode, CameraError> {
        let t = self.rtsp_transport.trim().to_ascii_lowercase();
        if t.is_empty() || t == "auto" {
            Ok(TransportMode::Auto)
        } else if RTSP_TRANSPORTS.contains(&t.as_str()) {
            Ok(TransportMode::Fixed(t))
        } else {
            Err(CameraError::InvalidConfig(format!(
                "rtsp_transport must be one of auto, {} (got '{}')",
                RTSP_TRANSPORTS.join(", "),
                self.rtsp_transport
            )))
        }
    }

    pub(crate) fn hw_mode(&self) -> Result<HwMode, CameraError> {
        let Some(raw) = self.hwaccel.as_deref() else {
            return Ok(HwMode::Software);
        };
        let name = raw.trim().to_ascii_lowercase();
        if SOFTWARE_ALIASES.contains(&name.as_str()) {
            return Ok(HwMode::Software);
        }
        if name == "v4l2m2m" {
            return Ok(HwMode::V4l2m2m);
        }
        if name.len() > 32 || !name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
            return Err(CameraError::InvalidConfig(format!("invalid hwaccel name '{raw}'")));
        }
        Ok(HwMode::Hwaccel(name))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg(url: &str) -> CameraConfig {
        CameraConfig { url: url.into(), ..CameraConfig::default() }
    }

    #[test]
    fn defaults_match_spec() {
        let c = CameraConfig::default();
        assert_eq!(c.fps, 6.0);
        assert_eq!(c.rtsp_transport, "tcp");
        assert_eq!(c.ffmpeg_path, "ffmpeg");
        assert_eq!(c.read_timeout_ms, 10_000);
        assert_eq!(c.reconnect_initial_ms, 1_000);
        assert_eq!(c.reconnect_max_ms, 30_000);
        assert!(c.width.is_none() && c.height.is_none() && c.hwaccel.is_none());
    }

    #[test]
    fn validation_accepts_good_and_rejects_bad_settings() {
        assert!(cfg("rtsp://cam/x").validate().is_ok());
        assert!(cfg("").validate().is_err(), "empty url fails full validation");
        assert!(cfg("").validate_settings().is_ok(), "url is not part of settings validation");
        let bad = [
            CameraConfig { fps: 0.0, ..cfg("0") },
            CameraConfig { fps: f32::NAN, ..cfg("0") },
            CameraConfig { fps: 1000.0, ..cfg("0") },
            CameraConfig { width: Some(0), ..cfg("0") },
            CameraConfig { height: Some(MAX_DIMENSION + 1), ..cfg("0") },
            CameraConfig { width: Some(16_000), height: Some(16_000), ..cfg("0") },
            CameraConfig { rtsp_transport: "carrier-pigeon".into(), ..cfg("0") },
            CameraConfig { hwaccel: Some("cuda; rm -rf".into()), ..cfg("0") },
            CameraConfig { ffmpeg_path: " ".into(), ..cfg("0") },
            CameraConfig { extra_input_args: vec!["a\0b".into()], ..cfg("0") },
        ];
        for c in bad {
            let err = c.validate_settings();
            assert!(matches!(err, Err(CameraError::InvalidConfig(_))), "{c:?} -> {err:?}");
        }
    }

    #[test]
    fn transport_and_hw_modes() {
        assert_eq!(cfg("x").transport_mode().ok(), Some(TransportMode::Fixed("tcp".into())));
        let auto = CameraConfig { rtsp_transport: " AUTO ".into(), ..cfg("x") };
        assert_eq!(auto.transport_mode().ok(), Some(TransportMode::Auto));
        let empty = CameraConfig { rtsp_transport: String::new(), ..cfg("x") };
        assert_eq!(empty.transport_mode().ok(), Some(TransportMode::Auto));
        let hw = |v: &str| CameraConfig { hwaccel: Some(v.into()), ..cfg("x") }.hw_mode().ok();
        assert_eq!(hw("none"), Some(HwMode::Software));
        assert_eq!(hw(""), Some(HwMode::Software));
        assert_eq!(hw("CUDA"), Some(HwMode::Hwaccel("cuda".into())));
        assert_eq!(hw("v4l2m2m"), Some(HwMode::V4l2m2m));
        assert_eq!(cfg("x").hw_mode().ok(), Some(HwMode::Software));
    }

    #[test]
    fn read_timeout_respects_minimums_and_frame_interval() {
        assert_eq!(cfg("x").read_timeout(), Duration::from_millis(10_000));
        assert_eq!(CameraConfig { read_timeout_ms: 0, ..cfg("x") }.read_timeout(), Duration::from_millis(10_000));
        assert_eq!(CameraConfig { read_timeout_ms: 10, ..cfg("x") }.read_timeout(), Duration::from_millis(500));
        let slow = CameraConfig { fps: 0.1, ..cfg("x") };
        assert_eq!(slow.read_timeout(), Duration::from_millis(30_000));
        assert_eq!(slow.connect_timeout(), Duration::from_millis(60_000));
        let quick = CameraConfig { read_timeout_ms: 4_000, connect_timeout_ms: 20_000, ..cfg("x") };
        assert_eq!((quick.read_timeout(), quick.connect_timeout()), (Duration::from_secs(4), Duration::from_secs(20)));
    }

    #[test]
    fn serde_defaults_fill_missing_fields() {
        let c: CameraConfig = serde_json::from_str(r#"{"id":"gate1","url":"rtsp://cam/x","fps":4}"#)
            .unwrap_or_else(|e| panic!("deserialize: {e}"));
        assert_eq!(c.id, "gate1");
        assert_eq!(c.fps, 4.0);
        assert_eq!(c.rtsp_transport, "tcp");
        assert_eq!(c.reconnect_max_ms, 30_000);
    }

    #[test]
    fn masked_url_and_kind() {
        let c = cfg("rtsp://admin:pw@cam/x");
        assert_eq!(c.masked_url(), "rtsp://admin:***@cam/x");
        assert_eq!(c.source_kind().ok(), Some(SourceKind::Rtsp));
        assert!(cfg("nope://x").source_kind().is_err());
    }

    #[test]
    fn debug_output_never_contains_credentials() {
        let c = CameraConfig {
            extra_input_args: vec!["-headers".into(), "Authorization: Basic c2VjcmV0".into(), "-an".into()],
            ..cfg("rtsp://admin:Pa#ss9876@10.0.0.5:554/user=admin&password=Other4321&channel=1")
        };
        let text = format!("{c:?} {c:#?}");
        for secret in ["Pa#ss9876", "ss9876", "Other4321", "c2VjcmV0"] {
            assert!(!text.contains(secret), "{secret} leaked: {text}");
        }
        assert!(text.contains("rtsp://admin:***@10.0.0.5:554/user=admin&password=***&channel=1"), "{text}");
        assert!(text.contains("\"-an\""), "ordinary options stay readable: {text}");
        // Serialization keeps the real URL: it is needed to persist the camera.
        let json = serde_json::to_string(&c).unwrap_or_default();
        assert!(json.contains("Pa#ss9876"));
    }
}
