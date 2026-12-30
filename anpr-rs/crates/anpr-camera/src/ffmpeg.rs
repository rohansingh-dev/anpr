//! ffmpeg / ffprobe command lines, probing and one-shot snapshots.

use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use tracing::debug;

use crate::config::{CameraConfig, MAX_DIMENSION, MAX_PIXELS};
use crate::error::CameraError;
use crate::frame::{VideoFrame, now_ms};
use crate::mask::{Scrubber, password_encoding_hint};
use crate::process::{self, program_name, tail_suffix};
use crate::source::Source;

/// Frames skipped by one-shot grabs from capture devices (auto-exposure settles first).
const DEVICE_SETTLE_FRAMES: u32 = 5;
/// ffprobe output is a handful of `key=value` lines.
const PROBE_MAX_OUTPUT: usize = 64 * 1024;
/// Device enumeration output (stderr of `-list_devices`).
const LIST_DEVICES_TIMEOUT: Duration = Duration::from_secs(10);
/// Largest PPM accepted from a one-shot grab: the pixel limit plus header slack.
const MAX_GRAB_BYTES: usize = (MAX_PIXELS as usize).saturating_mul(3).saturating_add(64);

/// A resolved ffmpeg input: everything needed to build the part of the command line up to and
/// including `-i <target>`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Input {
    /// Demuxer options that must precede `-i` (e.g. `-f dshow`).
    pub format_args: Vec<String>,
    /// The `-i` argument.
    pub target: String,
    /// Live source (network or device): low-latency flags apply.
    pub live: bool,
    /// Local file: `-re` / `-stream_loop` apply.
    pub file: bool,
    /// RTSP: `-rtsp_transport` applies.
    pub rtsp: bool,
    /// Timestamps should come from the arrival clock (HTTP MJPEG has none).
    pub wallclock: bool,
    /// Local capture device.
    pub device: bool,
}

impl Input {
    fn network(url: &str, rtsp: bool, wallclock: bool) -> Self {
        Self {
            format_args: Vec::new(),
            target: url.to_owned(),
            live: true,
            file: false,
            rtsp,
            wallclock,
            device: false,
        }
    }

    fn device(format_args: &[&str], target: String) -> Self {
        Self {
            format_args: format_args.iter().map(|s| (*s).to_owned()).collect(),
            target,
            live: true,
            file: false,
            rtsp: false,
            wallclock: false,
            device: true,
        }
    }
}

/// Native stream properties reported by a probe.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ProbeInfo {
    /// Display width (after applying rotation metadata, like ffmpeg's autorotate).
    pub width: u32,
    /// Display height.
    pub height: u32,
    /// Codec name (`h264`, `hevc`, ...), when known.
    pub codec: Option<String>,
}

/// Fails with [`CameraError::FileNotFound`] when a file source does not exist.
pub(crate) fn check_local_file(source: &Source) -> Result<(), CameraError> {
    let Source::File(path) = source else {
        return Ok(());
    };
    if path.to_string_lossy().contains('%') {
        return Ok(()); // image-sequence pattern such as frames/%05d.jpg
    }
    match std::fs::metadata(path) {
        Ok(meta) if meta.is_file() => Ok(()),
        Ok(_) => Err(CameraError::FileNotFound(format!("{} is not a regular file", path.display()))),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Err(CameraError::FileNotFound(path.display().to_string())),
        Err(e) => Err(CameraError::FileNotFound(format!("{} ({e})", path.display()))),
    }
}

/// Turns a parsed source into an ffmpeg input. Bare webcam indices are mapped to the platform
/// capture API; on Windows this enumerates DirectShow devices (spawns ffmpeg once).
pub(crate) fn resolve_input(
    source: &Source,
    cfg: &CameraConfig,
    timeout: Duration,
    cancel: &dyn Fn() -> bool,
) -> Result<Input, CameraError> {
    match source {
        Source::Network { scheme, url } => Ok(Input::network(
            url,
            scheme.starts_with("rtsp"),
            scheme.starts_with("http") && http_needs_wallclock(url),
        )),
        Source::File(path) => Ok(Input {
            format_args: Vec::new(),
            // The "file:" prefix stops ffmpeg from reading protocol prefixes inside a path.
            target: format!("file:{}", path.display()),
            live: false,
            file: true,
            rtsp: false,
            wallclock: false,
            device: false,
        }),
        Source::DirectShow { name, index } => dshow_input(cfg, name.as_deref(), *index, timeout, cancel),
        Source::V4l2(device) => Ok(Input::device(&["-f", "v4l2"], device.clone())),
        Source::AvFoundation(device) => Ok(avfoundation_input(device)),
        Source::WebcamIndex(index) => {
            if cfg!(windows) {
                dshow_input(cfg, None, *index, timeout, cancel)
            } else if cfg!(target_os = "macos") {
                Ok(avfoundation_input(&index.to_string()))
            } else if cfg!(unix) {
                Ok(Input::device(&["-f", "v4l2"], format!("/dev/video{index}")))
            } else {
                Err(CameraError::Device("webcam indices are not supported on this platform".into()))
            }
        }
    }
}

fn avfoundation_input(device: &str) -> Input {
    Input::device(&["-f", "avfoundation", "-framerate", "30"], device.to_owned())
}

fn dshow_input(
    cfg: &CameraConfig,
    name: Option<&str>,
    index: u32,
    timeout: Duration,
    cancel: &dyn Fn() -> bool,
) -> Result<Input, CameraError> {
    let (name, same_name_index) = match name {
        Some(name) => (name.to_owned(), 0),
        None => {
            let devices = list_dshow_devices(&cfg.ffmpeg_path, timeout.min(LIST_DEVICES_TIMEOUT), cancel)?;
            let position = usize::try_from(index).unwrap_or(usize::MAX);
            let Some(name) = devices.get(position) else {
                return Err(CameraError::Device(format!(
                    "webcam index {index} not found; {} DirectShow video device(s) available: [{}]",
                    devices.len(),
                    devices.join(", ")
                )));
            };
            // Identical cameras share a friendly name; pick the right one among them.
            let duplicates_before = devices[..position].iter().filter(|d| *d == name).count();
            (name.clone(), duplicates_before)
        }
    };
    let mut input = Input::device(&["-f", "dshow"], format!("video={name}"));
    if same_name_index > 0 {
        input.format_args.push("-video_device_number".into());
        input.format_args.push(same_name_index.to_string());
    }
    Ok(input)
}

/// Lists DirectShow video capture devices (friendly names, in ffmpeg's order).
pub(crate) fn list_dshow_devices(
    ffmpeg_path: &str,
    timeout: Duration,
    cancel: &dyn Fn() -> bool,
) -> Result<Vec<String>, CameraError> {
    let args: Vec<String> = ["-hide_banner", "-nostdin", "-list_devices", "true", "-f", "dshow", "-i", "dummy"]
        .iter()
        .map(|s| (*s).to_owned())
        .collect();
    // ffmpeg exits with an error ("Error opening input file dummy"): that is expected.
    let out = process::run_capture(ffmpeg_path, None, &args, timeout, PROBE_MAX_OUTPUT, &Scrubber::default(), cancel)?;
    let devices = parse_dshow_devices(&out.stderr);
    if devices.is_empty() {
        return Err(CameraError::Device(format!(
            "no DirectShow video capture devices found{}",
            tail_suffix(&out.stderr)
        )));
    }
    Ok(devices)
}

/// Parses `ffmpeg -list_devices true -f dshow -i dummy` output. Supports the current format
/// (`"Name" (video)`) and the pre-4.4 format (section headers + quoted names).
pub(crate) fn parse_dshow_devices(text: &str) -> Vec<String> {
    let mut devices = Vec::new();
    let mut legacy_video_section: Option<bool> = None;
    for raw in text.lines() {
        // Strip a "[dshow @ 0x...]" / "[in#0 @ ...]" log prefix.
        let body = match raw.trim_start().strip_prefix('[') {
            Some(after) => after.split_once("] ").map_or(after, |(_, rest)| rest),
            None => raw,
        };
        let line = body.trim();
        if line.contains("DirectShow video devices") {
            legacy_video_section = Some(true);
            continue;
        }
        if line.contains("DirectShow audio devices") {
            legacy_video_section = Some(false);
            continue;
        }
        let Some(quoted) = line.strip_prefix('"') else {
            continue;
        };
        let Some(end) = quoted.find('"') else {
            continue;
        };
        let name = &quoted[..end];
        let rest = quoted[end + 1..].trim();
        let is_video = match rest.strip_prefix('(').and_then(|r| r.strip_suffix(')')) {
            Some(types) => types.split(',').any(|t| t.trim() == "video"),
            None => rest.is_empty() && legacy_video_section == Some(true),
        };
        if is_video && !name.is_empty() {
            devices.push(name.to_owned());
        }
    }
    devices
}

/// HTTP MJPEG carries no timestamps (ffmpeg would assume 25 fps and the `fps` filter would
/// mis-sample); HLS/DASH playlists and container files do.
pub(crate) fn http_needs_wallclock(url: &str) -> bool {
    let path = url.split(['?', '#']).next().unwrap_or(url);
    let after_scheme = path.split_once("://").map_or(path, |(_, rest)| rest);
    let Some((_, path)) = after_scheme.split_once('/') else {
        return true; // no path at all: a camera root URL, typically MJPEG
    };
    let last = path.rsplit('/').next().unwrap_or("").to_ascii_lowercase();
    let ext = last.rsplit_once('.').map_or("", |(_, e)| e);
    !matches!(
        ext,
        "m3u8" | "m3u" | "mpd" | "mp4" | "m4v" | "mkv" | "mov" | "webm" | "ts" | "flv" | "avi"
    )
}

/// Formats an fps value for the `fps` filter: up to 4 decimals, no trailing zeros.
pub(crate) fn format_rate(fps: f32) -> String {
    let text = format!("{fps:.4}");
    let trimmed = text.trim_end_matches('0').trim_end_matches('.');
    if trimmed.is_empty() || trimmed == "0" { "1".into() } else { trimmed.to_owned() }
}

fn push_all(args: &mut Vec<String>, items: &[&str]) {
    args.extend(items.iter().map(|s| (*s).to_owned()));
}

/// Options shared by streaming and grabbing, up to and including `-i <target>`.
fn push_input(
    args: &mut Vec<String>,
    cfg: &CameraConfig,
    input: &Input,
    transport: Option<&str>,
    hwaccel: Option<&str>,
    decoder: Option<&str>,
    streaming: bool,
) {
    if input.rtsp {
        if let Some(t) = transport {
            push_all(args, &["-rtsp_transport", t]);
        }
    }
    if let Some(h) = hwaccel {
        push_all(args, &["-hwaccel", h]);
    }
    if let Some(d) = decoder {
        push_all(args, &["-c:v", d]);
    }
    if input.live {
        push_all(args, &["-fflags", "nobuffer", "-flags", "low_delay"]);
    }
    if input.wallclock {
        push_all(args, &["-use_wallclock_as_timestamps", "1"]);
    }
    if streaming && input.file {
        if cfg.realtime {
            // Frame threading holds up to ~16 decoded frames back, which turns paced playback
            // into bursts; slice threading has no such delay. (`-flags low_delay` would also
            // do it, but breaks B-frame reordering for MPEG-2/MPEG-4 files.)
            push_all(args, &["-thread_type", "slice", "-re"]);
        }
        if cfg.loop_file {
            push_all(args, &["-stream_loop", "-1"]);
        }
    }
    push_pixel_limit(args, cfg);
    args.extend(input.format_args.iter().cloned());
    args.extend(cfg.extra_input_args.iter().cloned());
    args.push("-i".into());
    args.push(input.target.clone());
}

/// Some cameras' clocks skip ahead: once by hours after connecting, or by most of a second
/// every second. The `fps` filter would fill the skips with copies, which push real pictures
/// out of the queue and make vehicles stand still and then jump. So a step of more than 0.2 s
/// counts only as far as that much real time has passed. Small steps always count: some
/// streams deliver seconds of video at once.
const STEADY_CLOCK: &str = "setpts='if(isnan(PREV_OUTPTS),0,PREV_OUTPTS+if(lte(PTS-PREV_INPTS,0.2/TB),max(PTS-PREV_INPTS,0),clip(PTS-PREV_INPTS,0,max(0,(time(0)-RTCSTART/1000000+0.2)/TB-PREV_OUTPTS))))',";

/// Command line of a streaming session:
/// `-hide_banner -loglevel error -nostdin -nostats [-rtsp_transport T] [-hwaccel X | -c:v D]
/// [-fflags nobuffer -flags low_delay | -thread_type slice -re] [-stream_loop -1] [extra] -i URL -an -sn -dn
/// -vf [steady clock,]fps=F,scale=W:H -pix_fmt rgb24 -f rawvideo pipe:1`.
///
/// `scale` is always present so the byte layout is guaranteed even if the source changes
/// resolution mid-stream (ffmpeg rescales instead of desynchronising the raw pipe).
pub(crate) fn stream_args(
    cfg: &CameraConfig,
    input: &Input,
    transport: Option<&str>,
    hwaccel: Option<&str>,
    decoder: Option<&str>,
    width: u32,
    height: u32,
) -> Vec<String> {
    let mut args = Vec::with_capacity(40);
    push_all(&mut args, &["-hide_banner", "-loglevel", "error", "-nostdin", "-nostats"]);
    push_input(&mut args, cfg, input, transport, hwaccel, decoder, true);
    push_all(&mut args, &["-an", "-sn", "-dn", "-vf"]);
    let steady = if input.live { STEADY_CLOCK } else { "" };
    args.push(format!("{steady}fps={},scale={width}:{height}", format_rate(cfg.fps)));
    push_all(&mut args, &["-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"]);
    args
}

/// `scale` filter for one-shot grabs; a single configured dimension keeps the aspect ratio
/// with an even other dimension (same rounding as the streaming path).
pub(crate) fn scale_filter(width: Option<u32>, height: Option<u32>) -> Option<String> {
    match (width, height) {
        (Some(w), Some(h)) => Some(format!("scale={w}:{h}")),
        (Some(w), None) => Some(format!("scale={w}:-2")),
        (None, Some(h)) => Some(format!("scale=-2:{h}")),
        (None, None) => None,
    }
}

/// Command line of a one-shot grab: one frame as a binary PPM (`P6`) on stdout, so the frame
/// size comes from the header and no probe is needed.
pub(crate) fn grab_args(
    cfg: &CameraConfig,
    input: &Input,
    transport: Option<&str>,
    scale: Option<&str>,
    settle_frames: u32,
) -> Vec<String> {
    let mut args = Vec::with_capacity(40);
    push_all(&mut args, &["-hide_banner", "-loglevel", "error", "-nostdin", "-nostats"]);
    push_input(&mut args, cfg, input, transport, None, None, false);
    push_all(&mut args, &["-an", "-sn", "-dn", "-frames:v", "1"]);
    let mut filters = Vec::new();
    if settle_frames > 0 {
        filters.push(format!("select=gte(n\\,{settle_frames})"));
    }
    if let Some(scale) = scale {
        filters.push(scale.to_owned());
    }
    if !filters.is_empty() {
        args.push("-vf".into());
        args.push(filters.join(","));
    }
    push_all(&mut args, &["-pix_fmt", "rgb24", "-c:v", "ppm", "-f", "image2pipe", "pipe:1"]);
    args
}

/// ffprobe command line printing `codec_name`, `width`, `height` and rotation of the first
/// video stream as `key=value` lines.
pub(crate) fn probe_args(cfg: &CameraConfig, input: &Input, transport: Option<&str>) -> Vec<String> {
    let mut args = Vec::with_capacity(24);
    push_all(&mut args, &["-hide_banner", "-v", "error"]);
    if input.rtsp {
        if let Some(t) = transport {
            push_all(&mut args, &["-rtsp_transport", t]);
        }
    }
    push_pixel_limit(&mut args, cfg);
    args.extend(input.format_args.iter().cloned());
    args.extend(cfg.extra_input_args.iter().cloned());
    push_all(
        &mut args,
        &[
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,codec_name:stream_side_data=rotation:stream_tags=rotate",
            "-of",
            "default=noprint_wrappers=1",
            "-i",
        ],
    );
    args.push(input.target.clone());
    args
}

/// Parses ffprobe `key=value` output. Rotation of ±90/270° swaps width and height when ffmpeg
/// autorotates (the default), so the result matches the frames ffmpeg will produce.
pub(crate) fn parse_probe_output(text: &str, autorotate: bool) -> Option<ProbeInfo> {
    let (mut width, mut height, mut codec, mut rotation) = (None, None, None, None);
    for line in text.lines() {
        let Some((key, value)) = line.trim().split_once('=') else {
            continue;
        };
        let value = value.trim();
        match key.trim() {
            "width" if width.is_none() => width = value.parse::<u32>().ok(),
            "height" if height.is_none() => height = value.parse::<u32>().ok(),
            "codec_name" if codec.is_none() => {
                codec = Some(value.to_owned()).filter(|c| !c.is_empty() && c != "unknown" && c != "N/A");
            }
            "rotation" | "TAG:rotate" if rotation.is_none() => {
                rotation = value.parse::<f64>().ok().filter(|r| r.is_finite()).map(|r| r.round() as i64);
            }
            _ => {}
        }
    }
    let (mut width, mut height) = (width?, height?);
    if width == 0 || height == 0 {
        return None;
    }
    if autorotate && rotation.is_some_and(|r| r.rem_euclid(180) == 90) {
        std::mem::swap(&mut width, &mut height);
    }
    Some(ProbeInfo { width, height, codec })
}

/// Has the decoder refuse pictures far beyond [`CameraConfig::fit`].
fn push_pixel_limit(args: &mut Vec<String>, cfg: &CameraConfig) {
    if let Some((w, h)) = cfg.fit {
        push_all(args, &["-max_pixels", &(2 * u64::from(w) * u64::from(h)).to_string()]);
    }
}

/// What to say when it did.
pub(crate) fn too_large(cfg: &CameraConfig, stderr: &str) -> Option<CameraError> {
    let (w, h) = cfg.fit.filter(|_| stderr.contains("exceeds specified max pixel count"))?;
    Some(CameraError::Ffmpeg(format!("the pictures of the camera are too large; choose a stream with at most {w} x {h} pixels")))
}

/// ffprobe/ffmpeg option-parsing failures (e.g. ffmpeg-only options in `extra_input_args`, or
/// an old ffprobe without some section) — worth retrying the probe with ffmpeg itself.
fn looks_like_option_error(stderr: &str) -> bool {
    const PATTERNS: &[&str] = &[
        "Unrecognized option",
        "Option not found",
        "No match for section",
        "Failed to set value",
        "Error splitting the argument list",
        "Invalid option",
    ];
    PATTERNS.iter().any(|p| stderr.contains(p))
}

/// Path of the `ffprobe` executable that accompanies `ffmpeg_path`:
/// `"ffmpeg"` → `"ffprobe"`, `"C:/ff/bin/ffmpeg.exe"` → `"C:/ff/bin/ffprobe.exe"`,
/// `"/opt/ffmpeg-7/bin/ffmpeg-7"` → `"/opt/ffmpeg-7/bin/ffprobe-7"`.
pub fn ffprobe_path(ffmpeg_path: &str) -> String {
    let path = Path::new(ffmpeg_path);
    let Some(file) = path.file_name().and_then(|f| f.to_str()) else {
        return "ffprobe".into();
    };
    let lower = file.to_ascii_lowercase();
    let probe_file = match lower.find("ffmpeg") {
        Some(i) => format!("{}ffprobe{}", &file[..i], &file[i + "ffmpeg".len()..]),
        None if lower.ends_with(".exe") => "ffprobe.exe".to_owned(),
        None => "ffprobe".to_owned(),
    };
    match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.join(probe_file).to_string_lossy().into_owned(),
        _ => probe_file,
    }
}

/// Probes the native (display) size and codec of `input`: ffprobe first, then ffmpeg itself
/// (one decoded frame) when ffprobe is missing or rejects the options.
pub(crate) fn probe(
    cfg: &CameraConfig,
    input: &Input,
    transport: Option<&str>,
    timeout: Duration,
    scrubber: &Scrubber,
    cancel: &dyn Fn() -> bool,
) -> Result<ProbeInfo, CameraError> {
    let deadline = Instant::now() + timeout;
    let ffprobe = ffprobe_path(&cfg.ffmpeg_path);
    let autorotate = !cfg.extra_input_args.iter().any(|a| a == "-noautorotate");
    let args = probe_args(cfg, input, transport);
    match process::run_capture(&ffprobe, cfg.http_proxy.as_deref(), &args, timeout, PROBE_MAX_OUTPUT, scrubber, cancel) {
        Ok(out) => {
            if let Some(info) = parse_probe_output(&String::from_utf8_lossy(&out.stdout), autorotate) {
                return Ok(info);
            }
            if let Some(e) = too_large(cfg, &out.stderr) {
                return Err(e);
            }
            if !looks_like_option_error(&out.stderr) {
                return Err(CameraError::Ffmpeg(if out.status.success() {
                    "ffprobe found no video stream in the source".to_owned()
                } else {
                    format!("ffprobe could not open the source{}", tail_suffix(&out.stderr))
                }));
            }
            debug!(stderr = %out.stderr, "ffprobe rejected the options; probing with ffmpeg");
        }
        Err(CameraError::Spawn { source, .. }) if source.kind() == std::io::ErrorKind::NotFound => {
            debug!(ffprobe = %ffprobe, "ffprobe not found; probing with ffmpeg");
        }
        Err(e) => return Err(e),
    }
    let remaining = deadline.saturating_duration_since(Instant::now());
    if remaining.is_zero() {
        return Err(CameraError::Timeout(format!("probe timed out after {} ms", timeout.as_millis())));
    }
    let (width, height, _) = grab_raw(cfg, input, transport, None, 0, remaining, scrubber, cancel)?;
    Ok(ProbeInfo { width, height, codec: None })
}

/// Grabs one frame as PPM and returns `(width, height, rgb24)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn grab_raw(
    cfg: &CameraConfig,
    input: &Input,
    transport: Option<&str>,
    scale: Option<&str>,
    settle_frames: u32,
    timeout: Duration,
    scrubber: &Scrubber,
    cancel: &dyn Fn() -> bool,
) -> Result<(u32, u32, Vec<u8>), CameraError> {
    let args = grab_args(cfg, input, transport, scale, settle_frames);
    let out = process::run_capture(&cfg.ffmpeg_path, cfg.http_proxy.as_deref(), &args, timeout, MAX_GRAB_BYTES, scrubber, cancel)?;
    if out.stdout.is_empty() {
        if let Some(e) = too_large(cfg, &out.stderr) {
            return Err(e);
        }
        let name = program_name(&cfg.ffmpeg_path);
        return Err(CameraError::Ffmpeg(if out.stderr.trim().is_empty() {
            format!("{name} delivered no video frame (exit status {})", out.status)
        } else {
            format!("{name} delivered no video frame{}", tail_suffix(&out.stderr))
        }));
    }
    let (width, height, offset) = parse_ppm(&out.stdout)?;
    let len = VideoFrame::expected_len(width, height)
        .ok_or_else(|| CameraError::Ffmpeg(format!("frame size {width}x{height} overflows")))?;
    let mut data = out.stdout;
    data.drain(..offset);
    data.truncate(len);
    Ok((width, height, data))
}

/// Parses a binary PPM (`P6`, maxval 255) header; returns `(width, height, data_offset)` after
/// checking that the buffer holds the whole frame and the size is within limits.
pub(crate) fn parse_ppm(buf: &[u8]) -> Result<(u32, u32, usize), CameraError> {
    let bad = |what: &str| CameraError::Ffmpeg(format!("invalid PPM frame from ffmpeg: {what}"));
    if buf.len() < 2 || &buf[..2] != b"P6" {
        return Err(bad("missing P6 magic"));
    }
    let mut pos = 2;
    let mut fields = [0u64; 3];
    for field in &mut fields {
        // Whitespace and comments between tokens.
        loop {
            match buf.get(pos) {
                Some(b) if b.is_ascii_whitespace() => pos += 1,
                Some(b'#') => {
                    while buf.get(pos).is_some_and(|&b| b != b'\n') {
                        pos += 1;
                    }
                }
                Some(_) => break,
                None => return Err(bad("truncated header")),
            }
        }
        let start = pos;
        while buf.get(pos).is_some_and(u8::is_ascii_digit) && pos - start < 10 {
            pos += 1;
        }
        if pos == start {
            return Err(bad("expected a number"));
        }
        *field = std::str::from_utf8(&buf[start..pos])
            .ok()
            .and_then(|s| s.parse().ok())
            .ok_or_else(|| bad("bad number"))?;
    }
    // Exactly one whitespace byte separates the header from the pixels.
    if !buf.get(pos).is_some_and(u8::is_ascii_whitespace) {
        return Err(bad("missing separator after header"));
    }
    pos += 1;
    let [width, height, maxval] = fields;
    if maxval != 255 {
        return Err(bad("only 8-bit PPM is supported"));
    }
    let (Ok(width), Ok(height)) = (u32::try_from(width), u32::try_from(height)) else {
        return Err(bad("dimensions out of range"));
    };
    check_frame_size(width, height)?;
    let len = VideoFrame::expected_len(width, height).ok_or_else(|| bad("dimensions overflow"))?;
    if buf.len() - pos < len {
        return Err(bad("truncated pixel data"));
    }
    Ok((width, height, pos))
}

/// Rejects zero or oversized frame dimensions.
pub(crate) fn check_frame_size(width: u32, height: u32) -> Result<(), CameraError> {
    if width == 0 || height == 0 || width > MAX_DIMENSION || height > MAX_DIMENSION {
        return Err(CameraError::Ffmpeg(format!("unsupported frame size {width}x{height}")));
    }
    if u64::from(width) * u64::from(height) > MAX_PIXELS {
        return Err(CameraError::Ffmpeg(format!(
            "frame size {width}x{height} exceeds the {MAX_PIXELS}-pixel limit; set width/height"
        )));
    }
    Ok(())
}

/// Output frame size from the configured dimensions and the probed native size. A single
/// configured dimension keeps the aspect ratio with an even other dimension (ffmpeg `-2`).
pub(crate) fn output_size(width: Option<u32>, height: Option<u32>, native: Option<(u32, u32)>) -> Option<(u32, u32)> {
    match (width, height) {
        (Some(w), Some(h)) => Some((w, h)),
        (Some(w), None) => {
            let (nw, nh) = native?;
            Some((w, even_scaled(w, nh, nw)?))
        }
        (None, Some(h)) => {
            let (nw, nh) = native?;
            Some((even_scaled(h, nw, nh)?, h))
        }
        (None, None) => native,
    }
}

/// `size` scaled down until it fits into `limit`, which may lie on its side.
pub(crate) fn fit((w, h): (u32, u32), limit: Option<(u32, u32)>) -> Option<(u32, u32)> {
    let Some((a, b)) = limit else { return Some((w, h)) };
    let (most_w, most_h) = if w >= h { (a.max(b), a.min(b)) } else { (a.min(b), a.max(b)) };
    if w <= most_w && h <= most_h {
        return Some((w, h));
    }
    // The side that is too long by more decides.
    if u64::from(w) * u64::from(most_h) >= u64::from(h) * u64::from(most_w) {
        Some((most_w, even_scaled(most_w, h, w)?))
    } else {
        Some((even_scaled(most_h, w, h)?, most_h))
    }
}

/// `round(target * num / den / 2) * 2`, at least 2 — identical to ffmpeg's `scale=W:-2`.
fn even_scaled(target: u32, num: u32, den: u32) -> Option<u32> {
    if den == 0 {
        return None;
    }
    let (target, num, den) = (u64::from(target), u64::from(num), u64::from(den));
    let value = (target * num + den) / (2 * den) * 2;
    u32::try_from(value.max(2)).ok()
}

/// Maps a codec name to the matching V4L2 memory-to-memory hardware decoder.
pub(crate) fn v4l2m2m_decoder(codec: &str) -> Option<&'static str> {
    Some(match codec {
        "h264" => "h264_v4l2m2m",
        "hevc" | "h265" => "hevc_v4l2m2m",
        "mpeg2video" => "mpeg2_v4l2m2m",
        "mpeg4" => "mpeg4_v4l2m2m",
        "h263" => "h263_v4l2m2m",
        "vc1" => "vc1_v4l2m2m",
        "vp8" => "vp8_v4l2m2m",
        "vp9" => "vp9_v4l2m2m",
        _ => return None,
    })
}

/// Initial RTSP transport for one-shot operations (`auto` starts with TCP).
fn initial_transport(cfg: &CameraConfig) -> Result<Option<String>, CameraError> {
    Ok(match cfg.transport_mode()? {
        crate::config::TransportMode::Auto => Some("tcp".to_owned()),
        crate::config::TransportMode::Fixed(t) => Some(t),
    })
}

fn effective_timeout(cfg: &CameraConfig, timeout_ms: u64) -> Duration {
    if timeout_ms == 0 { cfg.connect_timeout() } else { Duration::from_millis(timeout_ms) }
}

/// Appends the password-encoding advice to ffmpeg failures of URLs that ffmpeg cannot parse
/// (unencoded `#`, `?` or `/` in the password); other errors are returned unchanged.
fn with_url_hint(err: CameraError, url: &str) -> CameraError {
    let Some(hint) = password_encoding_hint(url) else {
        return err;
    };
    match err {
        CameraError::Ffmpeg(message) => CameraError::Ffmpeg(format!("{message} ({hint})")),
        CameraError::Timeout(message) => CameraError::Timeout(format!("{message} ({hint})")),
        other => other,
    }
}

/// Grabs one fresh frame (one-shot snapshot, no live worker needed).
///
/// Opens the source, waits for the first decodable frame (capture devices skip a few frames so
/// auto-exposure can settle), applies `width`/`height` scaling, and returns it as an RGB24
/// [`VideoFrame`] with `seq == 0`. `timeout_ms == 0` uses
/// [`CameraConfig::connect_timeout`]. The ffmpeg process is always gone when this returns.
/// Errors are [`CameraError`]s (via `anyhow`) and never contain the camera password.
pub fn grab_frame(cfg: &CameraConfig, timeout_ms: u64) -> anyhow::Result<VideoFrame> {
    Ok(grab_frame_inner(cfg, timeout_ms).map_err(|e| with_url_hint(e, &cfg.url))?)
}

fn grab_frame_inner(cfg: &CameraConfig, timeout_ms: u64) -> Result<VideoFrame, CameraError> {
    cfg.validate_settings()?;
    let source = Source::parse(&cfg.url)?;
    check_local_file(&source)?;
    let timeout = effective_timeout(cfg, timeout_ms);
    let deadline = Instant::now() + timeout;
    let never = || false;
    let input = resolve_input(&source, cfg, timeout, &never)?;
    let transport = initial_transport(cfg)?;
    let scale = scale_filter(cfg.width, cfg.height);
    let settle = if input.device { DEVICE_SETTLE_FRAMES } else { 0 };
    let remaining = deadline.saturating_duration_since(Instant::now());
    let scrubber = Scrubber::for_url(&cfg.url);
    let (width, height, data) = grab_raw(
        cfg,
        &input,
        transport.as_deref(),
        scale.as_deref(),
        settle,
        remaining,
        &scrubber,
        &never,
    )?;
    Ok(VideoFrame {
        camera_id: Arc::from(cfg.id.as_str()),
        seq: 0,
        ts_ms: now_ms(),
        width,
        height,
        data: Arc::new(data),
    })
}

/// Native frame size `(width, height)` of the source, via ffprobe (ffprobe is looked up next
/// to `ffmpeg_path`; when it is missing, ffmpeg decodes one frame instead). Rotation metadata
/// is applied, so the result matches the frames ffmpeg delivers. `width`/`height` of `cfg`
/// are ignored. `timeout_ms == 0` uses [`CameraConfig::connect_timeout`].
pub fn probe_size(cfg: &CameraConfig, timeout_ms: u64) -> anyhow::Result<(u32, u32)> {
    Ok(probe_size_inner(cfg, timeout_ms).map_err(|e| with_url_hint(e, &cfg.url))?)
}

fn probe_size_inner(cfg: &CameraConfig, timeout_ms: u64) -> Result<(u32, u32), CameraError> {
    cfg.validate_settings()?;
    let source = Source::parse(&cfg.url)?;
    check_local_file(&source)?;
    let timeout = effective_timeout(cfg, timeout_ms);
    let deadline = Instant::now() + timeout;
    let never = || false;
    let input = resolve_input(&source, cfg, timeout, &never)?;
    let transport = initial_transport(cfg)?;
    let remaining = deadline.saturating_duration_since(Instant::now());
    let info = probe(cfg, &input, transport.as_deref(), remaining, &Scrubber::for_url(&cfg.url), &never)?;
    Ok((info.width, info.height))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg(url: &str) -> CameraConfig {
        CameraConfig { url: url.into(), ..CameraConfig::default() }
    }

    fn input_for(c: &CameraConfig) -> Input {
        let source = Source::parse(&c.url).unwrap_or_else(|e| panic!("{e}"));
        resolve_input(&source, c, Duration::from_secs(1), &|| false).unwrap_or_else(|e| panic!("{e}"))
    }

    /// Value following `flag` in `args`.
    fn value_of<'a>(args: &'a [String], flag: &str) -> Option<&'a str> {
        args.iter().position(|a| a == flag).and_then(|i| args.get(i + 1)).map(String::as_str)
    }

    fn index_of(args: &[String], flag: &str) -> usize {
        args.iter().position(|a| a == flag).unwrap_or_else(|| panic!("{flag} missing in {args:?}"))
    }

    #[test]
    fn rtsp_stream_args_follow_the_recipe() {
        let c = cfg("rtsp://admin:pw@10.0.0.2:554/Streaming/Channels/101");
        let input = input_for(&c);
        let args = stream_args(&c, &input, Some("tcp"), None, None, 1280, 720);
        assert_eq!(&args[..5], ["-hide_banner", "-loglevel", "error", "-nostdin", "-nostats"]);
        assert_eq!(value_of(&args, "-rtsp_transport"), Some("tcp"));
        assert_eq!(value_of(&args, "-fflags"), Some("nobuffer"));
        assert_eq!(value_of(&args, "-flags"), Some("low_delay"));
        assert_eq!(value_of(&args, "-i"), Some("rtsp://admin:pw@10.0.0.2:554/Streaming/Channels/101"));
        assert_eq!(value_of(&args, "-vf"), Some(format!("{STEADY_CLOCK}fps=6,scale=1280:720").as_str()));
        assert_eq!(value_of(&args, "-pix_fmt"), Some("rgb24"));
        assert_eq!(value_of(&args, "-f"), Some("rawvideo"));
        assert_eq!(args.last().map(String::as_str), Some("pipe:1"));
        assert!(index_of(&args, "-rtsp_transport") < index_of(&args, "-i"));
        assert!(index_of(&args, "-i") < index_of(&args, "-an"));
        for flag in ["-an", "-sn", "-dn"] {
            assert!(args.iter().any(|a| a == flag), "{flag}");
        }
        assert!(!args.iter().any(|a| a == "-re" || a == "-stream_loop" || a == "-hwaccel"));
        assert!(!args.iter().any(|a| a == "-use_wallclock_as_timestamps"));
    }

    #[test]
    fn hwaccel_decoder_and_extra_args_go_before_input() {
        let c = CameraConfig {
            extra_input_args: vec!["-analyzeduration".into(), "1000000".into()],
            ..cfg("rtsp://cam/x")
        };
        let input = input_for(&c);
        let args = stream_args(&c, &input, Some("udp"), Some("cuda"), None, 640, 360);
        assert_eq!(value_of(&args, "-hwaccel"), Some("cuda"));
        assert_eq!(value_of(&args, "-rtsp_transport"), Some("udp"));
        assert!(index_of(&args, "-hwaccel") < index_of(&args, "-i"));
        assert!(index_of(&args, "-analyzeduration") < index_of(&args, "-i"));
        assert!(index_of(&args, "-fflags") < index_of(&args, "-analyzeduration"), "extras override built-ins");
        let pi = stream_args(&c, &input, None, None, Some("h264_v4l2m2m"), 640, 360);
        assert_eq!(value_of(&pi, "-c:v"), Some("h264_v4l2m2m"));
        assert!(index_of(&pi, "-c:v") < index_of(&pi, "-i"));
        assert!(!pi.iter().any(|a| a == "-rtsp_transport"));
    }

    #[test]
    fn file_args_use_realtime_loop_and_file_prefix() {
        let c = CameraConfig { realtime: true, loop_file: true, fps: 2.5, ..cfg("clips/gate.mp4") };
        let input = input_for(&c);
        assert!(input.file && !input.live);
        let args = stream_args(&c, &input, Some("tcp"), None, None, 320, 240);
        assert_eq!(value_of(&args, "-i"), Some("file:clips/gate.mp4"));
        assert!(args.iter().any(|a| a == "-re"));
        assert_eq!(value_of(&args, "-thread_type"), Some("slice"), "paced playback without frame-thread bursts");
        assert_eq!(value_of(&args, "-stream_loop"), Some("-1"));
        assert!(index_of(&args, "-stream_loop") < index_of(&args, "-i"));
        assert_eq!(value_of(&args, "-vf"), Some("fps=2.5,scale=320:240"));
        assert!(!args.iter().any(|a| a == "-rtsp_transport" || a == "nobuffer"));
        let plain = CameraConfig { realtime: false, loop_file: false, ..c };
        let args = stream_args(&plain, &input, None, None, None, 320, 240);
        assert!(!args.iter().any(|a| a == "-re" || a == "-stream_loop" || a == "-thread_type"));
    }

    #[test]
    fn http_mjpeg_uses_wallclock_timestamps_but_hls_does_not() {
        let mjpeg = cfg("http://10.0.0.7/mjpg/video.mjpg?resolution=640x480");
        let args = stream_args(&mjpeg, &input_for(&mjpeg), None, None, None, 640, 480);
        assert_eq!(value_of(&args, "-use_wallclock_as_timestamps"), Some("1"));
        let hls = cfg("https://cdn.example.com/live/cam.m3u8?token=x");
        let args = stream_args(&hls, &input_for(&hls), None, None, None, 640, 480);
        assert!(!args.iter().any(|a| a == "-use_wallclock_as_timestamps"));
        assert!(http_needs_wallclock("http://10.0.0.7"));
        assert!(http_needs_wallclock("http://10.0.0.7:8080/videostream.cgi?user=a"));
        assert!(!http_needs_wallclock("http://h/rec/clip.MP4"));
        assert!(!http_needs_wallclock("http://h/live/stream.ts"));
    }

    #[test]
    fn device_inputs() {
        let named = cfg("dshow://HP Wide Vision HD Camera");
        let input = input_for(&named);
        assert!(input.device && input.live);
        let args = stream_args(&named, &input, Some("tcp"), None, None, 1280, 720);
        assert_eq!(value_of(&args, "-f"), Some("dshow"));
        assert_eq!(value_of(&args, "-i"), Some("video=HP Wide Vision HD Camera"));
        assert!(!args.iter().any(|a| a == "-rtsp_transport"));
        let v4l2 = cfg("v4l2:///dev/video1");
        let args = stream_args(&v4l2, &input_for(&v4l2), None, None, None, 640, 480);
        assert_eq!(value_of(&args, "-f"), Some("v4l2"));
        assert_eq!(value_of(&args, "-i"), Some("/dev/video1"));
        let mac = cfg("avfoundation://0");
        let args = stream_args(&mac, &input_for(&mac), None, None, None, 640, 480);
        assert_eq!(value_of(&args, "-f"), Some("avfoundation"));
        assert_eq!(value_of(&args, "-framerate"), Some("30"));
        // extra args come after the device format so they can override it
        let custom = CameraConfig { extra_input_args: vec!["-input_format".into(), "mjpeg".into()], ..v4l2 };
        let args = stream_args(&custom, &input_for(&custom), None, None, None, 640, 480);
        assert!(index_of(&args, "-f") < index_of(&args, "-input_format"));
    }

    #[cfg(not(windows))]
    #[test]
    fn webcam_index_maps_to_platform_device() {
        let c = cfg("2");
        let input = input_for(&c);
        assert!(input.device);
        if cfg!(target_os = "macos") {
            assert_eq!(input.target, "2");
        } else {
            assert_eq!(input.target, "/dev/video2");
            assert_eq!(input.format_args, ["-f", "v4l2"]);
        }
    }

    #[test]
    fn grab_and_probe_args() {
        let c = cfg("rtsp://cam/x");
        let input = input_for(&c);
        let args = grab_args(&c, &input, Some("tcp"), Some("scale=160:-2"), 0);
        assert_eq!(value_of(&args, "-frames:v"), Some("1"));
        assert_eq!(value_of(&args, "-c:v"), Some("ppm"));
        assert_eq!(value_of(&args, "-f"), Some("image2pipe"));
        assert_eq!(value_of(&args, "-vf"), Some("scale=160:-2"));
        assert!(!args.iter().any(|a| a == "-re"));
        let settle = grab_args(&c, &input, None, None, 5);
        assert_eq!(value_of(&settle, "-vf"), Some("select=gte(n\\,5)"));
        let file = cfg("a.mp4");
        let none = grab_args(&file, &input_for(&file), None, None, 0);
        assert!(!none.iter().any(|a| a == "-vf"));
        let probe = probe_args(&c, &input, Some("tcp"));
        assert_eq!(value_of(&probe, "-rtsp_transport"), Some("tcp"));
        assert_eq!(value_of(&probe, "-select_streams"), Some("v:0"));
        assert_eq!(value_of(&probe, "-i"), Some("rtsp://cam/x"));
        assert!(value_of(&probe, "-show_entries").is_some_and(|v| v.contains("width,height")));
    }

    #[test]
    fn scale_and_output_size() {
        assert_eq!(scale_filter(Some(160), Some(90)).as_deref(), Some("scale=160:90"));
        assert_eq!(scale_filter(Some(160), None).as_deref(), Some("scale=160:-2"));
        assert_eq!(scale_filter(None, Some(90)).as_deref(), Some("scale=-2:90"));
        assert_eq!(scale_filter(None, None), None);
        assert_eq!(output_size(Some(640), Some(360), None), Some((640, 360)));
        assert_eq!(output_size(None, None, Some((1920, 1080))), Some((1920, 1080)));
        assert_eq!(output_size(Some(160), None, Some((320, 240))), Some((160, 120)));
        assert_eq!(output_size(None, Some(720), Some((1920, 1080))), Some((1280, 720)));
        assert_eq!(output_size(Some(1000), None, Some((1366, 768))), Some((1000, 562)));
        assert_eq!(output_size(Some(1), None, Some((1920, 1080))), Some((1, 2)));
        assert_eq!(output_size(Some(160), None, None), None);
        let uhd = Some((3840, 2160));
        assert_eq!(fit((8000, 6000), None), Some((8000, 6000)));
        for (size, fitting) in [
            ((3840, 2160), (3840, 2160)),
            ((2160, 3840), (2160, 3840)),
            ((640, 480), (640, 480)),
            ((4000, 3000), (2880, 2160)),
            ((3000, 4000), (2160, 2880)),
            ((5120, 1440), (3840, 1080)),
            ((2592, 2592), (2160, 2160)),
        ] {
            assert_eq!(fit(size, uhd), Some(fitting), "{size:?}");
        }
        assert_eq!(output_size(None, None, None), None);
    }

    #[test]
    fn rate_formatting() {
        assert_eq!(format_rate(6.0), "6");
        assert_eq!(format_rate(2.5), "2.5");
        assert_eq!(format_rate(0.2), "0.2");
        assert_eq!(format_rate(29.97), "29.97");
        assert_eq!(format_rate(1.0 / 3.0), "0.3333");
        assert_eq!(format_rate(0.01), "0.01");
    }

    #[test]
    fn probe_output_parsing() {
        let plain = "codec_name=h264\nwidth=1920\nheight=1080\n";
        assert_eq!(
            parse_probe_output(plain, true),
            Some(ProbeInfo { width: 1920, height: 1080, codec: Some("h264".into()) })
        );
        let rotated = "codec_name=mpeg4\nwidth=320\nheight=240\nrotation=90\n";
        assert_eq!(parse_probe_output(rotated, true).map(|p| (p.width, p.height)), Some((240, 320)));
        assert_eq!(parse_probe_output(rotated, false).map(|p| (p.width, p.height)), Some((320, 240)));
        let negative = "width=320\r\nheight=240\r\nrotation=-90\r\n";
        assert_eq!(parse_probe_output(negative, true).map(|p| (p.width, p.height)), Some((240, 320)));
        let upside_down = "width=320\nheight=240\nrotation=180\n";
        assert_eq!(parse_probe_output(upside_down, true).map(|p| (p.width, p.height)), Some((320, 240)));
        let legacy_tag = "width=640\nheight=480\nTAG:rotate=270\n";
        assert_eq!(parse_probe_output(legacy_tag, true).map(|p| (p.width, p.height)), Some((480, 640)));
        assert_eq!(parse_probe_output("codec_name=unknown\nwidth=8\nheight=8", true).and_then(|p| p.codec), None);
        assert_eq!(parse_probe_output("width=N/A\nheight=N/A\n", true), None);
        assert_eq!(parse_probe_output("width=0\nheight=480\n", true), None);
        assert_eq!(parse_probe_output("", true), None);
    }

    #[test]
    fn ppm_parsing() {
        let mut ppm = b"P6\n2 1\n255\n".to_vec();
        ppm.extend_from_slice(&[1, 2, 3, 4, 5, 6]);
        assert_eq!(parse_ppm(&ppm).ok(), Some((2, 1, 11)));
        let mut commented = b"P6 # made by test\n2 # w\n1\n255\n".to_vec();
        commented.extend_from_slice(&[0; 6]);
        assert_eq!(parse_ppm(&commented).ok().map(|(w, h, _)| (w, h)), Some((2, 1)));
        for bad in [
            &b""[..],
            b"P5\n2 1\n255\n\0\0",
            b"P6\n2 1\n255\n\x01\x02",
            b"P6\n2 1\n65535\n\0\0\0\0\0\0\0\0\0\0\0\0",
            b"P6\n0 1\n255\n",
            b"P6\nx 1\n255\n",
            b"P6\n99999 99999\n255\n",
            b"P6\n2 1",
        ] {
            assert!(parse_ppm(bad).is_err(), "{:?}", String::from_utf8_lossy(bad));
        }
    }

    #[test]
    fn dshow_device_listing_formats() {
        let current = r#"[in#0 @ 000002066a924880] "HP Wide Vision HD Camera" (video)
[in#0 @ 000002066a924880]   Alternative name "@device_pnp_\\?\usb#vid_0408&pid_5481&mi_00#6&15cea75&0&0000#{65e8773d-8f56-11d0-a3b9-00a0c9223196}\global"
[in#0 @ 000002066a924880] "Nothing Phone (2a) (Windows Virtual Camera)" (video)
[in#0 @ 000002066a924880]   Alternative name "@device_pnp_\\?\swd#vcamdevapi#02fa"
[in#0 @ 000002066a924880] "Microphone Array (Intel Smart Sound)" (audio)
[in#0 @ 000002066a924880] "Capture Card" (audio, video)
[in#0 @ 000002066a924880] "Broken" (none)
Error opening input file dummy."#;
        assert_eq!(
            parse_dshow_devices(current),
            ["HP Wide Vision HD Camera", "Nothing Phone (2a) (Windows Virtual Camera)", "Capture Card"]
        );
        let legacy = r#"[dshow @ 0x1] DirectShow video devices (some may be both video and audio devices)
[dshow @ 0x1]  "USB Camera"
[dshow @ 0x1]     Alternative name "@device_pnp_x"
[dshow @ 0x1]  "USB Camera"
[dshow @ 0x1] DirectShow audio devices
[dshow @ 0x1]  "Microphone"
dummy: Immediate exit requested"#;
        assert_eq!(parse_dshow_devices(legacy), ["USB Camera", "USB Camera"]);
        assert!(parse_dshow_devices("Could not enumerate video devices").is_empty());
    }

    #[test]
    fn ffprobe_path_derivation() {
        assert_eq!(ffprobe_path("ffmpeg"), "ffprobe");
        assert_eq!(ffprobe_path("ffmpeg.exe"), "ffprobe.exe");
        assert_eq!(ffprobe_path("FFMPEG.EXE"), "ffprobe.EXE");
        assert_eq!(Path::new(&ffprobe_path("/usr/bin/ffmpeg")), Path::new("/usr/bin/ffprobe"));
        assert_eq!(Path::new(&ffprobe_path("/opt/ff/bin/ffmpeg-7")), Path::new("/opt/ff/bin/ffprobe-7"));
        assert_eq!(Path::new(&ffprobe_path("C:/tools/ffmpeg.exe")), Path::new("C:/tools/ffprobe.exe"));
        assert_eq!(Path::new(&ffprobe_path("/opt/bin/avconv")), Path::new("/opt/bin/ffprobe"));
        assert_eq!(ffprobe_path(""), "ffprobe");
    }

    #[test]
    fn v4l2m2m_mapping() {
        assert_eq!(v4l2m2m_decoder("h264"), Some("h264_v4l2m2m"));
        assert_eq!(v4l2m2m_decoder("hevc"), Some("hevc_v4l2m2m"));
        assert_eq!(v4l2m2m_decoder("mjpeg"), None);
    }

    #[test]
    fn option_errors_are_recognised() {
        assert!(looks_like_option_error("Unrecognized option 'c:v'.\nError splitting the argument list"));
        assert!(looks_like_option_error("No match for section 'stream_side_data'"));
        assert!(!looks_like_option_error("rtsp://x: Connection refused"));
    }

    #[test]
    fn missing_file_is_reported_before_spawning() {
        let c = cfg("definitely/missing/clip.mp4");
        let err = grab_frame(&c, 2000).err().map(|e| e.to_string()).unwrap_or_default();
        assert!(err.contains("not found"), "{err}");
        assert!(probe_size(&c, 2000).is_err());
        assert!(check_local_file(&Source::File("frames/%05d.jpg".into())).is_ok());
    }
}
