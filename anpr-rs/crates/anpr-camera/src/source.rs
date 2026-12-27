//! Classification of camera URLs into concrete ffmpeg input sources.

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::error::CameraError;
use crate::mask::{is_scheme_byte, mask_url, percent_decode};

/// Network schemes handed to ffmpeg as-is.
const NETWORK_SCHEMES: &[&str] = &["rtsp", "rtsps", "http", "https", "rtmp", "rtmps", "srt", "udp", "tcp", "rist"];
/// Network schemes that cannot work without a host name.
const HOST_REQUIRED: &[&str] = &["rtsp", "rtsps", "http", "https", "rtmp", "rtmps"];
/// Local capture-device schemes.
const DEVICE_SCHEMES: &[&str] = &["dshow", "v4l2", "avfoundation"];

/// Broad category of a camera source (for dashboards and policy decisions).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SourceKind {
    /// RTSP / RTSPS IP camera or NVR channel.
    Rtsp,
    /// HTTP(S) stream: MJPEG, HLS or progressive video.
    Http,
    /// Other network stream: RTMP(S), SRT, UDP, TCP, RIST.
    Stream,
    /// Local video file.
    File,
    /// Local capture device (webcam, USB/HDMI capture card).
    Webcam,
}

/// A parsed camera source.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Source {
    /// Network stream; `url` has a lower-cased scheme.
    Network { scheme: String, url: String },
    /// Local file (or image-sequence pattern).
    File(PathBuf),
    /// Windows DirectShow device: by friendly name, or the `index`-th video device.
    DirectShow { name: Option<String>, index: u32 },
    /// Linux V4L2 device node, e.g. `/dev/video0`.
    V4l2(String),
    /// macOS AVFoundation device (index or name).
    AvFoundation(String),
    /// Bare webcam index: DirectShow on Windows, V4L2 on Linux, AVFoundation on macOS.
    WebcamIndex(u32),
}

impl Source {
    /// Parses a camera URL. Never touches the network or the file system.
    pub(crate) fn parse(raw: &str) -> Result<Self, CameraError> {
        let url = raw.trim();
        if url.is_empty() {
            return Err(CameraError::InvalidUrl("camera url is empty".into()));
        }
        if url.chars().any(char::is_control) {
            return Err(CameraError::InvalidUrl("camera url contains control characters".into()));
        }
        if url.len() <= 3 && url.bytes().all(|b| b.is_ascii_digit()) {
            return url
                .parse::<u32>()
                .map(Source::WebcamIndex)
                .map_err(|_| CameraError::InvalidUrl(format!("invalid webcam index '{url}'")));
        }
        if let Some(sep) = url.find("://") {
            let scheme = &url[..sep];
            let rest = &url[sep + 3..];
            let well_formed = scheme.len() >= 2
                && scheme.as_bytes().first().is_some_and(u8::is_ascii_alphabetic)
                && scheme.bytes().all(is_scheme_byte);
            if well_formed {
                return Self::from_scheme(&scheme.to_ascii_lowercase(), rest, url);
            }
            // A single letter before "://" is a Windows drive ("C://clips/a.mp4"): a path.
            if scheme.len() != 1 {
                return Err(CameraError::InvalidUrl(format!("malformed url '{}'", mask_url(url))));
            }
        }
        if let Some((scheme, rest)) = url.split_once(':') {
            let lower = scheme.to_ascii_lowercase();
            if lower == "file" {
                return file_source(rest, false);
            }
            if NETWORK_SCHEMES.contains(&lower.as_str()) || DEVICE_SCHEMES.contains(&lower.as_str()) {
                return Err(CameraError::InvalidUrl(format!(
                    "'{lower}:' urls must be written as '{lower}://...'"
                )));
            }
        }
        if url == "-" {
            return Err(CameraError::InvalidUrl("reading video from stdin is not supported".into()));
        }
        Ok(Source::File(PathBuf::from(url)))
    }

    fn from_scheme(scheme: &str, rest: &str, original: &str) -> Result<Self, CameraError> {
        if NETWORK_SCHEMES.contains(&scheme) {
            if HOST_REQUIRED.contains(&scheme) && host_of(rest).is_empty() {
                return Err(CameraError::InvalidUrl(format!(
                    "{scheme} url '{}' has no host",
                    mask_url(original)
                )));
            }
            return Ok(Source::Network {
                scheme: scheme.to_owned(),
                url: format!("{scheme}://{rest}"),
            });
        }
        match scheme {
            "file" => file_source(rest, true),
            "dshow" => Ok(dshow_source(rest)),
            "v4l2" => Ok(v4l2_source(rest)),
            "avfoundation" => {
                let device = percent_decode(rest).trim().trim_end_matches('/').to_owned();
                Ok(Source::AvFoundation(if device.is_empty() { "0".into() } else { device }))
            }
            other => Err(CameraError::InvalidUrl(format!(
                "unsupported url scheme '{other}' (supported: {}, file, {}, a file path or a webcam index)",
                NETWORK_SCHEMES.join(", "),
                DEVICE_SCHEMES.join(", ")
            ))),
        }
    }

    /// Broad category of this source.
    pub(crate) fn kind(&self) -> SourceKind {
        match self {
            Source::Network { scheme, .. } if scheme.starts_with("rtsp") => SourceKind::Rtsp,
            Source::Network { scheme, .. } if scheme.starts_with("http") => SourceKind::Http,
            Source::Network { .. } => SourceKind::Stream,
            Source::File(_) => SourceKind::File,
            Source::DirectShow { .. } | Source::V4l2(_) | Source::AvFoundation(_) | Source::WebcamIndex(_) => {
                SourceKind::Webcam
            }
        }
    }

    /// `true` for RTSP/RTSPS sources (the `-rtsp_transport` option applies).
    pub(crate) fn is_rtsp(&self) -> bool {
        self.kind() == SourceKind::Rtsp
    }
}

/// Host part of a URL remainder (after `scheme://`), without user-info and port.
fn host_of(rest: &str) -> &str {
    let authority_end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    let authority = &rest[..authority_end];
    let host_port = authority.rsplit_once('@').map_or(authority, |(_, host)| host);
    match host_port.strip_prefix('[') {
        Some(v6) => v6.split(']').next().unwrap_or(""),
        None => host_port.split(':').next().unwrap_or(""),
    }
}

fn is_drive_path(path: &str) -> bool {
    let b = path.as_bytes();
    b.len() >= 2 && b[0].is_ascii_alphabetic() && b[1] == b':'
}

/// `file://...` (`has_authority`) or `file:...` URL to a local path.
fn file_source(rest: &str, has_authority: bool) -> Result<Source, CameraError> {
    if !has_authority {
        // ffmpeg-style "file:relative/or/absolute/path": taken literally.
        if rest.is_empty() {
            return Err(CameraError::InvalidUrl("file url has no path".into()));
        }
        return Ok(Source::File(PathBuf::from(rest)));
    }
    if rest.split(['/', '\\']).next().is_some_and(|authority| authority.contains('@')) {
        // "file://user:password@server/share/...": a file cannot be opened with credentials, and
        // echoing the path in errors would leak them.
        return Err(CameraError::InvalidUrl(
            "file urls cannot carry credentials (user@host); mount the share and use its local path".into(),
        ));
    }
    let mut path = percent_decode(rest);
    if let Some(local) = path.strip_prefix("localhost/") {
        path = format!("/{local}");
    }
    if path.starts_with('/') && is_drive_path(&path[1..]) {
        path.remove(0); // "/C:/clips/a.mp4" -> "C:/clips/a.mp4"
    }
    if path.is_empty() || path == "/" {
        return Err(CameraError::InvalidUrl("file url has no path".into()));
    }
    if !path.starts_with('/') && !path.starts_with('\\') && !is_drive_path(&path) {
        // "file://server/share/clip.mp4": a UNC path on Windows, unsupported elsewhere.
        if cfg!(windows) {
            path = format!("//{path}");
        } else {
            return Err(CameraError::InvalidUrl(format!("remote file host in 'file://{path}' is not supported")));
        }
    }
    Ok(Source::File(PathBuf::from(path)))
}

fn is_small_index(s: &str) -> bool {
    !s.is_empty() && s.len() <= 3 && s.bytes().all(|b| b.is_ascii_digit())
}

fn dshow_source(rest: &str) -> Source {
    let decoded = percent_decode(rest);
    let name = decoded.trim().trim_end_matches('/');
    let name = name.strip_prefix("video=").unwrap_or(name).trim();
    if name.is_empty() {
        Source::DirectShow { name: None, index: 0 }
    } else if is_small_index(name) {
        Source::DirectShow {
            name: None,
            index: name.parse().unwrap_or(0),
        }
    } else {
        Source::DirectShow {
            name: Some(name.to_owned()),
            index: 0,
        }
    }
}

fn v4l2_source(rest: &str) -> Source {
    let decoded = percent_decode(rest);
    let device = decoded.trim();
    Source::V4l2(if device.is_empty() || device == "/" {
        "/dev/video0".into()
    } else if is_small_index(device) {
        format!("/dev/video{device}")
    } else if device.starts_with('/') {
        device.to_owned()
    } else {
        format!("/dev/{device}")
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(url: &str) -> Source {
        match Source::parse(url) {
            Ok(source) => source,
            Err(e) => panic!("{url}: {e}"),
        }
    }

    fn parse_err(url: &str) -> String {
        match Source::parse(url) {
            Ok(source) => panic!("{url} should be rejected, got {source:?}"),
            Err(e) => e.to_string(),
        }
    }

    #[test]
    fn network_urls() {
        assert_eq!(
            parse("rtsp://u:p@10.0.0.2:554/Streaming/Channels/101"),
            Source::Network {
                scheme: "rtsp".into(),
                url: "rtsp://u:p@10.0.0.2:554/Streaming/Channels/101".into()
            }
        );
        // scheme is lower-cased (ffmpeg protocol names are case-sensitive)
        assert_eq!(
            parse("  RTSP://cam/live  "),
            Source::Network { scheme: "rtsp".into(), url: "rtsp://cam/live".into() }
        );
        assert_eq!(parse("rtsps://cam/x").kind(), SourceKind::Rtsp);
        assert_eq!(parse("http://cam/mjpg/video.mjpg").kind(), SourceKind::Http);
        assert_eq!(parse("https://cdn/live.m3u8").kind(), SourceKind::Http);
        assert_eq!(parse("srt://10.0.0.3:9000").kind(), SourceKind::Stream);
        assert_eq!(parse("udp://@239.0.0.1:1234").kind(), SourceKind::Stream);
        assert_eq!(parse("tcp://127.0.0.1:8888").kind(), SourceKind::Stream);
        assert_eq!(parse("rtsp://[fe80::1]:554/x").kind(), SourceKind::Rtsp);
        assert!(parse("rtsp://cam/x").is_rtsp());
        assert!(!parse("http://cam/x").is_rtsp());
    }

    #[test]
    fn rejects_bad_urls_without_leaking_passwords() {
        assert!(parse_err("").contains("empty"));
        assert!(parse_err("   ").contains("empty"));
        assert!(parse_err("rtsp://").contains("no host"));
        assert!(parse_err("rtsp://user:pw@/x").contains("no host"));
        let unsupported = parse_err("gopher://u:topsecret@host/x");
        assert!(unsupported.contains("unsupported url scheme 'gopher'"), "{unsupported}");
        assert!(!unsupported.contains("topsecret"));
        assert!(parse_err("rtsp:/cam/x").contains("rtsp://"));
        assert!(parse_err("-").contains("stdin"));
        assert!(parse_err("rtsp://cam/x\nInjected").contains("control"));
        let malformed = parse_err("9x://u:hidden@h/");
        assert!(!malformed.contains("hidden"), "{malformed}");
    }

    #[test]
    fn local_files() {
        assert_eq!(parse(r"C:\clips\gate.mp4"), Source::File(PathBuf::from(r"C:\clips\gate.mp4")));
        assert_eq!(parse("/home/pi/gate.mp4"), Source::File(PathBuf::from("/home/pi/gate.mp4")));
        assert_eq!(parse("clips/gate.mp4"), Source::File(PathBuf::from("clips/gate.mp4")));
        assert_eq!(parse("C://clips/gate.mp4"), Source::File(PathBuf::from("C://clips/gate.mp4")));
        assert_eq!(parse("file:///C:/My%20Clips/a.mp4"), Source::File(PathBuf::from("C:/My Clips/a.mp4")));
        assert_eq!(parse("file:///home/pi/a.mp4"), Source::File(PathBuf::from("/home/pi/a.mp4")));
        assert_eq!(parse("file://localhost/srv/a.mp4"), Source::File(PathBuf::from("/srv/a.mp4")));
        assert_eq!(parse("file://C:/a.mp4"), Source::File(PathBuf::from("C:/a.mp4")));
        assert_eq!(parse("file:relative/a.mp4"), Source::File(PathBuf::from("relative/a.mp4")));
        assert_eq!(parse("./0"), Source::File(PathBuf::from("./0")));
        assert_eq!(parse("clips/a:b.mp4").kind(), SourceKind::File);
        assert!(parse_err("file://").contains("no path"));
        if cfg!(windows) {
            assert_eq!(parse("file://nas/share/a.mp4"), Source::File(PathBuf::from("//nas/share/a.mp4")));
        } else {
            assert!(parse_err("file://nas/share/a.mp4").contains("not supported"));
        }
        // Credentials cannot be used for a file and must not be echoed in errors.
        for url in ["file://admin:Secret99@nas/share/a.mp4", "file://admin:Sec#ret99@nas/share/a.mp4"] {
            let err = parse_err(url);
            assert!(err.contains("credentials") && !err.contains("Secret99") && !err.contains("ret99"), "{err}");
        }
        assert_eq!(parse("file:///srv/clips/gate@2x.mp4"), Source::File(PathBuf::from("/srv/clips/gate@2x.mp4")));
    }

    #[test]
    fn webcams_and_devices() {
        assert_eq!(parse("0"), Source::WebcamIndex(0));
        assert_eq!(parse("12"), Source::WebcamIndex(12));
        assert_eq!(parse("0").kind(), SourceKind::Webcam);
        assert_eq!(parse("1234").kind(), SourceKind::File, "long numbers are file names");
        assert_eq!(parse("dshow://"), Source::DirectShow { name: None, index: 0 });
        assert_eq!(parse("dshow://1"), Source::DirectShow { name: None, index: 1 });
        assert_eq!(
            parse("dshow://HP%20Wide%20Vision%20HD%20Camera"),
            Source::DirectShow { name: Some("HP Wide Vision HD Camera".into()), index: 0 }
        );
        assert_eq!(
            parse("dshow://video=USB Cam/"),
            Source::DirectShow { name: Some("USB Cam".into()), index: 0 }
        );
        assert_eq!(parse("v4l2:///dev/video2"), Source::V4l2("/dev/video2".into()));
        assert_eq!(parse("v4l2://"), Source::V4l2("/dev/video0".into()));
        assert_eq!(parse("v4l2://3"), Source::V4l2("/dev/video3".into()));
        assert_eq!(parse("v4l2://video1"), Source::V4l2("/dev/video1".into()));
        assert_eq!(parse("avfoundation://1"), Source::AvFoundation("1".into()));
        assert_eq!(parse("avfoundation://"), Source::AvFoundation("0".into()));
    }

    #[test]
    fn host_extraction() {
        assert_eq!(host_of("u:p@host:554/x"), "host");
        assert_eq!(host_of("u:p@ss@host/x"), "host");
        assert_eq!(host_of("[::1]:554/x"), "::1");
        assert_eq!(host_of("/x"), "");
        assert_eq!(host_of(""), "");
    }
}
