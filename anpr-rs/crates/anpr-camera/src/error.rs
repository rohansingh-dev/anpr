//! Error type shared by every camera operation.

use std::io;

/// Errors produced by camera ingestion, probing and snapshots.
///
/// The SPEC-level functions of this crate return [`anyhow::Result`]; use
/// `err.downcast_ref::<CameraError>()` to map a failure to an API status code, for example
/// [`CameraError::InvalidConfig`] / [`CameraError::InvalidUrl`] → 422,
/// [`CameraError::FileNotFound`] / [`CameraError::Device`] → 404,
/// [`CameraError::Timeout`] → 504, everything else → 502/500.
///
/// Messages never contain camera passwords: every text that may carry the camera URL
/// (ffmpeg/ffprobe output included) is passed through [`mask_url`](crate::mask_url) first.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum CameraError {
    /// A configuration value is out of range or malformed.
    #[error("invalid camera configuration: {0}")]
    InvalidConfig(String),
    /// The camera URL is malformed or uses an unsupported scheme.
    #[error("invalid camera url: {0}")]
    InvalidUrl(String),
    /// The configured local video file does not exist or is not a regular file.
    #[error("video file not found: {0}")]
    FileNotFound(String),
    /// A capture device could not be found or enumerated.
    #[error("capture device error: {0}")]
    Device(String),
    /// A helper process (`ffmpeg` / `ffprobe`) could not be started.
    #[error("could not start '{program}': {source}")]
    Spawn {
        /// Program that failed to start.
        program: String,
        /// Underlying operating-system error (`NotFound` when the executable is missing).
        source: io::Error,
    },
    /// The operation did not complete before its deadline.
    #[error("{0}")]
    Timeout(String),
    /// `ffmpeg` / `ffprobe` ran but reported a failure.
    #[error("{0}")]
    Ffmpeg(String),
    /// The operation was abandoned because the camera worker is stopping.
    #[error("operation cancelled because the camera is stopping")]
    Cancelled,
    /// Other I/O failure (pipes, threads).
    #[error("i/o error: {0}")]
    Io(#[from] io::Error),
}
