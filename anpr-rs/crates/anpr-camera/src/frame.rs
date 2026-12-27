//! Decoded video frames.

use std::fmt;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

/// One decoded frame, tightly packed **RGB24** (`width * height * 3` bytes, row-major).
///
/// Frames are cheap to clone: the camera id and the pixel buffer are reference counted, so a
/// frame can be fanned out to the detector queue, the latest-frame slot and an MJPEG preview
/// without copying pixels.
#[derive(Clone)]
pub struct VideoFrame {
    /// Id of the camera that produced the frame ([`CameraConfig::id`](crate::CameraConfig::id)).
    pub camera_id: Arc<str>,
    /// Per-camera sequence number: 1 for the first delivered frame, +1 per frame, continuing
    /// across reconnects. One-shot snapshots ([`grab_frame`](crate::grab_frame)) use 0.
    pub seq: u64,
    /// Arrival time, Unix epoch milliseconds, made monotonic per camera:
    /// * strictly increasing while frames arrive at most about once per millisecond (a frame in
    ///   the same millisecond as its predecessor gets the next millisecond, running at most
    ///   250 ms ahead of the wall clock during bursts);
    /// * at higher sustained rates (non-real-time file decoding) consecutive frames may share
    ///   a timestamp instead of drifting away from the wall clock;
    /// * backward wall-clock steps of up to 2 s are held until the clock catches up; larger
    ///   corrections are followed.
    ///
    /// One-shot snapshots ([`grab_frame`](crate::grab_frame)) carry the plain wall-clock time.
    pub ts_ms: i64,
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// RGB24 pixel data.
    pub data: Arc<Vec<u8>>,
}

impl fmt::Debug for VideoFrame {
    /// Summarises the frame; never dumps the (multi-megabyte) pixel buffer.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VideoFrame")
            .field("camera_id", &self.camera_id)
            .field("seq", &self.seq)
            .field("ts_ms", &self.ts_ms)
            .field("width", &self.width)
            .field("height", &self.height)
            .field("data_len", &self.data.len())
            .finish()
    }
}

impl VideoFrame {
    /// Byte length of an RGB24 frame of `width x height`, or `None` on overflow.
    pub fn expected_len(width: u32, height: u32) -> Option<usize> {
        usize::try_from(width)
            .ok()?
            .checked_mul(usize::try_from(height).ok()?)?
            .checked_mul(3)
    }

    /// `true` when both dimensions are non-zero and `data` holds exactly `width*height*3` bytes.
    pub fn is_valid(&self) -> bool {
        self.width > 0 && self.height > 0 && Self::expected_len(self.width, self.height) == Some(self.data.len())
    }

    /// RGB value of pixel `(x, y)`, or `None` when out of bounds or the frame is malformed
    /// (see [`is_valid`](Self::is_valid)). Never panics, whatever the field values.
    pub fn pixel(&self, x: u32, y: u32) -> Option<[u8; 3]> {
        if x >= self.width || y >= self.height || !self.is_valid() {
            return None;
        }
        let (x, y, width) = (usize::try_from(x).ok()?, usize::try_from(y).ok()?, usize::try_from(self.width).ok()?);
        let index = y.checked_mul(width)?.checked_add(x)?.checked_mul(3)?;
        let px = self.data.get(index..index.checked_add(3)?)?;
        Some([px[0], px[1], px[2]])
    }
}

/// Current wall-clock time in Unix epoch milliseconds (0 if the clock is before 1970).
pub(crate) fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| i64::try_from(d.as_millis()).unwrap_or(i64::MAX))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(width: u32, height: u32, len: usize) -> VideoFrame {
        VideoFrame {
            camera_id: Arc::from("cam"),
            seq: 1,
            ts_ms: 0,
            width,
            height,
            data: Arc::new((0..len).map(|i| (i % 251) as u8).collect()),
        }
    }

    #[test]
    fn validity_and_lengths() {
        assert_eq!(VideoFrame::expected_len(320, 240), Some(230_400));
        assert_eq!(VideoFrame::expected_len(0, 10), Some(0));
        assert!(frame(4, 2, 24).is_valid());
        assert!(!frame(4, 2, 23).is_valid());
        assert!(!frame(0, 2, 0).is_valid());
    }

    #[test]
    fn pixel_access_is_bounds_checked() {
        let f = frame(4, 2, 24);
        assert_eq!(f.pixel(0, 0), Some([0, 1, 2]));
        assert_eq!(f.pixel(3, 1), Some([21, 22, 23]));
        assert_eq!(f.pixel(4, 0), None);
        assert_eq!(f.pixel(0, 2), None);
        assert_eq!(frame(4, 2, 10).pixel(3, 1), None);
        assert_eq!(frame(4, 2, 25).pixel(0, 0), None, "malformed: trailing bytes");
    }

    #[test]
    fn pixel_never_overflows_on_hostile_dimensions() {
        // Public fields allow absurd values; the index arithmetic must not overflow or panic.
        let huge = VideoFrame { width: u32::MAX, height: u32::MAX, ..frame(1, 1, 3) };
        assert_eq!(huge.pixel(u32::MAX - 1, u32::MAX - 1), None);
        assert_eq!(huge.pixel(0, 0), None);
        let wide = VideoFrame { width: u32::MAX, height: 1, ..frame(1, 1, 3) };
        assert_eq!(wide.pixel(u32::MAX - 1, 0), None);
    }

    #[test]
    fn debug_does_not_dump_pixels() {
        let text = format!("{:?}", frame(64, 64, 64 * 64 * 3));
        assert!(text.contains("data_len: 12288"), "{text}");
        assert!(text.len() < 200, "{text}");
    }

    #[test]
    fn clock_is_sane() {
        assert!(now_ms() > 1_600_000_000_000);
    }
}
