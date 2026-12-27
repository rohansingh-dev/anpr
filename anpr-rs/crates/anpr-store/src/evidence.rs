//! Evidence JPEG files: directory layout, atomic writes and safe path resolution.
//!
//! Layout: `<evidence_dir>/<camera>/<YYYYMMDD>/<HHMMSSmmm>_<event id>_<kind>.jpg`, with
//! the date and time of the event in UTC. Every path component is restricted to
//! `[A-Za-z0-9_.-]` so a stored relative path can be validated strictly before it is
//! resolved against the evidence root.

use std::fs::{self, File};
use std::io::{self, Write};
use std::path::{Path, PathBuf};

use anyhow::Context;
use chrono::{DateTime, NaiveDate, Utc};

use crate::error::StoreError;
use crate::model::EventRecord;
use crate::store::Store;

/// Longest relative evidence path accepted by [`validate_relative`].
const MAX_REL_LEN: usize = 1024;
/// Most components a relative evidence path may have.
const MAX_COMPONENTS: usize = 8;
/// Longest single path component.
const MAX_COMPONENT_LEN: usize = 128;
/// Longest camera folder name.
const MAX_CAMERA_DIR_LEN: usize = 64;
/// Longest event-id part of a file name.
const MAX_ID_LEN: usize = 80;
/// Longest kind part of a file name.
const MAX_KIND_LEN: usize = 32;
/// Suffix of in-progress writes (`.<name>.<uuid>.tmp`).
pub(crate) const TEMP_SUFFIX: &str = ".tmp";
/// Latest timestamp accepted anywhere in the store: 9999-12-31T23:59:59.999Z.
pub(crate) const MAX_TS_MS: i64 = 253_402_300_799_999;

impl Store {
    /// Writes an evidence JPEG to
    /// `<evidence_dir>/<camera>/<YYYYMMDD>/<HHMMSSmmm>_<id>_<kind>.jpg` (UTC) and returns
    /// the path relative to the evidence root, with `/` separators.
    ///
    /// The write is atomic: the bytes go to a hidden temporary file in the same
    /// directory, are flushed to disk, and the file is then renamed into place, so readers
    /// never see a partial image and a crash leaves no truncated file. Writing the same
    /// name again replaces the file.
    ///
    /// Path parts are sanitised: the camera id keeps `[A-Za-z0-9_.-]` (other characters
    /// become `_`, leading and trailing dots are dropped, Windows device names are
    /// prefixed with `_`); the event id and the kind keep `[A-Za-z0-9_-]` (other
    /// characters are dropped). Fails for an empty image or a timestamp outside year
    /// 1970..=9999.
    pub fn save_evidence(
        &self,
        camera_id: &str,
        ts_ms: i64,
        event_id: &str,
        kind: &str,
        jpeg: &[u8],
    ) -> anyhow::Result<String> {
        if jpeg.is_empty() {
            return Err(StoreError::invalid("evidence image is empty").into());
        }
        let dt = utc_datetime(ts_ms).ok_or_else(|| {
            StoreError::invalid(format!("evidence timestamp {ts_ms} ms is out of range"))
        })?;
        let camera = camera_dir_name(camera_id);
        let day = dt.format("%Y%m%d").to_string();
        let name = format!(
            "{}{:03}_{}_{}.jpg",
            dt.format("%H%M%S"),
            dt.timestamp_subsec_millis().min(999),
            file_token(event_id, MAX_ID_LEN, "event"),
            file_token(kind, MAX_KIND_LEN, "image"),
        );
        let dir = self.evidence_root.join(&camera).join(&day);
        atomic_write(&dir, &name, jpeg)
            .with_context(|| format!("writing evidence file {}", dir.join(&name).display()))?;
        Ok(format!("{camera}/{day}/{name}"))
    }

    /// Resolves a relative evidence path (as stored in events) to an existing file inside
    /// the evidence root.
    ///
    /// Returns `None` unless every component is a plain name (`[A-Za-z0-9_.-]`, not
    /// starting or ending with `.`, no Windows device names) separated by `/` or `\`, the
    /// target is a regular file (not a symlink or directory), and its canonical path lies
    /// inside the canonical evidence root. Absolute paths, drive letters, UNC paths,
    /// `..`, `.`, empty components and hidden/temporary files are all rejected.
    pub fn evidence_path(&self, rel: &str) -> Option<PathBuf> {
        let parts = validate_relative(rel)?;
        let mut path = self.evidence_root.clone();
        path.extend(parts);
        let meta = fs::symlink_metadata(&path).ok()?;
        if !meta.is_file() {
            return None;
        }
        let canonical = fs::canonicalize(&path).ok()?;
        canonical.starts_with(&self.evidence_root).then_some(canonical)
    }

    /// Deletes the pictures of an event that could not be stored: nothing would lead to them
    /// any more.
    pub fn discard_pictures(&self, ev: &EventRecord) {
        for rel in [&ev.full_image, &ev.annotated_image, &ev.plate_image, &ev.vehicle_image].into_iter().flatten() {
            if let Some(path) = self.evidence_path(rel)
                && let Err(e) = fs::remove_file(&path)
            {
                tracing::warn!(path = %path.display(), error = %e, "could not delete the picture of an event that was not stored");
            }
        }
    }
}

/// `ts_ms` as a UTC date-time when it lies in 1970-01-01 ..= 9999-12-31.
pub(crate) fn utc_datetime(ts_ms: i64) -> Option<DateTime<Utc>> {
    if !(0..=MAX_TS_MS).contains(&ts_ms) {
        return None;
    }
    DateTime::<Utc>::from_timestamp_millis(ts_ms)
}

/// Splits a relative evidence path into its components when every one is safe
/// (see [`Store::evidence_path`]); `None` otherwise.
pub(crate) fn validate_relative(rel: &str) -> Option<Vec<&str>> {
    if rel.is_empty() || rel.len() > MAX_REL_LEN {
        return None;
    }
    let parts: Vec<&str> = rel.split(['/', '\\']).collect();
    if parts.len() > MAX_COMPONENTS {
        return None;
    }
    parts.iter().all(|p| is_safe_component(p)).then_some(parts)
}

/// A plain file or directory name that cannot escape, hide, or address a device.
fn is_safe_component(c: &str) -> bool {
    !c.is_empty()
        && c.len() <= MAX_COMPONENT_LEN
        && c.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
        && !c.starts_with('.')
        && !c.ends_with('.')
        && !is_windows_device_name(c)
}

/// `CON`, `PRN`, `AUX`, `NUL`, `COM0-9`, `LPT0-9` (with or without an extension), which
/// Windows maps to devices in any directory.
fn is_windows_device_name(c: &str) -> bool {
    let stem = c.split('.').next().unwrap_or(c).to_ascii_uppercase();
    match stem.len() {
        3 => matches!(stem.as_str(), "CON" | "PRN" | "AUX" | "NUL"),
        4 => {
            (stem.starts_with("COM") || stem.starts_with("LPT"))
                && stem.as_bytes().get(3).is_some_and(u8::is_ascii_digit)
        }
        _ => false,
    }
}

/// Folder name for a camera id (see [`Store::save_evidence`]).
pub(crate) fn camera_dir_name(camera_id: &str) -> String {
    let mapped: String = camera_id
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.') { c } else { '_' })
        .take(MAX_CAMERA_DIR_LEN)
        .collect();
    let trimmed = mapped.trim_matches('.');
    let mut name = if trimmed.is_empty() { "_".to_owned() } else { trimmed.to_owned() };
    if is_windows_device_name(&name) {
        name.insert(0, '_');
    }
    name
}

/// Keeps `[A-Za-z0-9_-]`, at most `max_len` characters; `fallback` when nothing is left.
fn file_token(raw: &str, max_len: usize, fallback: &str) -> String {
    let token: String = raw
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-'))
        .take(max_len)
        .collect();
    if token.is_empty() { fallback.to_owned() } else { token }
}

/// Date of a `YYYYMMDD` day folder.
pub(crate) fn parse_day(name: &str) -> Option<NaiveDate> {
    if name.len() != 8 || !name.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    NaiveDate::parse_from_str(name, "%Y%m%d").ok()
}

/// First millisecond after the end of `day` (UTC).
pub(crate) fn day_end_ms(day: NaiveDate) -> Option<i64> {
    Some(day.succ_opt()?.and_hms_opt(0, 0, 0)?.and_utc().timestamp_millis())
}

/// Event timestamp encoded in an evidence file name (`HHMMSSmmm_...`) inside `day`.
pub(crate) fn evidence_file_ts(day: NaiveDate, file_name: &str) -> Option<i64> {
    let head = file_name.get(..9)?;
    if !head.bytes().all(|b| b.is_ascii_digit()) || file_name.as_bytes().get(9) != Some(&b'_') {
        return None;
    }
    let num = |from: usize, to: usize| head.get(from..to).and_then(|s| s.parse::<u32>().ok());
    let t = day.and_hms_milli_opt(num(0, 2)?, num(2, 4)?, num(4, 6)?, num(6, 9)?)?;
    Some(t.and_utc().timestamp_millis())
}

/// `true` for an in-progress write (`.<name>.<uuid>.tmp`).
pub(crate) fn is_temp_name(name: &str) -> bool {
    name.starts_with('.') && name.ends_with(TEMP_SUFFIX)
}

/// Writes `data` to `dir/name` through a temporary file and a rename.
fn atomic_write(dir: &Path, name: &str, data: &[u8]) -> io::Result<()> {
    let tmp = dir.join(format!(".{name}.{}{TEMP_SUFFIX}", uuid::Uuid::new_v4().simple()));
    let mut tries = 0;
    let mut file = loop {
        // Retention may remove an emptied day folder between these two calls.
        match fs::create_dir_all(dir).and_then(|()| File::create_new(&tmp)) {
            Ok(f) => break f,
            Err(e) if e.kind() == io::ErrorKind::NotFound && tries < 3 => tries += 1,
            Err(e) => return Err(e),
        }
    };
    let written = file.write_all(data).and_then(|()| file.sync_all());
    drop(file);
    if let Err(e) = written {
        let _ = fs::remove_file(&tmp);
        return Err(e);
    }
    if let Err(e) = fs::rename(&tmp, dir.join(name)) {
        let _ = fs::remove_file(&tmp);
        return Err(e);
    }
    sync_dir(dir);
    Ok(())
}

/// Makes the rename durable (POSIX needs the directory flushed; Windows does not).
#[cfg(unix)]
fn sync_dir(dir: &Path) {
    if let Ok(d) = File::open(dir) {
        let _ = d.sync_all();
    }
}

#[cfg(not(unix))]
fn sync_dir(_dir: &Path) {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn relative_paths_are_validated_strictly() {
        assert_eq!(
            validate_relative("gate1/20261222/101530123_evt_ab_full.jpg"),
            Some(vec!["gate1", "20261222", "101530123_evt_ab_full.jpg"])
        );
        assert!(validate_relative("gate1\\20261222\\x.jpg").is_some());
        for bad in [
            "",
            "..",
            "../anpr.db",
            "gate1/../../anpr.db",
            "..\\anpr.db",
            "/etc/passwd",
            "\\\\server\\share\\x.jpg",
            "C:\\Windows\\win.ini",
            "C:/Windows/win.ini",
            "gate1/./x.jpg",
            "gate1//x.jpg",
            "gate1/x.jpg/",
            ".hidden",
            "gate1/.x.jpg.1234.tmp",
            "trailing./x.jpg",
            "NUL",
            "gate1/nul.jpg",
            "gate1/COM1",
            "gate1/LPT9.txt",
            "a b.jpg",
            "a\0b",
            "%2e%2e/x.jpg",
            "x.jpg:stream",
            "a/b/c/d/e/f/g/h/i",
        ] {
            assert!(validate_relative(bad).is_none(), "{bad:?} must be rejected");
        }
        assert!(validate_relative(&"a".repeat(129)).is_none());
        assert!(validate_relative("COMA/x.jpg").is_some(), "only COM + digit is a device");
    }

    #[test]
    fn camera_folder_names_are_safe() {
        assert_eq!(camera_dir_name("gate1"), "gate1");
        assert_eq!(camera_dir_name("gate.1-a_b"), "gate.1-a_b");
        assert_eq!(camera_dir_name("../../etc"), "_.._etc");
        assert_eq!(camera_dir_name(".."), "_");
        assert_eq!(camera_dir_name(""), "_");
        assert_eq!(camera_dir_name("con"), "_con");
        assert_eq!(camera_dir_name("Gate #1 (north)"), "Gate__1__north_");
        assert_eq!(camera_dir_name(&"x".repeat(200)).len(), MAX_CAMERA_DIR_LEN);
        for id in ["gate1", "../../etc", "..", "", "con", "a/b\\c", "ünï", "x."] {
            let name = camera_dir_name(id);
            assert!(is_safe_component(&name), "{id:?} -> {name:?} must be a safe component");
        }
    }

    #[test]
    fn file_tokens_drop_unsafe_characters() {
        assert_eq!(file_token("evt_0123abc", MAX_ID_LEN, "event"), "evt_0123abc");
        assert_eq!(file_token("../x", MAX_ID_LEN, "event"), "x");
        assert_eq!(file_token("plate_crop", MAX_KIND_LEN, "image"), "plate_crop");
        assert_eq!(file_token("full/../../y", MAX_KIND_LEN, "image"), "fully");
        assert_eq!(file_token("///", MAX_KIND_LEN, "image"), "image");
        assert_eq!(file_token(&"k".repeat(100), MAX_KIND_LEN, "image").len(), MAX_KIND_LEN);
    }

    #[test]
    fn day_folders_and_file_times_parse() {
        let day = parse_day("20261222").expect("valid day");
        assert_eq!(day, NaiveDate::from_ymd_opt(2026, 12, 22).expect("date"));
        assert!(parse_day("2026122").is_none());
        assert!(parse_day("20261322").is_none());
        assert!(parse_day("2026-12-2").is_none());
        let ts = evidence_file_ts(day, "101530123_evt_x_full.jpg").expect("time");
        let expected = DateTime::parse_from_rfc3339("2026-12-22T10:15:30.123Z")
            .expect("rfc3339")
            .timestamp_millis();
        assert_eq!(ts, expected);
        assert!(evidence_file_ts(day, "1015301_evt.jpg").is_none());
        assert!(evidence_file_ts(day, "256130123_evt.jpg").is_none());
        assert!(evidence_file_ts(day, ".101530123_evt.jpg.tmp").is_none());
        // 10:15:30.123 is 36_930_123 ms after midnight; the day ends 24 h after midnight.
        assert_eq!(day_end_ms(day), Some(expected - 36_930_123 + 86_400_000));
    }

    #[test]
    fn timestamps_outside_supported_range_are_rejected() {
        assert!(utc_datetime(-1).is_none());
        assert!(utc_datetime(MAX_TS_MS + 1).is_none());
        assert!(utc_datetime(0).is_some());
        assert!(utc_datetime(MAX_TS_MS).is_some());
    }

    #[test]
    fn temp_names_are_recognised() {
        assert!(is_temp_name(".101530123_evt_x_full.jpg.0123abcd.tmp"));
        assert!(!is_temp_name("101530123_evt_x_full.jpg"));
    }
}
