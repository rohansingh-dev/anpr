//! Helpers shared by the integration tests.
#![allow(dead_code)]

use std::path::{Path, PathBuf};

use anpr_store::{Store, StoreConfig};

/// A unique temporary directory, removed on drop.
pub struct TempDir(PathBuf);

impl TempDir {
    pub fn new(tag: &str) -> Self {
        let path = std::env::temp_dir().join(format!("anpr-store-it-{tag}-{}", uuid::Uuid::new_v4().simple()));
        std::fs::create_dir_all(&path).expect("create temp dir");
        Self(path)
    }

    pub fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Store configuration inside `dir` (database in a sub-directory that does not exist yet).
pub fn config(dir: &TempDir, retention_days: u32, max_evidence_gb: f64) -> StoreConfig {
    StoreConfig {
        db_path: dir.path().join("db").join("anpr.db"),
        evidence_dir: dir.path().join("evidence"),
        retention_days,
        max_evidence_gb,
        backup_dir: Default::default(),
    }
}

pub fn open(dir: &TempDir, retention_days: u32, max_evidence_gb: f64) -> Store {
    Store::open(config(dir, retention_days, max_evidence_gb)).expect("open store")
}

/// Makes an event of the store in `dir` look as if it had been stored at `created_ms`.
pub fn set_stored(dir: &TempDir, id: &str, created_ms: i64) {
    let conn = rusqlite::Connection::open(config(dir, 0, 0.0).db_path).expect("open database");
    let changed = conn.execute("UPDATE events SET created_ms = ?2 WHERE id = ?1", rusqlite::params![id, created_ms]);
    assert_eq!(changed.expect("update"), 1, "{id}");
}

/// Makes a file look as if it had been written two hours ago.
pub fn two_hours_old(path: &Path) {
    let time = std::time::SystemTime::now() - std::time::Duration::from_secs(2 * 3600);
    std::fs::File::options().write(true).open(path).expect("open file").set_modified(time).expect("set time");
}

pub fn now_ms() -> i64 {
    chrono::Utc::now().timestamp_millis()
}

/// Unix ms of an RFC 3339 time.
pub fn ms(rfc3339: &str) -> i64 {
    chrono::DateTime::parse_from_rfc3339(rfc3339).expect("valid RFC 3339").timestamp_millis()
}
