//! The [`Store`] handle: opening and shared state.

use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use anyhow::Context;
use parking_lot::{Mutex, RwLock};
use rusqlite::Connection;
use serde_json::Value;

use crate::error::StoreError;
use crate::model::{StoreConfig, WatchEntry};
use crate::{maintenance, schema};

/// Read connections opened next to the writing connection (WAL databases only).
const READERS: usize = 4;

/// Limits applied by [`Store::run_retention`].
#[derive(Debug, Clone, Copy)]
pub(crate) struct Retention {
    /// Days events are kept; `0` = forever.
    pub days: u32,
    /// Size limit of the pictures in decimal gigabytes; `0` = none.
    pub max_evidence_gb: f64,
}

/// SQLite-backed store for events, the watch list, cameras and the webhook outbox, plus
/// the evidence files on disk.
///
/// Every method is blocking and the type is `Send + Sync`: share it in an `Arc` and, from
/// async code, call it through `tokio::task::spawn_blocking`.
///
/// The database runs in WAL mode with one writing connection and a small pool of
/// read-only connections. Writes (event ingestion, watch list and camera changes, the
/// webhook outbox, retention) are serialised on the writing connection and keep each
/// lock hold short; queries ([`get_event`](Self::get_event),
/// [`query_events`](Self::query_events), [`stats`](Self::stats),
/// [`watch_list`](Self::watch_list), [`camera_list`](Self::camera_list)) run on the
/// read connections. In WAL mode readers and the writer never wait for each other, so
/// a slow dashboard query cannot hold up a camera thread storing an event. A database
/// that cannot use WAL (e.g. on some network file systems) gets no read connections
/// and serves queries on the writing connection.
pub struct Store {
    /// The writing connection (also serves reads when there are no read connections).
    pub(crate) conn: Mutex<Connection>,
    /// Read-only connections for queries; empty unless the database is in WAL mode.
    pub(crate) readers: Vec<Mutex<Connection>>,
    /// Where [`Store::read`] starts waiting when every read connection is busy.
    next_reader: AtomicUsize,
    /// Configuration as given to [`Store::open`].
    pub(crate) cfg: StoreConfig,
    /// Canonical absolute evidence directory.
    pub(crate) evidence_root: PathBuf,
    /// Watch list cache for [`Store::watch_check`]; `None` = reload on next use. Filled
    /// and invalidated only while `conn` is locked, so it can never go stale.
    pub(crate) watch_cache: RwLock<Option<Arc<Vec<WatchEntry>>>>,
    /// Held while [`Store::run_retention`] runs so runs never overlap.
    pub(crate) retention_lock: Mutex<()>,
    /// Limits in force: the configured ones until [`Store::set_retention`] changes them.
    pub(crate) retention: RwLock<Retention>,
    /// Report of the last clean-up since the start.
    pub(crate) last_cleanup: Mutex<Option<Value>>,
    /// Folder of the backups (created with the first one).
    pub(crate) backup_dir: PathBuf,
    /// Held while backups are written, deleted or marked for a restore.
    pub(crate) backup_lock: Mutex<()>,
    /// What the restore at this start did.
    pub(crate) last_restore: Option<Value>,
    /// Highest event number written beside the database.
    pub(crate) noted_number: Mutex<i64>,
}

impl Store {
    /// Opens the store: creates the database directory and the evidence directory when
    /// missing, opens the database in WAL mode and applies pending schema migrations.
    ///
    /// A backup marked with [`restore_schedule`](Self::restore_schedule) is put in place
    /// first; when that fails the current database is used and
    /// [`database_info`](Self::database_info) says why (`last_restore`).
    ///
    /// Fails with [`StoreError::SchemaTooNew`] (inside the `anyhow::Error`) when the
    /// database was written by a newer build, and with [`StoreError::InvalidInput`] for
    /// an unusable configuration.
    pub fn open(cfg: StoreConfig) -> anyhow::Result<Self> {
        if cfg.db_path.as_os_str().is_empty() {
            return Err(StoreError::invalid("storage db_path is empty").into());
        }
        if cfg.evidence_dir.as_os_str().is_empty() {
            return Err(StoreError::invalid("storage evidence_dir is empty").into());
        }
        if !cfg.max_evidence_gb.is_finite() || cfg.max_evidence_gb < 0.0 {
            return Err(StoreError::invalid("max_evidence_gb must be a finite number >= 0").into());
        }
        if let Some(parent) = cfg.db_path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("creating database directory {}", parent.display()))?;
        }
        std::fs::create_dir_all(&cfg.evidence_dir).with_context(|| {
            format!("creating evidence directory {}", cfg.evidence_dir.display())
        })?;
        let evidence_root = std::fs::canonicalize(&cfg.evidence_dir).with_context(|| {
            format!("resolving evidence directory {}", cfg.evidence_dir.display())
        })?;
        let backup_dir = maintenance::backup_dir(&cfg);
        let last_restore = maintenance::restore_marked(&cfg.db_path, &backup_dir);
        let (conn, wal) = schema::open(&cfg.db_path)?;
        let noted_number = maintenance::continue_numbers(&conn, &cfg.db_path)?;
        let readers = if wal { open_readers(&cfg.db_path) } else { Vec::new() };
        tracing::info!(
            db = %cfg.db_path.display(),
            evidence = %evidence_root.display(),
            schema_version = schema::SCHEMA_VERSION,
            read_connections = readers.len(),
            retention_days = cfg.retention_days,
            max_evidence_gb = cfg.max_evidence_gb,
            "store opened"
        );
        let retention = Retention { days: cfg.retention_days, max_evidence_gb: cfg.max_evidence_gb };
        Ok(Self {
            conn: Mutex::new(conn),
            readers,
            next_reader: AtomicUsize::new(0),
            cfg,
            evidence_root,
            watch_cache: RwLock::new(None),
            retention_lock: Mutex::new(()),
            retention: RwLock::new(retention),
            last_cleanup: Mutex::new(None),
            backup_dir,
            backup_lock: Mutex::new(()),
            last_restore,
            noted_number: Mutex::new(noted_number),
        })
    }

    /// Runs a query on a read connection: the first idle one, else waits for one in
    /// turn. Without read connections (no WAL) it uses the writing connection.
    pub(crate) fn read<T>(&self, f: impl FnOnce(&Connection) -> anyhow::Result<T>) -> anyhow::Result<T> {
        if self.readers.is_empty() {
            return f(&self.conn.lock());
        }
        for reader in &self.readers {
            if let Some(conn) = reader.try_lock() {
                return f(&conn);
            }
        }
        let i = self.next_reader.fetch_add(1, Ordering::Relaxed) % self.readers.len();
        match self.readers.get(i) {
            Some(reader) => f(&reader.lock()),
            None => f(&self.conn.lock()),
        }
    }

    /// The configuration this store was opened with (later
    /// [`set_retention`](Self::set_retention) calls do not change it).
    pub fn config(&self) -> &StoreConfig {
        &self.cfg
    }

    /// Canonical absolute path of the evidence directory.
    pub fn evidence_root(&self) -> &Path {
        &self.evidence_root
    }

    /// Schema version of the open database (`PRAGMA user_version`).
    pub fn schema_version(&self) -> anyhow::Result<i64> {
        schema::user_version(&self.conn.lock())
    }
}

/// Opens the read connections; any that fail are logged and skipped (queries then share
/// the remaining ones, or the writing connection when none opened).
fn open_readers(db_path: &Path) -> Vec<Mutex<Connection>> {
    let mut readers = Vec::with_capacity(READERS);
    for _ in 0..READERS {
        match schema::open_reader(db_path) {
            Ok(conn) => readers.push(Mutex::new(conn)),
            Err(e) => {
                tracing::warn!(error = %format!("{e:#}"), "could not open a database read connection; queries will share fewer connections");
                break;
            }
        }
    }
    readers
}

impl fmt::Debug for Store {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Store")
            .field("db_path", &self.cfg.db_path)
            .field("evidence_root", &self.evidence_root)
            .field("read_connections", &self.readers.len())
            .field("retention_days", &self.cfg.retention_days)
            .field("max_evidence_gb", &self.cfg.max_evidence_gb)
            .finish_non_exhaustive()
    }
}

/// Current wall-clock time, Unix epoch milliseconds.
pub(crate) fn now_ms() -> i64 {
    chrono::Utc::now().timestamp_millis()
}

/// Lossless-or-saturating conversion of a stored integer to `u32` (negative → 0).
pub(crate) fn to_u32(v: i64) -> u32 {
    u32::try_from(v.max(0)).unwrap_or(u32::MAX)
}

/// Lossless-or-saturating conversion of a count to `u64`.
pub(crate) fn to_u64(v: usize) -> u64 {
    u64::try_from(v).unwrap_or(u64::MAX)
}

/// Truncates `s` to at most `max` characters (on a character boundary).
pub(crate) fn truncate_chars(s: &str, max: usize) -> &str {
    match s.char_indices().nth(max) {
        Some((idx, _)) => &s[..idx],
        None => s,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn conversions_saturate() {
        assert_eq!(to_u32(-5), 0);
        assert_eq!(to_u32(42), 42);
        assert_eq!(to_u32(i64::MAX), u32::MAX);
        assert_eq!(to_u64(7), 7);
    }

    #[test]
    fn truncation_respects_char_boundaries() {
        assert_eq!(truncate_chars("abcdef", 3), "abc");
        assert_eq!(truncate_chars("ab", 3), "ab");
        assert_eq!(truncate_chars("ééé", 2), "éé");
        assert_eq!(truncate_chars("", 2), "");
    }

    #[test]
    fn store_is_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<Store>();
    }

    fn temp_store(tag: &str) -> (Arc<Store>, PathBuf) {
        let dir = std::env::temp_dir().join(format!("anpr-store-{tag}-{}", uuid::Uuid::new_v4().simple()));
        let store = Store::open(StoreConfig {
            db_path: dir.join("anpr.db"),
            evidence_dir: dir.join("evidence"),
            retention_days: 30,
            max_evidence_gb: 0.0,
            backup_dir: Default::default(),
        })
        .expect("open store");
        (Arc::new(store), dir)
    }

    fn event(id: &str) -> crate::EventRecord {
        crate::EventRecord {
            id: id.to_owned(),
            camera_id: "gate1".into(),
            ts_ms: now_ms(),
            plate_text: Some("KA05MN1234".into()),
            ..Default::default()
        }
    }

    /// Runs `f` on another thread and waits at most 10 s for it.
    fn finishes<T: Send + 'static>(f: impl FnOnce() -> T + Send + 'static) -> Option<T> {
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let _ = tx.send(f());
        });
        rx.recv_timeout(std::time::Duration::from_secs(10)).ok()
    }

    #[test]
    fn queries_and_writes_never_wait_for_each_other() {
        let (store, dir) = temp_store("concurrency");
        assert_eq!(store.readers.len(), READERS, "a WAL database gets read connections");
        store.insert_event(&mut event("e1")).expect("insert");

        // A write transaction in progress on the writing connection (the camera threads'
        // path): every query still answers, from the last committed state.
        {
            let writer = store.conn.lock();
            writer
                .execute_batch(
                    "BEGIN IMMEDIATE; INSERT INTO cameras (id, name, config, created_ms, updated_ms) \
                     VALUES ('uncommitted', 'x', '{}', 1, 1);",
                )
                .expect("open write transaction");
            let s = Arc::clone(&store);
            let answers = finishes(move || {
                (
                    s.stats(0, i64::MAX).map(|v| v["totals"]["events"].as_i64()).ok().flatten(),
                    s.query_events(&crate::EventQuery::default()).map(|v| v.len()).ok(),
                    s.get_event("e1").ok().flatten().is_some(),
                    s.camera_list().map(|c| c.len()).ok(),
                    s.watch_list().map(|w| w.len()).ok(),
                )
            })
            .expect("queries finish while the writer is busy");
            assert_eq!(answers, (Some(1), Some(1), true, Some(0), Some(0)));
            writer.execute_batch("ROLLBACK").expect("rollback");
        }

        // Every read connection busy (long dashboard queries, one inside a read
        // transaction): events are still stored.
        {
            let readers: Vec<_> = store.readers.iter().map(|r| r.lock()).collect();
            readers[0].execute_batch("BEGIN").expect("begin read");
            let n: i64 = readers[0].query_row("SELECT COUNT(*) FROM events", [], |r| r.get(0)).expect("read");
            assert_eq!(n, 1);
            let s = Arc::clone(&store);
            let stored = finishes(move || s.insert_event(&mut event("e2")).is_ok());
            assert_eq!(stored, Some(true), "insert finishes while every reader is busy");
            readers[0].execute_batch("COMMIT").expect("end read");
        }
        assert_eq!(store.query_events(&crate::EventQuery::default()).expect("query").len(), 2);
        drop(store);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn databases_without_wal_serve_queries_on_the_writer() {
        let dir = std::env::temp_dir().join(format!("anpr-store-nowal-{}", uuid::Uuid::new_v4().simple()));
        // An in-memory database cannot use WAL, so it must not get read connections
        // (they would each see a different, empty database).
        let store = Store::open(StoreConfig {
            db_path: PathBuf::from(":memory:"),
            evidence_dir: dir.join("evidence"),
            retention_days: 30,
            max_evidence_gb: 0.0,
            backup_dir: Default::default(),
        })
        .expect("open in-memory store");
        assert!(store.readers.is_empty());
        store.insert_event(&mut event("m1")).expect("insert");
        assert_eq!(store.get_event("m1").expect("read").map(|e| e.id), Some("m1".to_owned()));
        drop(store);
        let _ = std::fs::remove_dir_all(dir);
    }
}
