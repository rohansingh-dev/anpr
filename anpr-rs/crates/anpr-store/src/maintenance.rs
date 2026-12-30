//! Looking after the database: state, health check, tidying up, backups, restore and the
//! settings that can be changed while the server runs.
//!
//! A backup is one compact database file written while the server keeps running
//! (`VACUUM INTO`): events, companies, keys (as hashes), cameras, watch list, webhooks and
//! settings, but **not the pictures**. It holds camera addresses and webhook secrets, so
//! it must be kept like a password.
//!
//! A restore is prepared while the server runs and done by the next
//! [`Store::open`](crate::Store::open): the current database is first saved as a backup of
//! its own, then replaced. When anything about the chosen backup is wrong, the current
//! database stays in use. Two things are not taken from the backup: the settings stay as they
//! are, because an older limit would delete pictures that exist nowhere else, and event
//! numbers go on from the replaced database, so a client that polls with
//! [`EventQuery::after_seq`](crate::EventQuery::after_seq) misses nothing. For a database that
//! was replaced by hand or could not be read, a small file beside it
//! ([`Store::note_numbers`]) remembers the highest number given out.
//!
//! How the files are swapped (`<db>` is the database file): the mark is `<db>.restore`, the
//! chosen backup is copied to `<db>.restoring`, checked and upgraded there, and the current
//! database is folded into its single main file (no `-wal`, no `-shm`). Only then the mark is
//! deleted and the copy renamed over the database, in one step of the file system. Whatever
//! stops this half way leaves a complete old or a complete new database, and with the mark
//! gone first a restore can never be repeated over newer events.

use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::{Context, bail};
use chrono::{DateTime, NaiveDateTime, Utc};
use rusqlite::{Connection, ErrorCode, OpenFlags, OptionalExtension, params};
use serde::Serialize;
use serde_json::{Map, Value, json};

use crate::error::StoreError;
use crate::model::StoreConfig;
use crate::schema::{self, SCHEMA_VERSION};
use crate::store::{Retention, Store, now_ms};

/// How long the connections opened here wait for a lock.
const BUSY_TIMEOUT: Duration = Duration::from_secs(5);
/// The same while the write-ahead log is emptied, which holds up writers.
const CHECKPOINT_TIMEOUT: Duration = Duration::from_millis(200);
/// Label of the backups made by the schedule.
const LABEL_AUTOMATIC: &str = "auto";
/// Label of the database that a restore replaced.
const LABEL_REPLACED: &str = "before-restore";
/// Label of a replaced database that was damaged and could only be copied as it was.
const LABEL_DAMAGED: &str = "damaged";
/// Longest label in a backup name.
const MAX_LABEL_LEN: usize = 32;
/// Longest key of a setting.
const MAX_SETTING_KEY_LEN: usize = 64;
/// Problems reported by a health check.
const MAX_PROBLEMS: usize = 100;
/// Suffix of the file that names the backup to restore.
const MARK_SUFFIX: &str = ".restore";
/// Suffix of the copy that will replace the database.
const COPY_SUFFIX: &str = ".restoring";
/// Backups further ahead than this were made while the clock was wrong. (Several within one
/// second get the names of the following seconds.)
const CLOCK_WRONG_MS: i64 = 3_600_000;
/// Attempts to rename the copy (virus scanners open new files for a moment).
const RENAME_ATTEMPTS: u32 = 10;
/// Row among the settings that holds the time of the last restore.
const RESTORED_MS: &str = "restored_ms";
/// File beside the database with the highest event number given out. Not named after the
/// database: whoever moves `anpr.db*` aside to put a copy in its place must leave it.
const NUMBERS_FILE: &str = "last-event-number";
/// More events than can be stored between two notes of the highest number.
const NUMBERS_MARGIN: i64 = 100_000;
/// Tables shown by [`Store::database_info`].
const TABLES: [&str; 9] = [
    "events",
    "watchlist",
    "cameras",
    "companies",
    "api_keys",
    "company_usage",
    "webhooks",
    "webhook_outbox",
    "settings",
];

/// Rows in one table.
#[derive(Debug, Clone, Serialize)]
pub struct TableInfo {
    /// Table name.
    pub name: String,
    /// Number of rows.
    pub rows: u64,
}

/// State of the database, for the dashboard.
#[derive(Debug, Clone, Serialize)]
pub struct DatabaseInfo {
    /// `SQLite <version>`.
    pub engine: String,
    /// Absolute path of the database file.
    pub path: String,
    /// Version of the table layout.
    pub schema_version: i64,
    /// `wal` in normal operation.
    pub journal_mode: String,
    /// Open connections that write.
    pub write_connections: usize,
    /// Open connections that read.
    pub read_connections: usize,
    /// Read connections in use at this moment.
    pub read_busy: usize,
    /// Size of the database file.
    pub size_bytes: u64,
    /// Size of the write-ahead log.
    pub wal_bytes: u64,
    /// Unused space inside the file that [`Store::optimize`] can give back.
    pub reclaimable_bytes: u64,
    /// Rows per table.
    pub tables: Vec<TableInfo>,
    /// Time of the oldest stored event.
    pub first_event_ms: Option<i64>,
    /// Time of the newest stored event.
    pub last_event_ms: Option<i64>,
    /// Absolute path of the picture folder.
    pub pictures_path: String,
    /// Absolute path of the backup folder.
    pub backup_path: String,
    /// Days events and pictures are kept (`0` = forever).
    pub retention_days: u32,
    /// Size limit of the pictures in GB (`0` = none).
    pub max_evidence_gb: f64,
    /// Report of the last clean-up ([`Store::run_retention`](crate::Store::run_retention));
    /// its `evidence_bytes` is the size of all pictures at that time.
    pub last_cleanup: Option<Value>,
    /// Backup that the next start will restore.
    pub restore_pending: Option<String>,
    /// What the restore at this start did: `{"ok", "backup", "message", "ts_ms"}`.
    pub last_restore: Option<Value>,
}

/// A backup file.
#[derive(Debug, Clone, Serialize)]
pub struct BackupFile {
    /// File name, `anpr-<YYYYMMDD>-<HHMMSS>[-<label>].db` (UTC). Labels: `auto` (made by
    /// the schedule), `before-restore` and `damaged` (the database a restore replaced).
    pub name: String,
    /// Size.
    pub bytes: u64,
    /// Creation time from the name, Unix epoch milliseconds.
    pub created_ms: i64,
    /// Made by the schedule (these are the ones [`Store::backup_prune`] removes).
    pub automatic: bool,
}

/// Result of [`Store::optimize`].
#[derive(Debug, Clone, Serialize)]
pub struct OptimizeReport {
    /// Database and log size before.
    pub bytes_before: u64,
    /// Database and log size after.
    pub bytes_after: u64,
    /// Time taken.
    pub duration_ms: u64,
}

impl Store {
    /// State of the database. Quick enough to ask for every few seconds.
    pub fn database_info(&self) -> anyhow::Result<DatabaseInfo> {
        let read_busy = self.readers.iter().filter(|r| r.is_locked()).count();
        let limits = *self.retention.read();
        let mut info = self.read(|conn| {
            let pragma = |name: &str| -> rusqlite::Result<i64> { conn.pragma_query_value(None, name, |r| r.get(0)) };
            let bytes = |pages: i64, page_size: i64| u64::try_from(pages.saturating_mul(page_size)).unwrap_or(0);
            let page_size = pragma("page_size")?;
            // Without auto-vacuum free pages are reused but never leave the file.
            let free = if pragma("auto_vacuum")? == 0 { 0 } else { pragma("freelist_count")? };
            let mut tables = Vec::with_capacity(TABLES.len());
            for name in TABLES {
                let rows: i64 =
                    conn.prepare_cached(&format!("SELECT COUNT(*) FROM {name}"))?.query_row([], |r| r.get(0))?;
                tables.push(TableInfo { name: name.to_owned(), rows: u64::try_from(rows).unwrap_or(0) });
            }
            // Two subqueries, so that each is one step into `idx_events_ts`.
            let (first_event_ms, last_event_ms) = conn
                .prepare_cached("SELECT (SELECT MIN(ts_ms) FROM events), (SELECT MAX(ts_ms) FROM events)")?
                .query_row([], |r| Ok((r.get(0)?, r.get(1)?)))?;
            Ok(DatabaseInfo {
                engine: format!("SQLite {}", rusqlite::version()),
                path: shown_path(&self.cfg.db_path),
                schema_version: schema::user_version(conn)?,
                journal_mode: conn.pragma_query_value(None, "journal_mode", |r| r.get(0))?,
                write_connections: 1,
                read_connections: self.readers.len(),
                read_busy,
                size_bytes: bytes(pragma("page_count")?, page_size),
                wal_bytes: 0,
                reclaimable_bytes: bytes(free, page_size),
                tables,
                first_event_ms,
                last_event_ms,
                pictures_path: shown_path(&self.evidence_root),
                backup_path: shown_path(&self.backup_dir),
                retention_days: limits.days,
                max_evidence_gb: limits.max_evidence_gb,
                last_cleanup: self.last_cleanup.lock().clone(),
                restore_pending: None,
                last_restore: self.last_restore.clone(),
            })
        })?;
        if !is_memory(&self.cfg.db_path) {
            // The pages above include those still in the log; on disk the file may differ.
            info.size_bytes = file_size(&self.cfg.db_path);
            info.wal_bytes = file_size(&sibling(&self.cfg.db_path, "-wal"));
            info.restore_pending = self.pending_restore();
        }
        Ok(info)
    }

    /// Reads the whole database and reports what is damaged; empty = healthy.
    pub fn check_integrity(&self) -> anyhow::Result<Vec<String>> {
        self.with_own_connection(|conn| problems(conn)).context("checking the database")
    }

    /// Gives unused space back to the disk, empties the write-ahead log and refreshes the
    /// query statistics, in short steps so that events keep being stored meanwhile.
    pub fn optimize(&self) -> anyhow::Result<OptimizeReport> {
        let started = Instant::now();
        let bytes_before = self.disk_bytes();
        self.free_unused_pages().context("giving unused space back")?;
        // 0x10000: every table, not only those this connection has queried. SQLite limits
        // the rows it samples by itself.
        self.conn.lock().execute_batch("PRAGMA optimize = 0x10002;").context("refreshing the query statistics")?;
        if !self.readers.is_empty() {
            let conn = open_existing(&self.cfg.db_path)?;
            conn.busy_timeout(CHECKPOINT_TIMEOUT)?;
            // The first moves the bulk without holding up anybody, the second the rest.
            for mode in ["PASSIVE", "TRUNCATE"] {
                let busy: i64 = conn.query_row(&format!("PRAGMA wal_checkpoint({mode})"), [], |r| r.get(0))?;
                if busy != 0 {
                    tracing::debug!(mode, "write-ahead log is in use; it is emptied later");
                }
            }
        }
        Ok(OptimizeReport {
            bytes_before,
            bytes_after: self.disk_bytes(),
            duration_ms: u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX),
        })
    }

    /// Writes a backup while the store is in use, checks that it can be opened and is
    /// healthy, and returns it. `automatic` marks backups made by the schedule.
    pub fn backup_create(&self, automatic: bool) -> anyhow::Result<BackupFile> {
        let _busy = self.backup_lock.lock();
        let label = automatic.then_some(LABEL_AUTOMATIC);
        let backup = self
            .with_own_connection(|conn| write_backup(conn, &self.backup_dir, label))
            .context("writing the backup")?;
        tracing::info!(backup = %backup.name, bytes = backup.bytes, "database backup written");
        Ok(backup)
    }

    /// All backups, newest first.
    pub fn backup_list(&self) -> anyhow::Result<Vec<BackupFile>> {
        let entries = match fs::read_dir(&self.backup_dir) {
            Ok(entries) => entries,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(e) => {
                return Err(e).with_context(|| format!("reading backup folder {}", self.backup_dir.display()));
            }
        };
        let mut backups: Vec<BackupFile> = entries
            .flatten()
            .filter_map(|e| describe_backup(e.file_name().to_str()?, &e.path()))
            .collect();
        backups.sort_by(|a, b| b.created_ms.cmp(&a.created_ms).then_with(|| b.name.cmp(&a.name)));
        Ok(backups)
    }

    /// Path of an existing backup; `None` for any name that is not one from
    /// [`backup_list`](Self::backup_list).
    pub fn backup_path(&self, name: &str) -> Option<PathBuf> {
        find_backup(&self.backup_dir, name)
    }

    /// Deletes a backup; `false` when there is none with this name. `InvalidInput` when it
    /// is marked to be restored.
    pub fn backup_delete(&self, name: &str) -> anyhow::Result<bool> {
        let _busy = self.backup_lock.lock();
        let Some(path) = self.backup_path(name) else {
            return Ok(false);
        };
        if self.pending_restore().as_deref() == Some(name) {
            return Err(StoreError::invalid("this backup will be restored by the next start; cancel that first").into());
        }
        remove_database(&path).with_context(|| format!("deleting backup {name}"))?;
        Ok(true)
    }

    /// Deletes the oldest automatic backups until at most `keep` of them are left; returns
    /// how many were deleted. Backups made by hand are never touched, nor is one that is
    /// marked to be restored. Those with a time in the future (the clock was wrong once) do
    /// not count; they would push out every new one.
    pub fn backup_prune(&self, keep: usize) -> anyhow::Result<usize> {
        let _busy = self.backup_lock.lock();
        let pending = self.pending_restore();
        let latest = now_ms() + CLOCK_WRONG_MS;
        let mut deleted = 0;
        for backup in self.backup_list()?.iter().filter(|b| b.automatic && b.created_ms <= latest).skip(keep) {
            if pending.as_deref() == Some(backup.name.as_str()) {
                continue;
            }
            remove_database(&self.backup_dir.join(&backup.name))
                .with_context(|| format!("deleting backup {}", backup.name))?;
            deleted += 1;
        }
        Ok(deleted)
    }

    /// Checks a backup and marks it to be restored by the next start (instead of one marked
    /// before). `InvalidInput` when there is no such backup or it is damaged,
    /// [`StoreError::SchemaTooNew`](crate::StoreError::SchemaTooNew) when a newer build
    /// wrote it.
    pub fn restore_schedule(&self, name: &str) -> anyhow::Result<()> {
        if is_memory(&self.cfg.db_path) {
            return Err(StoreError::invalid("a database in memory cannot be restored").into());
        }
        let _busy = self.backup_lock.lock();
        let path = self.backup_path(name).ok_or_else(|| StoreError::invalid("there is no backup with this name"))?;
        check_backup(&path)?;
        let mark = sibling(&self.cfg.db_path, MARK_SUFFIX);
        let tmp = sibling(&mark, ".tmp");
        let written = File::create(&tmp)
            .and_then(|mut f| f.write_all(name.as_bytes()).and_then(|()| f.sync_all()))
            .and_then(|()| fs::rename(&tmp, &mark));
        if written.is_err() {
            let _ = fs::remove_file(&tmp);
        }
        written.with_context(|| format!("writing {}", mark.display()))?;
        tracing::info!(backup = name, "backup will be restored by the next start");
        Ok(())
    }

    /// Takes the mark away; `false` when nothing was marked.
    pub fn restore_cancel(&self) -> anyhow::Result<bool> {
        if is_memory(&self.cfg.db_path) {
            return Ok(false);
        }
        let _busy = self.backup_lock.lock();
        let mark = sibling(&self.cfg.db_path, MARK_SUFFIX);
        match fs::remove_file(&mark) {
            Ok(()) => Ok(true),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(false),
            Err(e) => Err(e).with_context(|| format!("deleting {}", mark.display())),
        }
    }

    /// Settings saved with [`setting_set`](Self::setting_set).
    pub fn settings(&self) -> anyhow::Result<Map<String, Value>> {
        self.read(|conn| {
            let mut st = conn.prepare_cached("SELECT key, value FROM settings ORDER BY key")?;
            let mut rows = st.query([])?;
            let mut settings = Map::new();
            while let Some(row) = rows.next()? {
                let key: String = row.get(0)?;
                if key == RESTORED_MS {
                    continue;
                }
                match serde_json::from_str(&row.get::<_, String>(1)?) {
                    Ok(value) => {
                        settings.insert(key, value);
                    }
                    Err(e) => tracing::warn!(key, error = %e, "ignoring unreadable setting"),
                }
            }
            Ok(settings)
        })
    }

    /// Saves one setting (`null` removes it).
    pub fn setting_set(&self, key: &str, value: &Value) -> anyhow::Result<()> {
        if key.trim().is_empty() || key.len() > MAX_SETTING_KEY_LEN || key.chars().any(char::is_control) {
            return Err(StoreError::invalid(format!(
                "a setting key must be 1-{MAX_SETTING_KEY_LEN} bytes without control characters"
            ))
            .into());
        }
        let conn = self.conn.lock();
        if value.is_null() {
            conn.execute("DELETE FROM settings WHERE key = ?1", [key])?;
        } else {
            conn.execute(
                "INSERT INTO settings (key, value, updated_ms) VALUES (?1, ?2, ?3) \
                 ON CONFLICT (key) DO UPDATE SET value = excluded.value, updated_ms = excluded.updated_ms",
                params![key, serde_json::to_string(value).context("serialising setting")?, now_ms()],
            )
            .with_context(|| format!("saving setting '{key}'"))?;
        }
        Ok(())
    }

    /// Changes how long events and pictures are kept, from the next
    /// [`run_retention`](Self::run_retention) on. Errors for a negative or non-finite size.
    ///
    /// Lasts until the store is closed; to keep it, save it with
    /// [`setting_set`](Self::setting_set) as well.
    pub fn set_retention(&self, retention_days: u32, max_evidence_gb: f64) -> anyhow::Result<()> {
        if !max_evidence_gb.is_finite() || max_evidence_gb < 0.0 {
            return Err(StoreError::invalid("max_evidence_gb must be a finite number >= 0").into());
        }
        *self.retention.write() = Retention { days: retention_days, max_evidence_gb };
        Ok(())
    }

    /// Runs the clean-up once with another age limit; the saved setting stays. The size
    /// limit applies as usual. `InvalidInput` for `0`, which means "keep forever"
    /// everywhere else.
    pub fn run_retention_older_than(&self, days: u32) -> anyhow::Result<Value> {
        if days == 0 {
            return Err(StoreError::invalid("the age limit must be at least one day").into());
        }
        self.clean_up(Some(days))
    }

    /// The highest event number given out so far; `0` before the first event.
    pub fn newest_number(&self) -> anyhow::Result<i64> {
        self.read(|conn| Ok(event_counter(conn)?))
    }

    /// Writes the highest event number given out beside the database when it has changed.
    /// Call it every few seconds and before the store is closed: should the database ever be
    /// replaced by an older copy, [`Store::open`](crate::Store::open) then goes on after that
    /// number instead of giving out numbers that clients have already seen.
    pub fn note_numbers(&self) -> anyhow::Result<()> {
        if is_memory(&self.cfg.db_path) {
            return Ok(());
        }
        let newest = self.newest_number()?;
        let mut noted = self.noted_number.lock();
        if newest > *noted {
            write_number(&self.cfg.db_path, newest).context("noting the highest event number")?;
            *noted = newest;
        }
        Ok(())
    }

    /// When the last restore was done.
    pub(crate) fn restored_ms(&self) -> anyhow::Result<Option<i64>> {
        self.read(|conn| {
            let text: Option<String> =
                conn.query_row("SELECT value FROM settings WHERE key = ?1", [RESTORED_MS], |r| r.get(0)).optional()?;
            Ok(text.and_then(|t| t.parse().ok()))
        })
    }

    /// Runs long work on a connection of its own, so that neither queries nor events wait
    /// for it (without WAL: on the writing connection).
    fn with_own_connection<T>(&self, f: impl FnOnce(&Connection) -> anyhow::Result<T>) -> anyhow::Result<T> {
        if self.readers.is_empty() {
            return f(&self.conn.lock());
        }
        f(&open_existing(&self.cfg.db_path)?)
    }

    /// Size of the database file and its log.
    fn disk_bytes(&self) -> u64 {
        file_size(&self.cfg.db_path) + file_size(&sibling(&self.cfg.db_path, "-wal"))
    }

    /// The marked backup, if any.
    fn pending_restore(&self) -> Option<String> {
        if is_memory(&self.cfg.db_path) {
            return None;
        }
        let name = fs::read_to_string(sibling(&self.cfg.db_path, MARK_SUFFIX)).ok()?.trim().to_owned();
        parse_backup_name(&name).is_some().then_some(name)
    }
}

/// The backup folder of a configuration.
pub(crate) fn backup_dir(cfg: &StoreConfig) -> PathBuf {
    if cfg.backup_dir.as_os_str().is_empty() {
        cfg.db_path.parent().unwrap_or(Path::new("")).join("backups")
    } else {
        cfg.backup_dir.clone()
    }
}

/// Restores the marked backup, if any, before the database at `db` is opened. Never fails:
/// on any problem the current database stays and the returned report
/// (`{"ok", "backup", "message", "ts_ms"}`) says why.
pub(crate) fn restore_marked(db: &Path, backups: &Path) -> Option<Value> {
    if is_memory(db) {
        return None;
    }
    let mark = sibling(db, MARK_SUFFIX);
    let copy = sibling(db, COPY_SUFFIX);
    let (name, result) = match fs::read_to_string(&mark) {
        Ok(text) => {
            let name = text.trim().to_owned();
            let result = restore(db, backups, &name, &mark, &copy);
            (Some(name), result)
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            if !copy.exists() {
                return None;
            }
            (None, Err(anyhow::anyhow!("an earlier restore was interrupted")))
        }
        Err(e) => (None, Err(anyhow::Error::new(e).context(format!("reading {}", mark.display())))),
    };
    let (ok, message) = match result {
        Ok(Some(saved)) => (
            true,
            format!(
                "The backup was restored. The database used before was saved as {saved}. \
                 For 24 hours the regular clean-up deletes nothing because of its age."
            ),
        ),
        Ok(None) => (true, "The backup was restored. There was no database before.".to_owned()),
        Err(e) => {
            for (what, removed) in [(&copy, remove_database(&copy)), (&mark, remove_if_present(&mark))] {
                if let Err(e) = removed {
                    tracing::warn!(path = %what.display(), error = %e, "could not delete file of a failed restore");
                }
            }
            (false, format!("Nothing was restored, the current database stays in use: {e:#}"))
        }
    };
    if ok {
        tracing::info!(backup = name.as_deref(), "{message}");
    } else {
        tracing::error!(backup = name.as_deref(), "{message}");
    }
    Some(json!({"ok": ok, "backup": name, "message": message, "ts_ms": now_ms()}))
}

/// The steps of a restore (see the module documentation). Returns the name under which the
/// replaced database was saved, `None` when there was none.
fn restore(db: &Path, backups: &Path, name: &str, mark: &Path, copy: &Path) -> anyhow::Result<Option<String>> {
    let backup = find_backup(backups, name).context("the backup does not exist any more")?;
    remove_database(copy).context("deleting the rest of an earlier restore")?;
    fs::copy(&backup, copy).context("copying the backup")?;
    let backup_log = sibling(&backup, "-wal");
    if backup_log.exists() {
        fs::copy(&backup_log, sibling(copy, "-wal")).context("copying the backup")?;
    }
    check_backup(copy)?;
    // Upgrades an older layout here, where a failure costs nothing.
    let (conn, _) = schema::open(copy).context("upgrading the backup")?;
    let saved = if file_size(db) > 0 {
        if let Err(e) = continue_counters(db, &conn) {
            tracing::warn!(error = %format!("{e:#}"), "event numbers of the replaced database are not readable");
        }
        if let Err(e) = keep_settings(db, &conn) {
            tracing::warn!(error = %format!("{e:#}"), "settings of the replaced database are not readable; those of the backup are used");
        }
        Some(save_replaced(db, backups)?)
    } else {
        // A log without its database would be applied to the new one.
        remove_database(db)?;
        None
    };
    conn.execute(
        "INSERT INTO settings (key, value, updated_ms) VALUES (?1, ?2, ?2) \
         ON CONFLICT (key) DO UPDATE SET value = excluded.value, updated_ms = excluded.updated_ms",
        params![RESTORED_MS, now_ms()],
    )?;
    fold_log(conn).context("completing the backup copy")?;
    sync_file(copy)?;

    fs::remove_file(mark).context("clearing the mark")?;
    let mut attempt = 1;
    while let Err(e) = fs::rename(copy, db) {
        if attempt >= RENAME_ATTEMPTS {
            return Err(e).context("replacing the database file");
        }
        attempt += 1;
        std::thread::sleep(Duration::from_millis(100));
    }
    Ok(saved)
}

/// Raises the row counters of the restored database to those of the replaced one: event
/// numbers are cursors of polling clients and must never be given out twice.
fn continue_counters(db: &Path, restored: &Connection) -> anyhow::Result<()> {
    let current = open_existing(db)?;
    let mut st = current.prepare("SELECT name, seq FROM sqlite_sequence")?;
    let counters =
        st.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)?)))?.collect::<rusqlite::Result<Vec<_>>>()?;
    for (table, seq) in counters {
        let known = restored
            .query_row("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?1", [&table], |_| Ok(()))
            .optional()?;
        if known.is_none() {
            continue;
        }
        let updated =
            restored.execute("UPDATE sqlite_sequence SET seq = MAX(seq, ?2) WHERE name = ?1", params![table, seq])?;
        if updated == 0 {
            restored.execute("INSERT INTO sqlite_sequence (name, seq) VALUES (?1, ?2)", params![table, seq])?;
        }
    }
    Ok(())
}

/// Gives the restored database the settings of the replaced one. Those of the backup may be
/// stricter: the first clean-up would then delete pictures that no backup holds.
fn keep_settings(db: &Path, restored: &Connection) -> anyhow::Result<()> {
    let current = open_existing(db)?;
    let mut st = current.prepare("SELECT key, value, updated_ms FROM settings")?;
    let settings = st
        .query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, i64>(2)?)))?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    let tx = restored.unchecked_transaction()?;
    tx.execute("DELETE FROM settings", [])?;
    for (key, value, updated) in settings {
        tx.execute("INSERT INTO settings (key, value, updated_ms) VALUES (?1, ?2, ?3)", params![key, value, updated])?;
    }
    // Vehicle numbers given out since the backup must not come again.
    tx.execute_batch(schema::VEHICLE_NUMBERS)?;
    let mut st = current.prepare("SELECT camera_id, last FROM vehicle_numbers")?;
    let mut rows = st.query([])?;
    while let Some(r) = rows.next()? {
        tx.execute(
            "INSERT INTO vehicle_numbers (camera_id, last) VALUES (?1, ?2) ON CONFLICT (camera_id) DO UPDATE SET last = MAX(last, excluded.last)",
            params![r.get::<_, String>(0)?, r.get::<_, i64>(1)?],
        )?;
    }
    tx.commit()?;
    Ok(())
}

/// The highest event number given out.
fn event_counter(conn: &Connection) -> rusqlite::Result<i64> {
    let seq = conn.query_row("SELECT seq FROM sqlite_sequence WHERE name = 'events'", [], |r| r.get(0)).optional()?;
    Ok(seq.unwrap_or(0))
}

fn numbers_path(db: &Path) -> PathBuf {
    db.with_file_name(NUMBERS_FILE)
}

fn write_number(db: &Path, number: i64) -> anyhow::Result<()> {
    let path = numbers_path(db);
    let tmp = sibling(&path, ".tmp");
    fs::write(&tmp, number.to_string())
        .and_then(|()| sync_file(&tmp))
        .and_then(|()| fs::rename(&tmp, &path))
        .with_context(|| format!("writing {}", path.display()))
}

/// Compares the event counter of the opened database with the highest number noted beside
/// it. A database that is behind is an older copy: its counter is raised beyond everything
/// that may have been given out. A damaged one is left as it is, so that it can still be
/// opened and a backup restored. Returns the noted number.
pub(crate) fn continue_numbers(conn: &Connection, db: &Path) -> anyhow::Result<i64> {
    if is_memory(db) {
        return Ok(0);
    }
    let noted: i64 = fs::read_to_string(numbers_path(db)).ok().and_then(|t| t.trim().parse().ok()).unwrap_or(0);
    let counter = match event_counter(conn) {
        Err(e) if is_damage_code(&e) => {
            tracing::error!(error = %e, "the database is damaged; restore a backup");
            return Ok(noted);
        }
        counter => counter?,
    };
    if noted > counter {
        let next = noted.saturating_add(NUMBERS_MARGIN);
        if conn.execute("UPDATE sqlite_sequence SET seq = ?1 WHERE name = 'events'", [next])? == 0 {
            conn.execute("INSERT INTO sqlite_sequence (name, seq) VALUES ('events', ?1)", [next])?;
        }
        tracing::warn!(counter, noted, next, "the database is older than the last one used here; event numbers go on after those already given out");
    }
    Ok(noted)
}

/// Saves the database that is about to be replaced as a backup and leaves it as one complete
/// file without a log. A damaged database (often the reason for the restore) is copied as
/// it is.
fn save_replaced(db: &Path, backups: &Path) -> anyhow::Result<String> {
    let saved = open_existing(db).and_then(|conn| {
        let backup = write_backup(&conn, backups, Some(LABEL_REPLACED))?;
        fold_log(conn)?;
        Ok(backup.name)
    });
    let error = match saved {
        Ok(name) => return Ok(name),
        Err(e) if is_damage(&e) => e,
        Err(e) => return Err(e.context("saving the current database")),
    };
    tracing::warn!(error = %format!("{error:#}"), "the current database is damaged; copying it as it is");
    let log = sibling(db, "-wal");
    let (name, path) = free_backup_name(backups, Some(LABEL_DAMAGED))?;
    let copied = fs::copy(db, &path)
        .and_then(|_| if log.exists() { fs::copy(&log, sibling(&path, "-wal")).map(|_| ()) } else { Ok(()) });
    if copied.is_err() {
        let _ = remove_database(&path);
    }
    copied.context("saving the current database")?;
    // Its log must not be applied to the database that takes its place.
    for suffix in ["-wal", "-shm", "-journal"] {
        remove_if_present(&sibling(db, suffix)).context("deleting the log of the current database")?;
    }
    Ok(name)
}

/// Writes everything from the log into the database file and closes the connection; the
/// file is complete on its own afterwards. Fails when another process uses the database.
fn fold_log(conn: Connection) -> anyhow::Result<()> {
    let mode: String = conn.pragma_update_and_check(None, "journal_mode", "DELETE", |r| r.get(0))?;
    if !mode.eq_ignore_ascii_case("delete") {
        bail!("the database is in use by another process");
    }
    conn.close().map_err(|(_, e)| e)?;
    Ok(())
}

/// Writes a checked backup of `conn`'s database. It gets its final name only when it is
/// complete.
fn write_backup(conn: &Connection, dir: &Path, label: Option<&str>) -> anyhow::Result<BackupFile> {
    let (name, path) = free_backup_name(dir, label)?;
    remove_unfinished_backups(dir);
    let tmp = dir.join(format!(".{name}.tmp"));
    let written = (|| {
        let target = tmp.to_str().context("the backup folder has a name that is not valid Unicode")?;
        conn.execute("VACUUM INTO ?1", [target])?;
        check_healthy(&open_existing(&tmp)?)?;
        sync_file(&tmp)?;
        fs::rename(&tmp, &path)?;
        describe_backup(&name, &path).context("the backup file is not there")
    })();
    if written.is_err() {
        let _ = remove_database(&tmp);
    }
    written
}

/// Deletes what a stopped backup left. Callers hold the backup lock (or no store is open).
fn remove_unfinished_backups(dir: &Path) {
    let Ok(entries) = fs::read_dir(dir) else { return };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let unfinished = name
            .to_str()
            .and_then(|n| n.strip_prefix('.')?.split_once(".tmp"))
            .is_some_and(|(n, _)| parse_backup_name(n).is_some());
        if unfinished {
            let _ = fs::remove_file(entry.path());
        }
    }
}

/// An unused backup name for now, or for the next free second, and its path. Creates the
/// folder.
fn free_backup_name(dir: &Path, label: Option<&str>) -> anyhow::Result<(String, PathBuf)> {
    fs::create_dir_all(dir).with_context(|| format!("creating backup folder {}", dir.display()))?;
    let mut time = Utc::now();
    loop {
        let name = backup_name(time, label);
        let path = dir.join(&name);
        if !path.try_exists()? {
            return Ok((name, path));
        }
        time += Duration::from_secs(1);
    }
}

fn backup_name(time: DateTime<Utc>, label: Option<&str>) -> String {
    let time = time.format("%Y%m%d-%H%M%S");
    match label {
        Some(label) => format!("anpr-{time}-{label}.db"),
        None => format!("anpr-{time}.db"),
    }
}

/// Creation time (ms) and label of a backup name; `None` unless it is exactly
/// `anpr-<YYYYMMDD>-<HHMMSS>[-<label>].db` with a label of `a-z`, `0-9` and `-`.
fn parse_backup_name(name: &str) -> Option<(i64, &str)> {
    let stem = name.strip_prefix("anpr-")?.strip_suffix(".db")?;
    let (time, rest) = stem.split_at_checked(15)?;
    if !time.bytes().enumerate().all(|(i, b)| if i == 8 { b == b'-' } else { b.is_ascii_digit() }) {
        return None;
    }
    let label = if rest.is_empty() { "" } else { rest.strip_prefix('-').filter(|l| !l.is_empty())? };
    if label.len() > MAX_LABEL_LEN
        || !label.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
    {
        return None;
    }
    let created = NaiveDateTime::parse_from_str(time, "%Y%m%d-%H%M%S").ok()?;
    Some((created.and_utc().timestamp_millis(), label))
}

/// The backup at `path`, when `name` is a backup name and it is a regular file.
fn describe_backup(name: &str, path: &Path) -> Option<BackupFile> {
    let (created_ms, label) = parse_backup_name(name)?;
    let meta = fs::symlink_metadata(path).ok().filter(fs::Metadata::is_file)?;
    Some(BackupFile { name: name.to_owned(), bytes: meta.len(), created_ms, automatic: label == LABEL_AUTOMATIC })
}

/// Path of the backup `name` in `dir`; the name is checked before it touches a path.
fn find_backup(dir: &Path, name: &str) -> Option<PathBuf> {
    parse_backup_name(name)?;
    let path = dir.join(name);
    describe_backup(name, &path).map(|_| path)
}

/// Fails unless the file is a healthy database of this server that this build can use.
fn check_backup(path: &Path) -> anyhow::Result<()> {
    let conn = open_existing(path)?;
    check_healthy(&conn)?;
    let version = schema::user_version(&conn)?;
    let tables: i64 = conn.query_row(
        "SELECT COUNT(*) FROM sqlite_master WHERE type = 'table' AND name IN ('events', 'cameras', 'watchlist')",
        [],
        |r| r.get(0),
    )?;
    if version < 1 || tables != 3 {
        return Err(StoreError::invalid("the backup is not a database of this server").into());
    }
    if version > SCHEMA_VERSION {
        return Err(StoreError::SchemaTooNew { found: version, supported: SCHEMA_VERSION }.into());
    }
    Ok(())
}

/// Fails with the first problem of a damaged database.
fn check_healthy(conn: &Connection) -> anyhow::Result<()> {
    match problems(conn)?.first() {
        Some(problem) => Err(StoreError::invalid(format!("the backup is damaged: {problem}")).into()),
        None => Ok(()),
    }
}

/// Everything SQLite finds wrong with a database; empty = healthy.
fn problems(conn: &Connection) -> anyhow::Result<Vec<String>> {
    let mut found = Vec::new();
    let mut check = || -> rusqlite::Result<()> {
        let mut st = conn.prepare(&format!("PRAGMA integrity_check({MAX_PROBLEMS})"))?;
        let mut rows = st.query([])?;
        while let Some(row) = rows.next()? {
            let line: String = row.get(0)?;
            if line != "ok" {
                found.push(line);
            }
        }
        let mut st = conn.prepare("PRAGMA foreign_key_check")?;
        let mut rows = st.query([])?;
        while let Some(row) = rows.next()?
            && found.len() < MAX_PROBLEMS
        {
            let (table, parent): (String, String) = (row.get(0)?, row.get(2)?);
            found.push(format!("a row of {table} refers to a missing row of {parent}"));
        }
        Ok(())
    };
    match check() {
        Ok(()) => {}
        // Too damaged to be read to the end: that is the result, not a failure of the check.
        Err(e) if is_damage_code(&e) => found.push(e.to_string()),
        Err(e) => return Err(e.into()),
    }
    Ok(found)
}

fn is_damage_code(e: &rusqlite::Error) -> bool {
    matches!(e.sqlite_error_code(), Some(ErrorCode::DatabaseCorrupt | ErrorCode::NotADatabase))
}

/// Whether `e` says that a database is damaged (and not, for example, that it is locked or
/// the disk is full).
fn is_damage(e: &anyhow::Error) -> bool {
    e.downcast_ref::<rusqlite::Error>().is_some_and(is_damage_code)
        || matches!(e.downcast_ref::<StoreError>(), Some(StoreError::InvalidInput(_)))
}

/// Opens an existing database without setting it up or creating one.
fn open_existing(path: &Path) -> anyhow::Result<Connection> {
    let conn = Connection::open_with_flags(path, OpenFlags::SQLITE_OPEN_READ_WRITE | OpenFlags::SQLITE_OPEN_NO_MUTEX)
        .with_context(|| format!("opening database {}", path.display()))?;
    conn.busy_timeout(BUSY_TIMEOUT)?;
    Ok(conn)
}

/// `path` with `suffix` appended to its file name.
fn sibling(path: &Path, suffix: &str) -> PathBuf {
    let mut name = path.as_os_str().to_owned();
    name.push(suffix);
    PathBuf::from(name)
}

fn is_memory(db: &Path) -> bool {
    db.as_os_str() == ":memory:"
}

/// Size of a file; `0` when it does not exist.
fn file_size(path: &Path) -> u64 {
    fs::metadata(path).map_or(0, |m| m.len())
}

/// Flushes a finished file to the disk.
fn sync_file(path: &Path) -> io::Result<()> {
    OpenOptions::new().read(true).write(true).open(path)?.sync_all()
}

fn remove_if_present(path: &Path) -> io::Result<()> {
    match fs::remove_file(path) {
        Err(e) if e.kind() != io::ErrorKind::NotFound => Err(e),
        _ => Ok(()),
    }
}

/// Deletes a database file that nobody uses, with its log files.
fn remove_database(path: &Path) -> io::Result<()> {
    remove_if_present(path)?;
    for suffix in ["-wal", "-shm", "-journal"] {
        remove_if_present(&sibling(path, suffix))?;
    }
    Ok(())
}

/// An absolute path for people (without the `\\?\` that Windows puts before resolved paths).
fn shown_path(path: &Path) -> String {
    if is_memory(path) {
        return path.display().to_string();
    }
    let text = std::path::absolute(path).unwrap_or_else(|_| path.to_owned()).display().to_string();
    if let Some(share) = text.strip_prefix(r"\\?\UNC\") {
        return format!(r"\\{share}");
    }
    match text.strip_prefix(r"\\?\") {
        Some(plain) => plain.to_owned(),
        None => text,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn backup_names_are_checked_exactly() {
        let ms = |s: &str| DateTime::parse_from_rfc3339(s).expect("time").timestamp_millis();
        let at = ms("2026-12-23T04:05:06Z");
        assert_eq!(parse_backup_name("anpr-20261223-040506.db"), Some((at, "")));
        assert_eq!(parse_backup_name("anpr-20261223-040506-auto.db"), Some((at, "auto")));
        assert_eq!(parse_backup_name("anpr-20261223-040506-before-restore.db"), Some((at, "before-restore")));
        let time = DateTime::from_timestamp_millis(at).expect("time");
        for label in [None, Some(LABEL_AUTOMATIC), Some(LABEL_REPLACED), Some(LABEL_DAMAGED)] {
            assert_eq!(parse_backup_name(&backup_name(time, label)), Some((at, label.unwrap_or(""))));
        }
        for bad in [
            "",
            "anpr.db",
            "../anpr.db",
            "..\\anpr.db",
            "anpr-20261223-040506",
            "anpr-20261223-040506.db ",
            "anpr-20261223-040506.db.",
            "anpr-20261223-040506.db:x",
            "anpr-20261223-040506.db-wal",
            "ANPR-20261223-040506.db",
            "anpr-20261223-040506.DB",
            "anpr-20261223-040506-.db",
            "anpr-20261223-040506-Auto.db",
            "anpr-20261223-040506-../x.db",
            "anpr-20261223-040506-a/b.db",
            "anpr-20261223-040506-a\\b.db",
            "anpr-20261223-040506-a.b.db",
            "anpr-20261223-040506auto.db",
            "anpr-20261323-040506.db",
            "anpr-20261223-246060.db",
            "anpr-2026122-0405061.db",
            "anpr-+0261223-040506.db",
            "anpr-20261223-04050\u{e9}.db",
            "/anpr-20261223-040506.db",
            "C:\\anpr-20261223-040506.db",
            "anpr-20261223-040506-aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa.db",
        ] {
            assert_eq!(parse_backup_name(bad), None, "{bad:?}");
        }
    }

    #[test]
    fn shown_paths_have_no_device_prefix() {
        if cfg!(windows) {
            assert_eq!(shown_path(Path::new(r"\\?\C:\anpr\data")), r"C:\anpr\data");
            assert_eq!(shown_path(Path::new(r"\\?\UNC\nas\anpr")), r"\\nas\anpr");
        }
        assert!(Path::new(&shown_path(Path::new("data"))).is_absolute());
        assert_eq!(shown_path(Path::new(":memory:")), ":memory:");
    }
}
