//! Connection setup and schema migrations.
//!
//! The schema version is kept in `PRAGMA user_version`. Migrations only move forward:
//! each one runs in its own `IMMEDIATE` transaction together with the version bump, so
//! a crash leaves the database at the previous version, and two processes opening the
//! same file at once cannot apply a step twice (the version is re-read under the write
//! lock). A database written by a newer build is refused instead of being modified.

use std::path::Path;
use std::time::Duration;

use anyhow::Context;
use rusqlite::{Connection, OpenFlags, TransactionBehavior};

use crate::error::StoreError;

/// How long a statement waits for a lock held by another connection before failing.
const BUSY_TIMEOUT: Duration = Duration::from_secs(5);
/// Prepared statements kept per read connection (event pages vary with the filters).
const READER_STATEMENT_CACHE: usize = 64;

/// SQL expression for an event's plate status: `extra.plate_status` as text, `NULL` when
/// absent or when `extra` is not valid JSON (the `json_valid` guard keeps a malformed
/// `extra` from failing the insert). The `idx_events_stats` index and the statistics
/// query must spell it identically, so SQLite reads the value from the index instead of
/// parsing `extra` for every row; this macro is the single definition.
macro_rules! plate_status_sql {
    () => {
        "(CASE WHEN json_valid(extra) THEN CAST(json_extract(extra, '$.plate_status') AS TEXT) END)"
    };
}
pub(crate) use plate_status_sql;

/// One forward migration step.
struct Migration {
    /// Schema version after this step.
    version: i64,
    /// Human description, logged when applied.
    description: &'static str,
    /// SQL executed in the migration transaction.
    sql: &'static str,
}

/// Version 1: events, watch list, cameras and the webhook outbox.
const V1: &str = r"
CREATE TABLE IF NOT EXISTS events (
    seq                INTEGER PRIMARY KEY AUTOINCREMENT,
    id                 TEXT    NOT NULL UNIQUE,
    camera_id          TEXT    NOT NULL,
    source             TEXT    NOT NULL DEFAULT '',
    ts_ms              INTEGER NOT NULL,
    ts                 TEXT    NOT NULL,
    plate_text         TEXT,
    plate_raw          TEXT,
    plate_conf         REAL,
    plate_valid        INTEGER NOT NULL DEFAULT 0,
    plate_format       TEXT,
    state_code         TEXT,
    vehicle_type       TEXT    NOT NULL DEFAULT 'unknown',
    vehicle_type_conf  REAL,
    vehicle_color      TEXT,
    vehicle_color_conf REAL,
    direction          TEXT,
    votes              INTEGER NOT NULL DEFAULT 0,
    reads              INTEGER NOT NULL DEFAULT 0,
    vehicle_bbox       TEXT,
    plate_bbox         TEXT,
    image_w            INTEGER NOT NULL DEFAULT 0,
    image_h            INTEGER NOT NULL DEFAULT 0,
    full_image         TEXT,
    annotated_image    TEXT,
    plate_image        TEXT,
    vehicle_image      TEXT,
    watchlist_hits     TEXT    NOT NULL DEFAULT '[]',
    hit_count          INTEGER NOT NULL DEFAULT 0,
    extra              TEXT    NOT NULL DEFAULT 'null',
    created_ms         INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_events_ts        ON events (ts_ms);
CREATE INDEX IF NOT EXISTS idx_events_camera_ts ON events (camera_id, ts_ms);
CREATE INDEX IF NOT EXISTS idx_events_plate     ON events (plate_text);

CREATE TABLE IF NOT EXISTS watchlist (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    plate      TEXT    NOT NULL,
    list       TEXT    NOT NULL,
    label      TEXT,
    notes      TEXT,
    fuzzy      INTEGER NOT NULL DEFAULT 1,
    created_ms INTEGER NOT NULL,
    expires_ms INTEGER,
    UNIQUE (plate, list)
);

CREATE TABLE IF NOT EXISTS cameras (
    id         TEXT    PRIMARY KEY NOT NULL,
    name       TEXT    NOT NULL,
    config     TEXT    NOT NULL,
    enabled    INTEGER NOT NULL DEFAULT 1,
    created_ms INTEGER NOT NULL,
    updated_ms INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS webhook_outbox (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    delivery_id     TEXT    NOT NULL UNIQUE,
    endpoint_url    TEXT    NOT NULL,
    event_kind      TEXT    NOT NULL,
    camera_id       TEXT    NOT NULL,
    body            TEXT    NOT NULL,
    status          TEXT    NOT NULL DEFAULT 'pending'
                            CHECK (status IN ('pending', 'delivered', 'dead')),
    attempts        INTEGER NOT NULL DEFAULT 0,
    next_attempt_ms INTEGER NOT NULL,
    created_ms      INTEGER NOT NULL,
    updated_ms      INTEGER NOT NULL,
    delivered_ms    INTEGER,
    last_status     INTEGER,
    last_error      TEXT
);
CREATE INDEX IF NOT EXISTS idx_outbox_due     ON webhook_outbox (status, endpoint_url, next_attempt_ms);
CREATE INDEX IF NOT EXISTS idx_outbox_created ON webhook_outbox (created_ms);
";

/// Version 2: indexes for paging one camera newest first (`idx_events_camera_seq`) and
/// a covering index for [`Store::stats`](crate::Store::stats) (`idx_events_stats`, which
/// also holds the plate status taken from `extra`). Building indexes never rewrites
/// event rows, so upgrading a large database stays cheap.
const V2: &str = concat!(
    "CREATE INDEX IF NOT EXISTS idx_events_camera_seq ON events (camera_id, seq);\n",
    "CREATE INDEX IF NOT EXISTS idx_events_stats ON events (ts_ms, camera_id, vehicle_type, \
     vehicle_color, ",
    plate_status_sql!(),
    ", plate_valid, hit_count, plate_text);\n",
);

/// Version 3: the companies that use the API (with keys and daily usage), webhooks added
/// at run time, settings changed in the dashboard, and an owner on watch list entries.
/// The watch list is rebuilt because its inline `UNIQUE (plate, list)` cannot be changed;
/// ids and the id counter are kept, so a removed id is never given out again.
const V3: &str = r"
CREATE TABLE IF NOT EXISTS companies (
    id                  TEXT    PRIMARY KEY NOT NULL,
    name                TEXT    NOT NULL,
    contact             TEXT    NOT NULL DEFAULT '',
    enabled             INTEGER NOT NULL DEFAULT 1,
    requests_per_minute INTEGER NOT NULL DEFAULT 0,
    images_per_day      INTEGER NOT NULL DEFAULT 0,
    max_cameras         INTEGER NOT NULL DEFAULT 0,
    allow_lan           INTEGER NOT NULL DEFAULT 0,
    expires_ms          INTEGER,
    created_ms          INTEGER NOT NULL,
    updated_ms          INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS api_keys (
    id           TEXT    PRIMARY KEY NOT NULL,
    company_id   TEXT    NOT NULL REFERENCES companies (id) ON DELETE CASCADE,
    name         TEXT    NOT NULL,
    key_hash     TEXT    NOT NULL UNIQUE,
    hint         TEXT    NOT NULL,
    created_ms   INTEGER NOT NULL,
    last_used_ms INTEGER
);
CREATE INDEX IF NOT EXISTS idx_api_keys_company ON api_keys (company_id);

CREATE TABLE IF NOT EXISTS company_usage (
    company_id TEXT    NOT NULL,
    day        TEXT    NOT NULL,
    requests   INTEGER NOT NULL DEFAULT 0,
    images     INTEGER NOT NULL DEFAULT 0,
    plates     INTEGER NOT NULL DEFAULT 0,
    errors     INTEGER NOT NULL DEFAULT 0,
    busy_ms    INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (company_id, day)
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS webhooks (
    id         TEXT    PRIMARY KEY NOT NULL,
    owner      TEXT    NOT NULL DEFAULT '',
    url        TEXT    NOT NULL,
    config     TEXT    NOT NULL,
    created_ms INTEGER NOT NULL,
    updated_ms INTEGER NOT NULL,
    UNIQUE (owner, url)
);

CREATE TABLE IF NOT EXISTS settings (
    key        TEXT    PRIMARY KEY NOT NULL,
    value      TEXT    NOT NULL,
    updated_ms INTEGER NOT NULL
);

CREATE TABLE watchlist_v3 (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    owner      TEXT    NOT NULL DEFAULT '',
    plate      TEXT    NOT NULL,
    list       TEXT    NOT NULL,
    label      TEXT,
    notes      TEXT,
    fuzzy      INTEGER NOT NULL DEFAULT 1,
    created_ms INTEGER NOT NULL,
    expires_ms INTEGER,
    UNIQUE (owner, plate, list)
);
INSERT INTO watchlist_v3 (id, owner, plate, list, label, notes, fuzzy, created_ms, expires_ms)
    SELECT id, '', plate, list, label, notes, fuzzy, created_ms, expires_ms FROM watchlist ORDER BY id;
DELETE FROM sqlite_sequence WHERE name = 'watchlist_v3';
INSERT INTO sqlite_sequence (name, seq) SELECT 'watchlist_v3', seq FROM sqlite_sequence WHERE name = 'watchlist';
DROP TABLE watchlist;
ALTER TABLE watchlist_v3 RENAME TO watchlist;
";

/// Last vehicle number given out per camera; created here and before a backup is restored.
pub(crate) const VEHICLE_NUMBERS: &str = "CREATE TABLE IF NOT EXISTS vehicle_numbers (camera_id TEXT PRIMARY KEY NOT NULL, last INTEGER NOT NULL) WITHOUT ROWID;";

/// Version 4: the last vehicle number (`extra.track_id`) of every camera, so that numbers go on
/// after a restart and are never used twice, even when old events have been deleted.
const V4: &str = r"
CREATE TABLE IF NOT EXISTS vehicle_numbers (camera_id TEXT PRIMARY KEY NOT NULL, last INTEGER NOT NULL) WITHOUT ROWID;
INSERT INTO vehicle_numbers (camera_id, last)
    SELECT camera_id, MAX(n) FROM (SELECT camera_id,
        CASE WHEN json_valid(extra) AND json_type(extra) = 'object' THEN CAST(json_extract(extra, '$.track_id') AS INTEGER) END AS n FROM events)
    WHERE n > 0 GROUP BY camera_id
    ON CONFLICT (camera_id) DO UPDATE SET last = MAX(last, excluded.last);
CREATE TRIGGER IF NOT EXISTS events_vehicle_number AFTER INSERT ON events
WHEN CASE WHEN json_valid(NEW.extra) THEN json_type(NEW.extra, '$.track_id') = 'integer' END
BEGIN
    INSERT INTO vehicle_numbers (camera_id, last) VALUES (NEW.camera_id, json_extract(NEW.extra, '$.track_id'))
    ON CONFLICT (camera_id) DO UPDATE SET last = MAX(last, excluded.last);
END;
";

/// All migrations, in order; `MIGRATIONS[i].version == i + 1`.
const MIGRATIONS: &[Migration] = &[
    Migration { version: 1, description: "events, watch list, cameras, webhook outbox", sql: V1 },
    Migration { version: 2, description: "event paging and statistics indexes", sql: V2 },
    Migration { version: 3, description: "companies, API keys, usage, stored webhooks, settings", sql: V3 },
    Migration { version: 4, description: "vehicle numbers that go on after a restart", sql: V4 },
];

/// Newest schema version this build creates and understands (`PRAGMA user_version`).
pub const SCHEMA_VERSION: i64 = MIGRATIONS.len() as i64;

/// Opens (creating when missing) the database, configures the connection and migrates
/// the schema to [`SCHEMA_VERSION`].
///
/// Returns the connection and whether the database runs in WAL mode (only then can
/// extra read connections work alongside it, see [`open_reader`]).
pub(crate) fn open(path: &Path) -> anyhow::Result<(Connection, bool)> {
    let mut conn = Connection::open(path)
        .with_context(|| format!("opening database {}", path.display()))?;
    let wal = configure(&conn).with_context(|| format!("configuring database {}", path.display()))?;
    migrate(&mut conn).with_context(|| format!("migrating database {}", path.display()))?;
    Ok((conn, wal))
}

/// Opens an extra connection for queries on a database that [`open`] already set up in
/// WAL mode. It refuses writes (`query_only`), so a bug can never write through it, and
/// in WAL mode its reads neither block nor wait for the writing connection.
pub(crate) fn open_reader(path: &Path) -> anyhow::Result<Connection> {
    let flags = OpenFlags::SQLITE_OPEN_READ_WRITE | OpenFlags::SQLITE_OPEN_NO_MUTEX | OpenFlags::SQLITE_OPEN_URI;
    let conn = Connection::open_with_flags(path, flags)
        .with_context(|| format!("opening read connection to {}", path.display()))?;
    conn.busy_timeout(BUSY_TIMEOUT)?;
    conn.execute_batch("PRAGMA query_only = ON; PRAGMA temp_store = MEMORY;")?;
    conn.set_prepared_statement_cache_capacity(READER_STATEMENT_CACHE);
    Ok(conn)
}

/// Connection pragmas: WAL journal, busy timeout, durability and housekeeping settings.
/// Returns whether WAL mode is active.
fn configure(conn: &Connection) -> anyhow::Result<bool> {
    conn.busy_timeout(BUSY_TIMEOUT)?;
    // Only takes effect while the database has no tables (i.e. when it is created), so
    // retention can hand freed pages back to the file system; a no-op afterwards.
    conn.execute_batch("PRAGMA auto_vacuum = INCREMENTAL;")?;
    let mode: String =
        conn.pragma_update_and_check(None, "journal_mode", "WAL", |row| row.get(0))?;
    let wal = mode.eq_ignore_ascii_case("wal");
    if !wal {
        // In-memory databases report "memory"; anything else means the file system
        // refused WAL (e.g. some network shares) and concurrency will be reduced.
        if mode.eq_ignore_ascii_case("memory") {
            tracing::debug!("in-memory database: WAL journal not available");
        } else {
            tracing::warn!(journal_mode = %mode, "WAL journal mode unavailable; using {mode}");
        }
    }
    // FULL: what is committed is on the disk. With less, a power cut could take back events
    // a client has already fetched, and their numbers would be given out a second time.
    conn.execute_batch(
        "PRAGMA synchronous = FULL;
         PRAGMA foreign_keys = ON;
         PRAGMA temp_store = MEMORY;
         PRAGMA journal_size_limit = 67108864;",
    )?;
    Ok(wal)
}

/// Current `PRAGMA user_version`.
pub(crate) fn user_version(conn: &Connection) -> anyhow::Result<i64> {
    Ok(conn.pragma_query_value(None, "user_version", |row| row.get(0))?)
}

/// Applies every pending migration, one transaction per step.
fn migrate(conn: &mut Connection) -> anyhow::Result<()> {
    loop {
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let current = user_version(&tx)?;
        if current < 0 {
            return Err(StoreError::InvalidSchemaVersion(current).into());
        }
        if current > SCHEMA_VERSION {
            return Err(StoreError::SchemaTooNew { found: current, supported: SCHEMA_VERSION }.into());
        }
        let Some(step) = MIGRATIONS.iter().find(|m| m.version == current + 1) else {
            tx.commit()?;
            return Ok(());
        };
        tx.execute_batch(step.sql)
            .with_context(|| format!("applying schema migration {}", step.version))?;
        tx.pragma_update(None, "user_version", step.version)?;
        tx.commit()?;
        tracing::info!(version = step.version, "applied schema migration: {}", step.description);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn migrations_are_contiguous() {
        for (i, m) in MIGRATIONS.iter().enumerate() {
            assert_eq!(m.version, i as i64 + 1, "migration {} out of order", m.description);
        }
        assert_eq!(SCHEMA_VERSION, MIGRATIONS.len() as i64);
    }

    #[test]
    fn in_memory_database_migrates_and_is_idempotent() {
        let mut conn = Connection::open_in_memory().expect("in-memory db");
        configure(&conn).expect("configure");
        migrate(&mut conn).expect("first migration");
        assert_eq!(user_version(&conn).expect("version"), SCHEMA_VERSION);
        migrate(&mut conn).expect("second run is a no-op");
        assert_eq!(user_version(&conn).expect("version"), SCHEMA_VERSION);
        let tables: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM sqlite_master WHERE type = 'table' AND name IN \
                 ('events', 'watchlist', 'cameras', 'webhook_outbox')",
                [],
                |r| r.get(0),
            )
            .expect("count tables");
        assert_eq!(tables, 4);
    }

    #[test]
    fn version_one_databases_are_upgraded_in_place() {
        let mut conn = Connection::open_in_memory().expect("in-memory db");
        conn.execute_batch(V1).expect("version 1 schema");
        conn.pragma_update(None, "user_version", 1).expect("set version");
        conn.execute(
            "INSERT INTO events (id, camera_id, ts_ms, ts, extra, created_ms) \
             VALUES ('a', 'gate1', 5, 'x', '{\"plate_status\":\"confirmed\"}', 5), \
                    ('b', 'gate1', 6, 'x', 'not json', 6)",
            [],
        )
        .expect("version 1 rows");
        migrate(&mut conn).expect("upgrade");
        assert_eq!(user_version(&conn).expect("version"), SCHEMA_VERSION);
        let indexes: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM sqlite_master WHERE type = 'index' AND name IN \
                 ('idx_events_camera_seq', 'idx_events_stats')",
                [],
                |r| r.get(0),
            )
            .expect("count indexes");
        assert_eq!(indexes, 2);
        // Existing rows are indexed, a malformed `extra` included, and new ones still insert.
        let statuses: Vec<Option<String>> = conn
            .prepare(concat!("SELECT ", plate_status_sql!(), " FROM events INDEXED BY idx_events_stats ORDER BY ts_ms"))
            .expect("prepare")
            .query_map([], |r| r.get(0))
            .expect("query")
            .collect::<Result<_, _>>()
            .expect("rows");
        assert_eq!(statuses, [Some("confirmed".to_owned()), None]);
        conn.execute("INSERT INTO events (id, camera_id, ts_ms, ts, extra, created_ms) VALUES ('c', 'g', 7, 'x', '{', 7)", [])
            .expect("malformed extra does not fail the insert");
    }

    #[test]
    fn version_two_databases_keep_their_watch_list_and_its_counter() {
        let mut conn = Connection::open_in_memory().expect("in-memory db");
        configure(&conn).expect("configure");
        conn.execute_batch(V1).expect("version 1 schema");
        conn.execute_batch(V2).expect("version 2 schema");
        conn.pragma_update(None, "user_version", 2).expect("set version");
        conn.execute_batch(
            "INSERT INTO events (id, camera_id, ts_ms, ts, created_ms) VALUES ('a', 'gate1', 5, 'x', 5);
             INSERT INTO cameras (id, name, config, created_ms, updated_ms) VALUES ('gate1', 'Gate', '{}', 1, 1);
             INSERT INTO watchlist (plate, list, label, notes, fuzzy, created_ms, expires_ms) VALUES
                 ('KA05MN1234', 'blacklist', 'stolen', 'note', 0, 11, 99),
                 ('KA05MN1234', 'whitelist', NULL, NULL, 1, 12, NULL),
                 ('MH12DE1433', 'blacklist', NULL, NULL, 1, 13, NULL),
                 ('DL3CAB1234', 'blacklist', NULL, NULL, 1, 14, NULL);
             DELETE FROM watchlist WHERE id IN (2, 4);",
        )
        .expect("version 2 rows");
        migrate(&mut conn).expect("upgrade");
        assert_eq!(user_version(&conn).expect("version"), SCHEMA_VERSION);

        type WatchRow = (i64, String, String, String, Option<String>, Option<String>, i64, i64, Option<i64>);
        let rows: Vec<WatchRow> = conn
            .prepare("SELECT id, owner, plate, list, label, notes, fuzzy, created_ms, expires_ms FROM watchlist ORDER BY id")
            .expect("prepare")
            .query_map([], |r| {
                Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?, r.get(5)?, r.get(6)?, r.get(7)?, r.get(8)?))
            })
            .expect("query")
            .collect::<Result<_, _>>()
            .expect("rows");
        assert_eq!(
            rows,
            [
                (1, "".into(), "KA05MN1234".into(), "blacklist".into(), Some("stolen".into()), Some("note".into()), 0, 11, Some(99)),
                (3, "".into(), "MH12DE1433".into(), "blacklist".into(), None, None, 1, 13, None),
            ]
        );
        // The removed id 4 is not given out again.
        let id: i64 = conn
            .query_row(
                "INSERT INTO watchlist (plate, list, created_ms) VALUES ('TN09ZZ0001', 'blacklist', 1) RETURNING id",
                [],
                |r| r.get(0),
            )
            .expect("insert");
        assert_eq!(id, 5);
        let events: i64 = conn.query_row("SELECT COUNT(*) FROM events", [], |r| r.get(0)).expect("events");
        let leftovers: i64 = conn
            .query_row("SELECT COUNT(*) FROM sqlite_sequence WHERE name = 'watchlist_v3'", [], |r| r.get(0))
            .expect("sequence");
        assert_eq!((events, leftovers), (1, 0));
    }

    #[test]
    fn newer_or_invalid_versions_are_refused() {
        let mut conn = Connection::open_in_memory().expect("in-memory db");
        conn.pragma_update(None, "user_version", SCHEMA_VERSION + 5).expect("set version");
        let err = migrate(&mut conn).expect_err("newer schema must be refused");
        assert_eq!(
            err.downcast_ref::<StoreError>(),
            Some(&StoreError::SchemaTooNew { found: SCHEMA_VERSION + 5, supported: SCHEMA_VERSION })
        );
        conn.pragma_update(None, "user_version", -3).expect("set version");
        let err = migrate(&mut conn).expect_err("negative schema must be refused");
        assert_eq!(err.downcast_ref::<StoreError>(), Some(&StoreError::InvalidSchemaVersion(-3)));
    }

    #[test]
    fn vehicle_numbers_are_taken_over_and_kept() {
        let mut conn = Connection::open_in_memory().expect("in-memory db");
        for sql in [V1, V2, V3] {
            conn.execute_batch(sql).expect("version 3 schema");
        }
        conn.pragma_update(None, "user_version", 3).expect("set version");
        let add = |conn: &Connection, id: &str, cam: &str, extra: &str| {
            conn.execute("INSERT INTO events (id, camera_id, ts_ms, ts, extra, created_ms) VALUES (?1, ?2, 5, 'x', ?3, 5)", [id, cam, extra])
                .expect("event");
        };
        for (id, cam, extra) in [("a", "g1", r#"{"track_id":41}"#), ("b", "g1", r#"{"track_id":7}"#), ("c", "g2", "null"), ("d", "g2", "{bad"), ("e", "g3", "[1]")] {
            add(&conn, id, cam, extra);
        }
        migrate(&mut conn).expect("upgrade");
        let last = |conn: &Connection, cam: &str| {
            conn.query_row("SELECT last FROM vehicle_numbers WHERE camera_id = ?1", [cam], |r| r.get::<_, i64>(0)).ok()
        };
        assert_eq!((last(&conn, "g1"), last(&conn, "g2"), last(&conn, "g3")), (Some(41), None, None));
        for (id, cam, extra) in [("f", "g1", r#"{"track_id":42}"#), ("g", "g1", r#"{"track_id":40}"#), ("h", "g2", "{bad"), ("i", "g2", r#"{"track_id":null}"#), ("j", "g3", r#"{"track_id":1}"#)] {
            add(&conn, id, cam, extra);
        }
        conn.execute("DELETE FROM events", []).expect("clean-up");
        assert_eq!((last(&conn, "g1"), last(&conn, "g2"), last(&conn, "g3")), (Some(42), None, Some(1)));
    }
}
