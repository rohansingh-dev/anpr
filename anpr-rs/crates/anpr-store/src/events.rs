//! Vehicle events: insert, lookup, search and aggregate statistics.
//!
//! Queries run on the store's read connections (see [`Store`]), so they never hold up
//! event ingestion. Pages are newest first (descending `seq`), or oldest first when polling
//! with `after_seq`; how SQLite reaches them is chosen per query (see [`Access`]) so that a
//! page costs about the page size, not the number of events in the camera or the time range.
//! Queries for the cameras of one company (`camera_prefix`) read only those cameras.

use std::borrow::Cow;
use std::cmp::Reverse;
use std::collections::HashMap;

use anyhow::Context;
use chrono::SecondsFormat;
use rusqlite::types::{Value as SqlValue, ValueRef};
use rusqlite::{Connection, OptionalExtension, Row, params, params_from_iter};
use serde_json::{Map, Value, json};

use crate::error::StoreError;
use crate::evidence::{MAX_TS_MS, utc_datetime, validate_relative};
use crate::model::{EventQuery, EventRecord, WatchHit};
use crate::schema::plate_status_sql;
use crate::store::{Store, now_ms, to_u32};

/// Largest OCR-aware distance ([`anpr_plate::ocr_distance`]) at which a fuzzy event
/// search or a fuzzy watch list entry matches: one arbitrary edit, or up to three
/// confusable-glyph substitutions.
pub const FUZZY_MAX_DISTANCE: f32 = 1.0;

/// Longest accepted event id.
const MAX_EVENT_ID_LEN: usize = 128;
/// One hour in milliseconds.
const HOUR_MS: i64 = 3_600_000;
/// `by_hour` is zero-filled up to this many buckets (about three months).
const MAX_ZERO_FILLED_HOURS: i64 = 24 * 93;
/// Entries in `top_plates`.
const TOP_PLATES: usize = 10;
/// An index that yields the rows of a plate or time condition is used for a page only
/// when it yields fewer rows than this: SQLite has to read and sort all of them to find
/// the newest. Above it, walking `seq` downward and checking each row is cheaper, as it
/// stops as soon as the page is full.
const INDEX_ROWS_CAP: i64 = 2_000;
/// A fuzzy search over the cameras of a prefix takes its candidate plates from their own
/// events when there are fewer than this; above it, scanning the plate index is cheaper.
const OWN_PLATES_CAP: i64 = 20_000;

/// Columns read by [`event_from_row`], in order.
const EVENT_COLUMNS: &str = "seq, id, camera_id, source, ts_ms, ts, plate_text, plate_raw, \
     plate_conf, plate_valid, plate_format, state_code, vehicle_type, vehicle_type_conf, \
     vehicle_color, vehicle_color_conf, direction, votes, reads, vehicle_bbox, plate_bbox, \
     image_w, image_h, full_image, annotated_image, plate_image, vehicle_image, \
     watchlist_hits, extra";

const INSERT_EVENT: &str = "INSERT INTO events (id, camera_id, source, ts_ms, ts, plate_text, \
     plate_raw, plate_conf, plate_valid, plate_format, state_code, vehicle_type, \
     vehicle_type_conf, vehicle_color, vehicle_color_conf, direction, votes, reads, \
     vehicle_bbox, plate_bbox, image_w, image_h, full_image, annotated_image, plate_image, \
     vehicle_image, watchlist_hits, hit_count, extra, created_ms) VALUES (?1, ?2, ?3, ?4, ?5, \
     ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?17, ?18, ?19, ?20, ?21, ?22, ?23, \
     ?24, ?25, ?26, ?27, ?28, ?29, ?30)";

/// Every statistic comes from this one pass, which reads only the covering index
/// `idx_events_stats` (the plate status included, so `extra` is never parsed).
const STATS_SQL: &str = concat!(
    "SELECT camera_id, vehicle_type, vehicle_color, ",
    plate_status_sql!(),
    ", ts_ms, plate_text, plate_valid, hit_count FROM events WHERE ts_ms >= ?1 AND ts_ms <= ?2"
);

/// The same columns for one camera, read from its events: for a prefix with few events,
/// where the pass of [`STATS_SQL`] would mostly read the events of others.
const STATS_CAMERA_SQL: &str = concat!(
    "SELECT camera_id, vehicle_type, vehicle_color, ",
    plate_status_sql!(),
    ", ts_ms, plate_text, plate_valid, hit_count FROM events INDEXED BY idx_events_camera_ts \
     WHERE camera_id = ?1 AND ts_ms >= ?2 AND ts_ms <= ?3"
);

/// Condition of `confirmed_only`.
const CONFIRMED_SQL: &str = concat!(" AND ", plate_status_sql!(), " = 'confirmed'");

/// Condition of polling: a vehicle still in view is not finished (see
/// [`Store::replace_event_for`]); it gets a new, higher `seq` when it is.
const FINISHED_SQL: &str = " AND json_extract(extra, '$.in_view') IS NULL";

/// Distinct stored plates of a length a fuzzy search can match (covering scan of
/// `idx_events_plate`).
const FUZZY_CANDIDATES_SQL: &str = "SELECT DISTINCT plate_text FROM events \
     WHERE plate_text IS NOT NULL AND length(plate_text) BETWEEN ?1 AND ?2";

/// The same for the events of one camera.
const FUZZY_CAMERA_CANDIDATES_SQL: &str = "SELECT DISTINCT plate_text FROM events \
     INDEXED BY idx_events_camera_seq \
     WHERE camera_id = ?3 AND +plate_text IS NOT NULL AND length(plate_text) BETWEEN ?1 AND ?2";

impl Store {
    /// Stores an event.
    ///
    /// Before writing, the record is completed in place: an empty `id` becomes
    /// `evt_<uuid>`, a `ts_ms <= 0` becomes the current time, `ts` is set from `ts_ms`,
    /// `plate_text` is normalised (empty → `None`), an empty `vehicle_type` becomes
    /// `unknown`, and `watchlist_hits` is replaced by the result of
    /// [`Store::watch_check`] on the plate. On success `seq` holds the assigned sequence
    /// number.
    ///
    /// Errors: [`StoreError::DuplicateEvent`] when the id exists, and
    /// [`StoreError::InvalidInput`] for an over-long id, a timestamp beyond year 9999 or
    /// an image path that is not a safe relative evidence path.
    pub fn insert_event(&self, ev: &mut EventRecord) -> anyhow::Result<()> {
        self.insert_checked("", ev)
    }

    /// [`insert_event`](Self::insert_event) with the watch list of `owner`.
    pub(crate) fn insert_checked(&self, owner: &str, ev: &mut EventRecord) -> anyhow::Result<()> {
        self.write_event(owner, ev, false)
    }

    /// Stores what is now known about a vehicle in place of the event with the same id, if
    /// there is one. The event gets the next `seq`; pictures no longer used are deleted.
    pub fn replace_event_for(&self, owner: &str, ev: &mut EventRecord) -> anyhow::Result<()> {
        let old = self.get_event(&ev.id)?;
        self.write_event(owner, ev, true)?;
        if let Some(mut old) = old {
            let used = [&ev.full_image, &ev.annotated_image, &ev.plate_image, &ev.vehicle_image];
            for path in [&mut old.full_image, &mut old.annotated_image, &mut old.plate_image, &mut old.vehicle_image] {
                if path.is_some() && used.contains(&&*path) {
                    *path = None;
                }
            }
            self.discard_pictures(&old);
        }
        Ok(())
    }

    /// Removes an event and its pictures; `false` when there is none with this id.
    pub fn remove_event(&self, id: &str) -> anyhow::Result<bool> {
        let Some(old) = self.get_event(id)? else { return Ok(false) };
        self.conn.lock().execute("DELETE FROM events WHERE id = ?1", [id])?;
        self.discard_pictures(&old);
        Ok(true)
    }

    /// Finishes the events of vehicles that were in view when the server stopped without
    /// ending them; to be called before the cameras start. Returns how many there were.
    pub fn finish_events_in_view(&self) -> anyhow::Result<usize> {
        let mut conn = self.conn.lock();
        let tx = conn.transaction()?;
        let open: Vec<i64> = tx
            .prepare("SELECT seq FROM (SELECT seq, extra FROM events ORDER BY seq DESC LIMIT 5000) WHERE json_extract(extra, '$.in_view') IS NOT NULL ORDER BY seq")?
            .query_map([], |r| r.get(0))?
            .collect::<rusqlite::Result<_>>()?;
        for seq in &open {
            let mut ev = tx.query_row(&format!("SELECT {EVENT_COLUMNS} FROM events WHERE seq = ?1"), [seq], event_from_row)?;
            if let Some(extra) = ev.extra.as_object_mut() {
                extra.remove("in_view");
            }
            tx.execute("DELETE FROM events WHERE seq = ?1", [seq])?;
            insert_row(&tx, &ev)?;
        }
        tx.commit()?;
        Ok(open.len())
    }

    fn write_event(&self, owner: &str, ev: &mut EventRecord, replace: bool) -> anyhow::Result<()> {
        prepare_event(ev, now_ms())?;
        ev.watchlist_hits = match ev.plate_text.as_deref() {
            Some(plate) => self.watch_check_for(owner, plate)?,
            None => Vec::new(),
        };
        let mut conn = self.conn.lock();
        let tx = conn.transaction()?;
        if replace {
            tx.execute("DELETE FROM events WHERE id = ?1", [&ev.id])?;
        }
        let seq = insert_row(&tx, ev)?;
        tx.commit()?;
        ev.seq = seq;
        Ok(())
    }

    /// The event with this id, if stored.
    pub fn get_event(&self, id: &str) -> anyhow::Result<Option<EventRecord>> {
        self.read(|conn| {
            let mut st = conn.prepare_cached(&format!("SELECT {EVENT_COLUMNS} FROM events WHERE id = ?1"))?;
            Ok(st.query_row([id], event_from_row).optional()?)
        })
    }

    /// Events matching `q`, newest first (descending `seq`; oldest first with
    /// [`after_seq`](EventQuery::after_seq)), at most [`EventQuery::effective_limit`] of
    /// them. See [`EventQuery`] for the filters.
    ///
    /// The cost of a page stays close to the page size:
    /// * an exact plate walks that plate's index entries newest first;
    /// * a prefix or fuzzy plate filter, or a time range, is read through its index when
    ///   it selects fewer than 2000 events (they are then sorted);
    /// * otherwise events are walked newest first, along `idx_events_camera_seq` when a
    ///   camera is given, checking the remaining filters per event and stopping when the
    ///   page is full; a time range first narrows the walk to the exact `seq` span of its
    ///   events.
    ///
    /// A fuzzy search first finds the distinct stored plates within
    /// [`FUZZY_MAX_DISTANCE`] of the query (one scan of the plate index, never of the
    /// events themselves), then pages through their events like an exact search.
    ///
    /// With a [`camera_prefix`](EventQuery::camera_prefix) the matching cameras are looked
    /// up in the index (one step per camera), then each camera's page is read as above and
    /// the pages are merged, so the events of other cameras cost nothing. Everything is
    /// read from one snapshot of the database.
    pub fn query_events(&self, q: &EventQuery) -> anyhow::Result<Vec<EventRecord>> {
        let Some(plate) = PlateFilter::from_query(q) else {
            return Ok(Vec::new());
        };
        let limit = q.effective_limit();
        self.read(|conn| {
            let tx = conn.unchecked_transaction()?;
            let own = match q.camera_prefix.as_deref().filter(|p| !p.is_empty()) {
                None => None,
                Some(prefix) => {
                    let cameras = match non_empty(&q.camera_id) {
                        Some(camera) if camera.starts_with(prefix) => vec![camera.to_owned()],
                        Some(_) => Vec::new(),
                        None => cameras_with_prefix(&tx, prefix)?,
                    };
                    if cameras.is_empty() {
                        return Ok(Vec::new());
                    }
                    Some(cameras)
                }
            };
            let Some(plate) = plate.resolve(&tx, own.as_deref())? else {
                return Ok(Vec::new());
            };
            let filters = PageFilters::new(q, plate);
            Ok(match &own {
                None => read_page(&tx, &filters, limit)?,
                Some(cameras) => read_page_of(&tx, filters, cameras, limit)?,
            })
        })
    }

    /// Aggregates over events with `from_ms <= ts_ms <= to_ms`:
    ///
    /// ```json
    /// { "from_ms": 0, "to_ms": 0,
    ///   "totals": { "events": 0, "plates_read": 0, "valid_plates": 0, "no_plate": 0,
    ///               "alerts": 0, "unique_plates": 0, "cameras": 0 },
    ///   "by_type": { "car": 0 }, "by_camera": { "gate1": 0 }, "by_color": { "white": 0 },
    ///   "by_status": { "confirmed": 0 },
    ///   "by_hour": [ { "ts_ms": 0, "count": 0, "plates": 0 } ],
    ///   "top_plates": [ { "plate": "KA05MN1234", "count": 0 } ],
    ///   "read_rate": 0.0 }
    /// ```
    ///
    /// `by_hour` holds UTC hour buckets (start time in `ts_ms`), zero-filled across the
    /// range when it spans at most 93 days, otherwise only non-empty buckets.
    /// `by_status` groups by `extra.plate_status`; `read_rate` is `plates_read / events`.
    /// Missing values are counted under `"unknown"`.
    ///
    /// Everything is computed in one pass over a covering index on a read connection;
    /// memory grows with the number of distinct plates in the range.
    pub fn stats(&self, from_ms: i64, to_ms: i64) -> anyhow::Result<Value> {
        self.stats_of(None, from_ms, to_ms)
    }

    /// [`stats`](Self::stats) over the cameras starting with `prefix`. Few events are read
    /// camera by camera, many through the covering index.
    pub(crate) fn stats_of(&self, prefix: Option<&str>, from_ms: i64, to_ms: i64) -> anyhow::Result<Value> {
        let from = from_ms.clamp(0, MAX_TS_MS);
        let to = to_ms.clamp(0, MAX_TS_MS);
        let acc = self.read(|conn| {
            let mut acc = StatsAcc::default();
            let tx = conn.unchecked_transaction()?;
            if let Some(prefix) = prefix {
                let cameras = cameras_with_prefix(&tx, prefix)?;
                if few_events(&tx, &cameras, (from, to), INDEX_ROWS_CAP)? {
                    let mut st = tx.prepare_cached(STATS_CAMERA_SQL)?;
                    for camera in &cameras {
                        let mut rows = st.query(params![camera, from, to])?;
                        while let Some(row) = rows.next()? {
                            acc.add(row)?;
                        }
                    }
                    return Ok(acc);
                }
            }
            let prefix = prefix.unwrap_or_default();
            let mut st = tx.prepare_cached(STATS_SQL)?;
            let mut rows = st.query(params![from, to])?;
            while let Some(row) = rows.next()? {
                if prefix.is_empty() || text_of(row.get_ref(0)?).is_some_and(|camera| camera.starts_with(prefix)) {
                    acc.add(row)?;
                }
            }
            Ok(acc)
        })?;
        Ok(acc.into_json(from_ms, to_ms, from, to))
    }
}

/// Inserts a completed record; returns its `seq`.
fn insert_row(conn: &Connection, ev: &EventRecord) -> anyhow::Result<i64> {
    let hits = serde_json::to_string(&ev.watchlist_hits).context("serialising watch list hits")?;
    let extra = serde_json::to_string(&ev.extra).context("serialising event extra data")?;
    let hit_count = i64::try_from(ev.watchlist_hits.len()).unwrap_or(i64::MAX);
    let result = conn.prepare_cached(INSERT_EVENT).and_then(|mut st| {
        st.execute(params![
            ev.id,
            ev.camera_id,
            ev.source,
            ev.ts_ms,
            ev.ts,
            ev.plate_text,
            ev.plate_raw,
            finite(ev.plate_conf),
            ev.plate_valid,
            ev.plate_format,
            ev.state_code,
            ev.vehicle_type,
            finite(ev.vehicle_type_conf),
            ev.vehicle_color,
            finite(ev.vehicle_color_conf),
            ev.direction,
            i64::from(ev.votes),
            i64::from(ev.reads),
            bbox_to_json(ev.vehicle_bbox),
            bbox_to_json(ev.plate_bbox),
            i64::from(ev.image_w),
            i64::from(ev.image_h),
            ev.full_image,
            ev.annotated_image,
            ev.plate_image,
            ev.vehicle_image,
            hits,
            hit_count,
            extra,
            now_ms(),
        ])
    });
    match result {
        Ok(_) => Ok(conn.last_insert_rowid()),
        Err(e) if is_unique_violation(&e) => Err(StoreError::DuplicateEvent(ev.id.clone()).into()),
        Err(e) => Err(anyhow::Error::new(e).context("inserting event")),
    }
}

/// Completes and validates a record before insertion (see [`Store::insert_event`]).
fn prepare_event(ev: &mut EventRecord, now: i64) -> Result<(), StoreError> {
    if ev.id.trim().is_empty() {
        ev.id = format!("evt_{}", uuid::Uuid::new_v4().simple());
    } else if ev.id.len() > MAX_EVENT_ID_LEN || ev.id.chars().any(char::is_control) {
        return Err(StoreError::invalid(format!(
            "event id must be at most {MAX_EVENT_ID_LEN} bytes without control characters"
        )));
    }
    if ev.ts_ms <= 0 {
        ev.ts_ms = now;
    }
    ev.ts = utc_datetime(ev.ts_ms)
        .map(|dt| dt.to_rfc3339_opts(SecondsFormat::Millis, true))
        .ok_or_else(|| StoreError::invalid(format!("event timestamp {} ms is out of range", ev.ts_ms)))?;
    ev.plate_text = ev
        .plate_text
        .as_deref()
        .map(anpr_plate::normalise)
        .filter(|p| !p.is_empty());
    if ev.vehicle_type.trim().is_empty() {
        ev.vehicle_type = "unknown".to_owned();
    }
    for (field, path) in [
        ("full_image", &ev.full_image),
        ("annotated_image", &ev.annotated_image),
        ("plate_image", &ev.plate_image),
        ("vehicle_image", &ev.vehicle_image),
    ] {
        if path.as_deref().is_some_and(|p| validate_relative(p).is_none()) {
            return Err(StoreError::invalid(format!(
                "{field} must be a relative evidence path as returned by save_evidence"
            )));
        }
    }
    Ok(())
}

/// The plate part of an [`EventQuery`], as given.
#[derive(Debug, PartialEq, Eq)]
enum PlateFilter {
    /// No plate filter.
    Any,
    /// `plate_text` equals the normalised text.
    Exact(String),
    /// `plate_text` starts with the normalised text (empty: any event with a plate).
    Prefix(String),
    /// `plate_text` is within [`FUZZY_MAX_DISTANCE`] of the normalised text.
    Fuzzy(String),
}

impl PlateFilter {
    /// The filter for `q`; `None` when it can match nothing (only punctuation given).
    fn from_query(q: &EventQuery) -> Option<Self> {
        let Some(raw) = q.plate.as_deref().map(str::trim).filter(|s| !s.is_empty()) else {
            return Some(Self::Any);
        };
        if raw.ends_with('*') {
            return Some(Self::Prefix(anpr_plate::normalise(raw.trim_end_matches('*'))));
        }
        let text = anpr_plate::normalise(raw);
        if text.is_empty() {
            None
        } else if q.fuzzy {
            Some(Self::Fuzzy(text))
        } else {
            Some(Self::Exact(text))
        }
    }

    /// The SQL condition for this filter; a fuzzy filter becomes the set of stored
    /// plates it matches (of the cameras `own`, when given and cheaper). `None` when no
    /// stored plate matches.
    fn resolve(self, conn: &Connection, own: Option<&[String]>) -> rusqlite::Result<Option<PlateCond>> {
        Ok(Some(match self {
            Self::Any => PlateCond::Any,
            Self::Exact(text) => PlateCond::Exact(text),
            Self::Prefix(prefix) if prefix.is_empty() => PlateCond::Present,
            Self::Prefix(prefix) => PlateCond::Prefix(prefix),
            Self::Fuzzy(target) => {
                let plates = fuzzy_candidates(conn, &target, own)?;
                if plates.is_empty() {
                    return Ok(None);
                }
                PlateCond::AnyOf(plates)
            }
        }))
    }
}

/// A plate condition ready for SQL.
#[derive(Debug, PartialEq, Eq)]
enum PlateCond {
    /// No condition.
    Any,
    /// `plate_text IS NOT NULL`.
    Present,
    /// `plate_text` equals this.
    Exact(String),
    /// `plate_text` starts with this (non-empty, normalised).
    Prefix(String),
    /// `plate_text` is one of these.
    AnyOf(Vec<String>),
}

impl PlateCond {
    /// Appends the condition. `indexed == false` writes `+plate_text`, which keeps SQLite
    /// from driving the query with `idx_events_plate`.
    fn push_sql(&self, indexed: bool, sql: &mut String, args: &mut Vec<SqlValue>) {
        let col = if indexed { "plate_text" } else { "+plate_text" };
        match self {
            Self::Any => {}
            Self::Present => {
                sql.push_str(" AND ");
                sql.push_str(col);
                sql.push_str(" IS NOT NULL");
            }
            Self::Exact(text) => {
                sql.push_str(&format!(" AND {col} = ?"));
                args.push(SqlValue::Text(text.clone()));
            }
            Self::Prefix(prefix) => {
                sql.push_str(&format!(" AND {col} LIKE ? ESCAPE '\\'"));
                args.push(SqlValue::Text(format!("{}%", escape_like(prefix))));
                // The same prefix as a half-open range lets SQLite use idx_events_plate
                // (the LIKE optimisation needs a NOCASE index).
                if let Some(upper) = prefix_upper_bound(prefix) {
                    sql.push_str(&format!(" AND {col} >= ? AND {col} < ?"));
                    args.push(SqlValue::Text(prefix.clone()));
                    args.push(SqlValue::Text(upper));
                }
            }
            Self::AnyOf(plates) => {
                sql.push_str(&format!(" AND {col} IN (SELECT value FROM json_each(?))"));
                args.push(SqlValue::Text(json_array(plates)));
            }
        }
    }
}

/// The conditions of an event page, normalised.
#[derive(Debug)]
struct PageFilters<'q> {
    camera: Option<&'q str>,
    /// Inclusive `ts_ms` bounds; an open side is `i64::MIN` / `i64::MAX`.
    time: Option<(i64, i64)>,
    vehicle_type: Option<&'q str>,
    color: Option<&'q str>,
    valid_only: bool,
    confirmed_only: bool,
    before_seq: Option<i64>,
    after_seq: Option<i64>,
    /// Ascending `seq` (polling) instead of descending.
    oldest_first: bool,
    plate: PlateCond,
    /// Whether `idx_events_plate` may serve the page.
    plate_index: bool,
    /// JSON array of the only cameras allowed when a page of several cameras is read
    /// through `idx_events_plate`.
    own_cameras: Option<String>,
}

impl<'q> PageFilters<'q> {
    fn new(q: &'q EventQuery, plate: PlateCond) -> Self {
        let time = (q.from_ms.is_some() || q.to_ms.is_some())
            .then(|| (q.from_ms.unwrap_or(i64::MIN), q.to_ms.unwrap_or(i64::MAX)));
        Self {
            camera: non_empty(&q.camera_id),
            time,
            vehicle_type: non_empty(&q.vehicle_type),
            color: non_empty(&q.color),
            valid_only: q.valid_only,
            confirmed_only: q.confirmed_only,
            before_seq: q.before_seq,
            after_seq: q.after_seq,
            oldest_first: q.after_seq.is_some(),
            plate,
            plate_index: true,
            own_cameras: None,
        }
    }
}

/// How an event page is read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Access {
    /// Through `idx_events_plate`: the events of the plate condition. For an exact plate
    /// the index is already in `seq` order; otherwise (fewer than [`INDEX_ROWS_CAP`]
    /// events) they are sorted.
    Plate,
    /// Through `idx_events_ts` / `idx_events_camera_ts`: the events of the time range
    /// (fewer than [`INDEX_ROWS_CAP`]), sorted.
    Time,
    /// Walking `seq` in page order (the table, or `idx_events_camera_seq` for one camera),
    /// checking the other conditions per event and stopping when the page is full; with
    /// a time range, only within the `[min, max]` `seq` span of the range's events.
    Seq(Option<(i64, i64)>),
}

/// The first `limit` events of a page, in page order.
fn read_page(conn: &Connection, f: &PageFilters<'_>, limit: u32) -> rusqlite::Result<Vec<EventRecord>> {
    match choose_access(conn, f)? {
        Some(access) => read_page_through(conn, f, access, limit),
        None => Ok(Vec::new()),
    }
}

fn read_page_through(
    conn: &Connection,
    f: &PageFilters<'_>,
    access: Access,
    limit: u32,
) -> rusqlite::Result<Vec<EventRecord>> {
    let (sql, args) = page_sql(f, access, limit);
    let mut st = conn.prepare_cached(&sql)?;
    let rows = st.query_map(params_from_iter(args), event_from_row)?;
    rows.collect()
}

/// A page over several cameras: each camera's own page, merged. Once the page is full, the
/// remaining cameras only have to be read up to its last event.
fn read_page_of<'c>(
    conn: &Connection,
    mut f: PageFilters<'c>,
    cameras: &'c [String],
    limit: u32,
) -> rusqlite::Result<Vec<EventRecord>> {
    f.camera = None;
    if plate_rows(conn, &f.plate)?.is_some_and(|n| n < INDEX_ROWS_CAP) {
        f.own_cameras = Some(json_array(cameras));
        return read_page_through(conn, &f, Access::Plate, limit);
    }
    // A plate that others have often: walk the own cameras and check the plate per event.
    f.plate_index = false;
    let size = usize::try_from(limit).unwrap_or(usize::MAX);
    let mut page: Vec<EventRecord> = Vec::new();
    for camera in cameras {
        f.camera = Some(camera);
        page.extend(read_page(conn, &f, limit)?);
        if f.oldest_first {
            page.sort_unstable_by_key(|ev| ev.seq);
        } else {
            page.sort_unstable_by_key(|ev| Reverse(ev.seq));
        }
        page.truncate(size);
        if page.len() == size
            && let Some(last) = page.last()
        {
            if f.oldest_first {
                f.before_seq = Some(last.seq);
            } else {
                f.after_seq = Some(last.seq);
            }
        }
    }
    Ok(page)
}

/// Ids of the cameras with events whose id starts with exactly `prefix`, sorted. One index
/// step per camera, however many events there are.
pub(crate) fn cameras_with_prefix(conn: &Connection, prefix: &str) -> rusqlite::Result<Vec<String>> {
    let mut cameras: Vec<String> = Vec::new();
    // All texts with a prefix are neighbours in binary order.
    let mut next = first_camera(conn, ">=", prefix)?;
    while let Some(camera) = next.filter(|c| c.starts_with(prefix)) {
        next = first_camera(conn, ">", &camera)?;
        cameras.push(camera);
    }
    Ok(cameras)
}

/// The first camera id with events that is `op` (`>` or `>=`) `than`, in binary order.
pub(crate) fn first_camera(conn: &Connection, op: &str, than: &str) -> rusqlite::Result<Option<String>> {
    conn.prepare_cached(&format!(
        "SELECT camera_id FROM events INDEXED BY idx_events_camera_seq WHERE camera_id {op} ?1 \
         ORDER BY camera_id LIMIT 1"
    ))?
    .query_row([than], |r| r.get(0))
    .optional()
}

/// Whether `cameras` together have fewer than `cap` events in the inclusive time range.
fn few_events(conn: &Connection, cameras: &[String], (from, to): (i64, i64), cap: i64) -> rusqlite::Result<bool> {
    let mut left = cap;
    for camera in cameras {
        let (condition, args) = time_condition(Some(camera), from, to);
        left -= capped_count(conn, condition, &args, left)?;
        if left <= 0 {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Events the plate condition selects, counted up to [`INDEX_ROWS_CAP`]; `None` when the
/// plate index cannot serve it.
fn plate_rows(conn: &Connection, plate: &PlateCond) -> rusqlite::Result<Option<i64>> {
    let (condition, args) = match plate {
        PlateCond::Any | PlateCond::Present => return Ok(None),
        PlateCond::Exact(text) => ("plate_text = ?1", vec![SqlValue::Text(text.clone())]),
        PlateCond::Prefix(prefix) => match prefix_upper_bound(prefix) {
            Some(upper) => {
                ("plate_text >= ?1 AND plate_text < ?2", vec![SqlValue::Text(prefix.clone()), SqlValue::Text(upper)])
            }
            None => return Ok(None),
        },
        PlateCond::AnyOf(plates) => {
            ("plate_text IN (SELECT value FROM json_each(?1))", vec![SqlValue::Text(json_array(plates))])
        }
    };
    capped_count(conn, condition, &args, INDEX_ROWS_CAP).map(Some)
}

/// Picks the [`Access`] for a page; `None` when nothing can match.
fn choose_access(conn: &Connection, f: &PageFilters<'_>) -> rusqlite::Result<Option<Access>> {
    if f.plate_index
        && (matches!(f.plate, PlateCond::Exact(_))
            || plate_rows(conn, &f.plate)?.is_some_and(|n| n < INDEX_ROWS_CAP))
    {
        return Ok(Some(Access::Plate));
    }
    let Some((from, to)) = f.time else {
        return Ok(Some(Access::Seq(None)));
    };
    // Polling: usually only a few events are new, whatever the time range holds.
    if let Some(after) = f.after_seq {
        let (condition, args) = match f.camera {
            Some(camera) => {
                ("camera_id = ?1 AND seq > ?2", vec![SqlValue::Text(camera.to_owned()), SqlValue::Integer(after)])
            }
            None => ("seq > ?1", vec![SqlValue::Integer(after)]),
        };
        if capped_count(conn, condition, &args, INDEX_ROWS_CAP)? < INDEX_ROWS_CAP {
            return Ok(Some(Access::Seq(None)));
        }
    }
    let (condition, args) = time_condition(f.camera, from, to);
    if capped_count(conn, condition, &args, INDEX_ROWS_CAP)? < INDEX_ROWS_CAP {
        return Ok(Some(Access::Time));
    }
    // Exact bounds (out-of-order timestamps included), read from the covering time index.
    let span: (Option<i64>, Option<i64>) = conn
        .prepare_cached(&format!("SELECT MIN(seq), MAX(seq) FROM events WHERE {condition}"))?
        .query_row(params_from_iter(args.iter()), |r| Ok((r.get(0)?, r.get(1)?)))?;
    Ok(span.0.zip(span.1).map(|span| Access::Seq(Some(span))))
}

/// The time condition (with the camera, which leads `idx_events_camera_ts`).
fn time_condition(camera: Option<&str>, from: i64, to: i64) -> (&'static str, Vec<SqlValue>) {
    match camera {
        Some(camera) => (
            "camera_id = ?1 AND ts_ms >= ?2 AND ts_ms <= ?3",
            vec![SqlValue::Text(camera.to_owned()), SqlValue::Integer(from), SqlValue::Integer(to)],
        ),
        None => ("ts_ms >= ?1 AND ts_ms <= ?2", vec![SqlValue::Integer(from), SqlValue::Integer(to)]),
    }
}

/// Events matching `condition`, counted up to `cap` (a cheap index probe).
fn capped_count(conn: &Connection, condition: &str, args: &[SqlValue], cap: i64) -> rusqlite::Result<i64> {
    let sql = format!("SELECT COUNT(*) FROM (SELECT 1 FROM events WHERE {condition} LIMIT ?)");
    let args = args.iter().cloned().chain([SqlValue::Integer(cap)]);
    conn.prepare_cached(&sql)?.query_row(params_from_iter(args), |r| r.get(0))
}

/// The index that serves `access`. It is named in the query (`INDEXED BY`) so the plan
/// cannot drift with table statistics: walking `seq` for one camera must use
/// `idx_events_camera_seq` even when the rowid range looks cheaper on paper, since a
/// camera with few events in a long range would otherwise mean scanning the whole
/// range. `None`: the rowid (`seq`) order is the only usable path anyway.
fn page_index(f: &PageFilters<'_>, access: Access) -> Option<&'static str> {
    match access {
        Access::Plate => Some("idx_events_plate"),
        Access::Time if f.camera.is_some() => Some("idx_events_camera_ts"),
        Access::Time => Some("idx_events_ts"),
        Access::Seq(_) if f.camera.is_some() => Some("idx_events_camera_seq"),
        Access::Seq(_) => None,
    }
}

/// The SQL of an event page. Conditions that must not drive the chosen access path are
/// written as `+column`, which keeps SQLite from using an index for them.
fn page_sql(f: &PageFilters<'_>, access: Access, limit: u32) -> (String, Vec<SqlValue>) {
    let by_plate = access == Access::Plate;
    let by_time = access == Access::Time;
    let mut sql = format!("SELECT {EVENT_COLUMNS} FROM events");
    if let Some(index) = page_index(f, access) {
        sql.push_str(" INDEXED BY ");
        sql.push_str(index);
    }
    sql.push_str(" WHERE 1 = 1");
    let mut args: Vec<SqlValue> = Vec::new();
    if let Some(camera) = f.camera {
        sql.push_str(if by_plate { " AND +camera_id = ?" } else { " AND camera_id = ?" });
        args.push(SqlValue::Text(camera.to_owned()));
    }
    if let Some(cameras) = &f.own_cameras {
        sql.push_str(" AND +camera_id IN (SELECT value FROM json_each(?))");
        args.push(SqlValue::Text(cameras.clone()));
    }
    if let Some((from, to)) = f.time {
        sql.push_str(if by_time { " AND ts_ms >= ? AND ts_ms <= ?" } else { " AND +ts_ms >= ? AND +ts_ms <= ?" });
        args.push(SqlValue::Integer(from));
        args.push(SqlValue::Integer(to));
    }
    if let Some(vt) = f.vehicle_type {
        sql.push_str(" AND vehicle_type = ? COLLATE NOCASE");
        args.push(SqlValue::Text(vt.to_owned()));
    }
    if let Some(color) = f.color {
        sql.push_str(" AND vehicle_color = ? COLLATE NOCASE");
        args.push(SqlValue::Text(color.to_owned()));
    }
    if f.valid_only {
        sql.push_str(" AND plate_valid = 1");
    }
    if f.confirmed_only {
        sql.push_str(CONFIRMED_SQL);
    }
    if let Some(before) = f.before_seq {
        sql.push_str(" AND seq < ?");
        args.push(SqlValue::Integer(before));
    }
    if let Some(after) = f.after_seq {
        sql.push_str(FINISHED_SQL);
        sql.push_str(" AND seq > ?");
        args.push(SqlValue::Integer(after));
    }
    if let Access::Seq(Some((low, high))) = access {
        sql.push_str(" AND seq >= ? AND seq <= ?");
        args.push(SqlValue::Integer(low));
        args.push(SqlValue::Integer(high));
    }
    f.plate.push_sql(by_plate, &mut sql, &mut args);
    sql.push_str(if f.oldest_first { " ORDER BY seq LIMIT ?" } else { " ORDER BY seq DESC LIMIT ?" });
    args.push(SqlValue::Integer(i64::from(limit)));
    (sql, args)
}

/// Distinct stored plates within [`FUZZY_MAX_DISTANCE`] of `target`; when `own` cameras are
/// given and have few events, only theirs.
fn fuzzy_candidates(conn: &Connection, target: &str, own: Option<&[String]>) -> rusqlite::Result<Vec<String>> {
    // Every insertion or deletion costs 1.0, so a match differs in length by at most this.
    let slack = FUZZY_MAX_DISTANCE.floor() as i64;
    let len = i64::try_from(target.chars().count()).unwrap_or(i64::MAX);
    let (shortest, longest) = (len.saturating_sub(slack), len.saturating_add(slack));
    let mut out = Vec::new();
    let mut collect = |mut rows: rusqlite::Rows<'_>| -> rusqlite::Result<()> {
        while let Some(row) = rows.next()? {
            if let Some(text) = text_of(row.get_ref(0)?)
                && anpr_plate::fuzzy_match(&text, target, FUZZY_MAX_DISTANCE)
            {
                out.push(text.into_owned());
            }
        }
        Ok(())
    };
    match own {
        Some(cameras) if few_events(conn, cameras, (i64::MIN, i64::MAX), OWN_PLATES_CAP)? => {
            let mut st = conn.prepare_cached(FUZZY_CAMERA_CANDIDATES_SQL)?;
            for camera in cameras {
                collect(st.query(params![shortest, longest, camera])?)?;
            }
        }
        _ => collect(conn.prepare_cached(FUZZY_CANDIDATES_SQL)?.query(params![shortest, longest])?)?,
    }
    out.sort_unstable();
    out.dedup();
    Ok(out)
}

/// A JSON array of strings, bound for `json_each(?)`.
fn json_array(items: &[String]) -> String {
    serde_json::to_string(items).unwrap_or_else(|_| "[]".to_owned())
}

/// Escapes `LIKE` wildcards (`%`, `_`) and the escape character itself (`\`).
fn escape_like(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 4);
    for c in s.chars() {
        if matches!(c, '\\' | '%' | '_') {
            out.push('\\');
        }
        out.push(c);
    }
    out
}

/// Smallest string greater than every string starting with `prefix` (binary collation),
/// when the last character is ASCII below DEL; `None` otherwise.
fn prefix_upper_bound(prefix: &str) -> Option<String> {
    let last = *prefix.as_bytes().last()?;
    if last >= 0x7F {
        return None;
    }
    let mut upper = prefix.get(..prefix.len() - 1)?.to_owned();
    upper.push(char::from(last + 1));
    Some(upper)
}

fn non_empty(v: &Option<String>) -> Option<&str> {
    v.as_deref().map(str::trim).filter(|s| !s.is_empty())
}

/// `None` for NaN and infinities (SQLite would store NaN as NULL anyway).
fn finite(v: Option<f32>) -> Option<f32> {
    v.filter(|x| x.is_finite())
}

/// JSON text for a box; `None` when absent or not finite.
fn bbox_to_json(b: Option<[f32; 4]>) -> Option<String> {
    let b = b.filter(|b| b.iter().all(|v| v.is_finite()))?;
    serde_json::to_string(&b).ok()
}

fn bbox_from_json(text: Option<&str>) -> Option<[f32; 4]> {
    let text = text?;
    match serde_json::from_str(text) {
        Ok(b) => Some(b),
        Err(e) => {
            tracing::warn!(error = %e, "ignoring unreadable bounding box in events table");
            None
        }
    }
}

fn hits_from_json(text: &str) -> Vec<WatchHit> {
    serde_json::from_str(text).unwrap_or_else(|e| {
        tracing::warn!(error = %e, "ignoring unreadable watch list hits in events table");
        Vec::new()
    })
}

fn json_from_text(text: &str) -> Value {
    serde_json::from_str(text).unwrap_or_else(|e| {
        tracing::warn!(error = %e, "ignoring unreadable extra data in events table");
        Value::Null
    })
}

/// Maps a row selected with [`EVENT_COLUMNS`].
fn event_from_row(row: &Row<'_>) -> rusqlite::Result<EventRecord> {
    Ok(EventRecord {
        seq: row.get(0)?,
        id: row.get(1)?,
        camera_id: row.get(2)?,
        source: row.get(3)?,
        ts_ms: row.get(4)?,
        ts: row.get(5)?,
        plate_text: row.get(6)?,
        plate_raw: row.get(7)?,
        plate_conf: row.get(8)?,
        plate_valid: row.get::<_, i64>(9)? != 0,
        plate_format: row.get(10)?,
        state_code: row.get(11)?,
        vehicle_type: row.get(12)?,
        vehicle_type_conf: row.get(13)?,
        vehicle_color: row.get(14)?,
        vehicle_color_conf: row.get(15)?,
        direction: row.get(16)?,
        votes: to_u32(row.get(17)?),
        reads: to_u32(row.get(18)?),
        vehicle_bbox: bbox_from_json(row.get::<_, Option<String>>(19)?.as_deref()),
        plate_bbox: bbox_from_json(row.get::<_, Option<String>>(20)?.as_deref()),
        image_w: to_u32(row.get(21)?),
        image_h: to_u32(row.get(22)?),
        full_image: row.get(23)?,
        annotated_image: row.get(24)?,
        plate_image: row.get(25)?,
        vehicle_image: row.get(26)?,
        watchlist_hits: hits_from_json(&row.get::<_, String>(27)?),
        extra: json_from_text(&row.get::<_, String>(28)?),
    })
}

fn is_unique_violation(e: &rusqlite::Error) -> bool {
    matches!(
        e,
        rusqlite::Error::SqliteFailure(f, _)
            if f.code == rusqlite::ErrorCode::ConstraintViolation
                && (f.extended_code.get() == rusqlite::ffi::SQLITE_CONSTRAINT_UNIQUE
                    || f.extended_code.get() == rusqlite::ffi::SQLITE_CONSTRAINT_PRIMARYKEY)
    )
}

/// A value as text (numbers formatted); `None` for NULL and blobs.
fn text_of(v: ValueRef<'_>) -> Option<Cow<'_, str>> {
    match v {
        ValueRef::Text(t) => Some(String::from_utf8_lossy(t)),
        ValueRef::Integer(i) => Some(Cow::Owned(i.to_string())),
        ValueRef::Real(r) => Some(Cow::Owned(r.to_string())),
        ValueRef::Null | ValueRef::Blob(_) => None,
    }
}

/// Running totals of [`Store::stats`].
#[derive(Debug, Default)]
struct StatsAcc {
    events: i64,
    plates_read: i64,
    valid_plates: i64,
    alerts: i64,
    by_type: HashMap<String, i64>,
    by_camera: HashMap<String, i64>,
    by_color: HashMap<String, i64>,
    by_status: HashMap<String, i64>,
    /// Hour index (`ts_ms / HOUR_MS`) → (events, events with a plate).
    by_hour: HashMap<i64, (i64, i64)>,
    /// Plate text → events.
    plates: HashMap<String, i64>,
}

impl StatsAcc {
    /// Adds one row of [`STATS_SQL`].
    fn add(&mut self, row: &Row<'_>) -> rusqlite::Result<()> {
        let ts_ms: i64 = row.get(4)?;
        let plate = text_of(row.get_ref(5)?);
        let valid = row.get::<_, Option<i64>>(6)?.is_some_and(|v| v != 0);
        let hits = row.get::<_, Option<i64>>(7)?.is_some_and(|n| n > 0);
        self.events += 1;
        self.valid_plates += i64::from(valid);
        self.alerts += i64::from(hits);
        bump(&mut self.by_camera, text_of(row.get_ref(0)?).as_deref());
        bump(&mut self.by_type, text_of(row.get_ref(1)?).as_deref());
        bump(&mut self.by_color, text_of(row.get_ref(2)?).as_deref());
        bump(&mut self.by_status, text_of(row.get_ref(3)?).as_deref());
        let hour = self.by_hour.entry(ts_ms.div_euclid(HOUR_MS)).or_default();
        hour.0 += 1;
        if let Some(plate) = plate {
            hour.1 += 1;
            self.plates_read += 1;
            bump(&mut self.plates, Some(plate.as_ref()));
        }
        Ok(())
    }

    /// The JSON documented on [`Store::stats`]; `from`/`to` are the clamped bounds.
    fn into_json(self, from_ms: i64, to_ms: i64, from: i64, to: i64) -> Value {
        let read_rate = if self.events > 0 {
            ((self.plates_read as f64 / self.events as f64) * 10_000.0).round() / 10_000.0
        } else {
            0.0
        };
        let mut hourly: Vec<(i64, i64, i64)> = self.by_hour.iter().map(|(&h, &(n, p))| (h, n, p)).collect();
        hourly.sort_unstable_by_key(|&(h, _, _)| h);
        json!({
            "from_ms": from_ms,
            "to_ms": to_ms,
            "totals": {
                "events": self.events,
                "plates_read": self.plates_read,
                "valid_plates": self.valid_plates,
                "no_plate": self.events - self.plates_read,
                "alerts": self.alerts,
                "unique_plates": self.plates.len(),
                "cameras": self.by_camera.len(),
            },
            "by_type": sorted_counts(&self.by_type),
            "by_camera": sorted_counts(&self.by_camera),
            "by_color": sorted_counts(&self.by_color),
            "by_status": sorted_counts(&self.by_status),
            "by_hour": hour_series(&hourly, from, to),
            "top_plates": top_plates(&self.plates, TOP_PLATES),
            "read_rate": read_rate,
        })
    }
}

/// Counts one occurrence of `key` (`None` → `"unknown"`), allocating only for new keys.
fn bump(map: &mut HashMap<String, i64>, key: Option<&str>) {
    let key = key.unwrap_or("unknown");
    match map.get_mut(key) {
        Some(n) => *n += 1,
        None => {
            map.insert(key.to_owned(), 1);
        }
    }
}

/// Counts as a JSON object with keys in sorted order.
fn sorted_counts(map: &HashMap<String, i64>) -> Map<String, Value> {
    let mut entries: Vec<(&String, &i64)> = map.iter().collect();
    entries.sort_unstable_by(|a, b| a.0.cmp(b.0));
    entries.into_iter().map(|(k, &n)| (k.clone(), Value::from(n))).collect()
}

/// The `n` most frequent plates (ties by plate text), most frequent first.
fn top_plates(plates: &HashMap<String, i64>, n: usize) -> Vec<Value> {
    let order = |a: &(&str, i64), b: &(&str, i64)| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0));
    let mut all: Vec<(&str, i64)> = plates.iter().map(|(p, &c)| (p.as_str(), c)).collect();
    if n > 0 && all.len() > n {
        all.select_nth_unstable_by(n - 1, order);
    }
    all.truncate(n);
    all.sort_unstable_by(order);
    all.into_iter().map(|(plate, count)| json!({"plate": plate, "count": count})).collect()
}

/// Hourly buckets `(hour index, events, plates)` as JSON, zero-filled over `[from, to]`
/// when that spans at most [`MAX_ZERO_FILLED_HOURS`] (`from`, `to` are already clamped to
/// `0..=MAX_TS_MS`; `rows` is sorted by hour).
fn hour_series(rows: &[(i64, i64, i64)], from: i64, to: i64) -> Vec<Value> {
    let bucket = |hour: i64, count: i64, plates: i64| json!({"ts_ms": hour * HOUR_MS, "count": count, "plates": plates});
    if from > to {
        return Vec::new();
    }
    let (first, last) = (from / HOUR_MS, to / HOUR_MS);
    if last - first + 1 > MAX_ZERO_FILLED_HOURS {
        return rows.iter().map(|&(h, n, p)| bucket(h, n, p)).collect();
    }
    let counts: HashMap<i64, (i64, i64)> = rows.iter().map(|&(h, n, p)| (h, (n, p))).collect();
    (first..=last)
        .map(|h| {
            let (n, p) = counts.get(&h).copied().unwrap_or((0, 0));
            bucket(h, n, p)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::StoreConfig;

    fn query(plate: &str, fuzzy: bool) -> EventQuery {
        EventQuery { plate: Some(plate.to_owned()), fuzzy, ..EventQuery::default() }
    }

    #[test]
    fn plate_filters_are_parsed() {
        assert_eq!(PlateFilter::from_query(&EventQuery::default()), Some(PlateFilter::Any));
        assert_eq!(PlateFilter::from_query(&query("  ", false)), Some(PlateFilter::Any));
        assert_eq!(
            PlateFilter::from_query(&query("ka-05 mn 1234", false)),
            Some(PlateFilter::Exact("KA05MN1234".into()))
        );
        assert_eq!(
            PlateFilter::from_query(&query("ka 05*", true)),
            Some(PlateFilter::Prefix("KA05".into()))
        );
        assert_eq!(PlateFilter::from_query(&query("**", false)), Some(PlateFilter::Prefix(String::new())));
        assert_eq!(
            PlateFilter::from_query(&query("KA05MN1234", true)),
            Some(PlateFilter::Fuzzy("KA05MN1234".into()))
        );
        assert_eq!(PlateFilter::from_query(&query("%_-", false)), None);
    }

    #[test]
    fn like_patterns_are_escaped() {
        assert_eq!(escape_like("KA05"), "KA05");
        assert_eq!(escape_like("a%b_c\\d"), "a\\%b\\_c\\\\d");
    }

    #[test]
    fn prefix_upper_bounds() {
        assert_eq!(prefix_upper_bound("KA05").as_deref(), Some("KA06"));
        assert_eq!(prefix_upper_bound("KA0Z").as_deref(), Some("KA0["));
        assert_eq!(prefix_upper_bound("9").as_deref(), Some(":"));
        assert_eq!(prefix_upper_bound(""), None);
        assert_eq!(prefix_upper_bound("é"), None);
    }

    #[test]
    fn boxes_round_trip_and_reject_non_finite() {
        let text = bbox_to_json(Some([1.0, 2.5, 3.0, 4.0])).expect("finite box");
        assert_eq!(bbox_from_json(Some(&text)), Some([1.0, 2.5, 3.0, 4.0]));
        assert_eq!(bbox_to_json(Some([1.0, f32::NAN, 3.0, 4.0])), None);
        assert_eq!(bbox_to_json(None), None);
        assert_eq!(bbox_from_json(Some("not json")), None);
    }

    #[test]
    fn events_are_completed_before_insert() {
        let mut ev = EventRecord {
            plate_text: Some("ka 05 mn 1234".into()),
            ..EventRecord::default()
        };
        prepare_event(&mut ev, 1_797_038_600_000).expect("valid event");
        assert!(ev.id.starts_with("evt_") && ev.id.len() == 36, "{}", ev.id);
        assert_eq!(ev.ts_ms, 1_797_038_600_000);
        assert_eq!(ev.ts, "2026-12-12T01:23:20.000Z");
        assert_eq!(ev.plate_text.as_deref(), Some("KA05MN1234"));
        assert_eq!(ev.vehicle_type, "unknown");

        let mut ev = EventRecord { plate_text: Some("--".into()), ..EventRecord::default() };
        prepare_event(&mut ev, 1).expect("valid event");
        assert_eq!(ev.plate_text, None);

        let mut ev = EventRecord { full_image: Some("../../secret.jpg".into()), ..EventRecord::default() };
        assert!(prepare_event(&mut ev, 1).is_err());
        let mut ev = EventRecord { id: "x".repeat(129), ..EventRecord::default() };
        assert!(prepare_event(&mut ev, 1).is_err());
        let mut ev = EventRecord { ts_ms: MAX_TS_MS + 1, ..EventRecord::default() };
        assert!(prepare_event(&mut ev, 1).is_err());
    }

    #[test]
    fn hour_series_is_zero_filled_for_short_ranges() {
        let rows = [(10, 3, 2), (12, 1, 0)];
        let series = hour_series(&rows, 10 * HOUR_MS + 5, 12 * HOUR_MS + 7);
        assert_eq!(series.len(), 3);
        assert_eq!(series[0], json!({"ts_ms": 10 * HOUR_MS, "count": 3, "plates": 2}));
        assert_eq!(series[1], json!({"ts_ms": 11 * HOUR_MS, "count": 0, "plates": 0}));
        assert_eq!(series[2], json!({"ts_ms": 12 * HOUR_MS, "count": 1, "plates": 0}));
        let sparse = hour_series(&rows, 0, MAX_TS_MS);
        assert_eq!(sparse.len(), 2);
        assert!(hour_series(&rows, 5, 4).is_empty());
    }

    #[test]
    fn top_plates_are_most_frequent_first_with_ties_by_text() {
        let plates: HashMap<String, i64> =
            [("C", 2), ("A", 2), ("B", 5), ("D", 1)].into_iter().map(|(p, n)| (p.to_owned(), n)).collect();
        let names = |v: Vec<Value>| v.iter().map(|x| x["plate"].as_str().unwrap_or_default().to_owned()).collect::<Vec<_>>();
        assert_eq!(names(top_plates(&plates, 3)), ["B", "A", "C"]);
        assert_eq!(names(top_plates(&plates, 10)), ["B", "A", "C", "D"]);
        assert!(top_plates(&plates, 0).is_empty());
    }

    /// A store with `n` events spread over two cameras and many distinct plates, written
    /// in one transaction (fast) with `seq` order not matching `ts_ms` order.
    fn seeded_store(tag: &str, n: i64) -> (Store, std::path::PathBuf) {
        let dir = std::env::temp_dir().join(format!("anpr-store-{tag}-{}", uuid::Uuid::new_v4().simple()));
        let store = Store::open(StoreConfig {
            db_path: dir.join("anpr.db"),
            evidence_dir: dir.join("evidence"),
            retention_days: 30,
            max_evidence_gb: 0.0,
            backup_dir: Default::default(),
        })
        .expect("open store");
        {
            let mut conn = store.conn.lock();
            let tx = conn.transaction().expect("transaction");
            {
                let mut st = tx
                    .prepare(
                        "INSERT INTO events (id, camera_id, ts_ms, ts, plate_text, vehicle_type, extra, created_ms) \
                         VALUES (?1, ?2, ?3, 'x', ?4, 'car', '{\"plate_status\":\"confirmed\"}', 0)",
                    )
                    .expect("prepare");
                for i in 0..n {
                    let ts = 1_000_000 + (i * 7_919 % n) * 1_000;
                    st.execute(params![format!("e{i}"), format!("cam{}", i % 2), ts, format!("KA{:02}AB{:04}", i % 50, i)])
                        .expect("insert");
                }
            }
            tx.commit().expect("commit");
        }
        (store, dir)
    }

    fn plan(store: &Store, sql: &str, args: &[SqlValue]) -> String {
        store
            .read(|conn| {
                let mut st = conn.prepare(&format!("EXPLAIN QUERY PLAN {sql}"))?;
                let rows = st.query_map(params_from_iter(args.iter()), |r| r.get::<_, String>(3))?;
                Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?.join(" | "))
            })
            .expect("query plan")
    }

    #[test]
    fn pages_use_the_chosen_index_without_sorting_large_sets() {
        // 2100 events per camera: both a camera and the whole range are above the cap.
        let (store, dir) = seeded_store("plans", 4_200);
        let empty = EventQuery::default();
        let camera = EventQuery { camera_id: Some("cam1".into()), before_seq: Some(2_000), ..EventQuery::default() };
        let wide = EventQuery { from_ms: Some(0), to_ms: Some(i64::MAX), ..EventQuery::default() };
        let wide_camera = EventQuery { camera_id: Some("cam0".into()), ..wide.clone() };
        let narrow = EventQuery { from_ms: Some(1_000_000), to_ms: Some(1_100_000), ..EventQuery::default() };
        let narrow_camera = EventQuery { camera_id: Some("cam1".into()), before_seq: Some(4_000), ..narrow.clone() };
        let exact = EventQuery { plate: Some("KA07AB0007".into()), camera_id: Some("cam1".into()), ..EventQuery::default() };
        let prefix = EventQuery { plate: Some("KA07AB00*".into()), ..EventQuery::default() };
        let fuzzy = EventQuery { plate: Some("KA07AB0O07".into()), fuzzy: true, ..EventQuery::default() };

        let poll = EventQuery { after_seq: Some(4_000), ..EventQuery::default() };
        let poll_camera = EventQuery { camera_id: Some("cam1".into()), ..poll.clone() };
        let poll_wide = EventQuery { after_seq: Some(4_000), ..wide.clone() };
        let poll_exact = EventQuery { after_seq: Some(1), plate: Some("KA07AB0007".into()), ..EventQuery::default() };
        let confirmed = EventQuery { confirmed_only: true, ..EventQuery::default() };

        for analyzed in [false, true] {
            if analyzed {
                // Planner statistics must not change the choices.
                store.conn.lock().execute_batch("ANALYZE").expect("analyze");
            }
            let check = |q: &EventQuery, access: Access, expect: &str, sorts: bool| {
                let plate = PlateFilter::from_query(q).expect("filter");
                let filters = store
                    .read(|conn| Ok(PageFilters::new(q, plate.resolve(conn, None)?.expect("plates match"))))
                    .expect("filters");
                let chosen = store.read(|conn| Ok(choose_access(conn, &filters)?)).expect("access");
                assert_eq!(chosen, Some(access), "{q:?}");
                let (sql, args) = page_sql(&filters, access, 50);
                let p = plan(&store, &sql, &args);
                assert!(p.contains(expect), "{q:?}: expected {expect:?} in {p}");
                assert_eq!(p.contains("TEMP B-TREE"), sorts, "{q:?}: {p}");
            };
            check(&empty, Access::Seq(None), "SCAN events", false);
            check(&camera, Access::Seq(None), "idx_events_camera_seq", false);
            check(&wide, Access::Seq(Some((1, 4_200))), "INTEGER PRIMARY KEY", false);
            check(&wide_camera, Access::Seq(Some((1, 4_199))), "idx_events_camera_seq", false);
            check(&narrow, Access::Time, "idx_events_ts (ts_ms>? AND ts_ms<?)", true);
            check(&narrow_camera, Access::Time, "idx_events_camera_ts (camera_id=? AND ts_ms>? AND ts_ms<?)", true);
            check(&exact, Access::Plate, "idx_events_plate (plate_text=?", false);
            check(&prefix, Access::Plate, "idx_events_plate (plate_text>? AND plate_text<?)", true);
            check(&fuzzy, Access::Plate, "idx_events_plate (plate_text=?)", true);
            check(&poll, Access::Seq(None), "INTEGER PRIMARY KEY (rowid>?)", false);
            check(&poll_camera, Access::Seq(None), "idx_events_camera_seq (camera_id=? AND seq>?)", false);
            check(&poll_wide, Access::Seq(None), "INTEGER PRIMARY KEY (rowid>?)", false);
            check(&poll_exact, Access::Plate, "idx_events_plate (plate_text=?", false);
            check(&confirmed, Access::Seq(None), "SCAN events", false);

            let stats_plan = plan(&store, STATS_SQL, &[SqlValue::Integer(0), SqlValue::Integer(i64::MAX)]);
            assert!(stats_plan.contains("COVERING INDEX idx_events_stats"), "{stats_plan}");
            let camera_plan = plan(
                &store,
                "SELECT camera_id FROM events INDEXED BY idx_events_camera_seq WHERE camera_id > ? ORDER BY camera_id LIMIT 1",
                &[SqlValue::Text("cam0".into())],
            );
            assert!(camera_plan.contains("COVERING INDEX idx_events_camera_seq (camera_id>?)"), "{camera_plan}");
            let fuzzy_plan = plan(&store, FUZZY_CANDIDATES_SQL, &[SqlValue::Integer(9), SqlValue::Integer(11)]);
            assert!(fuzzy_plan.contains("COVERING INDEX idx_events_plate"), "{fuzzy_plan}");
        }
        drop(store);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn empty_time_ranges_and_unknown_fuzzy_plates_match_nothing() {
        let (store, dir) = seeded_store("nothing", 100);
        let none = EventQuery { from_ms: Some(1), to_ms: Some(2), ..EventQuery::default() };
        assert!(store.query_events(&none).expect("query").is_empty());
        let unknown = EventQuery { plate: Some("ZZ99ZZ9999".into()), fuzzy: true, ..EventQuery::default() };
        assert!(store.read(|conn| Ok(PlateFilter::from_query(&unknown).expect("filter").resolve(conn, None)?)).expect("resolve").is_none());
        assert!(store.query_events(&unknown).expect("query").is_empty());
        drop(store);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn cameras_are_found_by_exact_prefix() {
        let (store, dir) = seeded_store("prefix", 10);
        for (i, camera) in ["acme.a", "acme.b", "ACME.a", "acmeb.a", "acme", "ac%e.a", "acme.é"].iter().enumerate() {
            let mut ev = EventRecord { id: format!("p{i}"), camera_id: (*camera).into(), ts_ms: 5, ..Default::default() };
            store.insert_event(&mut ev).expect("insert");
        }
        let find = |prefix: &str| store.read(|conn| Ok(cameras_with_prefix(conn, prefix)?)).expect("cameras");
        assert_eq!(find("acme."), ["acme.a", "acme.b", "acme.é"]);
        assert_eq!(find("ac%e."), ["ac%e.a"]);
        assert_eq!(find("ac_e."), Vec::<String>::new());
        assert_eq!(find("cam"), ["cam0", "cam1"]);
        assert_eq!(find("").len(), 9);
        drop(store);
        let _ = std::fs::remove_dir_all(dir);
    }
}
