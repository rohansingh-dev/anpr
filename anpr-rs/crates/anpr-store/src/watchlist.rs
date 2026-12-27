//! Watch list: named lists of plates with exact or OCR-aware fuzzy matching and expiry.
//!
//! Every entry has an owner (a company id, or empty for the operator) and matches only
//! events of its owner's cameras; the functions for one owner are in `companies.rs`.
//! [`Store::watch_check`] runs for every stored event, so the list is cached in memory;
//! the cache is filled and invalidated only while the writing connection is locked
//! (never from a read connection, whose snapshot could predate a change), which keeps
//! it consistent with the table.

use std::sync::Arc;

use rusqlite::{Row, params};

use crate::error::StoreError;
use crate::events::FUZZY_MAX_DISTANCE;
use crate::model::{WatchEntry, WatchHit};
use crate::store::{Store, now_ms, truncate_chars};

/// Longest normalised plate accepted on the watch list.
const MAX_PLATE_LEN: usize = 32;
/// Longest list name.
const MAX_LIST_LEN: usize = 64;
/// Longest label (characters).
const MAX_LABEL_LEN: usize = 256;
/// Longest notes (characters).
const MAX_NOTES_LEN: usize = 4096;
/// List used when none is given.
const DEFAULT_LIST: &str = "blacklist";

const WATCH_COLUMNS: &str = "id, owner, plate, list, label, notes, fuzzy, created_ms, expires_ms";

impl Store {
    /// Adds a plate to a list and returns the stored entry.
    ///
    /// The plate is normalised (`ka-05 mn 1234` → `KA05MN1234`), the list name is trimmed
    /// and lowercased (empty → `blacklist`), empty label/notes become `None`, and
    /// `created_ms <= 0` becomes now; the given `id` is ignored. Adding a plate that is
    /// already on the same list of the same owner updates that entry (label, notes, fuzzy, expiry) and
    /// keeps its id and creation time, so repeated adds never create duplicates.
    ///
    /// Errors with [`StoreError::InvalidInput`] when the plate is empty after
    /// normalisation or any field is over-long.
    pub fn watch_add(&self, e: WatchEntry) -> anyhow::Result<WatchEntry> {
        let e = normalise_entry(e, now_ms())?;
        let conn = self.conn.lock();
        let saved = conn
            .prepare_cached(&format!(
                "INSERT INTO watchlist (owner, plate, list, label, notes, fuzzy, created_ms, expires_ms) \
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8) \
                 ON CONFLICT (owner, plate, list) DO UPDATE SET label = excluded.label, \
                 notes = excluded.notes, fuzzy = excluded.fuzzy, expires_ms = excluded.expires_ms \
                 RETURNING {WATCH_COLUMNS}"
            ))?
            .query_row(
                params![e.owner, e.plate, e.list, e.label, e.notes, e.fuzzy, e.created_ms, e.expires_ms],
                watch_from_row,
            )?;
        self.invalidate_watch_cache();
        drop(conn);
        Ok(saved)
    }

    /// Removes an entry of any owner; `false` when no entry has this id.
    pub fn watch_remove(&self, id: i64) -> anyhow::Result<bool> {
        let conn = self.conn.lock();
        let removed = conn.prepare_cached("DELETE FROM watchlist WHERE id = ?1")?.execute([id])? > 0;
        if removed {
            self.invalidate_watch_cache();
        }
        Ok(removed)
    }

    /// Every entry of every owner, expired ones included, in id order.
    pub fn watch_list(&self) -> anyhow::Result<Vec<WatchEntry>> {
        self.read(load_entries)
    }

    /// The operator's watch list entries matching a plate read, best match first (those of
    /// a company: [`watch_check_for`](Self::watch_check_for)).
    ///
    /// The read is normalised first. An entry matches exactly (distance `0.0`), or — when
    /// the entry is `fuzzy` — when [`anpr_plate::ocr_distance`] is at most
    /// [`FUZZY_MAX_DISTANCE`] (`1.0`). Expired entries (`expires_ms <= now`) never match,
    /// and an empty read matches nothing.
    pub fn watch_check(&self, plate: &str) -> anyhow::Result<Vec<WatchHit>> {
        self.watch_matches("", plate)
    }

    /// [`watch_check`](Self::watch_check) on the entries of `owner`.
    pub(crate) fn watch_matches(&self, owner: &str, plate: &str) -> anyhow::Result<Vec<WatchHit>> {
        let plate = anpr_plate::normalise(plate);
        if plate.is_empty() {
            return Ok(Vec::new());
        }
        let entries = self.watch_entries()?;
        Ok(match_watchlist(entries.iter().filter(|e| e.owner == owner), &plate, now_ms()))
    }

    /// The cached watch list, loading it when the cache is empty.
    fn watch_entries(&self) -> anyhow::Result<Arc<Vec<WatchEntry>>> {
        if let Some(cached) = self.watch_cache.read().as_ref() {
            return Ok(Arc::clone(cached));
        }
        let conn = self.conn.lock();
        if let Some(cached) = self.watch_cache.read().as_ref() {
            return Ok(Arc::clone(cached));
        }
        let entries = Arc::new(load_entries(&conn)?);
        *self.watch_cache.write() = Some(Arc::clone(&entries));
        Ok(entries)
    }

    /// Drops the cache; callers hold the connection lock.
    pub(crate) fn invalidate_watch_cache(&self) {
        *self.watch_cache.write() = None;
    }
}

fn load_entries(conn: &rusqlite::Connection) -> anyhow::Result<Vec<WatchEntry>> {
    let mut st = conn.prepare_cached(&format!("SELECT {WATCH_COLUMNS} FROM watchlist ORDER BY id"))?;
    let rows = st.query_map([], watch_from_row)?;
    Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
}

/// The entries of one owner, in id order.
pub(crate) fn entries_of(conn: &rusqlite::Connection, owner: &str) -> anyhow::Result<Vec<WatchEntry>> {
    let mut st = conn.prepare_cached(&format!("SELECT {WATCH_COLUMNS} FROM watchlist WHERE owner = ?1 ORDER BY id"))?;
    let rows = st.query_map([owner], watch_from_row)?;
    Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
}

fn watch_from_row(row: &Row<'_>) -> rusqlite::Result<WatchEntry> {
    Ok(WatchEntry {
        id: row.get(0)?,
        owner: row.get(1)?,
        plate: row.get(2)?,
        list: row.get(3)?,
        label: row.get(4)?,
        notes: row.get(5)?,
        fuzzy: row.get::<_, i64>(6)? != 0,
        created_ms: row.get(7)?,
        expires_ms: row.get(8)?,
    })
}

/// Validates and normalises an entry for storage (see [`Store::watch_add`]).
fn normalise_entry(mut e: WatchEntry, now: i64) -> Result<WatchEntry, StoreError> {
    e.plate = anpr_plate::normalise(&e.plate);
    if e.plate.is_empty() {
        return Err(StoreError::invalid("watch list plate has no letters or digits"));
    }
    if e.plate.len() > MAX_PLATE_LEN {
        return Err(StoreError::invalid(format!("watch list plate is longer than {MAX_PLATE_LEN} characters")));
    }
    e.list = e.list.trim().to_lowercase();
    if e.list.is_empty() {
        e.list = DEFAULT_LIST.to_owned();
    }
    if e.list.chars().count() > MAX_LIST_LEN || e.list.chars().any(char::is_control) {
        return Err(StoreError::invalid(format!(
            "watch list name must be at most {MAX_LIST_LEN} characters without control characters"
        )));
    }
    e.label = clean_text(e.label, MAX_LABEL_LEN, "label")?;
    e.notes = clean_text(e.notes, MAX_NOTES_LEN, "notes")?;
    if e.created_ms <= 0 {
        e.created_ms = now;
    }
    Ok(e)
}

/// Trims optional free text; empty → `None`, over-long → error.
fn clean_text(v: Option<String>, max_chars: usize, field: &str) -> Result<Option<String>, StoreError> {
    let Some(v) = v.map(|s| s.trim().to_owned()).filter(|s| !s.is_empty()) else {
        return Ok(None);
    };
    if truncate_chars(&v, max_chars).len() != v.len() {
        return Err(StoreError::invalid(format!("watch list {field} is longer than {max_chars} characters")));
    }
    Ok(Some(v))
}

/// Entries of `entries` matching the normalised `plate` at time `now`, best first.
fn match_watchlist<'a>(entries: impl IntoIterator<Item = &'a WatchEntry>, plate: &str, now: i64) -> Vec<WatchHit> {
    let mut hits: Vec<WatchHit> = entries
        .into_iter()
        .filter(|e| e.expires_ms.is_none_or(|exp| exp > now))
        .filter_map(|e| {
            let distance = if e.plate == plate {
                0.0
            } else if e.fuzzy && anpr_plate::fuzzy_match(plate, &e.plate, FUZZY_MAX_DISTANCE) {
                anpr_plate::ocr_distance(plate, &e.plate)
            } else {
                return None;
            };
            Some(WatchHit {
                entry_id: e.id,
                list: e.list.clone(),
                plate: e.plate.clone(),
                label: e.label.clone(),
                distance,
            })
        })
        .collect();
    hits.sort_by(|a, b| a.distance.total_cmp(&b.distance).then(a.entry_id.cmp(&b.entry_id)));
    hits
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(id: i64, plate: &str, fuzzy: bool, expires_ms: Option<i64>) -> WatchEntry {
        WatchEntry {
            id,
            owner: String::new(),
            plate: plate.to_owned(),
            list: "blacklist".into(),
            label: None,
            notes: None,
            fuzzy,
            created_ms: 1,
            expires_ms,
        }
    }

    #[test]
    fn exact_fuzzy_and_expiry() {
        let entries = [
            entry(1, "KA05MN1234", false, None),
            entry(2, "MH12DE1433", true, None),
            entry(3, "DL3CAB1234", true, Some(1_000)),
            entry(4, "TN09ZZ0001", true, Some(5_000)),
        ];
        let hits = match_watchlist(&entries, "KA05MN1234", 2_000);
        assert_eq!(hits.len(), 1);
        assert_eq!((hits[0].entry_id, hits[0].distance), (1, 0.0));
        // entry 1 is exact-only: a confusable read does not match it
        assert!(match_watchlist(&entries, "KAO5MN1234", 2_000).is_empty());
        // entry 2 is fuzzy: '4' and 'A' are confusable (0.3)
        let hits = match_watchlist(&entries, "MH12DE1A33", 2_000);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].entry_id, 2);
        assert!((hits[0].distance - 0.3).abs() < 1e-6);
        // one arbitrary substitution is still within 1.0, two are not
        assert_eq!(match_watchlist(&entries, "MH12DE1439", 2_000).len(), 1);
        assert!(match_watchlist(&entries, "MH12DE1999", 2_000).is_empty());
        // expiry
        assert!(match_watchlist(&entries, "DL3CAB1234", 2_000).is_empty());
        assert_eq!(match_watchlist(&entries, "TN09ZZ0001", 2_000).len(), 1);
        assert!(match_watchlist(&entries, "TN09ZZ0001", 5_000).is_empty());
    }

    #[test]
    fn hits_are_sorted_best_first() {
        let entries = [entry(7, "KA05MN1234", true, None), entry(3, "KA05MN1284", true, None)];
        let hits = match_watchlist(&entries, "KA05MN1284", 0);
        assert_eq!(hits.iter().map(|h| h.entry_id).collect::<Vec<_>>(), vec![3, 7]);
    }

    #[test]
    fn entries_are_normalised_and_validated() {
        let e = normalise_entry(
            WatchEntry {
                id: 99,
                owner: String::new(),
                plate: " ka-05 mn 1234 ".into(),
                list: "  WhiteList ".into(),
                label: Some("  ".into()),
                notes: Some(" note ".into()),
                fuzzy: true,
                created_ms: 0,
                expires_ms: None,
            },
            42,
        )
        .expect("valid entry");
        assert_eq!(e.plate, "KA05MN1234");
        assert_eq!(e.list, "whitelist");
        assert_eq!(e.label, None);
        assert_eq!(e.notes.as_deref(), Some("note"));
        assert_eq!(e.created_ms, 42);

        let mut bad = e.clone();
        bad.plate = "--".into();
        assert!(normalise_entry(bad, 1).is_err());
        let mut bad = e.clone();
        bad.plate = "A".repeat(33);
        assert!(normalise_entry(bad, 1).is_err());
        let mut bad = e.clone();
        bad.label = Some("x".repeat(257));
        assert!(normalise_entry(bad, 1).is_err());
        let mut empty_list = e;
        empty_list.list = " ".into();
        assert_eq!(normalise_entry(empty_list, 1).expect("valid").list, "blacklist");
    }
}
