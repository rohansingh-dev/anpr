//! Companies that use the API: their keys, limits and daily usage.
//!
//! A company owns everything whose camera id starts with `<company id>.`; there is no
//! second place that could disagree. Keys are stored as SHA-256 only.

use anyhow::Context;
use rusqlite::{Connection, OptionalExtension, Row, params};

use crate::error::StoreError;
use crate::events::first_camera;
use crate::model::{ApiKey, Company, EventRecord, UsageDay, WatchEntry, WatchHit};
use crate::store::{Store, now_ms, to_u32, truncate_chars};
use crate::watchlist::entries_of;

/// Longest company id (`^[a-z0-9][a-z0-9-]{0,22}$`).
const MAX_COMPANY_ID_LEN: usize = 23;
/// Ids that would be mistaken for something else in addresses and camera ids.
const RESERVED_IDS: [&str; 4] = ["admin", "api", "upload", "test"];
/// Longest name of a company or key (characters).
const MAX_NAME_LEN: usize = 200;
/// Longest contact (characters).
const MAX_CONTACT_LEN: usize = 1_000;
/// Hex digits of a SHA-256.
const KEY_HASH_LEN: usize = 64;

const COMPANY_COLUMNS: &str = "id, name, contact, enabled, requests_per_minute, images_per_day, \
     max_cameras, allow_lan, expires_ms, created_ms, updated_ms";

impl Store {
    /// Adds a company with its first key, both or neither.
    ///
    /// Names and contact are trimmed and non-positive times become now. Errors:
    /// [`StoreError::CompanyIdInUse`](crate::StoreError::CompanyIdInUse) when the
    /// id exists or [`camera_prefix_in_use`](Self::camera_prefix_in_use) says that old
    /// cameras or events still carry it, `InvalidInput` for a malformed or reserved id, an
    /// empty name or a key that is not one of this company.
    pub fn company_insert(&self, c: &Company, first_key: &ApiKey) -> anyhow::Result<()> {
        check_company_id(&c.id)?;
        if first_key.company_id != c.id {
            return Err(StoreError::invalid("the first key belongs to another company").into());
        }
        let name = clean(&c.name, MAX_NAME_LEN, "company name")?;
        let contact = clean_optional(&c.contact, MAX_CONTACT_LEN, "contact")?;
        let now = now_ms();
        let mut conn = self.conn.lock();
        let tx = conn.transaction()?;
        if company_exists(&tx, &c.id)? || prefix_in_use(&tx, &format!("{}.", c.id))? {
            return Err(StoreError::CompanyIdInUse(c.id.clone()).into());
        }
        // A request still running while an earlier company with this id was deleted may
        // have left something behind; the new company must not inherit it.
        delete_belongings(&tx, &c.id)?;
        tx.execute(
            &format!("INSERT INTO companies ({COMPANY_COLUMNS}) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)"),
            params![
                c.id,
                name,
                contact,
                c.enabled,
                c.requests_per_minute,
                c.images_per_day,
                c.max_cameras,
                c.allow_lan,
                c.expires_ms,
                or_now(c.created_ms, now),
                or_now(c.updated_ms, now),
            ],
        )
        .with_context(|| format!("saving company '{}'", c.id))?;
        insert_key(&tx, first_key, now)?;
        tx.commit()?;
        self.invalidate_watch_cache();
        Ok(())
    }

    /// Saves everything except `id` and `created_ms`; `false` when the id is unknown.
    pub fn company_update(&self, c: &Company) -> anyhow::Result<bool> {
        let name = clean(&c.name, MAX_NAME_LEN, "company name")?;
        let contact = clean_optional(&c.contact, MAX_CONTACT_LEN, "contact")?;
        let changed = self
            .conn
            .lock()
            .prepare_cached(
                "UPDATE companies SET name = ?2, contact = ?3, enabled = ?4, requests_per_minute = ?5, \
                 images_per_day = ?6, max_cameras = ?7, allow_lan = ?8, expires_ms = ?9, updated_ms = ?10 \
                 WHERE id = ?1",
            )?
            .execute(params![
                c.id,
                name,
                contact,
                c.enabled,
                c.requests_per_minute,
                c.images_per_day,
                c.max_cameras,
                c.allow_lan,
                c.expires_ms,
                or_now(c.updated_ms, now_ms()),
            ])
            .with_context(|| format!("saving company '{}'", c.id))?;
        Ok(changed > 0)
    }

    /// Removes a company with its keys, usage, cameras, watch list, webhooks and their
    /// queued deliveries, in one transaction. Events and pictures stay (see
    /// [`delete_events_of`](Self::delete_events_of)). `false` when the id is unknown.
    pub fn company_delete(&self, id: &str) -> anyhow::Result<bool> {
        let mut conn = self.conn.lock();
        let tx = conn.transaction()?;
        if !company_exists(&tx, id)? {
            return Ok(false);
        }
        delete_belongings(&tx, id)?;
        // `/` follows `.`, so this is every id starting with `<company id>.`.
        tx.execute("DELETE FROM cameras WHERE id >= ?1 || '.' AND id < ?1 || '/'", [id])?;
        tx.execute("DELETE FROM companies WHERE id = ?1", [id])?;
        tx.commit().with_context(|| format!("deleting company '{id}'"))?;
        self.invalidate_watch_cache();
        Ok(true)
    }

    /// All companies by name (then id).
    pub fn company_list(&self) -> anyhow::Result<Vec<Company>> {
        self.read(|conn| {
            let mut st = conn.prepare_cached(&format!(
                "SELECT {COMPANY_COLUMNS} FROM companies ORDER BY name COLLATE NOCASE, id"
            ))?;
            let rows = st.query_map([], company_from_row)?;
            Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
        })
    }

    /// Adds a key to an existing company; `InvalidInput` when there is no such company or
    /// `key_hash` is not a SHA-256 in lowercase hex.
    pub fn api_key_insert(&self, k: &ApiKey) -> anyhow::Result<()> {
        let mut conn = self.conn.lock();
        let tx = conn.transaction()?;
        if !company_exists(&tx, &k.company_id)? {
            return Err(StoreError::invalid(format!("there is no company '{}'", k.company_id)).into());
        }
        insert_key(&tx, k, now_ms())?;
        tx.commit()?;
        Ok(())
    }

    /// Removes a key; `false` when this company has no such key.
    pub fn api_key_delete(&self, company_id: &str, key_id: &str) -> anyhow::Result<bool> {
        let conn = self.conn.lock();
        Ok(conn
            .prepare_cached("DELETE FROM api_keys WHERE id = ?1 AND company_id = ?2")?
            .execute([key_id, company_id])?
            > 0)
    }

    /// All keys, oldest first.
    pub fn api_key_list(&self) -> anyhow::Result<Vec<ApiKey>> {
        self.read(|conn| {
            let mut st = conn.prepare_cached(
                "SELECT id, company_id, name, key_hash, hint, created_ms, last_used_ms FROM api_keys \
                 ORDER BY created_ms, id",
            )?;
            let rows = st.query_map([], |r| {
                Ok(ApiKey {
                    id: r.get(0)?,
                    company_id: r.get(1)?,
                    name: r.get(2)?,
                    key_hash: r.get(3)?,
                    hint: r.get(4)?,
                    created_ms: r.get(5)?,
                    last_used_ms: r.get(6)?,
                })
            })?;
            Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
        })
    }

    /// Adds counters to the stored usage (one transaction) and sets the last use of keys
    /// (`(key id, time)`; never moved backwards). Rows of unknown companies are ignored.
    pub fn usage_add(&self, rows: &[UsageDay], keys_used: &[(String, i64)]) -> anyhow::Result<()> {
        if rows.is_empty() && keys_used.is_empty() {
            return Ok(());
        }
        let mut conn = self.conn.lock();
        let tx = conn.transaction()?;
        {
            let mut st = tx.prepare_cached(
                "INSERT INTO company_usage (company_id, day, requests, images, plates, errors, busy_ms) \
                 SELECT ?1, ?2, ?3, ?4, ?5, ?6, ?7 WHERE EXISTS (SELECT 1 FROM companies WHERE id = ?1) \
                 ON CONFLICT (company_id, day) DO UPDATE SET requests = requests + excluded.requests, \
                 images = images + excluded.images, plates = plates + excluded.plates, \
                 errors = errors + excluded.errors, busy_ms = busy_ms + excluded.busy_ms",
            )?;
            for u in rows {
                st.execute(params![
                    u.company_id,
                    u.day,
                    count_to_sql(u.requests),
                    count_to_sql(u.images),
                    count_to_sql(u.plates),
                    count_to_sql(u.errors),
                    count_to_sql(u.busy_ms),
                ])?;
            }
            let mut st = tx.prepare_cached(
                "UPDATE api_keys SET last_used_ms = MAX(COALESCE(last_used_ms, ?2), ?2) WHERE id = ?1",
            )?;
            for (id, used_ms) in keys_used {
                st.execute(params![id, used_ms])?;
            }
        }
        tx.commit().context("saving usage")
    }

    /// Usage from `from_day` (`YYYY-MM-DD`, inclusive) on, by company and day; of one
    /// company when given.
    pub fn usage_list(&self, company_id: Option<&str>, from_day: &str) -> anyhow::Result<Vec<UsageDay>> {
        self.read(|conn| {
            let mut st = conn.prepare_cached(if company_id.is_some() {
                "SELECT company_id, day, requests, images, plates, errors, busy_ms FROM company_usage \
                 WHERE company_id = ?2 AND day >= ?1 ORDER BY company_id, day"
            } else {
                "SELECT company_id, day, requests, images, plates, errors, busy_ms FROM company_usage \
                 WHERE day >= ?1 ORDER BY company_id, day"
            })?;
            let rows = match company_id {
                Some(id) => st.query_map([from_day, id], usage_from_row)?,
                None => st.query_map([from_day], usage_from_row)?,
            };
            Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
        })
    }

    /// Whether any camera or stored event has an id starting with `prefix`. Ignores upper
    /// and lower case: picture folders of `ACME.x` and `acme.x` are the same on Windows.
    pub fn camera_prefix_in_use(&self, prefix: &str) -> anyhow::Result<bool> {
        self.read(|conn| Ok(prefix_in_use(conn, prefix)?))
    }

    /// Deletes every event of cameras whose id starts with exactly `prefix`, and their
    /// pictures, in small steps. Returns `(events, files, files that are still there)`: one
    /// that another program has open cannot be deleted on Windows; call this again later.
    /// An empty prefix is refused.
    ///
    /// Events stored while it runs may stay. Pictures an event names outside its own
    /// camera's folder are left alone.
    pub fn delete_events_of(&self, prefix: &str) -> anyhow::Result<(u64, u64, u64)> {
        if prefix.is_empty() {
            return Err(StoreError::invalid("the camera prefix is empty").into());
        }
        self.purge_events_of(prefix)
    }

    /// Like [`insert_event`](Self::insert_event), checked against the watch list of
    /// `owner` (a company id, or empty for the operator).
    pub fn insert_event_for(&self, owner: &str, ev: &mut EventRecord) -> anyhow::Result<()> {
        self.insert_checked(owner, ev)
    }

    /// Removes a watch list entry of `owner`; `false` when it has no such entry.
    pub fn watch_remove_for(&self, owner: &str, id: i64) -> anyhow::Result<bool> {
        let conn = self.conn.lock();
        let removed = conn
            .prepare_cached("DELETE FROM watchlist WHERE id = ?1 AND owner = ?2")?
            .execute(params![id, owner])?
            > 0;
        if removed {
            self.invalidate_watch_cache();
        }
        Ok(removed)
    }

    /// The watch list of `owner`, in id order.
    pub fn watch_list_for(&self, owner: &str) -> anyhow::Result<Vec<WatchEntry>> {
        self.read(|conn| entries_of(conn, owner))
    }

    /// Entries of `owner`'s watch list matching a plate, best match first.
    pub fn watch_check_for(&self, owner: &str, plate: &str) -> anyhow::Result<Vec<WatchHit>> {
        self.watch_matches(owner, plate)
    }

    /// [`stats`](Self::stats) over the cameras whose id starts with exactly
    /// `camera_prefix` (`None` = all).
    pub fn stats_for(&self, camera_prefix: Option<&str>, from_ms: i64, to_ms: i64) -> anyhow::Result<serde_json::Value> {
        self.stats_of(camera_prefix.filter(|p| !p.is_empty()), from_ms, to_ms)
    }
}

/// Checks a new company id: `^[a-z0-9][a-z0-9-]{0,22}$` and not reserved.
fn check_company_id(id: &str) -> Result<(), StoreError> {
    let allowed = |b: u8| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-';
    if id.is_empty() || id.len() > MAX_COMPANY_ID_LEN || id.starts_with('-') || !id.bytes().all(allowed) {
        return Err(StoreError::invalid(format!(
            "a company id has 1-{MAX_COMPANY_ID_LEN} characters: a-z, 0-9 and '-', not starting with '-'"
        )));
    }
    if RESERVED_IDS.contains(&id) {
        return Err(StoreError::invalid(format!("the company id '{id}' is reserved")));
    }
    Ok(())
}

/// Trims a text and checks its length; empty is allowed.
fn clean_optional<'a>(text: &'a str, max_chars: usize, field: &str) -> Result<&'a str, StoreError> {
    let text = text.trim();
    if truncate_chars(text, max_chars).len() != text.len() {
        return Err(StoreError::invalid(format!("{field} is longer than {max_chars} characters")));
    }
    Ok(text)
}

/// Trims a text and checks its length; empty is an error.
fn clean<'a>(text: &'a str, max_chars: usize, field: &str) -> Result<&'a str, StoreError> {
    let text = clean_optional(text, max_chars, field)?;
    if text.is_empty() {
        return Err(StoreError::invalid(format!("{field} is empty")));
    }
    Ok(text)
}

fn or_now(ms: i64, now: i64) -> i64 {
    if ms > 0 { ms } else { now }
}

/// A counter as a SQLite integer (saturating).
fn count_to_sql(n: u64) -> i64 {
    i64::try_from(n).unwrap_or(i64::MAX)
}

fn company_exists(conn: &Connection, id: &str) -> rusqlite::Result<bool> {
    let found = conn.prepare_cached("SELECT 1 FROM companies WHERE id = ?1")?.query_row([id], |_| Ok(())).optional()?;
    Ok(found.is_some())
}

/// Validates and stores a key; the caller has checked the company.
fn insert_key(conn: &Connection, k: &ApiKey, now: i64) -> anyhow::Result<()> {
    if k.id.trim().is_empty() {
        return Err(StoreError::invalid("the key id is empty").into());
    }
    // Guards the promise that a key itself is never stored.
    if k.key_hash.len() != KEY_HASH_LEN || !k.key_hash.bytes().all(|b| b.is_ascii_digit() || matches!(b, b'a'..=b'f')) {
        return Err(StoreError::invalid("key_hash must be a SHA-256 in lowercase hex").into());
    }
    let name = clean(&k.name, MAX_NAME_LEN, "key name")?;
    conn.prepare_cached(
        "INSERT INTO api_keys (id, company_id, name, key_hash, hint, created_ms, last_used_ms) \
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
    )?
    .execute(params![k.id, k.company_id, name, k.key_hash, k.hint, or_now(k.created_ms, now), k.last_used_ms])
    .with_context(|| format!("saving key '{}'", k.id))?;
    Ok(())
}

/// Deletes the keys, usage, watch list, webhooks and queued deliveries of a company.
fn delete_belongings(conn: &Connection, id: &str) -> rusqlite::Result<()> {
    // The status list lets `idx_outbox_due` find the rows.
    conn.execute(
        "DELETE FROM webhook_outbox WHERE status IN ('pending', 'delivered', 'dead') \
         AND endpoint_url IN (SELECT id FROM webhooks WHERE owner = ?1)",
        [id],
    )?;
    conn.execute("DELETE FROM webhooks WHERE owner = ?1", [id])?;
    conn.execute("DELETE FROM watchlist WHERE owner = ?1", [id])?;
    conn.execute("DELETE FROM company_usage WHERE company_id = ?1", [id])?;
    conn.execute("DELETE FROM api_keys WHERE company_id = ?1", [id])?;
    Ok(())
}

/// See [`Store::camera_prefix_in_use`]: walks the distinct camera ids, one index step each.
fn prefix_in_use(conn: &Connection, prefix: &str) -> rusqlite::Result<bool> {
    let prefix = prefix.to_lowercase();
    let uses = |id: &str| id.to_lowercase().starts_with(&prefix);
    {
        let mut st = conn.prepare_cached("SELECT id FROM cameras")?;
        let mut rows = st.query([])?;
        while let Some(row) = rows.next()? {
            if uses(&row.get::<_, String>(0)?) {
                return Ok(true);
            }
        }
    }
    let mut next = first_camera(conn, ">=", "")?;
    while let Some(camera) = next {
        if uses(&camera) {
            return Ok(true);
        }
        next = first_camera(conn, ">", &camera)?;
    }
    Ok(false)
}

fn company_from_row(row: &Row<'_>) -> rusqlite::Result<Company> {
    Ok(Company {
        id: row.get(0)?,
        name: row.get(1)?,
        contact: row.get(2)?,
        enabled: row.get::<_, i64>(3)? != 0,
        requests_per_minute: to_u32(row.get(4)?),
        images_per_day: to_u32(row.get(5)?),
        max_cameras: to_u32(row.get(6)?),
        allow_lan: row.get::<_, i64>(7)? != 0,
        expires_ms: row.get(8)?,
        created_ms: row.get(9)?,
        updated_ms: row.get(10)?,
    })
}

fn usage_from_row(row: &Row<'_>) -> rusqlite::Result<UsageDay> {
    let count = |i: usize| -> rusqlite::Result<u64> { Ok(u64::try_from(row.get::<_, i64>(i)?).unwrap_or(0)) };
    Ok(UsageDay {
        company_id: row.get(0)?,
        day: row.get(1)?,
        requests: count(2)?,
        images: count(3)?,
        plates: count(4)?,
        errors: count(5)?,
        busy_ms: count(6)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn company_ids_are_checked() {
        for good in ["a", "7", "acme", "acme-pune-2", "admin2", "a-", &"x".repeat(23)] {
            assert!(check_company_id(good).is_ok(), "{good}");
        }
        for bad in ["", "-a", "Acme", "ac me", "acme.", "a_b", "é", "a/b", "admin", "api", "upload", "test", &"x".repeat(24)] {
            assert!(check_company_id(bad).is_err(), "{bad}");
        }
    }
}
