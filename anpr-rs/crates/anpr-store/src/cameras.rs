//! Camera registry: the server's camera definitions, persisted as opaque JSON.

use anyhow::Context;
use rusqlite::{OptionalExtension, Row, params};

use crate::error::StoreError;
use crate::model::StoredCamera;
use crate::store::{Store, now_ms};

/// Longest accepted camera id.
const MAX_CAMERA_ID_LEN: usize = 128;

impl Store {
    /// Inserts or replaces a camera.
    ///
    /// An existing camera keeps its original `created_ms`; name, config, enabled flag and
    /// `updated_ms` are replaced. Non-positive timestamps become now, an empty name
    /// becomes the id. Errors with [`StoreError::InvalidInput`] for an empty, over-long
    /// or control-character id.
    pub fn camera_upsert(&self, c: &StoredCamera) -> anyhow::Result<()> {
        let id = c.id.as_str();
        if id.trim().is_empty() || id.len() > MAX_CAMERA_ID_LEN || id.chars().any(char::is_control) {
            return Err(StoreError::invalid(format!(
                "camera id must be 1-{MAX_CAMERA_ID_LEN} bytes without control characters"
            ))
            .into());
        }
        let now = now_ms();
        let name = if c.name.trim().is_empty() { id } else { c.name.trim() };
        let config = serde_json::to_string(&c.config).context("serialising camera config")?;
        let created = if c.created_ms > 0 { c.created_ms } else { now };
        let updated = if c.updated_ms > 0 { c.updated_ms } else { now };
        let conn = self.conn.lock();
        conn.prepare_cached(
            "INSERT INTO cameras (id, name, config, enabled, created_ms, updated_ms) \
             VALUES (?1, ?2, ?3, ?4, ?5, ?6) \
             ON CONFLICT (id) DO UPDATE SET name = excluded.name, config = excluded.config, \
             enabled = excluded.enabled, updated_ms = excluded.updated_ms",
        )?
        .execute(params![id, name, config, c.enabled, created, updated])
        .with_context(|| format!("saving camera '{id}'"))?;
        Ok(())
    }

    /// Saves name, config and `enabled` of a camera that exists; `false` when it has been
    /// deleted in the meantime, which it then stays.
    pub fn camera_update(&self, c: &StoredCamera) -> anyhow::Result<bool> {
        let name = if c.name.trim().is_empty() { c.id.as_str() } else { c.name.trim() };
        let config = serde_json::to_string(&c.config).context("serialising camera config")?;
        let updated = if c.updated_ms > 0 { c.updated_ms } else { now_ms() };
        let conn = self.conn.lock();
        let changed = conn
            .prepare_cached("UPDATE cameras SET name = ?2, config = ?3, enabled = ?4, updated_ms = ?5 WHERE id = ?1")?
            .execute(params![c.id, name, config, c.enabled, updated])
            .with_context(|| format!("saving camera '{}'", c.id))?;
        Ok(changed > 0)
    }

    /// The number for the next vehicle of a camera (`extra.track_id` of its events): one more
    /// than the highest ever stored, so a number is never used twice, whatever was restarted
    /// or deleted.
    pub fn next_vehicle_number(&self, camera_id: &str) -> anyhow::Result<u64> {
        let conn = self.conn.lock();
        let last: Option<i64> = conn
            .prepare_cached("SELECT last FROM vehicle_numbers WHERE camera_id = ?1")?
            .query_row([camera_id], |r| r.get(0))
            .optional()?;
        Ok(last.and_then(|n| u64::try_from(n).ok()).unwrap_or(0).saturating_add(1))
    }

    /// Deletes a camera; `false` when it did not exist. Its events and evidence stay.
    pub fn camera_delete(&self, id: &str) -> anyhow::Result<bool> {
        let conn = self.conn.lock();
        Ok(conn.prepare_cached("DELETE FROM cameras WHERE id = ?1")?.execute([id])? > 0)
    }

    /// One camera; `None` when there is none with this id. A stored config that is not valid
    /// JSON is returned as `null`, as by [`camera_list`](Self::camera_list).
    pub fn camera_get(&self, id: &str) -> anyhow::Result<Option<StoredCamera>> {
        self.read(|conn| {
            let mut st = conn.prepare_cached(
                "SELECT id, name, config, enabled, created_ms, updated_ms FROM cameras WHERE id = ?1",
            )?;
            Ok(st.query_row([id], camera_from_row).optional()?)
        })
    }

    /// Ids of the cameras that start with `prefix`.
    pub fn camera_ids(&self, prefix: &str) -> anyhow::Result<Vec<String>> {
        self.read(|conn| {
            let mut st = conn.prepare_cached("SELECT id FROM cameras WHERE substr(id, 1, length(?1)) = ?1 ORDER BY id")?;
            let ids = st.query_map([prefix], |r| r.get(0))?;
            Ok(ids.collect::<rusqlite::Result<Vec<_>>>()?)
        })
    }

    /// All cameras, oldest first (then by id).
    ///
    /// A row whose stored config is not valid JSON is returned with `config: null` (and a
    /// warning is logged) instead of failing the whole listing.
    pub fn camera_list(&self) -> anyhow::Result<Vec<StoredCamera>> {
        self.read(|conn| {
            let mut st = conn.prepare_cached(
                "SELECT id, name, config, enabled, created_ms, updated_ms FROM cameras ORDER BY created_ms, id",
            )?;
            let rows = st.query_map([], camera_from_row)?;
            Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
        })
    }
}

fn camera_from_row(row: &Row<'_>) -> rusqlite::Result<StoredCamera> {
    let id: String = row.get(0)?;
    let raw: String = row.get(2)?;
    let config = serde_json::from_str(&raw).unwrap_or_else(|e| {
        tracing::warn!(camera = %id, error = %e, "stored camera config is not valid JSON");
        serde_json::Value::Null
    });
    Ok(StoredCamera {
        id,
        name: row.get(1)?,
        config,
        enabled: row.get::<_, i64>(3)? != 0,
        created_ms: row.get(4)?,
        updated_ms: row.get(5)?,
    })
}
