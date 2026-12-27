//! Webhooks added through the API or the dashboard (table `webhooks`).
//!
//! `config` holds the whole [`WebhookEndpoint`] as JSON, including
//! the secret: the server has to sign every delivery with it.

use anyhow::Context;
use rusqlite::{OptionalExtension, params};

use crate::error::StoreError;
use crate::model::{StoredWebhook, WebhookEndpoint};
use crate::store::{Store, now_ms};
use crate::webhook::clean_stored;

impl Store {
    /// Saves a webhook and returns the stored row. A webhook of the same owner with the
    /// same URL is replaced and keeps its `id` and `created_ms`. An empty `id` gets
    /// `wh_<uuid>`.
    ///
    /// The `id` of a stored webhook of the same owner changes that one, also its URL.
    /// Lists are trimmed, a zero timeout or attempt count becomes the default, and
    /// non-positive timestamps become now. Errors with [`StoreError::InvalidInput`] for
    /// everything [`WebhookDispatcher::add`](crate::WebhookDispatcher::add) refuses, for an
    /// `id` of another owner, and when the new URL belongs to another webhook of the owner.
    pub fn webhook_upsert(&self, h: &StoredWebhook) -> anyhow::Result<StoredWebhook> {
        let mut saved = h.clone();
        if saved.id.is_empty() {
            saved.id = format!("wh_{}", uuid::Uuid::new_v4().simple());
        }
        saved.endpoint = clean_stored(&saved)?;
        let now = now_ms();
        if saved.updated_ms <= 0 {
            saved.updated_ms = now;
        }
        if saved.created_ms <= 0 {
            saved.created_ms = now;
        }
        let config = serde_json::to_string(&saved.endpoint).context("serialising webhook config")?;

        let mut conn = self.conn.lock();
        let tx = conn.transaction()?;
        let same_id: Option<(String, i64)> = tx
            .prepare_cached("SELECT owner, created_ms FROM webhooks WHERE id = ?1")?
            .query_row([&h.id], |r| Ok((r.get(0)?, r.get(1)?)))
            .optional()?;
        let same_url: Option<(String, i64)> = tx
            .prepare_cached("SELECT id, created_ms FROM webhooks WHERE owner = ?1 AND url = ?2")?
            .query_row([&saved.owner, &saved.endpoint.url], |r| Ok((r.get(0)?, r.get(1)?)))
            .optional()?;
        match (same_id, same_url) {
            (Some((owner, _)), _) if owner != saved.owner => {
                return Err(StoreError::invalid("this webhook id belongs to another owner").into());
            }
            (Some(_), Some((id, _))) if id != saved.id => {
                return Err(StoreError::invalid("another webhook already uses this url").into());
            }
            (Some((_, created)), _) => saved.created_ms = created,
            (None, Some((id, created))) => (saved.id, saved.created_ms) = (id, created),
            (None, None) => {}
        }
        tx.prepare_cached(
            "INSERT INTO webhooks (id, owner, url, config, created_ms, updated_ms) \
             VALUES (?1, ?2, ?3, ?4, ?5, ?6) \
             ON CONFLICT (id) DO UPDATE SET url = excluded.url, config = excluded.config, \
             updated_ms = excluded.updated_ms",
        )?
        .execute(params![saved.id, saved.owner, saved.endpoint.url, config, saved.created_ms, saved.updated_ms])
        .with_context(|| format!("saving webhook '{}'", saved.id))?;
        tx.commit()?;
        Ok(saved)
    }

    /// Removes a webhook; `false` when the id is unknown. The dispatcher has to be told as
    /// well ([`WebhookDispatcher::remove`](crate::WebhookDispatcher::remove)).
    pub fn webhook_delete(&self, id: &str) -> anyhow::Result<bool> {
        let conn = self.conn.lock();
        Ok(conn.prepare_cached("DELETE FROM webhooks WHERE id = ?1")?.execute([id])? > 0)
    }

    /// All stored webhooks, oldest first.
    ///
    /// A row whose stored config cannot be read is left out (and an error is logged):
    /// without its limits and filters nothing may be sent to it.
    pub fn webhook_list(&self) -> anyhow::Result<Vec<StoredWebhook>> {
        self.read(|conn| {
            let mut st = conn.prepare_cached(
                "SELECT id, owner, url, config, created_ms, updated_ms FROM webhooks ORDER BY created_ms, id",
            )?;
            let mut rows = st.query([])?;
            let mut hooks = Vec::new();
            while let Some(r) = rows.next()? {
                let id: String = r.get(0)?;
                let config: String = r.get(3)?;
                match serde_json::from_str::<WebhookEndpoint>(&config) {
                    Ok(endpoint) => hooks.push(StoredWebhook {
                        id,
                        owner: r.get(1)?,
                        endpoint: WebhookEndpoint { url: r.get(2)?, ..endpoint },
                        created_ms: r.get(4)?,
                        updated_ms: r.get(5)?,
                    }),
                    Err(e) => tracing::error!(webhook = %id, error = %e, "stored webhook cannot be read; ignoring it"),
                }
            }
            Ok(hooks)
        })
    }
}
