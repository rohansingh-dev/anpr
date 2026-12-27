//! Webhook outbox table: durable delivery queue used by
//! [`WebhookDispatcher`](crate::WebhookDispatcher).
//!
//! Row life cycle: `pending` (due at `next_attempt_ms`) → `delivered`, or → `dead` after
//! the endpoint's last allowed attempt. Secrets are never stored; the body is stored
//! exactly as it is sent, so every attempt is signed over identical bytes. A delivered
//! row no longer needs its body, so it is emptied when the row is marked delivered;
//! dead rows keep theirs for inspection. Retention deletes finished rows
//! ([`Store::outbox_purge_finished`]).

use rusqlite::params;

use crate::store::{Store, to_u32, to_u64};

/// Rows deleted per statement by [`Store::outbox_purge_finished`] (short lock holds).
const PURGE_BATCH: i64 = 500;

/// A delivery to persist.
#[derive(Debug, Clone)]
pub(crate) struct NewDelivery {
    /// Public id sent as `X-ANPR-Delivery` (stable across retries).
    pub delivery_id: String,
    /// The endpoint's identity: its URL when it comes from the configuration file, its id
    /// (`wh_...`) when it is a stored webhook. Address and secret are looked up at send time.
    pub endpoint_url: String,
    /// Event kind sent as `X-ANPR-Event`.
    pub event_kind: String,
    /// Camera the event belongs to.
    pub camera_id: String,
    /// JSON body.
    pub body: String,
    /// Creation time; the first attempt is due immediately.
    pub created_ms: i64,
}

/// A pending delivery that is due.
#[derive(Debug, Clone)]
pub(crate) struct DueDelivery {
    /// Row id.
    pub id: i64,
    /// Public delivery id.
    pub delivery_id: String,
    /// Event kind.
    pub event_kind: String,
    /// JSON body.
    pub body: String,
    /// Attempts made so far.
    pub attempts: u32,
}

/// Rows per status.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct OutboxCounts {
    pub pending: i64,
    pub delivered: i64,
    pub dead: i64,
}

impl Store {
    /// Persists deliveries in one transaction (all or nothing).
    pub(crate) fn outbox_insert(&self, rows: &[NewDelivery]) -> anyhow::Result<()> {
        let mut conn = self.conn.lock();
        let tx = conn.transaction()?;
        {
            let mut st = tx.prepare_cached(
                "INSERT INTO webhook_outbox (delivery_id, endpoint_url, event_kind, camera_id, body, \
                 status, attempts, next_attempt_ms, created_ms, updated_ms) \
                 VALUES (?1, ?2, ?3, ?4, ?5, 'pending', 0, ?6, ?6, ?6)",
            )?;
            for r in rows {
                st.execute(params![r.delivery_id, r.endpoint_url, r.event_kind, r.camera_id, r.body, r.created_ms])?;
            }
        }
        tx.commit()?;
        Ok(())
    }

    /// Up to `limit` pending deliveries for `endpoint_url` (the identity, see
    /// [`NewDelivery::endpoint_url`]) that are due at `now`, oldest
    /// schedule first.
    pub(crate) fn outbox_due(&self, endpoint_url: &str, now: i64, limit: usize) -> anyhow::Result<Vec<DueDelivery>> {
        let limit = i64::try_from(limit).unwrap_or(i64::MAX);
        self.read(|conn| {
            let mut st = conn.prepare_cached(
                "SELECT id, delivery_id, event_kind, body, attempts FROM webhook_outbox \
                 WHERE status = 'pending' AND endpoint_url = ?1 AND next_attempt_ms <= ?2 \
                 ORDER BY next_attempt_ms, id LIMIT ?3",
            )?;
            let rows = st.query_map(params![endpoint_url, now, limit], |r| {
                Ok(DueDelivery {
                    id: r.get(0)?,
                    delivery_id: r.get(1)?,
                    event_kind: r.get(2)?,
                    body: r.get(3)?,
                    attempts: to_u32(r.get(4)?),
                })
            })?;
            Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
        })
    }

    /// When the next pending delivery for `endpoint_url` is due, if any.
    pub(crate) fn outbox_next_due(&self, endpoint_url: &str) -> anyhow::Result<Option<i64>> {
        self.read(|conn| {
            Ok(conn
                .prepare_cached(
                    "SELECT MIN(next_attempt_ms) FROM webhook_outbox WHERE status = 'pending' AND endpoint_url = ?1",
                )?
                .query_row([endpoint_url], |r| r.get(0))?)
        })
    }

    /// Records a successful attempt and empties the body. Returns `false` when the row
    /// was no longer pending (nothing changed).
    pub(crate) fn outbox_mark_delivered(&self, id: i64, now: i64, http_status: u16) -> anyhow::Result<bool> {
        let conn = self.conn.lock();
        let changed = conn
            .prepare_cached(
                "UPDATE webhook_outbox SET status = 'delivered', body = '', attempts = attempts + 1, \
                 delivered_ms = ?2, updated_ms = ?2, last_status = ?3, last_error = NULL \
                 WHERE id = ?1 AND status = 'pending'",
            )?
            .execute(params![id, now, http_status])?;
        Ok(changed > 0)
    }

    /// Records a failed attempt: rescheduled at `retry_at`, or dead-lettered when `None`.
    /// Returns `false` when the row was no longer pending (nothing changed).
    pub(crate) fn outbox_mark_failed(
        &self,
        id: i64,
        now: i64,
        http_status: Option<u16>,
        error: &str,
        retry_at: Option<i64>,
    ) -> anyhow::Result<bool> {
        let conn = self.conn.lock();
        let changed = match retry_at {
            Some(at) => conn
                .prepare_cached(
                    "UPDATE webhook_outbox SET attempts = attempts + 1, next_attempt_ms = ?2, updated_ms = ?3, \
                     last_status = ?4, last_error = ?5 WHERE id = ?1 AND status = 'pending'",
                )?
                .execute(params![id, at, now, http_status, error])?,
            None => conn
                .prepare_cached(
                    "UPDATE webhook_outbox SET status = 'dead', attempts = attempts + 1, updated_ms = ?2, \
                     last_status = ?3, last_error = ?4 WHERE id = ?1 AND status = 'pending'",
                )?
                .execute(params![id, now, http_status, error])?,
        };
        Ok(changed > 0)
    }

    /// Deletes finished deliveries queued before the given times: `delivered` rows
    /// created before `delivered_before`, `dead` rows created before `dead_before`.
    /// Pending rows are never touched. Works in batches so each lock hold stays short;
    /// returns the number of rows deleted.
    pub(crate) fn outbox_purge_finished(&self, delivered_before: i64, dead_before: i64) -> anyhow::Result<u64> {
        let mut deleted = 0_u64;
        for (status, before) in [("delivered", delivered_before), ("dead", dead_before)] {
            loop {
                let n = self
                    .conn
                    .lock()
                    .prepare_cached(
                        "DELETE FROM webhook_outbox WHERE id IN (SELECT id FROM webhook_outbox \
                         WHERE status = ?1 AND created_ms < ?2 ORDER BY created_ms LIMIT ?3)",
                    )?
                    .execute(params![status, before, PURGE_BATCH])?;
                deleted += to_u64(n);
                if i64::try_from(n).unwrap_or(i64::MAX) < PURGE_BATCH {
                    break;
                }
            }
        }
        Ok(deleted)
    }

    /// Dead-letters all pending deliveries of one endpoint; returns how many there were.
    pub(crate) fn outbox_dead_letter(&self, endpoint_url: &str, now: i64, reason: &str) -> anyhow::Result<u64> {
        let conn = self.conn.lock();
        let changed = conn
            .prepare_cached(
                "UPDATE webhook_outbox SET status = 'dead', updated_ms = ?2, last_error = ?3 \
                 WHERE status = 'pending' AND endpoint_url = ?1",
            )?
            .execute(params![endpoint_url, now, reason])?;
        Ok(to_u64(changed))
    }

    /// Dead-letters pending deliveries whose endpoint is neither in `configured` nor a
    /// stored webhook; returns how many were affected.
    pub(crate) fn outbox_dead_letter_unconfigured(&self, configured: &[String], now: i64) -> anyhow::Result<u64> {
        let urls = {
            let conn = self.conn.lock();
            let mut st = conn.prepare_cached(
                "SELECT DISTINCT endpoint_url FROM webhook_outbox \
                 WHERE status = 'pending' AND endpoint_url NOT IN (SELECT id FROM webhooks)",
            )?;
            let rows = st.query_map([], |r| r.get::<_, String>(0))?;
            rows.collect::<rusqlite::Result<Vec<_>>>()?
        };
        let mut affected = 0;
        for url in urls.iter().filter(|u| !configured.contains(u)) {
            affected += self.outbox_dead_letter(url, now, "endpoint is no longer configured")?;
        }
        Ok(affected)
    }

    /// Number of rows per status.
    pub(crate) fn outbox_counts(&self) -> anyhow::Result<OutboxCounts> {
        self.read(|conn| {
            let mut st = conn.prepare_cached("SELECT status, COUNT(*) FROM webhook_outbox GROUP BY status")?;
            let rows = st.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)?)))?;
            let mut counts = OutboxCounts::default();
            for row in rows {
                let (status, n) = row?;
                match status.as_str() {
                    "pending" => counts.pending = n,
                    "delivered" => counts.delivered = n,
                    "dead" => counts.dead = n,
                    _ => {}
                }
            }
            Ok(counts)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::StoreConfig;

    fn temp_store() -> (Store, std::path::PathBuf) {
        let dir = std::env::temp_dir().join(format!("anpr-store-outbox-{}", uuid::Uuid::new_v4().simple()));
        let store = Store::open(StoreConfig {
            db_path: dir.join("anpr.db"),
            evidence_dir: dir.join("evidence"),
            retention_days: 30,
            max_evidence_gb: 1.0,
            backup_dir: Default::default(),
        })
        .expect("open store");
        (store, dir)
    }

    fn delivery(id: &str, url: &str, at: i64) -> NewDelivery {
        NewDelivery {
            delivery_id: id.into(),
            endpoint_url: url.into(),
            event_kind: "plate".into(),
            camera_id: "gate1".into(),
            body: "{}".into(),
            created_ms: at,
        }
    }

    #[test]
    fn outbox_life_cycle() {
        let (store, dir) = temp_store();
        store
            .outbox_insert(&[delivery("d1", "http://a", 100), delivery("d2", "http://a", 200), delivery("d3", "http://b", 100)])
            .expect("insert");
        assert_eq!(store.outbox_counts().expect("counts"), OutboxCounts { pending: 3, delivered: 0, dead: 0 });
        assert!(store.outbox_due("http://a", 50, 10).expect("due").is_empty());
        let due = store.outbox_due("http://a", 1_000, 10).expect("due");
        assert_eq!(due.iter().map(|d| d.delivery_id.as_str()).collect::<Vec<_>>(), ["d1", "d2"]);
        assert_eq!(store.outbox_due("http://a", 1_000, 1).expect("due").len(), 1);

        assert!(store.outbox_mark_failed(due[0].id, 300, Some(500), "HTTP 500", Some(5_000)).expect("retry"));
        assert_eq!(store.outbox_next_due("http://a").expect("next"), Some(200));
        assert!(store.outbox_mark_delivered(due[1].id, 400, 200).expect("delivered"));
        assert_eq!(store.outbox_next_due("http://a").expect("next"), Some(5_000));
        let again = store.outbox_due("http://a", 6_000, 10).expect("due");
        assert_eq!((again.len(), again[0].attempts), (1, 1));
        assert!(store.outbox_mark_failed(again[0].id, 6_000, None, "timeout", None).expect("dead"));
        assert_eq!(store.outbox_next_due("http://a").expect("next"), None);
        // Finished rows are not changed again (their counters must not move twice).
        assert!(!store.outbox_mark_delivered(due[1].id, 6_500, 200).expect("no-op"));
        assert!(!store.outbox_mark_failed(again[0].id, 6_500, None, "late", Some(9_000)).expect("no-op"));

        assert_eq!(store.outbox_dead_letter_unconfigured(&["http://a".into()], 7_000).expect("unconfigured"), 1);
        assert_eq!(store.outbox_counts().expect("counts"), OutboxCounts { pending: 0, delivered: 1, dead: 2 });
        let bodies: Vec<(String, String)> = {
            let conn = store.conn.lock();
            let mut st = conn.prepare("SELECT delivery_id, body FROM webhook_outbox ORDER BY id").expect("prepare");
            st.query_map([], |r| Ok((r.get(0)?, r.get(1)?))).expect("query").collect::<Result<_, _>>().expect("rows")
        };
        assert_eq!(
            bodies,
            [("d1".into(), "{}".into()), ("d2".into(), String::new()), ("d3".into(), "{}".into())],
            "a delivered row drops its body; dead rows keep theirs"
        );
        drop(store);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn purging_deletes_only_finished_rows_before_their_cutoff() {
        let (store, dir) = temp_store();
        // More rows than one batch, to exercise the batching.
        let rows: Vec<NewDelivery> =
            (0..1_200).map(|i| delivery(&format!("x{i}"), "http://a", if i < 1_100 { 100 } else { 900 })).collect();
        store.outbox_insert(&rows).expect("insert");
        store.outbox_insert(&[delivery("pending-old", "http://a", 50)]).expect("insert");
        let due = store.outbox_due("http://a", 1_000, 2_000).expect("due");
        for d in due.iter().filter(|d| d.delivery_id != "pending-old") {
            let n: usize = d.delivery_id[1..].parse().expect("index");
            let changed = if n % 2 == 0 {
                store.outbox_mark_delivered(d.id, 1_000, 200)
            } else {
                store.outbox_mark_failed(d.id, 1_000, None, "gone", None)
            };
            assert!(changed.expect("finish"));
        }
        // Delivered rows created before 500, dead rows created before 200.
        assert_eq!(store.outbox_purge_finished(500, 200).expect("purge"), 1_100);
        assert_eq!(store.outbox_counts().expect("counts"), OutboxCounts { pending: 1, delivered: 50, dead: 50 });
        assert_eq!(store.outbox_purge_finished(i64::MAX, i64::MAX).expect("purge"), 100);
        assert_eq!(store.outbox_counts().expect("counts"), OutboxCounts { pending: 1, delivered: 0, dead: 0 });
        drop(store);
        let _ = std::fs::remove_dir_all(dir);
    }
}
