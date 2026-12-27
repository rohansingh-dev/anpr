//! Persistence layer of the ANPR service.
//!
//! * [`Store`] — one SQLite database (WAL mode) with the vehicle events, the watch list,
//!   the camera registry and the webhook outbox, plus the evidence JPEGs on disk and the
//!   retention policy that bounds both.
//! * [`WebhookDispatcher`] — durable, signed webhook delivery: deliveries are written to
//!   the outbox first (they survive restarts) and sent by an async loop with exponential
//!   backoff and dead-lettering.
//!
//! # Threading
//!
//! [`Store`] is `Send + Sync` and every method is blocking. Writes go through one
//! connection behind a mutex (statements are short and indexed); queries, statistics
//! and listings use a small pool of read-only connections, so in WAL mode a slow query
//! never delays event ingestion and writes never delay queries. (A database that cannot
//! use WAL, such as `:memory:`, serves everything from the writing connection.) From
//! async code call the store through `tokio::task::spawn_blocking`.
//! [`WebhookDispatcher::enqueue`] is blocking as well (one small transaction);
//! [`WebhookDispatcher::run`] does all its database work on the blocking pool, and
//! [`WebhookDispatcher::stats`] never touches the database.
//!
//! # Schema
//!
//! Tables `events`, `watchlist`, `cameras`, `webhook_outbox`, `webhooks`, `companies`,
//! `api_keys`, `company_usage` and `settings`. Events are indexed on
//! `ts_ms`, `(camera_id, ts_ms)`, `(camera_id, seq)` and `plate_text`, plus one covering
//! index that serves [`Store::stats`] without reading the table. Structured event
//! fields (boxes, watch list hits, `extra`) are JSON text columns. The version is
//! kept in `PRAGMA user_version`; [`Store::open`] applies forward migrations, each in its
//! own transaction, and refuses a database written by a newer build
//! ([`StoreError::SchemaTooNew`]). All SQL is parameterised.
//!
//! # Evidence files
//!
//! `<evidence_dir>/<camera>/<YYYYMMDD>/<HHMMSSmmm>_<event id>_<kind>.jpg` (UTC), written
//! atomically (temporary file + rename). Events store paths relative to the evidence root
//! with `/` separators; [`Store::evidence_path`] resolves them and rejects traversal,
//! absolute paths and anything outside the root.
//!
//! # Retention
//!
//! [`Store::run_retention`] deletes events (and their files) older than
//! `retention_days`, deletes finished webhook deliveries (7 days after delivery was
//! queued, 30 days for dead ones, sooner when events expire sooner; also when
//! `retention_days` is `0`), then enforces `max_evidence_gb` by deleting the oldest
//! evidence first, and returns a JSON report. [`Store::set_retention`] changes both limits
//! while the store is open; [`Store::run_retention_older_than`] uses another age once.
//!
//! # Companies
//!
//! A [`Company`] uses the API with its own keys ([`ApiKey`], stored as SHA-256 only) and
//! owns every camera, event and picture whose camera id starts with `<company id>.`. Queries
//! for one company ([`EventQuery::camera_prefix`], [`Store::stats_for`]) look its cameras up
//! in the index and read only their events, so they do not get slower with the events of
//! others. Watch list entries have an owner and match only its events
//! ([`Store::insert_event_for`]). [`Store::company_delete`] keeps the events;
//! [`Store::delete_events_of`] deletes them with their pictures.
//!
//! # Maintenance
//!
//! [`Store::database_info`], [`Store::check_integrity`] and [`Store::optimize`] look after
//! the database. [`Store::backup_create`] writes a checked copy (without the pictures) while
//! the store is in use. [`Store::restore_schedule`] marks one that the next [`Store::open`]
//! puts in place of the database, which is saved as a backup first; when anything goes
//! wrong the current database stays in use and [`DatabaseInfo::last_restore`] says why.
//! [`Store::setting_set`] keeps settings; the server applies them, not the store.
//!
//! # Webhooks
//!
//! Each delivery is a `POST` of the JSON payload with these headers:
//!
//! | Header | Value |
//! |---|---|
//! | `X-ANPR-Event` | event kind (`plate`, `alert`, `camera`, `test`) |
//! | `X-ANPR-Delivery` | delivery id, identical on every retry |
//! | `X-ANPR-Timestamp` | attempt time, Unix epoch milliseconds |
//! | `X-ANPR-Signature` | `sha256=` + hex HMAC-SHA256(secret, `"<timestamp>.<body>"`) |
//! | `X-ANPR-Attempt` | 1-based attempt number |
//!
//! A 2xx response completes the delivery. Anything else is retried after
//! `2^n` seconds (n = failed attempts so far, capped at one hour) until the endpoint's
//! `max_attempts`, then the delivery is dead-lettered. Receivers verify with
//! [`verify_signature`]. The signature is sent even when the endpoint has no secret
//! (keyed with the empty string, which authenticates nothing).
//!
//! Endpoints come from the configuration file and from the table `webhooks`
//! ([`Store::webhook_upsert`]). The stored ones change while the server runs:
//! [`WebhookDispatcher::add`] starts or replaces one, [`WebhookDispatcher::remove`] stops
//! it. The database and the dispatcher are told separately. One with an owner gets only
//! events of cameras whose id starts with `<owner>.`, and its [`Reach`] limits where it may
//! connect to: literal addresses are checked when it is added, host names at every
//! connection (without a proxy, which would look them up itself). Redirects are never
//! followed.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

mod cameras;
mod companies;
mod error;
mod events;
mod evidence;
mod hooks;
mod maintenance;
mod model;
mod net;
mod outbox;
mod retention;
mod schema;
mod store;
mod watchlist;
mod webhook;

pub use error::StoreError;
pub use events::FUZZY_MAX_DISTANCE;
pub use maintenance::{BackupFile, DatabaseInfo, OptimizeReport, TableInfo};
pub use model::{
    ApiKey, Company, EventQuery, EventRecord, Reach, StoreConfig, StoredCamera, StoredWebhook,
    UsageDay, WatchEntry, WatchHit, WebhookEndpoint,
};
pub use net::address_allowed;
pub use schema::SCHEMA_VERSION;
pub use store::Store;
pub use webhook::{
    DispatcherOptions, HEADER_ATTEMPT, HEADER_DELIVERY, HEADER_EVENT, HEADER_SIGNATURE,
    HEADER_TIMESTAMP, WebhookDispatcher, backoff_delay, sign_payload, verify_signature,
};
