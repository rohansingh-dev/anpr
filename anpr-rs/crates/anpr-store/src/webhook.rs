//! Signed webhook delivery through the durable outbox.
//!
//! [`WebhookDispatcher::enqueue`] writes one outbox row per matching endpoint (so queued
//! deliveries survive restarts); [`WebhookDispatcher::run`] delivers them with one
//! independent lane per endpoint, so a slow or dead receiver never delays the others.
//! Endpoints come from the configuration file and from the table `webhooks`; the stored
//! ones can be added, changed and removed at any time ([`WebhookDispatcher::add`]).
//! In the outbox an endpoint is known by its URL when it comes from the configuration
//! file, and by its id (`wh_...`) when it is stored, so its address can change.
//!
//! Delivery is at-least-once and unordered: receivers should de-duplicate on
//! `X-ANPR-Delivery` and order by the timestamps in the payload.
//!
//! Every attempt's outcome is written back to the outbox before the lane sends anything
//! else. When that write fails (disk full, read-only file system, a lock held by another
//! process), the lane keeps the outcome in memory, stops sending, and retries the write
//! with exponential backoff; it never re-sends a delivery just because its outcome could
//! not be stored. Only outcomes still unwritten when the process stops are lost, and
//! those deliveries are sent again after the restart.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, OnceLock};
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, Ordering};
use std::time::Duration;

use anyhow::Context;
use hmac::{Hmac, KeyInit, Mac};
use parking_lot::{Mutex, RwLock};
use serde_json::{Value, json};
use sha2::Sha256;
use tokio::sync::{Notify, watch};
use tokio::task::JoinSet;

use crate::error::StoreError;
use crate::model::{Reach, StoredWebhook, WebhookEndpoint};
use crate::net::{ReachResolver, address_allowed, literal_address};
use crate::outbox::{DueDelivery, NewDelivery, OutboxCounts};
use crate::store::{Store, now_ms, to_u64, truncate_chars};

type HmacSha256 = Hmac<Sha256>;

/// Request header with the event kind (`plate`, `alert`, `camera`, `test`, ...).
pub const HEADER_EVENT: &str = "X-ANPR-Event";
/// Request header with the delivery id; identical on every retry (de-duplication key).
pub const HEADER_DELIVERY: &str = "X-ANPR-Delivery";
/// Request header with the attempt time in Unix epoch milliseconds (signed).
pub const HEADER_TIMESTAMP: &str = "X-ANPR-Timestamp";
/// Request header `sha256=<hex HMAC-SHA256(secret, "<timestamp>.<body>")>`, sent with
/// every attempt. For an endpoint without a secret the key is empty, which proves
/// nothing about the sender (a warning is logged at start-up).
pub const HEADER_SIGNATURE: &str = "X-ANPR-Signature";
/// Request header with the 1-based attempt number.
pub const HEADER_ATTEMPT: &str = "X-ANPR-Attempt";

/// Event kind delivered to every endpoint regardless of its filters.
const TEST_EVENT: &str = "test";
/// Bounds applied to configured per-attempt timeouts.
const MIN_TIMEOUT_MS: u64 = 100;
const MAX_TIMEOUT_MS: u64 = 300_000;
/// Upper bound on configured attempts.
const MAX_ATTEMPTS: u32 = 1_000;
/// Longest event kind accepted (it travels in a header).
const MAX_KIND_LEN: usize = 64;
/// How often queue counts are re-read from the database (corrects for retention purges).
const COUNT_REFRESH: Duration = Duration::from_secs(60);
/// Pause before a lane that stopped unexpectedly is started again.
const LANE_RESTART: Duration = Duration::from_secs(1);
/// Every id of a stored webhook starts with this; no URL does, so the two kinds of
/// identity in the outbox can never be confused.
const STORED_ID_PREFIX: &str = "wh_";
/// The pause after outbox failures grows up to this multiple of
/// [`DispatcherOptions::db_retry_ms`] (one minute with the default).
const DB_RETRY_CAP_FACTOR: u64 = 12;
/// Shortest sleep between outbox polls of one lane.
const MIN_WAIT_MS: u64 = 20;
/// Bytes of an error response kept for diagnostics.
const ERROR_SNIPPET_BYTES: usize = 256;
/// Longest stored error message (characters).
const MAX_ERROR_LEN: usize = 300;
/// Bytes of a success response read (so the connection can be reused) before dropping it.
const DRAIN_LIMIT: usize = 64 * 1024;

/// Tuning of a [`WebhookDispatcher`]; the defaults implement the documented policy.
#[derive(Debug, Clone)]
pub struct DispatcherOptions {
    /// Backoff unit: after the n-th failed attempt the next one waits `unit * 2^n`
    /// (default 1000 ms: 2 s, 4 s, 8 s, ...).
    pub backoff_unit_ms: u64,
    /// Longest backoff (default one hour).
    pub backoff_cap_ms: u64,
    /// Deliveries in flight per endpoint (default 4).
    pub concurrency_per_endpoint: usize,
    /// Longest sleep of an idle lane before it re-checks the outbox (default 30 s); new
    /// deliveries wake it immediately.
    pub idle_poll_ms: u64,
    /// On shutdown, how long in-flight requests may finish before they are cancelled
    /// (cancelled deliveries stay queued and are retried after the restart). Default 5 s.
    pub shutdown_grace_ms: u64,
    /// Payloads larger than this are refused by `enqueue` (default 4 MiB).
    pub max_body_bytes: usize,
    /// First pause of a lane after the outbox could not be read or an attempt's outcome
    /// could not be written (default 5000 ms). The pause doubles while the problem
    /// lasts, up to 12 times this value; nothing is sent meanwhile.
    pub db_retry_ms: u64,
}

impl Default for DispatcherOptions {
    fn default() -> Self {
        Self {
            backoff_unit_ms: 1_000,
            backoff_cap_ms: 3_600_000,
            concurrency_per_endpoint: 4,
            idle_poll_ms: 30_000,
            shutdown_grace_ms: 5_000,
            max_body_bytes: 4 * 1024 * 1024,
            db_retry_ms: 5_000,
        }
    }
}

impl DispatcherOptions {
    /// Clamps every knob to a safe range (no zero backoff, no zero concurrency, ...).
    fn normalised(mut self) -> Self {
        self.backoff_unit_ms = self.backoff_unit_ms.max(1);
        self.backoff_cap_ms = self.backoff_cap_ms.max(self.backoff_unit_ms);
        self.concurrency_per_endpoint = self.concurrency_per_endpoint.clamp(1, 64);
        self.idle_poll_ms = self.idle_poll_ms.clamp(50, 300_000);
        self.shutdown_grace_ms = self.shutdown_grace_ms.min(60_000);
        self.max_body_bytes = self.max_body_bytes.max(1024);
        self.db_retry_ms = self.db_retry_ms.clamp(10, 600_000);
        self
    }
}

/// Delay before the next attempt after `failed_attempts` failures:
/// `unit_ms * 2^failed_attempts`, capped at `cap_ms` (saturating, never panics).
///
/// With the default 1 s unit and 1 h cap: 2 s, 4 s, 8 s, ..., 2048 s, then 3600 s.
pub fn backoff_delay(failed_attempts: u32, unit_ms: u64, cap_ms: u64) -> Duration {
    let factor = 1u64.checked_shl(failed_attempts).unwrap_or(u64::MAX);
    Duration::from_millis(unit_ms.saturating_mul(factor).min(cap_ms))
}

/// The `X-ANPR-Signature` value for a delivery:
/// `sha256=<lowercase hex HMAC-SHA256(secret, "<timestamp_ms>.<body>")>`.
pub fn sign_payload(secret: &str, timestamp_ms: i64, body: &[u8]) -> String {
    let ts = timestamp_ms.to_string();
    format!("sha256={}", hmac_hex(secret.as_bytes(), &[ts.as_bytes(), b".", body]))
}

/// Receiver-side check of a delivery: `timestamp` and `signature` are the raw
/// `X-ANPR-Timestamp` and `X-ANPR-Signature` header values, `body` the raw request body.
/// The comparison is constant-time. Receivers should also reject timestamps far from
/// their own clock (e.g. more than 5 minutes) to block replays.
pub fn verify_signature(secret: &str, timestamp: &str, body: &[u8], signature: &str) -> bool {
    let ts = timestamp.trim();
    if ts.is_empty() || !ts.bytes().all(|b| b.is_ascii_digit()) {
        return false;
    }
    let Some(expected) = signature.trim().strip_prefix("sha256=").and_then(|h| hex::decode(h).ok()) else {
        return false;
    };
    let Ok(mut mac) = HmacSha256::new_from_slice(secret.as_bytes()) else {
        return false;
    };
    mac.update(ts.as_bytes());
    mac.update(b".");
    mac.update(body);
    mac.verify_slice(&expected).is_ok()
}

/// Lowercase hex HMAC-SHA256 of the concatenated `parts`.
fn hmac_hex(key: &[u8], parts: &[&[u8]]) -> String {
    let Ok(mut mac) = HmacSha256::new_from_slice(key) else {
        // Unreachable: HMAC accepts keys of any length.
        return String::new();
    };
    for part in parts {
        mac.update(part);
    }
    hex::encode(mac.finalize().into_bytes())
}

/// `scheme://host[:port]` (plus `/...` when there is a path or query) for logs:
/// credentials, paths and query strings often carry secrets.
pub(crate) fn redact_url(url: &str) -> String {
    match reqwest::Url::parse(url.trim()) {
        Ok(u) => {
            let host = u.host_str().unwrap_or_default();
            let port = u.port().map(|p| format!(":{p}")).unwrap_or_default();
            let rest = if u.path().len() > 1 || u.query().is_some() { "/..." } else { "" };
            format!("{}://{host}{port}{rest}", u.scheme())
        }
        Err(_) => "<invalid url>".to_owned(),
    }
}

/// An endpoint and its live state. Replacing a stored webhook changes `settings` only, so
/// its lane, queue and health go on.
struct Endpoint {
    /// Identity in the outbox: the URL (configuration file) or the id (stored webhook).
    key: String,
    /// Whether it is a stored webhook (else from the configuration file).
    stored: bool,
    /// Company whose cameras it is limited to; empty = every camera. Never changes.
    owner: String,
    /// Address, secret and filters as of now.
    settings: RwLock<Arc<Settings>>,
    /// Turns `true` when the webhook is removed; ends its lane.
    removed: watch::Sender<bool>,
    /// Wakes this endpoint's lane when deliveries are enqueued.
    notify: Notify,
    /// Delivery health since start.
    health: Mutex<EndpointHealth>,
}

/// Validated, normalised settings of an endpoint.
struct Settings {
    cfg: WebhookEndpoint,
    /// Redacted URL for logs and stats.
    display: String,
    /// Per-attempt timeout.
    timeout: Duration,
}

impl Settings {
    /// `cfg` must have passed [`clean_endpoint`].
    fn new(cfg: WebhookEndpoint) -> Self {
        Self { display: redact_url(&cfg.url), timeout: Duration::from_millis(cfg.timeout_ms), cfg }
    }

    /// Whether the host is written as an address the endpoint may not contact.
    fn leads_out_of_reach(&self) -> bool {
        let url = reqwest::Url::parse(&self.cfg.url);
        url.ok().as_ref().and_then(literal_address).is_some_and(|ip| !address_allowed(ip, self.cfg.reach))
    }
}

#[derive(Debug, Default)]
struct EndpointHealth {
    delivered: u64,
    failed_attempts: u64,
    dead: u64,
    consecutive_failures: u32,
    last_success_ms: Option<i64>,
    last_failure_ms: Option<i64>,
    last_error: Option<String>,
}

impl Endpoint {
    fn new(key: String, stored: bool, owner: String, cfg: WebhookEndpoint) -> Arc<Self> {
        Arc::new(Self {
            key,
            stored,
            owner,
            settings: RwLock::new(Arc::new(Settings::new(cfg))),
            removed: watch::Sender::new(false),
            notify: Notify::new(),
            health: Mutex::new(EndpointHealth::default()),
        })
    }

    fn settings(&self) -> Arc<Settings> {
        Arc::clone(&self.settings.read())
    }

    fn is_removed(&self) -> bool {
        *self.removed.borrow()
    }

    /// Redacted URL for logs, with the id of a stored webhook.
    fn label(&self) -> String {
        let settings = self.settings();
        if self.stored { format!("{} {}", self.key, settings.display) } else { settings.display.clone() }
    }

    /// Whether this endpoint subscribes to `kind` events of `camera_id`.
    fn accepts(&self, kind: &str, camera_id: &str) -> bool {
        // Comes first, also for tests: a company never sees anything of another one.
        let Some(own_id) = self.own_camera_id(camera_id) else {
            return false;
        };
        if kind.eq_ignore_ascii_case(TEST_EVENT) {
            return true;
        }
        let settings = self.settings();
        let (events, cameras) = (&settings.cfg.events, &settings.cfg.cameras);
        let kind_ok = events.is_empty() || events.iter().any(|e| e == "*" || e.eq_ignore_ascii_case(kind));
        // An owner may name its camera `acme.gate-1` or just `gate-1`.
        let camera_ok = cameras.is_empty()
            || cameras.iter().any(|c| c == "*" || self.own_camera_id(c).unwrap_or(c.as_str()) == own_id);
        kind_ok && camera_ok
    }

    /// `camera_id` without the owner's prefix, `None` when the camera is not the owner's.
    /// Without an owner every camera counts, under its full id.
    fn own_camera_id<'a>(&self, camera_id: &'a str) -> Option<&'a str> {
        if self.owner.is_empty() {
            return Some(camera_id);
        }
        camera_id.strip_prefix(self.owner.as_str())?.strip_prefix('.')
    }
}

/// What ends a lane: the shutdown of the dispatcher or the removal of its endpoint.
struct StopSignal {
    shutdown: watch::Receiver<bool>,
    removed: watch::Receiver<bool>,
}

impl StopSignal {
    fn requested(&self) -> bool {
        shutdown_requested(&self.shutdown) || shutdown_requested(&self.removed)
    }

    /// Completes when the lane has to end (cancel-safe).
    async fn wait(&mut self) {
        tokio::select! {
            () = wait_for_shutdown(&mut self.shutdown) => {}
            () = wait_for_shutdown(&mut self.removed) => {}
        }
    }

    /// Sleeps for `d`; returns `true` when the lane has to end.
    async fn sleep(&mut self, d: Duration) -> bool {
        tokio::select! {
            () = tokio::time::sleep(d) => {}
            () = self.wait() => return true,
        }
        self.requested()
    }
}

/// Queue counts (refreshed from the database) and counters since start.
#[derive(Debug, Default)]
struct Counters {
    pending: AtomicI64,
    delivered: AtomicI64,
    dead: AtomicI64,
    enqueued: AtomicU64,
    attempts: AtomicU64,
    failed_attempts: AtomicU64,
    dropped: AtomicU64,
    /// Attempt outcomes held in memory because the outbox could not be written.
    unrecorded: AtomicI64,
}

/// Outcome of one delivery attempt, as it is written to the outbox.
#[derive(Debug, Clone)]
enum Outcome {
    /// The receiver answered 2xx.
    Delivered { at: i64, http_status: u16 },
    /// Anything else; `retry_at == None` dead-letters the delivery.
    Failed { at: i64, http_status: Option<u16>, error: String, retry_at: Option<i64> },
}

/// An attempt whose outcome still has to be written to the outbox.
#[derive(Debug, Clone)]
struct Attempt {
    /// Outbox row id.
    row_id: i64,
    /// Public delivery id (for logs).
    delivery_id: String,
    outcome: Outcome,
}

/// What one turn of a delivery lane ended with.
#[derive(Debug)]
enum Turn {
    /// A full batch was sent and recorded: look for more at once.
    More,
    /// Nothing else is due now: sleep until the next retry or a new delivery.
    Idle,
    /// The owner may not get anything at the moment: look again later.
    Closed,
    /// The outbox could not be read, outcomes could not be written, or there is no HTTP
    /// client: back off.
    Trouble(String),
    /// Shutdown was requested or the endpoint was removed.
    Stop,
}

/// Results of one batch of delivery tasks.
#[derive(Debug, Default)]
struct BatchResult {
    /// Attempts whose outcome could not be written.
    held: Vec<Attempt>,
    /// The first of those write errors.
    error: Option<String>,
    /// A task panicked or was cancelled (its outcome is unknown).
    lost: bool,
}

/// Durable, signed webhook delivery.
///
/// Create one per store with [`WebhookDispatcher::new`], call [`enqueue`](Self::enqueue)
/// from anywhere (it is blocking but quick), and spawn [`run`](Self::run) once on a tokio
/// runtime. Requests are `POST` with a JSON body and the `X-ANPR-*` headers; a 2xx answer
/// completes the delivery, anything else (including redirects and timeouts) is retried
/// with exponential backoff until the endpoint's `max_attempts`, after which the delivery
/// is kept as `dead` in the outbox.
pub struct WebhookDispatcher {
    store: Arc<Store>,
    /// Those of the configuration file first, then the stored ones.
    endpoints: RwLock<Vec<Arc<Endpoint>>>,
    /// Tells `run` that an endpoint without a lane was added.
    added: Notify,
    /// One HTTP client per [`Reach`] in use, made when it is first needed.
    clients: Mutex<Vec<(Reach, reqwest::Client)>>,
    /// Which owners may get anything at this moment.
    open: OnceLock<Box<dyn Fn(&str) -> bool + Send + Sync>>,
    opts: DispatcherOptions,
    counters: Counters,
    /// Held while an outbox write that changes the queue counts is applied together with
    /// its counter update, and while counts are re-read from the database, so a refresh
    /// can never overwrite a newer update with a stale snapshot. Only taken on blocking
    /// threads (and in the blocking `enqueue`); `stats` never takes it.
    count_sync: Mutex<()>,
    running: AtomicBool,
}

impl WebhookDispatcher {
    /// A dispatcher for `endpoints` (from the configuration file) and the webhooks stored
    /// in the database, with the default [`DispatcherOptions`].
    ///
    /// Endpoints whose URL is not an absolute `http(s)` URL are logged and ignored, as are
    /// duplicate URLs in the configuration file; a zero timeout or attempt count means the
    /// default, and both are clamped to sane bounds.
    pub fn new(store: Arc<Store>, endpoints: Vec<WebhookEndpoint>) -> Arc<Self> {
        Self::with_options(store, endpoints, DispatcherOptions::default())
    }

    /// Like [`new`](Self::new) with explicit tuning (e.g. a short backoff in tests).
    pub fn with_options(store: Arc<Store>, endpoints: Vec<WebhookEndpoint>, opts: DispatcherOptions) -> Arc<Self> {
        let dispatcher = Self {
            store,
            endpoints: RwLock::new(prepare_endpoints(endpoints)),
            added: Notify::new(),
            clients: Mutex::new(Vec::new()),
            open: OnceLock::new(),
            opts: opts.normalised(),
            counters: Counters::default(),
            count_sync: Mutex::new(()),
            running: AtomicBool::new(false),
        };
        match dispatcher.store.webhook_list() {
            Ok(hooks) => {
                for h in &hooks {
                    if let Err(e) = dispatcher.add(h) {
                        tracing::error!(webhook = %h.id, error = %format!("{e:#}"), "ignoring stored webhook");
                    }
                }
            }
            Err(e) => tracing::error!(error = %format!("{e:#}"), "could not read the stored webhooks"),
        }
        match dispatcher.store.outbox_counts() {
            Ok(counts) => dispatcher.set_counts(counts),
            Err(e) => tracing::warn!(error = %format!("{e:#}"), "could not read webhook outbox counts"),
        }
        Arc::new(dispatcher)
    }

    /// Number of active (valid) endpoints.
    pub fn endpoint_count(&self) -> usize {
        self.endpoints.read().len()
    }

    /// Queues `payload` for every endpoint subscribed to `event_kind` on `camera_id`
    /// (`"test"` passes every filter). A stored webhook with an owner gets only events of
    /// cameras whose id starts with exactly `<owner>.`, tests included. The JSON is serialised once and persisted in the
    /// outbox in a single transaction before this returns, so it survives a crash or
    /// restart; the delivery lanes are woken immediately.
    ///
    /// Never fails: problems (database error, payload above
    /// [`DispatcherOptions::max_body_bytes`]) are logged and counted as `dropped`.
    pub fn enqueue(&self, event_kind: &str, camera_id: &str, payload: &serde_json::Value) {
        let kind = clean_kind(event_kind);
        let targets = self.endpoints.read().iter().filter(|ep| ep.accepts(&kind, camera_id)).cloned().collect();
        self.queue(targets, &kind, camera_id, payload);
    }

    /// Writes one outbox row per target and wakes their lanes; `false` when nothing was
    /// queued.
    fn queue(&self, mut targets: Vec<Arc<Endpoint>>, kind: &str, camera_id: &str, payload: &Value) -> bool {
        if targets.is_empty() {
            return false;
        }
        let n = to_u64(targets.len());
        let body = match serde_json::to_string(payload) {
            Ok(body) => body,
            Err(e) => {
                tracing::error!(kind = %kind, error = %e, "webhook payload could not be serialised; dropped");
                self.counters.dropped.fetch_add(n, Ordering::Relaxed);
                return false;
            }
        };
        if body.len() > self.opts.max_body_bytes {
            tracing::error!(kind = %kind, bytes = body.len(), limit = self.opts.max_body_bytes, "webhook payload too large; dropped");
            self.counters.dropped.fetch_add(n, Ordering::Relaxed);
            return false;
        }
        let now = now_ms();
        let sync = self.count_sync.lock();
        // `remove` marks the endpoint first and then dead-letters its rows under the same
        // lock, so no row can be left behind for an endpoint that is gone.
        targets.retain(|ep| !ep.is_removed() && self.is_open(ep));
        if targets.is_empty() {
            return false;
        }
        let n = to_u64(targets.len());
        let rows: Vec<NewDelivery> = targets
            .iter()
            .map(|ep| NewDelivery {
                delivery_id: format!("dlv_{}", uuid::Uuid::new_v4().simple()),
                endpoint_url: ep.key.clone(),
                event_kind: kind.to_owned(),
                camera_id: camera_id.to_owned(),
                body: body.clone(),
                created_ms: now,
            })
            .collect();
        let inserted = self.store.outbox_insert(&rows);
        if inserted.is_ok() {
            self.counters.pending.fetch_add(i64::try_from(n).unwrap_or(i64::MAX), Ordering::Relaxed);
        }
        drop(sync);
        match inserted {
            Ok(()) => {
                self.counters.enqueued.fetch_add(n, Ordering::Relaxed);
                for ep in targets {
                    ep.notify.notify_one();
                }
                true
            }
            Err(e) => {
                tracing::error!(kind = %kind, camera = %camera_id, error = %format!("{e:#}"), "webhook deliveries could not be queued; dropped");
                self.counters.dropped.fetch_add(n, Ordering::Relaxed);
                false
            }
        }
    }

    /// Adds a stored webhook, or replaces the one with the same id (its queued deliveries
    /// stay queued and go to the new address), and starts delivering to it at once. Works
    /// before, during and after [`run`](Self::run). Errors when the URL is not `http(s)` or
    /// leads to an address its [`Reach`] does not allow.
    ///
    /// The errors are [`StoreError::InvalidInput`] with a
    /// message for the caller. Also refused: a user name or password in the URL, an id that
    /// does not start with `wh_`, and a webhook whose id belongs to another owner. A host
    /// *name* is accepted here and checked at every connection instead, because its
    /// addresses can change; deliveries to one that leads nowhere allowed fail.
    pub fn add(&self, h: &StoredWebhook) -> anyhow::Result<()> {
        let cfg = clean_stored(h)?;
        let mut endpoints = self.endpoints.write();
        let Some(ep) = endpoints.iter().find(|ep| ep.stored && ep.key == h.id) else {
            endpoints.push(Endpoint::new(h.id.clone(), true, h.owner.clone(), cfg));
            drop(endpoints);
            self.added.notify_one();
            return Ok(());
        };
        if ep.owner != h.owner {
            return Err(StoreError::invalid("this webhook id belongs to another owner").into());
        }
        let old = std::mem::replace(&mut *ep.settings.write(), Arc::new(Settings::new(cfg)));
        if old.cfg.url != h.endpoint.url.trim() {
            // What went wrong at the old address says nothing about the new one.
            let mut health = ep.health.lock();
            health.consecutive_failures = 0;
            health.last_error = None;
        }
        ep.notify.notify_one();
        Ok(())
    }

    /// Has `open` asked whether an owner may get anything, each time something would be
    /// queued for its webhooks or sent to them. While it says no, nothing is queued and what
    /// is queued waits. Set once, before [`run`](Self::run); without it everybody may.
    pub fn ask_first(&self, open: impl Fn(&str) -> bool + Send + Sync + 'static) {
        if self.open.set(Box::new(open)).is_err() {
            tracing::error!("the webhook dispatcher already asks somebody");
        }
    }

    fn is_open(&self, ep: &Endpoint) -> bool {
        ep.owner.is_empty() || self.open.get().is_none_or(|open| open(&ep.owner))
    }

    /// Where all stored webhooks of `owner` may lead from now on. The permission is one of
    /// the owner and can be taken back, whatever it was when a webhook was stored; deliveries
    /// to an address that is not allowed any more fail.
    pub fn set_reach(&self, owner: &str, reach: Reach) {
        for ep in self.endpoints.read().iter().filter(|ep| ep.stored && ep.owner == owner) {
            let mut settings = ep.settings.write();
            if settings.cfg.reach != reach {
                *settings = Arc::new(Settings::new(WebhookEndpoint { reach, ..settings.cfg.clone() }));
            }
            drop(settings);
            ep.notify.notify_one(); // the owner may also be open again
        }
    }

    /// Stops delivering to a stored webhook; what is still queued for it is dead-lettered.
    /// `false` when the id is unknown. Nothing is sent to it after this returns, except a
    /// request that is already on its way.
    ///
    /// Such a request gets [`DispatcherOptions::shutdown_grace_ms`] to finish; its delivery
    /// counts as dead all the same. Blocking (one small transaction). Endpoints of the
    /// configuration file have no id and cannot be removed.
    pub fn remove(&self, id: &str) -> bool {
        let ep = {
            let mut endpoints = self.endpoints.write();
            let Some(i) = endpoints.iter().position(|ep| ep.stored && ep.key == id) else {
                return false;
            };
            endpoints.remove(i)
        };
        ep.removed.send_replace(true);
        let _sync = self.count_sync.lock();
        match self.store.outbox_dead_letter(id, now_ms(), "the webhook was removed") {
            Ok(n) => {
                let n = i64::try_from(n).unwrap_or(i64::MAX);
                self.counters.pending.fetch_sub(n, Ordering::Relaxed);
                self.counters.dead.fetch_add(n, Ordering::Relaxed);
            }
            // Without its row in the table `webhooks` the next start dead-letters them.
            Err(e) => {
                tracing::warn!(webhook = %id, error = %format!("{e:#}"), "could not dead-letter the deliveries of a removed webhook");
            }
        }
        true
    }

    /// Queues `payload` for one stored webhook whatever its filters are (for tests of one
    /// address); `false` when the id is unknown or the delivery could not be queued.
    pub fn enqueue_to(&self, id: &str, event_kind: &str, camera_id: &str, payload: &serde_json::Value) -> bool {
        let target = self.endpoints.read().iter().find(|ep| ep.stored && ep.key == id).cloned();
        self.queue(target.into_iter().collect(), &clean_kind(event_kind), camera_id, payload)
    }

    /// The delivery loop; spawn it once (`tokio::spawn(dispatcher.clone().run(rx))`).
    ///
    /// Runs until `shutdown` turns `true` (or its sender is dropped). On start, queued
    /// deliveries for endpoints that are neither configured nor stored any more are
    /// dead-lettered. Each endpoint, also one added later, gets its own lane that sends due deliveries (up to
    /// [`DispatcherOptions::concurrency_per_endpoint`] at once), writes each outcome to
    /// the outbox and sleeps until the next retry is due or new deliveries arrive. When
    /// the outbox cannot be read or written, the lane pauses
    /// ([`DispatcherOptions::db_retry_ms`], growing) and sends nothing until the held
    /// outcomes are written. On shutdown, lanes stop taking work, in-flight requests get
    /// [`DispatcherOptions::shutdown_grace_ms`] to finish, and anything unfinished stays
    /// queued for the next start. A second concurrent call returns immediately.
    pub async fn run(self: Arc<Self>, mut shutdown: watch::Receiver<bool>) {
        if self.running.swap(true, Ordering::SeqCst) {
            tracing::error!("webhook dispatcher is already running; ignoring the second run()");
            return;
        }
        let _running = RunningFlag(&self.running);
        if shutdown_requested(&shutdown) {
            return;
        }
        self.dead_letter_unconfigured().await;
        tracing::info!(endpoints = self.endpoint_count(), "webhook dispatcher started");

        let mut lanes = JoinSet::new();
        let mut lane_of: HashMap<tokio::task::Id, Arc<Endpoint>> = HashMap::new();
        self.start_missing_lanes(&mut lanes, &mut lane_of, &shutdown);
        let mut refresh = tokio::time::interval(COUNT_REFRESH);
        refresh.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        loop {
            tokio::select! {
                () = wait_for_shutdown(&mut shutdown) => break,
                _ = refresh.tick() => self.refresh_counts().await,
                () = self.added.notified() => self.start_missing_lanes(&mut lanes, &mut lane_of, &shutdown),
                Some(joined) = lanes.join_next_with_id() => {
                    if shutdown_requested(&shutdown) {
                        break;
                    }
                    // Lanes only return on shutdown or removal; anything else is a bug
                    // (panic): log it and restart the lane after a pause so deliveries keep
                    // flowing.
                    let id = match &joined {
                        Ok((id, ())) => *id,
                        Err(e) => {
                            tracing::error!(error = %e, "webhook delivery lane stopped unexpectedly");
                            e.id()
                        }
                    };
                    if let Some(ep) = lane_of.remove(&id)
                        && !ep.is_removed()
                    {
                        let handle = lanes.spawn(Arc::clone(&self).lane(Arc::clone(&ep), shutdown.clone(), LANE_RESTART));
                        lane_of.insert(handle.id(), ep);
                    }
                }
            }
        }
        // Lanes see the same signal and finish their in-flight work within the grace period.
        let grace = Duration::from_millis(self.opts.shutdown_grace_ms) + Duration::from_secs(1);
        let stopped = tokio::time::timeout(grace, async { while lanes.join_next().await.is_some() {} }).await;
        if stopped.is_err() {
            tracing::warn!("webhook lanes did not stop in time; cancelling them (their deliveries stay queued)");
            lanes.abort_all();
            while lanes.join_next().await.is_some() {}
        }
        self.refresh_counts().await;
        tracing::info!("webhook dispatcher stopped");
    }

    /// Starts a lane for every endpoint that has none.
    fn start_missing_lanes(
        self: &Arc<Self>,
        lanes: &mut JoinSet<()>,
        lane_of: &mut HashMap<tokio::task::Id, Arc<Endpoint>>,
        shutdown: &watch::Receiver<bool>,
    ) {
        // By object, not by id: a removed webhook may come back while its old lane ends.
        let served: HashSet<*const Endpoint> = lane_of.values().map(Arc::as_ptr).collect();
        for ep in self.endpoints.read().iter().filter(|ep| !served.contains(&Arc::as_ptr(ep))) {
            let handle = lanes.spawn(Arc::clone(self).lane(Arc::clone(ep), shutdown.clone(), Duration::ZERO));
            lane_of.insert(handle.id(), Arc::clone(ep));
        }
    }

    /// Delivery counters (numbers only, safe for unauthenticated health output):
    /// `endpoints`, queue counts `pending` / `delivered` / `dead` (rows in the outbox,
    /// refreshed from the database every minute), since start `enqueued`, `attempts`,
    /// `failed_attempts`, `dropped`, and `unrecorded`: attempts whose outcome is held in
    /// memory because the outbox cannot be written right now (non-zero means delivery
    /// is paused; see the logs). Never blocks on the database.
    pub fn stats(&self) -> serde_json::Value {
        let c = &self.counters;
        json!({
            "endpoints": self.endpoint_count(),
            "pending": c.pending.load(Ordering::Relaxed).max(0),
            "delivered": c.delivered.load(Ordering::Relaxed).max(0),
            "dead": c.dead.load(Ordering::Relaxed).max(0),
            "enqueued": c.enqueued.load(Ordering::Relaxed),
            "attempts": c.attempts.load(Ordering::Relaxed),
            "failed_attempts": c.failed_attempts.load(Ordering::Relaxed),
            "dropped": c.dropped.load(Ordering::Relaxed),
            "unrecorded": c.unrecorded.load(Ordering::Relaxed).max(0),
        })
    }

    /// Per-endpoint health since start, those of the configuration file first: `id` (empty
    /// for the configuration file), `source` (`"config"` or `"api"`), `company` (the owner
    /// or `null`), `url` (shortened for the configuration file, complete for stored
    /// webhooks, whose owner entered it), filters, `signed` (a secret is configured), `delivered` and `dead` (deliveries completed or dead-lettered, as
    /// recorded in the outbox), `failed_attempts`, `consecutive_failures`,
    /// `last_success_ms`, `last_failure_ms` and `last_error`. Error texts can reveal
    /// network details, so serve this only to authenticated clients; for a webhook with an
    /// owner they hold the status code and the kind of error only.
    pub fn endpoint_stats(&self) -> serde_json::Value {
        Value::Array(
            self.endpoints
                .read()
                .iter()
                .map(|ep| {
                    let settings = ep.settings();
                    let cfg = &settings.cfg;
                    let h = ep.health.lock();
                    json!({
                        "id": if ep.stored { ep.key.as_str() } else { "" },
                        "source": if ep.stored { "api" } else { "config" },
                        "company": (!ep.owner.is_empty()).then_some(ep.owner.as_str()),
                        "url": if ep.stored { &cfg.url } else { &settings.display },
                        "signed": !cfg.secret.is_empty(),
                        "events": cfg.events,
                        "cameras": cfg.cameras,
                        "timeout_ms": cfg.timeout_ms,
                        "max_attempts": cfg.max_attempts,
                        "delivered": h.delivered,
                        "failed_attempts": h.failed_attempts,
                        "dead": h.dead,
                        "consecutive_failures": h.consecutive_failures,
                        "last_success_ms": h.last_success_ms,
                        "last_failure_ms": h.last_failure_ms,
                        "last_error": h.last_error,
                    })
                })
                .collect(),
        )
    }

    /// One endpoint's delivery loop, begun after `delay`; runs until shutdown or until the
    /// endpoint is removed.
    async fn lane(self: Arc<Self>, ep: Arc<Endpoint>, shutdown: watch::Receiver<bool>, delay: Duration) {
        let mut stop = StopSignal { shutdown, removed: ep.removed.subscribe() };
        if !delay.is_zero() && stop.sleep(delay).await {
            return;
        }
        // Outcomes that could not be written to the outbox yet. While any remain nothing
        // is sent: they are written first, so a delivery is never repeated because its
        // result was not stored, and an unwritable outbox cannot turn into a flood of
        // requests.
        let mut unrecorded: Vec<Attempt> = Vec::new();
        // Consecutive turns that hit an outbox problem (drives the pause length).
        let mut troubles: u32 = 0;
        loop {
            if stop.requested() {
                break;
            }
            match self.lane_turn(&ep, &mut unrecorded, &mut stop).await {
                Turn::Stop => break,
                Turn::Trouble(reason) => {
                    troubles = troubles.saturating_add(1);
                    let pause = self.db_retry_delay(troubles);
                    let retry_in_ms = u64::try_from(pause.as_millis()).unwrap_or(u64::MAX);
                    if troubles == 1 {
                        tracing::error!(
                            endpoint = %ep.label(), error = %reason, unrecorded = unrecorded.len(), retry_in_ms,
                            "webhook delivery paused"
                        );
                    } else {
                        tracing::debug!(
                            endpoint = %ep.label(), error = %reason, unrecorded = unrecorded.len(), retry_in_ms,
                            "webhook delivery still paused"
                        );
                    }
                    if stop.sleep(pause).await {
                        break;
                    }
                }
                Turn::More => note_recovered(&ep, &mut troubles),
                Turn::Closed => tokio::select! {
                    () = tokio::time::sleep(Duration::from_millis(self.opts.idle_poll_ms)) => {}
                    () = ep.notify.notified() => {}
                    () = stop.wait() => break,
                },
                Turn::Idle => {
                    note_recovered(&ep, &mut troubles);
                    if self.idle(&ep, &mut stop).await {
                        break;
                    }
                }
            }
        }
        self.release_unrecorded(&ep, unrecorded).await;
    }

    /// One turn of a lane: write held outcomes, then send the due deliveries (up to
    /// [`DispatcherOptions::concurrency_per_endpoint`] at once) and record them.
    async fn lane_turn(
        self: &Arc<Self>,
        ep: &Arc<Endpoint>,
        unrecorded: &mut Vec<Attempt>,
        stop: &mut StopSignal,
    ) -> Turn {
        if !unrecorded.is_empty()
            && let Err(e) = self.record_held(ep, unrecorded).await
        {
            return Turn::Trouble(format!("writing attempt outcomes failed: {e}"));
        }
        if !self.is_open(ep) {
            return Turn::Closed;
        }
        let batch = self.opts.concurrency_per_endpoint;
        let key = ep.key.clone();
        let now = now_ms();
        let rows = match self.blocking(move |d| d.store.outbox_due(&key, now, batch)).await {
            Ok(rows) => rows,
            Err(e) => return Turn::Trouble(format!("reading the outbox failed: {e:#}")),
        };
        if rows.is_empty() {
            return Turn::Idle;
        }
        // Read after the rows: whatever a replaced webhook had queued goes to its new address.
        let settings = ep.settings();
        let client = match self.client(settings.cfg.reach) {
            Ok(client) => client,
            Err(e) => return Turn::Trouble(format!("{e:#}")),
        };
        let full = rows.len() >= batch;
        let mut in_flight = JoinSet::new();
        for row in rows {
            in_flight.spawn(Arc::clone(self).deliver(Arc::clone(ep), Arc::clone(&settings), client.clone(), row));
        }
        let mut result = BatchResult::default();
        let finished = tokio::select! {
            () = collect(&mut in_flight, &mut result) => true,
            () = stop.wait() => false,
        };
        if !finished {
            let grace = Duration::from_millis(self.opts.shutdown_grace_ms);
            if tokio::time::timeout(grace, collect(&mut in_flight, &mut result)).await.is_err() {
                // Cancelled deliveries stay pending and are sent again after the restart.
                in_flight.abort_all();
                collect(&mut in_flight, &mut result).await;
            }
            unrecorded.append(&mut result.held);
            return Turn::Stop;
        }
        unrecorded.append(&mut result.held);
        if let Some(error) = result.error {
            return Turn::Trouble(format!("writing attempt outcomes failed: {error}"));
        }
        if result.lost {
            // Unknown outcome: the row is still due, so pause instead of re-sending at once.
            return Turn::Trouble("a delivery task failed".to_owned());
        }
        if full { Turn::More } else { Turn::Idle }
    }

    /// Sleeps until the next retry is due, a delivery is queued or the lane has to end;
    /// returns `true` in the last case.
    async fn idle(self: &Arc<Self>, ep: &Arc<Endpoint>, stop: &mut StopSignal) -> bool {
        let key = ep.key.clone();
        let next_due = match self.blocking(move |d| d.store.outbox_next_due(&key)).await {
            Ok(next) => next,
            Err(e) => {
                // Sleep the idle interval; the next turn reports a lasting problem.
                tracing::debug!(endpoint = %ep.label(), error = %format!("{e:#}"), "reading the webhook outbox failed");
                None
            }
        };
        let wait_ms = match next_due {
            Some(at) => u64::try_from(at.saturating_sub(now_ms())).unwrap_or(0),
            None => self.opts.idle_poll_ms,
        }
        .max(MIN_WAIT_MS)
        .min(self.opts.idle_poll_ms);
        tokio::select! {
            () = tokio::time::sleep(Duration::from_millis(wait_ms)) => false,
            () = ep.notify.notified() => false,
            () = stop.wait() => true,
        }
    }

    /// Pause before the lane's next try after `troubles` consecutive outbox problems.
    fn db_retry_delay(&self, troubles: u32) -> Duration {
        let unit = self.opts.db_retry_ms;
        backoff_delay(troubles.saturating_sub(1), unit, unit.saturating_mul(DB_RETRY_CAP_FACTOR))
    }

    /// Sends one delivery attempt and writes its outcome to the outbox. Returns the
    /// attempt and the database error when the outcome could not be written.
    async fn deliver(
        self: Arc<Self>,
        ep: Arc<Endpoint>,
        settings: Arc<Settings>,
        client: reqwest::Client,
        row: DueDelivery,
    ) -> Option<(Attempt, String)> {
        if ep.is_removed() || !self.is_open(&ep) {
            return None;
        }
        let cfg = &settings.cfg;
        let attempt_no = row.attempts.saturating_add(1);
        let sent_ms = now_ms();
        let request = client
            .post(cfg.url.as_str())
            .timeout(settings.timeout)
            .header(reqwest::header::CONTENT_TYPE, "application/json")
            .header(HEADER_EVENT, row.event_kind.as_str())
            .header(HEADER_DELIVERY, row.delivery_id.as_str())
            .header(HEADER_TIMESTAMP, sent_ms.to_string())
            .header(HEADER_ATTEMPT, attempt_no.to_string())
            .header(HEADER_SIGNATURE, sign_payload(&cfg.secret, sent_ms, row.body.as_bytes()));
        // The client checks names when it looks them up; an address written as such is
        // checked here, because the permission may have changed since the webhook was stored.
        let sent = if settings.leads_out_of_reach() { None } else { Some(request.body(row.body).send().await) };
        let response = match sent {
            None => Err((None, NOT_ALLOWED.to_owned(), NOT_ALLOWED.to_owned())),
            Some(Ok(resp)) if resp.status().is_success() => {
                let code = resp.status().as_u16();
                drain_body(resp).await;
                Ok(code)
            }
            Some(Ok(resp)) => {
                let code = resp.status().as_u16();
                let detail = error_snippet(resp).await;
                let msg = if detail.is_empty() { format!("HTTP {code}") } else { format!("HTTP {code}: {detail}") };
                Err((Some(code), msg, format!("HTTP {code}")))
            }
            Some(Err(e)) => {
                let kind = error_kind(&e).to_owned();
                Err((None, describe_error(e), kind))
            }
        };
        self.counters.attempts.fetch_add(1, Ordering::Relaxed);
        let now = now_ms();
        let outcome = match response {
            Ok(http_status) => Outcome::Delivered { at: now, http_status },
            Err((http_status, detail, kind)) => {
                // A company chooses the address, so what answers there (or what the network
                // says about it) must not reach the company through its reports.
                let error = if ep.owner.is_empty() {
                    detail
                } else {
                    tracing::debug!(endpoint = %ep.label(), delivery = %row.delivery_id, error = %detail, "webhook attempt failed");
                    kind
                };
                self.counters.failed_attempts.fetch_add(1, Ordering::Relaxed);
                let retry_at = (attempt_no < cfg.max_attempts).then(|| {
                    let delay = backoff_delay(attempt_no, self.opts.backoff_unit_ms, self.opts.backoff_cap_ms);
                    now.saturating_add(i64::try_from(delay.as_millis()).unwrap_or(i64::MAX))
                });
                Outcome::Failed { at: now, http_status, error, retry_at }
            }
        };
        note_attempt(&ep, &row.delivery_id, attempt_no, &outcome);
        let attempt = Attempt { row_id: row.id, delivery_id: row.delivery_id, outcome };
        let (to_write, endpoint) = (attempt.clone(), Arc::clone(&ep));
        match self.blocking(move |d| d.record(&endpoint, &to_write)).await {
            Ok(()) => None,
            Err(e) => {
                self.counters.unrecorded.fetch_add(1, Ordering::Relaxed);
                let error = format!("{e:#}");
                tracing::debug!(
                    endpoint = %ep.label(), delivery = %attempt.delivery_id, error = %error,
                    "webhook attempt outcome could not be written; holding it"
                );
                Some((attempt, error))
            }
        }
    }

    /// Writes one attempt's outcome and moves the counters with it. A row that is no
    /// longer pending is left alone and moves no counter.
    fn record(&self, ep: &Endpoint, attempt: &Attempt) -> anyhow::Result<()> {
        let _sync = self.count_sync.lock();
        match &attempt.outcome {
            Outcome::Delivered { at, http_status } => {
                if self.store.outbox_mark_delivered(attempt.row_id, *at, *http_status)? {
                    self.counters.pending.fetch_sub(1, Ordering::Relaxed);
                    self.counters.delivered.fetch_add(1, Ordering::Relaxed);
                    ep.health.lock().delivered += 1;
                }
            }
            Outcome::Failed { at, http_status, error, retry_at } => {
                let changed = self.store.outbox_mark_failed(attempt.row_id, *at, *http_status, error, *retry_at)?;
                if changed && retry_at.is_none() {
                    self.counters.pending.fetch_sub(1, Ordering::Relaxed);
                    self.counters.dead.fetch_add(1, Ordering::Relaxed);
                    ep.health.lock().dead += 1;
                }
            }
        }
        Ok(())
    }

    /// Writes held outcomes in order, removing each one written; stops at the first
    /// failure and returns its error.
    async fn record_held(self: &Arc<Self>, ep: &Arc<Endpoint>, held: &mut Vec<Attempt>) -> Result<(), String> {
        let (attempts, endpoint) = (held.clone(), Arc::clone(ep));
        let written = self
            .blocking(move |d| {
                for (i, attempt) in attempts.iter().enumerate() {
                    if let Err(e) = d.record(&endpoint, attempt) {
                        return Ok((i, Some(format!("{e:#}"))));
                    }
                }
                Ok((attempts.len(), None))
            })
            .await;
        let (count, error) = match written {
            Ok(result) => result,
            Err(e) => (0, Some(format!("{e:#}"))),
        };
        let count = count.min(held.len());
        held.drain(..count);
        self.counters.unrecorded.fetch_sub(i64::try_from(count).unwrap_or(i64::MAX), Ordering::Relaxed);
        match error {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }

    /// On lane exit: one last try to write held outcomes. Deliveries whose outcome is
    /// still unwritten stay pending in the outbox and are sent again after the restart.
    async fn release_unrecorded(self: &Arc<Self>, ep: &Arc<Endpoint>, mut held: Vec<Attempt>) {
        if held.is_empty() {
            return;
        }
        if let Err(error) = self.record_held(ep, &mut held).await {
            self.counters.unrecorded.fetch_sub(i64::try_from(held.len()).unwrap_or(i64::MAX), Ordering::Relaxed);
            tracing::warn!(
                endpoint = %ep.label(), deliveries = held.len(), error = %error,
                "webhook attempt outcomes could not be written before stopping; these deliveries will be sent again after the restart"
            );
        }
    }

    /// Runs blocking work (database access) on the blocking thread pool.
    async fn blocking<T, F>(self: &Arc<Self>, f: F) -> anyhow::Result<T>
    where
        T: Send + 'static,
        F: FnOnce(&Self) -> anyhow::Result<T> + Send + 'static,
    {
        let this = Arc::clone(self);
        match tokio::task::spawn_blocking(move || f(&this)).await {
            Ok(result) => result,
            Err(e) => Err(anyhow::anyhow!("webhook database task failed: {e}")),
        }
    }

    /// Replaces the queue counts; callers hold `count_sync` (or have exclusive access).
    fn set_counts(&self, c: OutboxCounts) {
        self.counters.pending.store(c.pending, Ordering::Relaxed);
        self.counters.delivered.store(c.delivered, Ordering::Relaxed);
        self.counters.dead.store(c.dead, Ordering::Relaxed);
    }

    /// Re-reads the queue counts from the outbox (picks up rows purged by retention).
    async fn refresh_counts(self: &Arc<Self>) {
        let refreshed = self
            .blocking(|d| {
                let _sync = d.count_sync.lock();
                let counts = d.store.outbox_counts()?;
                d.set_counts(counts);
                Ok(())
            })
            .await;
        if let Err(e) = refreshed {
            tracing::debug!(error = %format!("{e:#}"), "could not refresh webhook outbox counts");
        }
    }

    /// Dead-letters queued deliveries whose endpoint is neither configured nor stored.
    async fn dead_letter_unconfigured(self: &Arc<Self>) {
        let now = now_ms();
        let result = self
            .blocking(move |d| {
                let _sync = d.count_sync.lock();
                let known: Vec<String> = d.endpoints.read().iter().map(|ep| ep.key.clone()).collect();
                let n = d.store.outbox_dead_letter_unconfigured(&known, now)?;
                if n > 0 {
                    match d.store.outbox_counts() {
                        Ok(counts) => d.set_counts(counts),
                        Err(e) => tracing::debug!(error = %format!("{e:#}"), "could not refresh webhook outbox counts"),
                    }
                }
                Ok(n)
            })
            .await;
        match result {
            Ok(0) => {}
            Ok(n) => tracing::warn!(
                deliveries = n,
                "dead-lettered queued webhook deliveries of endpoints that are no longer configured"
            ),
            Err(e) => tracing::warn!(error = %format!("{e:#}"), "could not check the webhook outbox for removed endpoints"),
        }
    }

    /// The HTTP client for endpoints with this `reach`. They are kept apart so that an open
    /// connection to an internal address is never reused for a webhook that may not go there.
    fn client(&self, reach: Reach) -> anyhow::Result<reqwest::Client> {
        let mut clients = self.clients.lock();
        if let Some((_, client)) = clients.iter().find(|(r, _)| *r == reach) {
            return Ok(client.clone());
        }
        let client = build_client(reach)?;
        clients.push((reach, client.clone()));
        Ok(client)
    }
}

/// Clears the "running" flag when `run` ends or its future is dropped.
struct RunningFlag<'a>(&'a AtomicBool);

impl Drop for RunningFlag<'_> {
    fn drop(&mut self) {
        self.0.store(false, Ordering::SeqCst);
    }
}

/// Checks the URL of an endpoint (its scheme and, when it is a literal address, whether
/// `reach` allows it) and normalises the rest. The error is a message for whoever entered it.
fn clean_endpoint(mut ep: WebhookEndpoint) -> Result<(WebhookEndpoint, reqwest::Url), String> {
    ep.url = ep.url.trim().to_owned();
    let url = reqwest::Url::parse(&ep.url)
        .ok()
        .filter(|u| matches!(u.scheme(), "http" | "https") && u.host_str().is_some_and(|h| !h.is_empty()))
        .ok_or("url must be an absolute http:// or https:// URL")?;
    if let Some(ip) = literal_address(&url).filter(|ip| !address_allowed(*ip, ep.reach)) {
        return Err(if address_allowed(ip, Reach::Lan) {
            format!("url must lead to a public address; {ip} is in a private network")
        } else {
            format!("url must not lead to this server or its own network link ({ip})")
        });
    }
    ep.timeout_ms = match ep.timeout_ms {
        0 => WebhookEndpoint::DEFAULT_TIMEOUT_MS,
        t => t.clamp(MIN_TIMEOUT_MS, MAX_TIMEOUT_MS),
    };
    ep.max_attempts = match ep.max_attempts {
        0 => WebhookEndpoint::DEFAULT_MAX_ATTEMPTS,
        n => n.min(MAX_ATTEMPTS),
    };
    ep.events = clean_list(ep.events);
    ep.cameras = clean_list(ep.cameras);
    Ok((ep, url))
}

/// The checked and normalised endpoint of a stored webhook, or why it is refused
/// ([`StoreError::InvalidInput`]).
pub(crate) fn clean_stored(h: &StoredWebhook) -> anyhow::Result<WebhookEndpoint> {
    if !h.id.strip_prefix(STORED_ID_PREFIX).is_some_and(|rest| !rest.is_empty()) {
        return Err(StoreError::invalid(format!("a webhook id starts with '{STORED_ID_PREFIX}'")).into());
    }
    let (ep, url) = clean_endpoint(h.endpoint.clone()).map_err(StoreError::invalid)?;
    if !url.username().is_empty() || url.password().is_some() {
        return Err(StoreError::invalid(
            "url must not contain a user name or password; check the signature header instead",
        )
        .into());
    }
    Ok(ep)
}

/// Validates, normalises and de-duplicates the endpoints of the configuration file.
fn prepare_endpoints(list: Vec<WebhookEndpoint>) -> Vec<Arc<Endpoint>> {
    let mut seen = HashSet::new();
    let mut out = Vec::with_capacity(list.len());
    for ep in list {
        let shown = redact_url(&ep.url);
        let ep = match clean_endpoint(ep) {
            Ok((ep, _)) => ep,
            Err(reason) => {
                tracing::error!(endpoint = %shown, "ignoring webhook endpoint: {reason}");
                continue;
            }
        };
        if !seen.insert(ep.url.clone()) {
            tracing::warn!(endpoint = %shown, "ignoring duplicate webhook endpoint");
            continue;
        }
        if ep.secret.is_empty() {
            tracing::warn!(
                endpoint = %shown,
                "webhook endpoint has no secret: deliveries are signed with an empty key, so receivers cannot tell them from forgeries"
            );
        }
        out.push(Endpoint::new(ep.url.clone(), false, String::new(), ep));
    }
    out
}

fn clean_list(v: Vec<String>) -> Vec<String> {
    v.into_iter().map(|s| s.trim().to_owned()).filter(|s| !s.is_empty()).collect()
}

/// Event kind restricted to `[A-Za-z0-9_.-]` (it travels in a header); empty → `event`.
fn clean_kind(raw: &str) -> String {
    let kind: String = raw
        .trim()
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.'))
        .take(MAX_KIND_LEN)
        .collect();
    if kind.is_empty() { "event".to_owned() } else { kind }
}

/// Updates the endpoint's HTTP health with one attempt's result and logs it. Completed
/// and dead-lettered deliveries are counted separately, once their outcome is written
/// ([`WebhookDispatcher::record`]).
fn note_attempt(ep: &Endpoint, delivery_id: &str, attempt: u32, outcome: &Outcome) {
    match outcome {
        Outcome::Delivered { at, .. } => {
            let recovered_after = {
                let mut h = ep.health.lock();
                let failures = h.consecutive_failures;
                h.consecutive_failures = 0;
                h.last_success_ms = Some(*at);
                failures
            };
            if recovered_after > 0 {
                tracing::info!(endpoint = %ep.label(), failures = recovered_after, "webhook endpoint recovered");
            } else {
                tracing::debug!(endpoint = %ep.label(), delivery = %delivery_id, "webhook delivered");
            }
        }
        Outcome::Failed { at, error, retry_at, .. } => {
            let first_failure = {
                let mut h = ep.health.lock();
                h.failed_attempts += 1;
                h.consecutive_failures = h.consecutive_failures.saturating_add(1);
                h.last_failure_ms = Some(*at);
                h.last_error = Some(error.clone());
                h.consecutive_failures == 1
            };
            match retry_at {
                None => tracing::warn!(
                    endpoint = %ep.label(), delivery = %delivery_id, attempt, error = %error,
                    "webhook delivery dead-lettered after its last attempt"
                ),
                // Warn once per outage; further failures of a down endpoint are routine.
                Some(next) if first_failure => tracing::warn!(
                    endpoint = %ep.label(), delivery = %delivery_id, attempt, error = %error,
                    retry_in_ms = next.saturating_sub(*at), "webhook delivery failed; will retry"
                ),
                Some(next) => tracing::debug!(
                    endpoint = %ep.label(), delivery = %delivery_id, attempt, error = %error,
                    retry_in_ms = next.saturating_sub(*at), "webhook delivery failed; will retry"
                ),
            }
        }
    }
}

/// Resets a lane's trouble count, logging the recovery once.
fn note_recovered(ep: &Endpoint, troubles: &mut u32) {
    if *troubles > 0 {
        tracing::info!(endpoint = %ep.label(), failed_tries = *troubles, "webhook delivery resumed");
        *troubles = 0;
    }
}

/// Installs the ring crypto provider as the process default unless one is installed.
fn ensure_crypto_provider() {
    if rustls::crypto::CryptoProvider::get_default().is_none() {
        // rustls 0.23.48 deprecates ring's provider (no post-quantum key exchange), but it
        // is the provider this workspace standardises on; the server installs the same.
        #[allow(deprecated)]
        let provider = rustls::crypto::ring::default_provider();
        // Err only when another thread installed a provider first, which is equally fine.
        let _ = provider.install_default();
    }
}

fn build_client(reach: Reach) -> anyhow::Result<reqwest::Client> {
    ensure_crypto_provider();
    let builder = match reach {
        Reach::Any => reqwest::Client::builder(),
        // A proxy would look up the host itself and connect to whatever it finds.
        Reach::Lan | Reach::Public => {
            reqwest::Client::builder().no_proxy().dns_resolver(Arc::new(ReachResolver(reach)))
        }
    };
    builder
        .user_agent(concat!("anpr-webhook/", env!("CARGO_PKG_VERSION")))
        .redirect(reqwest::redirect::Policy::none())
        .connect_timeout(Duration::from_secs(10))
        .pool_idle_timeout(Duration::from_secs(90))
        .build()
        .context("building the webhook HTTP client")
}

/// Why there was no connection. A name that does not exist and one that leads to a refused
/// address read the same: the difference would tell which names exist in the network of the
/// server.
const NOT_ALLOWED: &str = "host name not found or its address is not allowed";

/// The kind of a transport error in a few words, without any detail.
fn error_kind(e: &reqwest::Error) -> &'static str {
    if e.is_timeout() {
        "timed out"
    } else if e.is_dns() {
        NOT_ALLOWED
    } else if e.is_connect() {
        "connection failed"
    } else {
        "request failed"
    }
}

/// Short, single-line description of a transport error, without the URL.
fn describe_error(e: reqwest::Error) -> String {
    let e = e.without_url();
    let mut msg = error_kind(&e).to_owned();
    let mut source = std::error::Error::source(&e);
    while let Some(s) = source {
        msg.push_str(": ");
        msg.push_str(&s.to_string());
        source = s.source();
    }
    truncate_chars(&msg, MAX_ERROR_LEN).to_owned()
}

/// Reads (and discards) a bounded part of a response body.
async fn drain_body(mut resp: reqwest::Response) {
    let mut read = 0;
    while read < DRAIN_LIMIT {
        match resp.chunk().await {
            Ok(Some(chunk)) => read += chunk.len(),
            _ => break,
        }
    }
}

/// The start of an error response body as one clean line.
async fn error_snippet(mut resp: reqwest::Response) -> String {
    let mut buf: Vec<u8> = Vec::new();
    while buf.len() < ERROR_SNIPPET_BYTES {
        match resp.chunk().await {
            Ok(Some(chunk)) => {
                let take = chunk.len().min(ERROR_SNIPPET_BYTES - buf.len());
                buf.extend_from_slice(chunk.get(..take).unwrap_or_default());
            }
            _ => break,
        }
    }
    let text = String::from_utf8_lossy(&buf);
    let line = text.split(char::is_control).flat_map(str::split_whitespace).collect::<Vec<_>>().join(" ");
    truncate_chars(&line, 200).to_owned()
}

/// Waits for all delivery tasks of `set`, gathering what they report into `result`.
/// Cancel-safe: results already gathered stay in `result`, the rest stay in `set`.
async fn collect(set: &mut JoinSet<Option<(Attempt, String)>>, result: &mut BatchResult) {
    while let Some(joined) = set.join_next().await {
        match joined {
            Ok(None) => {}
            Ok(Some((attempt, error))) => {
                result.held.push(attempt);
                result.error.get_or_insert(error);
            }
            Err(e) => {
                if e.is_panic() {
                    tracing::error!(error = %e, "webhook delivery task panicked");
                }
                result.lost = true;
            }
        }
    }
}

/// `true` once shutdown was signalled or the sender is gone.
fn shutdown_requested(rx: &watch::Receiver<bool>) -> bool {
    let requested = *rx.borrow();
    requested || rx.has_changed().is_err()
}

/// Completes when shutdown is signalled or the sender is dropped (cancel-safe).
async fn wait_for_shutdown(rx: &mut watch::Receiver<bool>) {
    loop {
        let requested = *rx.borrow_and_update();
        if requested || rx.changed().await.is_err() {
            return;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn backoff_doubles_and_caps() {
        let secs = |n| backoff_delay(n, 1_000, 3_600_000).as_secs();
        assert_eq!([secs(1), secs(2), secs(3), secs(4)], [2, 4, 8, 16]);
        assert_eq!(secs(11), 2048);
        assert_eq!(secs(12), 3600);
        assert_eq!(secs(64), 3600);
        assert_eq!(secs(u32::MAX), 3600);
        assert_eq!(backoff_delay(0, 1_000, 3_600_000), Duration::from_secs(1));
        assert_eq!(backoff_delay(3, 50, 10_000), Duration::from_millis(400));
    }

    #[test]
    fn hmac_matches_known_vector() {
        // RFC-style vector: HMAC-SHA256("key", "The quick brown fox jumps over the lazy dog")
        assert_eq!(
            hmac_hex(b"key", &[b"The quick brown fox ", b"jumps over the lazy dog"]),
            "f7bc83f430538424b13298e6aa6fb143ef4d59a14946175997479dbc2d1a3cd8"
        );
    }

    #[test]
    fn signature_covers_timestamp_and_body() {
        let sig = sign_payload("s3cret", 1_797_038_600_000, br#"{"a":1}"#);
        assert_eq!(sig, format!("sha256={}", hmac_hex(b"s3cret", &[b"1797038600000.{\"a\":1}"])));
        assert_eq!(sig.len(), "sha256=".len() + 64);
        assert!(verify_signature("s3cret", "1797038600000", br#"{"a":1}"#, &sig));
        assert!(!verify_signature("other", "1797038600000", br#"{"a":1}"#, &sig));
        assert!(!verify_signature("s3cret", "1797038600001", br#"{"a":1}"#, &sig));
        assert!(!verify_signature("s3cret", "1797038600000", br#"{"a":2}"#, &sig));
        assert!(!verify_signature("s3cret", "1797038600000", br#"{"a":1}"#, sig.trim_start_matches("sha256=")));
        assert!(!verify_signature("s3cret", "-5", b"", "sha256=00"));
        assert!(!verify_signature("s3cret", "1", b"", "sha256=zz"));
    }

    #[test]
    fn urls_are_redacted() {
        assert_eq!(redact_url("https://user:pw@example.com:8443/hook?token=x"), "https://example.com:8443/...");
        assert_eq!(redact_url("http://10.0.0.5"), "http://10.0.0.5");
        assert_eq!(redact_url("not a url"), "<invalid url>");
    }

    #[test]
    fn endpoints_are_validated_and_normalised() {
        let eps = prepare_endpoints(vec![
            WebhookEndpoint { url: " https://a.example/hook ".into(), timeout_ms: 0, max_attempts: 0, ..Default::default() },
            WebhookEndpoint { url: "https://a.example/hook".into(), ..Default::default() },
            WebhookEndpoint { url: "ftp://b.example/".into(), ..Default::default() },
            WebhookEndpoint { url: "/relative".into(), ..Default::default() },
            WebhookEndpoint {
                url: "http://c.example".into(),
                timeout_ms: 1,
                max_attempts: 50_000,
                events: vec![" plate ".into(), String::new()],
                ..Default::default()
            },
        ]);
        assert_eq!(eps.len(), 2);
        let (a, c) = (eps[0].settings(), eps[1].settings());
        assert_eq!((a.cfg.url.as_str(), eps[0].key.as_str()), ("https://a.example/hook", "https://a.example/hook"));
        assert_eq!((a.cfg.timeout_ms, a.cfg.max_attempts), (5_000, 10));
        assert_eq!((c.cfg.timeout_ms, c.cfg.max_attempts), (MIN_TIMEOUT_MS, MAX_ATTEMPTS));
        assert_eq!(c.cfg.events, vec!["plate".to_owned()]);
    }

    #[test]
    fn endpoint_filters() {
        let ep = &prepare_endpoints(vec![WebhookEndpoint {
            url: "http://x.example".into(),
            events: vec!["plate".into(), "alert".into()],
            cameras: vec!["gate1".into()],
            ..Default::default()
        }])[0];
        assert!(ep.accepts("plate", "gate1"));
        assert!(ep.accepts("ALERT", "gate1"));
        assert!(!ep.accepts("camera", "gate1"));
        assert!(!ep.accepts("plate", "gate2"));
        assert!(ep.accepts("test", "anything"));
        let all = &prepare_endpoints(vec![WebhookEndpoint {
            url: "http://y.example".into(),
            events: vec!["*".into()],
            ..Default::default()
        }])[0];
        assert!(all.accepts("camera", "gate9"));
    }

    #[test]
    fn owners_get_their_own_cameras_only() {
        let hook = |cameras: &[&str]| {
            let cameras = cameras.iter().map(|c| (*c).to_owned()).collect();
            let cfg = WebhookEndpoint { url: "http://x.example".into(), cameras, ..Default::default() };
            Endpoint::new("wh_1".into(), true, "acme".into(), cfg)
        };
        let all = hook(&[]);
        assert!(all.accepts("plate", "acme.gate-1") && all.accepts("test", "acme.gate-1"));
        for other in ["gate-1", "acme", "acme2.gate-1", "ACME.gate-1", "acme-x.gate-1", "beta.acme.gate-1", "test"] {
            assert!(!all.accepts("plate", other) && !all.accepts("test", other), "{other}");
        }
        for name in ["gate-1", "acme.gate-1"] {
            let one = hook(&[name]);
            assert!(one.accepts("plate", "acme.gate-1"), "{name}");
            assert!(!one.accepts("plate", "acme.gate-2") && !one.accepts("plate", "gate-1"), "{name}");
        }
        assert!(hook(&["*"]).accepts("plate", "acme.gate-2"));
        assert!(!hook(&["beta.gate-1"]).accepts("plate", "beta.gate-1"));
    }

    #[test]
    fn refusals_of_stored_webhooks_say_why() {
        let refusal = |id: &str, url: &str, reach| {
            let endpoint = WebhookEndpoint { url: url.into(), reach, ..Default::default() };
            let hook = StoredWebhook { id: id.into(), owner: "acme".into(), endpoint, created_ms: 0, updated_ms: 0 };
            let e = clean_stored(&hook).err()?;
            assert!(matches!(e.downcast_ref(), Some(StoreError::InvalidInput(_))), "{e:#}");
            Some(e.to_string())
        };
        let says = |url: &str, reach, text: &str| {
            let message = refusal("wh_1", url, reach).unwrap_or_default();
            assert!(message.contains(text), "{url}: {message:?}");
        };
        says("ftp://x.example/", Reach::Any, "http:// or https://");
        says("nonsense", Reach::Any, "http:// or https://");
        says("https://user@x.example/", Reach::Any, "user name or password");
        says("https://:pw@x.example/", Reach::Public, "user name or password");
        says("http://192.168.1.5/hook", Reach::Public, "private network");
        says("http://[fd00::5]/hook", Reach::Public, "private network");
        for url in ["http://127.0.0.1:8090/", "http://2130706433/", "http://[::ffff:127.0.0.1]/", "http://169.254.169.254/"] {
            says(url, Reach::Public, "this server");
            says(url, Reach::Lan, "this server");
        }
        assert_eq!(refusal("wh_1", "http://192.168.1.5/hook", Reach::Lan), None);
        assert_eq!(refusal("wh_1", "http://127.0.0.1/hook", Reach::Any), None);
        assert_eq!(refusal("wh_1", "https://hooks.example.com/a?b=c", Reach::Public), None);
        for id in ["", "wh_", "https://hooks.example.com"] {
            assert!(refusal(id, "https://hooks.example.com", Reach::Any).is_some(), "{id:?}");
        }
    }

    #[test]
    fn kinds_are_header_safe() {
        assert_eq!(clean_kind("plate"), "plate");
        assert_eq!(clean_kind("pl\r\nate"), "plate");
        assert_eq!(clean_kind("  "), "event");
        assert_eq!(clean_kind(&"k".repeat(100)).len(), MAX_KIND_LEN);
    }

    #[test]
    fn options_are_clamped() {
        let o = DispatcherOptions {
            backoff_unit_ms: 0,
            backoff_cap_ms: 0,
            concurrency_per_endpoint: 0,
            idle_poll_ms: 0,
            shutdown_grace_ms: u64::MAX,
            max_body_bytes: 0,
            db_retry_ms: 0,
        }
        .normalised();
        assert_eq!((o.backoff_unit_ms, o.backoff_cap_ms, o.concurrency_per_endpoint), (1, 1, 1));
        assert_eq!((o.idle_poll_ms, o.shutdown_grace_ms, o.max_body_bytes), (50, 60_000, 1024));
        assert_eq!(o.db_retry_ms, 10);
        assert_eq!(DispatcherOptions { db_retry_ms: u64::MAX, ..Default::default() }.normalised().db_retry_ms, 600_000);
    }

    #[test]
    fn outbox_trouble_pauses_grow_and_cap() {
        let dir = std::env::temp_dir().join(format!("anpr-store-webhook-{}", uuid::Uuid::new_v4().simple()));
        let store = Arc::new(
            Store::open(crate::StoreConfig {
                db_path: ":memory:".into(),
                evidence_dir: dir.join("evidence"),
                retention_days: 0,
                max_evidence_gb: 0.0,
                backup_dir: Default::default(),
            })
            .expect("store"),
        );
        let d = WebhookDispatcher::with_options(store, Vec::new(), DispatcherOptions::default());
        let secs = |n| d.db_retry_delay(n).as_secs();
        assert_eq!([secs(1), secs(2), secs(3), secs(4), secs(5)], [5, 10, 20, 40, 60]);
        assert_eq!(secs(u32::MAX), 60);
        drop(d);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn empty_secrets_still_sign() {
        let sig = sign_payload("", 1_797_038_600_000, b"{}");
        assert_eq!(sig, format!("sha256={}", hmac_hex(b"", &[b"1797038600000.{}"])));
        assert!(verify_signature("", "1797038600000", b"{}", &sig));
        assert!(!verify_signature("s3cret", "1797038600000", b"{}", &sig));
    }

    #[test]
    fn dispatcher_is_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<WebhookDispatcher>();
    }
}
