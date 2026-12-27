//! Who is calling: the operator's keys, companies with keys of their own, their limits
//! and what they use.
//!
//! One rule decides what belongs to a company: everything whose camera id starts with
//! `<company id>.`. [`Caller::prefix`] is the only place that turns a caller into such a
//! filter, and every handler that reads or changes data goes through it.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU32, AtomicU64, Ordering};

use anpr_store::{ApiKey, Company, Reach, Store, StoreError, UsageDay};
use axum::extract::FromRequestParts;
use axum::http::request::Parts;
use chrono::{Local, Timelike};
use parking_lot::{Mutex, RwLock};
use sha2::Digest;
use tokio::sync::{Mutex as TurnLock, OwnedMutexGuard};

use crate::http::ApiError;
use crate::state::generate_key;

/// Longest company id.
pub const MAX_COMPANY_ID: usize = 23;
/// Keys one company may have.
pub const MAX_KEYS: usize = 20;
/// Names that would be confused with something else in camera ids.
const RESERVED_IDS: &[&str] = &["admin", "api", "upload", "test"];
/// Names Windows keeps for devices; a picture folder cannot start with one.
const DEVICE_NAMES: &[&str] = &["con", "prn", "aux", "nul"];

/// Why a company's call is not served.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Refusal {
    /// The key has been removed.
    Revoked,
    Disabled,
    Expired,
    TooManyCalls { limit: u32, retry_s: u64 },
    DailyLimit { limit: u32, retry_s: u64 },
    /// The last pictures of the day are being analysed; one that turns out to be unreadable
    /// makes room again.
    LastOnes,
}

/// A company while the server runs: its settings and counters.
pub struct Member {
    info: RwLock<Company>,
    meter: Mutex<Meter>,
    /// Its pictures that are being analysed or wait for it.
    pub in_flight: AtomicU32,
    /// Live views and event streams it has open.
    pub open_streams: Arc<AtomicU32>,
    adding: Arc<TurnLock<()>>,
}

#[derive(Default)]
struct Meter {
    /// Pictures that are being analysed and count once that has worked.
    reserved: u32,
    /// Totals of the current day (`today.day`), stored part included.
    today: UsageDay,
    /// Counted but not written to the database yet, by day.
    unsaved: BTreeMap<String, UsageDay>,
    /// Minute (since 1970) that `calls` counts.
    minute: i64,
    calls: u32,
}

impl Meter {
    fn add(&mut self, company: &str, day: &str, f: impl Fn(&mut UsageDay)) {
        if self.today.day != day {
            self.today = UsageDay { company_id: company.into(), day: day.into(), ..Default::default() };
        }
        f(&mut self.today);
        f(self.unsaved.entry(day.into()).or_insert_with(|| UsageDay { company_id: company.into(), day: day.into(), ..Default::default() }));
    }
}

fn today() -> String {
    Local::now().format("%Y-%m-%d").to_string()
}

fn seconds_to_midnight() -> u64 {
    86_400 - u64::from(Local::now().num_seconds_from_midnight()).min(86_399)
}

impl Member {
    fn new(c: Company, stored_today: Option<UsageDay>) -> Arc<Self> {
        let meter = Meter { today: stored_today.unwrap_or_default(), ..Default::default() };
        Arc::new(Self {
            info: RwLock::new(c),
            meter: Mutex::new(meter),
            in_flight: AtomicU32::new(0),
            open_streams: Default::default(),
            adding: Default::default(),
        })
    }

    /// Held from counting what the company has to adding one more, so that calls at the same
    /// moment cannot exceed a limit together.
    pub async fn adding(&self) -> OwnedMutexGuard<()> {
        self.adding.clone().lock_owned().await
    }

    pub fn info(&self) -> Company {
        self.info.read().clone()
    }

    pub fn id(&self) -> String {
        self.info.read().id.clone()
    }

    /// `acme.`: how the ids of its cameras start.
    pub fn prefix(&self) -> String {
        format!("{}.", self.info.read().id)
    }

    /// Where the server may connect to for this company: cameras, webhooks, pictures.
    pub fn reach(&self) -> Reach {
        if self.info.read().allow_lan { Reach::Lan } else { Reach::Public }
    }

    /// Whether the company may use the service now.
    pub fn open(&self) -> Result<(), Refusal> {
        let c = self.info.read();
        if !c.enabled {
            return Err(Refusal::Disabled);
        }
        if c.expires_ms.is_some_and(|t| t <= chrono::Utc::now().timestamp_millis()) {
            return Err(Refusal::Expired);
        }
        Ok(())
    }

    /// Counts a call against the calls per minute.
    fn count_call(&self) -> Result<(), Refusal> {
        let limit = self.info.read().requests_per_minute;
        let now = chrono::Utc::now().timestamp();
        let mut m = self.meter.lock();
        if m.minute != now / 60 {
            m.minute = now / 60;
            m.calls = 0;
        }
        if limit > 0 && m.calls >= limit {
            return Err(Refusal::TooManyCalls { limit, retry_s: u64::try_from(60 - now % 60).unwrap_or(1) });
        }
        m.calls += 1;
        Ok(())
    }

    /// Reserves one picture of today's allowance, before it is analysed.
    pub fn charge(self: &Arc<Self>) -> Result<Charge, Refusal> {
        let limit = self.info.read().images_per_day;
        let day = today();
        let mut m = self.meter.lock();
        if limit > 0 {
            let used = if m.today.day == day { m.today.images } else { 0 };
            if used >= u64::from(limit) {
                return Err(Refusal::DailyLimit { limit, retry_s: seconds_to_midnight() });
            }
            if used + u64::from(m.reserved) >= u64::from(limit) {
                return Err(Refusal::LastOnes);
            }
        }
        m.reserved += 1;
        Ok(Charge { member: Some(self.clone()), analysed: false })
    }

    /// Counts work outside of calls: cameras the server reads itself, and live cameras that
    /// ended by themselves.
    pub fn add_work(&self, plates: u64, busy_ms: u64) {
        if plates + busy_ms > 0 {
            let id = self.id();
            self.meter.lock().add(&id, &today(), |u| {
                u.plates += plates;
                u.busy_ms += busy_ms;
            });
        }
    }

    /// Books a finished call.
    fn book(&self, plates: u64, busy_ms: u64, failed: bool) {
        let id = self.id();
        self.meter.lock().add(&id, &today(), |u| {
            u.requests += 1;
            u.plates += plates;
            u.busy_ms += busy_ms;
            u.errors += u64::from(failed);
        });
    }

    /// Usage of the current day.
    pub fn used_today(&self) -> UsageDay {
        let day = today();
        let m = self.meter.lock();
        if m.today.day == day { m.today.clone() } else { UsageDay { day, ..Default::default() } }
    }
}

/// One picture reserved out of the day's allowance; it counts only when it was analysed.
/// Pictures of the operator (`member: None`) are not counted.
pub struct Charge {
    member: Option<Arc<Member>>,
    analysed: bool,
}

impl Charge {
    /// The picture was analysed and counts.
    pub fn keep(mut self) {
        self.analysed = true;
    }
}

impl Drop for Charge {
    fn drop(&mut self) {
        let Some(member) = &self.member else { return };
        let id = member.id();
        let mut m = member.meter.lock();
        m.reserved = m.reserved.saturating_sub(1);
        if self.analysed {
            m.add(&id, &today(), |u| u.images += 1);
        }
    }
}

/// One API key of a company, in memory.
pub struct KeyEntry {
    pub id: String,
    pub name: String,
    pub hint: String,
    pub created_ms: i64,
    pub member: Arc<Member>,
    hash: String,
    last_used: AtomicI64,
    /// `last_used` as far as the database knows it.
    saved_used: AtomicI64,
    revoked: AtomicBool,
}

impl KeyEntry {
    fn new(k: &ApiKey, member: Arc<Member>) -> Arc<Self> {
        let used = k.last_used_ms.unwrap_or(0);
        Arc::new(Self {
            id: k.id.clone(),
            name: k.name.clone(),
            hint: k.hint.clone(),
            created_ms: k.created_ms,
            member,
            hash: k.key_hash.clone(),
            last_used: AtomicI64::new(used),
            saved_used: AtomicI64::new(used),
            revoked: AtomicBool::new(false),
        })
    }

    pub fn last_used_ms(&self) -> Option<i64> {
        Some(self.last_used.load(Ordering::Relaxed)).filter(|t| *t > 0)
    }
}

/// What a request used, filled in by its handler.
#[derive(Default)]
pub struct Tally {
    pub images: AtomicU32,
    pub plates: AtomicU32,
    pub busy_ms: AtomicU64,
}

impl Tally {
    pub fn set(&self, images: u32, plates: u32, busy_ms: f32) {
        self.images.store(images, Ordering::Relaxed);
        self.plates.store(plates, Ordering::Relaxed);
        self.busy_ms.store(busy_ms.max(0.0).round() as u64, Ordering::Relaxed);
    }

    /// Pictures and plates, for the list of calls.
    pub fn seen(&self) -> (u32, u32) {
        (self.images.load(Ordering::Relaxed), self.plates.load(Ordering::Relaxed))
    }
}

/// The caller of a request; handlers take it as an argument.
#[derive(Clone)]
pub struct Caller {
    /// `None`: the operator (an admin key, or the server runs without keys).
    key: Option<Arc<KeyEntry>>,
    pub tally: Arc<Tally>,
    /// Long answers (live events, video) this client has open; shown under Connections.
    pub streams: Arc<AtomicU32>,
}

impl Caller {
    pub fn admin() -> Self {
        Self { key: None, tally: Default::default(), streams: Default::default() }
    }

    fn company(key: Arc<KeyEntry>) -> Self {
        Self { key: Some(key), tally: Default::default(), streams: Default::default() }
    }

    pub fn is_admin(&self) -> bool {
        self.key.is_none()
    }

    pub fn key(&self) -> Option<&Arc<KeyEntry>> {
        self.key.as_ref()
    }

    pub fn member(&self) -> Option<&Arc<Member>> {
        self.key.as_ref().map(|k| &k.member)
    }

    /// Company id, or empty for the operator (the `owner` of watch lists and webhooks).
    pub fn owner(&self) -> String {
        self.member().map(|m| m.id()).unwrap_or_default()
    }

    /// What the ids of the caller's cameras start with; `None` = no restriction.
    pub fn prefix(&self) -> Option<String> {
        self.member().map(|m| m.prefix())
    }

    /// Whether this caller may see the camera and what came from it.
    pub fn owns(&self, camera_id: &str) -> bool {
        self.prefix().is_none_or(|p| camera_id.starts_with(&p))
    }

    /// The full camera id for one given by the caller (`gate-1` or `acme.gate-1`).
    pub fn full_id(&self, id: &str) -> String {
        match self.prefix() {
            Some(p) if !id.starts_with(&p) => format!("{p}{id}"),
            _ => id.to_string(),
        }
    }

    /// Whether the key opens the door. Calls ask again after everything that takes time: the
    /// answer may have changed while a picture was on its way or waited for its turn.
    pub fn check(&self) -> Result<(), Refusal> {
        let Some(k) = &self.key else { return Ok(()) };
        if k.revoked.load(Ordering::SeqCst) {
            return Err(Refusal::Revoked);
        }
        k.member.open()
    }

    pub fn still_welcome(&self) -> bool {
        self.check().is_ok()
    }

    /// First checks of a call by a company.
    pub fn admit(&self) -> Result<(), Refusal> {
        let Some(k) = &self.key else { return Ok(()) };
        k.last_used.store(chrono::Utc::now().timestamp_millis(), Ordering::Relaxed);
        self.check()?;
        k.member.count_call()
    }

    /// Reserves a picture of the company's day, before it is analysed.
    pub fn charge(&self) -> Result<Charge, Refusal> {
        self.member().map_or(Ok(Charge { member: None, analysed: false }), Member::charge)
    }

    /// Books the finished call for the company.
    pub fn book(&self, failed: bool) {
        if let Some(m) = self.member() {
            m.book(u64::from(self.tally.plates.load(Ordering::Relaxed)), self.tally.busy_ms.load(Ordering::Relaxed), failed);
        }
    }
}

impl<S: Send + Sync> FromRequestParts<S> for Caller {
    type Rejection = ApiError;
    async fn from_request_parts(parts: &mut Parts, _: &S) -> Result<Self, ApiError> {
        parts.extensions.get::<Caller>().cloned().ok_or_else(|| ApiError::internal("request without a caller"))
    }
}

/// A caller that is the operator; the last door in front of everything that is not for
/// companies, should a path ever be missing in [`company_may_use`].
pub struct Admin;

impl<S: Send + Sync> FromRequestParts<S> for Admin {
    type Rejection = ApiError;
    async fn from_request_parts(parts: &mut Parts, s: &S) -> Result<Self, ApiError> {
        if Caller::from_request_parts(parts, s).await?.is_admin() { Ok(Self) } else { Err(ApiError::forbidden("this needs an admin key")) }
    }
}

/// Paths a company key may use; everything else is for the operator.
pub fn company_may_use(path: &str) -> bool {
    const SINGLE: &[&str] = &["/v1", "/v1/me", "/v1/stats"];
    const TREES: &[&str] = &["/v1/detect", "/v1/live", "/v1/cameras", "/v1/events", "/v1/watchlist", "/v1/webhooks"];
    SINGLE.contains(&path)
        || path.starts_with("/media/")
        || TREES.iter().any(|t| path.strip_prefix(t).is_some_and(|rest| rest.is_empty() || rest.starts_with('/')))
}

/// Every company and key, in memory, with changes written through to the database.
pub struct Directory {
    store: Arc<Store>,
    inner: RwLock<Inner>,
    /// Held while companies or keys change, so that memory and database agree.
    change: Mutex<()>,
}

#[derive(Default)]
struct Inner {
    companies: HashMap<String, Arc<Member>>,
    /// By SHA-256 of the key.
    keys: HashMap<String, Arc<KeyEntry>>,
}

/// SHA-256 of a key, lowercase hex. The keys are long random numbers, so a plain hash is
/// enough, and looking up a hash tells an attacker nothing about the key by its timing.
fn hash_key(key: &str) -> String {
    hex::encode(sha2::Sha256::digest(key.as_bytes()))
}

fn new_key(company_id: &str, name: &str) -> (ApiKey, String) {
    let key = generate_key();
    let hint = format!("{}...{}", &key[..9], &key[key.len() - 4..]);
    let row = ApiKey {
        id: format!("key_{}", &uuid::Uuid::new_v4().simple().to_string()[..12]),
        company_id: company_id.into(),
        name: name.into(),
        key_hash: hash_key(&key),
        hint,
        created_ms: chrono::Utc::now().timestamp_millis(),
        last_used_ms: None,
    };
    (row, key)
}

/// `^[a-z0-9][a-z0-9-]{0,22}$` and not a reserved word.
pub fn valid_company_id(id: &str) -> bool {
    let device = DEVICE_NAMES.contains(&id) || (id.len() == 4 && (id.starts_with("com") || id.starts_with("lpt")) && id.ends_with(|c: char| c.is_ascii_digit()));
    !device
        && !id.is_empty()
        && id.len() <= MAX_COMPANY_ID
        && !id.starts_with('-')
        && id.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
        && !RESERVED_IDS.contains(&id)
}

/// What a company may call a camera (the part after `acme.`). It becomes the name of a
/// folder, and Windows drops dots at the end of those: `acme.` would be the folder `acme`.
pub fn company_camera_name(name: &str) -> bool {
    let edge = |c: char| c.is_ascii_alphanumeric();
    name.starts_with(edge) && name.ends_with(edge)
}

/// A company id made from its name: `Acme VMS Pvt. Ltd.` -> `acme-vms-pvt-ltd`.
pub fn id_from_name(name: &str) -> String {
    let mut id = String::new();
    for c in name.chars() {
        if c.is_ascii_alphanumeric() {
            id.push(c.to_ascii_lowercase());
        } else if !id.is_empty() && !id.ends_with('-') {
            id.push('-');
        }
        if id.len() >= MAX_COMPANY_ID {
            break;
        }
    }
    let id = id.trim_matches('-').to_string();
    if valid_company_id(&id) { id } else { "company".into() }
}

impl Directory {
    pub fn load(store: Arc<Store>) -> anyhow::Result<Arc<Self>> {
        let day = today();
        let mut stored: HashMap<String, UsageDay> =
            store.usage_list(None, &day)?.into_iter().filter(|u| u.day == day).map(|u| (u.company_id.clone(), u)).collect();
        let mut inner = Inner::default();
        for c in store.company_list()? {
            let used = stored.remove(&c.id);
            inner.companies.insert(c.id.clone(), Member::new(c, used));
        }
        for k in store.api_key_list()? {
            if let Some(m) = inner.companies.get(&k.company_id) {
                inner.keys.insert(k.key_hash.clone(), KeyEntry::new(&k, m.clone()));
            }
        }
        Ok(Arc::new(Self { store, inner: RwLock::new(inner), change: Mutex::new(()) }))
    }

    /// The company's caller for a presented key.
    pub fn identify(&self, presented: &str) -> Option<Caller> {
        self.inner.read().keys.get(&hash_key(presented.trim())).cloned().map(Caller::company)
    }

    pub fn get(&self, id: &str) -> Option<Arc<Member>> {
        self.inner.read().companies.get(id).cloned()
    }

    /// All companies by name.
    pub fn all(&self) -> Vec<Arc<Member>> {
        let mut v: Vec<_> = self.inner.read().companies.values().cloned().collect();
        v.sort_by_cached_key(|m| {
            let c = m.info();
            (c.name.to_lowercase(), c.id)
        });
        v
    }

    /// Keys of one company, oldest first.
    pub fn keys_of(&self, id: &str) -> Vec<Arc<KeyEntry>> {
        let mut v: Vec<_> = self.inner.read().keys.values().filter(|k| k.member.id() == id).cloned().collect();
        v.sort_by(|a, b| a.created_ms.cmp(&b.created_ms).then_with(|| a.id.cmp(&b.id)));
        v
    }

    /// Whether the caller's company still exists; always true for the operator.
    pub fn knows(&self, caller: &Caller) -> bool {
        caller.member().is_none_or(|m| self.get(&m.id()).is_some_and(|now| Arc::ptr_eq(&now, m)))
    }

    /// The company a camera belongs to.
    pub fn owner_of(&self, camera_id: &str) -> Option<Arc<Member>> {
        let (id, _) = camera_id.split_once('.')?;
        self.get(id)
    }

    /// Refuses a camera id of the operator that would land in a company's picture folder
    /// on file systems that ignore upper and lower case (`ACME.gate` and `acme.gate`).
    pub fn check_camera_id(&self, camera_id: &str) -> Result<(), ApiError> {
        if let Some((head, _)) = camera_id.split_once('.') {
            let lower = head.to_ascii_lowercase();
            if lower != head && self.get(&lower).is_some() {
                return Err(ApiError::invalid(format!("camera ids of the company '{lower}' start with '{lower}.' in lower case")));
            }
        }
        Ok(())
    }

    /// Adds a company with a first key. An empty `c.id` is made from the name. Returns
    /// the company, the key entry and the key itself, which cannot be read again.
    ///
    /// `in_use(id)` says why an id that is free in the database cannot be had all the same.
    pub fn create(&self, mut c: Company, in_use: impl Fn(&str) -> Option<String>) -> anyhow::Result<(Arc<Member>, Arc<KeyEntry>, String)> {
        let _change = self.change.lock();
        let given = !c.id.is_empty();
        let base = if given { c.id.clone() } else { id_from_name(&c.name) };
        for n in 1..100u32 {
            c.id = if n == 1 {
                base.clone()
            } else {
                let tail = format!("-{n}");
                format!("{}{tail}", base[..base.len().min(MAX_COMPANY_ID - tail.len())].trim_end_matches('-'))
            };
            if !valid_company_id(&c.id) {
                return Err(StoreError::InvalidInput("the company id may have 1 to 23 small letters, digits and hyphens, starting with a letter or digit; admin, api, upload and test are taken".into()).into());
            }
            match in_use(&c.id) {
                Some(why) if given => return Err(ApiError::conflict(why).into()),
                Some(_) => continue,
                None => {}
            }
            let (row, key) = new_key(&c.id, "Main");
            match self.store.company_insert(&c, &row) {
                Ok(()) => {
                    let member = Member::new(c.clone(), None);
                    let entry = KeyEntry::new(&row, member.clone());
                    let mut inner = self.inner.write();
                    inner.companies.insert(c.id.clone(), member.clone());
                    inner.keys.insert(row.key_hash.clone(), entry.clone());
                    return Ok((member, entry, key));
                }
                Err(e) if !given && matches!(e.downcast_ref::<StoreError>(), Some(StoreError::CompanyIdInUse(_))) => {}
                Err(e) => return Err(e),
            }
        }
        Err(StoreError::CompanyIdInUse(base).into())
    }

    /// Changes a company's settings with `f`; `None` when it does not exist.
    pub fn update(&self, id: &str, f: impl FnOnce(&mut Company) -> anyhow::Result<()>) -> anyhow::Result<Option<Arc<Member>>> {
        let _change = self.change.lock();
        let Some(member) = self.get(id) else { return Ok(None) };
        let mut c = member.info();
        f(&mut c)?;
        c.updated_ms = chrono::Utc::now().timestamp_millis();
        if !self.store.company_update(&c)? {
            return Ok(None);
        }
        *member.info.write() = c;
        Ok(Some(member))
    }

    /// Locks a company out at once and removes it with its keys, cameras, watch list and
    /// webhooks from the database.
    ///
    /// Its keys end first. A call that is still adding something then either has done so
    /// before the database is cleaned, or finds its company gone afterwards and takes it
    /// back (see [`Directory::knows`]).
    pub fn remove(&self, id: &str) -> anyhow::Result<bool> {
        let _change = self.change.lock();
        let Some(member) = self.get(id) else { return Ok(false) };
        let keys = self.keys_of(id);
        let lock_out = |out: bool| {
            let mut inner = self.inner.write();
            for k in &keys {
                k.revoked.store(out, Ordering::SeqCst);
                if out {
                    inner.keys.remove(&k.hash);
                } else {
                    inner.keys.insert(k.hash.clone(), k.clone());
                }
            }
            if out {
                inner.companies.remove(id);
            } else {
                inner.companies.insert(id.into(), member.clone());
            }
        };
        lock_out(true);
        let removed = self.store.company_delete(id);
        if removed.is_err() {
            lock_out(false);
        }
        removed
    }

    /// A further key for a company; `None` when it does not exist.
    pub fn add_key(&self, id: &str, name: &str) -> anyhow::Result<Option<(Arc<KeyEntry>, String)>> {
        let _change = self.change.lock();
        let Some(member) = self.get(id) else { return Ok(None) };
        if self.keys_of(id).len() >= MAX_KEYS {
            return Err(StoreError::InvalidInput(format!("a company can have at most {MAX_KEYS} keys; remove one that is not used any more")).into());
        }
        let (row, key) = new_key(id, name);
        self.store.api_key_insert(&row)?;
        let entry = KeyEntry::new(&row, member);
        self.inner.write().keys.insert(row.key_hash, entry.clone());
        Ok(Some((entry, key)))
    }

    /// Removes a key; it stops working at once.
    pub fn remove_key(&self, id: &str, key_id: &str) -> anyhow::Result<bool> {
        let _change = self.change.lock();
        if !self.store.api_key_delete(id, key_id)? {
            return Ok(false);
        }
        self.inner.write().keys.retain(|_, k| {
            let gone = k.id == key_id && k.member.id() == id;
            if gone {
                k.revoked.store(true, Ordering::SeqCst);
            }
            !gone
        });
        Ok(true)
    }

    /// Writes counted usage to the database; what cannot be written is kept for the next
    /// time.
    pub fn save_usage(&self) -> anyhow::Result<()> {
        let (members, keys): (Vec<_>, Vec<_>) = {
            let inner = self.inner.read();
            (inner.companies.values().cloned().collect(), inner.keys.values().cloned().collect())
        };
        let mut rows: Vec<UsageDay> = Vec::new();
        for m in &members {
            rows.extend(std::mem::take(&mut m.meter.lock().unsaved).into_values());
        }
        let used: Vec<(String, i64)> = keys
            .iter()
            .filter(|k| k.last_used.load(Ordering::Relaxed) > k.saved_used.load(Ordering::Relaxed))
            .map(|k| (k.id.clone(), k.last_used.load(Ordering::Relaxed)))
            .collect();
        if rows.is_empty() && used.is_empty() {
            return Ok(());
        }
        if let Err(e) = self.store.usage_add(&rows, &used) {
            for row in rows {
                if let Some(m) = members.iter().find(|m| m.id() == row.company_id) {
                    let mut meter = m.meter.lock();
                    let u = meter.unsaved.entry(row.day.clone()).or_insert_with(|| UsageDay { company_id: row.company_id.clone(), day: row.day.clone(), ..Default::default() });
                    u.requests += row.requests;
                    u.images += row.images;
                    u.plates += row.plates;
                    u.errors += row.errors;
                    u.busy_ms += row.busy_ms;
                }
            }
            return Err(e);
        }
        for k in &keys {
            if let Some((_, t)) = used.iter().find(|(id, _)| *id == k.id) {
                k.saved_used.store(*t, Ordering::Relaxed);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;

    pub fn company(id: &str) -> Company {
        Company {
            id: id.into(),
            name: id.to_uppercase(),
            contact: String::new(),
            enabled: true,
            requests_per_minute: 0,
            images_per_day: 0,
            max_cameras: 0,
            allow_lan: false,
            expires_ms: None,
            created_ms: 1,
            updated_ms: 1,
        }
    }

    pub fn member(id: &str) -> Arc<Member> {
        Member::new(company(id), None)
    }

    fn caller(c: Company) -> Caller {
        let (row, _) = new_key(&c.id, "Main");
        Caller::company(KeyEntry::new(&row, Member::new(c, None)))
    }

    #[test]
    fn a_company_owns_exactly_its_prefix() {
        let c = caller(company("acme"));
        assert_eq!(c.full_id("gate-1"), "acme.gate-1");
        assert_eq!(c.full_id("acme.gate-1"), "acme.gate-1");
        assert_eq!(c.full_id("acmeb.gate-1"), "acme.acmeb.gate-1", "another company's name is only a name");
        assert!(c.owns("acme.gate-1"));
        for other in ["acmeb.gate-1", "acme", "ACME.gate-1", "gate-1", ""] {
            assert!(!c.owns(other), "{other:?}");
        }
        assert!(Caller::admin().owns("acme.gate-1") && Caller::admin().full_id("x") == "x");
    }

    #[test]
    fn only_listed_paths_are_open_to_companies() {
        for p in ["/v1", "/v1/me", "/v1/detect", "/v1/detect/scene", "/v1/live", "/v1/live/gate-1", "/v1/cameras/x/start", "/v1/events/stream", "/v1/stats", "/v1/webhooks", "/media/acme.x/20261223/a.jpg"] {
            assert!(company_may_use(p), "{p}");
        }
        for p in ["/metrics", "/v1/admin/companies", "/v1/admin", "/v1/livestock", "/v1/camerasx", "/v1/statsx", "/v1/", "/media", "/v2/detect", "/v1/health/x"] {
            assert!(!company_may_use(p), "{p}");
        }
    }

    #[test]
    fn limits_are_counted() {
        let mut c = company("acme");
        c.requests_per_minute = 2;
        c.images_per_day = 2;
        let who = caller(c);
        // The minute may turn over between the calls; then there is one more to use up.
        let allowed = (0..6).filter(|_| who.admit().is_ok()).count();
        assert!((2..=4).contains(&allowed), "{allowed}");
        let m = who.member().unwrap();
        who.charge().ok().expect("first").keep();
        let unread = who.charge().ok().expect("second");
        assert_eq!(m.used_today().images, 1, "counts when it was analysed");
        assert!(matches!(who.charge(), Err(Refusal::LastOnes)), "the limit is not reached yet");
        drop(unread);
        who.charge().ok().expect("a picture that could not be read does not count").keep();
        assert!(matches!(who.charge(), Err(Refusal::DailyLimit { limit: 2, .. })));
        m.add_work(0, 0);
        who.tally.plates.store(3, Ordering::Relaxed);
        who.book(true);
        let u = m.used_today();
        assert_eq!((u.requests, u.images, u.plates, u.errors), (1, 2, 3, 1));
    }

    #[test]
    fn switched_off_and_expired_companies_are_refused() {
        let mut c = company("acme");
        c.enabled = false;
        assert_eq!(caller(c).admit(), Err(Refusal::Disabled));
        let mut c = company("acme");
        c.expires_ms = Some(5);
        let who = caller(c);
        assert_eq!(who.admit(), Err(Refusal::Expired));
        assert!(!who.still_welcome());
        let who = caller(company("acme"));
        assert!(who.still_welcome());
        who.key().unwrap().revoked.store(true, Ordering::SeqCst);
        assert_eq!((who.check(), who.admit()), (Err(Refusal::Revoked), Err(Refusal::Revoked)));
    }

    #[test]
    fn company_ids() {
        for ok in ["acme", "a", "7up", "acme-vms-2", "abcdefghijklmnopqrstuvw", "comx", "com10", "conrad"] {
            assert!(valid_company_id(ok), "{ok}");
        }
        for bad in ["", "-acme", "Acme", "acme.vms", "acme_vms", "admin", "api", "abcdefghijklmnopqrstuvwx", "ácme", "con", "nul", "com1", "lpt9"] {
            assert!(!valid_company_id(bad), "{bad}");
        }
        assert_eq!(id_from_name("Acme VMS Pvt. Ltd."), "acme-vms-pvt-ltd");
        assert_eq!(id_from_name("  A very long company name indeed  "), "a-very-long-company-nam");
        assert_eq!(id_from_name("कंपनी"), "company");
        assert_eq!(id_from_name("Admin"), "company");
    }

    #[test]
    fn keys_are_random_and_only_their_hash_is_kept() {
        let (a, ka) = new_key("acme", "Main");
        let (b, kb) = new_key("acme", "Main");
        assert!(ka != kb && a.key_hash != b.key_hash && a.id != b.id);
        assert_eq!(a.key_hash, hash_key(&ka));
        assert!(a.hint.starts_with("anpr_") && a.hint.len() < 20 && ka.starts_with(&a.hint[..9]) && ka.ends_with(&a.hint[12..]));
    }
}
