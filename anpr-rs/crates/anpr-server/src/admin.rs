//! `/v1/admin`: companies and their keys, who is connected, and the database. For the
//! operator only.

use std::collections::HashMap;
use std::path::Path as FsPath;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use anpr_store::{Company, UsageDay};
use axum::body::Body;
use axum::extract::{Path, Query, State};
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use chrono::{Days, Local};
use serde::{Deserialize, Deserializer};
use serde_json::{Map, Value, json};

use crate::access::{Admin, Caller, KeyEntry, Member, valid_company_id};
use crate::api::base_url;
use crate::cameras;
use crate::hooks;
use crate::http::{ApiError, ApiResult, JsonBody, MaybeJson, blocking, epoch_ms, parse_bool};
use crate::settings::Settings;
use crate::state::AppState;

type S = Arc<AppState>;
type Params = Query<HashMap<String, String>>;

/// Days of usage shown for a company.
const USAGE_DAYS: u64 = 31;

pub fn routes() -> Router<S> {
    Router::new()
        .route("/v1/admin/companies", get(companies).post(company_add))
        .route("/v1/admin/companies/{id}", get(company_get).patch(company_change).delete(company_remove))
        .route("/v1/admin/companies/{id}/keys", post(key_add))
        .route("/v1/admin/companies/{id}/keys/{key_id}", delete(key_remove))
        .route("/v1/admin/connections", get(connections))
        .route("/v1/admin/requests", get(requests))
        .route("/v1/admin/database", get(database))
        .route("/v1/admin/database/check", post(database_check))
        .route("/v1/admin/database/optimize", post(database_optimize))
        .route("/v1/admin/database/cleanup", post(database_cleanup))
        .route("/v1/admin/database/backups", get(backups).post(backup_make))
        .route("/v1/admin/database/backups/{name}", get(backup_download).delete(backup_remove))
        .route("/v1/admin/database/backups/{name}/restore", post(restore))
        .route("/v1/admin/database/restore", delete(restore_cancel))
        .route("/v1/admin/settings", get(settings).patch(settings_change))
}

// ---------------------------------------------------------------------------------------
// companies

fn day_text(days_ago: u64) -> String {
    let today = Local::now().date_naive();
    today.checked_sub_days(Days::new(days_ago)).unwrap_or(today).format("%Y-%m-%d").to_string()
}

fn usage_json(u: &UsageDay) -> Value {
    json!({"requests": u.requests, "images": u.images, "plates": u.plates, "errors": u.errors, "busy_ms": u.busy_ms})
}

fn sum<'a>(days: impl Iterator<Item = &'a UsageDay>) -> UsageDay {
    days.fold(UsageDay::default(), |mut a, u| {
        a.requests += u.requests;
        a.images += u.images;
        a.plates += u.plates;
        a.errors += u.errors;
        a.busy_ms += u.busy_ms;
        a
    })
}

fn key_json(k: &KeyEntry) -> Value {
    json!({"id": k.id, "name": k.name, "hint": k.hint, "created_ms": k.created_ms, "last_used_ms": k.last_used_ms()})
}

fn state_of(m: &Member) -> &'static str {
    match m.open() {
        Ok(()) => "active",
        Err(crate::access::Refusal::Expired) => "expired",
        Err(_) => "disabled",
    }
}

fn company_json(state: &AppState, m: &Member, cameras: usize, month: &UsageDay) -> Value {
    let c = m.info();
    let keys = state.directory.keys_of(&c.id);
    json!({
        "id": c.id, "name": c.name, "contact": c.contact, "enabled": c.enabled, "state": state_of(m),
        "requests_per_minute": c.requests_per_minute, "images_per_day": c.images_per_day, "max_cameras": c.max_cameras,
        "allow_lan": c.allow_lan, "expires_ms": c.expires_ms, "created_ms": c.created_ms,
        "last_used_ms": keys.iter().filter_map(|k| k.last_used_ms()).max(),
        "keys": keys.iter().map(|k| key_json(k)).collect::<Vec<_>>(),
        "cameras": cameras,
        "live_cameras": state.live.list(Some(&m.prefix())).len(),
        "today": usage_json(&m.used_today()), "month": usage_json(month),
    })
}

/// Companies with their cameras and the usage of this month, and the stored usage of the
/// asked days (`None`: all companies).
fn overview(state: &AppState, only: Option<&str>) -> anyhow::Result<(Vec<Value>, Vec<UsageDay>)> {
    state.directory.save_usage()?;
    let days = state.store.usage_list(only, &day_text(USAGE_DAYS - 1))?;
    let month = Local::now().format("%Y-%m-").to_string();
    let cams = state.store.camera_list()?;
    let list = match only {
        Some(id) => state.directory.get(id).into_iter().collect(),
        None => state.directory.all(),
    };
    let list = list
        .iter()
        .map(|m| {
            let (id, prefix) = (m.id(), m.prefix());
            let used = sum(days.iter().filter(|u| u.company_id == id && u.day.starts_with(&month)));
            company_json(state, m, cams.iter().filter(|c| c.id.starts_with(&prefix)).count(), &used)
        })
        .collect();
    Ok((list, days))
}

fn unknown(id: &str) -> ApiError {
    ApiError::not_found(format!("company '{id}' not found"))
}

async fn one(state: &S, id: &str) -> ApiResult<(Value, Vec<UsageDay>)> {
    let (st, wanted) = (state.clone(), id.to_string());
    let (list, days) = blocking(move || overview(&st, Some(&wanted))).await?;
    list.into_iter().next().map(|c| (c, days)).ok_or_else(|| unknown(id))
}

async fn companies(_: Admin, State(state): State<S>) -> ApiResult<Json<Value>> {
    let (list, _) = blocking(move || overview(&state, None)).await?;
    Ok(Json(json!({"ok": true, "companies": list})))
}

fn default_true() -> bool {
    true
}

#[derive(Deserialize)]
struct NewCompany {
    name: String,
    #[serde(default)]
    id: Option<String>,
    #[serde(default)]
    contact: Option<String>,
    #[serde(default = "default_true")]
    enabled: bool,
    #[serde(default)]
    requests_per_minute: Option<u32>,
    #[serde(default)]
    images_per_day: Option<u32>,
    #[serde(default)]
    max_cameras: Option<u32>,
    #[serde(default)]
    allow_lan: Option<bool>,
    #[serde(default)]
    expires_ms: Option<i64>,
}

fn checked_name(name: &str) -> ApiResult<String> {
    let name = name.trim();
    if name.is_empty() || name.chars().count() > 200 || name.chars().any(char::is_control) {
        return Err(ApiError::invalid("the name must have 1 to 200 characters"));
    }
    Ok(name.into())
}

/// `null` and `0` mean: no end date.
fn end_date(v: Option<i64>) -> Option<i64> {
    v.filter(|t| *t > 0).map(epoch_ms)
}

/// Both addresses a company needs, as seen by whoever asks.
fn addresses(state: &AppState, headers: &HeaderMap) -> (String, String) {
    let base = base_url(state, headers);
    let docs = format!("{base}/docs");
    (base, docs)
}

async fn company_add(_: Admin, State(state): State<S>, headers: HeaderMap, JsonBody(b): JsonBody<NewCompany>) -> ApiResult<Response> {
    let now = chrono::Utc::now().timestamp_millis();
    let new = Company {
        id: b.id.map(|i| i.trim().to_string()).unwrap_or_default(),
        name: checked_name(&b.name)?,
        contact: b.contact.unwrap_or_default().trim().into(),
        enabled: b.enabled,
        requests_per_minute: b.requests_per_minute.unwrap_or(0),
        images_per_day: b.images_per_day.unwrap_or(0),
        max_cameras: b.max_cameras.unwrap_or(0),
        allow_lan: b.allow_lan.unwrap_or(false),
        expires_ms: end_date(b.expires_ms),
        created_ms: now,
        updated_ms: now,
    };
    let st = state.clone();
    let (member, key, secret) = blocking(move || {
        // A live camera of the operator does not become one of the new company.
        let made = st.directory.create(new, |id| {
            let cam = st.live.names(&format!("{id}.")).pop()?;
            Some(format!("the live camera '{cam}' starts with this id; end it first or choose another id"))
        })?;
        // Nobody has the key yet: what is left of older cameras is not for this company.
        st.live.forget(&format!("{}.", made.0.id()));
        Ok(made)
    })
    .await?;
    tracing::info!(company = %member.id(), "company added");
    let (company, _) = one(&state, &member.id()).await?;
    let (base_url, docs_url) = addresses(&state, &headers);
    let answer = json!({"ok": true, "company": company, "key": key_json(&key), "api_key": secret, "base_url": base_url, "docs_url": docs_url});
    Ok((StatusCode::CREATED, Json(answer)).into_response())
}

async fn company_get(_: Admin, State(state): State<S>, headers: HeaderMap, Path(id): Path<String>) -> ApiResult<Json<Value>> {
    let (company, used) = one(&state, &id).await?;
    let usage: Vec<Value> = (0..USAGE_DAYS)
        .rev()
        .map(|ago| {
            let day = day_text(ago);
            let mut v = usage_json(&sum(used.iter().filter(|u| u.day == day)));
            v["day"] = json!(day);
            v
        })
        .collect();
    let (base_url, docs_url) = addresses(&state, &headers);
    Ok(Json(json!({"ok": true, "company": company, "usage": usage, "base_url": base_url, "docs_url": docs_url})))
}

/// Tells `"expires_ms": null` (no end date) from no `expires_ms` at all (no change).
fn given<'de, D: Deserializer<'de>, T: Deserialize<'de>>(d: D) -> Result<Option<Option<T>>, D::Error> {
    Option::<T>::deserialize(d).map(Some)
}

#[derive(Deserialize)]
struct CompanyChange {
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    contact: Option<String>,
    #[serde(default)]
    enabled: Option<bool>,
    #[serde(default)]
    requests_per_minute: Option<u32>,
    #[serde(default)]
    images_per_day: Option<u32>,
    #[serde(default)]
    max_cameras: Option<u32>,
    #[serde(default)]
    allow_lan: Option<bool>,
    #[serde(default, deserialize_with = "given")]
    expires_ms: Option<Option<i64>>,
}

async fn company_change(_: Admin, State(state): State<S>, Path(id): Path<String>, JsonBody(b): JsonBody<CompanyChange>) -> ApiResult<Json<Value>> {
    let name = b.name.as_deref().map(checked_name).transpose()?;
    let (st, wanted) = (state.clone(), id.clone());
    blocking(move || {
        let lan_before = st.directory.get(&wanted).is_some_and(|m| m.info().allow_lan);
        let changed = st.directory.update(&wanted, |c| {
            if let Some(v) = name {
                c.name = v;
            }
            if let Some(v) = b.contact {
                c.contact = v.trim().into();
            }
            if let Some(v) = b.expires_ms {
                c.expires_ms = end_date(v);
            }
            c.enabled = b.enabled.unwrap_or(c.enabled);
            c.requests_per_minute = b.requests_per_minute.unwrap_or(c.requests_per_minute);
            c.images_per_day = b.images_per_day.unwrap_or(c.images_per_day);
            c.max_cameras = b.max_cameras.unwrap_or(c.max_cameras);
            c.allow_lan = b.allow_lan.unwrap_or(c.allow_lan);
            Ok(())
        })?;
        let member = changed.ok_or_else(|| unknown(&wanted))?;
        st.webhooks.set_reach(&wanted, member.reach());
        if lan_before && !member.info().allow_lan {
            // Connections into the local network end now; the cameras then try again.
            cameras::stop_all(&st, &member.prefix());
        }
        // Switched off or on: its cameras follow.
        cameras::follow_company(&st, &member)
    })
    .await?;
    let (company, _) = one(&state, &id).await?;
    Ok(Json(json!({"ok": true, "company": company})))
}

async fn company_remove(_: Admin, State(state): State<S>, Path(id): Path<String>, Query(q): Params) -> ApiResult<Json<Value>> {
    let with_data = match q.get("data").map(String::as_str) {
        None | Some("" | "keep") => false,
        Some("delete") => true,
        Some(other) => return Err(ApiError::bad(format!("data must be keep or delete, not {other:?}"))),
    };
    let (events, files) = blocking(move || remove(&state, &id, with_data)).await?;
    Ok(Json(json!({"ok": true, "events_deleted": events, "files_deleted": files})))
}

/// Removes a company with its keys, cameras, watch list and webhooks, and its events and
/// pictures when asked to. Returns how many events and files were deleted.
fn remove(state: &S, id: &str, with_data: bool) -> anyhow::Result<(u64, u64)> {
    let prefix = format!("{id}.");
    let Some(member) = state.directory.get(id) else {
        // One that was removed earlier without its data, or whose removal was interrupted.
        return if with_data && valid_company_id(id) { delete_rest(state, id, &prefix) } else { Err(unknown(id).into()) };
    };
    let quiet = || {
        cameras::stop_all(state, &prefix);
        // What is being analysed right now still finishes and may store an event.
        let waited = Instant::now();
        while member.in_flight.load(Ordering::SeqCst) > 0 && waited.elapsed() < Duration::from_secs(15) {
            std::thread::sleep(Duration::from_millis(50));
        }
        state.live.end_all(state, &prefix, !with_data);
        state.live.forget(&prefix);
    };
    let mut deleted = (0, 0);
    if with_data {
        // The company goes last: should this be interrupted, it is still there, switched
        // off, and can be removed again.
        state.directory.update(id, |c| {
            c.enabled = false;
            Ok(())
        })?;
        quiet();
        deleted = delete_all(state, &prefix, "the company is switched off; remove it again when they are free")?;
    }
    if !state.directory.remove(id)? {
        return Err(unknown(id).into());
    }
    for hook in hooks::visible(state, &Caller::admin()).iter().filter(|h| h["company"] == json!(id)) {
        if let Some(hook) = hook["id"].as_str() {
            state.webhooks.remove(hook);
        }
    }
    if !with_data {
        quiet();
    }
    tracing::info!(company = %id, events_deleted = deleted.0, "company removed");
    Ok(deleted)
}

/// Deletes what is left of a company that does not exist any more.
fn delete_rest(state: &S, id: &str, prefix: &str) -> anyhow::Result<(u64, u64)> {
    if !state.store.camera_ids(prefix)?.is_empty() {
        return Err(ApiError::conflict(format!("there is no company '{id}', but cameras whose id starts with '{prefix}' are registered; delete those first")).into());
    }
    let deleted = delete_all(state, prefix, "try again when they are free")?;
    if deleted == (0, 0) { Err(unknown(id).into()) } else { Ok(deleted) }
}

/// Deletes the events and pictures of a company. An error when some are left, because a
/// later company with this id could read them; `advice` says what to do then.
fn delete_all(state: &S, prefix: &str, advice: &str) -> anyhow::Result<(u64, u64)> {
    let (events, files, left) = state.store.delete_events_of(prefix)?;
    if left > 0 {
        return Err(ApiError::conflict(format!("{left} pictures could not be deleted, probably because another program has them open; {advice}")).into());
    }
    Ok((events, files))
}

#[derive(Deserialize, Default)]
struct NewKey {
    #[serde(default)]
    name: Option<String>,
}

async fn key_add(_: Admin, State(state): State<S>, headers: HeaderMap, Path(id): Path<String>, MaybeJson(b): MaybeJson<NewKey>) -> ApiResult<Response> {
    let name = match b.name.as_deref().map(str::trim) {
        None | Some("") => format!("Key of {}", Local::now().format("%Y-%m-%d")),
        Some(n) => checked_name(n)?,
    };
    let (st, wanted) = (state.clone(), id.clone());
    let (key, secret) = blocking(move || st.directory.add_key(&wanted, &name)).await?.ok_or_else(|| unknown(&id))?;
    let (base_url, docs_url) = addresses(&state, &headers);
    Ok((StatusCode::CREATED, Json(json!({"ok": true, "key": key_json(&key), "api_key": secret, "base_url": base_url, "docs_url": docs_url}))).into_response())
}

async fn key_remove(_: Admin, State(state): State<S>, Path((id, key_id)): Path<(String, String)>) -> ApiResult<Json<Value>> {
    if blocking(move || state.directory.remove_key(&id, &key_id)).await? { Ok(Json(json!({"ok": true}))) } else { Err(ApiError::not_found("key not found")) }
}

// ---------------------------------------------------------------------------------------
// connections

async fn connections(_: Admin, State(state): State<S>) -> Json<Value> {
    Json(json!({
        "ok": true,
        "now_ms": chrono::Utc::now().timestamp_millis(),
        "clients": state.calls.clients(),
        "live": state.live.list(None).iter().map(|c| c.json()).collect::<Vec<_>>(),
        "webhooks": hooks::visible(&state, &Caller::admin()),
        "load": state.load.json(),
    }))
}

async fn requests(_: Admin, State(state): State<S>, Query(q): Params) -> Json<Value> {
    let company = q.get("company").map(|c| c.trim()).filter(|c| !c.is_empty());
    let errors = q.get("errors").is_some_and(|v| parse_bool(v));
    let limit = q.get("limit").and_then(|v| v.trim().parse().ok()).unwrap_or(200).clamp(1, 2_000);
    Json(json!({"ok": true, "requests": state.calls.recent(company, errors, limit)}))
}

// ---------------------------------------------------------------------------------------
// database

/// Free and total space of the disk that holds `dir`.
pub fn disk_space(dir: &FsPath) -> Option<(u64, u64)> {
    let dir = std::path::absolute(dir).ok()?;
    let disks = sysinfo::Disks::new_with_refreshed_list().ok()?;
    let disk = (&disks).into_iter().filter(|d| dir.starts_with(d.mount_point())).max_by_key(|d| d.mount_point().components().count())?;
    Some((disk.available_space(), disk.total_space()))
}

/// One large job on the database at a time.
fn database_turn(state: &AppState) -> ApiResult<tokio::sync::MutexGuard<'_, ()>> {
    state.database_work.try_lock().map_err(|_| ApiError::conflict("the database is being checked, tidied up or backed up at this moment; try again when that is done"))
}

async fn database(_: Admin, State(state): State<S>) -> ApiResult<Json<Value>> {
    let st = state.clone();
    let (info, disk) = blocking(move || Ok((st.store.database_info()?, disk_space(&st.cfg.data_dir())))).await?;
    let disk = disk.map(|(free, total)| json!({"free_bytes": free, "total_bytes": total}));
    let settings = *state.settings.read();
    let last_check = state.last_check.lock().clone();
    Ok(Json(json!({"ok": true, "database": info, "disk": disk, "settings": settings, "last_check": last_check})))
}

async fn database_check(_: Admin, State(state): State<S>) -> ApiResult<Json<Value>> {
    let _turn = database_turn(&state)?;
    let st = state.clone();
    let problems = blocking(move || st.store.check_integrity()).await?;
    let healthy = problems.is_empty();
    if !healthy {
        tracing::error!("the database is damaged: {}", problems.join("; "));
    }
    *state.last_check.lock() = Some(json!({"ok": healthy, "problems": problems, "ts_ms": chrono::Utc::now().timestamp_millis()}));
    Ok(Json(json!({"ok": true, "healthy": healthy, "problems": problems})))
}

async fn database_optimize(_: Admin, State(state): State<S>) -> ApiResult<Json<Value>> {
    let _turn = database_turn(&state)?;
    let st = state.clone();
    let r = blocking(move || st.store.optimize()).await?;
    Ok(Json(json!({"ok": true, "bytes_before": r.bytes_before, "bytes_after": r.bytes_after, "duration_ms": r.duration_ms})))
}

#[derive(Deserialize, Default)]
struct Cleanup {
    #[serde(default)]
    older_than_days: Option<u32>,
}

async fn database_cleanup(_: Admin, State(state): State<S>, MaybeJson(b): MaybeJson<Cleanup>) -> ApiResult<Json<Value>> {
    let _turn = database_turn(&state)?;
    let st = state.clone();
    let report = blocking(move || match b.older_than_days {
        Some(days) => st.store.run_retention_older_than(days),
        None => st.store.run_retention(),
    })
    .await?;
    Ok(Json(json!({"ok": true, "report": report})))
}

async fn backups(_: Admin, State(state): State<S>) -> ApiResult<Json<Value>> {
    let list = blocking(move || state.store.backup_list()).await?;
    Ok(Json(json!({"ok": true, "backups": list})))
}

/// Whether there is room for one more copy of the database.
pub fn room_for_backup(state: &AppState) -> anyhow::Result<()> {
    let needed = state.store.database_info()?.size_bytes + 200_000_000;
    match disk_space(&state.cfg.data_dir()) {
        Some((free, _)) if free < needed => Err(ApiError::new(
            StatusCode::INSUFFICIENT_STORAGE,
            "disk_full",
            format!("not enough free space for a backup: {} MB are free, {} MB are needed", free / 1_000_000, needed / 1_000_000),
        )
        .into()),
        _ => Ok(()),
    }
}

async fn backup_make(_: Admin, State(state): State<S>) -> ApiResult<Response> {
    let _turn = database_turn(&state)?;
    let st = state.clone();
    let backup = blocking(move || {
        room_for_backup(&st)?;
        st.store.backup_create(false)
    })
    .await?;
    Ok((StatusCode::CREATED, Json(json!({"ok": true, "backup": backup}))).into_response())
}

fn no_backup() -> ApiError {
    ApiError::not_found("backup not found")
}

async fn backup_download(_: Admin, State(state): State<S>, Path(name): Path<String>) -> ApiResult<Response> {
    let path = state.store.backup_path(&name).ok_or_else(no_backup)?;
    let file = tokio::fs::File::open(path).await.map_err(|_| no_backup())?;
    let size = file.metadata().await.map_err(ApiError::internal)?.len();
    Response::builder()
        .header(header::CONTENT_TYPE, "application/vnd.sqlite3")
        .header(header::CONTENT_LENGTH, size)
        .header(header::CONTENT_DISPOSITION, format!("attachment; filename=\"{name}\""))
        .header(header::CACHE_CONTROL, "no-store")
        .body(Body::from_stream(tokio_util::io::ReaderStream::with_capacity(file, 256 * 1024)))
        .map_err(ApiError::internal)
}

async fn backup_remove(_: Admin, State(state): State<S>, Path(name): Path<String>) -> ApiResult<Json<Value>> {
    if blocking(move || state.store.backup_delete(&name)).await? { Ok(Json(json!({"ok": true}))) } else { Err(no_backup()) }
}

async fn restore(_: Admin, State(state): State<S>, Path(name): Path<String>) -> ApiResult<Json<Value>> {
    let _turn = database_turn(&state)?;
    let st = state.clone();
    blocking(move || {
        st.store.backup_path(&name).ok_or_else(no_backup)?;
        st.store.restore_schedule(&name)
    })
    .await?;
    Ok(Json(json!({"ok": true, "restart_needed": true})))
}

async fn restore_cancel(_: Admin, State(state): State<S>) -> ApiResult<Json<Value>> {
    blocking(move || state.store.restore_cancel()).await?;
    Ok(Json(json!({"ok": true})))
}

fn settings_json(state: &AppState) -> Json<Value> {
    Json(json!({"ok": true, "settings": *state.settings.read(), "defaults": Settings::from_config(&state.cfg)}))
}

async fn settings(_: Admin, State(state): State<S>) -> Json<Value> {
    settings_json(&state)
}

async fn settings_change(_: Admin, State(state): State<S>, JsonBody(changes): JsonBody<Map<String, Value>>) -> ApiResult<Json<Value>> {
    let st = state.clone();
    blocking(move || {
        let mut current = st.settings.write();
        *current = current.change(&changes, &st.cfg, &st.store)?;
        Ok(())
    })
    .await?;
    Ok(settings_json(&state))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_end_date_is_not_the_same_as_no_change() {
        let read = |t: &str| serde_json::from_str::<CompanyChange>(t).unwrap().expires_ms;
        assert_eq!(read("{}"), None);
        assert_eq!(read(r#"{"expires_ms": null}"#), Some(None));
        assert_eq!(read(r#"{"expires_ms": 1798014601123}"#), Some(Some(1_798_014_601_123)));
        assert_eq!((end_date(None), end_date(Some(0)), end_date(Some(1_798_014_601))), (None, None, Some(1_798_014_601_000)));
    }

    #[test]
    fn the_disk_of_the_data_folder_is_found() {
        let (free, total) = disk_space(&std::env::temp_dir()).expect("some disk");
        assert!(total > 0 && free <= total);
    }

    #[test]
    fn the_last_days_have_no_gaps() {
        let days: Vec<String> = (0..USAGE_DAYS).rev().map(day_text).collect();
        assert_eq!(days.len(), 31);
        assert!(days.windows(2).all(|w| w[0] < w[1]), "oldest first");
    }
}
