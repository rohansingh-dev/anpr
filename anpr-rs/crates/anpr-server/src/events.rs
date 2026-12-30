//! Stored events, their pictures, live messages, statistics and the watch list.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use anpr_store::{EventQuery, WatchEntry};
use axum::Json;
use axum::extract::{Path, Query, State};
use axum::http::{StatusCode, header};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::sync::broadcast::error::RecvError;

use crate::access::{Caller, company_camera_name};
use crate::cameras::stream_place;
use crate::http::{ApiError, ApiResult, JsonBody, blocking, epoch_ms, parse_bool, parse_time};
use crate::state::AppState;

type S = Arc<AppState>;
type Params = Query<HashMap<String, String>>;

/// Watch list entries one company may have.
const MAX_WATCHED: usize = 5_000;
/// How often an event stream checks that its key is still valid.
const KEY_CHECK: Duration = Duration::from_secs(10);

fn text(q: &HashMap<String, String>, name: &str) -> Option<String> {
    q.get(name).map(|v| v.trim()).filter(|v| !v.is_empty()).map(String::from)
}

fn number(q: &HashMap<String, String>, name: &str) -> ApiResult<Option<i64>> {
    text(q, name).map(|v| v.parse().map_err(|_| ApiError::bad(format!("{name} must be a number, not {v:?}")))).transpose()
}

/// A time in Unix milliseconds or seconds, or as `2026-12-23T08:30:00Z`. One that cannot be
/// read is an error: an answer for all times would be taken for the one that was asked for.
fn time(q: &HashMap<String, String>, name: &str) -> ApiResult<Option<i64>> {
    text(q, name).map(|v| parse_time(&v).ok_or_else(|| ApiError::bad(format!("{name} must be a time such as 2026-12-23T08:30:00Z or Unix time, not {v:?}")))).transpose()
}

/// The cameras a question is about: a company's own, or for the operator those of
/// `?company=` (or all).
fn scope(caller: &Caller, q: &HashMap<String, String>) -> Option<String> {
    caller.prefix().or_else(|| text(q, "company").map(|c| format!("{c}.")))
}

pub async fn list(State(state): State<S>, caller: Caller, Query(q): Params) -> ApiResult<Json<Value>> {
    let after = number(&q, "after")?;
    let query = EventQuery {
        camera_id: text(&q, "camera_id").map(|c| caller.full_id(&c)),
        plate: text(&q, "plate").map(|p| p.to_uppercase()),
        fuzzy: text(&q, "fuzzy").is_some_and(|v| parse_bool(&v)),
        from_ms: time(&q, "from")?,
        to_ms: time(&q, "to")?,
        vehicle_type: text(&q, "vehicle_type"),
        color: text(&q, "color"),
        valid_only: text(&q, "valid_only").is_some_and(|v| parse_bool(&v)),
        confirmed_only: text(&q, "confirmed_only").is_some_and(|v| parse_bool(&v)),
        camera_prefix: scope(&caller, &q),
        before_seq: number(&q, "before")?,
        after_seq: after,
        limit: text(&q, "limit").and_then(|v| v.parse().ok()).unwrap_or(50).clamp(1, 500),
    };
    let limit = query.limit as usize;
    let st = state.clone();
    let evs = blocking(move || {
        let mut query = query;
        // A number that was never given out belongs to another database (this one is new):
        // waiting for it would hide every event until then.
        if query.after_seq.is_some_and(|n| n > 0 && st.store.newest_number().is_ok_and(|newest| n > newest)) {
            query.after_seq = Some(0);
        }
        st.store.query_events(&query)
    })
    .await?;
    let list: Vec<Value> = evs.iter().map(|e| state.event_json(e)).collect();
    let last = evs.last().map(|e| e.seq);
    Ok(Json(match after {
        Some(after) => json!({"ok": true, "events": list, "next_after": last.unwrap_or(after)}),
        // a full page may have more behind it; a short page is the end
        None => json!({"ok": true, "events": list, "next_before": last.filter(|_| evs.len() >= limit)}),
    }))
}

pub async fn get(State(state): State<S>, caller: Caller, Path(id): Path<String>) -> ApiResult<Json<Value>> {
    let st = state.clone();
    let ev = blocking(move || st.store.get_event(&id)).await?.filter(|e| caller.owns(&e.camera_id)).ok_or_else(|| ApiError::not_found("event not found"))?;
    Ok(Json(json!({"ok": true, "event": state.event_json(&ev)})))
}

pub async fn stream(State(state): State<S>, caller: Caller, Query(q): Params) -> ApiResult<Response> {
    let cam = text(&q, "camera_id").map(|c| caller.full_id(&c));
    let include_unconfirmed = text(&q, "unconfirmed").is_none_or(|v| parse_bool(&v));
    // Vehicles still in view, for the dashboard: only for who asks, others get each vehicle once.
    let include_seen = text(&q, "seen").is_some_and(|v| parse_bool(&v));
    let place = stream_place(&caller)?;
    let mut rx = state.bus.subscribe();
    let stream = async_stream::stream! {
        let _place = place;
        let mut check = tokio::time::interval(KEY_CHECK);
        loop {
            let got = tokio::select! {
                got = rx.recv() => got,
                _ = check.tick() => {
                    if caller.still_welcome() { continue; }
                    break;
                }
            };
            match got {
                Ok(m) => {
                    if !caller.owns(&m.camera_id) || cam.as_deref().is_some_and(|c| c != m.camera_id) { continue; }
                    if m.kind == "vehicle" && !include_unconfirmed { continue; }
                    if m.kind == "seen" && !include_seen { continue; }
                    if !caller.still_welcome() { break; }
                    yield Ok::<Event, std::convert::Infallible>(Event::default().event(m.kind).data(m.data.as_str()));
                }
                Err(RecvError::Lagged(n)) => {
                    // The number counts messages of every camera, so a company only learns that it missed some.
                    let data = if caller.is_admin() { json!({"skipped": n}) } else { json!({"skipped": null}) };
                    yield Ok(Event::default().event("lagged").data(data.to_string()));
                }
                Err(RecvError::Closed) => break,
            }
        }
    };
    Ok(Sse::new(stream).keep_alive(KeepAlive::new().interval(Duration::from_secs(15)).text("ping")).into_response())
}

pub async fn stats(State(state): State<S>, caller: Caller, Query(q): Params) -> ApiResult<Json<Value>> {
    let now = chrono::Utc::now().timestamp_millis();
    let from = time(&q, "from")?.unwrap_or(now - 24 * 3600 * 1000);
    let to = time(&q, "to")?.unwrap_or(now);
    let prefix = scope(&caller, &q);
    let st = state.clone();
    let s = blocking(move || st.store.stats_for(prefix.as_deref(), from, to)).await?;
    Ok(Json(json!({"ok": true, "from_ms": from, "to_ms": to, "stats": s})))
}

/// Evidence pictures. The first folder is the camera, so it decides who may see them.
pub async fn media(State(state): State<S>, caller: Caller, Path(path): Path<String>) -> ApiResult<Response> {
    let missing = || ApiError::not_found("media not found");
    let (folder, _) = path.split_once('/').ok_or_else(missing)?;
    let own = match caller.prefix() {
        Some(p) => folder.strip_prefix(&p).is_some_and(company_camera_name),
        None => true,
    };
    if !own {
        return Err(missing());
    }
    let ct = if path.ends_with(".png") { "image/png" } else { "image/jpeg" };
    let st = state.clone();
    let bytes = blocking(move || {
        let f = st.store.evidence_path(&path).ok_or_else(|| anyhow::anyhow!("not found"))?;
        Ok(std::fs::read(f)?)
    })
    .await
    .map_err(|_| missing())?;
    Ok(([(header::CONTENT_TYPE, ct), (header::CACHE_CONTROL, "private, max-age=86400")], bytes).into_response())
}

// ---------------------------------------------------------------------------------------
// watch list

/// Whose watch list is meant: a company's own, or for the operator that of `?company=` (or
/// the operator's).
fn list_owner(state: &AppState, caller: &Caller, q: &HashMap<String, String>) -> ApiResult<String> {
    match text(q, "company") {
        Some(c) if caller.is_admin() => match state.directory.get(&c) {
            Some(m) => Ok(m.id()),
            None => Err(ApiError::not_found(format!("company '{c}' not found"))),
        },
        _ => Ok(caller.owner()),
    }
}

pub async fn watch_list(State(state): State<S>, caller: Caller, Query(q): Params) -> ApiResult<Json<Value>> {
    let owner = list_owner(&state, &caller, &q)?;
    let st = state.clone();
    let l = blocking(move || st.store.watch_list_for(&owner)).await?;
    Ok(Json(json!({"ok": true, "entries": l})))
}

#[derive(Deserialize)]
pub struct WatchAdd {
    plate: String,
    #[serde(default)]
    list: Option<String>,
    #[serde(default)]
    label: Option<String>,
    #[serde(default)]
    notes: Option<String>,
    #[serde(default)]
    fuzzy: Option<bool>,
    #[serde(default)]
    expires_at: Option<Value>,
}

pub async fn watch_add(State(state): State<S>, caller: Caller, Query(q): Params, JsonBody(b): JsonBody<WatchAdd>) -> ApiResult<Response> {
    let plate = anpr_plate::normalise(&b.plate);
    if plate.len() < 4 || plate.len() > 14 {
        return Err(ApiError::invalid("plate must be 4-14 letters/digits"));
    }
    let expires_ms = match &b.expires_at {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) if s.trim().is_empty() => None,
        // Not taken for "never": the entry would then stay for good.
        Some(v) => match v {
            Value::Number(n) => n.as_i64().map(epoch_ms),
            Value::String(s) => parse_time(s.trim()),
            _ => None,
        }
        .ok_or_else(|| ApiError::invalid("expires_at must be a time such as 2026-12-31T23:59:59Z or Unix time"))
        .map(Some)?,
    };
    let owner = list_owner(&state, &caller, &q)?;
    let e = WatchEntry {
        id: 0,
        owner: owner.clone(),
        plate,
        list: b.list.unwrap_or_else(|| "blacklist".into()),
        label: b.label,
        notes: b.notes,
        fuzzy: b.fuzzy.unwrap_or(true),
        created_ms: chrono::Utc::now().timestamp_millis(),
        expires_ms,
    };
    let st = state.clone();
    let adding = match caller.member() {
        Some(m) => Some(m.adding().await),
        None => None,
    };
    let saved = blocking(move || {
        if adding.is_some() && st.store.watch_list_for(&owner)?.len() >= MAX_WATCHED {
            return Err(ApiError::invalid(format!("the watch list has {MAX_WATCHED} entries, which is the most allowed")).into());
        }
        let saved = st.store.watch_add(e)?;
        if !st.directory.knows(&caller) {
            // The company was removed at this moment; nothing of it may stay behind.
            st.store.watch_remove(saved.id)?;
            return Err(ApiError::unauthorized().into());
        }
        Ok(saved)
    })
    .await?;
    Ok((StatusCode::CREATED, Json(json!({"ok": true, "entry": saved}))).into_response())
}

pub async fn watch_remove(State(state): State<S>, caller: Caller, Path(id): Path<String>) -> ApiResult<Json<Value>> {
    let missing = || ApiError::not_found("watchlist entry not found");
    let id: i64 = id.parse().map_err(|_| missing())?;
    let st = state.clone();
    let removed = blocking(move || if caller.is_admin() { st.store.watch_remove(id) } else { st.store.watch_remove_for(&caller.owner(), id) }).await?;
    if removed { Ok(Json(json!({"ok": true}))) } else { Err(missing()) }
}
