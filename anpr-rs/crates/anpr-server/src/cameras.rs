//! `/v1/cameras`: cameras the server reads itself from a stream address.

use std::sync::Arc;
use std::time::Duration;

use anpr_core::{Frame, imageops};
use anpr_store::{Reach, StoredCamera, address_allowed};
use axum::Json;
use axum::body::{Body, Bytes};
use axum::extract::{Path, Query, State};
use axum::http::{StatusCode, header};
use axum::response::{IntoResponse, Response};
use serde_json::{Value, json};

use crate::access::{Caller, Member};
use crate::analysis::Preview;
use crate::api::{FrameQuery, run_scene};
use crate::config::CameraSpec;
use crate::gate::{Gate, NOT_ALLOWED, network_address};
use crate::http::{ApiError, ApiResult, JsonBody, MaybeJson, blocking};
use crate::live::others;
use crate::load::Counted;
use crate::picture::{Options, Sent};
use crate::state::AppState;
use crate::worker::{CameraWorker, camera_config, way_to};

type S = Arc<AppState>;

/// Live views and event streams one company may have open at the same time.
pub const MAX_STREAMS: u32 = 20;
/// Largest picture and highest rate the cameras of a company are analysed with.
pub const COMPANY_SIZE: (u32, u32) = (3840, 2160);
const COMPANY_FPS: f32 = 15.0;
/// Cameras one company may have the server read, when its own limit allows more.
const MAX_REGISTERED: usize = 100;

fn camera_json(state: &AppState, spec: &CameraSpec) -> Value {
    let mut v = serde_json::to_value(spec).unwrap_or(Value::Null);
    let w = state.workers.read().get(&spec.id).cloned();
    if let Value::Object(m) = &mut v {
        let url = anpr_camera::mask_url(&spec.url);
        m.insert("url".into(), json!(url));
        m.insert("url_masked".into(), json!(url));
        m.insert("company".into(), json!(state.directory.owner_of(&spec.id).map(|c| c.id())));
        m.insert("running".into(), json!(w.is_some()));
        m.insert("status".into(), w.as_ref().and_then(|w| w.status()).map(|s| json!(s)).unwrap_or(Value::Null));
        m.insert("stats".into(), w.as_ref().map(|w| json!(*w.stats.lock())).unwrap_or(Value::Null));
        m.insert("paused".into(), json!(w.as_ref().and_then(|w| w.paused())));
        m.insert("frame_url".into(), json!(state.public_url(&format!("/v1/cameras/{}/frame.jpg", spec.id))));
        m.insert("mjpeg_url".into(), json!(state.public_url(&format!("/v1/cameras/{}/mjpeg", spec.id))));
    }
    v
}

fn spec_of(c: StoredCamera) -> anyhow::Result<CameraSpec> {
    let mut spec: CameraSpec = serde_json::from_value(c.config)?;
    spec.id = c.id;
    spec.name = c.name;
    spec.enabled = c.enabled;
    Ok(spec)
}

/// The caller's registered camera; one that belongs to somebody else does not exist.
async fn load_spec(state: &S, caller: &Caller, id: &str) -> ApiResult<CameraSpec> {
    let id = caller.full_id(id);
    let missing = || ApiError::not_found(format!("camera '{id}' not found"));
    if !caller.owns(&id) {
        return Err(missing());
    }
    let (st, wanted) = (state.clone(), id.clone());
    let found = blocking(move || st.store.camera_get(&wanted)).await?;
    spec_of(found.ok_or_else(missing)?).map_err(|e| ApiError::internal(format!("stored camera config: {e}")))
}

fn stored(spec: &CameraSpec, created_ms: Option<i64>) -> anyhow::Result<StoredCamera> {
    let now = chrono::Utc::now().timestamp_millis();
    Ok(StoredCamera {
        id: spec.id.clone(),
        name: spec.name.clone(),
        config: serde_json::to_value(spec)?,
        enabled: spec.enabled,
        created_ms: created_ms.unwrap_or(now),
        updated_ms: now,
    })
}

pub fn save_spec(state: &AppState, spec: &CameraSpec, created_ms: Option<i64>) -> anyhow::Result<()> {
    state.store.camera_upsert(&stored(spec, created_ms)?)
}

/// Saves a camera that exists; one deleted at this moment stays deleted.
fn change_spec(state: &AppState, spec: &CameraSpec) -> anyhow::Result<()> {
    if state.store.camera_update(&stored(spec, None)?)? {
        return Ok(());
    }
    stop_worker(state, &spec.id);
    Err(ApiError::not_found(format!("camera '{}' not found", spec.id)).into())
}

/// Starts reading a camera, again if it runs. One of a company that is switched off stays
/// off until the company may use the service again.
pub fn start_worker(state: &S, spec: CameraSpec) -> anyhow::Result<()> {
    stop_worker(state, &spec.id);
    if state.directory.owner_of(&spec.id).is_some_and(|m| m.open().is_err()) {
        return Ok(());
    }
    let id = spec.id.clone();
    let w = CameraWorker::start(spec, state.clone())?;
    let old = state.workers.write().insert(id, w);
    if let Some(old) = old {
        old.stop(); // started by another request at the same moment
    }
    Ok(())
}

pub fn stop_worker(state: &AppState, id: &str) -> bool {
    let w = state.workers.write().remove(id);
    match w {
        Some(w) => {
            w.stop();
            true
        }
        None => false,
    }
}

/// Stops every camera whose id starts with `prefix`.
pub fn stop_all(state: &AppState, prefix: &str) {
    let ids: Vec<String> = state.workers.read().keys().filter(|id| id.starts_with(prefix)).cloned().collect();
    let gone: Vec<_> = {
        let mut workers = state.workers.write();
        ids.iter().filter_map(|id| workers.remove(id)).collect()
    };
    // Each one takes a moment to end its stream and its open tracks: all at the same time.
    std::thread::scope(|s| {
        for w in &gone {
            s.spawn(|| w.stop());
        }
    });
}

/// Cameras of a company run while it may use the service.
pub fn follow_company(state: &S, m: &Member) -> anyhow::Result<()> {
    if m.open().is_ok() {
        return start_stored(state, &m.prefix());
    }
    stop_all(state, &m.prefix());
    state.live.end_all(state, &m.prefix(), true);
    Ok(())
}

/// Stops the cameras of companies whose time has run out.
pub fn stop_closed(state: &AppState) {
    for m in state.directory.all().iter().filter(|m| m.open().is_err()) {
        stop_all(state, &m.prefix());
    }
}

/// Starts the enabled cameras in the database whose id starts with `prefix` and that do
/// not run yet.
pub fn start_stored(state: &S, prefix: &str) -> anyhow::Result<()> {
    for c in state.store.camera_list()?.into_iter().filter(|c| c.id.starts_with(prefix)) {
        if state.workers.read().contains_key(&c.id) {
            continue;
        }
        let id = c.id.clone();
        match spec_of(c) {
            Ok(spec) if spec.enabled => {
                if let Err(e) = start_worker(state, spec) {
                    tracing::error!(camera = %id, "camera failed to start: {e:#}");
                }
            }
            Ok(_) => {}
            Err(_) => tracing::warn!(camera = %id, "unreadable stored camera config; skipped"),
        }
    }
    Ok(())
}

/// Stops a camera that was started while it was being deleted or its company closed: what
/// stops those cameras may have looked for them a moment too early.
fn stop_if_unwanted(state: &AppState, id: &str) -> anyhow::Result<()> {
    let wanted = state.store.camera_get(id)?.is_some_and(|c| c.enabled) && state.directory.owner_of(id).is_none_or(|m| m.open().is_ok());
    if !wanted {
        stop_worker(state, id);
    }
    Ok(())
}

async fn check_address(url: &str, reach: Reach) -> ApiResult<()> {
    let (host, port) = network_address(url.trim()).map_err(ApiError::invalid)?;
    let found = tokio::time::timeout(Duration::from_secs(5), tokio::net::lookup_host((host.as_str(), port))).await;
    let addrs: Vec<_> = match found {
        Ok(Ok(a)) => a.collect(),
        _ => Vec::new(),
    };
    // Only for a quick answer here; the gate checks again at every connection.
    if addrs.is_empty() || addrs.iter().any(|a| !address_allowed(a.ip(), reach)) {
        return Err(ApiError::invalid(NOT_ALLOWED));
    }
    Ok(())
}

/// Checks a new or changed camera. `address`: the stream address is new.
async fn check(state: &S, caller: &Caller, spec: &CameraSpec, address: bool) -> ApiResult<()> {
    state.camera_id_of(caller, Some(&spec.id))?;
    spec.validate().map_err(|e| ApiError::invalid(format!("{e:#}")))?;
    if let Some(reach) = caller.member().map(|m| m.reach()) {
        if spec.width.is_some_and(|w| w > COMPANY_SIZE.0) || spec.height.is_some_and(|h| h > COMPANY_SIZE.1) || spec.fps.is_some_and(|f| f > COMPANY_FPS) {
            return Err(ApiError::invalid(format!("at most {} x {} pixels and {COMPANY_FPS} pictures per second", COMPANY_SIZE.0, COMPANY_SIZE.1)));
        }
        if address {
            check_address(&spec.url, reach).await?;
        }
    }
    if Gate::is_for(&spec.url) && state.directory.owner_of(&spec.id).is_some() {
        network_address(spec.url.trim()).map_err(ApiError::invalid)?;
    }
    camera_config(spec, state).validate().map_err(|e| ApiError::invalid(e.to_string()))
}

/// The most cameras of a company, those it sends pictures of included.
async fn check_count(state: &S, caller: &Caller, id: &str) -> ApiResult<()> {
    let Some(m) = caller.member() else { return Ok(()) };
    let (prefix, allowed) = (m.prefix(), m.info().max_cameras as usize);
    let registered = state.registered_cameras(&prefix).await?;
    let full = |n: usize| Err(ApiError::new(StatusCode::TOO_MANY_REQUESTS, "camera_limit", format!("{n} cameras are in use, which is the most allowed")).retry_after(60));
    let live = state.live.names(&prefix);
    if allowed > 0 && others(&registered, live.iter(), id) >= allowed {
        return full(allowed);
    }
    if others(&registered, [].iter(), id) >= MAX_REGISTERED { full(MAX_REGISTERED) } else { Ok(()) }
}

fn not_live(state: &S, id: &str) -> ApiResult<()> {
    if state.live.get(id).is_some() {
        return Err(ApiError::conflict(format!("pictures of the camera '{id}' are being sent to /v1/live; use another id")));
    }
    Ok(())
}

pub async fn list(State(state): State<S>, caller: Caller) -> ApiResult<Json<Value>> {
    let st = state.clone();
    let cams = blocking(move || st.store.camera_list()).await?;
    let out: Vec<Value> = cams.into_iter().filter(|c| caller.owns(&c.id)).filter_map(|c| spec_of(c).ok()).map(|s| camera_json(&state, &s)).collect();
    Ok(Json(json!({"ok": true, "cameras": out})))
}

pub async fn create(State(state): State<S>, caller: Caller, JsonBody(mut spec): JsonBody<CameraSpec>) -> ApiResult<Response> {
    spec.id = state.camera_id_of(&caller, Some(&spec.id))?;
    if spec.name.is_empty() {
        spec.name = spec.id.clone();
    }
    check(&state, &caller, &spec, true).await?;
    if load_spec(&state, &caller, &spec.id).await.is_ok() {
        return Err(ApiError::conflict(format!("camera '{}' already exists", spec.id)));
    }
    not_live(&state, &spec.id)?;
    let adding = match caller.member() {
        Some(m) => Some(m.adding().await),
        None => None,
    };
    check_count(&state, &caller, &spec.id).await?;
    let (st, sp) = (state.clone(), spec.clone());
    blocking(move || {
        let id = sp.id.clone();
        save_spec(&st, &sp, None)?;
        drop(adding);
        if !st.directory.knows(&caller) {
            // The company was removed at this moment; nothing of it may stay behind.
            st.store.camera_delete(&id)?;
            return Err(ApiError::unauthorized().into());
        }
        if sp.enabled {
            start_worker(&st, sp)?;
            stop_if_unwanted(&st, &id)?;
        }
        Ok(())
    })
    .await?;
    Ok((StatusCode::CREATED, Json(json!({"ok": true, "camera": camera_json(&state, &spec)}))).into_response())
}

pub async fn get(State(state): State<S>, caller: Caller, Path(id): Path<String>) -> ApiResult<Json<Value>> {
    let spec = load_spec(&state, &caller, &id).await?;
    Ok(Json(json!({"ok": true, "camera": camera_json(&state, &spec)})))
}

pub async fn patch(State(state): State<S>, caller: Caller, Path(id): Path<String>, JsonBody(patch): JsonBody<Value>) -> ApiResult<Json<Value>> {
    let spec = load_spec(&state, &caller, &id).await?;
    let mut v = serde_json::to_value(&spec).map_err(ApiError::internal)?;
    let Value::Object(p) = patch else { return Err(ApiError::bad("PATCH body must be a JSON object")) };
    if let Value::Object(m) = &mut v {
        for (k, val) in p {
            if k == "id" {
                continue; // immutable
            }
            if k == "url" && val.as_str().map(|s| s.contains("***")).unwrap_or(false) {
                continue; // masked url echoed back by a UI: keep the stored secret
            }
            m.insert(k, val);
        }
    }
    let new: CameraSpec = serde_json::from_value(v).map_err(|e| ApiError::invalid(e.to_string()))?;
    check(&state, &caller, &new, new.url != spec.url).await?;
    if new.enabled {
        not_live(&state, &new.id)?;
    }
    let (st, sp) = (state.clone(), new.clone());
    blocking(move || {
        let id = sp.id.clone();
        change_spec(&st, &sp)?;
        if sp.enabled {
            start_worker(&st, sp)?;
            stop_if_unwanted(&st, &id)?;
        } else {
            stop_worker(&st, &id);
        }
        Ok(())
    })
    .await?;
    Ok(Json(json!({"ok": true, "camera": camera_json(&state, &new)})))
}

pub async fn delete(State(state): State<S>, caller: Caller, Path(id): Path<String>) -> ApiResult<Json<Value>> {
    let id = load_spec(&state, &caller, &id).await?.id;
    let st = state.clone();
    let removed = blocking(move || {
        stop_worker(&st, &id);
        st.store.camera_delete(&id)
    })
    .await?;
    if !removed {
        return Err(ApiError::not_found("camera not found"));
    }
    Ok(Json(json!({"ok": true})))
}

pub async fn start(State(state): State<S>, caller: Caller, Path(id): Path<String>) -> ApiResult<Json<Value>> {
    let mut spec = load_spec(&state, &caller, &id).await?;
    spec.enabled = true;
    not_live(&state, &spec.id)?;
    let (st, sp) = (state.clone(), spec.clone());
    blocking(move || {
        let id = sp.id.clone();
        change_spec(&st, &sp)?;
        start_worker(&st, sp)?;
        stop_if_unwanted(&st, &id)
    })
    .await?;
    Ok(Json(json!({"ok": true, "camera": camera_json(&state, &spec)})))
}

pub async fn stop(State(state): State<S>, caller: Caller, Path(id): Path<String>) -> ApiResult<Json<Value>> {
    let mut spec = load_spec(&state, &caller, &id).await?;
    spec.enabled = false;
    let (st, sp) = (state.clone(), spec.clone());
    blocking(move || {
        stop_worker(&st, &sp.id);
        change_spec(&st, &sp)
    })
    .await?;
    Ok(Json(json!({"ok": true, "camera": camera_json(&state, &spec)})))
}

pub async fn snapshot(State(state): State<S>, caller: Caller, Path(id): Path<String>, MaybeJson(mut o): MaybeJson<Options>) -> ApiResult<Response> {
    let ticket = state.load.ticket(caller.member()).ok_or_else(ApiError::busy)?;
    let spec = load_spec(&state, &caller, &id).await?;
    let worker = state.workers.read().get(&spec.id).cloned();
    let (st, sp) = (state.clone(), spec.clone());
    let jpeg = blocking(move || {
        let vf = match worker.and_then(|w| w.latest_frame()) {
            Some(f) => f,
            None => {
                let (cfg, gate) = way_to(&sp, &st)?;
                anpr_camera::grab_frame(&cfg, 15_000).map_err(|e| {
                    let error = format!("{e:#}");
                    no_frame(gate.map_or(error.clone(), |g| g.explain(&error)))
                })?
            }
        };
        imageops::encode_jpeg(&Frame::new(vf.width, vf.height, &vf.data)?, 95)
    })
    .await?;
    o.save = Some(o.save.unwrap_or(true));
    if o.roi.is_none() {
        o.roi = spec.roi;
    }
    run_scene(&state, &caller, ticket, Sent::Bytes(jpeg.into()), o, spec.id, "snapshot").await
}

fn no_frame(why: impl Into<String>) -> ApiError {
    ApiError::new(StatusCode::SERVICE_UNAVAILABLE, "no_frame", why).retry_after(1)
}

/// The JPEG of a camera's last picture. Making it waits for a place like an analysis; after
/// that it is there for everyone.
pub async fn last_picture(state: &S, member: Option<&Arc<Member>>, picture: Arc<Preview>, boxes: bool) -> ApiResult<Bytes> {
    if let Some(jpeg) = picture.ready(boxes) {
        return Ok(jpeg);
    }
    let ticket = state.load.ticket(member).ok_or_else(ApiError::busy)?;
    let slot = state.load.slot(ticket).await.ok_or_else(ApiError::busy)?;
    blocking(move || {
        let _slot = slot;
        picture.jpeg(boxes)
    })
    .await
}

fn running(state: &AppState, caller: &Caller, id: &str) -> ApiResult<Arc<CameraWorker>> {
    let id = caller.full_id(id);
    let w = if caller.owns(&id) { state.workers.read().get(&id).cloned() } else { None };
    w.ok_or_else(|| ApiError::not_found("camera is not running"))
}

pub async fn frame(State(state): State<S>, caller: Caller, Path(id): Path<String>, Query(q): Query<FrameQuery>) -> ApiResult<Response> {
    let picture = running(&state, &caller, &id)?.last_picture().ok_or_else(|| no_frame("the camera has not sent a picture yet"))?;
    let jpeg = last_picture(&state, caller.member(), picture, q.boxes()).await?;
    Ok(([(header::CONTENT_TYPE, "image/jpeg"), (header::CACHE_CONTROL, "no-store")], jpeg).into_response())
}

/// Room for one more long answer of this caller.
pub fn stream_place(caller: &Caller) -> ApiResult<(Counted, Option<Counted>)> {
    let ours = match caller.member() {
        Some(m) if m.open_streams.load(std::sync::atomic::Ordering::Relaxed) >= MAX_STREAMS => {
            return Err(ApiError::new(StatusCode::TOO_MANY_REQUESTS, "rate_limited", format!("{MAX_STREAMS} live views or event streams are open, which is the most allowed")).retry_after(10));
        }
        Some(m) => Some(Counted::new(&m.open_streams)),
        None => None,
    };
    Ok((Counted::new(&caller.streams), ours))
}

pub async fn mjpeg(State(state): State<S>, caller: Caller, Path(id): Path<String>, Query(q): Query<FrameQuery>) -> ApiResult<Response> {
    running(&state, &caller, &id)?;
    let id = caller.full_id(&id);
    let place = stream_place(&caller)?;
    let fps = q.fps.unwrap_or(5.0).clamp(0.5, 15.0);
    let boxes = q.boxes();
    let stream = async_stream::stream! {
        let _place = place;
        let mut tick = tokio::time::interval(Duration::from_secs_f32(1.0 / fps));
        let mut seen = std::time::Instant::now();
        while caller.still_welcome() {
            tick.tick().await;
            // Asked for anew each time: a camera with changed settings has a new worker.
            let worker = state.workers.read().get(&id).cloned();
            let Some(worker) = worker else {
                if seen.elapsed() > Duration::from_secs(5) { break; } // stopped
                continue;
            };
            seen = std::time::Instant::now();
            let Some(picture) = worker.last_picture() else { continue };
            let Ok(jpeg) = last_picture(&state, caller.member(), picture, boxes).await else { continue };
            let mut part = Vec::with_capacity(jpeg.len() + 96);
            part.extend_from_slice(format!("--frame\r\nContent-Type: image/jpeg\r\nContent-Length: {}\r\n\r\n", jpeg.len()).as_bytes());
            part.extend_from_slice(&jpeg);
            part.extend_from_slice(b"\r\n");
            yield Ok::<Bytes, std::io::Error>(Bytes::from(part));
        }
    };
    Response::builder()
        .header(header::CONTENT_TYPE, "multipart/x-mixed-replace; boundary=frame")
        .header(header::CACHE_CONTROL, "no-store")
        .body(Body::from_stream(stream))
        .map_err(ApiError::internal)
}

pub async fn zones(State(state): State<S>, caller: Caller, Path(id): Path<String>) -> ApiResult<Json<Value>> {
    load_spec(&state, &caller, &id).await?;
    Ok(Json(json!({"ok": true, "note": "static false-positive zones are learnt per running worker; restart clears them"})))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn addresses_inside_the_network_need_permission() {
        assert!(check_address("rtsp://203.0.113.7/x", Reach::Lan).await.is_ok(), "documentation addresses are not local ones");
        assert!(check_address("rtsp://192.168.1.20/x", Reach::Lan).await.is_ok());
        assert!(check_address("rtsp://8.8.8.8/x", Reach::Public).await.is_ok());
        for url in ["rtsp://192.168.1.20/x", "rtsp://127.0.0.1/x", "rtsp://2130706433/x", "http://169.254.169.254/latest", "rtsp://[::1]/x"] {
            assert!(check_address(url, Reach::Public).await.is_err(), "{url}");
        }
        for url in ["rtsp://127.0.0.1/x", "rtsp://localhost/x", "rtsp://[::ffff:127.0.0.1]/x", "http://169.254.169.254/latest"] {
            assert!(check_address(url, Reach::Lan).await.is_err(), "{url}");
        }
    }
}
