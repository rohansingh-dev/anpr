//! HTTP API v1 (axum): the router, the entrance every request passes, and pictures sent one
//! at a time. See docs/API.md, and docs/VMS_API.md for companies.

use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anpr_core::{Frame, ReadStatus, Scene, SceneOptions, imageops};
use anpr_store::EventRecord;
use axum::extract::{ConnectInfo, DefaultBodyLimit, MatchedPath, Request, State};
use axum::http::{HeaderMap, HeaderValue, Method, StatusCode, header};
use axum::middleware::{self, Next};
use axum::response::{Html, IntoResponse, Response};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use subtle::ConstantTimeEq;

use crate::access::{Caller, company_may_use};
use crate::analysis::roi_px;
use crate::calls::{Call, Who};
use crate::finding::{self, Finding};
use crate::http::{ApiError, ApiResult, ErrorCode, blocking, lend, parse_bool, swallow};
use crate::load::Ticket;
use crate::picture::{self, Options, Sent, query_pairs};
use crate::state::AppState;
use crate::{admin, cameras, events, hooks, live};

type S = Arc<AppState>;

// ---------------------------------------------------------------------------------------
// router

pub fn router(state: S) -> Router {
    let api = Router::new()
        .route("/v1", get(info))
        .route("/v1/health", get(health))
        .route("/v1/ready", get(ready))
        .route("/v1/me", get(me))
        .route("/v1/openapi.json", get(openapi))
        .route("/v1/detect", post(detect))
        .route("/v1/detect/scene", post(detect))
        .route("/v1/live", get(live::list).post(live::post))
        .route("/v1/live/{id}", get(live::get).delete(live::end))
        .route("/v1/live/{id}/frame.jpg", get(live::frame))
        .route("/v1/cameras", get(cameras::list).post(cameras::create))
        .route("/v1/cameras/{id}", get(cameras::get).patch(cameras::patch).delete(cameras::delete))
        .route("/v1/cameras/{id}/start", post(cameras::start))
        .route("/v1/cameras/{id}/stop", post(cameras::stop))
        .route("/v1/cameras/{id}/snapshot", post(cameras::snapshot))
        .route("/v1/cameras/{id}/frame.jpg", get(cameras::frame))
        .route("/v1/cameras/{id}/mjpeg", get(cameras::mjpeg))
        .route("/v1/cameras/{id}/zones", get(cameras::zones))
        .route("/v1/events", get(events::list))
        .route("/v1/events/stream", get(events::stream))
        .route("/v1/events/{id}", get(events::get))
        .route("/v1/stats", get(events::stats))
        .route("/v1/watchlist", get(events::watch_list).post(events::watch_add))
        .route("/v1/watchlist/{id}", delete(events::watch_remove))
        .route("/v1/webhooks", get(hooks::list).post(hooks::add))
        .route("/v1/webhooks/test", post(hooks::test_all))
        .route("/v1/webhooks/{id}", delete(hooks::remove))
        .route("/v1/webhooks/{id}/test", post(hooks::test))
        .merge(admin::routes())
        .route("/media/{*path}", get(events::media))
        .route("/metrics", get(metrics))
        .route("/docs", get(docs))
        .route("/", get(dashboard))
        .route("/index.html", get(dashboard));
    let body_limit = state.cfg.server.max_body_mb * 1024 * 1024;
    api.layer(middleware::from_fn_with_state(state.clone(), entrance))
        .layer(DefaultBodyLimit::max(body_limit))
        .layer(cors(&state))
        // Request spans carry the path only: query strings may hold `?api_key=`.
        .layer(tower_http::trace::TraceLayer::new_for_http().make_span_with(|req: &Request| {
            tracing::debug_span!("http", method = %req.method(), path = %req.uri().path())
        }))
        .with_state(state)
}

fn cors(state: &AppState) -> tower_http::cors::CorsLayer {
    use tower_http::cors::{AllowOrigin, Any, CorsLayer};
    let origins = &state.cfg.server.cors_origins;
    let base = CorsLayer::new()
        .allow_methods([Method::GET, Method::POST, Method::PATCH, Method::DELETE, Method::OPTIONS])
        .allow_headers(Any)
        .expose_headers([header::RETRY_AFTER])
        .max_age(Duration::from_secs(3600));
    if origins.is_empty() {
        base
    } else if origins.iter().any(|o| o == "*") {
        base.allow_origin(Any)
    } else {
        let list: Vec<HeaderValue> = origins.iter().filter_map(|o| o.parse().ok()).collect();
        base.allow_origin(AllowOrigin::list(list))
    }
}

// ---------------------------------------------------------------------------------------
// entrance

fn admin_key(state: &AppState, presented: &str) -> bool {
    let p = presented.as_bytes();
    let mut ok = 0u8;
    for k in &state.api_keys {
        ok |= k.as_bytes().ct_eq(p).unwrap_u8();
    }
    ok == 1
}

/// The key of a request: `X-API-Key`, `Authorization: Bearer`, or `?api_key=` where a
/// program cannot send headers (pictures and streams in a web page).
fn presented_key(req: &Request) -> Option<String> {
    let text = |name| req.headers().get(name).and_then(|v| v.to_str().ok()).map(str::trim);
    let bearer = |v: &str| v.get(..7).filter(|p| p.eq_ignore_ascii_case("bearer ")).map(|_| v[7..].trim().to_string());
    let key = text(header::HeaderName::from_static("x-api-key")).map(String::from).or_else(|| text(header::AUTHORIZATION).and_then(bearer));
    let key = key.or_else(|| {
        if req.method() != Method::GET && req.method() != Method::HEAD {
            return None;
        }
        query_pairs(req.uri().query()?).into_iter().find(|(k, _)| k == "api_key").map(|(_, v)| v.trim().to_string())
    });
    key.filter(|k| !k.is_empty())
}

fn is_public(state: &AppState, method: &Method, path: &str) -> bool {
    matches!(path, "/" | "/index.html" | "/docs" | "/v1/health" | "/v1/ready" | "/v1/openapi.json")
        || method == Method::OPTIONS
        || (path == "/metrics" && state.cfg.auth.metrics_public)
        || (path.starts_with("/media/") && state.cfg.auth.media_public)
}

/// Address of the caller; behind a proxy on this machine or network the one it reports.
fn client_ip(req: &Request) -> IpAddr {
    let peer = req.extensions().get::<ConnectInfo<SocketAddr>>().map_or(IpAddr::V4(Ipv4Addr::UNSPECIFIED), |c| c.0.ip().to_canonical());
    let near = match peer {
        IpAddr::V4(v) => v.is_loopback() || v.is_private(),
        IpAddr::V6(v) => v.is_loopback() || (v.segments()[0] & 0xfe00) == 0xfc00,
    };
    let forwarded = || req.headers().get_all("x-forwarded-for").iter().next_back()?.to_str().ok()?.rsplit(',').next()?.trim().parse::<IpAddr>().ok();
    if near { forwarded().map_or(peer, |ip| ip.to_canonical()) } else { peer }
}

/// Every error answer is JSON, also those made by the framework.
async fn as_json(resp: Response) -> Response {
    let status = resp.status();
    let is_json = resp.headers().get(header::CONTENT_TYPE).is_some_and(|v| v.as_bytes().starts_with(b"application/json"));
    if !(status.is_client_error() || status.is_server_error()) || is_json {
        return resp;
    }
    let (parts, body) = resp.into_parts();
    let said = axum::body::to_bytes(body, 4096).await.ok().and_then(|b| String::from_utf8(b.to_vec()).ok()).filter(|t| !t.trim().is_empty());
    let (code, usual) = match status {
        StatusCode::NOT_FOUND => ("not_found", "there is nothing at this address; see /docs"),
        StatusCode::METHOD_NOT_ALLOWED => ("method_not_allowed", "this address does not take this method; see /docs"),
        StatusCode::PAYLOAD_TOO_LARGE => ("too_large", "the request is larger than this server accepts"),
        s if s.is_client_error() => ("bad_request", "the request could not be read"),
        _ => ("internal", "internal error (see server log)"),
    };
    let mut answer = ApiError::new(status, code, said.unwrap_or_else(|| usual.into())).into_response();
    if let Some(allow) = parts.headers.get(header::ALLOW) {
        answer.headers_mut().insert(header::ALLOW, allow.clone());
    }
    answer
}

/// Decides who is calling and what they may do, answers errors as JSON, and counts.
async fn entrance(State(state): State<S>, req: Request, next: Next) -> Response {
    // Somebody who asks first ("Expect: 100-continue") sends nothing after a refusal.
    let asks_first = req.headers().contains_key(header::EXPECT);
    let (parts, body) = req.into_parts();
    let (body, rest) = lend(body);
    let resp = admitted(state, Request::from_parts(parts, body), next).await;
    if !asks_first && (resp.status().is_client_error() || resp.status().is_server_error()) {
        swallow(rest).await;
    }
    resp
}

async fn admitted(state: S, mut req: Request, next: Next) -> Response {
    let started = Instant::now();
    let ts_ms = chrono::Utc::now().timestamp_millis();
    let matched = req.extensions().get::<MatchedPath>().map(|m| m.as_str().to_string());
    let exists = matched.is_some();
    let route = matched.unwrap_or_else(|| "unmatched".into());
    let (method, path) = (req.method().clone(), req.uri().path().to_string());
    let public = is_public(&state, &method, &path);

    let key = presented_key(&req);
    let company = key.as_deref().and_then(|k| state.directory.identify(k));
    let open = !state.cfg.auth.enabled || state.api_keys.is_empty();
    let operator = company.is_none() && (open || key.as_deref().is_some_and(|k| admin_key(&state, k)));

    if public {
        if operator || path.starts_with("/media/") {
            req.extensions_mut().insert(Caller::admin());
        }
        let resp = as_json(next.run(req).await).await;
        state.metrics.http_requests.with_label_values(&[route.as_str(), resp.status().as_str()]).inc();
        return resp;
    }

    let mut caller = company.or_else(|| operator.then(Caller::admin));
    let info = caller.as_ref().and_then(|c| c.member()).map(|m| m.info());
    let who = Who {
        company: info.as_ref().map(|c| c.id.clone()),
        company_name: info.map(|c| c.name),
        key: caller.as_ref().and_then(|c| c.key()).map(|k| k.name.clone()),
        refused: caller.is_none(),
        ip: client_ip(&req),
        agent: req.headers().get(header::USER_AGENT).and_then(|v| v.to_str().ok()).unwrap_or("").to_string(),
    };
    let bytes_in = req.headers().get(header::CONTENT_LENGTH).and_then(|v| v.to_str().ok()).and_then(|v| v.parse().ok()).unwrap_or(0);
    let client = state.calls.arrive(&who);

    let refusal = match &mut caller {
        None if key.is_some() => Some(ApiError::new(StatusCode::UNAUTHORIZED, "unauthorized", "invalid API key")),
        None => Some(ApiError::new(StatusCode::UNAUTHORIZED, "unauthorized", "missing API key (X-API-Key header or Authorization: Bearer)")),
        Some(c) => {
            c.streams = client.streams;
            match c.admit() {
                Err(r) => Some(r.into()),
                // An address that does not exist is a 404 for them as well, not a 403.
                Ok(()) if exists && !c.is_admin() && !company_may_use(&path) => Some(ApiError::forbidden("this address is for the operator of the server")),
                Ok(()) => None,
            }
        }
    };
    let resp = match (refusal, &caller) {
        (None, Some(c)) => {
            req.extensions_mut().insert(c.clone());
            as_json(next.run(req).await).await
        }
        (refusal, _) => refusal.unwrap_or_else(|| ApiError::internal("request without a caller")).into_response(),
    };

    let status = resp.status();
    let failed = status.is_client_error() || status.is_server_error();
    let error = resp.extensions().get::<ErrorCode>().map(|e| e.0).or_else(|| failed.then_some("error"));
    state.metrics.http_requests.with_label_values(&[route.as_str(), status.as_str()]).inc();
    let (images, plates) = match &caller {
        Some(c) => {
            c.book(failed);
            c.tally.seen()
        }
        None => (0, 0),
    };
    // The dashboard asks every few seconds; that would push everything else out of the list.
    // So would a program that keeps calling with a wrong key.
    let routine = caller.as_ref().is_some_and(|c| c.is_admin()) && method == Method::GET && !failed;
    let log = !routine && !(who.refused && client.last_minute > 5);
    let ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
    let call = Call {
        ts_ms,
        company: who.company.clone(),
        key: who.key.clone(),
        ip: who.ip.to_string(),
        method: method.to_string(),
        path,
        status: status.as_u16(),
        ms,
        bytes_in,
        images,
        plates,
        error,
    };
    state.calls.finish(&who, call, log);
    resp
}

// ---------------------------------------------------------------------------------------
// service

fn page(html: &'static str) -> Response {
    ([(header::CACHE_CONTROL, "no-cache"), (header::X_CONTENT_TYPE_OPTIONS, "nosniff")], Html(html)).into_response()
}

async fn dashboard() -> Response {
    page(include_str!("../static/index.html"))
}

async fn docs() -> Response {
    page(include_str!("../static/docs.html"))
}

async fn openapi() -> Response {
    ([(header::CONTENT_TYPE, "application/json"), (header::CACHE_CONTROL, "no-cache")], include_str!("../static/openapi.json")).into_response()
}

/// The address of this server as the caller reaches it.
pub fn base_url(state: &AppState, headers: &HeaderMap) -> String {
    if let Some(u) = state.cfg.public_base() {
        return u.into();
    }
    let text = |name: header::HeaderName| headers.get(name).and_then(|h| h.to_str().ok()).map(str::trim).filter(|v| !v.is_empty());
    let host = text(header::HOST).unwrap_or("localhost");
    let own = if state.cfg.server.tls_cert.is_empty() { "http" } else { "https" };
    let proto = text(header::HeaderName::from_static("x-forwarded-proto")).filter(|p| matches!(*p, "http" | "https")).unwrap_or(own);
    format!("{proto}://{host}")
}

async fn info(State(state): State<S>, caller: Caller, headers: HeaderMap) -> Json<Value> {
    let base = base_url(&state, &headers);
    let mut v = json!({
        "ok": true,
        "service": "anpr",
        "version": state.version,
        "base_url": base,
        "docs_url": format!("{base}/docs"),
        "auth": if state.cfg.auth.enabled { "X-API-Key header or Authorization: Bearer <key>" } else { "disabled" },
        "endpoints": [
            "GET /v1/me", "POST /v1/detect", "GET|POST /v1/live", "GET|DELETE /v1/live/{camera_id}",
            "GET /v1/live/{camera_id}/frame.jpg", "GET|POST /v1/cameras",
            "GET|PATCH|DELETE /v1/cameras/{id}", "POST /v1/cameras/{id}/start|stop|snapshot",
            "GET /v1/cameras/{id}/frame.jpg", "GET /v1/cameras/{id}/mjpeg", "GET /v1/events",
            "GET /v1/events/{id}", "GET /v1/events/stream (SSE)", "GET /v1/stats",
            "GET|POST /v1/watchlist", "DELETE /v1/watchlist/{id}", "GET|POST /v1/webhooks",
            "DELETE /v1/webhooks/{id}", "POST /v1/webhooks/{id}/test", "POST /v1/webhooks/test",
            "GET /media/{path}", "GET /v1/health", "GET /v1/ready", "GET /v1/openapi.json", "GET /docs"
        ],
    });
    if caller.is_admin() {
        if let Some(list) = v["endpoints"].as_array_mut() {
            list.extend(["GET /metrics", "/v1/admin/companies", "/v1/admin/connections", "/v1/admin/requests", "/v1/admin/database", "/v1/admin/settings"].map(Value::from));
        }
        v["models"] = json!(state.analyzer.info());
    }
    Json(v)
}

/// `GET /v1/me`: whose key this is, its limits and what is used today.
async fn me(State(state): State<S>, caller: Caller, headers: HeaderMap) -> Json<Value> {
    let base = base_url(&state, &headers);
    let mut v = json!({
        "ok": true, "role": "admin", "company": null, "key": null,
        "base_url": base, "docs_url": format!("{base}/docs"), "limits": null, "today": null,
    });
    if let Some(k) = caller.key() {
        let (c, u) = (k.member.info(), k.member.used_today());
        v["role"] = json!("company");
        v["company"] = json!({"id": c.id, "name": c.name});
        v["key"] = json!({"id": k.id, "name": k.name});
        v["limits"] = json!({"requests_per_minute": c.requests_per_minute, "images_per_day": c.images_per_day, "max_cameras": c.max_cameras, "expires_ms": c.expires_ms});
        v["today"] = json!({"requests": u.requests, "images": u.images, "plates": u.plates, "errors": u.errors});
    }
    Json(v)
}

/// Public: that the service runs. With an admin key also what it runs on and with.
async fn health(State(state): State<S>, req: Request) -> Json<Value> {
    let mut v = json!({"status": "ok", "version": state.version, "uptime_s": state.started.elapsed().as_secs()});
    if !req.extensions().get::<Caller>().is_some_and(Caller::is_admin) {
        return Json(v);
    }
    let (total_mb, used_mb) = match sysinfo::System::new() {
        Ok(mut sys) => {
            sys.refresh_memory();
            (Some(sys.total_memory() / 1_048_576), Some(sys.used_memory() / 1_048_576))
        }
        Err(_) => (None, None),
    };
    let (total, streaming) = {
        let workers = state.workers.read();
        (workers.len(), workers.values().filter(|w| w.status().is_some_and(|s| s.state.is_streaming())).count())
    };
    v["host"] = json!({
        "cpus": std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1),
        "total_memory_mb": total_mb,
        "used_memory_mb": used_mb,
        "os": sysinfo::System::long_os_version().ok(),
    });
    v["device"] = json!(state.cfg.engine.device);
    v["providers"] = json!(anpr_core::compiled_providers());
    v["models"] = json!(state.analyzer.info());
    v["cameras"] = json!({"total": total, "streaming": streaming, "live": state.live.list(None).len()});
    v["webhooks"] = state.webhooks.stats();
    Json(v)
}

async fn ready(State(state): State<S>) -> Response {
    if state.analyzer.has_ocr() || state.cfg.models.ocr.is_empty() {
        (StatusCode::OK, Json(json!({"ready": true}))).into_response()
    } else {
        (StatusCode::SERVICE_UNAVAILABLE, Json(json!({"ready": false}))).into_response()
    }
}

async fn metrics(State(state): State<S>) -> Response {
    ([(header::CONTENT_TYPE, "text/plain; version=0.0.4")], state.metrics.render()).into_response()
}

/// Options of the picture addresses (`frame.jpg`, `mjpeg`).
#[derive(Deserialize, Default)]
#[serde(default)]
pub struct FrameQuery {
    annotate: Option<String>,
    pub fps: Option<f32>,
}

impl FrameQuery {
    pub fn boxes(&self) -> bool {
        self.annotate.as_deref().is_none_or(parse_bool)
    }
}

// ---------------------------------------------------------------------------------------
// one picture

async fn detect(State(state): State<S>, caller: Caller, req: Request) -> ApiResult<Response> {
    let ticket = state.load.ticket(caller.member()).ok_or_else(ApiError::busy)?;
    let (options, sent) = picture::receive(&state, &caller, req).await?;
    let named = options.camera_id.as_deref().filter(|c| !c.trim().is_empty());
    let camera_id = match (named, caller.prefix()) {
        (Some(c), _) => state.camera_id_of(&caller, Some(c))?,
        (None, Some(prefix)) => format!("{prefix}upload"),
        (None, None) => "api".into(),
    };
    run_scene(&state, &caller, ticket, sent, options, camera_id, "api").await
}

#[derive(Serialize)]
struct Answer {
    ok: bool,
    results: Vec<Finding>,
    timing_ms: Value,
    image: Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    scene: Option<Scene>,
}

/// Analyses one picture for a caller; stores it when asked to.
pub async fn run_scene(state: &S, caller: &Caller, ticket: Ticket, sent: Sent, o: Options, camera_id: String, source: &'static str) -> ApiResult<Response> {
    let started = Instant::now();
    let charge = caller.charge()?;
    let slot = state.load.slot(ticket).await.ok_or_else(ApiError::busy)?;
    let (st, who) = (state.clone(), caller.clone());
    let with_scene = o.detail.unwrap_or(true);
    let (scene, image) = blocking(move || {
        let _slot = slot;
        // The upload and the wait took time.
        who.check().map_err(ApiError::from)?;
        let t = Instant::now();
        let img = picture::unpack(&sent.bytes()?)?;
        let decode_ms = t.elapsed().as_secs_f32() * 1000.0;
        let frame = Frame::new(img.width, img.height, &img.data)?;
        let opts = SceneOptions {
            do_ocr: o.ocr.unwrap_or(true),
            source: camera_id.clone(),
            roi: roi_px(o.roi, img.width, img.height),
            plate_conf: o.plate_conf,
            vehicle_conf: o.vehicle_conf,
            detect_mode: o.detect_mode,
            ..Default::default()
        };
        let mut scene = st.analyzer.scene(&frame, &opts, &st.cfg.gate)?;
        scene.timings_ms.decode_ms = decode_ms;
        charge.keep();
        let save = o.save.unwrap_or(false);
        let image = if save || o.annotate.unwrap_or(false) {
            // Nothing of a company may be stored once it is being removed.
            who.check().map_err(ApiError::from)?;
            store(&st, &who.owner(), &frame, &scene, &camera_id, source, save)?
        } else {
            Value::Null
        };
        Ok((scene, image))
    })
    .await?;

    let t = &scene.timings_ms;
    let worked = t.decode_ms + t.detect_ms + t.verify_ms + t.ocr_ms;
    let results = finding::from_scene(&scene);
    let read = results.iter().filter(|f| f.status == "read").count();
    state.load.took(worked);
    caller.tally.set(1, u32::try_from(read).unwrap_or(u32::MAX), worked);
    let timing_ms = json!({"decode": t.decode_ms, "detect": t.detect_ms, "verify": t.verify_ms, "ocr": t.ocr_ms, "total": started.elapsed().as_secs_f32() * 1000.0});
    Ok(Json(Answer { ok: true, results, timing_ms, image, scene: with_scene.then_some(scene) }).into_response())
}

/// Keeps the picture and a copy with boxes; with `events` also one event per vehicle.
fn store(state: &AppState, owner: &str, frame: &Frame<'_>, scene: &Scene, camera_id: &str, source: &str, events: bool) -> anyhow::Result<Value> {
    let new_id = || format!("evt_{}", uuid::Uuid::new_v4().simple());
    let id = new_id();
    let ts = chrono::Utc::now().timestamp_millis();
    let full = state.store.save_evidence(camera_id, ts, &id, "full", &imageops::encode_jpeg(frame, 90)?)?;
    let vis = anpr_core::draw_scene(frame, scene);
    let ann = state.store.save_evidence(camera_id, ts, &id, "annotated", &imageops::encode_jpeg(&vis.view(), 88)?)?;
    let image = json!({"full_url": state.media_url(&full), "annotated_url": state.media_url(&ann)});
    if !events {
        return Ok(image);
    }
    for (vi, v) in scene.vehicles.iter().enumerate() {
        let pl = v.plate.as_ref();
        let read = pl.is_some_and(|x| x.read_status == ReadStatus::Read);
        let mut rec = EventRecord {
            id: if vi == 0 { id.clone() } else { new_id() },
            camera_id: camera_id.into(),
            source: source.into(),
            ts_ms: ts,
            plate_text: pl.and_then(|x| x.plate_text.clone()),
            plate_raw: pl.and_then(|x| x.plate_text_raw.clone()),
            plate_conf: pl.and_then(|x| x.ocr_conf),
            plate_valid: pl.is_some_and(|x| x.valid_format),
            plate_format: pl.and_then(|x| x.plate_format.clone()),
            state_code: pl.and_then(|x| x.state_code.clone()),
            vehicle_type: v.vehicle_type.clone(),
            vehicle_type_conf: v.vehicle_type_conf,
            vehicle_color: Some(v.vehicle_color_name.clone()).filter(|c| c != "unknown"),
            vehicle_color_conf: Some(v.vehicle_color.share),
            votes: u32::from(read),
            reads: u32::from(pl.is_some()),
            vehicle_bbox: v.vehicle_bbox.as_ref().map(|b| [b.x1 as f32, b.y1 as f32, b.x2 as f32, b.y2 as f32]),
            plate_bbox: pl.map(|x| [x.plate_bbox.x1 as f32, x.plate_bbox.y1 as f32, x.plate_bbox.x2 as f32, x.plate_bbox.y2 as f32]),
            image_w: frame.width,
            image_h: frame.height,
            full_image: Some(full.clone()),
            annotated_image: Some(ann.clone()),
            extra: json!({"plate_status": if read { "single_image_read" } else if pl.is_some() { "unconfirmed" } else { "none" },
                          "read_status": pl.map(|x| x.read_status), "verifier": pl.and_then(|x| x.verifier_score)}),
            ..Default::default()
        };
        if let Err(e) = state.store.insert_event_for(owner, &mut rec) {
            if vi == 0 {
                state.store.discard_pictures(&rec); // no event leads to them
            }
            return Err(e);
        }
    }
    Ok(image)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request(uri: &str, headers: &[(&'static str, &str)]) -> Request {
        let mut b = Request::builder().uri(uri);
        for (k, v) in headers {
            b = b.header(*k, *v);
        }
        b.body(axum::body::Body::empty()).unwrap()
    }

    #[test]
    fn keys_are_found_wherever_clients_put_them() {
        for req in [
            request("/v1/me", &[("x-api-key", " k+=1 ")]),
            request("/v1/me", &[("authorization", "Bearer k+=1")]),
            request("/v1/me", &[("authorization", "bearer  k+=1")]),
            request("/v1/me?x=1&api_key=k%2B%3D1", &[]),
        ] {
            assert_eq!(presented_key(&req).as_deref(), Some("k+=1"), "{req:?}");
        }
        for req in [request("/v1/me", &[]), request("/v1/me", &[("x-api-key", "")]), request("/v1/me", &[("authorization", "Basic abc")]), request("/v1/me?api_key=", &[])] {
            assert_eq!(presented_key(&req), None, "{req:?}");
        }
        let mut post = request("/v1/live?api_key=k", &[]);
        *post.method_mut() = Method::POST;
        assert_eq!(presented_key(&post), None, "only for reading");
    }

    #[test]
    fn the_address_of_a_proxy_is_not_the_client() {
        let ip = |peer: &str, forwarded: Option<&str>| {
            let mut r = request("/v1/me", &forwarded.map(|f| ("x-forwarded-for", f)).into_iter().collect::<Vec<_>>());
            r.extensions_mut().insert(ConnectInfo(SocketAddr::new(peer.parse().unwrap(), 5000)));
            client_ip(&r).to_string()
        };
        assert_eq!(ip("127.0.0.1", Some("203.0.113.9")), "203.0.113.9");
        assert_eq!(ip("127.0.0.1", Some("1.2.3.4, 203.0.113.9")), "203.0.113.9", "the entry the proxy itself has added");
        assert_eq!(ip("::ffff:192.168.1.5", None), "192.168.1.5");
        assert_eq!(ip("198.51.100.7", Some("203.0.113.9")), "198.51.100.7", "anybody can send that header");
    }

    #[tokio::test]
    async fn errors_of_the_framework_become_json() {
        let plain = (StatusCode::BAD_REQUEST, "Failed to deserialize query string").into_response();
        let r = as_json(plain).await;
        assert_eq!((r.status(), r.extensions().get::<ErrorCode>().map(|e| e.0)), (StatusCode::BAD_REQUEST, Some("bad_request")));
        let body = axum::body::to_bytes(r.into_body(), 1000).await.unwrap();
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!((v["ok"].as_bool(), v["error"]["message"].as_str()), (Some(false), Some("Failed to deserialize query string")));
        let r = as_json((StatusCode::METHOD_NOT_ALLOWED, [(header::ALLOW, "POST")]).into_response()).await;
        assert_eq!(r.headers()[header::ALLOW], "POST");
        let r = as_json((StatusCode::SERVICE_UNAVAILABLE, Json(json!({"ready": false}))).into_response()).await;
        assert!(r.extensions().get::<ErrorCode>().is_none(), "JSON answers stay as they are");
    }
}
