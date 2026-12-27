//! `/v1/webhooks`: addresses that get events pushed. Those of the configuration file belong
//! to the operator and can only be read here.

use std::sync::Arc;

use anpr_store::{Reach, StoredWebhook, WebhookEndpoint};
use axum::Json;
use axum::extract::{Path, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::access::Caller;
use crate::http::{ApiError, ApiResult, JsonBody, blocking};
use crate::state::AppState;

type S = Arc<AppState>;

/// Webhooks one company may have.
const MAX_HOOKS: usize = 10;
/// What can be delivered.
const KINDS: &[&str] = &["plate", "alert"];

/// The caller's webhooks with the state of their deliveries; all of them for the operator.
pub fn visible(state: &AppState, caller: &Caller) -> Vec<Value> {
    let Value::Array(mut all) = state.webhooks.endpoint_stats() else { return Vec::new() };
    if let Some(m) = caller.member() {
        let id = m.id();
        all.retain(|h| h.get("company").and_then(Value::as_str) == Some(id.as_str()));
    }
    all
}

fn one(state: &AppState, id: &str) -> Value {
    visible(state, &Caller::admin()).into_iter().find(|h| h.get("id").and_then(Value::as_str) == Some(id)).unwrap_or(Value::Null)
}

/// The caller's stored webhook; one of somebody else does not exist.
fn own(state: &AppState, caller: &Caller, id: &str) -> anyhow::Result<StoredWebhook> {
    let found = state.store.webhook_list()?.into_iter().find(|h| h.id == id && (caller.is_admin() || h.owner == caller.owner()));
    found.ok_or_else(|| ApiError::not_found("webhook not found").into())
}

pub async fn list(State(state): State<S>, caller: Caller) -> Json<Value> {
    let mut answer = json!({"ok": true, "endpoints": visible(&state, &caller)});
    if caller.is_admin() {
        answer["deliveries"] = state.webhooks.stats();
    }
    Json(answer)
}

#[derive(Deserialize)]
pub struct HookInput {
    url: String,
    #[serde(default)]
    secret: Option<String>,
    #[serde(default)]
    events: Option<Vec<String>>,
    #[serde(default)]
    cameras: Option<Vec<String>>,
}

pub async fn add(State(state): State<S>, caller: Caller, JsonBody(b): JsonBody<HookInput>) -> ApiResult<Response> {
    let events: Vec<String> = b.events.unwrap_or_default().iter().map(|e| e.trim().to_ascii_lowercase()).filter(|e| !e.is_empty()).collect();
    if let Some(e) = events.iter().find(|e| *e != "*" && !KINDS.contains(&e.as_str())) {
        return Err(ApiError::invalid(format!("events can be \"plate\" and \"alert\", not {e:?}; leave it out to get both")));
    }
    let cameras = b.cameras.unwrap_or_default();
    if cameras.len() > 1_000 {
        return Err(ApiError::invalid("at most 1000 cameras; leave it out to get all of them"));
    }
    let cameras = cameras.iter().map(|c| state.camera_id_of(&caller, Some(c))).collect::<ApiResult<Vec<_>>>()?;
    let secret = match b.secret.map(|s| s.trim().to_string()).filter(|s| !s.is_empty()) {
        Some(s) if s.len() < 16 || s.len() > 256 => return Err(ApiError::invalid("the secret must have 16 to 256 characters; leave it out to get one")),
        Some(s) => s,
        None => crate::state::random_token("whsec_"),
    };
    let reach = caller.member().map_or(Reach::Any, |m| m.reach());
    let now = chrono::Utc::now().timestamp_millis();
    let hook = StoredWebhook {
        id: String::new(),
        owner: caller.owner(),
        endpoint: WebhookEndpoint { url: b.url.trim().into(), secret: secret.clone(), events, cameras, reach, ..Default::default() },
        created_ms: now,
        updated_ms: now,
    };
    let st = state.clone();
    let adding = match caller.member() {
        Some(m) => Some(m.adding().await),
        None => None,
    };
    let (new, saved) = blocking(move || {
        let mine: Vec<_> = st.store.webhook_list()?.into_iter().filter(|h| h.owner == hook.owner).collect();
        let new = !mine.iter().any(|h| h.endpoint.url == hook.endpoint.url);
        if adding.is_some() && new && mine.len() >= MAX_HOOKS {
            return Err(ApiError::invalid(format!("at most {MAX_HOOKS} webhooks; remove one that is not used any more")).into());
        }
        let saved = st.store.webhook_upsert(&hook)?;
        drop(adding);
        st.webhooks.add(&saved)?;
        if let Some(m) = caller.member() {
            // The permission may have changed since it was asked for above.
            st.webhooks.set_reach(&saved.owner, m.reach());
        }
        if !st.directory.knows(&caller) {
            // The company was removed at this moment; nothing of it may stay behind.
            st.store.webhook_delete(&saved.id)?;
            st.webhooks.remove(&saved.id);
            return Err(ApiError::unauthorized().into());
        }
        Ok((new, saved))
    })
    .await?;
    let status = if new { StatusCode::CREATED } else { StatusCode::OK };
    Ok((status, Json(json!({"ok": true, "endpoint": one(&state, &saved.id), "secret": secret}))).into_response())
}

pub async fn remove(State(state): State<S>, caller: Caller, Path(id): Path<String>) -> ApiResult<Json<Value>> {
    let st = state.clone();
    blocking(move || {
        let hook = own(&st, &caller, &id)?;
        st.store.webhook_delete(&hook.id)?;
        st.webhooks.remove(&hook.id);
        Ok(())
    })
    .await?;
    Ok(Json(json!({"ok": true})))
}

fn test_message() -> Value {
    json!({"test": true, "message": "ANPR webhook test", "ts_ms": chrono::Utc::now().timestamp_millis()})
}

pub async fn test(State(state): State<S>, caller: Caller, Path(id): Path<String>) -> ApiResult<Json<Value>> {
    let st = state.clone();
    let queued = blocking(move || {
        let hook = own(&st, &caller, &id)?;
        Ok(st.webhooks.enqueue_to(&hook.id, "test", "test", &test_message()))
    })
    .await?;
    Ok(Json(json!({"ok": true, "queued": u8::from(queued)})))
}

/// A test to every webhook of the caller.
pub async fn test_all(State(state): State<S>, caller: Caller) -> ApiResult<Json<Value>> {
    let st = state.clone();
    let queued = blocking(move || {
        if caller.is_admin() {
            // Webhooks of companies are left out: a test is for whoever asked for it.
            let n = visible(&st, &caller).iter().filter(|h| h.get("company").is_none_or(Value::is_null)).count();
            st.webhooks.enqueue("test", "test", &test_message());
            return Ok(n);
        }
        let owner = caller.owner();
        let mine = st.store.webhook_list()?.into_iter().filter(|h| h.owner == owner);
        Ok(mine.filter(|h| st.webhooks.enqueue_to(&h.id, "test", "test", &test_message())).count())
    })
    .await?;
    Ok(Json(json!({"ok": true, "queued": queued})))
}
