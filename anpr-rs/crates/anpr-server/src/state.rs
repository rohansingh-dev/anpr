//! Shared application state, metrics and small helpers.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use anpr_core::Analyzer;
use anpr_store::{Store, WebhookDispatcher};
use parking_lot::{Mutex, RwLock};
use prometheus::{HistogramOpts, HistogramVec, IntCounterVec, IntGaugeVec, Opts, Registry};
use serde_json::Value;
use tokio::sync::broadcast;

use crate::access::{Caller, Directory, company_camera_name};
use crate::calls::Calls;
use crate::config::{Config, valid_camera_id};
use crate::http::{ApiError, ApiResult, blocking};
use crate::live::LiveCameras;
use crate::load::Load;
use crate::settings::Settings;
use crate::worker::CameraWorker;

/// Message on the live event bus (SSE).
#[derive(Debug, Clone)]
pub struct BusMsg {
    /// `plate` | `alert` | `camera` | `vehicle`
    pub kind: &'static str,
    pub camera_id: String,
    pub data: Arc<String>,
}

pub struct Metrics {
    pub registry: Registry,
    pub frames: IntCounterVec,
    pub analysed: IntCounterVec,
    pub stage_seconds: HistogramVec,
    pub events: IntCounterVec,
    pub plates_rejected: IntCounterVec,
    pub http_requests: IntCounterVec,
    pub cameras_streaming: IntGaugeVec,
}

impl Metrics {
    pub fn new() -> anyhow::Result<Self> {
        let registry = Registry::new_custom(Some("anpr".into()), None)?;
        let frames = IntCounterVec::new(Opts::new("frames_total", "Frames received from cameras"), &["camera"])?;
        let analysed = IntCounterVec::new(Opts::new("frames_analysed_total", "Frames that passed the motion gate and were analysed"), &["camera"])?;
        let stage_seconds = HistogramVec::new(
            HistogramOpts::new("stage_seconds", "Inference time per stage").buckets(vec![0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0]),
            &["stage"],
        )?;
        let events = IntCounterVec::new(Opts::new("events_total", "Vehicle events by plate status"), &["camera", "plate_status"])?;
        let plates_rejected = IntCounterVec::new(Opts::new("plates_rejected_total", "Plate candidates rejected by a false-positive gate"), &["reason"])?;
        let http_requests = IntCounterVec::new(Opts::new("http_requests_total", "HTTP requests"), &["route", "status"])?;
        let cameras_streaming = IntGaugeVec::new(Opts::new("camera_streaming", "1 when the camera is streaming"), &["camera"])?;
        for c in [
            Box::new(frames.clone()) as Box<dyn prometheus::core::Collector>,
            Box::new(analysed.clone()),
            Box::new(stage_seconds.clone()),
            Box::new(events.clone()),
            Box::new(plates_rejected.clone()),
            Box::new(http_requests.clone()),
            Box::new(cameras_streaming.clone()),
        ] {
            registry.register(c)?;
        }
        Ok(Self { registry, frames, analysed, stage_seconds, events, plates_rejected, http_requests, cameras_streaming })
    }

    pub fn render(&self) -> String {
        use prometheus::Encoder;
        let mut buf = Vec::new();
        let enc = prometheus::TextEncoder::new();
        if enc.encode(&self.registry.gather(), &mut buf).is_err() {
            return String::new();
        }
        String::from_utf8(buf).unwrap_or_default()
    }
}

pub struct AppState {
    pub cfg: Config,
    pub config_dir: PathBuf,
    pub analyzer: Arc<Analyzer>,
    pub store: Arc<Store>,
    pub webhooks: Arc<WebhookDispatcher>,
    pub bus: broadcast::Sender<BusMsg>,
    pub metrics: Arc<Metrics>,
    /// Cameras the server reads itself.
    pub workers: RwLock<HashMap<String, Arc<CameraWorker>>>,
    /// Cameras whose pictures are sent to the API.
    pub live: LiveCameras,
    /// Companies and their keys.
    pub directory: Arc<Directory>,
    pub load: Load,
    pub calls: Calls,
    pub settings: RwLock<Settings>,
    /// Result of the last database check: `{"ok", "problems", "ts_ms"}`.
    pub last_check: Mutex<Option<Value>>,
    /// Held during work on the whole database (check, tidy up, backup).
    pub database_work: tokio::sync::Mutex<()>,
    /// The operator's keys.
    pub api_keys: Vec<String>,
    pub started: Instant,
    pub version: &'static str,
}

impl AppState {
    /// The address of a path of this server: complete when `public_base_url` is set.
    pub fn public_url(&self, path: &str) -> String {
        format!("{}{path}", self.cfg.server.public_base_url.trim_end_matches('/'))
    }

    pub fn media_url(&self, rel: &str) -> String {
        self.public_url(&format!("/media/{}", rel.replace('\\', "/").trim_start_matches('/')))
    }

    /// Event JSON for SSE / webhooks / API: the record plus media URLs.
    pub fn event_json(&self, ev: &anpr_store::EventRecord) -> Value {
        let mut v = serde_json::to_value(ev).unwrap_or(Value::Null);
        if let Value::Object(m) = &mut v {
            for (k, url_key) in [
                ("full_image", "full_image_url"),
                ("annotated_image", "annotated_image_url"),
                ("plate_image", "plate_image_url"),
                ("vehicle_image", "vehicle_image_url"),
            ] {
                let url = m.get(k).and_then(|p| p.as_str()).map(|p| self.media_url(p));
                m.insert(url_key.into(), url.map(Value::String).unwrap_or(Value::Null));
            }
            // flatten the confirmation verdict for consumers
            let status = m.get("extra").and_then(|e| e.get("plate_status")).cloned().unwrap_or(Value::Null);
            m.insert("plate_status".into(), status);
        }
        v
    }

    /// The full id of the camera a caller means, checked: a company's cameras always carry
    /// its prefix.
    pub fn camera_id_of(&self, caller: &Caller, given: Option<&str>) -> ApiResult<String> {
        let given = given.map(str::trim).filter(|s| !s.is_empty()).ok_or_else(|| ApiError::invalid("camera_id is missing: any short name for the camera, for example gate-1"))?;
        let id = caller.full_id(given);
        if !valid_camera_id(&id) {
            return Err(ApiError::invalid("camera_id may have 1 to 64 letters, digits and - _ . (a company's id in front counts too)"));
        }
        match caller.prefix() {
            Some(p) if !company_camera_name(&id[p.len()..]) => Err(ApiError::invalid("camera_id must start and end with a letter or digit")),
            Some(_) => Ok(id),
            None => self.directory.check_camera_id(&id).map(|()| id),
        }
    }

    /// Ids of the registered cameras that start with `prefix`.
    pub async fn registered_cameras(&self, prefix: &str) -> ApiResult<Vec<String>> {
        let (store, prefix) = (self.store.clone(), prefix.to_string());
        blocking(move || store.camera_ids(&prefix)).await
    }

    pub fn publish(&self, kind: &'static str, camera_id: &str, data: &Value) {
        let _ = self.bus.send(BusMsg { kind, camera_id: camera_id.to_string(), data: Arc::new(data.to_string()) });
    }
}

/// Load configured keys, or create/read `<data_dir>/api_key.txt`.
pub fn resolve_api_keys(cfg: &Config) -> anyhow::Result<Vec<String>> {
    if !cfg.auth.enabled {
        return Ok(Vec::new());
    }
    if !cfg.auth.api_keys.is_empty() {
        return Ok(cfg.auth.api_keys.clone());
    }
    let dir = cfg.data_dir();
    std::fs::create_dir_all(&dir)?;
    let p = dir.join("api_key.txt");
    if let Ok(k) = std::fs::read_to_string(&p) {
        let k = k.trim().to_string();
        if k.len() >= 16 {
            return Ok(vec![k]);
        }
    }
    let k = generate_key();
    std::fs::write(&p, format!("{k}\n"))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o600))?; // owner-only secret
    }
    tracing::warn!(path = %p.display(), "generated a new API key (send it as X-API-Key)");
    Ok(vec![k])
}

pub fn generate_key() -> String {
    random_token("anpr_")
}

/// A secret nobody can guess, behind a prefix that tells what it is for.
pub fn random_token(prefix: &str) -> String {
    use sha2::Digest;
    let mut h = sha2::Sha256::new();
    h.update(uuid::Uuid::new_v4().as_bytes());
    h.update(uuid::Uuid::new_v4().as_bytes());
    h.update(chrono::Utc::now().timestamp_nanos_opt().unwrap_or_default().to_le_bytes());
    format!("{prefix}{}", hex::encode(&h.finalize()[..24]))
}
