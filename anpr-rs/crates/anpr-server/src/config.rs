//! `anpr.toml` + environment overrides (`ANPR_<SECTION>_<KEY>`, e.g. `ANPR_SERVER_PORT=9000`,
//! `ANPR_API_KEYS=k1,k2`, `ANPR_ENGINE_DEVICE=cpu`).

use std::path::{Path, PathBuf};

use anpr_core::{DetectMode, GateConfig, StaticZoneConfig};
use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ServerSection {
    pub host: String,
    pub port: u16,
    /// Public URL when served behind a reverse proxy / domain (`https://anpr.example.com`).
    pub public_base_url: String,
    pub cors_origins: Vec<String>,
    pub max_body_mb: usize,
    pub tls_cert: String,
    pub tls_key: String,
    /// Allow `image_url` in `/v1/detect` (the server fetches the image).
    pub allow_image_url: bool,
    /// Let `image_url` reach loopback / private / link-local addresses (SSRF guard; keep
    /// false unless the image source is an internal NVR on the same network). For the
    /// operator's keys; a company needs "same local network" in its settings instead.
    pub allow_private_image_url: bool,
    /// Pictures sent to the API that are analysed at the same time; 0 = by CPU cores.
    pub max_parallel: usize,
    /// Pictures that may wait for their turn; more are answered with 503 `busy`.
    pub max_queue: usize,
}

impl Default for ServerSection {
    fn default() -> Self {
        Self {
            host: "0.0.0.0".into(),
            port: 8090,
            public_base_url: String::new(),
            cors_origins: vec!["*".into()],
            max_body_mb: 25,
            tls_cert: String::new(),
            tls_key: String::new(),
            allow_image_url: true,
            allow_private_image_url: false,
            max_parallel: 0,
            max_queue: 64,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct AuthSection {
    pub enabled: bool,
    pub api_keys: Vec<String>,
    pub metrics_public: bool,
    pub media_public: bool,
}

impl Default for AuthSection {
    fn default() -> Self {
        Self { enabled: true, api_keys: Vec::new(), metrics_public: false, media_public: false }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct EngineSection {
    pub device: String,
    pub intra_threads: usize,
    pub sessions_per_model: usize,
}

impl Default for EngineSection {
    fn default() -> Self {
        Self { device: "auto".into(), intra_threads: 0, sessions_per_model: 0 }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ModelsSection {
    /// Plate detector (stage 2 in `vehicle_first` mode).
    pub detector: String,
    /// Stage-1 vehicle detector for `detect.mode = "vehicle_first"` (and the vehicle list in
    /// `full_frame`): the Indian 7-class model (`vehicle_dfine_s.onnx`) or a COCO model.
    /// Empty: vehicles come from `detector` (+ `vehicle_typer`).
    pub vehicle_detector: String,
    /// Optional COCO typer for legacy 2-class (plate/vehicle) detectors.
    pub vehicle_typer: String,
    pub ocr: String,
    pub ocr_charset: String,
    /// Plate verifier ONNX; empty disables (not recommended).
    pub verifier: String,
    /// Optional colour classifier; empty = HSV heuristic.
    pub color: String,
    /// Optional COCO model with a `person` class: removes vehicle boxes that are really a
    /// person (the 7-class vehicle model has no person class). Empty = off.
    pub person_detector: String,
}

impl Default for ModelsSection {
    fn default() -> Self {
        Self {
            detector: "models/plate_dfine_s.onnx".into(),
            vehicle_detector: "models/vehicle_dfine_s.onnx".into(),
            vehicle_typer: String::new(),
            ocr: "models/plate_ocr_lite.onnx".into(),
            ocr_charset: String::new(),
            verifier: "models/plate_verifier.onnx".into(),
            color: String::new(),
            person_detector: String::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct DetectSection {
    pub plate_conf: f32,
    pub vehicle_conf: f32,
    pub iou: f32,
    /// `vehicle_first` (default): find vehicles, then search plates only inside them.
    /// `full_frame`: one pass over the whole frame (close-up gate cameras).
    pub mode: anpr_core::DetectMode,
    /// `vehicle_first`: vehicles searched per frame, largest first.
    pub max_vehicle_crops: usize,
    /// `vehicle_first`: skip vehicles whose shorter side is below this many pixels.
    pub min_vehicle_px: f32,
    /// `vehicle_first`: margin around each vehicle box (fraction per side).
    pub crop_margin: f32,
    /// `vehicle_first`: vehicle crops packed into one plate-detector run (1, 4 or 9).
    pub crops_per_run: usize,
    /// `vehicle_first`: largest enlargement of a small vehicle crop.
    pub max_crop_upscale: f32,
    /// Vehicle boxes larger than this share of the frame are dropped unless their
    /// confidence is at least `big_vehicle_conf` (fog / glare "whole picture" boxes). 1.0 = off.
    pub max_vehicle_area_frac: f32,
    pub big_vehicle_conf: f32,
    /// A vehicle at least this sure is never removed as "only a person" (`person_detector`).
    pub person_keep_conf: f32,
}

// Literal values (the deploy tests read them from this source); a unit test below keeps
// them equal to `anpr_core::AnalyzerConfig::default()`.
impl Default for DetectSection {
    fn default() -> Self {
        Self {
            plate_conf: 0.35,
            vehicle_conf: 0.40,
            iou: 0.60,
            mode: DetectMode::VehicleFirst,
            max_vehicle_crops: 18,
            min_vehicle_px: 40.0,
            crop_margin: 0.08,
            crops_per_run: 9,
            max_crop_upscale: 3.0,
            max_vehicle_area_frac: 0.6,
            big_vehicle_conf: 0.55,
            person_keep_conf: 0.60,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct StreamSection {
    pub fps: f32,
    pub motion: anpr_camera::MotionConfig,
    pub tracker: anpr_track::TrackerConfig,
    pub save_annotated: bool,
    pub save_plate_crop: bool,
    pub save_unconfirmed_evidence: bool,
    pub jpeg_quality: u8,
    pub ffmpeg_path: String,
    /// Live preview: keep the last analysed frame for MJPEG / frame.jpg.
    pub preview: bool,
}

impl Default for StreamSection {
    fn default() -> Self {
        let tracker = anpr_track::TrackerConfig { min_vehicle_area_frac: 0.002, ..Default::default() };
        Self {
            fps: 6.0,
            motion: anpr_camera::MotionConfig::default(),
            tracker,
            save_annotated: true,
            save_plate_crop: true,
            save_unconfirmed_evidence: true,
            jpeg_quality: 85,
            ffmpeg_path: "ffmpeg".into(),
            preview: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct StorageSection {
    pub data_dir: String,
    pub retention_days: u32,
    pub max_evidence_gb: f64,
    /// Hours between automatic database backups into `<data_dir>/backups`; 0 = off.
    pub backup_every_hours: u32,
    /// Automatic backups kept; 0 = all.
    pub backup_keep: u32,
}

impl Default for StorageSection {
    fn default() -> Self {
        Self { data_dir: "data".into(), retention_days: 30, max_evidence_gb: 50.0, backup_every_hours: 24, backup_keep: 7 }
    }
}

/// One camera (config file or API). Stored as JSON in the cameras table.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct CameraSpec {
    pub id: String,
    pub name: String,
    pub url: String,
    pub enabled: bool,
    pub fps: Option<f32>,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub rtsp_transport: String,
    pub hwaccel: Option<String>,
    /// Analysis region, normalised `[x1, y1, x2, y2]`.
    pub roi: Option<[f32; 4]>,
    pub motion: Option<anpr_camera::MotionConfig>,
    /// Overview camera: a plate must sit inside a detected vehicle (default from `[gate]`).
    pub require_vehicle: Option<bool>,
    pub min_motion: Option<f32>,
    pub static_zones: Option<bool>,
    /// Plate search for this camera: `vehicle_first` (overview / road cameras) or
    /// `full_frame` (close-up gate cameras where the vehicle is not fully in view).
    /// Default: `[detect] mode`.
    pub detect_mode: Option<DetectMode>,
    pub loop_file: bool,
    pub realtime: bool,
}

impl Default for CameraSpec {
    fn default() -> Self {
        Self {
            id: String::new(),
            name: String::new(),
            url: String::new(),
            enabled: true,
            fps: None,
            width: None,
            height: None,
            rtsp_transport: "tcp".into(),
            hwaccel: None,
            roi: None,
            motion: None,
            require_vehicle: None,
            min_motion: None,
            static_zones: None,
            detect_mode: None,
            loop_file: false,
            realtime: true,
        }
    }
}

pub fn valid_camera_id(id: &str) -> bool {
    !id.is_empty() && id.len() <= 64 && id.chars().all(|c| c.is_ascii_alphanumeric() || "-_.".contains(c))
}

impl CameraSpec {
    pub fn validate(&self) -> Result<()> {
        if !valid_camera_id(&self.id) {
            bail!("camera id must be 1-64 chars of A-Z a-z 0-9 - _ .");
        }
        if self.url.trim().is_empty() {
            bail!("camera url is required");
        }
        if self.name.chars().count() > 200 || self.url.len() > 2_000 {
            bail!("the name of a camera may have 200 characters and its url 2000");
        }
        if self.rtsp_transport.len() > 32 || self.hwaccel.as_ref().is_some_and(|h| h.len() > 32) {
            bail!("rtsp_transport and hwaccel are single short words");
        }
        if let Some(r) = self.roi {
            if !(r.iter().all(|v| (0.0..=1.0).contains(v)) && r[2] > r[0] && r[3] > r[1]) {
                bail!("roi must be normalised [x1,y1,x2,y2] with x2>x1, y2>y1");
            }
        }
        if let Some(f) = self.fps {
            if !(0.2..=30.0).contains(&f) {
                bail!("fps must be between 0.2 and 30");
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct Config {
    pub server: ServerSection,
    pub auth: AuthSection,
    pub engine: EngineSection,
    pub models: ModelsSection,
    pub detect: DetectSection,
    pub gate: GateConfig,
    pub static_zones: StaticZoneConfig,
    pub stream: StreamSection,
    pub storage: StorageSection,
    pub webhooks: Vec<anpr_store::WebhookEndpoint>,
    pub cameras: Vec<CameraSpec>,
}

fn env(key: &str) -> Option<String> {
    std::env::var(key).ok().filter(|v| !v.trim().is_empty())
}

impl Config {
    /// Load `path` (missing file = defaults when `required` is false), then env overrides.
    pub fn load(path: Option<&Path>) -> Result<Self> {
        let mut cfg: Config = match path {
            Some(p) => {
                let text = std::fs::read_to_string(p).with_context(|| format!("reading {}", p.display()))?;
                toml::from_str(&text).with_context(|| format!("parsing {}", p.display()))?
            }
            None => {
                let p = Path::new("anpr.toml");
                if p.exists() {
                    toml::from_str(&std::fs::read_to_string(p)?).context("parsing anpr.toml")?
                } else {
                    Config::default()
                }
            }
        };
        cfg.apply_env()?;
        Ok(cfg)
    }

    fn apply_env(&mut self) -> Result<()> {
        if let Some(v) = env("ANPR_SERVER_HOST") {
            self.server.host = v;
        }
        if let Some(v) = env("ANPR_SERVER_PORT") {
            self.server.port = v.parse().context("ANPR_SERVER_PORT")?;
        }
        if let Some(v) = env("ANPR_SERVER_PUBLIC_BASE_URL") {
            self.server.public_base_url = v;
        }
        if let Some(v) = env("ANPR_SERVER_TLS_CERT") {
            self.server.tls_cert = v;
        }
        if let Some(v) = env("ANPR_SERVER_TLS_KEY") {
            self.server.tls_key = v;
        }
        if let Some(v) = env("ANPR_SERVER_CORS_ORIGINS") {
            self.server.cors_origins = v.split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect();
        }
        if let Some(v) = env("ANPR_API_KEYS").or_else(|| env("ANPR_AUTH_API_KEYS")) {
            self.auth.api_keys = v.split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect();
        }
        if let Some(v) = env("ANPR_AUTH_ENABLED") {
            self.auth.enabled = matches!(v.to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on");
        }
        if let Some(v) = env("ANPR_ENGINE_DEVICE") {
            self.engine.device = v;
        }
        if let Some(v) = env("ANPR_ENGINE_INTRA_THREADS") {
            self.engine.intra_threads = v.parse().context("ANPR_ENGINE_INTRA_THREADS")?;
        }
        if let Some(v) = env("ANPR_MODELS_DETECTOR") {
            self.models.detector = v;
        }
        if let Some(v) = env("ANPR_MODELS_OCR") {
            self.models.ocr = v;
        }
        if let Some(v) = env("ANPR_MODELS_VERIFIER") {
            self.models.verifier = v;
        }
        if let Some(v) = env("ANPR_STORAGE_DATA_DIR") {
            self.storage.data_dir = v;
        }
        Ok(())
    }

    /// Address of the server for people: the public one, or none when it depends on how
    /// the server was reached.
    pub fn public_base(&self) -> Option<&str> {
        Some(self.server.public_base_url.trim_end_matches('/')).filter(|u| !u.is_empty())
    }

    pub fn data_dir(&self) -> PathBuf {
        PathBuf::from(&self.storage.data_dir)
    }

    pub fn validate(&self) -> Result<()> {
        if self.server.max_body_mb == 0 || self.server.max_body_mb > 512 {
            bail!("server.max_body_mb must be 1..512");
        }
        if self.server.tls_cert.is_empty() != self.server.tls_key.is_empty() {
            bail!("set both server.tls_cert and server.tls_key (or neither)");
        }
        if !self.server.public_base_url.is_empty()
            && !(self.server.public_base_url.starts_with("http://") || self.server.public_base_url.starts_with("https://"))
        {
            bail!("server.public_base_url must start with http:// or https://");
        }
        for c in &self.cameras {
            c.validate().with_context(|| format!("camera '{}'", c.id))?;
        }
        let mut ids: Vec<&str> = self.cameras.iter().map(|c| c.id.as_str()).collect();
        ids.sort_unstable();
        ids.dedup();
        if ids.len() != self.cameras.len() {
            bail!("duplicate camera ids in config");
        }
        for w in &self.webhooks {
            if !(w.url.starts_with("http://") || w.url.starts_with("https://")) {
                bail!("webhook url must be http(s): {}", w.url);
            }
        }
        Ok(())
    }

    /// Model paths are resolved relative to the config file's directory when not absolute.
    pub fn resolve(&self, base: &Path, p: &str) -> Option<PathBuf> {
        if p.trim().is_empty() {
            return None;
        }
        let pb = PathBuf::from(p);
        Some(if pb.is_absolute() { pb } else { base.join(pb) })
    }
}

/// Fully commented example config (`anpr init-config`).
pub const EXAMPLE: &str = include_str!("../anpr.example.toml");

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detect_defaults_match_the_analyzer() {
        let d = DetectSection::default();
        let a = anpr_core::AnalyzerConfig::default();
        assert_eq!(d.mode, a.detect_mode);
        assert_eq!(d.max_vehicle_crops, a.max_vehicle_crops);
        assert_eq!(d.min_vehicle_px, a.min_vehicle_px);
        assert_eq!(d.crop_margin, a.crop_margin);
        assert_eq!(d.crops_per_run, a.crops_per_run);
        assert_eq!(d.max_crop_upscale, a.max_crop_upscale);
        assert_eq!(d.max_vehicle_area_frac, a.max_vehicle_area_frac);
        assert_eq!(d.big_vehicle_conf, a.big_vehicle_conf);
        assert_eq!(d.person_keep_conf, a.person_keep_conf);
        assert_eq!(d.iou, a.nms_iou);
    }

    #[test]
    fn example_config_selects_two_stage_detection() {
        let c: Config = toml::from_str(EXAMPLE).expect("anpr.example.toml parses");
        assert_eq!(c.detect.mode, DetectMode::VehicleFirst);
        assert!(c.models.vehicle_detector.ends_with(".onnx"));
        // per-camera override, and a wrong value is refused
        let cam: CameraSpec = serde_json::from_str(r#"{"id":"g1","url":"rtsp://x/y","detect_mode":"full_frame"}"#).unwrap();
        assert_eq!(cam.detect_mode, Some(DetectMode::FullFrame));
        assert!(serde_json::from_str::<CameraSpec>(r#"{"id":"g1","url":"rtsp://x/y","detect_mode":"plates"}"#).is_err());
    }
}
