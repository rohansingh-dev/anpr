# ANPR Rust workspace — interface contract

This file is the contract between crates. Each crate owner implements ONLY their crate
and keeps these public signatures (adding extra public items is fine; renaming or
removing listed ones is not). Workspace: `anpr-rs/` (Cargo workspace, edition 2024,
Rust 1.100). Dependencies are pre-declared in each crate's `Cargo.toml` via
`workspace = true`; if a crate truly needs another dependency, add it to the root
`[workspace.dependencies]` AND the crate manifest in a single careful edit, and say so.
Every crate must build warning-free with `cargo build -p <crate>` and pass
`cargo test -p <crate>`. No `unwrap()` on I/O or external input; no panics on bad input.

```
crates/
  anpr-plate   pure rules: Indian plate normalise/validate/correct/vote/fuzzy  (no I/O)
  anpr-track   tracker + OCR planning + voting -> one event per vehicle      (no I/O)
  anpr-camera  ffmpeg ingestion, reconnect, motion gate                       (threads, processes)
  anpr-store   SQLite events/watchlist/cameras/outbox, evidence files, retention, webhooks
  anpr-core    ONNX inference: detector, OCR, colour, scene assembly          (owner: lead)
  anpr-server  axum HTTP API + orchestration, binary `anpr`                    (owner: lead)
```

Shared conventions
* Boxes are `[x1, y1, x2, y2]` in ORIGINAL frame pixels as `f32` unless named `*_norm`.
* Timestamps are Unix epoch milliseconds `i64` named `*_ms`; JSON also carries RFC3339 strings.
* Pixel buffers are tightly packed **RGB24** (`width * height * 3` bytes, row-major).
* Plate text is always normalised (uppercase A-Z0-9, no separators).
* Vehicle classes (unified detector): `car, motorcycle, auto_rickshaw, tempo, truck, bus,
  bicycle, tractor` (+ `unknown` when only a plate was seen). Class 0 of the detector is `plate`.
* Colours: `white, silver, grey, black, red, blue, green, yellow, orange, brown, maroon,
  purple, pink, cyan, gold, unknown`.

---------------------------------------------------------------------------------
## anpr-plate (pure functions, port of `anpr/postprocess.py` — behaviour must match)

```rust
pub const STATES: &[&str];                       // 40 codes incl. "BH" exactly as Python STATES
pub fn normalise(raw: &str) -> String;           // keep ASCII alnum, uppercase. NO char rewriting
pub fn is_valid(text: &str) -> bool;             // == is_valid_indian_plate (incl. legacy fallback)
pub fn format_correct(text: &str) -> (String, bool); // == format_correct: fix digit slots only

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)] #[serde(rename_all = "snake_case")]
pub enum PlateFormat { Standard, Bharat, TradeCert, Temporary, TemporaryKl, BharatTrade,
                       Military, Diplomatic, Legacy, Unknown }
pub fn classify(text: &str) -> PlateFormat;      // which rule made it valid; Unknown if invalid

#[derive(Debug, Clone, Serialize)]
pub struct PlateInfo { pub text: String, pub valid: bool, pub format: PlateFormat,
    pub state_code: Option<String>, pub state_name: Option<&'static str>,
    pub rto_code: Option<String> }               // e.g. "KA05" for KA05MN1234
pub fn parse(text: &str) -> PlateInfo;           // normalise + format_correct + classify
pub fn state_name(code: &str) -> Option<&'static str>; // "KA" -> "Karnataka", "BH" -> "Bharat series"

pub fn majority_vote(reads: &[&str], min_agree: usize, use_regex: bool) -> Option<(String, usize)>;

#[derive(Debug, Clone)] pub struct WeightedRead { pub text: String, pub conf: f32, pub quality: f32 }
#[derive(Debug, Clone, Serialize)]
pub struct VoteResult { pub text: String, pub score: f32,   // 0..1 consensus confidence
    pub support: usize, pub total: usize, pub valid: bool }
/// Confidence-weighted vote. Reads are normalised + format_corrected first; format-valid
/// reads are strongly preferred; same-length reads also get a per-character weighted
/// consensus (fixes one bad char across reads). Empty/whitespace reads ignored.
pub fn weighted_vote(reads: &[WeightedRead]) -> Option<VoteResult>;

/// OCR-aware edit distance: substitutions between confusable glyphs cost 0.3
/// (0/O/D/Q, 1/I/L/T, 2/Z, 5/S, 6/G, 8/B, 4/A, 7/T), others 1.0, indels 1.0.
pub fn ocr_distance(a: &str, b: &str) -> f32;
pub fn fuzzy_match(candidate: &str, target: &str, max_dist: f32) -> bool;
```
Parity: generate `tests/vectors.json` with a Python script `tests/gen_vectors.py` that imports
the ORIGINAL `anpr/postprocess.py` (repo root `../../..` from the crate) and records
`normalise / is_valid / format_correct / majority_vote` outputs for every label in
`dataset 2/labels.txt` (or whatever OCR label files exist) plus mutated variants
(confusable swaps, lowercase, separators, truncations, random junk). A Rust test asserts
100% parity. Commit the generated JSON (cap ~20k cases, keep the file < 3 MB).

---------------------------------------------------------------------------------
## anpr-track (pure state machine; one `Tracker` per camera)

```rust
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Default)]
pub struct BBox { pub x1: f32, pub y1: f32, pub x2: f32, pub y2: f32 }   // + helpers: w,h,area,iou,center,contains_point

#[derive(Debug, Clone)] pub struct VehicleDet { pub bbox: BBox, pub conf: f32,
    pub class_name: String, pub class_conf: f32, pub color: Option<(String, f32)> }
#[derive(Debug, Clone)] pub struct PlateDet { pub bbox: BBox, pub conf: f32,
    pub quality: f32,                 // 0..1 from core (sharpness x size); higher = better OCR odds
    pub vehicle: Option<usize> }      // index into this frame's vehicles (containment link by core)
#[derive(Debug, Clone)] pub struct PlateRead { pub text: String, pub conf: f32, pub valid: bool }

#[derive(Debug, Clone, Serialize, Deserialize)] #[serde(default)]
pub struct TrackerConfig {
    pub iou_match: f32,            // 0.25
    pub low_conf: f32,             // 0.15 second-stage (ByteTrack) association threshold
    pub max_missed_ms: i64,        // 1500: track ends after this long unseen
    pub min_hits: u32,             // 2: frames before a track may emit
    pub max_ocr_per_track: u32,    // 4
    pub min_plate_quality: f32,    // 0.15: below this never OCR
    pub confident_score: f32,      // 0.85: early-emit when vote score >= this AND support >= 2 (or 1 read conf>=0.97 valid)
    pub dedupe_window_ms: i64,     // 30000: same plate text on this camera within window -> suppressed
    pub max_track_age_ms: i64,     // 120000: force-close very long tracks (parked vehicle)
    pub emit_without_plate: bool,  // true: vehicles that never got a plate read still emit (plate None)
    pub min_vehicle_area_frac: f32 // 0.0: ignore tiny vehicles for no-plate events (fraction of frame area)
}
pub struct FrameAssoc {
    pub vehicle_tracks: Vec<u64>,  // track id per input vehicle det (same order)
    pub plate_tracks: Vec<u64>,    // track id per input plate det
    pub evidence_improved: Vec<u64>, // tracks whose best evidence frame is now THIS frame
}
#[derive(Debug, Clone, Copy, Serialize, PartialEq, Eq)] #[serde(rename_all = "snake_case")]
pub enum Direction { Approaching, Receding, LeftToRight, RightToLeft, Stationary, Unknown }
#[derive(Debug, Clone, Copy, Serialize, PartialEq, Eq)] #[serde(rename_all = "snake_case")]
pub enum EmitReason { Confident, TrackEnded, MaxAge, Flush }
#[derive(Debug, Clone, Serialize)]
pub struct VehicleEvent {
    pub track_id: u64, pub first_seen_ms: i64, pub last_seen_ms: i64,
    pub plate: Option<anpr_plate::VoteResult>, pub plate_reads: Vec<(String, f32)>,
    pub vehicle_class: String, pub vehicle_class_conf: f32,   // conf-weighted majority over frames; "unknown" if none
    pub color: Option<(String, f32)>,
    pub best_ts_ms: i64,                                      // timestamp of the evidence frame
    pub vehicle_bbox: Option<BBox>, pub plate_bbox: Option<BBox>, // boxes in the evidence frame
    pub direction: Direction, pub reason: EmitReason,
}
impl Tracker {
    pub fn new(cfg: TrackerConfig) -> Self;
    pub fn update(&mut self, ts_ms: i64, frame_w: u32, frame_h: u32,
                  vehicles: &[VehicleDet], plates: &[PlateDet]) -> FrameAssoc;
    /// Indexes into `plates` worth OCR-ing now: track not yet confident, under budget,
    /// quality >= min and better than that track's previous best OCR'd quality (or first).
    pub fn plan_ocr(&self, assoc: &FrameAssoc, plates: &[PlateDet]) -> Vec<usize>;
    /// Feed reads for planned plates. Returns track ids whose evidence improved (best read).
    pub fn add_reads(&mut self, ts_ms: i64, assoc: &FrameAssoc, reads: &[(usize, PlateRead)]) -> Vec<u64>;
    /// Events ready now (confident early emits + ended tracks). Exactly one event per track.
    pub fn take_events(&mut self, ts_ms: i64) -> Vec<VehicleEvent>;
    pub fn flush(&mut self, ts_ms: i64) -> Vec<VehicleEvent>;
    pub fn active_tracks(&self) -> usize;
}
```
Design notes: tracks are VEHICLE-centric; a plate linked to a vehicle det joins that vehicle's
track; unlinked plates form plate-only tracks (gate cameras with close-up plates) which merge
into a vehicle track when a later frame links them. Association: constant-velocity
prediction (frames can be 100-1000 ms apart because of motion gating), IoU + centre-distance
cost, greedy or Hungarian, ByteTrack-style second pass with low-confidence dets. A vehicle
that stops (gate barrier) must not re-emit: dedupe by plate text within the window. Evidence
frame = frame of the best plate read (quality*conf), else largest vehicle box. Unit tests
must cover: single vehicle crossing, two vehicles crossing paths, gaps of 1 s, plate-only
track, early confident emit then no duplicate at end, dedupe of a stopped vehicle,
no-plate vehicle event, vote fixes one wrong character.

---------------------------------------------------------------------------------
## anpr-camera (std threads + child processes; no tokio)

```rust
#[derive(Debug, Clone, Serialize, Deserialize)] #[serde(default)]
pub struct CameraConfig {
    pub id: String, pub url: String,     // rtsp://, rtsps://, http(s):// (MJPEG/HLS), file path,
                                         // "dshow://<name>" (Windows webcam), "v4l2:///dev/video0", "0"
    pub fps: f32,                        // analysis frames per second delivered to the sink (6.0)
    pub width: Option<u32>, pub height: Option<u32>, // rescale in ffmpeg; None = native (probed)
    pub rtsp_transport: String,          // "tcp" | "udp" | "auto"
    pub hwaccel: Option<String>,         // e.g. "auto", "cuda", "qsv", "d3d11va", "v4l2m2m"
    pub ffmpeg_path: String,             // "ffmpeg" (also derives ffprobe from same dir)
    pub realtime: bool,                  // files: read at native speed (-re)
    pub loop_file: bool,                 // files: loop forever (-stream_loop -1)
    pub read_timeout_ms: u64,            // 10000: watchdog kills ffmpeg when no frame arrives
    pub reconnect_initial_ms: u64,       // 1000
    pub reconnect_max_ms: u64,           // 30000 (exponential backoff + jitter)
    pub extra_input_args: Vec<String>,
}
#[derive(Debug, Clone)] pub struct VideoFrame { pub camera_id: std::sync::Arc<str>, pub seq: u64,
    pub ts_ms: i64, pub width: u32, pub height: u32, pub data: std::sync::Arc<Vec<u8>> } // RGB24
#[derive(Debug, Clone, Serialize)] #[serde(tag = "state", rename_all = "snake_case")]
pub enum CameraState { Connecting, Streaming, Backoff { retry_in_ms: u64 }, Stopped, Failed { error: String } }
#[derive(Debug, Clone, Serialize)]
pub struct CameraStatus { pub state: CameraState, pub fps_in: f32, pub frames_total: u64,
    pub frames_dropped: u64, pub reconnects: u64, pub last_frame_ms: Option<i64>,
    pub last_error: Option<String>, pub width: u32, pub height: u32 }
pub struct CameraHandle { /* private */ }
impl CameraHandle {
    /// Spawns supervisor + reader threads; `sink` runs on the reader thread and must be fast
    /// (it should only push into a bounded queue). Never panics on bad URLs: state goes to Backoff/Failed.
    pub fn start(cfg: CameraConfig, sink: impl Fn(VideoFrame) + Send + Sync + 'static) -> anyhow::Result<Self>;
    pub fn status(&self) -> CameraStatus;
    pub fn latest_frame(&self) -> Option<VideoFrame>;
    pub fn config(&self) -> &CameraConfig;
    pub fn stop(self);                   // kill ffmpeg, join threads (<= 3 s)
}
pub fn grab_frame(cfg: &CameraConfig, timeout_ms: u64) -> anyhow::Result<VideoFrame>; // one-shot snapshot
pub fn probe_size(cfg: &CameraConfig, timeout_ms: u64) -> anyhow::Result<(u32, u32)>; // ffprobe
pub fn mask_url(url: &str) -> String;    // rtsp://user:***@host/... (never log/return passwords)

#[derive(Debug, Clone, Serialize, Deserialize)] #[serde(default)]
pub struct MotionConfig { pub enabled: bool, pub threshold: f32,   // fraction of changed cells (0.004)
    pub pixel_delta: u8, pub keepalive_ms: i64, pub downscale_width: u32 } // 18, 2000, 160
pub struct MotionGate { /* private */ }
impl MotionGate {
    pub fn new(cfg: MotionConfig) -> Self;
    /// `roi` normalised [x1,y1,x2,y2]. Returns (analyse_this_frame, motion_score). Also true on
    /// first frame, after keepalive_ms without analysis, and when `enabled == false`.
    pub fn check(&mut self, frame: &VideoFrame, roi: Option<[f32; 4]>) -> (bool, f32);
}
```
ffmpeg recipe: `-hide_banner -loglevel error -nostdin [-rtsp_transport tcp]
[-hwaccel X] -fflags nobuffer -flags low_delay [-re] [-stream_loop -1] -i URL -an -sn
-vf fps=F[,scale=W:H] -pix_fmt rgb24 -f rawvideo pipe:1`. Frame size is known from cfg or
`probe_size`. Read exactly w*h*3 bytes per frame. Capture stderr lines into `last_error`.
Tests: unit tests for URL masking, arg building, backoff; an integration test generating a
short clip with `ffmpeg -f lavfi -i testsrc=size=320x240:rate=10 -t 2` that asserts frames
arrive at ~fps and that the gate reports motion on `testsrc` but not on a static colour source.

---------------------------------------------------------------------------------
## anpr-store (rusqlite bundled, WAL; blocking API — server calls it via spawn_blocking)

```rust
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct EventRecord {
    pub id: String,                 // "evt_<uuid-simple>"
    pub seq: i64,                   // assigned on insert (monotonic)
    pub camera_id: String, pub source: String,          // "live" | "api"
    pub ts_ms: i64, pub ts: String,                     // RFC3339 UTC
    pub plate_text: Option<String>, pub plate_raw: Option<String>,
    pub plate_conf: Option<f32>, pub plate_valid: bool,
    pub plate_format: Option<String>, pub state_code: Option<String>,
    pub vehicle_type: String, pub vehicle_type_conf: Option<f32>,
    pub vehicle_color: Option<String>, pub vehicle_color_conf: Option<f32>,
    pub direction: Option<String>, pub votes: u32, pub reads: u32,
    pub vehicle_bbox: Option<[f32; 4]>, pub plate_bbox: Option<[f32; 4]>,
    pub image_w: u32, pub image_h: u32,
    pub full_image: Option<String>, pub annotated_image: Option<String>,   // paths RELATIVE to evidence root
    pub plate_image: Option<String>, pub vehicle_image: Option<String>,
    pub watchlist_hits: Vec<WatchHit>,
    pub extra: serde_json::Value,
}
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct EventQuery { pub camera_id: Option<String>,
    pub plate: Option<String>,      // exact; "KA05*" prefix; with fuzzy=true OCR-aware match
    pub fuzzy: bool, pub from_ms: Option<i64>, pub to_ms: Option<i64>,
    pub vehicle_type: Option<String>, pub color: Option<String>, pub valid_only: bool,
    pub before_seq: Option<i64>, pub limit: u32 }              // limit default 50, max 500
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WatchEntry { pub id: i64, pub plate: String, pub list: String,   // "blacklist" | "whitelist" | custom
    pub label: Option<String>, pub notes: Option<String>, pub fuzzy: bool,
    pub created_ms: i64, pub expires_ms: Option<i64> }
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct WatchHit { pub entry_id: i64, pub list: String, pub plate: String,
    pub label: Option<String>, pub distance: f32 }
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StoredCamera { pub id: String, pub name: String, pub config: serde_json::Value,
    pub enabled: bool, pub created_ms: i64, pub updated_ms: i64 }
#[derive(Debug, Clone, Serialize, Deserialize)] #[serde(default)]
pub struct StoreConfig { pub db_path: std::path::PathBuf, pub evidence_dir: std::path::PathBuf,
    pub retention_days: u32,        // 30 (events + files)
    pub max_evidence_gb: f64 }      // 50 (oldest files purged first)
pub struct Store { /* private */ }
impl Store {
    pub fn open(cfg: StoreConfig) -> anyhow::Result<Self>;          // creates dirs + schema + migrations
    pub fn insert_event(&self, ev: &mut EventRecord) -> anyhow::Result<()>; // sets id(if empty), seq, ts; runs watchlist check -> ev.watchlist_hits
    pub fn get_event(&self, id: &str) -> anyhow::Result<Option<EventRecord>>;
    pub fn query_events(&self, q: &EventQuery) -> anyhow::Result<Vec<EventRecord>>;
    pub fn stats(&self, from_ms: i64, to_ms: i64) -> anyhow::Result<serde_json::Value>; // totals, by_type, by_camera, by_hour, read_rate
    pub fn watch_add(&self, e: WatchEntry) -> anyhow::Result<WatchEntry>;  // plate normalised; id assigned
    pub fn watch_remove(&self, id: i64) -> anyhow::Result<bool>;
    pub fn watch_list(&self) -> anyhow::Result<Vec<WatchEntry>>;
    pub fn watch_check(&self, plate: &str) -> anyhow::Result<Vec<WatchHit>>; // exact + fuzzy (ocr_distance<=1.0), skips expired
    pub fn camera_upsert(&self, c: &StoredCamera) -> anyhow::Result<()>;
    pub fn camera_delete(&self, id: &str) -> anyhow::Result<bool>;
    pub fn camera_list(&self) -> anyhow::Result<Vec<StoredCamera>>;
    /// Writes `<evidence_dir>/<camera>/<YYYYMMDD>/<HHMMSSmmm>_<id>_<kind>.jpg`, returns the relative path.
    pub fn save_evidence(&self, camera_id: &str, ts_ms: i64, event_id: &str, kind: &str, jpeg: &[u8]) -> anyhow::Result<String>;
    pub fn evidence_path(&self, rel: &str) -> Option<std::path::PathBuf>; // resolves + rejects traversal
    pub fn run_retention(&self) -> anyhow::Result<serde_json::Value>;   // deletes old rows/files + size cap
}
#[derive(Debug, Clone, Serialize, Deserialize)] #[serde(default)]
pub struct WebhookEndpoint { pub url: String, pub secret: String,
    pub events: Vec<String>,       // ["plate", "alert", "camera"] ; empty = all
    pub cameras: Vec<String>,      // empty = all
    pub timeout_ms: u64, pub max_attempts: u32 }   // 5000, 10
pub struct WebhookDispatcher { /* private */ }
impl WebhookDispatcher {
    pub fn new(store: std::sync::Arc<Store>, endpoints: Vec<WebhookEndpoint>) -> std::sync::Arc<Self>;
    /// Persist to the outbox table (survives restarts) for every matching endpoint.
    pub fn enqueue(&self, event_kind: &str, camera_id: &str, payload: &serde_json::Value);
    /// Async delivery loop (tokio): POST JSON with headers X-ANPR-Event, X-ANPR-Delivery (id),
    /// X-ANPR-Timestamp (ms), X-ANPR-Signature: sha256=hex(HMAC_SHA256(secret, "<ts>.<body>")).
    /// 2xx = done; else exponential backoff 2^n s (cap 1 h) until max_attempts -> "dead".
    pub async fn run(self: std::sync::Arc<Self>, shutdown: tokio::sync::watch::Receiver<bool>);
    pub fn stats(&self) -> serde_json::Value;          // pending/dead/delivered counts
}
```
Note: `reqwest` uses rustls WITHOUT a built-in crypto provider (`rustls-no-provider`); the
server installs `rustls::crypto::ring::default_provider()` at startup. In tests, install it
yourself (add `rustls` with `ring` feature as a dev-dependency) or use a local HTTP test
server over plain http. Tests: schema creation, insert/query filters (prefix, fuzzy, time,
pagination), watchlist exact+fuzzy+expiry, evidence path traversal rejection, retention by
age and by size, webhook signature format and retry/backoff with a local tokio TCP test server.

---------------------------------------------------------------------------------
## HTTP API v1 (anpr-server) — used by the dashboard, integrators and docs

Auth: every route except `GET /`, `/static/*`, `GET /v1/health`, `GET /v1/ready` needs
`X-API-Key: <key>` or `Authorization: Bearer <key>`; `?api_key=` is accepted for GET
media / MJPEG / SSE (browsers cannot set headers there). `/metrics` is public only when
configured. Errors: `{"ok": false, "error": {"code": "bad_request", "message": "..."}}` with
proper status (400/401/404/409/413/422/500/503).

| Method | Path | Purpose |
|---|---|---|
| GET | `/v1/health` | `{status:"ok", version, uptime_s, device, models:{detector, ocr, color}, cameras:{total, streaming}}` |
| GET | `/v1/ready` | 200 when models are loaded, else 503 |
| GET | `/v1` | service info, `base_url`, endpoint list |
| POST | `/v1/detect` (alias `/v1/detect/scene`) | multipart field `image` (+ optional text fields below) OR JSON `{image_base64?, image_url?, camera_id?, ocr?:true, plate_conf?, vehicle_conf?, roi?:[x1,y1,x2,y2] (0..1), save?:false, annotate?:false}` → `{ok, scene, image?:{full_url, annotated_url}, timing_ms:{decode,detect,ocr,total}}` |
| GET | `/v1/cameras` | `{cameras:[{id,name,url_masked,enabled,fps,roi,status}]}` |
| POST | `/v1/cameras` | create `{id,name,url,enabled?:true,fps?:6,roi?,motion?,width?,height?}` → 201 |
| GET/PATCH/DELETE | `/v1/cameras/{id}` | read / update (restarts worker) / delete |
| POST | `/v1/cameras/{id}/start`, `/stop` | control live worker |
| POST | `/v1/cameras/{id}/snapshot` | detect on freshest frame (live worker or one-shot grab), saves evidence → like `/v1/detect` |
| GET | `/v1/cameras/{id}/frame.jpg?annotate=1` | latest frame JPEG |
| GET | `/v1/cameras/{id}/mjpeg?fps=5` | live MJPEG preview with boxes |
| GET | `/v1/events?camera_id&plate&fuzzy&from&to&vehicle_type&color&valid_only&before&limit` | `{events:[EventRecord+urls], next_before}` (from/to: ms or RFC3339) |
| GET | `/v1/events/{id}` | one event |
| GET | `/v1/events/stream?camera_id=` | SSE: `event: plate` / `event: alert` (watchlist hit) / `event: camera` (state change); data = JSON; `: ping` every 15 s |
| GET | `/v1/stats?from&to` | aggregates |
| GET/POST | `/v1/watchlist` | list / add `{plate, list:"blacklist", label?, notes?, fuzzy?:true, expires_at?}` |
| DELETE | `/v1/watchlist/{id}` | remove |
| GET | `/v1/webhooks` | endpoints (secrets masked) + delivery stats |
| POST | `/v1/webhooks/test` | enqueue a test delivery |
| GET | `/media/{rel_path}` | evidence JPEGs |
| GET | `/metrics` | Prometheus text |
| GET | `/` | dashboard (embedded single page) |

Event JSON (SSE `plate`, webhooks, `/v1/events`) = `EventRecord` plus
`full_image_url`, `annotated_image_url`, `plate_image_url`, `vehicle_image_url`
(absolute when `server.public_base_url` is set, else root-relative `/media/...`).

Scene JSON (`/v1/detect`) keeps schema v1 of the Python service: `schema_version`,
`timestamp`, `image{width,height}`, `counts{vehicles,plates,plates_read}`,
`vehicles[{vehicle_index, vehicle_id, vehicle_type, vehicle_type_source, vehicle_type_conf,
vehicle_conf, vehicle_color{name,hex,share}, vehicle_color_name, vehicle_bbox{x1..y2,width,
height,cx,cy,*_norm,*_pct} | null, plate | null, plates[]}]`, `plates[{plate_conf, plate_bbox,
plate_text, plate_text_raw, ocr_conf, valid_format, read_status, vehicle_index, plate_format,
state_code, state_name}]`, `notes[]`. `vehicle_type_source` is `"detector"` for the unified model.

---------------------------------------------------------------------------------
## Config file `anpr.toml` (server; every key optional; env overrides `ANPR_<SECTION>_<KEY>`)

```toml
[server]
host = "0.0.0.0"          # bind address; 127.0.0.1 for local only
port = 8090
public_base_url = ""      # e.g. "https://anpr.example.com" when behind a reverse proxy / domain
cors_origins = ["*"]
max_body_mb = 25
tls_cert = ""             # optional built-in HTTPS (PEM); usually terminate TLS in Caddy/nginx
tls_key = ""

[auth]
enabled = true
api_keys = []             # or ANPR_API_KEYS="k1,k2"; if empty a key is generated into data/api_key.txt
metrics_public = false
media_public = false

[engine]
device = "auto"           # auto | cpu | directml | cuda | openvino | xnnpack | coreml
intra_threads = 0
sessions_per_model = 0

[models]
detector = "models/anpr_det.onnx"            # unified plate + vehicle-type YOLO
vehicle_typer = ""                            # optional COCO typer for 2-class (plate/vehicle) detectors
ocr = "models/anpr_ocr_nrtr.onnx"
ocr_charset = "models/anpr_ocr_nrtr_charset.txt"
color = ""                                    # optional colour classifier ONNX; empty = HSV heuristic

[detect]
plate_conf = 0.35
vehicle_conf = 0.40
iou = 0.45
min_plate_w = 24
min_plate_h = 8

[stream]
fps = 6.0
motion = { enabled = true, threshold = 0.004, pixel_delta = 18, keepalive_ms = 2000, downscale_width = 160 }
tracker = { }             # anpr_track::TrackerConfig overrides
save_annotated = true
save_plate_crop = true
jpeg_quality = 85
inference_workers = 0     # 0 = auto (1 on CPU-only small boxes)

[storage]
data_dir = "data"
retention_days = 30
max_evidence_gb = 50

[[webhooks]]
url = "https://example.com/anpr"
secret = "change-me"
events = ["plate", "alert"]

[[cameras]]
id = "gate1"
name = "Main gate"
url = "rtsp://user:pass@192.168.1.20:554/Streaming/Channels/101"
fps = 6
roi = [0.0, 0.25, 1.0, 1.0]
```

CLI (`anpr`): `anpr serve [-c anpr.toml]`, `anpr detect <image>... [--json] [--annotate out.jpg]`,
`anpr bench --image <img> [--runs 50]`, `anpr check` (validate config + models + ffmpeg),
`anpr gen-key`, `anpr --version`.

---------------------------------------------------------------------------------
## Companies, live API and admin area (2026-12-23)

The operator provides the recognition as an API to VMS companies. A company gets **one base URL and
its own API key**, sends JSON (pictures) and gets JSON (plates, vehicles). The operator manages
companies, connections and the database in the dashboard.

### Who may do what
* **Admin** = keys from the config file or `data/api_key.txt`. Sees and changes everything.
* **Company** = keys made in the dashboard. Only these paths: `/v1`, `/v1/me`, `/v1/detect`,
  `/v1/live*`, `/v1/cameras*`, `/v1/events*`, `/v1/stats`, `/v1/watchlist*`, `/v1/webhooks*`, `/media/*`;
  everything else answers 403 `forbidden`. `/v1/admin/*` and `/metrics` are admin only.
* **Ownership:** a company owns everything whose camera id starts with `<company id>.` (cameras, live
  cameras, events, pictures, statistics, live messages). A company sends `gate-1` or `acme.gate-1`,
  answers always contain `acme.gate-1`. What belongs to others answers like something that does not
  exist (404). Watch lists are per owner; the admin's list applies to cameras without a company only.
* Company id: `^[a-z0-9][a-z0-9-]{0,22}$`, reserved: `admin`, `api`, `upload`, `test`. It cannot be
  created while cameras or events with that prefix exist (upper/lower case ignored).
* The limits hold at every moment, also for calls that wait or run at the same time: pictures per day are reserved
  before the analysis and given back when it fails; a key or company that is switched off gets no result any more.
* Pictures wait in one line per company, served in turn, at most 10 s; when the queue is full, the newest picture of
  the longest line is refused. One company has at most half of `max_parallel + max_queue` pictures in the server.
* Refused keys: 401 `unauthorized` (unknown), 403 `company_disabled`, 403 `company_expired`.
* Limits: 429 `rate_limited` (calls per minute), 429 `daily_limit` (pictures per day, resets at local
  midnight), 429 `camera_limit`; 503 `busy` when the server has more work than it can queue. 429 and 503
  carry `Retry-After` (seconds).
* Every error is JSON: `{"ok": false, "error": {"code", "message"}}`, also for unknown paths, wrong
  methods (405 `method_not_allowed`) and unreadable JSON. 408 `timeout`: a picture took longer than 60 s to arrive.
  400 = cannot be read, 422 = a value that is not allowed. Pictures: each side 16 to 8192 pixels, at most 40 million in all.
* `GET /v1/health` without an admin key shows only `status`, `version` and `uptime_s`; what the server runs on, its
  models and its cameras are for the operator.

### For companies

**Result** (one vehicle in one picture; the same object in `/v1/detect` and `/v1/live`):
```json
{ "plate": "KA05MN1234", "status": "read", "confidence": 0.97, "state": "KA", "state_name": "Karnataka",
  "plate_box": [812, 640, 1010, 702],
  "vehicle": "car", "vehicle_confidence": 0.93, "color": "white", "vehicle_box": [601, 300, 1204, 760],
  "track_id": 7 }
```
* Boxes are `[x1, y1, x2, y2]` in pixels of the sent picture, `null` when there is none.
* `status` in `/v1/detect`: `read` (use it), `uncertain` (`plate` is a guess), `unreadable`, `none` (no plate seen);
  `ocr_disabled` only when the caller sends `"ocr": false`.
* `status` in `/v1/live`: `confirmed` (several pictures agree, use it), `reading`, `none`.
* `plate`, `confidence`, `state`, `state_name`, `color` are `null` when unknown. `track_id` only in `/v1/live`:
  the same number is the same vehicle in the next pictures.

`GET /v1/me` → `{"ok": true, "role": "admin"|"company", "company": {"id", "name"}|null, "key": {"id", "name"}|null,
"base_url": "http://host:8090", "docs_url": "http://host:8090/docs", "limits": {"requests_per_minute", "images_per_day",
"max_cameras", "expires_ms"}|null, "today": {"requests", "images", "plates", "errors"}|null}`

`POST /v1/detect` (one picture; JSON, multipart or raw image as before) additionally answers `"results": [Result]`
as the second member. New option `"detail": false` leaves out the long `scene` object.

`POST /v1/live` (the pictures of a video, one after another; no registration needed):
```json
{ "camera_id": "gate-1", "image_base64": "<jpeg or png>", "ts_ms": 1797018800220 }
```
`ts_ms` (when the picture was taken, Unix ms) is optional; further options: `detect_mode`, `roi`, `save` (default
true: finished vehicles are stored as events with pictures). Also as multipart (field `image` + fields) or as a raw
`image/*` body with the options in the query string. Send 4 to 10 pictures per second, each after the answer to the
one before. Answer:
```json
{ "ok": true, "camera_id": "acme.gate-1", "frame": 57, "analysed": true,
  "image": {"width": 1920, "height": 1080},
  "results": [Result], "events": [Event],
  "timing_ms": {"decode": 6.1, "detect": 35.0, "ocr": 8.2, "total": 51.0} }
```
* `events`: vehicles that are finished since the last answer, **each vehicle once**, with its final plate; the same
  object as in `GET /v1/events`. This is what a VMS stores.
* `analysed: false`: nothing moved, `results` repeats the last analysis (`"skipped": "no_motion"`), or the picture
  is older than the one before (`"skipped": "out_of_order"`).
* `warning`: only when `ts_ms` cannot be right (before 2000 or more than 10 minutes ahead); the time of arrival is used.
  A picture more than 10 s older than the one before starts the camera anew.
* Only analysed pictures count against `images_per_day`.
* A live camera starts with its first picture and ends after 60 s without one; what it still knew becomes events, and
  these come with the first answer when it starts again within 24 h (at most 100 events, 200 cameras of a company).
  A picture that cannot be decoded neither starts a camera nor takes a place. Track numbers go on after a restart of the camera.
* Pictures with the same `ts_ms` as the one before are analysed (clocks that only know seconds).

`GET /v1/live` → `{"ok": true, "cameras": [LiveCamera]}`; `GET /v1/live/{camera_id}` → `{"ok": true, "camera": LiveCamera}`;
`GET /v1/live/{camera_id}/frame.jpg` → the last picture with boxes; `DELETE /v1/live/{camera_id}` ends it at once →
`{"ok": true, "events": [Event]}`.
LiveCamera = `{"camera_id", "company": "acme"|null, "frames", "analysed", "events", "fps", "width", "height", "first_ms",
"last_ms", "avg_ms", "vehicles_now", "plate_width_px": 88|null, "advice": "..."|null}`; `advice` is one plain sentence
when plates are too small to read well.

`GET /v1/events?after=<seq>`: events after a number, oldest first → `{"ok": true, "events": [...], "next_after": 1234}`
(ask again with `next_after`; a number higher than any given out counts as 0). Without `after` as before. Admin only: `company=<id>` filter here and in `/v1/stats`.

`GET /v1/webhooks` → `{"ok": true, "endpoints": [Hook], "deliveries": {...admin only}}`
Hook = `{"id": "wh_..."|"", "source": "api"|"config", "company": "acme"|null, "url", "events", "cameras", "signed": true,
"timeout_ms", "max_attempts", "delivered", "failed_attempts", "dead", "consecutive_failures", "last_success_ms", "last_failure_ms",
"last_error"}`. A permission that is taken back (`allow_lan`) holds for deliveries at once. While a company is switched off or
its time has run out, nothing is sent; what is due waits until it is open again.
`POST /v1/webhooks {url, secret?, events?, cameras?}` → 201 (200 when the same `url` is updated)
`{"ok": true, "endpoint": Hook, "secret": "..."}` (made when none is given; shown only here). `DELETE /v1/webhooks/{id}`,
`POST /v1/webhooks/{id}/test`; `POST /v1/webhooks/test` sends a test to all of the caller's.

`GET /docs` (public): the API guide for developers as a web page. `GET /v1/openapi.json` (public): OpenAPI 3.1.

What a company may use as camera `url`: `rtsp`, `http`, `https`, over TCP; no files, devices or
listening addresses, never loopback or link-local, private networks only with `allow_lan`. ffmpeg reaches such a camera of a
company, whoever entered it, only through a forwarder inside the server that checks each address when it connects; redirects
to other addresses are refused. For `https` the forwarder makes the encrypted connection itself, with any certificate, and
ffmpeg sees `http://host:<port + 100000>`, also in redirects and playlists: it has no way to connect past the forwarder.
Pictures larger than 3840 x 2160 are scaled down, those with more than about twice as many pixels are refused. At most 100 registered cameras per company. Their pictures count for `images_per_day`;
when they are used up, `"paused": "daily_limit"` in the camera. Camera JSON also has `"company"`; `frame_url` and
`mjpeg_url` begin with `/`, or are complete when `public_base_url` is set. 503 `no_frame`: no picture yet, or not reachable.

### For the admin (`/v1/admin/*`)

Company = `{"id", "name", "contact", "enabled", "state": "active"|"disabled"|"expired", "requests_per_minute",
"images_per_day", "max_cameras", "allow_lan", "expires_ms", "created_ms", "last_used_ms", "keys": [Key], "cameras": 2,
"live_cameras": 1, "today": Usage, "month": Usage}`; Key = `{"id", "name", "hint", "created_ms", "last_used_ms"}`;
Usage = `{"requests", "images", "plates", "errors", "busy_ms"}`. `0` = no limit.

| Method, path | Body → answer |
|---|---|
| `GET /companies` | → `{"ok", "companies": [Company]}` |
| `POST /companies` | `{name, id?, contact?, requests_per_minute?, images_per_day?, max_cameras?, allow_lan?, expires_ms?}` → 201 `{"ok", "company", "key": Key, "api_key": "anpr_...", "base_url", "docs_url"}`; 409 `conflict` |
| `GET /companies/{id}` | → `{"ok", "company", "usage": [{"day": "2026-12-23", ...Usage}], "base_url", "docs_url"}` (31 days, oldest first, no gaps) |
| `PATCH /companies/{id}` | any of the fields of POST except `id`, plus `enabled` → `{"ok", "company"}` |
| `DELETE /companies/{id}?data=keep\|delete` | → `{"ok", "events_deleted", "files_deleted"}` (default keep); with `delete` also for a company removed earlier: deletes what it left (409 while cameras with its prefix are registered). 409 also when pictures cannot be deleted now, for example because another program has them open: the company then stays, switched off; try again |
| `POST /companies/{id}/keys` | `{name?}` → 201 `{"ok", "key": Key, "api_key", "base_url", "docs_url"}` |
| `DELETE /companies/{id}/keys/{key_id}` | → `{"ok"}`; the key stops working at once |
| `GET /connections` | → `{"ok", "now_ms", "clients": [Client], "live": [LiveCamera], "webhooks": [Hook], "load": {"running", "waiting", "max_parallel", "max_queue", "rejected", "avg_ms"}}` |
| `GET /requests?company=&errors=true&limit=200` | → `{"ok", "requests": [Call]}` newest first (the last 2000 calls, kept in memory) |
| `GET /database` | → `{"ok", "database": DatabaseInfo, "disk": {"free_bytes", "total_bytes"}\|null, "settings": Settings, "last_check": {"ok", "problems": [], "ts_ms"}\|null}` |
| `POST /database/check` | → `{"ok", "healthy": true, "problems": []}` |
| `POST /database/optimize` | → `{"ok", "bytes_before", "bytes_after", "duration_ms"}` |
| `POST /database/cleanup` | `{older_than_days?}` → `{"ok", "report": {...}}` |
| `GET\|POST /database/backups` | → `{"ok", "backups": [BackupFile]}` / 201 `{"ok", "backup": BackupFile}` |
| `GET\|DELETE /database/backups/{name}` | download / delete |
| `POST /database/backups/{name}/restore` | done at the next start → `{"ok", "restart_needed": true}` |
| `DELETE /database/restore` | cancel it → `{"ok"}` |
| `GET\|PATCH /settings` | Settings = `{"retention_days", "max_evidence_gb", "backup_every_hours", "backup_keep"}` (`0` = off) → `{"ok", "settings", "defaults"}` |

Client = `{"company": "acme"|null, "company_name", "key": "Main"|null, "ip", "agent", "first_seen_ms", "last_seen_ms",
"requests", "last_minute", "errors", "last_error": "invalid_image"|null, "open_streams"}` (seen in the last 15 minutes;
`company: null` = admin key; wrong keys appear with `"key": null, "refused": true, "last_error": "unauthorized"`).
Call = `{"ts_ms", "company", "key", "ip", "method", "path", "status", "ms", "bytes_in", "images", "plates", "error"}`.

### Config additions
```toml
[server]
max_parallel = 0          # pictures analysed at the same time; 0 = by CPU cores
max_queue = 64            # pictures that may wait; more are answered with 503 busy
[storage]
backup_every_hours = 24   # automatic database backup into <data_dir>/backups; 0 = off
backup_keep = 7
```
`retention_days`, `max_evidence_gb` and the backup values can be changed in the dashboard; those values are kept in the
database and win over the file.

### Clean-up, restore and event numbers
* Age counts from the later of "seen" and "stored". Over `max_evidence_gb` the oldest pictures go, but only of owners
  that use more than an equal share. Owners are the companies there are, and the operator with everything else.
* A database error does not stop the clean-up: the limit for pictures is kept, and `last_cleanup` has an `"error"`.
* A restore keeps the present settings; for 24 h after it the hourly clean-up deletes nothing because of its age.
* `seq` never goes back: the highest number is noted in `<data_dir>/last-event-number`; an older database found at the start
  goes on 100000 after it.
