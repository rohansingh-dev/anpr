//! `anpr` — Indian ANPR service: REST API + live cameras + events + webhooks.
//!
//! anpr serve [-c anpr.toml]        run the HTTP service (binds server.host:server.port)
//! anpr detect <image>... [--json]  analyse images from the command line
//! anpr bench --image <img>         latency benchmark of the full pipeline
//! anpr check                       validate config, models and ffmpeg
//! anpr gen-key                     print a new random API key
//! anpr init-config [path]          write a commented anpr.toml

mod access;
mod admin;
mod analysis;
mod api;
mod calls;
mod cameras;
mod config;
mod events;
mod finding;
mod gate;
mod hooks;
mod http;
mod live;
mod load;
mod picture;
mod settings;
mod state;
mod tasks;
mod worker;

use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anpr_core::{Analyzer, AnalyzerConfig, EngineOptions, Frame, SceneOptions, imageops};
use anpr_store::{Store, StoreConfig, WebhookDispatcher};
use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand};
use parking_lot::RwLock;

use crate::access::Directory;
use crate::calls::Calls;
use crate::config::Config;
use crate::live::LiveCameras;
use crate::load::Load;
use crate::settings::Settings;
use crate::state::{AppState, Metrics};

#[derive(Parser)]
#[command(name = "anpr", version, about = "Indian ANPR service (plates, vehicle type, colour) with REST API")]
struct Cli {
    /// Config file (default: ./anpr.toml when present)
    #[arg(short, long, global = true, env = "ANPR_CONFIG")]
    config: Option<PathBuf>,
    /// Log filter, e.g. info, debug, anpr_server=debug
    #[arg(long, global = true, env = "ANPR_LOG", default_value = "info")]
    log: String,
    /// JSON logs (for log shippers)
    #[arg(long, global = true)]
    log_json: bool,
    #[command(subcommand)]
    cmd: Option<Cmd>,
}

#[derive(Subcommand)]
enum Cmd {
    /// Run the HTTP service
    Serve,
    /// Analyse image files and print scene JSON
    Detect {
        images: Vec<PathBuf>,
        /// Print full JSON (default: one summary line per image)
        #[arg(long)]
        json: bool,
        /// Write an annotated copy (single image) to this path
        #[arg(long)]
        annotate: Option<PathBuf>,
    },
    /// Benchmark the pipeline on one image
    Bench {
        #[arg(long)]
        image: PathBuf,
        #[arg(long, default_value_t = 30)]
        runs: usize,
    },
    /// Validate config, load models, look for ffmpeg
    Check,
    /// Print a new API key
    GenKey,
    /// Write a commented example config
    InitConfig { path: Option<PathBuf> },
}

fn init_logs(filter: &str, json: bool) {
    let f = tracing_subscriber::EnvFilter::try_new(filter).unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info"));
    if json {
        tracing_subscriber::fmt().with_env_filter(f).json().init();
    } else {
        tracing_subscriber::fmt().with_env_filter(f).with_target(false).init();
    }
}

fn analyzer_config(cfg: &Config, base: &Path) -> AnalyzerConfig {
    AnalyzerConfig {
        engine: EngineOptions { device: cfg.engine.device.clone(), intra_threads: cfg.engine.intra_threads, sessions_per_model: cfg.engine.sessions_per_model },
        detector: cfg.resolve(base, &cfg.models.detector).unwrap_or_default(),
        type_detector: cfg.resolve(base, &cfg.models.vehicle_typer),
        vehicle_detector: cfg.resolve(base, &cfg.models.vehicle_detector),
        ocr: cfg.resolve(base, &cfg.models.ocr),
        ocr_charset: cfg.resolve(base, &cfg.models.ocr_charset),
        verifier: cfg.resolve(base, &cfg.models.verifier),
        color_model: cfg.resolve(base, &cfg.models.color),
        plate_conf: cfg.detect.plate_conf,
        vehicle_conf: cfg.detect.vehicle_conf,
        nms_iou: cfg.detect.iou,
        detect_mode: cfg.detect.mode,
        max_vehicle_crops: cfg.detect.max_vehicle_crops.clamp(1, 64),
        min_vehicle_px: cfg.detect.min_vehicle_px.max(0.0),
        crop_margin: cfg.detect.crop_margin.clamp(0.0, 0.5),
        crops_per_run: cfg.detect.crops_per_run.clamp(1, 16),
        max_crop_upscale: cfg.detect.max_crop_upscale.clamp(1.0, 8.0),
        person_detector: cfg.resolve(base, &cfg.models.person_detector),
        max_vehicle_area_frac: cfg.detect.max_vehicle_area_frac.clamp(0.05, 1.0),
        big_vehicle_conf: cfg.detect.big_vehicle_conf.clamp(0.0, 1.0),
        person_keep_conf: cfg.detect.person_keep_conf.clamp(0.0, 1.0),
    }
}

fn load_analyzer(cfg: &Config, base: &Path) -> Result<Analyzer> {
    let t = Instant::now();
    let a = Analyzer::load(analyzer_config(cfg, base)).context("loading models")?;
    tracing::info!(ms = t.elapsed().as_millis() as u64, info = %serde_json::to_string(&a.info()).unwrap_or_default(), "models loaded");
    Ok(a)
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    init_logs(&cli.log, cli.log_json);
    let cfg = Config::load(cli.config.as_deref())?;
    cfg.validate()?;
    let base = cli
        .config
        .as_ref()
        .and_then(|p| p.parent().map(|d| d.to_path_buf()))
        .filter(|d| !d.as_os_str().is_empty())
        .unwrap_or_else(|| PathBuf::from("."));
    match cli.cmd.unwrap_or(Cmd::Serve) {
        Cmd::Serve => serve(cfg, base),
        Cmd::Detect { images, json, annotate } => detect_cli(&cfg, &base, &images, json, annotate.as_deref()),
        Cmd::Bench { image, runs } => bench(&cfg, &base, &image, runs),
        Cmd::Check => check(&cfg, &base),
        Cmd::GenKey => {
            println!("{}", state::generate_key());
            Ok(())
        }
        Cmd::InitConfig { path } => {
            let p = path.unwrap_or_else(|| PathBuf::from("anpr.toml"));
            if p.exists() {
                bail!("{} already exists", p.display());
            }
            std::fs::write(&p, config::EXAMPLE)?;
            println!("wrote {}", p.display());
            Ok(())
        }
    }
}

fn read_frame(p: &Path) -> Result<anpr_core::RgbImage> {
    let bytes = std::fs::read(p).with_context(|| format!("reading {}", p.display()))?;
    imageops::decode_image(&bytes)
}

fn detect_cli(cfg: &Config, base: &Path, images: &[PathBuf], json: bool, annotate: Option<&Path>) -> Result<()> {
    if images.is_empty() {
        bail!("give one or more image paths");
    }
    let an = load_analyzer(cfg, base)?;
    for p in images {
        let img = read_frame(p)?;
        let f = Frame::new(img.width, img.height, &img.data)?;
        let scene = an.scene(&f, &SceneOptions { source: p.display().to_string(), ..Default::default() }, &cfg.gate)?;
        if json {
            println!("{}", serde_json::to_string_pretty(&scene)?);
        } else {
            let plates: Vec<String> = scene
                .plates
                .iter()
                .filter(|x| x.read_status != anpr_core::ReadStatus::NotAPlate)
                .map(|x| format!("{}({:?})", x.plate_text.clone().unwrap_or_else(|| "-".into()), x.read_status))
                .collect();
            let vehicles: Vec<String> = scene.vehicles.iter().map(|v| format!("{} {}", v.vehicle_color_name, v.vehicle_type)).collect();
            println!("{}\tplates=[{}]\tvehicles=[{}]\t{:.0} ms", p.display(), plates.join(", "), vehicles.join(", "), scene.timings_ms.total_ms);
        }
        if let Some(out) = annotate {
            let vis = anpr_core::draw_scene(&f, &scene);
            std::fs::write(out, imageops::encode_jpeg(&vis.view(), 90)?)?;
        }
    }
    Ok(())
}

fn bench(cfg: &Config, base: &Path, image: &Path, runs: usize) -> Result<()> {
    let an = load_analyzer(cfg, base)?;
    let img = read_frame(image)?;
    let f = Frame::new(img.width, img.height, &img.data)?;
    let opts = SceneOptions::default();
    let _ = an.scene(&f, &opts, &cfg.gate)?;
    let mut det = Vec::new();
    let mut ocr = Vec::new();
    let mut tot = Vec::new();
    for _ in 0..runs.max(1) {
        let s = an.scene(&f, &opts, &cfg.gate)?;
        det.push(s.timings_ms.detect_ms);
        ocr.push(s.timings_ms.ocr_ms);
        tot.push(s.timings_ms.total_ms);
    }
    let q = |v: &mut Vec<f32>, p: f32| {
        v.sort_by(|a, b| a.total_cmp(b));
        v[((v.len() - 1) as f32 * p) as usize]
    };
    println!(
        "{} runs on {}x{} | detect p50 {:.1} ms | ocr p50 {:.1} ms | total p50 {:.1} ms p95 {:.1} ms | {:.1} img/s",
        runs,
        img.width,
        img.height,
        q(&mut det, 0.5),
        q(&mut ocr, 0.5),
        q(&mut tot.clone(), 0.5),
        q(&mut tot.clone(), 0.95),
        1000.0 / q(&mut tot, 0.5).max(0.001)
    );
    println!("{}", serde_json::to_string_pretty(&an.info())?);
    Ok(())
}

fn check(cfg: &Config, base: &Path) -> Result<()> {
    println!("config OK ({} cameras, {} webhooks)", cfg.cameras.len(), cfg.webhooks.len());
    println!("compiled execution providers: {:?}", anpr_core::compiled_providers());
    let an = load_analyzer(cfg, base)?;
    println!("models OK: {}", serde_json::to_string_pretty(&an.info())?);
    if !an.has_verifier() {
        println!("WARNING: no plate verifier loaded - false plates on road/foliage are far more likely");
    }
    match std::process::Command::new(&cfg.stream.ffmpeg_path).arg("-version").output() {
        Ok(o) if o.status.success() => {
            let v = String::from_utf8_lossy(&o.stdout);
            println!("ffmpeg OK: {}", v.lines().next().unwrap_or(""));
        }
        _ => println!("WARNING: ffmpeg not found at '{}' - live cameras need it (image API works without)", cfg.stream.ffmpeg_path),
    }
    Ok(())
}

fn serve(cfg: Config, base: PathBuf) -> Result<()> {
    #[allow(deprecated)]
    let _ = rustls::crypto::ring::default_provider().install_default();
    let analyzer = Arc::new(load_analyzer(&cfg, &base)?);
    let data = cfg.data_dir();
    std::fs::create_dir_all(&data).with_context(|| format!("creating {}", data.display()))?;
    let store = Arc::new(Store::open(StoreConfig {
        db_path: data.join("anpr.db"),
        evidence_dir: data.join("evidence"),
        retention_days: cfg.storage.retention_days,
        max_evidence_gb: cfg.storage.max_evidence_gb,
        backup_dir: Default::default(),
    })?);
    // Values changed in the dashboard win over the file.
    let settings = Settings::load(&cfg, &store)?;
    store.set_retention(settings.retention_days, settings.max_evidence_gb)?;
    match store.finish_events_in_view() {
        Ok(0) => {}
        Ok(n) => tracing::info!("{n} vehicles were in view when the server stopped; their events are finished"),
        Err(e) => tracing::error!("events of vehicles in view at the last stop stay open: {e:#}"),
    }
    let directory = Directory::load(store.clone())?;
    let webhooks = WebhookDispatcher::new(store.clone(), cfg.webhooks.clone());
    for m in directory.all() {
        webhooks.set_reach(&m.id(), m.reach());
    }
    // A company that is switched off or whose time has run out gets nothing.
    let companies = directory.clone();
    webhooks.ask_first(move |owner| companies.get(owner).is_some_and(|m| m.open().is_ok()));
    let api_keys = state::resolve_api_keys(&cfg)?;
    let (bus, _) = tokio::sync::broadcast::channel(1024);
    let state = Arc::new(AppState {
        cfg: cfg.clone(),
        config_dir: base,
        analyzer,
        store: store.clone(),
        webhooks: webhooks.clone(),
        bus,
        metrics: Arc::new(Metrics::new()?),
        workers: RwLock::new(Default::default()),
        live: LiveCameras::new(),
        directory,
        load: Load::new(cfg.server.max_parallel, cfg.server.max_queue),
        calls: Calls::default(),
        settings: RwLock::new(settings),
        last_check: Default::default(),
        database_work: Default::default(),
        api_keys,
        started: Instant::now(),
        version: env!("CARGO_PKG_VERSION"),
    });

    // cameras: config file entries are (re)written into the store, then every enabled one starts
    let now = chrono::Utc::now().timestamp_millis();
    for c in &cfg.cameras {
        let mut spec = c.clone();
        if spec.name.is_empty() {
            spec.name = spec.id.clone();
        }
        cameras::save_spec(&state, &spec, Some(now))?;
    }
    let rt = tokio::runtime::Builder::new_multi_thread().enable_all().thread_name("anpr-http").build()?;
    {
        let _in_runtime = rt.enter(); // cameras of companies need it for their gate
        cameras::start_stored(&state, "")?;
    }
    let state_rt = state.clone();
    rt.block_on(async move {
        let state = state_rt;
        let (shutdown_tx, shutdown_rx) = tokio::sync::watch::channel(false);
        tokio::spawn(webhooks.clone().run(shutdown_rx.clone()));
        tasks::start(&state, &shutdown_rx);
        let app = api::router(state.clone());
        let addr: SocketAddr = format!("{}:{}", state.cfg.server.host, state.cfg.server.port)
            .parse()
            .or_else(|_| {
                use std::net::ToSocketAddrs;
                format!("{}:{}", state.cfg.server.host, state.cfg.server.port)
                    .to_socket_addrs()?
                    .next()
                    .ok_or_else(|| std::io::Error::other("cannot resolve server.host"))
            })
            .context("server.host/port")?;
        let handle = axum_server::Handle::new();
        {
            let h = handle.clone();
            let tx = shutdown_tx.clone();
            tokio::spawn(async move {
                shutdown_signal().await;
                tracing::info!("shutting down");
                let _ = tx.send(true);
                h.graceful_shutdown(Some(Duration::from_secs(10)));
            });
        }
        let scheme = if state.cfg.server.tls_cert.is_empty() { "http" } else { "https" };
        let key_hint = if state.api_keys.is_empty() { "auth disabled".to_string() } else { format!("{} API key(s) loaded", state.api_keys.len()) };
        tracing::info!("ANPR listening on {scheme}://{addr} ({key_hint}); dashboard at /, API at /v1");
        if !state.cfg.server.public_base_url.is_empty() {
            tracing::info!("public base URL: {}", state.cfg.server.public_base_url);
        }
        let svc = app.into_make_service_with_connect_info::<SocketAddr>();
        if state.cfg.server.tls_cert.is_empty() {
            axum_server::bind(addr).handle(handle).serve(svc).await?;
        } else {
            let tls = axum_server::tls_rustls::RustlsConfig::from_pem_file(
                state.config_dir.join(&state.cfg.server.tls_cert),
                state.config_dir.join(&state.cfg.server.tls_key),
            )
            .await
            .context("loading TLS certificate/key")?;
            axum_server::bind_rustls(addr, tls).handle(handle).serve(svc).await?;
        }
        anyhow::Ok(())
    })?;
    // Vehicles that are still in view become events.
    cameras::stop_all(&state, "");
    state.live.end_all(&state, "", true);
    let noted = state.store.note_numbers();
    state.directory.save_usage()?;
    noted
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let term = async {
        if let Ok(mut s) = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            s.recv().await;
        }
    };
    #[cfg(not(unix))]
    let term = std::future::pending::<()>();
    tokio::select! {
        _ = ctrl_c => {},
        _ = term => {},
    }
}
