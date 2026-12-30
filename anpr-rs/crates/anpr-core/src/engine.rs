//! ONNX Runtime session management.
//!
//! * one process-wide ORT environment;
//! * execution-provider selection from a plain string (`auto`, `cpu`, `directml[:id]`,
//!   `cuda[:id]`, `tensorrt[:id]`, `openvino[:device]`, `xnnpack`, `coreml`) with a
//!   silent, logged fallback to CPU when the provider is unavailable;
//! * a small pool of sessions per model so several cameras can infer concurrently
//!   (`ort` needs `&mut Session` to run);
//! * model metadata (input shape, Ultralytics `names`, `imgsz`, ...).

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};

use anyhow::{Context, Result, anyhow, bail};
use ndarray::ArrayView4;
#[allow(unused_imports)]
use ort::ep::{self, ExecutionProvider};
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::TensorRef;
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};

/// Inference device / execution provider, parsed from config strings.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum Device {
    Auto,
    Cpu,
    DirectMl(i32),
    Cuda(i32),
    TensorRt(i32),
    OpenVino(String),
    Xnnpack,
    CoreMl,
}

impl std::str::FromStr for Device {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> Result<Self> {
        let s = s.trim().to_ascii_lowercase();
        let (name, arg) = match s.split_once(':') {
            Some((n, a)) => (n.to_string(), Some(a.to_string())),
            None => (s.clone(), None),
        };
        let id = || arg.as_deref().unwrap_or("0").parse::<i32>().unwrap_or(0);
        Ok(match name.as_str() {
            "" | "auto" => Device::Auto,
            "cpu" => Device::Cpu,
            "dml" | "directml" | "gpu" => Device::DirectMl(id()),
            "cuda" => Device::Cuda(id()),
            "tensorrt" | "trt" => Device::TensorRt(id()),
            "openvino" | "ov" => Device::OpenVino(arg.unwrap_or_else(|| "CPU".into()).to_uppercase()),
            "xnnpack" => Device::Xnnpack,
            "coreml" => Device::CoreMl,
            other => bail!("unknown device '{other}' (auto|cpu|directml[:id]|cuda[:id]|tensorrt[:id]|openvino[:CPU|GPU|NPU]|xnnpack|coreml)"),
        })
    }
}

impl std::fmt::Display for Device {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Device::Auto => write!(f, "auto"),
            Device::Cpu => write!(f, "cpu"),
            Device::DirectMl(i) => write!(f, "directml:{i}"),
            Device::Cuda(i) => write!(f, "cuda:{i}"),
            Device::TensorRt(i) => write!(f, "tensorrt:{i}"),
            Device::OpenVino(d) => write!(f, "openvino:{d}"),
            Device::Xnnpack => write!(f, "xnnpack"),
            Device::CoreMl => write!(f, "coreml"),
        }
    }
}

/// Options shared by every model the engine loads.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct EngineOptions {
    /// `auto` tries the GPU providers compiled into this build, then CPU.
    pub device: String,
    /// Intra-op threads per session; 0 = ONNX Runtime default (all physical cores).
    pub intra_threads: usize,
    /// Sessions per model (concurrent inferences). 0 = auto (1 on CPU, 2 on GPU).
    pub sessions_per_model: usize,
}

impl Default for EngineOptions {
    fn default() -> Self {
        Self { device: "auto".into(), intra_threads: 0, sessions_per_model: 0 }
    }
}

static ENV: OnceLock<ort::environment::Environment> = OnceLock::new();

fn environment() -> Result<&'static ort::environment::Environment> {
    if let Some(e) = ENV.get() {
        return Ok(e);
    }
    #[cfg(feature = "load-dynamic")]
    let builder = match std::env::var("ORT_DYLIB_PATH") {
        Ok(p) if !p.is_empty() => ort::init_from(&p).map_err(|e| anyhow!("loading ONNX Runtime from {p}: {e}"))?,
        _ => ort::init(),
    };
    #[cfg(not(feature = "load-dynamic"))]
    let builder = ort::init();
    let env = builder.with_name("anpr").with_telemetry(false).build().map_err(|e| anyhow!("ONNX Runtime init: {e}"))?;
    let _ = ENV.set(env);
    Ok(ENV.get().expect("env set"))
}

/// Providers compiled into this binary, in `auto` preference order.
pub fn compiled_providers() -> Vec<&'static str> {
    let mut v = Vec::new();
    if cfg!(feature = "tensorrt") {
        v.push("tensorrt");
    }
    if cfg!(feature = "cuda") {
        v.push("cuda");
    }
    if cfg!(feature = "directml") {
        v.push("directml");
    }
    if cfg!(feature = "openvino") {
        v.push("openvino");
    }
    if cfg!(feature = "coreml") {
        v.push("coreml");
    }
    if cfg!(feature = "xnnpack") {
        v.push("xnnpack");
    }
    v.push("cpu");
    v
}

/// Ordered candidate devices for a requested device (`auto` expands to every compiled provider).
fn candidates(dev: &Device) -> Vec<Device> {
    match dev {
        Device::Auto => compiled_providers()
            .into_iter()
            .map(|p| p.parse().unwrap_or(Device::Cpu))
            .collect(),
        Device::Cpu => vec![Device::Cpu],
        other => vec![other.clone(), Device::Cpu],
    }
}

#[allow(unused_variables)]
fn provider_for(dev: &Device, threads: usize) -> Option<ep::ExecutionProviderDispatch> {
    match dev {
        Device::Cpu | Device::Auto => None,
        #[cfg(feature = "directml")]
        Device::DirectMl(id) => {
            let p = ep::DirectML::default().with_device_id(*id);
            if <ep::DirectML as ep::ExecutionProvider>::is_available().unwrap_or(false) { Some(p.build().error_on_failure()) } else { None }
        }
        #[cfg(feature = "cuda")]
        Device::Cuda(id) => {
            let p = ep::CUDA::default().with_device_id(*id);
            if <ep::CUDA as ep::ExecutionProvider>::is_available().unwrap_or(false) { Some(p.build().error_on_failure()) } else { None }
        }
        #[cfg(feature = "tensorrt")]
        Device::TensorRt(id) => {
            let p = ep::TensorRT::default().with_device_id(*id).with_fp16(true).with_engine_cache(true);
            if <ep::TensorRT as ep::ExecutionProvider>::is_available().unwrap_or(false) { Some(p.build().error_on_failure()) } else { None }
        }
        #[cfg(feature = "openvino")]
        Device::OpenVino(d) => {
            let p = ep::OpenVINO::default().with_device_type(d.clone());
            if <ep::OpenVINO as ep::ExecutionProvider>::is_available().unwrap_or(false) { Some(p.build().error_on_failure()) } else { None }
        }
        #[cfg(feature = "xnnpack")]
        Device::Xnnpack => {
            let n = std::num::NonZeroUsize::new(threads.max(1)).unwrap_or(std::num::NonZeroUsize::MIN);
            let p = ep::XNNPACK::default().with_intra_op_num_threads(n);
            if <ep::XNNPACK as ep::ExecutionProvider>::is_available().unwrap_or(false) { Some(p.build().error_on_failure()) } else { None }
        }
        #[cfg(feature = "coreml")]
        Device::CoreMl => {
            let p = ep::CoreML::default();
            if <ep::CoreML as ep::ExecutionProvider>::is_available().unwrap_or(false) { Some(p.build().error_on_failure()) } else { None }
        }
        #[allow(unreachable_patterns)]
        _ => None,
    }
}

/// How hard ONNX Runtime should optimise the graph at load time.
#[derive(Debug, Clone, Copy)]
pub enum OptLevel {
    Basic,
    Extended,
    All,
}

/// A loaded ONNX model with a small pool of sessions.
pub struct Model {
    pub path: PathBuf,
    pub input_name: String,
    /// Input shape as exported (-1 for dynamic axes), e.g. `[1, 3, 640, 640]`.
    pub input_shape: Vec<i64>,
    pub output_names: Vec<String>,
    /// Custom metadata (Ultralytics writes `names`, `imgsz`, `task`, ...).
    pub metadata: HashMap<String, String>,
    /// Provider actually serving this model (`cpu`, `directml:0`, ...).
    pub provider: String,
    sessions: Vec<Mutex<Session>>,
    next: AtomicUsize,
}

impl std::fmt::Debug for Model {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Model")
            .field("path", &self.path)
            .field("input", &self.input_shape)
            .field("provider", &self.provider)
            .field("sessions", &self.sessions.len())
            .finish()
    }
}

/// CPUs this process may use when that is fewer than the machine has (`docker --cpus`, cgroup
/// quota, affinity). ONNX Runtime does not look at such limits: it would start one thread per
/// core of the machine, and they would mostly wait for each other. `None`: no limit.
fn cpu_limit() -> Option<usize> {
    let allowed = std::thread::available_parallelism().ok()?.get();
    let machine = std::fs::read_to_string("/proc/cpuinfo").ok()?.lines().filter(|l| l.starts_with("processor")).count();
    (allowed < machine).then_some(allowed)
}

fn build_session(path: &Path, dev: &Device, opts: &EngineOptions, level: OptLevel) -> Result<Session> {
    let env = environment()?;
    let mut b = Session::builder(env).map_err(|e| anyhow!("{e}"))?;
    let lvl = match level {
        OptLevel::Basic => GraphOptimizationLevel::Level1,
        OptLevel::Extended => GraphOptimizationLevel::Level2,
        OptLevel::All => GraphOptimizationLevel::Level3,
    };
    b = b.with_optimization_level(lvl).map_err(|e| anyhow!("{e}"))?;
    let threads = if opts.intra_threads > 0 { opts.intra_threads } else { cpu_limit().unwrap_or(0) };
    if threads > 0 {
        b = b.with_intra_threads(threads).map_err(|e| anyhow!("{e}"))?;
    }
    if let Some(p) = provider_for(dev, opts.intra_threads) {
        // DirectML requires sequential execution and no memory pattern.
        if matches!(dev, Device::DirectMl(_)) {
            b = b.with_parallel_execution(false).map_err(|e| anyhow!("{e}"))?;
            b = b.with_memory_pattern(false).map_err(|e| anyhow!("{e}"))?;
        }
        b = b.with_execution_providers([p]).map_err(|e| anyhow!("{e}"))?;
    } else if !matches!(dev, Device::Cpu) {
        bail!("provider {dev} not available in this build/host");
    }
    b.commit_from_file(path).map_err(|e| anyhow!("loading {}: {e}", path.display()))
}

impl Model {
    /// Load `path`, trying the requested device first and falling back to CPU.
    pub fn load(path: impl AsRef<Path>, opts: &EngineOptions, level: OptLevel) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        if !path.exists() {
            bail!("model file not found: {}", path.display());
        }
        let requested: Device = opts.device.parse()?;
        let mut last_err = None;
        let mut chosen = None;
        for dev in candidates(&requested) {
            match build_session(&path, &dev, opts, level) {
                Ok(s) => {
                    chosen = Some((dev, s));
                    break;
                }
                Err(e) => {
                    tracing::debug!(model = %path.display(), device = %dev, error = %e, "provider unavailable, trying next");
                    last_err = Some(e);
                }
            }
        }
        let (dev, first) = chosen.ok_or_else(|| last_err.unwrap_or_else(|| anyhow!("no provider")))?;
        if requested != Device::Auto && requested != dev {
            tracing::warn!(model = %path.display(), requested = %requested, using = %dev, "requested device unavailable; fell back");
        }
        let n = if opts.sessions_per_model > 0 {
            opts.sessions_per_model
        } else if dev == Device::Cpu {
            1
        } else {
            2
        };
        let mut sessions = vec![first];
        for _ in 1..n {
            sessions.push(build_session(&path, &dev, opts, level)?);
        }
        let s0 = &sessions[0];
        let input = s0.inputs().first().ok_or_else(|| anyhow!("model has no inputs"))?;
        let input_name = input.name().to_string();
        let input_shape: Vec<i64> = input
            .dtype()
            .tensor_shape()
            .map(|s| s.iter().copied().collect())
            .unwrap_or_default();
        let output_names = s0.outputs().iter().map(|o| o.name().to_string()).collect();
        let mut metadata = HashMap::new();
        if let Ok(md) = s0.metadata() {
            if let Ok(keys) = md.custom_keys() {
                for k in keys {
                    if let Some(v) = md.custom(&k) {
                        metadata.insert(k, v);
                    }
                }
            }
        }
        tracing::info!(model = %path.display(), device = %dev, input = ?input_shape, sessions = n, "model loaded");
        Ok(Self {
            path,
            input_name,
            input_shape,
            output_names,
            metadata,
            provider: dev.to_string(),
            sessions: sessions.into_iter().map(Mutex::new).collect(),
            next: AtomicUsize::new(0),
        })
    }

    /// Static spatial input size `(h, w)` when the export is fixed-size.
    pub fn input_hw(&self) -> Option<(usize, usize)> {
        match self.input_shape.as_slice() {
            [_, _, h, w] if *h > 0 && *w > 0 => Some((*h as usize, *w as usize)),
            _ => None,
        }
    }

    /// Run on one NCHW f32 tensor; returns (shape, data) of the FIRST output.
    pub fn run(&self, input: ArrayView4<'_, f32>) -> Result<(Vec<i64>, Vec<f32>)> {
        let n = self.sessions.len();
        let start = self.next.fetch_add(1, Ordering::Relaxed);
        // Prefer an idle session; block on the round-robin one if all are busy.
        let mut guard = (0..n)
            .find_map(|k| self.sessions[(start + k) % n].try_lock())
            .unwrap_or_else(|| self.sessions[start % n].lock());
        let t = TensorRef::from_array_view(input).context("input tensor")?;
        let out = guard
            .run(ort::inputs![self.input_name.as_str() => t])
            .map_err(|e| anyhow!("inference failed ({}): {e}", self.path.display()))?;
        let (shape, data) = out[0].try_extract_tensor::<f32>().map_err(|e| anyhow!("output: {e}"))?;
        Ok((shape.to_vec(), data.to_vec()))
    }
}
