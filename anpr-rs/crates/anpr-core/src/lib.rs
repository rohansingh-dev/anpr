//! ANPR inference core: ONNX Runtime engine, YOLO detector, plate verifier, PaddleOCR
//! recogniser, vehicle colour, false-positive gates and the scene JSON.
//!
//! Everything works on borrowed RGB24 frames (`types::Frame`) and returns boxes in the
//! original frame's pixel coordinates.

pub mod color;
pub mod detector;
pub mod engine;
pub mod gate;
pub mod imageops;
pub mod ocr;
pub mod pipeline;
pub mod scene;
pub mod types;
pub mod verifier;

pub use engine::{EngineOptions, compiled_providers};
pub use gate::{GateConfig, PlateStatus, ReadStatus, Reject, StaticZoneConfig};
pub use pipeline::{Analyzer, AnalyzerConfig, DetectMode, FrameObs, PlateObs, PlateReading, SceneOptions, SiteState, VehicleObs, draw_scene};
pub use scene::Scene;
pub use types::{BBox, Detection, Frame, RgbImage};
