//! YOLO detector (Ultralytics ONNX exports): letterbox -> inference -> decode -> grouped NMS.
//!
//! Supports both head layouts:
//! * raw `[1, 4+nc, N]` (cx, cy, w, h, class scores) -> NMS here;
//! * end-to-end `[1, K, 6]` (x1, y1, x2, y2, score, class) from NMS-free exports.
//!
//! NMS groups: `plate` boxes are suppressed only against plates; every vehicle class is
//! suppressed class-agnostically against other vehicles, so one physical vehicle cannot
//! come out twice as `car` and `tempo`. A plate box lying mostly inside a stronger plate
//! box of at most 2.5x its area (a half-plate or one-row duplicate) is suppressed too.
//!
//! [`Detector::detect_regions`] runs the model on vehicle crops packed into one input
//! (the vehicle-first plate search).

use std::path::Path;

use anyhow::{Result, bail};
use regex::Regex;

use crate::engine::{EngineOptions, Model, OptLevel};
use crate::imageops::{MosaicCell, letterbox_tensor, mosaic_tensor};
use crate::types::{BBox, Detection, Frame};

/// Gap (model-input pixels) between mosaic cells.
const MOSAIC_GUTTER: usize = 4;
/// A box must lie at least this much inside its mosaic cell (else it straddles cells).
const MIN_INSIDE_CELL: f32 = 0.75;
/// A plate box at least this much inside a stronger plate box ...
const PLATE_CONTAINED: f32 = 0.8;
/// ... that is at most this many times its area is a duplicate (half plate, one row of a
/// two-row plate). A much larger container is a different object (grille, sticker) and must
/// not delete the real plate before the verifier has looked at both.
const PLATE_DUP_AREA: f32 = 2.5;
/// A box this close (model px) to an interior crop edge is cut by it.
const CUT_EDGE: f32 = 2.0;

pub struct Detector {
    model: Model,
    names: Vec<String>,
    in_h: usize,
    in_w: usize,
    end2end: bool,
}

impl std::fmt::Debug for Detector {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Detector").field("model", &self.model).field("names", &self.names).finish()
    }
}

/// Parse Ultralytics `names` metadata: `{0: 'plate', 1: 'vehicle'}`.
pub fn parse_names(raw: &str) -> Vec<String> {
    let re = Regex::new(r#"(\d+)\s*:\s*['"]([^'"]*)['"]"#).expect("static regex");
    let mut pairs: Vec<(usize, String)> =
        re.captures_iter(raw).filter_map(|c| Some((c.get(1)?.as_str().parse().ok()?, c.get(2)?.as_str().to_string()))).collect();
    pairs.sort_by_key(|p| p.0);
    let n = pairs.last().map(|p| p.0 + 1).unwrap_or(0);
    let mut out = vec![String::new(); n];
    for (i, s) in pairs {
        out[i] = s;
    }
    out
}

/// A raw candidate in model-input pixels: `[x1, y1, x2, y2]`, score, class id.
type Cand = ([f32; 4], f32, usize);

impl Detector {
    pub fn load(path: impl AsRef<Path>, opts: &EngineOptions) -> Result<Self> {
        let model = Model::load(path.as_ref(), opts, OptLevel::All)?;
        let (in_h, in_w) = model.input_hw().unwrap_or((640, 640));
        let names = model.metadata.get("names").map(|s| parse_names(s)).unwrap_or_default();
        let end2end = model.metadata.get("end2end").map(|v| v.eq_ignore_ascii_case("true")).unwrap_or(false);
        if names.is_empty() {
            tracing::warn!(model = %path.as_ref().display(), "no class names in metadata; using class ids");
        }
        Ok(Self { model, names, in_h, in_w, end2end })
    }

    pub fn names(&self) -> &[String] {
        &self.names
    }
    pub fn input_size(&self) -> (usize, usize) {
        (self.in_h, self.in_w)
    }
    pub fn provider(&self) -> &str {
        &self.model.provider
    }
    pub fn path(&self) -> &Path {
        &self.model.path
    }
    pub fn has_class(&self, name: &str) -> bool {
        self.names.iter().any(|n| n.eq_ignore_ascii_case(name))
    }
    fn label(&self, c: usize) -> String {
        self.names.get(c).filter(|s| !s.is_empty()).cloned().unwrap_or_else(|| c.to_string())
    }

    /// Decode the model output into candidates (model-input pixels) scoring `>= conf`.
    fn candidates(&self, shape: &[i64], data: &[f32], conf: f32) -> Result<Vec<Cand>> {
        let dims: Vec<usize> = shape.iter().map(|&d| d.max(0) as usize).collect();
        if dims.len() != 3 {
            bail!("unexpected detector output shape {shape:?}");
        }
        let mut out: Vec<Cand> = Vec::new();
        let e2e = self.end2end || (dims[2] == 6 && dims[1] != 6 && dims[1] <= 1000);
        if e2e {
            let k = dims[1];
            if data.len() < k * 6 {
                bail!("bad detector output {shape:?}");
            }
            for i in 0..k {
                let r = &data[i * 6..i * 6 + 6];
                if r[4] >= conf {
                    out.push(([r[0], r[1], r[2], r[3]], r[4], r[5].max(0.0) as usize));
                }
            }
        } else {
            let (c_all, n) = (dims[1], dims[2]);
            if c_all < 5 || data.len() < c_all * n {
                bail!("bad detector output {shape:?}");
            }
            let nc = c_all - 4;
            for i in 0..n {
                let (mut best, mut bc) = (f32::MIN, 0usize);
                for c in 0..nc {
                    let s = data[(4 + c) * n + i];
                    if s > best {
                        best = s;
                        bc = c;
                    }
                }
                if best >= conf {
                    let (cx, cy, w, h) = (data[i], data[n + i], data[2 * n + i], data[3 * n + i]);
                    out.push(([cx - w * 0.5, cy - h * 0.5, cx + w * 0.5, cy + h * 0.5], best, bc));
                }
            }
        }
        Ok(out)
    }

    /// Detect on `frame`, restricted to `roi` (pixels) when given. `conf` is the minimum
    /// score kept (apply per-class thresholds afterwards), `iou` the NMS threshold.
    pub fn detect(&self, frame: &Frame<'_>, roi: Option<BBox>, conf: f32, iou: f32) -> Result<Vec<Detection>> {
        self.detect_classes(frame, roi, conf, iou, |_, _| true)
    }

    /// [`Detector::detect`] keeping only classes for which `keep(class_id, label)` holds,
    /// BEFORE NMS (so e.g. a COCO `person` box cannot suppress the motorcycle under it).
    pub fn detect_classes(
        &self,
        frame: &Frame<'_>,
        roi: Option<BBox>,
        conf: f32,
        iou: f32,
        keep: impl Fn(usize, &str) -> bool,
    ) -> Result<Vec<Detection>> {
        let region = roi.unwrap_or_else(|| frame.full_box());
        let (tensor, lb) = letterbox_tensor(frame, &region, self.in_h, self.in_w)?;
        let (shape, data) = self.model.run(tensor.view())?;
        let (fw, fh) = (frame.width as f32, frame.height as f32);
        let mut cands: Vec<Detection> = Vec::new();
        for (b, score, c) in self.candidates(&shape, &data, conf)? {
            let label = self.label(c);
            if !keep(c, &label) {
                continue;
            }
            let (x1, y1) = lb.to_frame(b[0], b[1]);
            let (x2, y2) = lb.to_frame(b[2], b[3]);
            let bb = BBox::new(x1, y1, x2, y2).clamp(fw, fh);
            if bb.is_valid() {
                cands.push(Detection { bbox: bb, conf: score, class_id: c, label });
            }
        }
        Ok(grouped_nms(cands, iou))
    }

    /// Detect inside several frame regions (vehicle crops) with one inference per run of
    /// `runs` (from [`plan_regions`]): each run's regions are packed into one mosaic input,
    /// boxes are mapped back to frame pixels, boxes straddling cells are dropped, and NMS
    /// runs in frame coordinates (overlapping crops can see the same plate twice).
    /// A box cut by an interior crop edge (a neighbouring vehicle's plate) is dropped when
    /// another region saw that plate whole. `bounds` is the frame (or ROI) box: crop edges on
    /// it are real image edges, not cuts. Returns `(region index, detection)`;
    /// `keep(class_id, label)` filters classes.
    #[allow(clippy::too_many_arguments)]
    pub fn detect_regions(
        &self,
        frame: &Frame<'_>,
        regions: &[BBox],
        runs: &[Vec<usize>],
        bounds: &BBox,
        conf: f32,
        iou: f32,
        max_upscale: f32,
        keep: impl Fn(usize, &str) -> bool,
    ) -> Result<Vec<(usize, Detection)>> {
        let (fw, fh) = (frame.width as f32, frame.height as f32);
        let mut cands: Vec<(usize, Detection, bool)> = Vec::new();
        for run in runs {
            let rs: Vec<BBox> = run.iter().filter_map(|&i| regions.get(i).copied()).collect();
            if rs.is_empty() || rs.len() != run.len() {
                continue;
            }
            let (tensor, cells) = mosaic_tensor(frame, &rs, self.in_h, self.in_w, MOSAIC_GUTTER, max_upscale)?;
            let (shape, data) = self.model.run(tensor.view())?;
            for (b, score, c) in self.candidates(&shape, &data, conf)? {
                let label = self.label(c);
                if !keep(c, &label) {
                    continue;
                }
                if let Some((k, bb, cut)) = map_to_cell(&cells, b, bounds) {
                    let bb = bb.clamp(fw, fh);
                    if bb.is_valid() {
                        cands.push((run[k], Detection { bbox: bb, conf: score, class_id: c, label }, cut));
                    }
                }
            }
        }
        Ok(grouped_nms_indexed(drop_cut_duplicates(cands), iou))
    }
}

/// Drop boxes cut by an interior crop edge when another region produced an uncut box over
/// the same object (its own vehicle crop saw it whole). Cut boxes with no whole view are
/// kept: they are the best view there is.
pub fn drop_cut_duplicates(cands: Vec<(usize, Detection, bool)>) -> Vec<(usize, Detection)> {
    let whole: Vec<(usize, BBox)> = cands.iter().filter(|c| !c.2).map(|c| (c.0, c.1.bbox)).collect();
    cands
        .into_iter()
        .filter(|(ri, d, cut)| {
            !*cut || !whole.iter().any(|(rj, w)| rj != ri && (d.bbox.inside_frac(w) >= 0.6 || d.bbox.iou(w) >= 0.3))
        })
        .map(|(ri, d, _)| (ri, d))
        .collect()
}

/// How vehicle crops are packed into plate-detector runs (see [`plan_regions`]).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RegionPlan {
    /// Each run: indices into the region list, packed into one mosaic input.
    pub runs: Vec<Vec<usize>>,
    /// Regions no mosaic cell can draw at least at the full-frame scale (near, large
    /// vehicles): served by the full-frame plate pass instead.
    pub big: Vec<usize>,
}

/// Scale a region gets in a `g x g` mosaic cell of an `in_h x in_w` input.
pub fn cell_scale(region: &BBox, g: usize, in_h: usize, in_w: usize, max_upscale: f32) -> f32 {
    let g = g.max(1);
    let gutter = if g > 1 { MOSAIC_GUTTER } else { 0 };
    let aw = (in_w / g).saturating_sub(gutter).max(1) as f32;
    let ah = (in_h / g).saturating_sub(gutter).max(1) as f32;
    (aw / region.w().max(1.0)).min(ah / region.h().max(1.0)).min(max_upscale.max(0.01))
}

/// Pack regions (in priority order) into mosaic runs so that NO region is drawn smaller
/// than `min_scale` (the scale the frame gets in one letterboxed full-frame pass): each
/// region takes the finest grid (up to `max_grid`) whose cell still holds it at
/// `>= min_scale`; runs are filled coarsest requirement first, and the free slots of a
/// coarse run take regions that fit finer grids (they are only drawn larger). With
/// `max_grid >= 2`, regions that fit no cell at `min_scale` go to `big`; with `max_grid == 1`
/// every region gets its own run.
pub fn plan_regions(regions: &[BBox], in_h: usize, in_w: usize, max_grid: usize, max_upscale: f32, min_scale: f32) -> RegionPlan {
    let max_grid = max_grid.clamp(1, 4);
    let mut plan = RegionPlan::default();
    let usable = |r: &BBox| r.w() >= 2.0 && r.h() >= 2.0 && r.x1.is_finite() && r.y1.is_finite();
    if max_grid == 1 {
        plan.runs = (0..regions.len()).filter(|&i| usable(&regions[i])).map(|i| vec![i]).collect();
        return plan;
    }
    // (finest grid, index), coarsest requirement first, priority order kept within a grid
    let mut queue: Vec<(usize, usize)> = Vec::new();
    for (i, r) in regions.iter().enumerate() {
        if !usable(r) {
            continue;
        }
        match (2..=max_grid).rev().find(|&g| cell_scale(r, g, in_h, in_w, max_upscale) >= min_scale * 0.999) {
            Some(g) => queue.push((g, i)),
            None => plan.big.push(i),
        }
    }
    queue.sort_by_key(|&(g, _)| g); // stable: keeps priority order within a grid size
    let mut k = 0;
    while k < queue.len() {
        let cap = queue[k].0 * queue[k].0;
        let end = (k + cap).min(queue.len());
        plan.runs.push(queue[k..end].iter().map(|&(_, i)| i).collect());
        k = end;
    }
    plan
}

/// Assign a model-input box to the mosaic cell holding its centre and map it to frame
/// pixels. `None` when the centre is in no cell or less than 75 % of the box lies in that
/// cell's content (it straddles cells or the padding). The flag is true when the box
/// touches a crop edge that lies inside `bounds` (frame or ROI): the object is cut there.
pub fn map_to_cell(cells: &[MosaicCell], b: [f32; 4], bounds: &BBox) -> Option<(usize, BBox, bool)> {
    let bx = BBox::new(b[0], b[1], b[2], b[3]);
    if !(bx.x2 > bx.x1 && bx.y2 > bx.y1) || !bx.x1.is_finite() || !bx.y1.is_finite() || !bx.x2.is_finite() || !bx.y2.is_finite() {
        return None;
    }
    let (cx, cy) = bx.center();
    let (k, cell) = cells.iter().enumerate().find(|(_, c)| c.contains(cx, cy))?;
    let r = cell.rect();
    if bx.inside_frac(&r) < MIN_INSIDE_CELL {
        return None;
    }
    let reg = &cell.region;
    let cut = (reg.x1 > bounds.x1 + 0.5 && bx.x1 <= r.x1 + CUT_EDGE)
        || (reg.y1 > bounds.y1 + 0.5 && bx.y1 <= r.y1 + CUT_EDGE)
        || (reg.x2 < bounds.x2 - 0.5 && bx.x2 >= r.x2 - CUT_EDGE)
        || (reg.y2 < bounds.y2 - 0.5 && bx.y2 >= r.y2 - CUT_EDGE);
    let (x1, y1) = cell.to_frame(bx.x1.max(r.x1), bx.y1.max(r.y1));
    let (x2, y2) = cell.to_frame(bx.x2.min(r.x2), bx.y2.min(r.y2));
    Some((k, BBox::new(x1, y1, x2, y2), cut))
}

/// The plate class: a name containing "plate" (`plate`, `license_plate`, `number_plate`),
/// or class 0 of a model without class names.
pub fn is_plate_class(class_id: usize, label: &str) -> bool {
    let l = label.trim();
    l.to_ascii_lowercase().contains("plate") || ((l.is_empty() || l == "0") && class_id == 0)
}

/// NMS where plates and vehicles are separate groups (vehicles class-agnostic).
pub fn grouped_nms(cands: Vec<Detection>, iou: f32) -> Vec<Detection> {
    grouped_nms_indexed(cands.into_iter().map(|d| (0usize, d)).collect(), iou).into_iter().map(|(_, d)| d).collect()
}

/// [`grouped_nms`] carrying an index (e.g. the crop a detection came from).
pub fn grouped_nms_indexed(mut cands: Vec<(usize, Detection)>, iou: f32) -> Vec<(usize, Detection)> {
    cands.sort_by(|a, b| b.1.conf.partial_cmp(&a.1.conf).unwrap_or(std::cmp::Ordering::Equal));
    let group = |d: &Detection| if is_plate_class(d.class_id, &d.label) { 0u8 } else { 1u8 };
    let mut keep: Vec<(usize, Detection)> = Vec::new();
    let mut per_group = [0usize; 2];
    for (i, d) in cands {
        let g = group(&d);
        if per_group[g as usize] >= 300 {
            continue;
        }
        let dup = keep.iter().any(|(_, k)| {
            group(k) == g
                && (k.bbox.iou(&d.bbox) > iou
                    || (g == 0 && d.bbox.inside_frac(&k.bbox) >= PLATE_CONTAINED && k.bbox.area() <= PLATE_DUP_AREA * d.bbox.area()))
        });
        if dup {
            continue;
        }
        per_group[g as usize] += 1;
        keep.push((i, d));
    }
    keep
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::imageops::mosaic_grid;

    #[test]
    fn parses_names() {
        assert_eq!(parse_names("{0: 'plate', 1: 'vehicle'}"), vec!["plate", "vehicle"]);
        let coco = parse_names("{0: 'person', 1: 'bicycle', 9: 'traffic light'}");
        assert_eq!(coco.len(), 10);
        assert_eq!(coco[9], "traffic light");
        assert!(parse_names("").is_empty());
    }

    #[test]
    fn nms_groups_plates_and_vehicles() {
        let d = |x: f32, c: f32, l: &str| Detection { bbox: BBox::new(x, 0.0, x + 100.0, 100.0), conf: c, class_id: 0, label: l.into() };
        let out = grouped_nms(vec![d(0.0, 0.9, "car"), d(5.0, 0.8, "tempo"), d(0.0, 0.7, "plate"), d(300.0, 0.6, "car")], 0.5);
        let labels: Vec<_> = out.iter().map(|d| d.label.as_str()).collect();
        assert_eq!(labels, vec!["car", "plate", "car"]);
    }

    #[test]
    fn nms_drops_plate_inside_plate_but_not_vehicle_inside_vehicle() {
        let b = |x1: f32, y1: f32, x2: f32, y2: f32, c: f32, l: &str| Detection { bbox: BBox::new(x1, y1, x2, y2), conf: c, class_id: 0, label: l.into() };
        // left half of a plate (IoU 0.5 < 0.6 but fully inside) is a duplicate
        let out = grouped_nms(vec![b(0.0, 0.0, 100.0, 30.0, 0.9, "plate"), b(0.0, 0.0, 50.0, 30.0, 0.5, "plate")], 0.6);
        assert_eq!(out.len(), 1);
        // a motorcycle in front of a bus is kept
        let out = grouped_nms(vec![b(0.0, 0.0, 400.0, 300.0, 0.9, "bus"), b(100.0, 100.0, 160.0, 250.0, 0.8, "motorcycle")], 0.45);
        assert_eq!(out.len(), 2);
    }

    #[test]
    fn mosaic_cells_map_back_to_frame() {
        assert_eq!((mosaic_grid(1), mosaic_grid(2), mosaic_grid(4), mosaic_grid(5), mosaic_grid(9), mosaic_grid(10)), (1, 2, 2, 3, 3, 4));
        // region 200x100 at (1000, 500) drawn into a 2x2 grid cell at (320, 0), scale 1.5
        let cell = MosaicCell { region: BBox::new(1000.0, 500.0, 1200.0, 600.0), x0: 320.0, y0: 0.0, w: 300.0, h: 150.0 };
        let other = MosaicCell { region: BBox::new(0.0, 0.0, 100.0, 100.0), x0: 0.0, y0: 0.0, w: 316.0, h: 316.0 };
        let cells = [other, cell];
        let frame = BBox::new(0.0, 0.0, 1920.0, 1080.0);
        // plate at input (470, 60)-(530, 75) -> frame (1100, 540)-(1140, 550)
        let (k, b, cut) = map_to_cell(&cells, [470.0, 60.0, 530.0, 75.0], &frame).expect("mapped");
        assert_eq!(k, 1);
        assert!(!cut);
        assert!((b.x1 - 1100.0).abs() < 1e-3 && (b.y1 - 540.0).abs() < 1e-3, "{b:?}");
        assert!((b.x2 - 1140.0).abs() < 1e-3 && (b.y2 - 550.0).abs() < 1e-3, "{b:?}");
        // a box straddling the two cells is dropped
        assert!(map_to_cell(&cells, [280.0, 50.0, 360.0, 70.0], &frame).is_none());
        // a box in the padding below the cell content is dropped
        assert!(map_to_cell(&cells, [400.0, 200.0, 450.0, 220.0], &frame).is_none());
        // touching the crop's left edge (x = 1000 is inside the frame) -> cut
        let (_, _, cut) = map_to_cell(&cells, [320.5, 60.0, 360.0, 75.0], &frame).expect("mapped");
        assert!(cut);
        // the same box is not cut when the crop's left edge is the ROI/frame edge
        let roi = BBox::new(1000.0, 0.0, 1920.0, 1080.0);
        let (_, _, cut) = map_to_cell(&cells, [320.5, 60.0, 360.0, 75.0], &roi).expect("mapped");
        assert!(!cut);
    }

    #[test]
    fn plate_class_names() {
        assert!(is_plate_class(0, "plate") && is_plate_class(3, "License_Plate") && is_plate_class(1, "number plate"));
        assert!(is_plate_class(0, "0") && is_plate_class(0, ""));
        assert!(!is_plate_class(1, "1") && !is_plate_class(0, "car") && !is_plate_class(0, "vehicle"));
    }

    #[test]
    fn containment_only_drops_near_duplicates() {
        let b = |x1: f32, y1: f32, x2: f32, y2: f32, c: f32| Detection { bbox: BBox::new(x1, y1, x2, y2), conf: c, class_id: 0, label: "plate".into() };
        // a strong grille-sized false box (6x the plate's area) must not delete the plate inside it
        let out = grouped_nms(vec![b(0.0, 0.0, 300.0, 60.0, 0.9), b(100.0, 20.0, 200.0, 50.0, 0.6)], 0.45);
        assert_eq!(out.len(), 2);
    }

    #[test]
    fn planner_keeps_full_frame_scale() {
        // 1920x1080 frame, 640 input: the full-frame letterbox scale is 1/3
        let s_ff = 640.0 / 1920.0;
        let far = BBox::new(0.0, 0.0, 150.0, 120.0); // small far car: fits a 3x3 cell enlarged
        let mid = BBox::new(0.0, 0.0, 800.0, 560.0); // fits 2x2 (316 px cell) but not 3x3 at 1/3
        let near = BBox::new(0.0, 0.0, 1500.0, 1000.0); // fits no cell at 1/3 -> full-frame pass
        let regs = vec![near, mid, far, far, far, far, far, far];
        let plan = plan_regions(&regs, 640, 640, 3, 3.0, s_ff);
        assert_eq!(plan.big, vec![0]);
        // run 1: the 2x2 region plus three 3x3-capable ones (they only get bigger); run 2: the rest
        assert_eq!(plan.runs, vec![vec![1, 2, 3, 4], vec![5, 6, 7]]);
        for run in &plan.runs {
            let g = crate::imageops::mosaic_grid(run.len());
            for &i in run {
                assert!(cell_scale(&regs[i], g, 640, 640, 3.0) >= s_ff * 0.999, "region {i} drawn below full-frame scale");
            }
        }
        // one run per vehicle when crops_per_run = 1
        let plan = plan_regions(&regs, 640, 640, 1, 3.0, s_ff);
        assert_eq!(plan.runs.len(), regs.len());
        assert!(plan.big.is_empty());
    }

    #[test]
    fn cut_box_dropped_only_when_seen_whole_elsewhere() {
        let d = |x1: f32, x2: f32| Detection { bbox: BBox::new(x1, 0.0, x2, 20.0), conf: 0.9, class_id: 0, label: "plate".into() };
        // region 1 cut the plate (100..150 of 100..200), region 0 saw it whole
        let out = drop_cut_duplicates(vec![(1, d(100.0, 150.0), true), (0, d(100.0, 200.0), false)]);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].0, 0);
        // no whole view anywhere: the cut box is kept
        let out = drop_cut_duplicates(vec![(1, d(100.0, 150.0), true)]);
        assert_eq!(out.len(), 1);
    }
}
