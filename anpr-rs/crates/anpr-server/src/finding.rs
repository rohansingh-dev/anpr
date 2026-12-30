//! One vehicle in one picture, the way the API reports it: the same small object in
//! `/v1/detect` and `/v1/live`.

use anpr_core::imageops::{annotate, annotate_below};
use anpr_core::scene::{BoxDict, ScenePlate, SceneVehicle};
use anpr_core::{BBox, ReadStatus, RgbImage, Scene};
use serde::Serialize;

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Finding {
    pub plate: Option<String>,
    /// Single picture: `read`, `uncertain`, `unreadable`, `none` (and `ocr_disabled` when the
    /// caller switched reading off). Running video: `confirmed`, `reading`, `none`.
    pub status: &'static str,
    pub confidence: Option<f32>,
    pub state: Option<String>,
    pub state_name: Option<&'static str>,
    pub plate_box: Option<[i32; 4]>,
    pub vehicle: String,
    pub vehicle_confidence: Option<f32>,
    pub color: Option<String>,
    pub vehicle_box: Option<[i32; 4]>,
    /// Running video only: the same number is the same vehicle in the next pictures.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub track_id: Option<u64>,
}

/// Three decimals are plenty for a confidence.
pub fn short(v: f32) -> f32 {
    (v * 1000.0).round() / 1000.0
}

/// Whole pixels inside the picture.
pub fn pixels(b: &BBox, width: u32, height: u32) -> [i32; 4] {
    let c = b.clamp(width as f32, height as f32);
    [c.x1.round() as i32, c.y1.round() as i32, c.x2.round() as i32, c.y2.round() as i32]
}

fn box_of(b: &BoxDict) -> [i32; 4] {
    [b.x1, b.y1, b.x2, b.y2]
}

fn status_of(p: &ScenePlate) -> &'static str {
    match p.read_status {
        ReadStatus::Read => "read",
        ReadStatus::Uncertain => "uncertain",
        ReadStatus::Unreadable => "unreadable",
        ReadStatus::NotAPlate => "none",
        ReadStatus::OcrDisabled => "ocr_disabled",
    }
}

fn from_vehicle(v: &SceneVehicle, plate: Option<&ScenePlate>) -> Finding {
    let plate = plate.filter(|p| p.read_status != ReadStatus::NotAPlate);
    let info = plate.and_then(|p| p.plate_text.as_deref()).map(anpr_plate::parse);
    Finding {
        plate: plate.and_then(|p| p.plate_text.clone()),
        status: plate.map_or("none", status_of),
        confidence: plate.and_then(|p| p.ocr_conf).map(short),
        state: info.as_ref().and_then(|i| i.state_code.clone()),
        state_name: info.as_ref().and_then(|i| i.state_name),
        plate_box: plate.map(|p| box_of(&p.plate_bbox)),
        vehicle: v.vehicle_type.clone(),
        vehicle_confidence: v.vehicle_type_conf.or(v.vehicle_conf).map(short),
        color: Some(v.vehicle_color_name.clone()).filter(|c| c != "unknown"),
        vehicle_box: v.vehicle_bbox.as_ref().map(box_of),
        track_id: None,
    }
}

/// The vehicles of a single picture. A vehicle with a second plate that could be read (a
/// second vehicle hidden behind the first one's box) is listed once per plate, so that no
/// number gets lost.
pub fn from_scene(scene: &Scene) -> Vec<Finding> {
    let mut out = Vec::with_capacity(scene.vehicles.len());
    for v in &scene.vehicles {
        out.push(from_vehicle(v, v.plate.as_ref()));
        out.extend(v.plates.iter().skip(1).filter(|p| p.read_status == ReadStatus::Read).map(|p| from_vehicle(v, Some(p))));
    }
    out
}

/// The number as shown on a label: a `?` marks one that is not sure.
fn shown(f: &Finding) -> Option<String> {
    let sure = matches!(f.status, "confirmed" | "read");
    f.plate.as_ref().map(|t| if sure { t.clone() } else { format!("{t}?") })
}

/// `#12 CAR`, and `#12 HR55BG2169` on its plate: the same number is the same vehicle. While
/// the plate box is not seen, the vehicle's label carries the number.
fn labels(f: &Finding) -> (String, String) {
    let id = f.track_id.map(|t| format!("#{t} ")).unwrap_or_default();
    let color = f.color.as_ref().map(|c| format!("{c} ")).unwrap_or_default();
    let mut vehicle = format!("{id}{color}{}", f.vehicle).replace('_', " ").to_uppercase();
    let number = shown(f);
    if let (None, Some(n)) = (&f.plate_box, &number) {
        vehicle = format!("{vehicle} {n}");
    }
    (vehicle, format!("{id}{}", number.unwrap_or_else(|| "PLATE".into())))
}

/// Draws the boxes: vehicles orange with the label above, plates green when they can be
/// used, else yellow, with the label below (so it does not cover a vehicle's label).
pub fn draw(img: &mut RgbImage, findings: &[Finding]) {
    let bbox = |b: &[i32; 4]| BBox::new(b[0] as f32, b[1] as f32, b[2] as f32, b[3] as f32);
    for f in findings {
        if let Some(b) = &f.vehicle_box {
            annotate(img, &bbox(b), &labels(f).0, [255, 170, 0]);
        }
    }
    for f in findings {
        if let Some(b) = &f.plate_box {
            let sure = matches!(f.status, "confirmed" | "read");
            annotate_below(img, &bbox(b), &labels(f).1, if sure { [0, 220, 0] } else { [255, 210, 0] });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn boxes_are_whole_pixels_inside_the_picture() {
        assert_eq!(pixels(&BBox::new(-3.2, 10.4, 99.7, 250.0), 100, 200), [0, 10, 100, 200]);
    }

    #[test]
    fn vehicle_and_plate_share_the_track_number() {
        let mut f = Finding {
            plate: Some("HR55BG2169".into()),
            status: "confirmed",
            confidence: None,
            state: None,
            state_name: None,
            plate_box: Some([1, 2, 3, 4]),
            vehicle: "auto_rickshaw".into(),
            vehicle_confidence: None,
            color: Some("green".into()),
            vehicle_box: Some([0, 0, 9, 9]),
            track_id: Some(12),
        };
        assert_eq!(labels(&f), ("#12 GREEN AUTO RICKSHAW".into(), "#12 HR55BG2169".into()));
        (f.plate_box, f.status) = (None, "reading");
        assert_eq!(labels(&f).0, "#12 GREEN AUTO RICKSHAW HR55BG2169?");
        f.plate_box = Some([1, 2, 3, 4]);
        assert_eq!(labels(&f), ("#12 GREEN AUTO RICKSHAW".into(), "#12 HR55BG2169?".into()));
        (f.plate, f.track_id) = (None, None);
        assert_eq!(labels(&f), ("GREEN AUTO RICKSHAW".into(), "PLATE".into()));
    }

    #[test]
    fn track_number_is_left_out_of_single_pictures() {
        let f = Finding {
            plate: Some("KA05MN1234".into()),
            status: "read",
            confidence: Some(short(0.97345)),
            state: Some("KA".into()),
            state_name: Some("Karnataka"),
            plate_box: Some([1, 2, 3, 4]),
            vehicle: "car".into(),
            vehicle_confidence: Some(0.9),
            color: None,
            vehicle_box: None,
            track_id: None,
        };
        let text = serde_json::to_string(&f).unwrap();
        assert_eq!(
            text,
            r#"{"plate":"KA05MN1234","status":"read","confidence":0.973,"state":"KA","state_name":"Karnataka","plate_box":[1,2,3,4],"vehicle":"car","vehicle_confidence":0.9,"color":null,"vehicle_box":null}"#
        );
        assert!(serde_json::to_string(&Finding { track_id: Some(7), ..f }).unwrap().ends_with(r#""track_id":7}"#));
    }
}
