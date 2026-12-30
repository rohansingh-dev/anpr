//! Public data types: detector input, OCR reads, configuration, per-frame association and
//! the emitted vehicle event.

use anpr_plate::VoteResult;
use serde::{Deserialize, Serialize};

use crate::geometry::BBox;

/// Track id given to a detection the tracker ignored: a non-finite or degenerate box, a
/// confidence below [`TrackerConfig::low_conf`], a low-confidence detection that continued
/// no track, or the per-frame / per-camera capacity was exhausted. Real ids start at 1.
pub const NO_TRACK: u64 = 0;

/// One vehicle detection in a frame.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VehicleDet {
    /// Vehicle box in original frame pixels.
    pub bbox: BBox,
    /// Detector confidence in `0..=1` (values outside are clamped, NaN counts as 0).
    pub conf: f32,
    /// Vehicle class (`car`, `motorcycle`, `auto_rickshaw`, ...). Empty or `unknown` adds
    /// nothing to the class vote.
    pub class_name: String,
    /// Confidence of `class_name` in `0..=1`; the weight of this frame's class vote.
    pub class_conf: f32,
    /// Colour name and confidence when the caller classified it for this frame.
    pub color: Option<(String, f32)>,
}

/// One plate detection in a frame.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlateDet {
    /// Plate box in original frame pixels.
    pub bbox: BBox,
    /// Detector confidence in `0..=1`.
    pub conf: f32,
    /// OCR-worthiness in `0..=1` (sharpness x size); higher = better OCR odds.
    pub quality: f32,
    /// Index into this frame's vehicles of the vehicle containing the plate (containment
    /// link made by the caller). Out-of-range indices are treated as no link.
    pub vehicle: Option<usize>,
}

/// One OCR read of a planned plate crop.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlateRead {
    /// OCR text; normalised (uppercase A-Z0-9) by the tracker.
    pub text: String,
    /// OCR confidence in `0..=1`.
    pub conf: f32,
    /// The caller accepted the read (format-valid and above its own confidence gate).
    /// Only accepted reads can make a track confident.
    pub valid: bool,
}

/// Tracker settings. Every field has a default, so a partial TOML/JSON table works.
///
/// Times are milliseconds. [`Tracker::new`](crate::Tracker::new) applies
/// [`sanitized`](Self::sanitized), so out-of-range values never cause misbehaviour.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TrackerConfig {
    /// A detection whose IoU with a track's predicted box reaches this always passes the
    /// association gate (`0.25`). Detections with less overlap can still match through the
    /// centre-distance gate, which widens with the time since the track was last seen.
    pub iou_match: f32,
    /// Detections below this confidence are ignored. Detections between `low_conf` and
    /// [`high_conf`](Self::high_conf) only take part in the second, ByteTrack-style
    /// association pass: they can continue a track but never start one (`0.15`).
    pub low_conf: f32,
    /// A track ends once it has been unseen for longer than this (`1500`) and was missed
    /// in at least [`min_missed_frames`](Self::min_missed_frames) analysed frames (one is
    /// enough once its predicted box has left the view), or has been unseen for four
    /// times this long whatever was analysed (a stalled camera).
    pub max_missed_ms: i64,
    /// Frames a track must be seen in before it may emit (`2`). A track that ends with a
    /// confident plate vote emits even with fewer hits.
    pub min_hits: u32,
    /// OCR attempts per track, including attempts that produced no text (`4`).
    pub max_ocr_per_track: u32,
    /// Plates below this quality are never planned for OCR (`0.15`).
    pub min_plate_quality: f32,
    /// A track's vote is confident (early emit, no more OCR) when it is format-valid,
    /// scores at least this and either has support `>= 2` with at least two accepted reads
    /// of exactly the voted plate, or contains such a read with conf `>=`
    /// [`single_read_conf`](Self::single_read_conf) (`0.85`). Reads the caller did not
    /// accept ([`PlateRead::valid`] false) vote but never confirm.
    ///
    /// Only reads made while the plate was reported under the track's own id in
    /// [`FrameAssoc`] count for this: reads that came with a merged track
    /// ([`FrameAssoc::merged`]) or the read that split a track off
    /// ([`Tracker::last_splits`](crate::Tracker::last_splits)) still enter the vote, but
    /// the early event waits for the track's own reads. A caller that keeps per-track
    /// read logs keyed by `FrameAssoc` ids therefore holds the confirming reads when the
    /// early event arrives.
    pub confident_score: f32,
    /// Duplicate suppression window (`30000`; 0 disables all suppression).
    ///
    /// An event is suppressed when an event with the same plate text was emitted on this
    /// camera and that vehicle was last seen at most this long ago.
    ///
    /// A track that *started* where an emitted vehicle was last seen, at most this long
    /// after that sighting (first box overlapping that last box, linear size within
    /// 1.25 times), continues that vehicle (a vehicle stopped at a barrier, a broken
    /// track, a parked vehicle re-tracked after `max_track_age_ms`). Its event is also
    /// suppressed when its plate is within OCR distance 1 (one wrong character) of the
    /// earlier one, unless it brings a format-valid plate where the earlier event had an
    /// invalid one; or when it has no plate at all, the same vehicle class (or an
    /// unknown one) and started at most `max(4 x max_missed_ms, 5 s)` after that
    /// sighting. A track that brings a plate where the earlier event had none is always
    /// reported.
    pub dedupe_window_ms: i64,
    /// Tracks older than this are closed (`120000`; 0 disables), the oldest first and at
    /// most one per analysed frame. A closed track emits its event now (reason `MaxAge`)
    /// unless it already emitted. A vehicle still in view then continues as a new track:
    /// its event is suppressed as a duplicate (see
    /// [`dedupe_window_ms`](Self::dedupe_window_ms)) unless it brings a plate the earlier
    /// event lacked, so a parked vehicle is reported once, and a plate that only becomes
    /// readable late is still reported.
    pub max_track_age_ms: i64,
    /// Vehicles that never got a plate read still emit an event (plate `None`) (`true`).
    pub emit_without_plate: bool,
    /// Plate-less events need the vehicle's largest box to cover at least this fraction of
    /// the frame (`0.0`).
    pub min_vehicle_area_frac: f32,
    /// Detections at or above this confidence take part in the first association pass and
    /// may start tracks (`0.30`; keep it at or below the detector thresholds unless the
    /// detector also forwards low-confidence boxes).
    pub high_conf: f32,
    /// Analysed frames a track must be missed in before it can end on `max_missed_ms`
    /// (`2`). Motion-gated cameras analyse a parked scene only every few seconds; this
    /// keeps a stationary vehicle's track alive between such frames.
    pub min_missed_frames: u32,
    /// A single accepted read at or above this confidence can make a vote confident
    /// (`0.97`).
    pub single_read_conf: f32,
    /// While a track that is not confident has fewer than two accepted reads of its own
    /// agreeing with its vote (see [`confident_score`](Self::confident_score)), its plate
    /// may be read again at comparable (not better) quality once this long after the
    /// previous attempt, within the OCR budget, to get the second read a confident vote
    /// needs (`1000`; 0 disables).
    /// Without it a vehicle standing at a barrier, whose crop never gets better, is read
    /// only once and can never be confirmed.
    pub reread_interval_ms: i64,
    /// Identity checking (`0`, the default, turns it off).
    ///
    /// When on, a track with an established plate (emitted, confident, or two agreeing
    /// accepted reads) has its plate read again, outside `max_ocr_per_track`, at most
    /// once per this interval. Every agreeing check doubles the interval (up to 16 times
    /// it) until the track is picked up again after missed frames, and at most one check
    /// is planned per frame (the most overdue), so parked vehicles cost little OCR.
    ///
    /// An accepted, confident read of a clearly different plate (at least three OCR edits
    /// away) on such a track means it jumped to another vehicle: that vehicle continues as
    /// a new track holding the read, and the old track ends.
    /// [`Tracker::add_reads`](crate::Tracker::add_reads) then returns the new id, which
    /// the frame's [`FrameAssoc`] does not contain, and
    /// [`Tracker::last_splits`](crate::Tracker::last_splits) tells which plate moved from
    /// which id to which. The new track becomes confident only on reads made after the
    /// split.
    pub verify_interval_ms: i64,
    /// A vehicle seen in fewer than `min_hits` frames still emits when it ends if its type
    /// confidence is at least this (`0.6`): fast vehicles cross the view in one or two
    /// frames. Above 1.0 turns it off.
    pub single_hit_conf: f32,
    /// A vehicle without a plate is reported only when its type confidence is at least this
    /// and it was fully in view or seen for a second; `0` (the default) reports all. Keeps
    /// wheels, lights and people that were briefly taken for a vehicle out of the events.
    pub no_plate_conf: f32,
}

impl Default for TrackerConfig {
    fn default() -> Self {
        Self {
            iou_match: 0.25,
            low_conf: 0.15,
            max_missed_ms: 1500,
            min_hits: 2,
            max_ocr_per_track: 4,
            min_plate_quality: 0.15,
            confident_score: 0.85,
            dedupe_window_ms: 30_000,
            max_track_age_ms: 120_000,
            emit_without_plate: true,
            min_vehicle_area_frac: 0.0,
            high_conf: 0.30,
            min_missed_frames: 2,
            single_read_conf: 0.97,
            reread_interval_ms: 1000,
            verify_interval_ms: 0,
            single_hit_conf: 0.6,
            no_plate_conf: 0.0,
        }
    }
}

/// Longest duration setting honoured (one week); longer values are clamped.
const MAX_DURATION_MS: i64 = 7 * 24 * 3600 * 1000;
/// Largest OCR budget per track honoured.
const MAX_OCR_BUDGET: u32 = 64;

impl TrackerConfig {
    /// A copy with every value forced into its valid range: fractions and scores into
    /// `0..=1` (non-finite values take the default), durations into `0..=7 days`,
    /// `iou_match >= 0.01`, `min_hits >= 1`, `high_conf >= low_conf`, OCR budget `<= 64`.
    #[must_use]
    pub fn sanitized(&self) -> Self {
        let d = Self::default();
        let unit = |v: f32, default: f32| if v.is_finite() { v.clamp(0.0, 1.0) } else { default };
        let ms = |v: i64| v.clamp(0, MAX_DURATION_MS);
        let low_conf = unit(self.low_conf, d.low_conf);
        Self {
            iou_match: unit(self.iou_match, d.iou_match).max(0.01),
            low_conf,
            max_missed_ms: ms(self.max_missed_ms),
            min_hits: self.min_hits.max(1),
            max_ocr_per_track: self.max_ocr_per_track.min(MAX_OCR_BUDGET),
            min_plate_quality: unit(self.min_plate_quality, d.min_plate_quality),
            confident_score: unit(self.confident_score, d.confident_score),
            dedupe_window_ms: ms(self.dedupe_window_ms),
            max_track_age_ms: ms(self.max_track_age_ms),
            emit_without_plate: self.emit_without_plate,
            min_vehicle_area_frac: unit(self.min_vehicle_area_frac, d.min_vehicle_area_frac),
            high_conf: unit(self.high_conf, d.high_conf).max(low_conf),
            min_missed_frames: self.min_missed_frames,
            single_read_conf: unit(self.single_read_conf, d.single_read_conf),
            reread_interval_ms: ms(self.reread_interval_ms),
            verify_interval_ms: ms(self.verify_interval_ms),
            // above 1 = off (no confidence reaches it)
            single_hit_conf: if self.single_hit_conf.is_finite() { self.single_hit_conf.clamp(0.0, 1.01) } else { d.single_hit_conf },
            no_plate_conf: unit(self.no_plate_conf, d.no_plate_conf),
        }
    }

    /// Checks every value; `Err` lists the problems (one per line). The tracker itself
    /// never fails on a bad config (it uses [`sanitized`](Self::sanitized)); this is for
    /// configuration checks that should tell the operator.
    pub fn validate(&self) -> Result<(), String> {
        let mut problems: Vec<String> = Vec::new();
        let mut unit = |name: &str, v: f32| {
            if !(v.is_finite() && (0.0..=1.0).contains(&v)) {
                problems.push(format!("{name} must be within 0..=1 (got {v})"));
            }
        };
        unit("iou_match", self.iou_match);
        unit("low_conf", self.low_conf);
        unit("high_conf", self.high_conf);
        unit("min_plate_quality", self.min_plate_quality);
        unit("confident_score", self.confident_score);
        unit("single_read_conf", self.single_read_conf);
        unit("min_vehicle_area_frac", self.min_vehicle_area_frac);
        unit("no_plate_conf", self.no_plate_conf);
        let durations = [
            ("max_missed_ms", self.max_missed_ms),
            ("dedupe_window_ms", self.dedupe_window_ms),
            ("max_track_age_ms", self.max_track_age_ms),
            ("reread_interval_ms", self.reread_interval_ms),
            ("verify_interval_ms", self.verify_interval_ms),
        ];
        for (name, v) in durations {
            if !(0..=MAX_DURATION_MS).contains(&v) {
                problems.push(format!("{name} must be within 0..={MAX_DURATION_MS} ms (got {v})"));
            }
        }
        if self.min_hits == 0 {
            problems.push("min_hits must be at least 1".to_owned());
        }
        if self.max_ocr_per_track > MAX_OCR_BUDGET {
            problems.push(format!("max_ocr_per_track must be at most {MAX_OCR_BUDGET}"));
        }
        if self.high_conf < self.low_conf {
            problems.push(format!(
                "high_conf ({}) must not be below low_conf ({})",
                self.high_conf, self.low_conf
            ));
        }
        if problems.is_empty() { Ok(()) } else { Err(problems.join("\n")) }
    }
}

/// Outcome of [`Tracker::update`](crate::Tracker::update) for one frame.
///
/// Fields beyond the first three are additions to the interface contract; build values
/// with `..FrameAssoc::default()` so that further additions do not break the code.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct FrameAssoc {
    /// Track id per input vehicle detection (same order and length; [`NO_TRACK`] when the
    /// detection was ignored).
    pub vehicle_tracks: Vec<u64>,
    /// Track id per input plate detection (same order and length; [`NO_TRACK`] when the
    /// detection was ignored).
    pub plate_tracks: Vec<u64>,
    /// Tracks whose best evidence frame is now THIS frame (largest vehicle box so far, for
    /// tracks without a plate read yet). Keep this frame for them.
    pub evidence_improved: Vec<u64>,
    /// Tracks whose best photo of the vehicle is now THIS frame (the whole vehicle in view
    /// first, then its plate visible, then size). Keep this frame for them as well.
    pub photo_improved: Vec<u64>,
    /// `(absorbed, survivor)`: a plate-only track was linked to a vehicle track in this
    /// frame and merged; the absorbed id never emits. Lets callers move per-track state.
    pub merged: Vec<(u64, u64)>,
    /// Sequence number of the frame (1, 2, ...). [`Tracker::add_reads`](crate::Tracker::add_reads)
    /// uses it to recognise the frame the association belongs to.
    pub frame_seq: u64,
}

/// A track split made by [`Tracker::add_reads`](crate::Tracker::add_reads) (identity
/// checking, see [`TrackerConfig::verify_interval_ms`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TrackSplit {
    /// Index into the frame's plates of the read showing that the track had jumped to
    /// another vehicle.
    pub plate_index: usize,
    /// Id the frame's [`FrameAssoc`] gave that plate: the track that followed the vehicle
    /// until now. It ends without taking the read.
    pub from: u64,
    /// The new track that continues with the vehicle; it holds the read.
    pub to: u64,
}

/// What is known so far about a track that is still followed, for labels on a running
/// picture (see [`Tracker::view`](crate::Tracker::view)).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrackView<'a> {
    /// Vote over the plate reads so far; it can still change until `confident` is set.
    pub plate: Option<&'a VoteResult>,
    /// The vote is settled: no further OCR is planned for this track.
    pub confident: bool,
    /// The track has given its event, or was recognised as a vehicle reported before.
    pub reported: bool,
    /// Confidence-weighted majority class so far, with its confidence.
    pub vehicle_class: Option<(&'a str, f32)>,
}

/// Direction of travel over the whole track.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum Direction {
    /// Towards the camera: the box grows (or moves down the image).
    Approaching,
    /// Away from the camera: the box shrinks (or moves up the image).
    Receding,
    /// Across the image, left to right.
    LeftToRight,
    /// Across the image, right to left.
    RightToLeft,
    /// Seen for at least three seconds without moving.
    Stationary,
    /// Not enough observations to tell: the track has not moved measurably yet (for
    /// example an early event emitted a few frames into its track) and is too short to
    /// call stationary. The default.
    #[default]
    Unknown,
}

/// Why an event was emitted.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum EmitReason {
    /// The plate vote became confident while the vehicle was still in view.
    Confident,
    /// The track ended (vehicle left or was lost). The default.
    #[default]
    TrackEnded,
    /// The track reached `max_track_age_ms` and was closed (e.g. a parked vehicle).
    MaxAge,
    /// [`Tracker::flush`](crate::Tracker::flush) (camera stopped).
    Flush,
}

/// The single event of one vehicle (track).
///
/// Fields from `hits` on are additions to the interface contract; they deserialise to
/// their defaults when absent. Code that builds events itself (tests, replays) should
/// end the struct literal with `..VehicleEvent::default()` so that further additions do
/// not break it.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct VehicleEvent {
    /// Track id (unique per [`Tracker`](crate::Tracker)).
    pub track_id: u64,
    /// Timestamp of the first frame the track was seen in.
    pub first_seen_ms: i64,
    /// Timestamp of the last frame the track was seen in (before emission).
    pub last_seen_ms: i64,
    /// Confidence-weighted vote over the track's plate reads; `None` when nothing was read.
    pub plate: Option<VoteResult>,
    /// Every read `(normalised text, OCR confidence)` in arrival order.
    pub plate_reads: Vec<(String, f32)>,
    /// Confidence-weighted majority class over the frames; `"unknown"` if none.
    pub vehicle_class: String,
    /// Confidence of `vehicle_class`: its summed class confidence divided by the number of
    /// vehicle observations, in `0..=1`.
    pub vehicle_class_conf: f32,
    /// Confidence-weighted majority colour with its confidence, when colours were given.
    pub color: Option<(String, f32)>,
    /// Timestamp of the evidence frame: the frame of the best plate read
    /// (quality x confidence) when the whole vehicle is in it, else the best photo.
    pub best_ts_ms: i64,
    /// Vehicle box in the evidence frame.
    pub vehicle_bbox: Option<BBox>,
    /// Plate box in the evidence frame.
    pub plate_bbox: Option<BBox>,
    /// Direction of travel.
    pub direction: Direction,
    /// Why the event was emitted now.
    pub reason: EmitReason,
    /// Frames the track was seen in.
    #[serde(default)]
    pub hits: u32,
    /// OCR attempts spent on the track (reads plus attempts without text).
    #[serde(default)]
    pub ocr_attempts: u32,
    /// Ids of tracks merged into this one (see [`FrameAssoc::merged`]).
    #[serde(default)]
    pub merged_tracks: Vec<u64>,
    /// Whether the caller accepted each read: `plate_reads_accepted[i]` is the
    /// [`PlateRead::valid`] flag of `plate_reads[i]` (same length and order). With it the
    /// support of the plate can be counted from the event alone.
    #[serde(default)]
    pub plate_reads_accepted: Vec<bool>,
    /// The evidence frame is the one kept for [`FrameAssoc::photo_improved`], not the one
    /// for [`FrameAssoc::evidence_improved`].
    #[serde(default)]
    pub is_photo: bool,
    /// The whole vehicle is inside the evidence frame.
    #[serde(default)]
    pub whole_vehicle: bool,
    /// Plate box of the best read, in the frame of [`FrameAssoc::evidence_improved`], when
    /// that is not the evidence frame.
    #[serde(default)]
    pub read_plate_bbox: Option<BBox>,
}

/// Why a track ended without an event of its own (see [`Tracker::take_skipped`](crate::Tracker::take_skipped)).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SkipReason {
    /// The same vehicle as the event of this track.
    Repeat(u64),
    /// It did not qualify: a plate box without a vehicle or read, or a vehicle that
    /// `min_hits`, `single_hit_conf`, `no_plate_conf` or `min_vehicle_area_frac` leaves out.
    Unqualified,
}

/// Counters since the tracker was created.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct TrackerStats {
    /// Frames passed to [`Tracker::update`](crate::Tracker::update).
    pub frames: u64,
    /// Tracks started.
    pub tracks_created: u64,
    /// Plate-only tracks merged into vehicle tracks.
    pub tracks_merged: u64,
    /// Tracks split because a read showed they had jumped to another vehicle.
    pub tracks_split: u64,
    /// Tracks closed because they reached `max_track_age_ms`.
    pub tracks_aged_out: u64,
    /// Tracks that ended without qualifying for an event (too few hits, plate-only
    /// without a read, filtered no-plate vehicle).
    pub tracks_discarded: u64,
    /// Events emitted.
    pub events_emitted: u64,
    /// Events suppressed as duplicates (dedupe window).
    pub events_suppressed: u64,
    /// Events dropped because more than the pending limit accumulated without
    /// [`Tracker::take_events`](crate::Tracker::take_events) being called.
    pub events_dropped: u64,
    /// OCR reads with text that were added to a vote.
    pub ocr_reads: u64,
    /// Planned or fed OCR attempts that produced no text.
    pub ocr_failures: u64,
    /// OCR attempts (with or without text) on tracks that were only due an identity check
    /// (see [`TrackerConfig::verify_interval_ms`]).
    pub identity_checks: u64,
    /// Detections given [`NO_TRACK`].
    pub detections_ignored: u64,
}
