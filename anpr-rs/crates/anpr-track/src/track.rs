//! State of one tracked vehicle (or plate-only object) and what it accumulates: motion,
//! class and colour votes, OCR reads with their vote, evidence and path.

use anpr_plate::{VoteResult, WeightedRead, format_correct, weighted_vote};

use crate::{
    direction::{self, Path},
    geometry::BBox,
    motion::Kinematics,
    types::{Direction, EmitReason, TrackerConfig, VehicleEvent},
};

/// Distinct labels kept per vote (class names / colours); further labels are ignored.
const MAX_LABELS: usize = 8;
/// Longest label kept (bytes, cut at a character boundary).
const MAX_LABEL_LEN: usize = 32;
/// Weight floor so that a zero-confidence observation still counts as a vote.
const MIN_LABEL_WEIGHT: f32 = 1e-3;
/// Reads kept per track; when full, the weakest read (conf x quality) makes room.
pub(crate) const MAX_READS: usize = 16;
/// Merged track ids remembered per track.
const MAX_MERGED_IDS: usize = 32;

/// Clamps to `0..=1`, mapping NaN to 0.
pub(crate) fn unit(x: f32) -> f32 {
    if x.is_nan() { 0.0 } else { x.clamp(0.0, 1.0) }
}

/// `s` cut to at most `max` bytes at a character boundary.
fn truncated(s: &str, max: usize) -> &str {
    if s.len() <= max {
        return s;
    }
    let mut end = max;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    s.get(..end).unwrap_or("")
}

/// Confidence-weighted label vote (vehicle class, colour).
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct Votes {
    entries: Vec<(String, f32)>,
    observations: u32,
}

impl Votes {
    /// One observation of `label` with confidence `conf`. Empty and `unknown` labels count
    /// as observations without a vote, which lowers the winner's confidence.
    pub(crate) fn observe(&mut self, label: &str, conf: f32) {
        self.observations = self.observations.saturating_add(1);
        let label = truncated(label.trim(), MAX_LABEL_LEN);
        if label.is_empty() || label.eq_ignore_ascii_case("unknown") {
            return;
        }
        self.add(label, unit(conf).max(MIN_LABEL_WEIGHT));
    }

    fn add(&mut self, label: &str, weight: f32) {
        if let Some(entry) = self.entries.iter_mut().find(|e| e.0 == label) {
            entry.1 += weight;
        } else if self.entries.len() < MAX_LABELS {
            self.entries.push((label.to_owned(), weight));
        }
    }

    /// Heaviest label (ties: first seen) and its confidence: summed weight divided by the
    /// number of observations.
    pub(crate) fn top(&self) -> Option<(&str, f32)> {
        let mut best: Option<&(String, f32)> = None;
        for entry in &self.entries {
            if best.is_none_or(|b| entry.1 > b.1) {
                best = Some(entry);
            }
        }
        best.map(|(label, weight)| (label.as_str(), unit(weight / self.observations.max(1) as f32)))
    }

    /// Adds every observation of `other`.
    pub(crate) fn merge(&mut self, other: &Votes) {
        self.observations = self.observations.saturating_add(other.observations);
        for (label, weight) in &other.entries {
            self.add(label, *weight);
        }
    }
}

/// One OCR read of the track's plate.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ReadRec {
    /// Normalised OCR text.
    pub(crate) text: String,
    /// `text` after format correction (what the vote compares).
    pub(crate) corrected: String,
    pub(crate) conf: f32,
    pub(crate) quality: f32,
    /// Accepted by the caller.
    pub(crate) valid: bool,
    /// Track id under which the caller saw the plate when it was read (the frame's
    /// `FrameAssoc`). Differs from the holding track's id for reads that came with a
    /// merged track or for the read that split the track off.
    pub(crate) reported_as: u64,
}

impl ReadRec {
    /// Read from normalised, non-empty `text`, made while the plate was reported under
    /// track id `reported_as`.
    pub(crate) fn new(text: String, conf: f32, quality: f32, valid: bool, reported_as: u64) -> Self {
        let (corrected, _) = format_correct(&text);
        Self { text, corrected, conf: unit(conf), quality: unit(quality), valid, reported_as }
    }

    fn weight(&self) -> f32 {
        self.conf * (0.5 + 0.5 * self.quality)
    }
}

/// The emitted vehicle a track started from: the track appeared where and shortly after
/// that vehicle was last seen. Used for duplicate suppression.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Link {
    /// Owner of the dedupe record of that vehicle.
    pub(crate) owner: u64,
    /// Milliseconds from that vehicle's last sighting to this track's first one (> 0).
    pub(crate) gap_ms: i64,
    /// That vehicle was driving on when last seen, or both were in one picture: without a
    /// plate this track is another vehicle.
    pub(crate) other: bool,
}

/// The frame chosen to illustrate the event.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Evidence {
    pub(crate) ts_raw: i64,
    pub(crate) vehicle_bbox: Option<BBox>,
    pub(crate) plate_bbox: Option<BBox>,
    /// Read evidence: quality x conf (halved for unaccepted reads). Vehicle evidence: box
    /// area. Only compared within the same kind.
    pub(crate) score: f32,
    pub(crate) from_read: bool,
    /// The vehicle box does not touch the edge of the frame.
    pub(crate) whole: bool,
}

/// What a track got in the current frame.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct FrameObs {
    /// Frame these observations belong to (0 = none).
    pub(crate) seq: u64,
    /// Matched vehicle detection: input index and sanitised box.
    pub(crate) vehicle: Option<(usize, BBox)>,
    /// Primary plate detection: input index, sanitised box and rank (conf x quality).
    pub(crate) plate: Option<(usize, BBox, f32)>,
    /// Predicted vehicle box at this frame's time.
    pub(crate) pred_vehicle: Option<BBox>,
    /// Predicted plate box at this frame's time.
    pub(crate) pred_plate: Option<BBox>,
    /// The prediction has (almost) left the frame: the track takes no detections.
    pub(crate) out_of_view: bool,
}

/// One track.
#[derive(Debug, Clone)]
pub(crate) struct Track {
    pub(crate) id: u64,
    /// Frame in which the track was created.
    pub(crate) created_seq: u64,
    pub(crate) first_raw: i64,
    pub(crate) first_mono: i64,
    pub(crate) last_raw: i64,
    pub(crate) last_mono: i64,
    pub(crate) hits: u32,
    /// Analysed frames in a row the track was not matched in.
    pub(crate) misses: u32,
    pub(crate) vehicle: Option<Kinematics>,
    pub(crate) plate: Option<Kinematics>,
    pub(crate) first_vehicle_box: Option<BBox>,
    pub(crate) first_plate_box: Option<BBox>,
    /// Vehicle and plate boxes of the latest frame in which both were seen: lets the
    /// plate carry the vehicle box along while the vehicle detector misses it.
    pub(crate) anchor: Option<(BBox, BBox)>,
    pub(crate) classes: Votes,
    pub(crate) colors: Votes,
    pub(crate) reads: Vec<ReadRec>,
    pub(crate) ocr_attempts: u32,
    pub(crate) best_ocr_quality: Option<f32>,
    pub(crate) last_ocr_mono: Option<i64>,
    /// Vote over every read.
    pub(crate) vote: Option<VoteResult>,
    /// Accepted reads of the track's own (reported under its id) that agree exactly with
    /// the vote over its own reads: the reads a caller can confirm the plate with.
    pub(crate) own_support: usize,
    /// The vote over every read and the vote over the track's own reads are both
    /// confident, for the same text.
    pub(crate) confident: bool,
    /// Identity checks in a row that agreed with the established plate since the track
    /// was last picked up again after missed frames (backs off the check interval).
    pub(crate) verify_streak: u32,
    /// The emitted vehicle this track started from, if any.
    pub(crate) predecessor: Option<Link>,
    pub(crate) evidence: Option<Evidence>,
    /// Best photo of the vehicle; its score only compares photos equally `whole`.
    pub(crate) photo: Option<Evidence>,
    /// When the plate became confident.
    pub(crate) confident_mono: Option<i64>,
    pub(crate) vehicle_path: Path,
    pub(crate) plate_path: Path,
    /// Largest vehicle box seen, as a fraction of the frame (1 when the frame size was
    /// unknown).
    pub(crate) max_vehicle_area_frac: f32,
    /// Emitted or suppressed: the track stays silent until it ends.
    pub(crate) done: bool,
    /// Dedupe record this track belongs to (its own after emitting; the earlier event's
    /// owner when suppressed as a duplicate).
    pub(crate) dedupe_owner: Option<u64>,
    pub(crate) merged_from: Vec<u64>,
    /// Merged into another track in the current frame (index of the survivor).
    pub(crate) absorbed_into: Option<usize>,
    /// Finished and about to be removed.
    pub(crate) ended: bool,
    /// Lost its vehicle to a track split off by a conflicting read: ends at once.
    pub(crate) split_off: bool,
    pub(crate) frame: FrameObs,
}

impl Track {
    pub(crate) fn new(id: u64, seq: u64, raw: i64, mono: i64) -> Self {
        Self {
            id,
            created_seq: seq,
            first_raw: raw,
            first_mono: mono,
            last_raw: raw,
            last_mono: mono,
            hits: 0,
            misses: 0,
            vehicle: None,
            plate: None,
            first_vehicle_box: None,
            first_plate_box: None,
            anchor: None,
            classes: Votes::default(),
            colors: Votes::default(),
            reads: Vec::new(),
            ocr_attempts: 0,
            best_ocr_quality: None,
            last_ocr_mono: None,
            vote: None,
            own_support: 0,
            confident: false,
            verify_streak: 0,
            predecessor: None,
            evidence: None,
            photo: None,
            confident_mono: None,
            vehicle_path: Path::default(),
            plate_path: Path::default(),
            max_vehicle_area_frac: 0.0,
            done: false,
            dedupe_owner: None,
            merged_from: Vec::new(),
            absorbed_into: None,
            ended: false,
            split_off: false,
            frame: FrameObs::default(),
        }
    }

    /// Last known vehicle box.
    pub(crate) fn last_vehicle_box(&self) -> Option<BBox> {
        self.vehicle.map(|k| k.bbox())
    }

    /// Last known plate box.
    pub(crate) fn last_plate_box(&self) -> Option<BBox> {
        self.plate.map(|k| k.bbox())
    }

    /// Vehicle box matched in frame `seq`, if any.
    pub(crate) fn vehicle_box_in(&self, seq: u64) -> Option<BBox> {
        if self.frame.seq == seq { self.frame.vehicle.map(|(_, b)| b) } else { None }
    }

    /// Score of the best read evidence, if the evidence comes from a read.
    pub(crate) fn read_evidence_score(&self) -> Option<f32> {
        self.evidence.filter(|e| e.from_read).map(|e| e.score)
    }

    /// Records an OCR attempt on a crop of quality `quality` at tracker time `now`.
    pub(crate) fn note_attempt(&mut self, quality: f32, now: i64) {
        self.ocr_attempts = self.ocr_attempts.saturating_add(1);
        let q = unit(quality);
        self.best_ocr_quality = Some(self.best_ocr_quality.map_or(q, |b| b.max(q)));
        self.last_ocr_mono = Some(self.last_ocr_mono.map_or(now, |t| t.max(now)));
    }

    /// Adds a read (dropping the weakest read when full) and re-votes.
    pub(crate) fn add_read(&mut self, read: ReadRec, cfg: &TrackerConfig) {
        if self.reads.len() >= MAX_READS {
            let weakest = self
                .reads
                .iter()
                .enumerate()
                .min_by(|a, b| a.1.weight().total_cmp(&b.1.weight()))
                .map(|(i, r)| (i, r.weight()));
            match weakest {
                Some((i, w)) if read.weight() > w => {
                    self.reads.remove(i);
                }
                _ => return,
            }
        }
        self.reads.push(read);
        self.revote(cfg);
    }

    /// Recomputes the plate vote and whether it is confident.
    ///
    /// The event reports the vote over every read. Confidence (early emit, no more OCR)
    /// also needs the vote over the track's *own* reads, those made while the plate was
    /// reported under this track's id, to be confident for the same text: a caller that
    /// logs reads by the ids in `FrameAssoc` then holds the confirming reads when the
    /// early event arrives.
    pub(crate) fn revote(&mut self, cfg: &TrackerConfig) {
        let id = self.id;
        self.vote = vote_of(self.reads.iter());
        let mixed = self.reads.iter().any(|r| r.reported_as != id);
        let own_vote = if mixed { vote_of(self.reads.iter().filter(|r| r.reported_as == id)) } else { self.vote.clone() };
        self.own_support =
            own_vote.as_ref().map_or(0, |v| accepted_support(v, self.reads.iter().filter(|r| r.reported_as == id)).0);
        self.confident = match (&self.vote, &own_vote) {
            (Some(all), Some(own)) => {
                all.text == own.text
                    && is_confident(all, self.reads.iter(), cfg)
                    && (!mixed || is_confident(own, self.reads.iter().filter(|r| r.reported_as == id), cfg))
            }
            _ => false,
        };
    }

    /// Direction from the vehicle path, else the plate path.
    pub(crate) fn direction(&self) -> Direction {
        if self.vehicle_path.len() >= 2 {
            self.vehicle_path.direction(direction::VEHICLE)
        } else {
            self.plate_path.direction(direction::PLATE)
        }
    }

    /// Moves everything `other` accumulated into `self` (both are the same object).
    /// Evidence stays `self`'s: callers stored the evidence frame under the survivor's id.
    pub(crate) fn absorb(&mut self, other: &mut Track, cfg: &TrackerConfig) {
        let older = other.first_mono < self.first_mono;
        self.first_raw = if older { other.first_raw } else { self.first_raw };
        self.first_mono = self.first_mono.min(other.first_mono);
        if other.last_mono > self.last_mono {
            self.last_raw = other.last_raw;
            self.last_mono = other.last_mono;
        }
        self.hits = self.hits.max(other.hits);
        self.misses = self.misses.min(other.misses);
        self.vehicle = Kinematics::newer(self.vehicle, other.vehicle);
        self.plate = Kinematics::newer(self.plate, other.plate);
        self.first_vehicle_box = pick_first(self.first_vehicle_box, other.first_vehicle_box, older);
        self.first_plate_box = pick_first(self.first_plate_box, other.first_plate_box, older);
        // The merged object started when the older track did: only that start can
        // continue an earlier vehicle.
        if older {
            self.predecessor = other.predecessor;
        }
        // Two views of the vehicle came together: check its identity again soon.
        self.verify_streak = 0;
        self.anchor = self.anchor.or(other.anchor);
        self.classes.merge(&other.classes);
        self.colors.merge(&other.colors);
        self.ocr_attempts = self.ocr_attempts.saturating_add(other.ocr_attempts);
        self.best_ocr_quality = match (self.best_ocr_quality, other.best_ocr_quality) {
            (Some(a), Some(b)) => Some(a.max(b)),
            (a, b) => a.or(b),
        };
        self.last_ocr_mono = self.last_ocr_mono.max(other.last_ocr_mono);
        let reads = std::mem::take(&mut other.reads);
        if !reads.is_empty() {
            for read in reads {
                if self.reads.len() >= MAX_READS {
                    break;
                }
                self.reads.push(read);
            }
            self.revote(cfg);
        }
        self.vehicle_path.merge(&other.vehicle_path);
        self.plate_path.merge(&other.plate_path);
        self.max_vehicle_area_frac = self.max_vehicle_area_frac.max(other.max_vehicle_area_frac);
        self.done |= other.done;
        self.dedupe_owner = self.dedupe_owner.or(other.dedupe_owner);
        for id in std::iter::once(other.id).chain(other.merged_from.iter().copied()) {
            if self.merged_from.len() < MAX_MERGED_IDS && !self.merged_from.contains(&id) {
                self.merged_from.push(id);
            }
        }
        self.frame.vehicle = self.frame.vehicle.or(other.frame.vehicle);
        self.frame.plate = match (self.frame.plate, other.frame.plate) {
            (Some(a), Some(b)) => Some(if b.2 > a.2 { b } else { a }),
            (a, b) => a.or(b),
        };
        self.frame.pred_vehicle = self.frame.pred_vehicle.or(other.frame.pred_vehicle);
        self.frame.pred_plate = self.frame.pred_plate.or(other.frame.pred_plate);
        self.frame.seq = self.frame.seq.max(other.frame.seq);
    }

    /// The event of this track.
    pub(crate) fn event(&self, reason: EmitReason) -> VehicleEvent {
        let (vehicle_class, vehicle_class_conf) = match self.classes.top() {
            Some((label, conf)) => (label.to_owned(), conf),
            None => ("unknown".to_owned(), 0.0),
        };
        let read = self.evidence.filter(|e| e.from_read);
        let photo = self.photo.filter(|p| read.is_none_or(|r| p.whole && !r.whole));
        let evidence = photo.or(self.evidence);
        VehicleEvent {
            track_id: self.id,
            first_seen_ms: self.first_raw.min(self.last_raw),
            last_seen_ms: self.last_raw,
            plate: self.vote.clone(),
            plate_reads: self.reads.iter().map(|r| (r.text.clone(), r.conf)).collect(),
            plate_reads_accepted: self.reads.iter().map(|r| r.valid).collect(),
            vehicle_class,
            vehicle_class_conf,
            color: self.colors.top().map(|(label, conf)| (label.to_owned(), conf)),
            best_ts_ms: evidence.map_or(self.last_raw, |e| e.ts_raw),
            vehicle_bbox: evidence.and_then(|e| e.vehicle_bbox),
            plate_bbox: evidence.and_then(|e| e.plate_bbox),
            direction: self.direction(),
            reason,
            hits: self.hits,
            ocr_attempts: self.ocr_attempts,
            merged_tracks: self.merged_from.clone(),
            is_photo: photo.is_some(),
            whole_vehicle: evidence.is_some_and(|e| e.whole),
            read_plate_bbox: read.filter(|_| photo.is_some()).and_then(|r| r.plate_bbox),
            same_as: None,
        }
    }
}

fn pick_first(mine: Option<BBox>, theirs: Option<BBox>, theirs_older: bool) -> Option<BBox> {
    if theirs_older { theirs.or(mine) } else { mine.or(theirs) }
}

/// [`weighted_vote`] over `reads`.
fn vote_of<'a>(reads: impl Iterator<Item = &'a ReadRec>) -> Option<VoteResult> {
    let weighted: Vec<WeightedRead> = reads.map(|r| WeightedRead::new(r.text.clone(), r.conf, r.quality)).collect();
    weighted_vote(&weighted)
}

/// `vote` (over `reads`) is confident: format-valid, scores at least `confident_score`,
/// and has support `>= 2` from at least two accepted reads of exactly the voted plate
/// (after format correction), or one such read with conf `>= single_read_conf`.
///
/// Reads the caller rejected (it passes them as low-confidence, not-accepted votes) still
/// vote but never confirm: a caller confirms a plate from its accepted reads, so an early
/// event backed by rejected reads could not be confirmed, and OCR would have stopped.
pub(crate) fn is_confident<'a>(
    vote: &VoteResult,
    reads: impl Iterator<Item = &'a ReadRec>,
    cfg: &TrackerConfig,
) -> bool {
    if !vote.valid || !(vote.score >= cfg.confident_score) {
        return false;
    }
    let (accepted, best_conf) = accepted_support(vote, reads);
    (vote.support >= 2 && accepted >= 2) || (accepted >= 1 && best_conf >= cfg.single_read_conf)
}

/// Number and best confidence of the accepted reads among `reads` of exactly `vote`'s
/// plate (after format correction).
fn accepted_support<'a>(vote: &VoteResult, reads: impl Iterator<Item = &'a ReadRec>) -> (usize, f32) {
    reads.filter(|r| r.valid && r.corrected == vote.text).fold((0, 0.0), |(n, best), r| (n + 1, best.max(r.conf)))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A read reported under track id 1 (the id of most test tracks).
    fn read(text: &str, conf: f32, valid: bool) -> ReadRec {
        ReadRec::new(text.to_owned(), conf, 0.8, valid, 1)
    }

    #[test]
    fn votes_weight_by_confidence() {
        let mut v = Votes::default();
        v.observe("car", 0.9);
        v.observe("truck", 0.6);
        v.observe("truck", 0.5);
        v.observe("car", 0.95);
        v.observe("unknown", 0.99);
        let (label, conf) = v.top().expect("votes");
        assert_eq!(label, "car");
        assert!((conf - 1.85 / 5.0).abs() < 1e-5, "{conf}");
        assert_eq!(Votes::default().top(), None);
    }

    #[test]
    fn votes_merge_and_bound_labels() {
        let mut a = Votes::default();
        a.observe("bus", 0.5);
        let mut b = Votes::default();
        b.observe("car", 0.4);
        b.observe("car", 0.4);
        a.merge(&b);
        assert_eq!(a.top().map(|t| t.0), Some("car"));
        let mut many = Votes::default();
        for i in 0..100 {
            many.observe(&format!("class{i}"), 0.5);
        }
        assert!(many.entries.len() <= MAX_LABELS);
        let long = "x".repeat(500);
        many.observe(&long, 1.0);
        let mut v = Votes::default();
        v.observe(&long, 1.0);
        v.observe(&long, 1.0);
        assert_eq!(v.entries.len(), 1);
        assert_eq!(v.entries[0].0.len(), MAX_LABEL_LEN);
        // Multi-byte labels are cut at a character boundary.
        v.observe(&"é".repeat(40), 1.0);
        assert!(v.entries.iter().all(|e| e.0.len() <= MAX_LABEL_LEN));
    }

    #[test]
    fn confidence_rules() {
        let cfg = TrackerConfig::default();
        let mut t = Track::new(1, 1, 0, 0);
        // One accepted read at 0.9: not confident (support 1, conf < 0.97).
        t.add_read(read("KA05MN1234", 0.9, true), &cfg);
        assert!(!t.confident);
        // A second agreeing read lifts the pooled score above 0.85 with support 2.
        t.add_read(read("KA05MN1234", 0.9, true), &cfg);
        assert!(t.confident, "{:?}", t.vote);
        // A single very confident accepted read is enough.
        let mut s = Track::new(1, 1, 0, 0);
        s.add_read(read("KA05MN1234", 0.98, true), &cfg);
        assert!(s.confident);
        // ... but not when the caller did not accept it.
        let mut u = Track::new(1, 1, 0, 0);
        u.add_read(read("KA05MN1234", 0.98, false), &cfg);
        u.add_read(read("KA05MN1234", 0.98, false), &cfg);
        assert!(!u.confident);
        // Regression: an accepted read plus a rejected one (the caller passes those with
        // conf <= 0.45) has support 2 and a high pooled score, but the caller confirms
        // from accepted reads only: OCR goes on until a second accepted read agrees.
        let mut r = Track::new(1, 1, 0, 0);
        r.add_read(read("KA05MN1234", 0.95, true), &cfg);
        r.add_read(read("KA05MN1234", 0.45, false), &cfg);
        assert!(r.vote.as_ref().is_some_and(|v| v.support == 2 && v.score >= cfg.confident_score), "{:?}", r.vote);
        assert_eq!((r.confident, r.own_support), (false, 1), "keeps re-reading for the confirmation");
        r.add_read(read("KA05MN1234", 0.9, true), &cfg);
        assert!(r.confident);
        // An accepted read one character off does not confirm the winner either.
        let mut o = Track::new(1, 1, 0, 0);
        o.add_read(read("KA05MN1234", 0.95, true), &cfg);
        o.add_read(read("KA05MN1234", 0.9, false), &cfg);
        o.add_read(read("KA05MN1284", 0.9, true), &cfg);
        assert!(!o.confident, "{:?}", o.vote);
        // Format-invalid text is never confident.
        let mut w = Track::new(1, 1, 0, 0);
        w.add_read(read("ABC", 0.99, true), &cfg);
        w.add_read(read("ABC", 0.99, true), &cfg);
        assert!(!w.confident);
    }

    #[test]
    fn only_the_tracks_own_reads_make_it_confident() {
        // Regression: a caller that logs reads under the ids of FrameAssoc did not hold
        // the confirming reads of a track whose vote included a merged track's reads or
        // the read that split it off, so it published the early event as unconfirmed.
        let cfg = TrackerConfig::default();
        let own = |text: &str, conf: f32| ReadRec::new(text.to_owned(), conf, 0.8, true, 7);
        let other = |text: &str, conf: f32| ReadRec::new(text.to_owned(), conf, 0.8, true, 3);
        let mut t = Track::new(7, 1, 0, 0);
        t.add_read(other("KA05MN1234", 0.95), &cfg);
        t.add_read(own("KA05MN1234", 0.95), &cfg);
        assert_eq!(t.vote.as_ref().map(|v| v.support), Some(2));
        assert_eq!(t.own_support, 1);
        assert!(!t.confident, "only one read of its own");
        t.add_read(own("KA05MN1234", 0.95), &cfg);
        assert_eq!((t.own_support, t.confident), (2, true));
        assert_eq!(t.vote.as_ref().map(|v| v.support), Some(3), "every read still votes");
        // A single very confident read reported under another id is not enough.
        let mut s = Track::new(7, 1, 0, 0);
        s.add_read(other("KA05MN1234", 0.99), &cfg);
        assert_eq!((s.own_support, s.confident), (0, false));
        s.add_read(own("KA05MN1234", 0.99), &cfg);
        assert!(s.confident);
        // The track's own reads agree with each other, but the vote over all reads (what
        // the event reports) is another plate: not confident.
        let mut u = Track::new(7, 1, 0, 0);
        for _ in 0..3 {
            u.add_read(other("MH12AB5678", 0.95), &cfg);
        }
        u.add_read(own("KA05MN1234", 0.95), &cfg);
        u.add_read(own("KA05MN1234", 0.95), &cfg);
        assert_eq!(u.vote.as_ref().map(|v| v.text.as_str()), Some("MH12AB5678"));
        assert!(!u.confident);
    }

    #[test]
    fn reads_are_bounded_keeping_the_strongest() {
        let cfg = TrackerConfig::default();
        let mut t = Track::new(1, 1, 0, 0);
        for i in 0..40 {
            t.add_read(ReadRec::new("KA05MN1234".to_owned(), 0.3 + 0.01 * i as f32, 0.5, true, 1), &cfg);
        }
        assert_eq!(t.reads.len(), MAX_READS);
        assert!(t.reads.iter().all(|r| r.conf >= 0.3 + 0.01 * 23.0), "weakest dropped");
        assert_eq!(t.vote.as_ref().map(|v| v.text.as_str()), Some("KA05MN1234"));
    }

    #[test]
    fn note_attempt_tracks_best_quality() {
        let mut t = Track::new(1, 1, 0, 0);
        t.note_attempt(0.4, 100);
        t.note_attempt(f32::NAN, 50);
        t.note_attempt(0.7, 200);
        assert_eq!((t.ocr_attempts, t.best_ocr_quality, t.last_ocr_mono), (3, Some(0.7), Some(200)));
    }

    #[test]
    fn absorb_combines_history() {
        let cfg = TrackerConfig::default();
        let mut a = Track::new(5, 3, 3_000, 3_000);
        a.hits = 2;
        a.classes.observe("car", 0.9);
        let mut b = Track::new(2, 1, 1_000, 1_000);
        b.hits = 4;
        b.add_read(ReadRec::new("KA05MN1234".to_owned(), 0.9, 0.8, false, 2), &cfg);
        b.merged_from.push(1);
        b.predecessor = Some(Link { owner: 9, gap_ms: 800, other: false });
        a.verify_streak = 3;
        a.absorb(&mut b, &cfg);
        assert_eq!((a.first_raw, a.first_mono, a.hits), (1_000, 1_000, 4));
        assert_eq!(a.reads.len(), 1);
        assert!(b.reads.is_empty());
        assert_eq!(a.vote.as_ref().map(|v| v.text.as_str()), Some("KA05MN1234"));
        assert_eq!(a.merged_from, vec![2, 1]);
        // The older track's start decides what the merged object continues.
        assert_eq!(a.predecessor, Some(Link { owner: 9, gap_ms: 800, other: false }));
        assert_eq!((a.verify_streak, a.own_support), (0, 0));
        let ev = a.event(EmitReason::Flush);
        assert_eq!((ev.track_id, ev.vehicle_class.as_str(), ev.first_seen_ms), (5, "car", 1_000));
        assert_eq!(ev.plate_reads, vec![("KA05MN1234".to_owned(), 0.9)]);
        assert_eq!(ev.plate_reads_accepted, vec![false]);
    }

    #[test]
    fn event_defaults_without_observations() {
        let t = Track::new(9, 1, 500, 500);
        let ev = t.event(EmitReason::TrackEnded);
        assert_eq!(ev.vehicle_class, "unknown");
        assert_eq!(ev.vehicle_class_conf, 0.0);
        assert_eq!((ev.best_ts_ms, ev.vehicle_bbox, ev.plate, ev.color), (500, None, None, None));
        assert_eq!(ev.direction, Direction::Unknown);
    }
}
