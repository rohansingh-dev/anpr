//! The per-camera tracker: association, OCR planning, read voting, evidence selection and
//! event emission.

use anpr_plate::{normalise, ocr_distance};

use crate::{
    assign::Assigner,
    geometry::BBox,
    motion::{Clock, Gate, Kinematics, match_cost},
    track::{Evidence, FrameObs, Link, ReadRec, Track, unit},
    types::{
        EmitReason, FrameAssoc, MAX_OCR_BUDGET, NO_TRACK, PlateDet, PlateRead, SkipReason, TrackSplit, TrackView, TrackerConfig, TrackerStats,
        VehicleDet, VehicleEvent,
    },
};

/// Detections of one kind considered per frame (strongest first); the rest are ignored.
const MAX_DETS_PER_FRAME: usize = 512;
/// Tracks held at once; detections that would start more are ignored.
const MAX_TRACKS: usize = 1024;
/// Events waiting for [`Tracker::take_events`]; beyond this the oldest are dropped.
const MAX_PENDING: usize = 4096;
/// Dedupe records kept.
const MAX_RECENT: usize = 1024;
/// A track unseen for this many times `max_missed_ms` ends even without missed frames
/// (camera stalled, nothing analysed).
const STALE_FACTOR: i64 = 4;
/// Distance normaliser multiplier for plate boxes.
const PLATE_SCALE: f32 = 3.0;
/// Value of a match in the assignment: above every gated cost (at most 1, plus the class
/// penalty), so a pair that passes the gate is matched unless that breaks better pairs.
const MATCH_LIMIT: f32 = 1.2;
/// A track whose predicted box has less than this fraction inside the frame has left the
/// view: it takes no detections (a vehicle entering where another left must not inherit
/// its track) and ends after one missed frame.
const OUT_OF_VIEW_FRAC: f32 = 0.25;
/// Reach multiplier for the low-confidence second association pass.
const LOW_STAGE_STRICTNESS: f32 = 0.75;
/// Reach multiplier for a vehicle missed in the frames before: in a queue the box that turns
/// up near its expected place is mostly the vehicle behind it, and must get its own event.
const LOST_STRICTNESS: f32 = 0.35;
/// Reach multiplier for identity decisions: merges and link overrides.
const MERGE_STRICTNESS: f32 = 0.5;
/// IoU with another vehicle's predicted plate needed to override the containment link.
const OVERRIDE_IOU: f32 = 0.5;
/// Cost of giving an unlinked plate to a vehicle track (missed this frame) because the
/// plate lies inside its predicted box.
const CONTAINMENT_COST: f32 = 0.7;
/// Cost added when a detection's class contradicts the track's established class.
const CLASS_MISMATCH_COST: f32 = 0.15;
/// IoU a detection of another class needs to continue a track: the detector may call a van a
/// car, but a box of another class *beside* the expected place is the next vehicle.
const OTHER_CLASS_IOU: f32 = 0.3;
/// Same between two-wheelers and everything larger, which the detector hardly ever confuses.
const OTHER_KIND_IOU: f32 = 0.6;
/// Relative quality gain that makes another OCR attempt worthwhile.
const QUALITY_MARGIN: f32 = 0.05;
/// A confirmation re-read needs at least this fraction of the best attempted quality. Lower
/// than "about as good": a slightly smaller or softer picture of a passing vehicle still
/// reads the same plate, and at 0.9 vehicles driving away were read once and never confirmed.
const REREAD_MIN_RATIO: f32 = 0.6;
/// Quality assumed for reads whose plate detection is unknown (stale association).
const NEUTRAL_QUALITY: f32 = 0.5;
/// Evidence score factor for reads the caller did not accept.
const UNACCEPTED_EVIDENCE_FACTOR: f32 = 0.5;

/// Once the OCR budget is spent, a plate that is not certain yet is read again every
/// `LATE_READ_FACTOR x reread_interval_ms`: a plate that was hidden or cut off at first may
/// come into full view later. At most `MAX_OCR_BUDGET` reads per track.
const LATE_READ_FACTOR: i64 = 3;
/// Identity check: an accepted read at least this far (OCR distance) from the track's
/// established plate shows the track has jumped to another vehicle.
const SPLIT_MIN_DISTANCE: f32 = 3.0;
/// Identity check: confidence such a conflicting read needs.
const SPLIT_MIN_CONF: f32 = 0.6;
/// Identity check: when the established plate rests on reads that were not accepted, so many of
/// the last four places must differ.
const GUESS_MIN_DIGITS: usize = 3;
/// Identity check: crop quality needed, as a fraction of the best quality OCR'd so far.
const VERIFY_MIN_RATIO: f32 = 0.6;
/// Identity check: every agreeing check doubles the interval to the next one, up to
/// `2^MAX_VERIFY_BACKOFF_SHIFT` times `verify_interval_ms`.
const MAX_VERIFY_BACKOFF_SHIFT: u32 = 4;
/// Identity checks planned per frame over all tracks (the most overdue first), so tracks
/// established at the same moment are not all re-read in the same frame.
const MAX_VERIFY_PER_FRAME: usize = 1;
/// Dedupe: largest OCR distance between the plates of a vehicle and of the track that
/// continues it.
const DEDUPE_FUZZY_DIST: f32 = 1.0;
/// Dedupe: a plate that differs only by look-alike characters (Q/D/0/O, 8/B, ...) from one
/// emitted at most this long ago, on a vehicle of the same class, is that vehicle misread,
/// wherever it is in the picture (a broken track of a moving vehicle). Two real vehicles this
/// alike seconds apart are far rarer than one read twice.
const DEDUPE_MISREAD_MS: i64 = 10_000;
/// Largest OCR distance for that: up to three look-alike characters, no real difference.
const DEDUPE_MISREAD_DIST: f32 = 0.95;
/// Dedupe: IoU of a new track's first vehicle box with an emitted vehicle's last one for
/// the new track to continue it.
const DEDUPE_VEHICLE_IOU: f32 = 0.5;
/// Dedupe: same for plate boxes.
const DEDUPE_PLATE_IOU: f32 = 0.3;
/// Dedupe: largest linear size ratio between those two boxes.
const CONTINUATION_MAX_SIZE_RATIO: f32 = 1.25;
/// Dedupe: shortest window for a plate-less track to continue an emitted vehicle (it is
/// otherwise `STALE_FACTOR x max_missed_ms`); covers motion-gate keepalive gaps.
const CONTINUATION_MIN_WINDOW_MS: i64 = 5_000;
/// Dedupe: a vehicle that should have gone this far (box diagonals) since it was last seen is
/// not the one now standing at its old place: on a busy road that is the next vehicle. Nor is
/// one seen in a single picture: nobody knows that it stood still.
const DROVE_ON_DIAG: f32 = 0.75;
/// Dedupe: sightings this close together are of the same moment.
const SAME_TIME_MS: i64 = 500;
/// Photo: a box nearer to the edge than this share of the frame's longer side is cut off.
const EDGE_FRAC: f32 = 0.002;
/// Photo: a visible plate counts like a vehicle this many times as large.
const PLATE_IN_PHOTO: f32 = 2.0;
/// A vehicle without a plate that was never fully in view must be seen this long.
const NO_PLATE_MS: i64 = 1_000;
/// Longest time an event with a confident plate waits for a photo of the whole vehicle.
const PHOTO_WAIT_MS: i64 = 3_000;
/// Dedupe: two boxes in one picture that overlap less than this are two vehicles.
const APART_IOU: f32 = 0.3;

/// A usable detection of the current frame.
#[derive(Debug, Clone, Copy)]
struct Det {
    bbox: BBox,
    /// First association pass and may start a track.
    high: bool,
    /// Processing priority (confidence, and quality for plates).
    rank: f32,
}

/// A recently emitted vehicle, for duplicate suppression.
#[derive(Debug, Clone)]
struct Recent {
    owner: u64,
    text: Option<String>,
    /// The emitted plate was format-valid.
    plate_valid: bool,
    /// Accepted reads agreed on the emitted plate (see [`sure`]).
    sure: bool,
    /// The emitted vehicle class (`None` when unknown).
    class: Option<String>,
    last_vehicle: Option<BBox>,
    /// How it was moving then.
    motion: Option<Kinematics>,
    last_plate: Option<BBox>,
    last_mono: i64,
}

/// Plate data of the latest frame, kept for [`Tracker::add_reads`].
#[derive(Debug, Clone, Copy)]
struct CachedPlate {
    /// Sanitised quality (see [`plate_quality`]); `None` = never planned.
    quality: Option<f32>,
    bbox: BBox,
}

/// Per-frame buffers, reused across frames.
#[derive(Debug, Default)]
struct Scratch {
    vdets: Vec<Option<Det>>,
    pdets: Vec<Option<Det>>,
    veh_track: Vec<Option<usize>>,
    plate_track: Vec<Option<usize>>,
    rows: Vec<usize>,
    cols: Vec<usize>,
    pairs: Vec<(usize, usize)>,
    order: Vec<usize>,
    unlinked: Vec<usize>,
}

/// Vehicle-centric multi-object tracker for one camera. See the [crate docs](crate) for
/// the per-frame call sequence and the behaviour.
#[derive(Debug)]
pub struct Tracker {
    cfg: TrackerConfig,
    /// Live tracks in ascending id order.
    tracks: Vec<Track>,
    next_id: u64,
    clock: Clock,
    frame_seq: u64,
    frame_dims: (u32, u32),
    frame_plates: Vec<CachedPlate>,
    /// Frame whose failed OCR attempts were already counted.
    failures_seq: u64,
    pending: Vec<VehicleEvent>,
    skipped: Vec<(VehicleEvent, SkipReason)>,
    recent: Vec<Recent>,
    /// `(absorbed, survivor)` track indices merged in the current frame.
    frame_merges: Vec<(usize, usize)>,
    /// Splits made by the latest `add_reads`.
    splits: Vec<TrackSplit>,
    /// Buffer for [`Tracker::prune_recent`].
    referenced: Vec<u64>,
    stats: TrackerStats,
    assigner: Assigner,
    scratch: Scratch,
}

impl Default for Tracker {
    fn default() -> Self {
        Self::new(TrackerConfig::default())
    }
}

impl Tracker {
    /// A tracker with `cfg` ([sanitized](TrackerConfig::sanitized) first).
    #[must_use]
    pub fn new(cfg: TrackerConfig) -> Self {
        Self {
            cfg: cfg.sanitized(),
            tracks: Vec::new(),
            next_id: 1,
            clock: Clock::default(),
            frame_seq: 0,
            frame_dims: (0, 0),
            frame_plates: Vec::new(),
            failures_seq: 0,
            pending: Vec::new(),
            skipped: Vec::new(),
            recent: Vec::new(),
            frame_merges: Vec::new(),
            splits: Vec::new(),
            referenced: Vec::new(),
            stats: TrackerStats::default(),
            assigner: Assigner::default(),
            scratch: Scratch::default(),
        }
    }

    /// Numbers the tracks from `id` on instead of 1, so that the numbers of an earlier
    /// tracker of the same camera are not given out again.
    #[must_use]
    pub fn numbered_from(mut self, id: u64) -> Self {
        self.next_id = id.max(1);
        self
    }

    /// The number the next track will get.
    #[must_use]
    pub fn next_id(&self) -> u64 {
        self.next_id
    }

    /// The configuration in use (after sanitising).
    #[must_use]
    pub fn config(&self) -> &TrackerConfig {
        &self.cfg
    }

    /// Number of live tracks (tentative, active and silent ones that already emitted).
    #[must_use]
    pub fn active_tracks(&self) -> usize {
        self.tracks.len()
    }

    /// Counters since creation.
    #[must_use]
    pub fn stats(&self) -> TrackerStats {
        self.stats
    }

    /// Track splits made by the latest [`add_reads`](Self::add_reads) call (cleared by
    /// [`update`](Self::update)); always empty while identity checking is off (see
    /// [`TrackerConfig::verify_interval_ms`]).
    ///
    /// The frame's [`FrameAssoc`] still shows [`TrackSplit::from`] for the plate that was
    /// read; a caller that keeps per-track state (read logs, evidence) should move what it
    /// recorded for that plate in this frame to [`TrackSplit::to`].
    #[must_use]
    pub fn last_splits(&self) -> &[TrackSplit] {
        &self.splits
    }

    /// What is known so far about a track that is still followed, also after it has given
    /// its event; `None` when it has ended.
    #[must_use]
    pub fn view(&self, track_id: u64) -> Option<TrackView<'_>> {
        let t = self.index_of(track_id).and_then(|i| self.tracks.get(i))?;
        Some(TrackView {
            plate: t.vote.as_ref(),
            confident: t.confident,
            reported: t.done,
            vehicle_class: t.classes.top(),
        })
    }

    /// Associates one analysed frame's detections with the tracks.
    ///
    /// `ts_ms` is the frame timestamp; frames may be irregularly spaced. `frame_w` and
    /// `frame_h` give the frame size (0 if unknown). A plate whose `vehicle` link names a
    /// tracked vehicle detection joins that vehicle's track; other plates continue
    /// plate-bearing tracks or start plate-only tracks. Tracks that ended before this
    /// frame are closed first, and afterwards the oldest track past `max_track_age_ms`
    /// (their events wait for [`take_events`](Self::take_events)).
    pub fn update(
        &mut self,
        ts_ms: i64,
        frame_w: u32,
        frame_h: u32,
        vehicles: &[VehicleDet],
        plates: &[PlateDet],
    ) -> FrameAssoc {
        let now = self.clock.advance(ts_ms);
        self.frame_seq = self.frame_seq.saturating_add(1);
        let seq = self.frame_seq;
        self.frame_dims = (frame_w, frame_h);
        self.stats.frames = self.stats.frames.saturating_add(1);
        self.frame_merges.clear();
        self.splits.clear();
        // Tracks that already ended must not capture this frame's detections.
        self.end_tracks(now, None);

        let mut s = std::mem::take(&mut self.scratch);
        self.prepare(vehicles, plates, &mut s);
        let dims = self.frame_dims;
        for t in &mut self.tracks {
            let pred_vehicle = t.vehicle.map(|k| k.predict(now));
            let pred_plate = t.plate.map(|k| k.predict(now));
            let out_of_view = out_of_view(pred_vehicle.or(pred_plate), dims);
            t.frame = FrameObs { pred_vehicle, pred_plate, out_of_view, ..FrameObs::default() };
        }
        self.match_vehicles(now, vehicles, &mut s, false);
        self.match_vehicles(now, vehicles, &mut s, true);
        self.spawn_vehicle_tracks(ts_ms, now, seq, &mut s);
        self.associate_plates(ts_ms, now, seq, plates, &mut s);
        let improved = self.apply_observations(ts_ms, now, seq, vehicles);
        self.link_new_tracks(seq, now);
        self.tell_apart(seq);
        let assoc = self.build_assoc(seq, &s, improved);

        self.frame_plates.clear();
        for (k, p) in plates.iter().enumerate() {
            let bbox = s.pdets.get(k).copied().flatten().map_or(p.bbox, |d| d.bbox);
            self.frame_plates.push(CachedPlate { quality: plate_quality(p.quality), bbox });
        }
        self.scratch = s;
        self.tracks.retain(|t| t.absorbed_into.is_none());
        self.end_tracks(now, None);
        self.age_out(now);
        assoc
    }

    /// Indexes into `plates` worth OCR-ing now, best crop first.
    ///
    /// At most one plate per track: the track is not done or confident yet, is under its
    /// OCR budget, and the plate's quality is finite, at least `min_plate_quality` and
    /// better than the best quality OCR'd on the track so far (by more than 5 %), or it is
    /// the first. While the track has fewer than two accepted reads of its own agreeing
    /// with its vote, a crop of comparable quality is also planned once every
    /// `reread_interval_ms`, to obtain the confirming read; with the budget spent, a third as
    /// often. With identity checking on
    /// ([`TrackerConfig::verify_interval_ms`]), the most overdue identity check of a
    /// track with an established plate is added.
    #[must_use]
    pub fn plan_ocr(&self, assoc: &FrameAssoc, plates: &[PlateDet]) -> Vec<usize> {
        self.plan(assoc, |k| plates.get(k).and_then(|p| plate_quality(p.quality)))
    }

    /// Feeds OCR reads of this frame's plates: `(index into plates, read)`. Returns the
    /// tracks whose evidence improved (their best read is now in this frame).
    ///
    /// Call it once per frame after [`update`](Self::update) with the frame's
    /// [`FrameAssoc`], even with no reads: planned plates without a read count as spent
    /// OCR attempts, so an unreadable plate is not retried every frame.
    ///
    /// With identity checking on ([`TrackerConfig::verify_interval_ms`]), a confident,
    /// accepted read of a clearly different plate than the one a track has established
    /// (emitted, confident or read twice) means the track jumped to another vehicle: that
    /// vehicle continues as a new track, whose id is among the returned ones although
    /// `assoc` shows the old id for this frame (see [`last_splits`](Self::last_splits)),
    /// and the old track ends.
    pub fn add_reads(&mut self, ts_ms: i64, assoc: &FrameAssoc, reads: &[(usize, PlateRead)]) -> Vec<u64> {
        let now = self.clock.advance(ts_ms);
        self.splits.clear();
        let current = assoc.frame_seq != 0
            && assoc.frame_seq == self.frame_seq
            && self.frame_plates.len() == assoc.plate_tracks.len();
        let missing: Vec<usize> = if current && self.failures_seq != self.frame_seq {
            self.failures_seq = self.frame_seq;
            let frame_plates = &self.frame_plates;
            self.plan(assoc, |k| frame_plates.get(k).and_then(|c| c.quality))
                .into_iter()
                .filter(|k| !reads.iter().any(|(i, _)| i == k))
                .collect()
        } else {
            Vec::new()
        };
        let verify = self.cfg.verify_interval_ms > 0;
        let budget = self.cfg.max_ocr_per_track;
        let seq = self.frame_seq;
        let dims = self.frame_dims;
        let mut improved: Vec<u64> = Vec::new();
        for (k, read) in reads {
            let Some(&tid) = assoc.plate_tracks.get(*k) else { continue };
            let Some(mut ti) = self.index_of(tid) else { continue };
            let cached = if current { self.frame_plates.get(*k).copied() } else { None };
            let quality = cached.map_or(NEUTRAL_QUALITY, |c| c.quality.unwrap_or(0.0));
            let text = normalise(&read.text);
            let conf = unit(read.conf);
            let (done, conflict) = {
                let Some(t) = self.tracks.get_mut(ti) else { continue };
                if t.split_off {
                    continue;
                }
                if verify && only_verify(t, budget) {
                    self.stats.identity_checks = self.stats.identity_checks.saturating_add(1);
                }
                let was_established = t.vote.as_ref().is_some_and(|v| established(t, v));
                let conflict = verify && conflicts(t, &text, read.valid, conf);
                if t.done {
                    t.last_ocr_mono = Some(t.last_ocr_mono.map_or(now, |last| last.max(now)));
                } else {
                    t.note_attempt(quality, now);
                }
                if was_established && !conflict {
                    t.verify_streak = t.verify_streak.saturating_add(1);
                }
                (t.done, conflict)
            };
            if conflict {
                // The track jumped to another vehicle: it continues as a new track.
                match cached.and_then(|c| self.split(ti, ts_ms, now, c.bbox)) {
                    Some(ni) => {
                        ti = ni;
                        if let Some(t) = self.tracks.get_mut(ni) {
                            t.note_attempt(quality, now);
                            self.splits.push(TrackSplit { plate_index: *k, from: tid, to: t.id });
                        }
                    }
                    None if done => continue,
                    None => {}
                }
            } else if done {
                // A silent track's identity check that agrees (or read nothing).
                continue;
            }
            if text.is_empty() {
                self.stats.ocr_failures = self.stats.ocr_failures.saturating_add(1);
                continue;
            }
            self.stats.ocr_reads = self.stats.ocr_reads.saturating_add(1);
            let cfg = &self.cfg;
            let Some(t) = self.tracks.get_mut(ti) else { continue };
            // `tid` is the id the caller saw: a split-off track gets the read, but it is
            // not one of its own (see `Track::revote`).
            t.add_read(ReadRec::new(text, conf, quality, read.valid, tid), cfg);
            if let Some(c) = cached {
                let factor = if read.valid { 1.0 } else { UNACCEPTED_EVIDENCE_FACTOR };
                let score = quality * conf * factor;
                if t.evidence.is_none_or(|e| !e.from_read || score > e.score) {
                    let vehicle_bbox = t.vehicle_box_in(seq);
                    t.evidence = Some(Evidence {
                        whole: vehicle_bbox.is_some_and(|b| in_frame(&b, dims)),
                        ts_raw: ts_ms,
                        vehicle_bbox,
                        plate_bbox: Some(c.bbox),
                        score,
                        from_read: true,
                    });
                    if !improved.contains(&t.id) {
                        improved.push(t.id);
                    }
                }
            }
        }
        for k in missing {
            let Some(&tid) = assoc.plate_tracks.get(k) else { continue };
            let Some(ti) = self.index_of(tid) else { continue };
            let quality = self.frame_plates.get(k).and_then(|c| c.quality).unwrap_or(0.0);
            let Some(t) = self.tracks.get_mut(ti) else { continue };
            if verify && only_verify(t, budget) {
                self.stats.identity_checks = self.stats.identity_checks.saturating_add(1);
            }
            if t.vote.as_ref().is_some_and(|v| established(t, v)) {
                t.verify_streak = t.verify_streak.saturating_add(1);
            }
            if t.done {
                t.last_ocr_mono = Some(t.last_ocr_mono.map_or(now, |last| last.max(now)));
            } else {
                t.note_attempt(quality, now);
                self.stats.ocr_failures = self.stats.ocr_failures.saturating_add(1);
            }
        }
        improved
    }

    /// Events ready now: tracks that ended or were closed at `max_track_age_ms`, and
    /// confident plates (early emit; the track then follows the vehicle silently).
    ///
    /// Every track emits at most once; duplicates of a recently emitted vehicle (see
    /// [`TrackerConfig::dedupe_window_ms`]) are suppressed. Call after every frame, and
    /// periodically with the current time when no frames arrive.
    pub fn take_events(&mut self, ts_ms: i64) -> Vec<VehicleEvent> {
        let now = self.clock.advance(ts_ms);
        self.end_tracks(now, None);
        for i in 0..self.tracks.len() {
            let Some(t) = self.tracks.get(i) else { break };
            if t.done || !t.confident || t.hits < self.cfg.min_hits {
                continue;
            }
            // A plate is often read best while the vehicle is still half out of view.
            let whole = t.vehicle.is_none() || t.evidence.is_some_and(|e| e.whole) || t.photo.is_some_and(|p| p.whole);
            let since = t.confident_mono.unwrap_or(now);
            if let Some(t) = self.tracks.get_mut(i) {
                t.confident_mono = Some(since);
            }
            if !whole && now.saturating_sub(since) < PHOTO_WAIT_MS {
                continue;
            }
            if let Some(event) = self.try_emit(i, EmitReason::Confident, now) {
                self.push_pending(event);
            }
        }
        self.prune_recent(now);
        std::mem::take(&mut self.pending)
    }

    /// Ends every track now (camera stopping) and returns all remaining events (reason
    /// `Flush`, or `TrackEnded` for tracks that had already ended).
    pub fn flush(&mut self, ts_ms: i64) -> Vec<VehicleEvent> {
        let now = self.clock.advance(ts_ms);
        self.end_tracks(now, Some(EmitReason::Flush));
        self.prune_recent(now);
        self.frame_plates.clear();
        std::mem::take(&mut self.pending)
    }

    // ---- frame preparation -------------------------------------------------------------

    /// Sanitises the detections into `s.vdets` / `s.pdets` and resets the frame buffers.
    fn prepare(&self, vehicles: &[VehicleDet], plates: &[PlateDet], s: &mut Scratch) {
        let (fw, fh) = self.frame_dims;
        let (low, high) = (self.cfg.low_conf, self.cfg.high_conf);
        s.vdets.clear();
        s.vdets.extend(vehicles.iter().map(|v| {
            let conf = unit(v.conf);
            let bbox = v.bbox.sanitized(fw, fh).filter(|_| conf >= low)?;
            Some(Det { bbox, high: conf >= high, rank: conf })
        }));
        s.pdets.clear();
        s.pdets.extend(plates.iter().map(|p| {
            let conf = unit(p.conf);
            let bbox = p.bbox.sanitized(fw, fh).filter(|_| conf >= low)?;
            let quality = plate_quality(p.quality).unwrap_or(0.0);
            Some(Det { bbox, high: conf >= high, rank: conf * (0.5 + 0.5 * quality) })
        }));
        cap_detections(&mut s.vdets, &mut s.order);
        cap_detections(&mut s.pdets, &mut s.order);
        s.veh_track.clear();
        s.veh_track.resize(vehicles.len(), None);
        s.plate_track.clear();
        s.plate_track.resize(plates.len(), None);
    }

    // ---- vehicle association -----------------------------------------------------------

    /// One association pass of vehicle detections against tracks with a vehicle box:
    /// `low == false` for confident detections, `true` for the ByteTrack-style second
    /// pass of low-confidence detections against the tracks still unmatched.
    fn match_vehicles(&mut self, now: i64, vehicles: &[VehicleDet], s: &mut Scratch, low: bool) {
        s.rows.clear();
        for (i, d) in s.vdets.iter().enumerate() {
            let unmatched = s.veh_track.get(i).is_some_and(Option::is_none);
            if d.is_some_and(|d| d.high != low) && unmatched {
                s.rows.push(i);
            }
        }
        s.cols.clear();
        for (ti, t) in self.tracks.iter().enumerate() {
            let free = t.frame.vehicle.is_none() && t.absorbed_into.is_none() && !t.frame.out_of_view;
            if t.vehicle.is_some() && free {
                s.cols.push(ti);
            }
        }
        if s.rows.is_empty() || s.cols.is_empty() {
            return;
        }
        let gate = Gate {
            iou_match: self.cfg.iou_match,
            scale_mult: 1.0,
            strictness: if low { LOW_STAGE_STRICTNESS } else { 1.0 },
            frame: self.frame_dims,
        };
        let gate_of = |t: &Track| if t.misses > 0 { Gate { strictness: gate.strictness * LOST_STRICTNESS, ..gate } } else { gate };
        self.assigner.reset(s.rows.len(), s.cols.len());
        for (r, &di) in s.rows.iter().enumerate() {
            let Some(det) = s.vdets.get(di).copied().flatten() else { continue };
            for (c, &ti) in s.cols.iter().enumerate() {
                let Some(t) = self.tracks.get(ti) else { continue };
                let (Some(kin), Some(pred)) = (t.vehicle, t.frame.pred_vehicle) else { continue };
                if let Some(cost) = match_cost(&pred, &det.bbox, kin.motion(now), gate_of(t)) {
                    let (penalty, min_iou) = vehicles.get(di).map_or((0.0, 0.0), |v| class_conflict(t, v));
                    if min_iou <= 0.0 || pred.iou(&det.bbox).max(kin.bbox().iou(&det.bbox)) >= min_iou {
                        self.assigner.set(r, c, cost + penalty);
                    }
                }
            }
        }
        self.assigner.solve(MATCH_LIMIT, &mut s.pairs);
        for &(r, c) in &s.pairs {
            let (Some(&di), Some(&ti)) = (s.rows.get(r), s.cols.get(c)) else { continue };
            let Some(det) = s.vdets.get(di).copied().flatten() else { continue };
            if let Some(t) = self.tracks.get_mut(ti) {
                t.frame.vehicle = Some((di, det.bbox));
            }
            if let Some(slot) = s.veh_track.get_mut(di) {
                *slot = Some(ti);
            }
        }
    }

    /// Unmatched confident vehicle detections start tracks (strongest first).
    fn spawn_vehicle_tracks(&mut self, raw: i64, now: i64, seq: u64, s: &mut Scratch) {
        s.order.clear();
        for (i, d) in s.vdets.iter().enumerate() {
            if d.is_some_and(|d| d.high) && s.veh_track.get(i).is_some_and(Option::is_none) {
                s.order.push(i);
            }
        }
        sort_by_rank(&mut s.order, &s.vdets);
        for &di in &s.order {
            let Some(det) = s.vdets.get(di).copied().flatten() else { continue };
            let Some(ti) = self.spawn(raw, now, seq) else { break };
            if let Some(t) = self.tracks.get_mut(ti) {
                t.frame.vehicle = Some((di, det.bbox));
            }
            if let Some(slot) = s.veh_track.get_mut(di) {
                *slot = Some(ti);
            }
        }
    }

    /// Starts a track; `None` at capacity.
    fn spawn(&mut self, raw: i64, now: i64, seq: u64) -> Option<usize> {
        if self.tracks.len() >= MAX_TRACKS {
            return None;
        }
        let id = self.next_id;
        self.next_id = self.next_id.saturating_add(1);
        self.tracks.push(Track::new(id, seq, raw, now));
        self.stats.tracks_created = self.stats.tracks_created.saturating_add(1);
        Some(self.tracks.len() - 1)
    }

    // ---- plate association -------------------------------------------------------------

    fn plate_gate(&self, strictness: f32) -> Gate {
        Gate { iou_match: self.cfg.iou_match, scale_mult: PLATE_SCALE, strictness, frame: self.frame_dims }
    }

    /// Plates linked to a tracked vehicle detection join its track (merging a plate-only
    /// track that was following the same plate). The others are matched, one per track,
    /// against tracks with a plate box or (for vehicles missed this frame) a predicted
    /// vehicle box containing them; leftovers start plate-only tracks.
    fn associate_plates(&mut self, raw: i64, now: i64, seq: u64, plates: &[PlateDet], s: &mut Scratch) {
        s.order.clear();
        s.order.extend((0..s.pdets.len()).filter(|&k| s.pdets.get(k).is_some_and(Option::is_some)));
        sort_by_rank(&mut s.order, &s.pdets);
        s.unlinked.clear();
        for oi in 0..s.order.len() {
            let Some(&k) = s.order.get(oi) else { break };
            let Some(det) = s.pdets.get(k).copied().flatten() else { continue };
            let linked = plates
                .get(k)
                .and_then(|p| p.vehicle)
                .and_then(|vi| s.veh_track.get(vi).copied().flatten())
                .map(|ti| self.resolve(ti));
            let Some(vt) = linked else {
                s.unlinked.push(k);
                continue;
            };
            let target = self.place_linked_plate(now, seq, &det, vt);
            if let Some(slot) = s.plate_track.get_mut(k) {
                *slot = Some(target);
            }
            self.offer_plate(target, k, &det);
        }

        s.rows.clear();
        s.rows.extend_from_slice(&s.unlinked);
        s.cols.clear();
        for (ti, t) in self.tracks.iter().enumerate() {
            if t.absorbed_into.is_some() || t.frame.plate.is_some() || t.frame.out_of_view {
                continue;
            }
            if t.plate.is_some() || (t.vehicle.is_some() && t.frame.vehicle.is_none()) {
                s.cols.push(ti);
            }
        }
        if !s.rows.is_empty() && !s.cols.is_empty() {
            let gate = self.plate_gate(1.0);
            self.assigner.reset(s.rows.len(), s.cols.len());
            for (r, &k) in s.rows.iter().enumerate() {
                let Some(det) = s.pdets.get(k).copied().flatten() else { continue };
                let (pcx, pcy) = det.bbox.center();
                for (c, &ti) in s.cols.iter().enumerate() {
                    let Some(t) = self.tracks.get(ti) else { continue };
                    if t.frame.vehicle.is_some_and(|(_, b)| !b.contains_point(pcx, pcy)) {
                        continue; // its vehicle is seen elsewhere in this frame
                    }
                    let by_plate = match (t.plate, t.frame.pred_plate) {
                        (Some(kin), Some(pred)) => match_cost(&pred, &det.bbox, kin.motion(now), gate),
                        _ => None,
                    };
                    let cost = by_plate.or_else(|| {
                        let pred = t.frame.pred_vehicle.filter(|_| t.frame.vehicle.is_none())?;
                        pred.contains_point(pcx, pcy).then_some(CONTAINMENT_COST)
                    });
                    if let Some(cost) = cost {
                        self.assigner.set(r, c, cost);
                    }
                }
            }
            self.assigner.solve(MATCH_LIMIT, &mut s.pairs);
            for &(r, c) in &s.pairs {
                let (Some(&k), Some(&ti)) = (s.rows.get(r), s.cols.get(c)) else { continue };
                let Some(det) = s.pdets.get(k).copied().flatten() else { continue };
                if let Some(slot) = s.plate_track.get_mut(k) {
                    *slot = Some(ti);
                }
                self.offer_plate(ti, k, &det);
            }
        }

        for ui in 0..s.unlinked.len() {
            let Some(&k) = s.unlinked.get(ui) else { break };
            if s.plate_track.get(k).is_none_or(Option::is_some) {
                continue;
            }
            let Some(det) = s.pdets.get(k).copied().flatten().filter(|d| d.high) else { continue };
            let Some(ti) = self.spawn(raw, now, seq) else { break };
            if let Some(slot) = s.plate_track.get_mut(k) {
                *slot = Some(ti);
            }
            self.offer_plate(ti, k, &det);
        }
    }

    /// Track for a plate linked to vehicle track `vt`.
    ///
    /// If a plate-only track was following this plate, it is merged with `vt`. If another
    /// vehicle's track was following it (a plate inside two overlapping vehicle boxes) and
    /// `vt`'s own plate history disagrees, the plate goes to that track instead, unless its
    /// vehicle is seen elsewhere in this frame.
    fn place_linked_plate(&mut self, now: i64, seq: u64, det: &Det, vt: usize) -> usize {
        let strict = Gate { iou_match: self.cfg.iou_match.max(0.3), ..self.plate_gate(MERGE_STRICTNESS) };
        let mut best: Option<(usize, f32)> = None;
        for (ti, t) in self.tracks.iter().enumerate() {
            if ti == vt || t.absorbed_into.is_some() || t.frame.plate.is_some() || t.frame.out_of_view {
                continue;
            }
            let (Some(kin), Some(pred)) = (t.plate, t.frame.pred_plate) else { continue };
            if let Some(cost) = match_cost(&pred, &det.bbox, kin.motion(now), strict) {
                if best.is_none_or(|b| cost < b.1) {
                    best = Some((ti, cost));
                }
            }
        }
        let Some((x, _)) = best else { return vt };
        if self.tracks.get(x).is_some_and(|t| t.vehicle.is_none()) {
            return self.merge(vt, x, seq);
        }
        let regular = self.plate_gate(1.0);
        let vt_consistent = self.tracks.get(vt).is_some_and(|t| match (t.plate, t.frame.pred_plate) {
            (Some(kin), Some(pred)) => match_cost(&pred, &det.bbox, kin.motion(now), regular).is_some(),
            _ => false,
        });
        let x_overlap = self.tracks.get(x).and_then(|t| t.frame.pred_plate).map_or(0.0, |p| p.iou(&det.bbox));
        let (cx, cy) = det.bbox.center();
        let x_elsewhere = self.tracks.get(x).and_then(|t| t.frame.vehicle).is_some_and(|(_, b)| !b.contains_point(cx, cy));
        if !vt_consistent && x_overlap >= OVERRIDE_IOU && !x_elsewhere { x } else { vt }
    }

    /// Makes plate `k` the track's primary plate of the frame if it ranks higher.
    fn offer_plate(&mut self, ti: usize, k: usize, det: &Det) {
        if let Some(t) = self.tracks.get_mut(ti) {
            if t.frame.plate.is_none_or(|p| det.rank > p.2) {
                t.frame.plate = Some((k, det.bbox, det.rank));
            }
        }
    }

    // ---- merging -----------------------------------------------------------------------

    /// Merges tracks `a` and `b` (indices; the same object); returns the survivor's index.
    fn merge(&mut self, a: usize, b: usize, seq: u64) -> usize {
        let (keep, gone) = self.pick_survivor(a, b);
        let cfg = &self.cfg;
        let Some((kept, absorbed)) = two_mut(&mut self.tracks, keep, gone) else { return a };
        kept.absorb(absorbed, cfg);
        absorbed.absorbed_into = Some(keep);
        let created_now = absorbed.created_seq == seq;
        self.stats.tracks_merged = self.stats.tracks_merged.saturating_add(1);
        if !created_now {
            self.frame_merges.push((gone, keep));
        }
        keep
    }

    /// `(survivor, absorbed)`. The survivor keeps its id, so it is the track whose id
    /// callers have already attached state to: one that emitted, else the one holding the
    /// better read evidence (callers stored that frame under its id), else the older one.
    fn pick_survivor(&self, a: usize, b: usize) -> (usize, usize) {
        let (Some(ta), Some(tb)) = (self.tracks.get(a), self.tracks.get(b)) else { return (a, b) };
        let a_wins = if ta.done != tb.done {
            ta.done
        } else {
            match (ta.read_evidence_score(), tb.read_evidence_score()) {
                (Some(x), Some(y)) if x != y => x > y,
                (Some(_), None) => true,
                (None, Some(_)) => false,
                _ => (ta.first_mono, ta.id) <= (tb.first_mono, tb.id),
            }
        };
        if a_wins { (a, b) } else { (b, a) }
    }

    /// Follows merges made in this frame to the surviving track.
    fn resolve(&self, mut ti: usize) -> usize {
        for _ in 0..=self.tracks.len() {
            match self.tracks.get(ti).and_then(|t| t.absorbed_into) {
                Some(next) if next != ti => ti = next,
                _ => break,
            }
        }
        ti
    }

    // ---- per-frame bookkeeping ---------------------------------------------------------

    /// Folds the frame's matches into the tracks; returns ids whose vehicle-box evidence
    /// improved.
    fn apply_observations(&mut self, raw: i64, now: i64, seq: u64, vehicles: &[VehicleDet]) -> (Vec<u64>, Vec<u64>) {
        let (fw, fh) = self.frame_dims;
        let boxes: Vec<BBox> = self.tracks.iter().filter(|t| t.absorbed_into.is_none()).filter_map(|t| Some(t.frame.vehicle?.1)).collect();
        let mut photos = Vec::new();
        let frame_area = fw as f32 * fh as f32;
        let mut improved = Vec::new();
        for t in &mut self.tracks {
            if t.absorbed_into.is_some() {
                continue;
            }
            let mut observed = false;
            if let Some((di, vb)) = t.frame.vehicle {
                observed = true;
                match &mut t.vehicle {
                    Some(k) => k.observe(vb, now),
                    None => t.vehicle = Some(Kinematics::new(vb, now)),
                }
                if let Some(det) = vehicles.get(di) {
                    t.classes.observe(&det.class_name, det.class_conf);
                    if let Some((name, conf)) = &det.color {
                        t.colors.observe(name, *conf);
                    }
                }
                t.vehicle_path.push(now, &vb, fw, fh);
                t.first_vehicle_box.get_or_insert(vb);
                let frac = if frame_area > 0.0 { unit(vb.area() / frame_area) } else { 1.0 };
                t.max_vehicle_area_frac = t.max_vehicle_area_frac.max(frac);
            }
            if let Some((_, pb, _)) = t.frame.plate {
                observed = true;
                match &mut t.plate {
                    Some(k) => k.observe(pb, now),
                    None => t.plate = Some(Kinematics::new(pb, now)),
                }
                t.plate_path.push(now, &pb, fw, fh);
                t.first_plate_box.get_or_insert(pb);
                match t.frame.vehicle {
                    Some((_, vb)) => t.anchor = Some((vb, pb)),
                    None => {
                        // Vehicle missed, plate seen: the plate carries the vehicle box, so
                        // the vehicle prediction stays current.
                        let carried = t.anchor.and_then(|(va, pa)| carry(va, pa, pb)?.sanitized(fw, fh));
                        if let (Some(k), Some(vb)) = (t.vehicle.as_mut(), carried) {
                            k.observe(vb, now);
                        }
                    }
                }
            }
            if !observed {
                t.misses = t.misses.saturating_add(1);
                continue;
            }
            if t.misses > 0 {
                // Picked up again after missed frames: check its identity again soon.
                t.verify_streak = 0;
            }
            t.hits = t.hits.saturating_add(1);
            t.misses = 0;
            t.last_raw = raw;
            t.last_mono = now;
            t.frame.seq = seq;
            if let (false, Some((_, vb))) = (t.done, t.frame.vehicle) {
                let area = vb.area();
                let whole = in_frame(&vb, (fw, fh));
                let plate_bbox = t.frame.plate.map(|p| p.1);
                let seen = visible(&vb, &boxes);
                let score = area * seen * seen * if plate_bbox.is_some() { PLATE_IN_PHOTO } else { 1.0 };
                if t.photo.is_none_or(|p| (whole, score) > (p.whole, p.score)) {
                    t.photo = Some(Evidence { ts_raw: raw, vehicle_bbox: Some(vb), plate_bbox, score, from_read: false, whole });
                    photos.push(t.id);
                }
                if t.evidence.is_none_or(|e| !e.from_read && area > e.score) {
                    t.evidence = Some(Evidence {
                        ts_raw: raw,
                        vehicle_bbox: Some(vb),
                        plate_bbox: t.frame.plate.map(|p| p.1),
                        score: area,
                        from_read: false,
                        whole,
                    });
                    improved.push(t.id);
                }
            }
        }
        (improved, photos)
    }

    fn build_assoc(&mut self, seq: u64, s: &Scratch, (mut improved, photo_improved): (Vec<u64>, Vec<u64>)) -> FrameAssoc {
        let id_of = |slot: &Option<usize>| {
            slot.map_or(NO_TRACK, |ti| self.tracks.get(self.resolve(ti)).map_or(NO_TRACK, |t| t.id))
        };
        let vehicle_tracks: Vec<u64> = s.veh_track.iter().map(id_of).collect();
        let plate_tracks: Vec<u64> = s.plate_track.iter().map(id_of).collect();
        let merged: Vec<(u64, u64)> = self
            .frame_merges
            .iter()
            .filter_map(|&(gone, keep)| {
                let absorbed = self.tracks.get(gone)?;
                let survivor = self.tracks.get(self.resolve(keep))?;
                Some((absorbed.id, survivor.id))
            })
            .collect();
        let ignored = vehicle_tracks.iter().chain(&plate_tracks).filter(|&&id| id == NO_TRACK).count();
        self.stats.detections_ignored = self.stats.detections_ignored.saturating_add(ignored as u64);
        improved.sort_unstable();
        improved.dedup();
        FrameAssoc { vehicle_tracks, plate_tracks, evidence_improved: improved, photo_improved, merged, frame_seq: seq }
    }

    fn index_of(&self, id: u64) -> Option<usize> {
        if id == NO_TRACK {
            return None;
        }
        self.tracks.binary_search_by_key(&id, |t| t.id).ok()
    }

    // ---- OCR planning ------------------------------------------------------------------

    /// The plan for the current frame; `quality_of(k)` is plate `k`'s sanitised quality.
    fn plan(&self, assoc: &FrameAssoc, quality_of: impl Fn(usize) -> Option<f32>) -> Vec<usize> {
        let now = self.clock.now();
        // The best plate of every track.
        let mut best: Vec<(u64, usize, f32)> = Vec::new();
        for (k, &tid) in assoc.plate_tracks.iter().enumerate() {
            if tid == NO_TRACK {
                continue;
            }
            let Some(q) = quality_of(k) else { continue };
            if q < self.cfg.min_plate_quality {
                continue;
            }
            match best.iter_mut().find(|e| e.0 == tid) {
                Some(entry) => {
                    if q > entry.2 {
                        entry.1 = k;
                        entry.2 = q;
                    }
                }
                None => best.push((tid, k, q)),
            }
        }
        let mut planned: Vec<(usize, f32)> = Vec::with_capacity(best.len());
        // (overdue ms, track id, plate index, quality)
        let mut checks: Vec<(i64, u64, usize, f32)> = Vec::new();
        for (tid, k, q) in best {
            let Some(t) = self.index_of(tid).and_then(|i| self.tracks.get(i)) else { continue };
            if self.wants_read(t, q, now) {
                planned.push((k, q));
            } else if let Some(overdue) = self.identity_check_due(t, q, now) {
                checks.push((overdue, tid, k, q));
            }
        }
        checks.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
        planned.extend(checks.into_iter().take(MAX_VERIFY_PER_FRAME).map(|c| (c.2, c.3)));
        planned.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        planned.into_iter().map(|(k, _)| k).collect()
    }

    /// A regular (budgeted) read of a crop of `quality` is worthwhile now.
    fn wants_read(&self, t: &Track, quality: f32, now: i64) -> bool {
        if t.split_off || t.done || t.confident {
            return false;
        }
        if t.ocr_attempts >= self.cfg.max_ocr_per_track {
            return self.wants_late_read(t, quality, now);
        }
        let Some(best) = t.best_ocr_quality else { return true };
        if quality > best * (1.0 + QUALITY_MARGIN) {
            return true;
        }
        let interval = self.cfg.reread_interval_ms;
        interval > 0
            && t.own_support < 2
            && quality >= best * REREAD_MIN_RATIO
            && t.last_ocr_mono.is_none_or(|last| now.saturating_sub(last) >= interval)
    }

    /// See [`LATE_READ_FACTOR`].
    fn wants_late_read(&self, t: &Track, quality: f32, now: i64) -> bool {
        let interval = self.cfg.reread_interval_ms.saturating_mul(LATE_READ_FACTOR);
        interval > 0
            && self.cfg.max_ocr_per_track > 0
            && t.ocr_attempts < MAX_OCR_BUDGET
            && t.own_support < 2
            && t.best_ocr_quality.is_none_or(|best| quality >= best * REREAD_MIN_RATIO)
            && t.last_ocr_mono.is_none_or(|last| now.saturating_sub(last) >= interval)
    }

    /// How long overdue (ms, `>= 0`) the identity check of a track with an established
    /// plate is, on a crop of `quality`; `None` when it is not due or checking is off.
    fn identity_check_due(&self, t: &Track, quality: f32, now: i64) -> Option<i64> {
        let interval = self.cfg.verify_interval_ms;
        if interval <= 0 || t.split_off || !t.vote.as_ref().is_some_and(|v| established(t, v)) {
            return None;
        }
        if t.best_ocr_quality.is_some_and(|best| quality < best * VERIFY_MIN_RATIO) {
            return None;
        }
        let wait = interval.saturating_mul(1i64 << t.verify_streak.min(MAX_VERIFY_BACKOFF_SHIFT));
        let since = t.last_ocr_mono.map_or(wait, |last| now.saturating_sub(last));
        let overdue = since.saturating_sub(wait);
        (overdue >= 0).then_some(overdue)
    }

    /// Track `ti` followed a vehicle in this frame whose plate reads clearly differently
    /// from the track's established plate: it has jumped to another vehicle. Starts a new
    /// track from this frame's observation (the caller adds the read) and makes `ti` end.
    /// Returns the new track's index; `None` at capacity or without an observation.
    fn split(&mut self, ti: usize, raw: i64, now: i64, plate_box: BBox) -> Option<usize> {
        let seq = self.frame_seq;
        let (fw, fh) = self.frame_dims;
        let frame_vehicle = self.tracks.get(ti).filter(|t| t.frame.seq == seq && !t.split_off)?.frame.vehicle;
        let ni = self.spawn(raw, now, seq)?;
        let t = self.tracks.get_mut(ni)?;
        t.hits = 1;
        t.plate = Some(Kinematics::new(plate_box, now));
        t.first_plate_box = Some(plate_box);
        t.plate_path.push(now, &plate_box, fw, fh);
        if let Some((_, vb)) = frame_vehicle {
            t.vehicle = Some(Kinematics::new(vb, now));
            t.first_vehicle_box = Some(vb);
            t.vehicle_path.push(now, &vb, fw, fh);
            t.anchor = Some((vb, plate_box));
            let frame_area = fw as f32 * fh as f32;
            t.max_vehicle_area_frac = if frame_area > 0.0 { unit(vb.area() / frame_area) } else { 1.0 };
        }
        t.frame = FrameObs { seq, vehicle: frame_vehicle, ..FrameObs::default() };
        if let Some(old) = self.tracks.get_mut(ti) {
            old.split_off = true;
        }
        self.stats.tracks_split = self.stats.tracks_split.saturating_add(1);
        Some(ni)
    }

    // ---- ending and emitting -----------------------------------------------------------

    /// Ended: unseen longer than `max_missed_ms` after enough missed frames (one is enough
    /// once the prediction has left the view), or unseen for [`STALE_FACTOR`] times as long
    /// whatever was analysed.
    fn is_ended(&self, t: &Track, now: i64) -> bool {
        if t.split_off {
            return true;
        }
        let unseen = now.saturating_sub(t.last_mono);
        let max = self.cfg.max_missed_ms;
        if unseen <= max {
            return false;
        }
        t.misses >= self.cfg.min_missed_frames
            || unseen > max.saturating_mul(STALE_FACTOR)
            || (t.misses >= 1 && out_of_view(t.vehicle.or(t.plate).map(|k| k.predict(now)), self.frame_dims))
    }

    /// Closes ended tracks (all tracks when `force` is set), emitting their events.
    fn end_tracks(&mut self, now: i64, force: Option<EmitReason>) {
        let mut any = false;
        for i in 0..self.tracks.len() {
            let Some(t) = self.tracks.get(i) else { break };
            let reason = match (self.is_ended(t, now), force) {
                (true, _) => EmitReason::TrackEnded,
                (false, Some(reason)) => reason,
                (false, None) => continue,
            };
            any = true;
            self.close(i, reason, now);
        }
        if any {
            self.tracks.retain(|t| !t.ended);
        }
    }

    /// Closes the oldest track that reached `max_track_age_ms` (one per frame, so vehicles
    /// that arrived together are not re-tracked and re-read all at once).
    fn age_out(&mut self, now: i64) {
        let max_age = self.cfg.max_track_age_ms;
        if max_age <= 0 {
            return;
        }
        let oldest = self
            .tracks
            .iter()
            .enumerate()
            .filter(|(_, t)| now.saturating_sub(t.first_mono) >= max_age)
            .min_by_key(|(_, t)| (t.first_mono, t.id))
            .map(|(i, _)| i);
        let Some(i) = oldest else { return };
        self.stats.tracks_aged_out = self.stats.tracks_aged_out.saturating_add(1);
        self.close(i, EmitReason::MaxAge, now);
        self.tracks.retain(|t| !t.ended);
    }

    /// Emits track `i`'s event for `reason` (if it has not emitted and qualifies), updates
    /// the dedupe record it belongs to and marks it ended.
    fn close(&mut self, i: usize, reason: EmitReason, now: i64) {
        match self.try_emit(i, reason, now) {
            Some(event) => self.push_pending(event),
            None => {
                if self.tracks.get(i).is_some_and(|t| !t.done) {
                    self.stats.tracks_discarded = self.stats.tracks_discarded.saturating_add(1);
                    self.skip(i, reason, SkipReason::Unqualified);
                }
            }
        }
        self.close_dedupe_record(i);
        if let Some(t) = self.tracks.get_mut(i) {
            t.ended = true;
        }
    }

    /// What is known now about a vehicle still in view that has no event yet; `None` for a
    /// plate without a vehicle and for one that looks like a vehicle already reported.
    #[must_use]
    pub fn glimpse(&self, track_id: u64) -> Option<VehicleEvent> {
        let t = self.index_of(track_id).and_then(|i| self.tracks.get(i))?;
        let open = !t.done && !t.ended && t.absorbed_into.is_none() && t.vehicle.is_some() && t.classes.top().is_some();
        let new = open && self.qualifies(t, EmitReason::TrackEnded) && self.find_duplicate(t, t.last_mono).is_none();
        new.then(|| {
            let mut event = t.event(EmitReason::TrackEnded);
            event.same_as = self.unsure_entry(t, t.last_mono);
            if self.has_plate_of_another(t) {
                event.plate = None;
                event.plate_bbox = None;
                event.read_plate_bbox = None;
            }
            event
        })
    }

    /// The plate of `t` was already reported for another vehicle: `t` is a vehicle of its
    /// own, reported without a plate, so that each plate is reported once.
    fn has_plate_of_another(&self, t: &Track) -> bool {
        let Some(v) = t.vote.as_ref().filter(|v| !v.text.is_empty()) else { return false };
        self.recent.iter().any(|r| {
            r.owner != t.id
                && r.text.as_deref() == Some(v.text.as_str())
                && t.last_mono.saturating_sub(self.record_state(r).2) <= self.cfg.dedupe_window_ms
                && self.two_vehicles(t, r)
        })
    }

    /// Remembers a track that gets no event (the newest [`MAX_PENDING`]).
    fn skip(&mut self, i: usize, reason: EmitReason, why: SkipReason) {
        if let Some(t) = self.tracks.get(i).filter(|_| self.skipped.len() < MAX_PENDING) {
            self.skipped.push((t.event(reason), why));
        }
    }

    /// What the tracks that got no event of their own looked like, and why, since the last
    /// call. Every track id is in an event, in this list, merged or split off.
    pub fn take_skipped(&mut self) -> Vec<(VehicleEvent, SkipReason)> {
        std::mem::take(&mut self.skipped)
    }

    /// The track may emit for `reason`: enough hits (or, at its end, a confident plate)
    /// and either a plate vote or, for plate-less events, a vehicle box that is large
    /// enough with `emit_without_plate` on.
    fn qualifies(&self, t: &Track, reason: EmitReason) -> bool {
        let has_plate = t.vote.is_some();
        let final_call = matches!(reason, EmitReason::TrackEnded | EmitReason::Flush);
        // a fast vehicle seen once: enough at its end when the detector was sure of it
        let sure_single = final_call && t.vehicle.is_some() && t.classes.top().is_some_and(|(_, c)| c >= self.cfg.single_hit_conf);
        if t.hits < self.cfg.min_hits && !(final_call && has_plate && t.confident) && !sure_single {
            return false;
        }
        has_plate
            || (self.cfg.emit_without_plate
                && t.vehicle.is_some()
                && t.max_vehicle_area_frac >= self.cfg.min_vehicle_area_frac
                && self.clear_without_plate(t))
    }

    /// See [`TrackerConfig::no_plate_conf`].
    fn clear_without_plate(&self, t: &Track) -> bool {
        let least = self.cfg.no_plate_conf;
        let seen = t.photo.is_some_and(|p| p.whole) || t.last_mono - t.first_mono >= NO_PLATE_MS;
        least <= 0.0 || (seen && t.classes.top().is_some_and(|(_, c)| c >= least))
    }

    /// Emits track `i` for `reason` unless it is done, does not qualify or duplicates a
    /// recent event (then it is suppressed and done).
    fn try_emit(&mut self, i: usize, reason: EmitReason, now: i64) -> Option<VehicleEvent> {
        let t = self.tracks.get(i)?;
        if t.done || !self.qualifies(t, reason) {
            return None;
        }
        if let Some(owner) = self.find_duplicate(t, now) {
            let t = self.tracks.get_mut(i)?;
            t.done = true;
            t.dedupe_owner = Some(owner);
            self.stats.events_suppressed = self.stats.events_suppressed.saturating_add(1);
            self.skip(i, reason, SkipReason::Repeat(owner));
            return None;
        }
        let borrowed = self.has_plate_of_another(t);
        let same_as = self.unsure_entry(t, now).filter(|_| !borrowed);
        if borrowed && !matches!(reason, EmitReason::TrackEnded | EmitReason::Flush) {
            return None;
        }
        let vote = t.vote.as_ref().filter(|_| !borrowed);
        let mut event = t.event(reason);
        if borrowed {
            event.plate = None;
            event.plate_bbox = None;
            event.read_plate_bbox = None;
        }
        event.same_as = same_as;
        let record = Recent {
            owner: t.id,
            text: vote.map(|v| v.text.clone()),
            plate_valid: vote.is_some_and(|v| v.valid),
            sure: vote.is_some() && sure(t),
            class: t.classes.top().map(|(label, _)| label.to_owned()),
            last_vehicle: t.last_vehicle_box(),
            motion: t.vehicle,
            last_plate: t.last_plate_box(),
            last_mono: t.last_mono,
        };
        self.push_recent(record, now);
        if let Some(owner) = same_as {
            for r in self.recent.iter_mut().filter(|r| r.owner == owner) {
                r.sure = true;
            }
            self.skip(i, reason, SkipReason::Repeat(owner));
        }
        let t = self.tracks.get_mut(i)?;
        t.done = true;
        t.dedupe_owner = Some(t.id);
        self.stats.events_emitted = self.stats.events_emitted.saturating_add(1);
        Some(event)
    }

    /// The owner of a recent event that `t` duplicates.
    ///
    /// * The same plate text, emitted for a vehicle last seen at most `dedupe_window_ms`
    ///   ago, or one that differs only by look-alike characters within `DEDUPE_MISREAD_MS`.
    /// * Or `t` continues the vehicle it started from ([`Track::predecessor`]) and adds
    ///   nothing new: a plate at most one character from that event's (not a valid plate
    ///   where it had an invalid one), or no plate at all when the vehicle class agrees
    ///   and the track started within [`continuation_window`](Self::continuation_window),
    ///   unless that vehicle was driving on or was seen beside this one ([`Link::other`]).
    ///   A plate where that event had none is never a duplicate.
    fn find_duplicate(&self, t: &Track, now: i64) -> Option<u64> {
        let window = self.cfg.dedupe_window_ms;
        if window <= 0 {
            return None;
        }
        let vote = t.vote.as_ref().filter(|v| !v.text.is_empty());
        if self.unsure_entry(t, now).is_some() {
            return None;
        }
        if let Some(v) = vote {
            for r in &self.recent {
                if r.owner == t.id || r.text.as_deref() != Some(v.text.as_str()) || self.two_vehicles(t, r) {
                    continue;
                }
                let (_, _, last_mono) = self.record_state(r);
                if now.saturating_sub(last_mono) <= window {
                    return Some(r.owner);
                }
            }
            for r in &self.recent {
                let Some(earlier) = r.text.as_deref().filter(|_| r.owner != t.id && (r.plate_valid || !v.valid) && !self.two_vehicles(t, r)) else { continue };
                let (_, _, last_mono) = self.record_state(r);
                if now.saturating_sub(last_mono) <= window.min(DEDUPE_MISREAD_MS) && same_class(t, r) && ocr_distance(&v.text, earlier) <= DEDUPE_MISREAD_DIST {
                    return Some(r.owner);
                }
            }
        }
        let link = t.predecessor?;
        let r = self.recent.iter().find(|r| r.owner == link.owner)?;
        if two_wheels(t.classes.top().map(|c| c.0)) != two_wheels(r.class.as_deref()) {
            return None;
        }
        let continued = match (vote, r.text.as_deref()) {
            (None, _) => !link.other && link.gap_ms <= self.continuation_window() && same_class(t, r),
            (Some(v), Some(earlier)) => {
                let upgrade = v.valid && !r.plate_valid;
                !upgrade && ocr_distance(&v.text, earlier) <= DEDUPE_FUZZY_DIST
            }
            (Some(_), None) => false,
        };
        continued.then_some(link.owner)
    }

    /// The owner of a recent event with the plate of `t` that was not certain then, while `t`
    /// is certain of it now: the event of `t` takes its place ([`VehicleEvent::same_as`]).
    fn unsure_entry(&self, t: &Track, now: i64) -> Option<u64> {
        let v = t.vote.as_ref().filter(|v| v.valid && sure(t))?;
        let window = self.cfg.dedupe_window_ms;
        let mut found = None;
        for r in &self.recent {
            if r.owner == t.id || r.text.as_deref() != Some(v.text.as_str()) || self.two_vehicles(t, r) || now.saturating_sub(self.record_state(r).2) > window {
                continue;
            }
            if r.sure {
                return None;
            }
            found = Some(r.owner);
        }
        found.filter(|_| window > 0)
    }

    /// `t` and the emitted vehicle `r` are surely two vehicles, whatever their plates say: a
    /// two-wheeler and something larger, or both in view at once at different places. In dense
    /// traffic the plate of the scooter in front is easily read as that of the car behind it.
    fn two_vehicles(&self, t: &Track, r: &Recent) -> bool {
        let (last_box, _, last_mono) = self.record_state(r);
        let (Some(mine), Some(theirs)) = (t.last_vehicle_box(), last_box) else { return false };
        if two_wheels(t.classes.top().map(|c| c.0)) != two_wheels(r.class.as_deref()) {
            return true;
        }
        // two boxes of one vehicle lie on each other
        (t.last_mono - last_mono).abs() <= SAME_TIME_MS && mine.iou(&theirs) < OTHER_CLASS_IOU
    }

    /// Longest gap after which a plate-less track still continues an emitted vehicle:
    /// `STALE_FACTOR x max_missed_ms`, at least [`CONTINUATION_MIN_WINDOW_MS`], at most
    /// `dedupe_window_ms`.
    fn continuation_window(&self) -> i64 {
        self.cfg
            .max_missed_ms
            .saturating_mul(STALE_FACTOR)
            .max(CONTINUATION_MIN_WINDOW_MS)
            .min(self.cfg.dedupe_window_ms)
    }

    /// Last boxes and last sighting of the vehicle of dedupe record `r`: from its live
    /// owner track when that saw it last, else from the record.
    fn record_state(&self, r: &Recent) -> (Option<BBox>, Option<BBox>, i64) {
        let live = self
            .index_of(r.owner)
            .and_then(|i| self.tracks.get(i))
            .filter(|o| o.absorbed_into.is_none() && !o.split_off);
        match live {
            Some(o) if o.last_mono >= r.last_mono => (o.last_vehicle_box(), o.last_plate_box(), o.last_mono),
            _ => (r.last_vehicle, r.last_plate, r.last_mono),
        }
    }

    /// Links the tracks created in this frame to the emitted vehicle they continue: one
    /// last seen before this frame, at most `dedupe_window_ms` ago, where the new track's
    /// first box overlaps its last one with a similar size (the most recent such vehicle).
    /// A new track that absorbed an older one in this frame keeps that track's link (or
    /// none): the object did not start now.
    fn link_new_tracks(&mut self, seq: u64, now: i64) {
        let window = self.cfg.dedupe_window_ms;
        if window <= 0 || self.recent.is_empty() {
            return;
        }
        for i in 0..self.tracks.len() {
            let Some(t) = self.tracks.get(i) else { break };
            let started_now = t.created_seq == seq && t.first_mono >= now;
            if !started_now || t.absorbed_into.is_some() || t.predecessor.is_some() {
                continue;
            }
            let mut best: Option<Link> = None;
            for r in &self.recent {
                if r.owner == t.id {
                    continue;
                }
                let (last_vehicle, last_plate, last_mono) = self.record_state(r);
                let gap_ms = now.saturating_sub(last_mono);
                if gap_ms <= 0 || gap_ms > window {
                    continue;
                }
                let same_spot = continues(t.first_vehicle_box, last_vehicle, DEDUPE_VEHICLE_IOU)
                    || continues(t.first_plate_box, last_plate, DEDUPE_PLATE_IOU);
                if same_spot && best.is_none_or(|b| gap_ms < b.gap_ms) {
                    best = Some(Link { owner: r.owner, gap_ms, other: self.last_motion(r).is_some_and(|k| k.motion(now).velocity.is_none() || k.travel(now) >= DROVE_ON_DIAG) });
                }
            }
            if let Some(t) = self.tracks.get_mut(i) {
                t.predecessor = best;
            }
        }
    }

    /// The movement of the vehicle of dedupe record `r` when it was last seen.
    fn last_motion(&self, r: &Recent) -> Option<Kinematics> {
        let live = self.index_of(r.owner).and_then(|i| self.tracks.get(i)).filter(|o| o.absorbed_into.is_none() && !o.split_off);
        live.filter(|o| o.last_mono >= r.last_mono).map_or(r.motion, |o| o.vehicle)
    }

    /// Marks tracks seen in this frame together with, but apart from, the vehicle they seemed
    /// to continue: they are two vehicles.
    fn tell_apart(&mut self, seq: u64) {
        for i in 0..self.tracks.len() {
            let Some(t) = self.tracks.get(i) else { break };
            let (Some(link), Some(mine)) = (t.predecessor.filter(|l| !l.other), t.vehicle_box_in(seq)) else { continue };
            let beside = self.tracks.iter().any(|o| {
                o.id != t.id
                    && o.absorbed_into.is_none()
                    && (o.id == link.owner || o.dedupe_owner == Some(link.owner))
                    && o.vehicle_box_in(seq).is_some_and(|b| b.iou(&mine) < APART_IOU)
            });
            if let (true, Some(l)) = (beside, self.tracks.get_mut(i).and_then(|t| t.predecessor.as_mut())) {
                l.other = true;
            }
        }
    }

    /// Copies a finished track's final position into the dedupe record it belongs to, so
    /// a vehicle that keeps being re-tracked in place stays recognised. Not for a track
    /// that was split off: its last position belongs to another vehicle.
    fn close_dedupe_record(&mut self, i: usize) {
        let Some(t) = self.tracks.get(i).filter(|t| !t.split_off) else { return };
        let Some(owner) = t.dedupe_owner else { return };
        let (last_vehicle, motion, last_plate, last_mono) = (t.last_vehicle_box(), t.vehicle, t.last_plate_box(), t.last_mono);
        if let Some(r) = self.recent.iter_mut().find(|r| r.owner == owner) {
            if last_mono >= r.last_mono {
                r.last_vehicle = last_vehicle;
                r.motion = motion;
                r.last_plate = last_plate;
                r.last_mono = last_mono;
            }
        }
    }

    fn push_recent(&mut self, record: Recent, now: i64) {
        self.prune_recent(now);
        if self.recent.len() >= MAX_RECENT {
            if let Some(oldest) = self.recent.iter().enumerate().min_by_key(|(_, r)| r.last_mono).map(|(i, _)| i) {
                self.recent.remove(oldest);
            }
        }
        self.recent.push(record);
    }

    /// Forgets records whose vehicle is gone, outside the window and not continued by a
    /// live track.
    fn prune_recent(&mut self, now: i64) {
        let window = self.cfg.dedupe_window_ms;
        let mut referenced = std::mem::take(&mut self.referenced);
        referenced.clear();
        referenced.extend(self.tracks.iter().flat_map(|t| [t.predecessor.map(|l| l.owner), t.dedupe_owner]).flatten());
        referenced.sort_unstable();
        referenced.dedup();
        let tracks = &self.tracks;
        self.recent.retain(|r| {
            now.saturating_sub(r.last_mono) <= window
                || referenced.binary_search(&r.owner).is_ok()
                || tracks.binary_search_by_key(&r.owner, |t| t.id).is_ok()
        });
        self.referenced = referenced;
    }

    fn push_pending(&mut self, event: VehicleEvent) {
        if self.pending.len() >= MAX_PENDING {
            self.pending.remove(0);
            self.stats.events_dropped = self.stats.events_dropped.saturating_add(1);
        }
        self.pending.push(event);
    }
}

/// Plate quality in `0..=1`; `None` for a non-finite value, which is never planned for
/// OCR. The single definition used for planning, the frame cache and detection ranking.
fn plate_quality(q: f32) -> Option<f32> {
    q.is_finite().then(|| q.clamp(0.0, 1.0))
}

/// The quick, budgeted OCR is over for `t`: emitted or suppressed, confident, or out of
/// budget. Only identity checks and late reads ([`LATE_READ_FACTOR`]) may read its plate.
fn only_verify(t: &Track, budget: u32) -> bool {
    t.done || t.confident || t.ocr_attempts >= budget
}

/// The box keeps clear of the edges of the frame: the vehicle is not cut off.
fn in_frame(b: &BBox, (w, h): (u32, u32)) -> bool {
    let (w, h) = (w as f32, h as f32);
    let m = (w.max(h) * EDGE_FRAC).max(2.0);
    w <= 0.0 || h <= 0.0 || (b.x1 > m && b.y1 > m && b.x2 < w - m && b.y2 < h - m)
}

/// Share of `b` not hidden by the vehicle standing most in front of it (one whose box ends
/// lower in the picture is nearer to the camera).
fn visible(b: &BBox, all: &[BBox]) -> f32 {
    let hidden = all.iter().filter(|o| o.y2 > b.y2).map(|o| {
        let (w, h) = (o.x2.min(b.x2) - o.x1.max(b.x1), o.y2.min(b.y2) - o.y1.max(b.y1));
        w.max(0.0) * h.max(0.0)
    });
    1.0 - (hidden.fold(0.0, f32::max) / b.area().max(1.0)).min(1.0)
}

fn two_wheels(class: Option<&str>) -> bool {
    class.is_some_and(|c| c.eq_ignore_ascii_case("motorcycle") || c.eq_ignore_ascii_case("bicycle"))
}

/// Cost added, and IoU required, when the detection's class contradicts the track's class.
fn class_conflict(t: &Track, det: &VehicleDet) -> (f32, f32) {
    let class = det.class_name.trim();
    if class.is_empty() || class.eq_ignore_ascii_case("unknown") {
        return (0.0, 0.0);
    }
    match t.classes.top() {
        Some((label, conf)) if !label.eq_ignore_ascii_case(class) => {
            let sure = conf >= 0.5 && unit(det.class_conf) >= 0.5;
            let need = match (two_wheels(Some(label)), two_wheels(Some(class))) {
                (true, true) => 0.0, // a motorcycle from behind is easily called a bicycle
                (false, false) => OTHER_CLASS_IOU,
                _ => OTHER_KIND_IOU,
            };
            (if sure { CLASS_MISMATCH_COST } else { 0.0 }, need)
        }
        _ => (0.0, 0.0),
    }
}

/// Two accepted reads of its own agree on the plate of `t`, or one very certain read.
fn sure(t: &Track) -> bool {
    t.confident || t.own_support >= 2
}

/// The track's plate is established: accepted and emitted, confident or read twice.
fn established(t: &Track, vote: &anpr_plate::VoteResult) -> bool {
    vote.valid && (t.done || t.confident || vote.support >= 2)
}

/// A read (normalised `text`) showing that `t` now follows another vehicle: accepted,
/// confident and clearly different from the track's established plate.
fn conflicts(t: &Track, text: &str, valid: bool, conf: f32) -> bool {
    valid
        && !text.is_empty()
        && conf >= SPLIT_MIN_CONF
        && t.vote.as_ref().is_some_and(|v| {
            let limit = if t.done || t.confident || t.own_support >= 2 { 1 } else { GUESS_MIN_DIGITS };
            established(t, v) && ocr_distance(text, &v.text) >= SPLIT_MIN_DISTANCE && last_four_differ(text, &v.text) >= limit
        })
}

/// In how many of the last four places two plates differ. The same vehicle misread in its
/// first letters (`GJ02CT6929` for `UP82AT6929`) keeps its number: it is not another vehicle.
fn last_four_differ(a: &str, b: &str) -> usize {
    let (mut a, mut b) = (a.bytes().rev(), b.bytes().rev());
    (0..4).filter(|_| a.next() != b.next()).count()
}

/// The vehicle class of `t` agrees with the dedupe record's (or either is unknown).
fn same_class(t: &Track, r: &Recent) -> bool {
    match (t.classes.top(), r.class.as_deref()) {
        (Some((mine, _)), Some(theirs)) => mine.eq_ignore_ascii_case(theirs),
        _ => true,
    }
}

/// A new track's `first` box continues `last` (where an emitted vehicle was last seen):
/// overlap of at least `min_iou` and a linear size ratio of at most
/// [`CONTINUATION_MAX_SIZE_RATIO`].
fn continues(first: Option<BBox>, last: Option<BBox>, min_iou: f32) -> bool {
    matches!((first, last), (Some(a), Some(b))
        if a.iou(&b) >= min_iou && a.size_ratio(&b) <= CONTINUATION_MAX_SIZE_RATIO)
}

/// Vehicle box `va` moved and scaled the way its plate moved from `pa` to `pb`.
fn carry(va: BBox, pa: BBox, pb: BBox) -> Option<BBox> {
    let ratio = (pb.area() / pa.area()).sqrt();
    let r = if ratio.is_finite() && ratio > 0.0 { ratio.clamp(0.5, 2.0) } else { 1.0 };
    let ((vx, vy), (ax, ay), (bx, by)) = (va.center(), pa.center(), pb.center());
    let carried = BBox::from_center(bx + (vx - ax) * r, by + (vy - ay) * r, va.w() * r, va.h() * r);
    carried.is_finite().then_some(carried)
}

/// The predicted box has (almost) left a frame of size `dims` (never when it is unknown).
fn out_of_view(pred: Option<BBox>, (w, h): (u32, u32)) -> bool {
    pred.and_then(|b| b.visible_fraction(w, h)).is_some_and(|f| f < OUT_OF_VIEW_FRAC)
}

/// Sorts detection indices by rank, strongest first (ties: input order).
fn sort_by_rank(order: &mut [usize], dets: &[Option<Det>]) {
    let rank = |i: usize| dets.get(i).copied().flatten().map_or(f32::MIN, |d| d.rank);
    order.sort_by(|&a, &b| rank(b).total_cmp(&rank(a)).then(a.cmp(&b)));
}

/// Keeps only the [`MAX_DETS_PER_FRAME`] strongest detections.
fn cap_detections(dets: &mut [Option<Det>], order: &mut Vec<usize>) {
    if dets.iter().filter(|d| d.is_some()).count() <= MAX_DETS_PER_FRAME {
        return;
    }
    order.clear();
    order.extend(dets.iter().enumerate().filter(|(_, d)| d.is_some()).map(|(i, _)| i));
    sort_by_rank(order, dets);
    for &i in order.iter().skip(MAX_DETS_PER_FRAME) {
        if let Some(d) = dets.get_mut(i) {
            *d = None;
        }
    }
}

/// Two distinct mutable elements.
fn two_mut<T>(v: &mut [T], i: usize, j: usize) -> Option<(&mut T, &mut T)> {
    if i == j || i >= v.len() || j >= v.len() {
        return None;
    }
    if i < j {
        let (head, tail) = v.split_at_mut(j);
        Some((head.get_mut(i)?, tail.first_mut()?))
    } else {
        let (head, tail) = v.split_at_mut(i);
        let (b, a) = (head.get_mut(j)?, tail.first_mut()?);
        Some((a, b))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plate_quality_is_sanitised_once() {
        assert_eq!(plate_quality(0.4), Some(0.4));
        assert_eq!(plate_quality(7.0), Some(1.0));
        assert_eq!(plate_quality(-1.0), Some(0.0));
        for q in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert_eq!(plate_quality(q), None, "{q}");
        }
    }

    #[test]
    fn continuation_needs_overlap_and_a_similar_size() {
        let car = BBox::new(540.0, 400.0, 740.0, 520.0);
        assert!(continues(Some(car), Some(car), DEDUPE_VEHICLE_IOU));
        // A bus at the same spot overlaps enough (IoU 0.70) and is only 1.2 times as
        // large: the class check of `find_duplicate` tells them apart.
        let bus = BBox::new(525.0, 370.0, 755.0, 520.0);
        assert!(continues(Some(bus), Some(car), DEDUPE_VEHICLE_IOU));
        // Overlapping enough (IoU 0.59) but 1.3 times as large: another vehicle.
        let truck = BBox::from_center(640.0, 460.0, 260.0, 156.0);
        assert!(truck.iou(&car) > DEDUPE_VEHICLE_IOU);
        assert!(!continues(Some(truck), Some(car), DEDUPE_VEHICLE_IOU));
        // Elsewhere, or unknown: no continuation.
        assert!(!continues(Some(BBox::new(0.0, 0.0, 200.0, 120.0)), Some(car), DEDUPE_VEHICLE_IOU));
        assert!(!continues(None, Some(car), DEDUPE_VEHICLE_IOU));
        assert!(!continues(Some(car), None, DEDUPE_VEHICLE_IOU));
    }

    #[test]
    fn continuation_window_bounds() {
        let tracker = |max_missed_ms: i64, dedupe_window_ms: i64| {
            Tracker::new(TrackerConfig { max_missed_ms, dedupe_window_ms, ..TrackerConfig::default() })
                .continuation_window()
        };
        assert_eq!(tracker(1_500, 30_000), 6_000);
        assert_eq!(tracker(200, 30_000), CONTINUATION_MIN_WINDOW_MS);
        assert_eq!(tracker(20_000, 30_000), 30_000);
        assert_eq!(tracker(1_500, 3_000), 3_000);
    }
}
