//! Vehicle tracking, OCR planning and plate voting for the ANPR pipeline: per-frame
//! detections in, **exactly one event per vehicle** out.
//!
//! One [`Tracker`] per camera. It is a pure state machine (no I/O, no threads, no clock of
//! its own: every call carries the frame or wall-clock timestamp) and never panics on any
//! input: non-finite boxes, out-of-range confidences, dangling links, backward
//! timestamps and hostile volumes are all handled.
//!
//! # Per-frame sequence
//!
//! ```
//! use anpr_track::{BBox, PlateDet, PlateRead, Tracker, TrackerConfig, VehicleDet};
//!
//! let mut tracker = Tracker::new(TrackerConfig::default());
//! let mut events = Vec::new();
//! for i in 0..8i64 {
//!     let ts = i * 200; // analysed frames may be irregularly spaced
//!     let x = 100.0 + 60.0 * i as f32;
//!     let vehicles = [VehicleDet {
//!         bbox: BBox::new(x, 300.0, x + 220.0, 440.0),
//!         conf: 0.9,
//!         class_name: "car".into(),
//!         class_conf: 0.8,
//!         color: None,
//!     }];
//!     let plates = [PlateDet {
//!         bbox: BBox::new(x + 80.0, 400.0, x + 150.0, 425.0),
//!         conf: 0.8,
//!         quality: 0.5 + 0.05 * i as f32,
//!         vehicle: Some(0), // the plate lies inside vehicles[0]
//!     }];
//!     // 1. associate
//!     let assoc = tracker.update(ts, 1280, 720, &vehicles, &plates);
//!     // 2. OCR only what the tracker asks for (your OCR engine here)
//!     let reads: Vec<(usize, PlateRead)> = tracker
//!         .plan_ocr(&assoc, &plates)
//!         .into_iter()
//!         .map(|k| (k, PlateRead { text: "KA 05 MN 1234".into(), conf: 0.93, valid: true }))
//!         .collect();
//!     // 3. vote (keep this frame as evidence for the returned track ids)
//!     tracker.add_reads(ts, &assoc, &reads);
//!     // 4. collect finished vehicles
//!     events.extend(tracker.take_events(ts));
//! }
//! events.extend(tracker.flush(2_000));
//! assert_eq!(events.len(), 1);
//! assert_eq!(events[0].plate.as_ref().map(|p| p.text.as_str()), Some("KA05MN1234"));
//! assert_eq!(events[0].vehicle_class, "car");
//! ```
//!
//! Keep the frame for every id in [`FrameAssoc::evidence_improved`] and in the return
//! value of [`Tracker::add_reads`]: the event's [`VehicleEvent::best_ts_ms`],
//! `vehicle_bbox` and `plate_bbox` refer to the last such frame of its track.
//!
//! Callers that keep their own per-track state keyed by the ids of [`FrameAssoc`] (for
//! example a log of the OCR reads, to confirm plates) stay consistent without further
//! work: an early ([`EmitReason::Confident`]) event is only emitted once the reads made
//! under the event's own track id are confident. [`FrameAssoc::merged`] and
//! [`Tracker::last_splits`] tell which state to move when tracks merge or split, and
//! [`VehicleEvent::plate_reads_accepted`] lets the plate's support be counted from the
//! event alone.
//!
//! # Behaviour
//!
//! * **Vehicle-centric tracks.** A plate linked to a vehicle detection
//!   ([`PlateDet::vehicle`]) joins that vehicle's track. Unlinked plates follow
//!   plate-bearing tracks or start *plate-only* tracks (gate cameras with close-up
//!   plates). When a later frame links such a plate to a vehicle, the two tracks merge
//!   ([`FrameAssoc::merged`]).
//! * **Irregular frame gaps.** Motion gating spaces analysed frames 100-2000 ms apart.
//!   Boxes are predicted with constant velocity scaled by the real elapsed time. The
//!   association cost blends `1 - IoU` with the normalised centre distance, under a gate
//!   that widens with the gap and follows the direction of travel (a moving vehicle is
//!   not looked for behind where it was, nor far to the side). Assignment is globally
//!   optimal (Hungarian, with "unmatched" as an option, so a good match is never traded
//!   for two poor ones). A ByteTrack-style second pass lets low-confidence detections
//!   continue tracks without starting new ones. A track whose prediction has left the
//!   frame takes no detections, so a vehicle entering where another left starts its own
//!   track. While the vehicle detector misses a vehicle, its plate carries the vehicle
//!   box along.
//! * **OCR planning.** [`Tracker::plan_ocr`] selects at most one plate per track, within
//!   a budget, only when the crop is better than anything read before (or, while the
//!   track lacks a second supporting read, a comparable crop once per
//!   `reread_interval_ms`), and stops once the vote is confident. Planned crops that yield
//!   no text still spend budget. Optional identity checking
//!   ([`TrackerConfig::verify_interval_ms`], off by default) re-reads established plates
//!   with a backed-off interval and splits a track whose plate suddenly reads as another
//!   vehicle's.
//! * **Voting.** Reads are combined with [`anpr_plate::weighted_vote`]
//!   (confidence-weighted, format-aware, per-character consensus).
//! * **One event per track.** An event comes out when the vote becomes confident
//!   (early), when the track ends, when the track reaches `max_track_age_ms` and is
//!   closed (a parked vehicle), or on [`Tracker::flush`]. A track never emits twice. An
//!   event whose plate text was emitted on the camera within `dedupe_window_ms` is
//!   suppressed, and so is the event of a track that merely continues a recently emitted
//!   vehicle at the spot where it was last seen (a vehicle stopped at a barrier, a broken
//!   track, a parked vehicle re-tracked after `max_track_age_ms`) unless it brings a
//!   plate that event lacked.
//! * **Event content.** Conf-weighted majority class and colour, direction from the
//!   centroid path and box-size trend (movement of a few percent of the box size counts,
//!   so early events of slow vehicles get a direction; an event emitted before the
//!   vehicle moved measurably says `Unknown`, and `Stationary` needs three seconds
//!   without movement), and the evidence frame: best plate read (quality x confidence),
//!   else the largest vehicle box.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

mod assign;
mod direction;
mod geometry;
mod motion;
mod track;
mod tracker;
mod types;

pub use anpr_plate::VoteResult;
pub use geometry::{BBox, MAX_COORD, MIN_SIDE};
pub use tracker::Tracker;
pub use types::{
    Direction, EmitReason, FrameAssoc, NO_TRACK, PlateDet, PlateRead, SkipReason, TrackSplit, TrackView, TrackerConfig,
    TrackerStats, VehicleDet, VehicleEvent,
};
