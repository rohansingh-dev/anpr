//! Indian number-plate rules for the ANPR pipeline: normalisation, format validation,
//! digit-slot correction, temporal voting and OCR-aware fuzzy matching.
//!
//! The crate is a port of the Python reference `anpr/postprocess.py`. [`normalise`],
//! [`is_valid`], [`format_correct`] and [`majority_vote`] reproduce it exactly; the parity
//! corpus `tests/vectors.json` (generated from the original module by
//! `tests/gen_vectors.py`) is checked case by case in `tests/parity.rs`: every OCR label
//! of the project, mutated and synthetic variants, vote groups, and every Unicode code
//! point. The Unicode behaviour the reference gets from Python 3.11 (uppercasing,
//! whitespace) is frozen in tables, so it does not change with the Rust toolchain.
//!
//! On top of that the crate adds [`classify`] / [`parse`] (format, state and RTO),
//! [`state_name`], the confidence-weighted [`weighted_vote`] with per-character
//! consensus, and [`ocr_distance`] / [`fuzzy_match`] for watch lists and searches.
//!
//! Everything is pure (no I/O, no global mutable state) and never panics on any input.
//! Work is bounded on arbitrary input: voting ignores reads longer than [`MAX_VOTE_LEN`]
//! and the distance functions compare texts longer than [`MAX_DISTANCE_LEN`] for
//! equality only. Regexes are compiled once, on first use.
//!
//! # Formats
//!
//! | [`PlateFormat`] | Layout (normalised) | Example |
//! |---|---|---|
//! | `Standard` | state, 2 digits, 1-3 letters, 4 digits | `KA05MN1234` |
//! | `Bharat` | year, `BH`, 4 digits, 1-2 letters | `21BH2345AA` |
//! | `TradeCert` | state, 2 digits, `TC`, 1-4 digits, optional letter | `MH20TC744A` |
//! | `Temporary` | `T`, MMYY, state, 3-4 digits, 1-2 letters | `T1026HR4321A` |
//! | `TemporaryKl` | state, 2 digits, letter, `TEMP`, 3-4 digits | `KL39PTEMP7834` |
//! | `BharatTrade` | year, `BH`, 4 digits, `TC` | `25BH9465TC` |
//! | `Military` | 2 digits, letter, 5-6 digits, letter | `26A123456X` |
//! | `Diplomatic` | 2-3 digits, `CD`/`CC`/`UN`, 1-4 digits, optional letter | `77CD01` |
//! | `Legacy` | state code head and a 4-digit tail (fallback) | `DL3CAB1234` |
//!
//! Two-row (bike) plates read top-to-bottom need no special handling: whitespace and
//! line breaks are dropped by [`normalise`].
//!
//! # Example
//!
//! ```
//! use anpr_plate::{parse, weighted_vote, PlateFormat, WeightedRead};
//!
//! let info = parse("ka 05 mn 1234");
//! assert_eq!(info.text, "KA05MN1234");
//! assert_eq!(info.format, PlateFormat::Standard);
//! assert_eq!(info.state_name, Some("Karnataka"));
//! assert_eq!(info.rto_code.as_deref(), Some("KA05"));
//!
//! let vote = weighted_vote(&[
//!     WeightedRead::new("KA05MN1234", 0.92, 0.7),
//!     WeightedRead::new("KA05MN1234", 0.88, 0.9),
//! ])
//! .expect("two usable reads");
//! assert_eq!(vote.text, "KA05MN1234");
//! assert!(vote.score > 0.9 && vote.valid);
//! ```

#![forbid(unsafe_code)]
#![warn(missing_docs)]

mod distance;
mod rules;
mod states;
mod vote;

pub use distance::{MAX_DISTANCE_LEN, fuzzy_match, ocr_distance};
pub use rules::{PlateFormat, PlateInfo, classify, format_correct, is_valid, normalise, parse};
pub use states::{STATES, state_name};
pub use vote::{MAX_VOTE_LEN, VoteResult, WeightedRead, majority_vote, supports, weighted_vote};
