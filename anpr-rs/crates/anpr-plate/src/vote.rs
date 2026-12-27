//! Temporal voting over several OCR reads of the same plate.

use std::{
    cmp::Ordering,
    collections::{BTreeMap, HashMap},
};

use serde::{Deserialize, Serialize};

use crate::{
    distance::{ocr_distance, within},
    rules::{classify_normalised, confuse_digit, format_correct, is_delhi, is_regular, normalise},
};

/// Python's `str.isspace()` as the reference runs it (Python 3.11, Unicode 14.0): exactly
/// these 29 code points. Spelled out rather than derived from `char::is_whitespace`, which
/// lacks the information separators U+001C..U+001F and follows the toolchain's Unicode
/// version. `tests/parity.rs` checks the set against the reference for every code point.
const fn is_python_whitespace(c: char) -> bool {
    matches!(
        c,
        '\u{0009}'..='\u{000D}'
            | '\u{001C}'..='\u{0020}'
            | '\u{0085}'
            | '\u{00A0}'
            | '\u{1680}'
            | '\u{2000}'..='\u{200A}'
            | '\u{2028}'
            | '\u{2029}'
            | '\u{202F}'
            | '\u{205F}'
            | '\u{3000}'
    )
}

/// Plain majority vote over raw OCR reads; exact port of the reference `majority_vote`.
///
/// Reads that are empty or whitespace-only (Python `str.strip()`) are skipped, the rest are
/// [`normalise`]d and counted. The most frequent text wins, ties going to the text seen
/// first. When `use_regex` is set and the winner has fewer than `min_agree` votes, the most
/// frequent [`is_valid`](crate::is_valid) text is returned instead (if any). Returns
/// `(text, votes)`, or `None` when no read is left.
///
/// Faithful to the reference, a read made only of separators (e.g. `"---"`) is *not*
/// skipped and votes for the empty string. [`weighted_vote`] is the better choice for new
/// code.
///
/// ```
/// use anpr_plate::majority_vote;
/// let reads = ["KA05MN1234", "KA05MN1284", "ka 05 mn 1234"];
/// assert_eq!(majority_vote(&reads, 2, true), Some(("KA05MN1234".to_string(), 2)));
/// assert_eq!(majority_vote(&["XX1", "KA05MN1234"], 2, true), Some(("KA05MN1234".to_string(), 1)));
/// assert_eq!(majority_vote(&[], 2, true), None);
/// ```
pub fn majority_vote(reads: &[&str], min_agree: usize, use_regex: bool) -> Option<(String, usize)> {
    // collections.Counter: counts in first-occurrence order.
    let mut counts: Vec<(String, usize)> = Vec::new();
    let mut index: HashMap<String, usize> = HashMap::new();
    for read in reads {
        if !read.chars().any(|c| !is_python_whitespace(c)) {
            continue; // Python: `if r and r.strip()`
        }
        let text = normalise(read);
        match index.get(&text) {
            Some(&k) => {
                if let Some(entry) = counts.get_mut(k) {
                    entry.1 += 1;
                }
            }
            None => {
                index.insert(text.clone(), counts.len());
                counts.push((text, 1));
            }
        }
    }

    // most_common(1): `max` keeps the first of equal maxima.
    let mut best: Option<&(String, usize)> = None;
    for entry in &counts {
        if best.is_none_or(|b| entry.1 > b.1) {
            best = Some(entry);
        }
    }
    let (best_text, votes) = best?;

    if use_regex && *votes < min_agree {
        // most_common(): stable sort by count, descending.
        let mut ranked: Vec<&(String, usize)> = counts.iter().collect();
        ranked.sort_by(|a, b| b.1.cmp(&a.1));
        if let Some((text, n)) = ranked
            .into_iter()
            .find(|(text, _)| classify_normalised(text).is_valid())
        {
            return Some((text.clone(), *n));
        }
    }
    Some((best_text.clone(), *votes))
}

/// One OCR read of a plate crop, as fed to [`weighted_vote`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WeightedRead {
    /// Raw OCR text; the vote normalises and format-corrects it.
    pub text: String,
    /// OCR confidence in `0..=1`; values outside are clamped and NaN counts as 0.
    pub conf: f32,
    /// Crop quality in `0..=1` (sharpness x size); scales the read's weight between 0.5x
    /// (quality 0) and 1x (quality 1). Clamped like `conf`.
    pub quality: f32,
}

impl WeightedRead {
    /// Convenience constructor.
    pub fn new(text: impl Into<String>, conf: f32, quality: f32) -> Self {
        Self {
            text: text.into(),
            conf,
            quality,
        }
    }
}

/// Outcome of [`weighted_vote`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VoteResult {
    /// Winning plate text (normalised and format-corrected).
    pub text: String,
    /// Consensus confidence in `0..=1`: how strongly the reads back `text`, see
    /// [`weighted_vote`]. A single read scores its own OCR confidence.
    pub score: f32,
    /// Number of reads that agree with `text` at its least supported character position
    /// (every character of `text` is backed by at least this many reads).
    pub support: usize,
    /// Number of usable reads (non-empty after normalisation, at most
    /// [`MAX_VOTE_LEN`] characters).
    pub total: usize,
    /// `text` passes [`is_valid`](crate::is_valid).
    pub valid: bool,
}

/// Longest normalised read [`weighted_vote`] considers; longer reads cannot be plates and
/// are ignored (this also bounds the vote's memory use on hostile input).
pub const MAX_VOTE_LEN: usize = 32;

/// `A-Z0-9` alphabet size of normalised text.
const ALPHABET: usize = 36;
/// Index → character of the per-position weight tables.
const ALPHABET_CHARS: &[u8; ALPHABET] = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ";
/// Weight floor so that reads with zero confidence still break ties by count.
const MIN_WEIGHT: f32 = 1e-4;
/// Distinct read texts evaluated as candidates (the heaviest ones are kept).
const MAX_CANDIDATES: usize = 64;
/// Share of a read's weight credited to a candidate one insertion/deletion away.
const NEAR_MISS_CREDIT: f32 = 0.5;

/// Position of a normalised character in [`ALPHABET_CHARS`].
fn alphabet_index(c: u8) -> Option<usize> {
    match c {
        b'0'..=b'9' => Some(usize::from(c - b'0')),
        b'A'..=b'Z' => Some(usize::from(c - b'A') + 10),
        _ => None,
    }
}

/// Format strength of a text: strict formats beat the legacy fallback, which beats
/// regular numbers that the rules do not accept, which beat unrecognised text.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Tier {
    Invalid,
    /// Regular but not valid: a serial of three digits (`MH04CZ862`), an odd trade plate.
    Partial,
    Legacy,
    /// Every strict format, and Delhi's districts of one digit (`DL3SBS9880`).
    Strict,
}

impl Tier {
    fn of(text: &str) -> Self {
        let format = classify_normalised(text);
        if format.is_strict() || is_delhi(text) {
            Tier::Strict
        } else if format.is_valid() {
            Tier::Legacy
        } else if is_regular(text) {
            Tier::Partial
        } else {
            Tier::Invalid
        }
    }

    /// Multiplier on a candidate's support when choosing the winner ("format-valid reads
    /// are strongly preferred").
    fn selection_factor(self) -> f32 {
        match self {
            Tier::Strict => 1.0,
            Tier::Legacy | Tier::Partial => 0.6,
            Tier::Invalid => 0.15,
        }
    }

    /// Multiplier on the reported score: an invalid text is a weaker claim even when every
    /// read agrees on it (it is often a truncated or partial read).
    fn score_factor(self) -> f32 {
        match self {
            Tier::Strict => 1.0,
            Tier::Legacy => 0.9,
            Tier::Partial | Tier::Invalid => 0.5,
        }
    }
}

/// A usable read after normalisation and format correction.
struct Read {
    text: String,
    /// A whole regular number: its letters are letters, not misread digits.
    regular: bool,
    conf: f32,
    weight: f32,
}

/// Reads of one length with per-position, per-character weight sums.
struct Group {
    reads: Vec<usize>,
    table: Vec<[f32; ALPHABET]>,
    /// The part of `table` from reads that are not regular: there a letter may be a misread digit.
    loose: Vec<[f32; ALPHABET]>,
}

/// A text the vote may return.
struct Candidate {
    text: String,
    tier: Tier,
    first: usize,
    exact_weight: f32,
    exact_count: usize,
}

/// Ranking key of a candidate; compared lexicographically.
struct Rank {
    value: f32,
    tier: Tier,
    mass: f32,
    count: usize,
    weight: f32,
    first: usize,
}

impl Rank {
    fn compare(&self, other: &Rank) -> Ordering {
        self.value
            .total_cmp(&other.value)
            .then(self.tier.cmp(&other.tier))
            .then(self.mass.total_cmp(&other.mass))
            .then(self.count.cmp(&other.count))
            .then(self.weight.total_cmp(&other.weight))
            .then(other.first.cmp(&self.first)) // earlier is better
    }
}

/// Clamps to `0..=1`, mapping NaN to 0.
fn unit_interval(x: f32) -> f32 {
    if x.is_nan() { 0.0 } else { x.clamp(0.0, 1.0) }
}

/// Does a read character support candidate character `target`? Equal characters always do;
/// for strict-format candidates a letter that format correction maps onto a digit of the
/// candidate (`O` for `0`, `B` for `8`, ...) does too, because a strict format puts digits
/// only in digit slots. Callers pass `strict` = `false` for a read that is itself a regular
/// number: the `A` of `GJ1AX3162` does not support the `4` of `GJ14X3162`.
fn agrees(read: u8, target: u8, strict: bool) -> bool {
    read == target || (strict && target.is_ascii_digit() && confuse_digit(read) == target)
}

/// Pooled OCR confidence of reads that agree: noisy-OR where the strongest read counts
/// fully and every further read with exponent 1/2 (reads of one plate across frames make
/// correlated mistakes, so agreement is not treated as independent evidence).
#[derive(Debug, Clone, Copy)]
struct PooledConfidence {
    best: Option<f32>,
    rest: f32,
}

impl PooledConfidence {
    const EMPTY: Self = Self { best: None, rest: 1.0 };

    fn add(&mut self, conf: f32) {
        match self.best {
            None => self.best = Some(conf),
            Some(best) if conf > best => {
                self.rest *= (1.0 - best).sqrt();
                self.best = Some(conf);
            }
            Some(_) => self.rest *= (1.0 - conf).sqrt(),
        }
    }

    fn value(self) -> f32 {
        self.best.map_or(0.0, |best| 1.0 - (1.0 - best) * self.rest)
    }
}

/// Confidence-weighted vote over OCR reads of one plate.
///
/// 1. Every read is [`normalise`]d and [`format_correct`]ed; reads that end up empty
///    (empty, whitespace or separators only) or longer than [`MAX_VOTE_LEN`] are ignored.
///    A read weighs `conf x (0.5 + 0.5 x quality)`.
/// 2. Reads of equal length are aligned position by position; besides every distinct read
///    text, the per-character weighted consensus of each length group (format-corrected)
///    is a candidate, so a wrong character in one read is outvoted by the others even
///    when no single read is entirely right. The consensus is only proposed when every
///    position has a strict weighted majority *and* most of the group's weight comes from
///    reads at most one character away from it, so reads of different plates are never
///    stitched into a text nobody read.
/// 3. A candidate's support is the weight agreeing with it at its *weakest* position (same
///    length reads only), plus half the weight of reads exactly one insertion/deletion
///    away. It is multiplied by a format factor: strict formats and Delhi's districts of one
///    digit 1.0, the legacy fallback and regular numbers with a serial of three digits 0.6,
///    other text 0.15, so format-valid reads are strongly preferred. The highest
///    value wins; ties go to the stronger format, more support, then the earliest read.
///    A read that is a regular number supports only the characters it says.
/// 4. `score` = format factor (1.0 strict, 0.9 legacy, 0.5 invalid) x the minimum over
///    positions of *share x pooled confidence*: share = `A² / (A² + Σ rivals²)` with `A`
///    the agreeing weight and rivals the weight of each other character at that position
///    and of each distinct read of another length; pooled confidence is a tempered
///    noisy-OR of the agreeing reads' OCR confidences. A single read therefore scores its
///    own confidence, agreeing reads raise it, and 2-vs-1 on one character is about 0.75.
///
/// Returns `None` when no usable read remains. Deterministic for a given input order.
///
/// ```
/// use anpr_plate::{weighted_vote, WeightedRead};
/// let reads = [
///     WeightedRead::new("KA05MN1234", 0.90, 0.8),
///     WeightedRead::new("KA05MN1284", 0.93, 0.6), // one wrong character
///     WeightedRead::new("KAO5MN1234", 0.85, 0.9), // O in a digit slot is corrected
/// ];
/// let vote = weighted_vote(&reads).expect("usable reads");
/// assert_eq!(vote.text, "KA05MN1234");
/// assert_eq!((vote.support, vote.total), (2, 3));
/// assert!(vote.valid && vote.score > 0.5 && vote.score < 0.9);
/// ```
pub fn weighted_vote(reads: &[WeightedRead]) -> Option<VoteResult> {
    let prepared = prepare(reads);
    if prepared.is_empty() {
        return None;
    }
    let groups = build_groups(&prepared);
    let mut candidates = exact_candidates(&prepared);
    // Weight of every distinct text, kept before trimming: rivals for the score.
    let distinct_masses: Vec<(usize, f32)> = candidates
        .iter()
        .map(|c| (c.text.len(), c.exact_weight))
        .collect();
    if candidates.len() > MAX_CANDIDATES {
        candidates.sort_by(|a, b| {
            b.exact_weight
                .total_cmp(&a.exact_weight)
                .then(a.first.cmp(&b.first))
        });
        candidates.truncate(MAX_CANDIDATES);
    }
    add_consensus_candidates(&mut candidates, &groups, &prepared);

    let mut best: Option<(usize, Rank)> = None;
    for (k, candidate) in candidates.iter().enumerate() {
        let rank = rank_of(candidate, &candidates, &groups);
        if best
            .as_ref()
            .is_none_or(|(_, b)| rank.compare(b) == Ordering::Greater)
        {
            best = Some((k, rank));
        }
    }
    let winner = candidates.get(best?.0)?;
    let (score, support) = score_of(winner, &groups, &prepared, &distinct_masses);
    Some(VoteResult {
        text: winner.text.clone(),
        score,
        support,
        total: prepared.len(),
        valid: winner.tier >= Tier::Legacy,
    })
}

/// Step 1: normalise, filter and weigh the reads.
fn prepare(reads: &[WeightedRead]) -> Vec<Read> {
    reads
        .iter()
        .filter_map(|read| {
            let text = normalise(&read.text);
            if text.is_empty() || text.len() > MAX_VOTE_LEN {
                return None;
            }
            let (text, _) = format_correct(&text);
            let conf = unit_interval(read.conf);
            let quality = unit_interval(read.quality);
            Some(Read {
                regular: is_regular(&text),
                text,
                conf,
                weight: conf.max(MIN_WEIGHT) * (0.5 + 0.5 * quality),
            })
        })
        .collect()
}

/// Groups reads by length and accumulates per-position character weights.
fn build_groups(prepared: &[Read]) -> BTreeMap<usize, Group> {
    let mut groups: BTreeMap<usize, Group> = BTreeMap::new();
    for (i, read) in prepared.iter().enumerate() {
        let len = read.text.len();
        let group = groups.entry(len).or_insert_with(|| Group {
            reads: Vec::new(),
            table: vec![[0.0; ALPHABET]; len],
            loose: vec![[0.0; ALPHABET]; len],
        });
        group.reads.push(i);
        for ((row, loose), c) in group.table.iter_mut().zip(&mut group.loose).zip(read.text.bytes()) {
            if let Some(k) = alphabet_index(c) {
                row[k] += read.weight;
                if !read.regular {
                    loose[k] += read.weight;
                }
            }
        }
    }
    groups
}

/// One candidate per distinct read text, in first-occurrence order.
fn exact_candidates(prepared: &[Read]) -> Vec<Candidate> {
    let mut candidates: Vec<Candidate> = Vec::new();
    let mut index: HashMap<&str, usize> = HashMap::new();
    for (i, read) in prepared.iter().enumerate() {
        match index.get(read.text.as_str()).and_then(|&k| candidates.get_mut(k)) {
            Some(candidate) => {
                candidate.exact_weight += read.weight;
                candidate.exact_count += 1;
            }
            None => {
                index.insert(read.text.as_str(), candidates.len());
                candidates.push(Candidate {
                    text: read.text.clone(),
                    tier: Tier::of(&read.text),
                    first: i,
                    exact_weight: read.weight,
                    exact_count: 1,
                });
            }
        }
    }
    candidates
}

/// Positions at which `read` does not support `candidate` (see [`agrees`]); a length
/// difference counts as that many mismatches.
fn mismatches(read: &[u8], candidate: &[u8], strict: bool) -> usize {
    let differing = read
        .iter()
        .zip(candidate)
        .filter(|&(&r, &c)| !agrees(r, c, strict))
        .count();
    differing + read.len().abs_diff(candidate.len())
}

/// Step 2: per-character consensus of every length group with at least two reads.
///
/// The consensus is meant for one plate misread differently by different reads, so it is
/// proposed only when
/// 1. every position has a character carrying a strict majority of the group's weight, and
/// 2. reads holding a strict majority of the group's weight are each within one character
///    of it.
///
/// Rule 1 alone does not stop reads of *different* plates (a track that absorbed two or
/// three vehicles) from being stitched together: `KA05MN1234`, `KA05MN5678` and
/// `KA05AB1278` have a 2-of-3 majority at every position, for `KA05MN1278`, a text nobody
/// read. Such a stitch differs from every read in two or more positions, so rule 2
/// discards it, while one wrong character per read (the case the consensus exists for)
/// passes.
fn add_consensus_candidates(
    candidates: &mut Vec<Candidate>,
    groups: &BTreeMap<usize, Group>,
    prepared: &[Read],
) {
    for (order, group) in groups.values().enumerate() {
        if group.reads.len() < 2 {
            continue;
        }
        let group_reads = || group.reads.iter().filter_map(|&i| prepared.get(i));
        let group_weight: f32 = group_reads().map(|read| read.weight).sum();
        let mut consensus = String::with_capacity(group.table.len());
        for (j, row) in group.table.iter().enumerate() {
            // Heaviest character; ties go to the character seen first.
            let mut best: Option<(u8, f32)> = None;
            for read in group_reads() {
                if let Some(&c) = read.text.as_bytes().get(j) {
                    let w = alphabet_index(c).map_or(0.0, |k| row[k]);
                    if best.is_none_or(|(_, bw)| w > bw) {
                        best = Some((c, w));
                    }
                }
            }
            match best {
                Some((c, w)) if w * 2.0 > group_weight => consensus.push(char::from(c)),
                _ => break,
            }
        }
        if consensus.len() != group.table.len() {
            continue; // rule 1: some position has no majority
        }
        let (text, _) = format_correct(&consensus);
        if candidates.iter().any(|c| c.text == text) {
            continue; // a read already says exactly this
        }
        let tier = Tier::of(&text);
        let strict = tier == Tier::Strict;
        let close_weight: f32 = group_reads()
            .filter(|read| mismatches(read.text.as_bytes(), text.as_bytes(), strict && !read.regular) <= 1)
            .map(|read| read.weight)
            .sum();
        if close_weight * 2.0 <= group_weight {
            continue; // rule 2: a stitch of different plates
        }
        candidates.push(Candidate {
            tier,
            text,
            first: prepared.len() + order,
            exact_weight: 0.0,
            exact_count: 0,
        });
    }
}

/// Weight agreeing with `target` in one position's tables (see [`Group`]).
fn agreeing_weight(row: &[f32; ALPHABET], loose: &[f32; ALPHABET], target: u8, strict: bool) -> f32 {
    row.iter()
        .zip(loose)
        .zip(ALPHABET_CHARS)
        .map(|((&all, &loose), &c)| if c == target { all } else if agrees(c, target, strict) { loose } else { 0.0 })
        .sum()
}

/// Step 3: ranking key of a candidate.
fn rank_of(candidate: &Candidate, all: &[Candidate], groups: &BTreeMap<usize, Group>) -> Rank {
    let text = candidate.text.as_bytes();
    let strict = candidate.tier == Tier::Strict;
    let mass = groups.get(&text.len()).map_or(0.0, |group| {
        group
            .table
            .iter()
            .zip(&group.loose)
            .zip(text)
            .map(|((row, loose), &t)| agreeing_weight(row, loose, t, strict))
            .fold(f32::INFINITY, f32::min)
    });
    let mass = if mass.is_finite() { mass } else { 0.0 };
    let near_miss: f32 = all
        .iter()
        .filter(|other| {
            other.exact_weight > 0.0
                && other.text.len().abs_diff(text.len()) == 1
                && within(other.text.as_bytes(), text, 1.0)
        })
        .map(|other| other.exact_weight * NEAR_MISS_CREDIT)
        .sum();
    Rank {
        value: (mass + near_miss) * candidate.tier.selection_factor(),
        tier: candidate.tier,
        mass,
        count: candidate.exact_count,
        weight: candidate.exact_weight,
        first: candidate.first,
    }
}

/// Step 4: `(score, support)` of the winning candidate.
fn score_of(
    winner: &Candidate,
    groups: &BTreeMap<usize, Group>,
    prepared: &[Read],
    distinct_masses: &[(usize, f32)],
) -> (f32, usize) {
    let text = winner.text.as_bytes();
    let strict = winner.tier == Tier::Strict;
    let Some(group) = groups.get(&text.len()) else {
        return (0.0, 0);
    };
    // Distinct reads of another length disagree with every position.
    let other_lengths: f32 = distinct_masses
        .iter()
        .filter(|(len, _)| *len != text.len())
        .map(|(_, w)| w * w)
        .sum();

    let mut weakest = f32::INFINITY;
    let mut support = usize::MAX;
    for (j, ((row, loose), &t)) in group.table.iter().zip(&group.loose).zip(text).enumerate() {
        let agree = agreeing_weight(row, loose, t, strict);
        let mut rivals = other_lengths;
        for ((&w, &l), &c) in row.iter().zip(loose).zip(ALPHABET_CHARS) {
            if c != t {
                // of a look-alike only the part from regular reads is a rival
                let against = if agrees(c, t, strict) { (w - l).max(0.0) } else { w };
                rivals += against * against;
            }
        }
        let share = if agree > 0.0 {
            agree * agree / (agree * agree + rivals)
        } else {
            0.0
        };
        let mut confidence = PooledConfidence::EMPTY;
        let mut count = 0usize;
        for read in group.reads.iter().filter_map(|&i| prepared.get(i)) {
            if read.text.as_bytes().get(j).is_some_and(|&c| agrees(c, t, strict && !read.regular)) {
                confidence.add(read.conf);
                count += 1;
            }
        }
        weakest = weakest.min(share * confidence.value());
        support = support.min(count);
    }
    if support == usize::MAX {
        return (0.0, 0); // zero-length text; cannot happen for usable reads
    }
    let score = winner.tier.score_factor() * weakest;
    let score = if score.is_finite() { score.clamp(0.0, 1.0) } else { 0.0 };
    (score, support)
}

/// Does a single accepted `read` back the voted `plate`? The same text does, and so does a
/// read that differs in one look-alike character (`B` for `8`), unless that read is itself
/// another regular number: `GJ1AX3162` is no evidence for `GJ14X3162`.
///
/// ```
/// use anpr_plate::supports;
/// assert!(supports("GJ1AX3162", "GJ1AX3162") && !supports("GJ1AX3162", "GJ14X3162"));
/// assert!(supports("MH4705851", "MH47D5851")); // an odd read, one look-alike away
/// ```
pub fn supports(read: &str, plate: &str) -> bool {
    let read = normalise(read);
    read == normalise(plate) || (!is_regular(&read) && ocr_distance(&read, plate) <= 0.3)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(text: &str, conf: f32) -> WeightedRead {
        WeightedRead::new(text, conf, 1.0)
    }

    fn vote(reads: &[WeightedRead]) -> VoteResult {
        match weighted_vote(reads) {
            Some(result) => result,
            None => panic!("expected a vote result for {reads:?}"),
        }
    }

    // ---- majority_vote (reference semantics) ----

    #[test]
    fn majority_vote_counts_normalised_reads() {
        let reads = ["KA05MN1234", "ka 05 mn 1234", "KA05MN1284"];
        assert_eq!(majority_vote(&reads, 2, true), Some(("KA05MN1234".into(), 2)));
    }

    #[test]
    fn majority_vote_ties_go_to_first_seen() {
        assert_eq!(majority_vote(&["B1", "A1"], 1, true), Some(("B1".into(), 1)));
        assert_eq!(majority_vote(&["A1", "B1", "B1", "A1"], 1, false), Some(("A1".into(), 2)));
    }

    #[test]
    fn majority_vote_prefers_valid_below_quorum() {
        // Winner "XX1" has 1 < 2 votes: the most common valid text is returned instead.
        assert_eq!(
            majority_vote(&["XX1", "KA05MN1234"], 2, true),
            Some(("KA05MN1234".into(), 1))
        );
        // Without the regex preference the first-seen winner stays.
        assert_eq!(majority_vote(&["XX1", "KA05MN1234"], 2, false), Some(("XX1".into(), 1)));
        // Quorum reached: the invalid majority stands.
        assert_eq!(
            majority_vote(&["XX1", "XX1", "KA05MN1234"], 2, true),
            Some(("XX1".into(), 2))
        );
        // No valid text at all: the plain winner.
        assert_eq!(majority_vote(&["XX1", "YY2"], 2, true), Some(("XX1".into(), 1)));
    }

    #[test]
    fn majority_vote_skips_python_whitespace_only() {
        assert_eq!(majority_vote(&[], 2, true), None);
        assert_eq!(majority_vote(&["", "  ", "\t\n"], 1, true), None);
        // U+001C..U+001F are whitespace for Python's strip().
        assert_eq!(majority_vote(&["\u{1c}\u{1f}", "\u{3000}"], 1, true), None);
        // Separator-only reads are kept and vote for "" (reference quirk).
        assert_eq!(majority_vote(&["---", "---", "KA05MN1234"], 2, true), Some((String::new(), 2)));
        // U+200B is not whitespace in Python either.
        assert_eq!(majority_vote(&["\u{200b}"], 1, true), Some((String::new(), 1)));
    }

    #[test]
    fn python_whitespace_is_the_fixed_reference_set() {
        let all: Vec<u32> = (0..=u32::from(char::MAX))
            .filter_map(char::from_u32)
            .filter(|&c| is_python_whitespace(c))
            .map(u32::from)
            .collect();
        let mut want: Vec<u32> = vec![0x85, 0xA0, 0x1680, 0x2028, 0x2029, 0x202F, 0x205F, 0x3000];
        want.extend(0x09..=0x0D);
        want.extend(0x1C..=0x20);
        want.extend(0x2000..=0x200A);
        want.sort_unstable();
        assert_eq!(all, want);
        // Not whitespace for Python 3.11 (U+180E stopped being one in Unicode 6.3).
        for c in ['\u{180E}', '\u{200B}', '\u{FEFF}', '\u{0}', '\u{7F}'] {
            assert!(!is_python_whitespace(c), "U+{:04X}", u32::from(c));
        }
    }

    // ---- weighted_vote ----

    #[test]
    fn single_read_scores_its_confidence() {
        let result = vote(&[read("KA 05 MN 1234", 0.9)]);
        assert_eq!(result.text, "KA05MN1234");
        assert!((result.score - 0.9).abs() < 1e-6, "{result:?}");
        assert_eq!((result.support, result.total), (1, 1));
        assert!(result.valid);
    }

    #[test]
    fn fixes_one_wrong_char_across_three_reads() {
        let reads = [read("KA05MN1234", 0.90), read("KA05MN1284", 0.95), read("KA05MN1234", 0.85)];
        let result = vote(&reads);
        assert_eq!(result.text, "KA05MN1234");
        assert_eq!((result.support, result.total), (2, 3));
        assert!(result.valid);
        // 2-vs-1 on one character: a real but not a confident consensus.
        assert!(result.score > 0.6 && result.score < 0.85, "{result:?}");
    }

    #[test]
    fn per_character_consensus_recovers_text_no_read_had() {
        // Each read has a different single wrong character.
        let reads = [read("KA05MN1239", 0.9), read("KA05MN1284", 0.9), read("KA05NN1234", 0.9)];
        let result = vote(&reads);
        assert_eq!(result.text, "KA05MN1234");
        assert_eq!((result.support, result.total), (2, 3));
        assert!(result.valid);
    }

    #[test]
    fn prefers_valid_format() {
        // Truncated reads outnumber the complete one.
        let truncated = [read("KA05MN123", 0.95), read("KA05MN123", 0.95), read("KA05MN1234", 0.7)];
        let result = vote(&truncated);
        assert_eq!(result.text, "KA05MN1234");
        assert!(result.valid);

        // Same length: an uncorrectable character makes two reads invalid.
        let junk = [read("KA05MN12E4", 0.9), read("KA05MN1234", 0.8), read("KA05MN12E4", 0.9)];
        assert_eq!(vote(&junk).text, "KA05MN1234");

        // A duplicated character (CTC artefact) in most reads.
        let extra = [read("KA05MN12345", 0.9), read("KA05MN12345", 0.9), read("KA05MN1234", 0.9)];
        assert_eq!(vote(&extra).text, "KA05MN1234");
    }

    #[test]
    fn valid_majority_is_not_overridden_by_a_stray_strict_read() {
        // A legacy plate read correctly three times; one read turns 0 into D, which happens
        // to form a standard plate.
        let reads = [
            read("MH4705851", 0.9),
            read("MH47D5851", 0.9),
            read("MH4705851", 0.9),
            read("MH4705851", 0.9),
        ];
        let result = vote(&reads);
        assert_eq!(result.text, "MH4705851");
        assert!(result.valid);
    }

    #[test]
    fn a_regular_number_is_no_vote_for_another_one() {
        // Right reads of a number whose letter looks like a digit, and one slip.
        for (right, slip) in [("GJ1AX3162", "GJ14X3162"), ("DL3SBS9880", "DL35BS9880"), ("MH04CZ862", "MH04C2862")] {
            for reads in [
                vec![read(slip, 0.55), read(right, 0.95), read(right, 0.95), read(right, 0.95)],
                vec![read(right, 0.95), read(right, 0.95), read(slip, 0.95), read(right, 0.95), read(right, 0.95)],
            ] {
                let result = vote(&reads);
                assert_eq!(result.text, right, "{result:?}");
                assert_eq!((result.support, result.total), (reads.len() - 1, reads.len()));
                assert_eq!(result.valid, crate::is_valid(right));
            }
        }
        // Delhi's one-digit districts weigh as much as any other number: the majority decides.
        let reads = [read("DL35BS9880", 0.95), read("DL3SBS9880", 0.95), read("DL3SBS9880", 0.95), read("DL35BS9880", 0.95), read("DL3SBS9880", 0.95)];
        assert_eq!((vote(&reads).text.as_str(), vote(&reads).support), ("DL3SBS9880", 3));
        // The other way round a slip does not win either.
        let reads = [read("KL11S2629", 0.9), read("KL1LS2629", 0.9), read("KL11S2629", 0.9)];
        assert_eq!((vote(&reads).text.as_str(), vote(&reads).support), ("KL11S2629", 2));
    }

    #[test]
    fn a_number_that_lost_a_digit_yields_to_the_whole_one() {
        let short = |n: usize| (0..n).map(|_| read("KA05MN123", 0.9)).chain([read("KA05MN1234", 0.9)]).collect::<Vec<_>>();
        assert_eq!(vote(&short(2)).text, "KA05MN1234");
        assert_eq!(vote(&short(5)).text, "KA05MN1234");
        let delhi = [read("DL3SBS988", 0.95), read("DL3SBS9880", 0.95), read("DL3SBS988", 0.95), read("DL3SBS9880", 0.95), read("DL3SBS9880", 0.95)];
        assert_eq!(vote(&delhi).text, "DL3SBS9880");
    }

    #[test]
    fn single_reads_support_only_their_own_number() {
        assert!(supports("ka05 mn1234", "KA05MN1234"));
        assert!(!supports("KA05MN1284", "KA05MN1234"));
        for (read, plate) in [("GJ1AX3162", "GJ14X3162"), ("GJ14X3162", "GJ1AX3162"), ("DL3SBS9880", "DL35BS9880"), ("MH04CZ862", "MH04C2862")] {
            assert!(!supports(read, plate), "{read} {plate}");
        }
    }

    #[test]
    fn ignores_empty_reads() {
        let reads = [read("", 0.9), read("   ", 0.9), read("\t-", 0.99), read("KA05MN1234", 0.8)];
        let result = vote(&reads);
        assert_eq!(result.text, "KA05MN1234");
        assert_eq!((result.support, result.total), (1, 1));
        assert!(weighted_vote(&[read("", 1.0), read(" \u{3000}", 1.0), read("--", 1.0)]).is_none());
        assert!(weighted_vote(&[]).is_none());
    }

    #[test]
    fn format_correction_happens_before_voting() {
        let reads = [read("KAO5MNI234", 0.8), read("KA05MN1234", 0.8)];
        let result = vote(&reads);
        assert_eq!(result.text, "KA05MN1234");
        assert_eq!(result.support, 2);
    }

    #[test]
    fn confidence_and_quality_weigh_the_reads() {
        let by_conf = [read("KA05MN1234", 0.6), read("KA05MN1284", 0.9)];
        assert_eq!(vote(&by_conf).text, "KA05MN1284");
        let by_quality = [
            WeightedRead::new("KA05MN1234", 0.6, 1.0),
            WeightedRead::new("KA05MN1284", 0.9, 0.0),
        ];
        assert_eq!(vote(&by_quality).text, "KA05MN1234");
    }

    #[test]
    fn agreement_raises_the_score_and_disagreement_lowers_it() {
        let same = read("KA05MN1234", 0.8);
        let one = vote(&[same.clone()]).score;
        let two = vote(&[same.clone(), same.clone()]).score;
        let three = vote(&[same.clone(), same.clone(), same]).score;
        assert!(one < two && two < three && three < 1.0, "{one} {two} {three}");
        let split = vote(&[read("KA05MN1234", 0.8), read("KA05MN1284", 0.8)]).score;
        assert!(split < 0.5, "{split}");
        let unrelated = vote(&[read("KA05MN1234", 0.9), read("DL8CAF5031", 0.9)]).score;
        assert!(unrelated <= 0.5, "{unrelated}");
    }

    #[test]
    fn invalid_consensus_is_reported_with_a_discounted_score() {
        let result = vote(&[read("KA05MN123", 0.95), read("KA05MN123", 0.95)]);
        assert_eq!(result.text, "KA05MN123");
        assert!(!result.valid);
        assert!(result.score <= 0.5, "{result:?}");
    }

    #[test]
    fn ties_resolve_to_the_earliest_read() {
        let a = vote(&[read("KA05MN1234", 0.8), read("KA05MN1284", 0.8)]);
        let b = vote(&[read("KA05MN1284", 0.8), read("KA05MN1234", 0.8)]);
        assert_eq!(a.text, "KA05MN1234");
        assert_eq!(b.text, "KA05MN1284");
        assert_eq!(a.score, b.score);
    }

    #[test]
    fn hostile_numbers_and_texts_are_sanitised() {
        let reads = [
            WeightedRead::new("KA05MN1234", f32::NAN, f32::NAN),
            WeightedRead::new("KA05MN1234", f32::INFINITY, -3.0),
            WeightedRead::new("KA05MN1284", -1.0, f32::NEG_INFINITY),
            WeightedRead::new("X".repeat(10_000), 1.0, 1.0),
            WeightedRead::new("🚗ß", 1.0, 1.0),
        ];
        let result = vote(&reads);
        assert_eq!(result.text, "KA05MN1234");
        assert!(result.score.is_finite() && (0.0..=1.0).contains(&result.score));
        assert_eq!(result.total, 4); // the 10k-char read is ignored, "SS" is a read
        let zero = vote(&[read("KA05MN1234", 0.0), read("KA05MN1234", 0.0)]);
        assert_eq!(zero.text, "KA05MN1234");
        assert_eq!(zero.score, 0.0);
    }

    #[test]
    fn many_unrelated_reads_stay_bounded_and_unconfident() {
        let mut reads: Vec<WeightedRead> = (0..2_000)
            .map(|i| read(&format!("KA{:02}MN{:04}", i % 100, i), 0.5))
            .collect();
        reads.extend((0..5).map(|_| read("DL8CAF5031", 0.9)));
        let result = vote(&reads);
        assert_eq!(result.total, 2_005);
        assert!(result.valid);
        assert!(result.score < 0.2, "{result:?}");
    }

    #[test]
    fn reads_of_different_plates_are_not_stitched_together() {
        // Three vehicles in one track: every position has a 2-of-3 majority, for
        // "KA05MN1278", which differs from each read in two positions. It must not win.
        let reads = [read("KA05MN1234", 0.9), read("KA05MN5678", 0.9), read("KA05AB1278", 0.9)];
        let result = vote(&reads);
        assert_ne!(result.text, "KA05MN1278");
        assert_eq!(result.text, "KA05MN1234"); // all tied: the earliest read
        assert_eq!((result.support, result.total), (1, 3));
        assert!(result.score < 0.5, "{result:?}");

        // Same with quality and confidence spread, and in a different read order.
        let reads = [
            WeightedRead::new("KA05AB1278", 0.80, 0.9),
            WeightedRead::new("KA05MN5678", 0.95, 0.7),
            WeightedRead::new("KA05MN1234", 0.90, 0.8),
            WeightedRead::new("KA05MN5678", 0.60, 0.2),
            WeightedRead::new("KA05AB1278", 0.85, 0.6),
        ];
        // The stitch "KA05MN1278" again has a weighted majority at every position; the
        // heaviest real plate wins instead.
        assert_eq!(vote(&reads).text, "KA05AB1278");
    }

    #[test]
    fn consensus_tolerates_a_minority_of_reads_with_two_wrong_characters() {
        // Two reads one character off, one read two characters off: still one plate.
        let reads = [read("KA05MN1239", 0.9), read("KA05MN1284", 0.9), read("KA05NN1834", 0.9)];
        let result = vote(&reads);
        assert_eq!(result.text, "KA05MN1234");
        assert_eq!((result.support, result.total), (2, 3));
        // ... but not when most of the weight is two characters off.
        let reads = [read("KA05MN1239", 0.5), read("KA05NN1834", 0.9), read("KA05MM1284", 0.9)];
        assert_ne!(vote(&reads).text, "KA05MN1234");
    }

    #[test]
    fn consensus_counts_confusable_letters_in_digit_slots_as_agreement() {
        // "E" and "X" keep the first two reads from being format-corrected on their own, so
        // they still say "O" where the plate has "0". That O supports the consensus' 0, so
        // each read is one character off it (two by plain equality, which would make the
        // close reads a minority and reject the consensus).
        let reads = [read("KAO5MN12E4", 0.9), read("KAO5MNX234", 0.9), read("KA05NN1234", 0.9)];
        let result = vote(&reads);
        assert_eq!(result.text, "KA05MN1234");
        assert_eq!((result.support, result.total), (2, 3));
        assert!(result.valid);
    }

    #[test]
    fn consensus_needs_a_majority_at_every_position() {
        // Position 8 is split three ways: no per-character consensus is invented, the
        // heaviest complete read wins.
        let reads = [read("KA05MN1239", 0.9), read("KA05MN1284", 0.9), read("KA05MN1274", 0.95)];
        let result = vote(&reads);
        assert_eq!(result.text, "KA05MN1274");
        assert_eq!(result.support, 1);
    }

    #[test]
    fn scores_stay_in_the_unit_interval() {
        let texts = [
            "KA05MN1234",
            "KA05MN1284",
            "KAO5MN1234",
            "KA05MN12345",
            "21BH2345AA",
            "XX1",
            "MH4705851",
        ];
        let confs = [0.0, 0.3, 0.77, 1.0];
        for (i, a) in texts.iter().enumerate() {
            for b in &texts[i..] {
                for &ca in &confs {
                    for &cb in &confs {
                        let result = vote(&[read(a, ca), read(b, cb), read(a, cb)]);
                        assert!((0.0..=1.0).contains(&result.score), "{result:?}");
                        assert!((1..=result.total).contains(&result.support), "{result:?}");
                        assert_eq!(result.valid, crate::is_valid(&result.text));
                    }
                }
            }
        }
    }

    #[test]
    fn pooled_confidence_is_a_tempered_noisy_or() {
        let pooled = |confs: &[f32]| {
            let mut pool = PooledConfidence::EMPTY;
            confs.iter().for_each(|&c| pool.add(c));
            pool.value()
        };
        assert_eq!(pooled(&[]), 0.0);
        assert!((pooled(&[0.9]) - 0.9).abs() < 1e-6);
        let two = pooled(&[0.9, 0.9]);
        assert!((two - (1.0 - 0.1 * 0.1f32.sqrt())).abs() < 1e-6, "{two}");
        assert!(pooled(&[0.9, 0.9, 0.9]) > two);
        // Order does not matter.
        assert!((pooled(&[0.5, 0.9, 0.7]) - pooled(&[0.9, 0.7, 0.5])).abs() < 1e-6);
    }
}
