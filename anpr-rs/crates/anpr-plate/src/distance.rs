//! OCR-aware edit distance and fuzzy plate matching.
//!
//! Costs are computed in integer tenths so that sums are exact: three confusable
//! substitutions are exactly `0.9`, and `fuzzy_match(.., 0.9)` accepts them.
//!
//! Both functions accept arbitrary (possibly user-supplied) text, so their cost is bounded:
//! texts longer than [`MAX_DISTANCE_LEN`] after normalisation are compared for equality
//! only, never character by character.

use crate::rules::normalise;

/// Longest normalised text that [`ocr_distance`] and [`fuzzy_match`] compare character by
/// character.
///
/// Indian plates have at most 13 characters and OCR reads of them stay far below this, so
/// longer text is never a plate. For such text the distance is not computed: equal texts
/// are `0.0` apart, anything else is reported at the upper bound
/// `max(len(a), len(b))` (at least `65.0`, beyond any sensible threshold). This keeps
/// both functions at `O(MAX_DISTANCE_LEN²)` work and memory, plus a linear normalisation
/// pass, whatever the input size.
pub const MAX_DISTANCE_LEN: usize = 64;

/// Cost of substituting two glyphs OCR commonly confuses (0.3, in tenths).
const CONFUSABLE_SUB: u64 = 3;
/// Cost of any other substitution, and of an insertion or deletion (1.0, in tenths).
const EDIT: u64 = 10;
/// "Unreachable" cell value of the banded matcher; far from overflowing when incremented.
const UNREACHABLE: u64 = u64::MAX / 4;

/// Bit set of the confusion groups a character belongs to:
/// `0 O D Q`, `1 I L T`, `2 Z`, `5 S`, `6 G`, `8 B`, `4 A`, `7 T`.
/// `T` is in two groups, so it is confusable with both `1` and `7` (but `1` and `7` are not).
const fn confusion_groups(c: u8) -> u8 {
    match c {
        b'0' | b'O' | b'D' | b'Q' => 1,
        b'1' | b'I' | b'L' => 1 << 1,
        b'T' => (1 << 1) | (1 << 7),
        b'2' | b'Z' => 1 << 2,
        b'5' | b'S' => 1 << 3,
        b'6' | b'G' => 1 << 4,
        b'8' | b'B' => 1 << 5,
        b'4' | b'A' => 1 << 6,
        b'7' => 1 << 7,
        _ => 0,
    }
}

/// `true` when `a` and `b` are different glyphs from a common confusion group.
const fn confusable(a: u8, b: u8) -> bool {
    a != b && confusion_groups(a) & confusion_groups(b) != 0
}

/// Substitution cost in tenths.
const fn substitution(a: u8, b: u8) -> u64 {
    if a == b {
        0
    } else if confusable(a, b) {
        CONFUSABLE_SUB
    } else {
        EDIT
    }
}

/// `n` edits, in tenths (saturating: lengths come from untrusted input).
fn edits(n: usize) -> u64 {
    u64::try_from(n).unwrap_or(u64::MAX).saturating_mul(EDIT)
}

/// Distance in tenths as reported by [`ocr_distance`]: exact weighted Levenshtein distance
/// when both texts fit in [`MAX_DISTANCE_LEN`], else `0` for equal texts and the upper bound
/// `max(len)` edits otherwise (see [`MAX_DISTANCE_LEN`]).
fn distance_tenths(a: &[u8], b: &[u8]) -> u64 {
    if a == b {
        return 0;
    }
    let longest = a.len().max(b.len());
    if longest > MAX_DISTANCE_LEN {
        return edits(longest);
    }
    exact_distance_tenths(a, b)
}

/// Exact weighted Levenshtein distance in tenths; `O(len(a) * len(b))` time,
/// `O(min(len))` memory. Callers bound the lengths by [`MAX_DISTANCE_LEN`].
fn exact_distance_tenths(a: &[u8], b: &[u8]) -> u64 {
    let (long, short) = if a.len() >= b.len() { (a, b) } else { (b, a) };
    let mut prev: Vec<u64> = (0..=short.len()).map(edits).collect();
    let mut cur = vec![0u64; short.len() + 1];
    for (i, &lc) in long.iter().enumerate() {
        cur[0] = edits(i + 1);
        for (j, &sc) in short.iter().enumerate() {
            let delete = prev[j + 1].saturating_add(EDIT);
            let insert = cur[j].saturating_add(EDIT);
            let replace = prev[j].saturating_add(substitution(lc, sc));
            cur[j + 1] = delete.min(insert).min(replace);
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    prev[short.len()]
}

/// `true` when the distance is at most `limit` tenths.
///
/// Only the diagonal band `|i - j| <= limit / EDIT` can hold cells within the limit (every
/// step off the diagonal is an insertion or deletion), so the work is
/// `O(max(len) * (2 * band + 1))`, and the scan stops as soon as a whole row exceeds the limit.
fn within_tenths(a: &[u8], b: &[u8], limit: u64) -> bool {
    let (long, short) = if a.len() >= b.len() { (a, b) } else { (b, a) };
    let (n, m) = (long.len(), short.len());
    let band = usize::try_from(limit / EDIT).unwrap_or(usize::MAX);
    if n - m > band {
        return false;
    }
    // Both buffers start fully unreachable; row 0 is reachable inside the band only.
    let mut prev = vec![UNREACHABLE; m + 1];
    let mut cur = vec![UNREACHABLE; m + 1];
    for (j, cell) in prev.iter_mut().enumerate().take(band.saturating_add(1)) {
        *cell = edits(j);
    }
    for i in 1..=n {
        let lo = i.saturating_sub(band).max(1);
        let hi = i.saturating_add(band).min(m);
        let mut row_min = UNREACHABLE;
        // Column 0 (all deletions) and the cell left of the band, which may hold a value
        // from two rows ago, must read as their true values for the `insert` term.
        cur[0] = if i <= band { edits(i) } else { UNREACHABLE };
        if lo > 1 {
            cur[lo - 1] = UNREACHABLE;
        } else {
            row_min = cur[0];
        }
        let lc = long[i - 1];
        for j in lo..=hi {
            // prev[j] at j == i + band lies outside the previous row's band; it was never
            // written by any row and still holds UNREACHABLE.
            let delete = prev[j].saturating_add(EDIT);
            let insert = cur[j - 1].saturating_add(EDIT);
            let replace = prev[j - 1].saturating_add(substitution(lc, short[j - 1]));
            let best = delete.min(insert).min(replace);
            cur[j] = best;
            row_min = row_min.min(best);
        }
        if row_min > limit {
            return false; // row minima never decrease
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    prev[m] <= limit
}

/// Converts tenths to the public `f32` scale (exactly rounded, so `3 → 0.3`).
fn tenths_to_f32(tenths: u64) -> f32 {
    (tenths as f64 / 10.0) as f32
}

/// OCR-aware edit distance between two plate texts (both normalised first).
///
/// Substituting glyphs OCR commonly confuses costs 0.3 (`0/O/D/Q`, `1/I/L/T`, `2/Z`,
/// `5/S`, `6/G`, `8/B`, `4/A`, `7/T`); any other substitution, insertion or deletion
/// costs 1.0. Symmetric, and `0.0` exactly for equal texts. Note that confusion is not
/// transitive (`T`~`1` and `T`~`7`, but `1`/`7` cost 1.0), so this is a dissimilarity,
/// not a metric.
///
/// Safe on untrusted input: when either normalised text is longer than
/// [`MAX_DISTANCE_LEN`] (so cannot be a plate) the texts are only compared for equality,
/// and unequal ones are reported at the upper bound `max(len(a), len(b))`. The work is
/// therefore bounded by a linear normalisation pass plus a `65 x 65` table. For a
/// threshold test prefer [`fuzzy_match`], which is cheaper still.
///
/// ```
/// use anpr_plate::ocr_distance;
/// assert_eq!(ocr_distance("KA05MN1234", "KA 05 MN 1234"), 0.0);
/// assert_eq!(ocr_distance("KA05MN1234", "KAO5MN1234"), 0.3); // O/0
/// assert_eq!(ocr_distance("KA05MN1234", "KA05MN1294"), 1.0); // 3/9 are not confusable
/// assert_eq!(ocr_distance("KA05MN1234", "KA05MN12345"), 1.0); // one insertion
/// assert_eq!(ocr_distance(&"A".repeat(100), &"B".repeat(100)), 100.0); // not a plate: bound
/// ```
pub fn ocr_distance(a: &str, b: &str) -> f32 {
    let (a, b) = (normalise(a), normalise(b));
    tenths_to_f32(distance_tenths(a.as_bytes(), b.as_bytes()))
}

/// Largest whole number of tenths `t` with `t / 10 <= max_dist` (for finite
/// `0 <= max_dist`, bounded by the caller).
fn limit_in_tenths(max_dist: f32) -> u64 {
    let mut tenths = (f64::from(max_dist) * 10.0).floor() as u64;
    while tenths_to_f32(tenths + 1) <= max_dist {
        tenths += 1;
    }
    while tenths > 0 && tenths_to_f32(tenths) > max_dist {
        tenths -= 1;
    }
    tenths
}

/// [`fuzzy_match`] on already-normalised bytes.
pub(crate) fn within(candidate: &[u8], target: &[u8], max_dist: f32) -> bool {
    if candidate.is_empty() || target.is_empty() || max_dist.is_nan() || max_dist < 0.0 {
        return false;
    }
    if candidate == target {
        return true;
    }
    // No two texts can be further apart than max(len) edits, and over-long texts are
    // reported at exactly that bound (see MAX_DISTANCE_LEN).
    let longest = candidate.len().max(target.len());
    if max_dist >= tenths_to_f32(edits(longest)) {
        return true;
    }
    if longest > MAX_DISTANCE_LEN {
        return false;
    }
    // Every alignment needs at least `length gap` insertions or deletions.
    if tenths_to_f32(edits(candidate.len().abs_diff(target.len()))) > max_dist {
        return false;
    }
    within_tenths(candidate, target, limit_in_tenths(max_dist))
}

/// `true` when both texts are non-empty after normalisation and
/// `ocr_distance(candidate, target) <= max_dist`.
///
/// Rejects immediately on a length difference larger than `max_dist`, only evaluates the
/// diagonal band the threshold allows and stops as soon as it is exceeded, so it is cheap
/// enough to run against every row of a watch list. Texts longer than
/// [`MAX_DISTANCE_LEN`] behave as in [`ocr_distance`]: they match themselves, and anything
/// else only at a threshold of at least `max(len)`.
///
/// An empty text (nothing left after normalisation) matches nothing, not even another
/// empty text or a one-character target within `max_dist`, although
/// `ocr_distance("", "A") == 1.0`: an unreadable plate must never hit a watch list entry.
/// A negative or NaN `max_dist` matches nothing either.
///
/// ```
/// use anpr_plate::fuzzy_match;
/// assert!(fuzzy_match("KAO5MN1234", "KA05MN1234", 1.0));
/// assert!(fuzzy_match("KA05MN1294", "KA05MN1234", 1.0));
/// assert!(!fuzzy_match("KA05MN9294", "KA05MN1234", 1.0));
/// assert!(!fuzzy_match("", "", 1.0));
/// assert!(!fuzzy_match("--", "A", 1.0));
/// ```
pub fn fuzzy_match(candidate: &str, target: &str, max_dist: f32) -> bool {
    within(
        normalise(candidate).as_bytes(),
        normalise(target).as_bytes(),
        max_dist,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identical_and_normalised_texts_are_zero_apart() {
        assert_eq!(ocr_distance("KA05MN1234", "KA05MN1234"), 0.0);
        assert_eq!(ocr_distance("ka-05 mn 1234", "KA05MN1234"), 0.0);
        assert_eq!(ocr_distance("", ""), 0.0);
    }

    #[test]
    fn confusable_substitutions_cost_three_tenths() {
        let groups: [&[u8]; 8] = [b"0ODQ", b"1ILT", b"2Z", b"5S", b"6G", b"8B", b"4A", b"7T"];
        for group in groups {
            for &x in group {
                for &y in group {
                    let want = if x == y { 0.0 } else { 0.3 };
                    let (x, y) = (char::from(x).to_string(), char::from(y).to_string());
                    assert_eq!(ocr_distance(&x, &y), want, "{x} vs {y}");
                }
            }
        }
        assert_eq!(ocr_distance("KA05MN1234", "KAO5MN1234"), 0.3);
        assert_eq!(ocr_distance("KA05MN1234", "KA05MNI234"), 0.3);
        assert_eq!(ocr_distance("HR26BR9044", "HR26-8R9044"), 0.3);
    }

    #[test]
    fn confusion_is_not_transitive_through_t() {
        assert_eq!(ocr_distance("T", "7"), 0.3);
        assert_eq!(ocr_distance("T", "1"), 0.3);
        assert_eq!(ocr_distance("7", "1"), 1.0);
        assert_eq!(ocr_distance("O", "Q"), 0.3);
        assert_eq!(ocr_distance("S", "8"), 1.0);
    }

    #[test]
    fn other_edits_cost_one() {
        assert_eq!(ocr_distance("KA05MN1234", "KA05MN1294"), 1.0);
        assert_eq!(ocr_distance("KA05MN1234", "KA05MN12345"), 1.0);
        assert_eq!(ocr_distance("KA05MN1234", "A05MN1234"), 1.0);
        assert_eq!(ocr_distance("", "ABC"), 3.0);
        assert_eq!(ocr_distance("ABC", "XYZ"), 3.0);
        assert_eq!(ocr_distance("KA05MN1234", "MN1234KA05"), 8.0);
    }

    #[test]
    fn distance_is_symmetric_and_sums_exactly() {
        let pairs = [
            ("KA05MN1234", "KAO5MNI2Z4"),
            ("21BH2345AA", "2IBHZ345A"),
            ("T1026HR4321A", "TIO26HR432"),
            ("MH12AB1234", "DL8CAF5031"),
        ];
        for (a, b) in pairs {
            assert_eq!(ocr_distance(a, b), ocr_distance(b, a), "{a} {b}");
        }
        // O/0, I/1, Z/2 cost 0.3 each, but Z for 3 is a plain substitution.
        assert_eq!(ocr_distance("KA05MN1234", "KAO5MNI2Z4"), 1.6);
        // Three confusable substitutions: exactly 0.9, not 0.90000004.
        assert_eq!(ocr_distance("KA05MN1234", "KAO5MNIZ34"), 0.9);
        assert!(fuzzy_match("KA05MN1234", "KAO5MNIZ34", 0.9));
        assert!(!fuzzy_match("KA05MN1234", "KAO5MNIZ34", 0.8));
    }

    #[test]
    fn fuzzy_match_thresholds() {
        assert!(fuzzy_match("KA05MN1234", "KA05MN1234", 0.0));
        assert!(fuzzy_match("KAO5MN1234", "KA05MN1234", 0.3));
        assert!(!fuzzy_match("KAO5MN1234", "KA05MN1234", 0.29));
        assert!(fuzzy_match("KA05MN12345", "KA05MN1234", 1.0));
        assert!(!fuzzy_match("KA05MN123456", "KA05MN1234", 1.0));
        assert!(fuzzy_match("ABC", "XYZ", 3.0));
        assert!(fuzzy_match("ABC", "XYZ", f32::INFINITY));
        assert!(!fuzzy_match("ABC", "XYZ", 2.9));
    }

    #[test]
    fn fuzzy_match_rejects_empty_and_bad_thresholds() {
        assert!(!fuzzy_match("", "KA05MN1234", 100.0));
        assert!(!fuzzy_match("--", "KA05MN1234", 100.0));
        assert!(!fuzzy_match("KA05MN1234", " ", 100.0));
        assert!(!fuzzy_match("KA05MN1234", "KA05MN1234", -0.1));
        assert!(!fuzzy_match("KA05MN1234", "KA05MN1234", f32::NAN));
    }

    #[test]
    fn banded_matcher_agrees_with_the_full_distance() {
        let cap = MAX_DISTANCE_LEN;
        let mut texts: Vec<String> = [
            "KA05MN1234", "KAO5MN1234", "KA05MN1284", "KA05MN12345", "KA5MN1234", "AK05MN1234",
            "KA05MN", "MN1234", "21BH2345AA", "2IBH2345A", "T1026HR4321A", "T", "7", "1T7",
            "OOOO", "0000", "ODQ0", "ABCDEFGHIJ", "JIHGFEDCBA", "KK05MN12344",
        ]
        .map(String::from)
        .into();
        // Both sides of the length cap.
        texts.extend([
            "A".repeat(cap - 1),
            "A".repeat(cap),
            format!("{}4", "A".repeat(cap - 1)),
            "A".repeat(cap + 1),
            format!("{}4", "A".repeat(cap)),
            "B".repeat(cap + 1),
        ]);
        let thresholds = [
            0.0, 0.29, 0.3, 0.6, 0.9, 1.0, 1.29, 1.3, 2.0, 2.5, 3.6, 5.0, 9.9, 50.0, 63.0, 64.0,
            64.9, 65.0, 66.0, 1000.0,
        ];
        for a in &texts {
            for b in &texts {
                let d = ocr_distance(a, b);
                for t in thresholds {
                    assert_eq!(fuzzy_match(a, b, t), d <= t, "{a} {b} d={d} t={t}");
                }
            }
        }
    }

    #[test]
    fn texts_up_to_the_cap_are_compared_exactly() {
        let cap = MAX_DISTANCE_LEN;
        let base = "A".repeat(cap);
        let one_confusable = format!("{}4", &base[1..]);
        assert_eq!(ocr_distance(&base, &one_confusable), 0.3);
        assert_eq!(ocr_distance(&base, &base[1..]), 1.0);
        assert!(fuzzy_match(&base, &one_confusable, 0.3));
        // Separators do not count towards the cap: it applies to normalised text.
        let spaced = base.chars().flat_map(|c| [c, ' ']).collect::<String>();
        assert_eq!(ocr_distance(&spaced, &one_confusable), 0.3);
    }

    #[test]
    fn over_long_texts_are_compared_for_equality_only() {
        // 200k characters: a character-by-character table would need 4e10 cells (minutes,
        // and gigabytes for the `fuzzy_match` band); the cap makes all of this instant.
        let long = "A".repeat(200_000);
        let mut almost = long.clone();
        almost.replace_range(100_000..100_001, "4"); // one confusable substitution
        assert_eq!(ocr_distance(&long, &long), 0.0);
        assert_eq!(ocr_distance(&long, &almost), 200_000.0);
        assert_eq!(ocr_distance(&long, &"B".repeat(200_000)), 200_000.0);
        assert_eq!(ocr_distance(&long, "KA05MN1234"), 200_000.0);
        assert_eq!(ocr_distance("KA05MN1234", &long), 200_000.0);
        assert!(fuzzy_match(&long, &long, 0.0));
        assert!(!fuzzy_match(&long, &almost, 1.0));
        assert!(!fuzzy_match(&long, "KA05MN1234", 1.0));
        assert!(fuzzy_match(&long, &almost, 200_000.0));
        assert!(fuzzy_match(&long, &almost, f32::INFINITY));

        let over = MAX_DISTANCE_LEN + 1;
        let just_over = "A".repeat(over);
        let just_over_changed = format!("{}4", "A".repeat(over - 1));
        assert_eq!(ocr_distance(&just_over, &just_over_changed), over as f32);
        assert!(!fuzzy_match(&just_over, &just_over_changed, 1.0));
    }

    #[test]
    fn threshold_conversion_is_exact() {
        assert_eq!(limit_in_tenths(0.0), 0);
        assert_eq!(limit_in_tenths(0.29), 2);
        assert_eq!(limit_in_tenths(0.3), 3);
        assert_eq!(limit_in_tenths(0.9), 9);
        assert_eq!(limit_in_tenths(1.0), 10);
        assert_eq!(limit_in_tenths(2.55), 25);
    }
}
