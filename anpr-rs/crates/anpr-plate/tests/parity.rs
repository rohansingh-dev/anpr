//! Parity with the Python reference `anpr/postprocess.py`.
//!
//! `vectors.json` is produced by `gen_vectors.py`, which imports the original module and
//! records its answers for every OCR label in the project, mutated variants, real OCR
//! mistakes, synthetic plates of every family, vote groups, and every Unicode code point.
//! Every case must match exactly; regenerate the file with
//! `python crates/anpr-plate/tests/gen_vectors.py` whenever the reference changes.

use std::{
    collections::{HashMap, HashSet},
    fmt::Debug,
};

use anpr_plate::{
    MAX_VOTE_LEN, WeightedRead, classify, format_correct, is_valid, majority_vote, normalise,
    ocr_distance, parse, weighted_vote,
};
use serde::Deserialize;

const VECTORS: &str = include_str!("vectors.json");

#[derive(Deserialize)]
struct Corpus {
    format: u32,
    meta: Meta,
    single: Vec<Single>,
    vote: Vec<Vote>,
    labels: Labels,
    /// `[code point, normalise(char)]` for every code point with a non-empty result.
    chars: Vec<(u32, String)>,
    /// Code points the reference's `str.strip()` removes.
    whitespace: Vec<u32>,
}

#[derive(Deserialize)]
struct Meta {
    reference: String,
    reference_sha256: String,
    python: String,
    unicodedata: String,
    counts: Counts,
}

#[derive(Deserialize)]
struct Counts {
    single: usize,
    vote: usize,
    labels_seen: usize,
    chars: usize,
    whitespace: usize,
}

/// Every OCR label of the project.
#[derive(Deserialize)]
struct Labels {
    /// Already normalised, valid, left alone by `format_correct`.
    valid: Vec<String>,
    /// Already normalised, invalid, left alone by `format_correct`.
    invalid: Vec<String>,
    /// Everything else, as full single-case rows.
    other: Vec<Single>,
}

/// `[input, normalise, is_valid, format_correct text, format_correct changed,
/// is_valid(corrected)]`
#[derive(Deserialize)]
struct Single(String, String, bool, String, bool, bool);

/// `[reads, min_agree, use_regex, text or null, votes]`
#[derive(Deserialize)]
struct Vote(Vec<String>, usize, bool, Option<String>, usize);

fn corpus() -> Corpus {
    match serde_json::from_str(VECTORS) {
        Ok(corpus) => corpus,
        Err(err) => panic!("tests/vectors.json is not a valid corpus: {err}"),
    }
}

/// Collects mismatches and fails with the first few, so one run shows the whole picture.
struct Mismatches {
    what: &'static str,
    checked: usize,
    failures: Vec<String>,
}

impl Mismatches {
    fn new(what: &'static str) -> Self {
        Self { what, checked: 0, failures: Vec::new() }
    }

    fn check<T: PartialEq + Debug>(&mut self, input: &dyn Debug, got: T, want: T) {
        self.checked += 1;
        if got != want {
            self.failures.push(format!("  {input:?}: got {got:?}, reference {want:?}"));
        }
    }

    fn assert_none(self) {
        assert!(self.checked > 0, "{}: no cases checked", self.what);
        let shown: Vec<&str> = self.failures.iter().take(25).map(String::as_str).collect();
        assert!(
            self.failures.is_empty(),
            "{}: {} of {} cases differ from the Python reference:\n{}",
            self.what,
            self.failures.len(),
            self.checked,
            shown.join("\n")
        );
    }
}

#[test]
fn corpus_is_complete() {
    let corpus = corpus();
    assert_eq!(corpus.format, 2);
    assert_eq!(corpus.meta.reference, "anpr/postprocess.py");
    assert_eq!(corpus.meta.reference_sha256.len(), 64);
    // The reference behaviour pinned by the frozen Unicode tables of the crate.
    assert_eq!((corpus.meta.python.as_str(), corpus.meta.unicodedata.as_str()), ("3.11", "14.0.0"));
    let counts = &corpus.meta.counts;
    assert_eq!(counts.single, corpus.single.len());
    assert_eq!(counts.vote, corpus.vote.len());
    assert_eq!(counts.chars, corpus.chars.len());
    assert_eq!(counts.whitespace, corpus.whitespace.len());
    assert!(corpus.single.len() >= 10_000, "only {} single cases", corpus.single.len());
    assert!(corpus.vote.len() >= 1_000, "only {} vote cases", corpus.vote.len());
    assert!(corpus.single.len() + corpus.vote.len() <= 20_000);
    // Every label the generator found is in the corpus.
    let labels = &corpus.labels;
    let label_cases = labels.valid.len() + labels.invalid.len() + labels.other.len();
    assert_eq!(label_cases, counts.labels_seen, "the corpus must hold every OCR label");
    assert!(label_cases >= 30_000, "only {label_cases} labels");
    // The corpus must exercise every interesting path, not just valid labels.
    let changed = corpus.single.iter().filter(|c| c.4).count();
    let invalid = corpus.single.iter().filter(|c| !c.2).count();
    let unicode = corpus.single.iter().filter(|c| !c.0.is_ascii()).count();
    assert!(changed >= 500 && invalid >= 1_000 && unicode >= 500, "{changed} {invalid} {unicode}");
}

/// Single-case rows: the `single` section plus the labels stored as full rows.
fn single_rows(corpus: &Corpus) -> impl Iterator<Item = &Single> {
    corpus.single.iter().chain(&corpus.labels.other)
}

#[test]
fn normalise_matches_reference() {
    let corpus = corpus();
    let mut m = Mismatches::new("normalise");
    for Single(input, want, ..) in single_rows(&corpus) {
        m.check(input, normalise(input), want.clone());
    }
    m.assert_none();
}

#[test]
fn is_valid_matches_reference() {
    let corpus = corpus();
    let mut m = Mismatches::new("is_valid");
    for Single(input, _, valid, corrected, _, corrected_valid) in single_rows(&corpus) {
        m.check(input, is_valid(input), *valid);
        m.check(corrected, is_valid(corrected), *corrected_valid);
    }
    m.assert_none();
}

#[test]
fn format_correct_matches_reference() {
    let corpus = corpus();
    let mut m = Mismatches::new("format_correct");
    for Single(input, _, _, text, changed, _) in single_rows(&corpus) {
        m.check(input, format_correct(input), (text.clone(), *changed));
    }
    m.assert_none();
}

#[test]
fn every_label_matches_reference() {
    let corpus = corpus();
    let mut m = Mismatches::new("labels");
    for (labels, valid) in [(&corpus.labels.valid, true), (&corpus.labels.invalid, false)] {
        for label in labels {
            // Reference: normalise(l) == l, is_valid(l) == valid, format_correct(l) == (l, False).
            let got = (normalise(label), is_valid(label), format_correct(label));
            m.check(label, got, (label.clone(), valid, (label.clone(), false)));
            m.check(label, classify(label).is_valid(), valid);
        }
    }
    m.assert_none();
}

#[test]
fn normalise_matches_reference_on_every_code_point() {
    // `normalise` maps each code point on its own (see gen_vectors.py), so agreeing on
    // every single code point means agreeing on every string.
    let corpus = corpus();
    let want: HashMap<u32, &str> = corpus.chars.iter().map(|(cp, s)| (*cp, s.as_str())).collect();
    assert_eq!(want.len(), corpus.chars.len(), "duplicate code points in the corpus");
    let mut m = Mismatches::new("normalise per code point");
    let mut buf = [0u8; 4];
    for c in all_chars() {
        let expected = want.get(&u32::from(c)).copied().unwrap_or("");
        m.check(&CodePoint(c), normalise(c.encode_utf8(&mut buf)).as_str(), expected);
    }
    m.assert_none();
}

#[test]
fn majority_vote_skips_exactly_the_reference_whitespace() {
    // The reference skips a read when `not r.strip()`. For a one-character read that is
    // "the character is whitespace"; otherwise the read votes for its normalised text
    // (checked against the reference above).
    let corpus = corpus();
    let whitespace: HashSet<u32> = corpus.whitespace.iter().copied().collect();
    let mut m = Mismatches::new("majority_vote whitespace");
    let mut buf = [0u8; 4];
    for c in all_chars() {
        let read: &str = c.encode_utf8(&mut buf);
        let want = if whitespace.contains(&u32::from(c)) { None } else { Some((normalise(read), 1)) };
        m.check(&CodePoint(c), majority_vote(&[read], 1, false), want);
    }
    m.assert_none();
}

/// Every Unicode scalar value.
fn all_chars() -> impl Iterator<Item = char> {
    (0..=u32::from(char::MAX)).filter_map(char::from_u32)
}

/// Debug-prints as `U+XXXX`.
struct CodePoint(char);

impl Debug for CodePoint {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "U+{:04X}", u32::from(self.0))
    }
}

#[test]
fn majority_vote_matches_reference() {
    let mut m = Mismatches::new("majority_vote");
    for Vote(reads, min_agree, use_regex, text, votes) in &corpus().vote {
        let reads: Vec<&str> = reads.iter().map(String::as_str).collect();
        let want = text.clone().map(|t| (t, *votes));
        let got = majority_vote(&reads, *min_agree, *use_regex);
        m.check(&(&reads, min_agree, use_regex), got, want);
    }
    m.assert_none();
}

#[test]
fn classify_and_parse_agree_with_reference() {
    let corpus = corpus();
    let mut m = Mismatches::new("classify/parse");
    for Single(input, _, valid, corrected, _, corrected_valid) in single_rows(&corpus) {
        m.check(input, classify(input).is_valid(), *valid);
        let info = parse(input);
        // The reference pipeline publishes the corrected text and validates it.
        m.check(input, (info.text.as_str(), info.valid), (corrected.as_str(), *corrected_valid));
        m.check(input, info.format, classify(corrected));
    }
    m.assert_none();
}

#[test]
fn repairs_are_confusable_substitutions_only() {
    // Every digit-slot repair maps a letter onto a digit it is confused with, so the OCR
    // distance between the normalised input and the repaired text is 0.3 per change.
    let corpus = corpus();
    let mut m = Mismatches::new("ocr_distance of repairs");
    for Single(input, normalised, _, corrected, changed, _) in single_rows(&corpus) {
        if !*changed {
            continue;
        }
        let substitutions = normalised
            .bytes()
            .zip(corrected.bytes())
            .filter(|(a, b)| a != b)
            .count();
        let want = (3 * substitutions) as f32 / 10.0;
        let got = (normalised.len(), ocr_distance(normalised, corrected));
        m.check(input, got, (corrected.len(), want));
    }
    m.assert_none();
}

#[test]
fn weighted_vote_invariants_hold_on_every_vote_group() {
    let corpus = corpus();
    let mut groups = 0usize;
    for Vote(reads, ..) in &corpus.vote {
        let weighted: Vec<WeightedRead> = reads
            .iter()
            .enumerate()
            .map(|(i, text)| WeightedRead::new(text.as_str(), 0.5 + 0.1 * (i % 5) as f32, 0.8))
            .collect();
        let usable = reads
            .iter()
            .map(|r| normalise(r).len())
            .filter(|&len| len > 0 && len <= MAX_VOTE_LEN)
            .count();
        match weighted_vote(&weighted) {
            None => assert_eq!(usable, 0, "{reads:?}"),
            Some(result) => {
                groups += 1;
                assert_eq!(result.total, usable, "{reads:?}");
                assert!((0.0..=1.0).contains(&result.score), "{reads:?} -> {result:?}");
                let support_ok = (1..=result.total).contains(&result.support);
                assert!(support_ok, "{reads:?} -> {result:?}");
                assert_eq!(result.valid, is_valid(&result.text), "{reads:?} -> {result:?}");
                assert_eq!(normalise(&result.text), result.text, "{reads:?} -> {result:?}");
                assert_eq!(format_correct(&result.text), (result.text.clone(), false), "{reads:?}");
            }
        }
    }
    assert!(groups >= 1_000, "only {groups} vote groups produced a result");
}
