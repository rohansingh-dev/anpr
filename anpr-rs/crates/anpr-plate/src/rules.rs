//! Normalisation, format validation, classification and digit-slot correction.
//!
//! Faithful port of `normalise`, `is_valid_indian_plate` and `format_correct` from the
//! Python reference `anpr/postprocess.py`. Every regex below is applied to *normalised*
//! text (ASCII `A-Z0-9` only), where Python's `\d` is exactly `[0-9]`, so the patterns are
//! written with `[0-9]`.

use std::{fmt, sync::LazyLock};

use regex::Regex;
use serde::{Deserialize, Serialize};

use crate::states::{is_state, state_name};

/// Which registration format a plate text satisfies; see [`classify`].
///
/// The serde representation is snake_case (`"trade_cert"`, `"temporary_kl"`, ...).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PlateFormat {
    /// Standard series `SS 00 A[A[A]] 0000` with a known state code, e.g. `KA05MN1234`.
    Standard,
    /// Bharat series `YY BH 0000 A[A]`, e.g. `21BH2345AA`.
    Bharat,
    /// Trade certificate / dealer temporary `SS 00 TC 0[0[0[0]]] [A]`, e.g. `MH20TC744A`.
    TradeCert,
    /// T-series temporary `T MMYY SS 000[0] A[A]`, e.g. `T1026HR4321A`.
    Temporary,
    /// Kerala-style temporary with a `TEMP` infix `SS 00 A TEMP 000[0]`, e.g. `KL39PTEMP7834`.
    TemporaryKl,
    /// Bharat-series trade variant `YY BH 0000 TC`, e.g. `25BH9465TC`.
    BharatTrade,
    /// Military `YY A 00000[0] A` (broad arrow stripped by normalisation), e.g. `26A123456X`.
    Military,
    /// Diplomatic / consular / UN `00[0] CD|CC|UN 0[0[0[0]]] [A]`, e.g. `77CD01`.
    Diplomatic,
    /// Older or unusual layouts accepted only by the fallback rule (state-code head and a
    /// 4-digit tail), e.g. `DL3CAB1234`.
    Legacy,
    /// Not a recognised Indian plate.
    #[default]
    Unknown,
}

impl PlateFormat {
    /// Every variant, in declaration order.
    pub const ALL: [PlateFormat; 10] = [
        PlateFormat::Standard,
        PlateFormat::Bharat,
        PlateFormat::TradeCert,
        PlateFormat::Temporary,
        PlateFormat::TemporaryKl,
        PlateFormat::BharatTrade,
        PlateFormat::Military,
        PlateFormat::Diplomatic,
        PlateFormat::Legacy,
        PlateFormat::Unknown,
    ];

    /// Stable snake_case name, identical to the serde representation (e.g. `"trade_cert"`).
    pub const fn as_str(self) -> &'static str {
        match self {
            PlateFormat::Standard => "standard",
            PlateFormat::Bharat => "bharat",
            PlateFormat::TradeCert => "trade_cert",
            PlateFormat::Temporary => "temporary",
            PlateFormat::TemporaryKl => "temporary_kl",
            PlateFormat::BharatTrade => "bharat_trade",
            PlateFormat::Military => "military",
            PlateFormat::Diplomatic => "diplomatic",
            PlateFormat::Legacy => "legacy",
            PlateFormat::Unknown => "unknown",
        }
    }

    /// `true` for every format except [`PlateFormat::Unknown`]; this is what [`is_valid`]
    /// reports.
    pub const fn is_valid(self) -> bool {
        !matches!(self, PlateFormat::Unknown)
    }

    /// `true` for the fully specified formats, i.e. everything except
    /// [`PlateFormat::Legacy`] (accepted by the loose fallback rule only) and
    /// [`PlateFormat::Unknown`].
    pub const fn is_strict(self) -> bool {
        !matches!(self, PlateFormat::Legacy | PlateFormat::Unknown)
    }
}

impl fmt::Display for PlateFormat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Everything known about one plate text: see [`parse`].
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct PlateInfo {
    /// Normalised and format-corrected text (uppercase `A-Z0-9`, no separators).
    pub text: String,
    /// `text` passes [`is_valid`] (any format other than [`PlateFormat::Unknown`]).
    pub valid: bool,
    /// The rule that accepted `text`.
    pub format: PlateFormat,
    /// Registration state code, e.g. `"KA"`; `"BH"` for Bharat-series plates; `None` for
    /// military, diplomatic and unrecognised plates.
    ///
    /// Also `None` for any other layout whose state slot reads `BH` (`BH01AB1234`,
    /// `T1026BH4321A`): the reference validator accepts such text because its `STATES` set
    /// contains `BH`, so it stays valid, but `BH` is the Bharat series, not a state, and
    /// genuine Bharat-series plates always start with a two-digit year.
    pub state_code: Option<String>,
    /// Full name for `state_code`, see [`state_name`](crate::state_name).
    pub state_name: Option<&'static str>,
    /// Issuing RTO, e.g. `"KA05"` for `KA05MN1234` (also trade-certificate and Kerala
    /// temporary plates, and legacy plates with a 1-2 digit district such as `DL3` for
    /// `DL3CAB1234`); `None` where the format carries no RTO, and whenever `state_code` is
    /// `None`.
    pub rto_code: Option<String>,
}

/// Compiled reference patterns, built once on first use.
struct Patterns {
    std: Regex,
    bh: Regex,
    tc: Regex,
    temp: Regex,
    bhtc: Regex,
    temp2: Regex,
    mil: Regex,
    diplo: Regex,
    one_digit: Regex,
    three_digits: Regex,
    trade: Regex,
    std_junk: Regex,
    bh_junk: Regex,
    tc_junk: Regex,
    temp_junk: Regex,
}

static PATTERNS: LazyLock<Patterns> = LazyLock::new(Patterns::new);

impl Patterns {
    fn new() -> Self {
        Self {
            // Python: STD = ^[A-Z]{2}\d{2}[A-Z]{1,3}\d{4}$
            std: compile(r"^[A-Z]{2}[0-9]{2}[A-Z]{1,3}[0-9]{4}$"),
            // BH = ^\d{2}BH\d{4}[A-Z]{1,2}$
            bh: compile(r"^[0-9]{2}BH[0-9]{4}[A-Z]{1,2}$"),
            // TC = ^[A-Z]{2}\d{2}TC\d{1,4}[A-Z]?$
            tc: compile(r"^[A-Z]{2}[0-9]{2}TC[0-9]{1,4}[A-Z]?$"),
            // TEMP = ^T\d{4}[A-Z]{2}\d{3,4}[A-Z]{1,2}$
            temp: compile(r"^T[0-9]{4}[A-Z]{2}[0-9]{3,4}[A-Z]{1,2}$"),
            // BHTC = ^\d{2}BH\d{4}TC$
            bhtc: compile(r"^[0-9]{2}BH[0-9]{4}TC$"),
            // TEMP2 = ^[A-Z]{2}\d{2}[A-Z]TEMP\d{3,4}$
            temp2: compile(r"^[A-Z]{2}[0-9]{2}[A-Z]TEMP[0-9]{3,4}$"),
            // MIL = ^\d{2}[A-Z]\d{5,6}[A-Z]$
            mil: compile(r"^[0-9]{2}[A-Z][0-9]{5,6}[A-Z]$"),
            // DIPLO = ^\d{2,3}(CD|CC|UN)\d{1,4}[A-Z]?$
            diplo: compile(r"^[0-9]{2,3}(?:CD|CC|UN)[0-9]{1,4}[A-Z]?$"),
            // Regular numbers that a repair would turn into another car's number.
            // ONE_DIGIT = ^(DL[1-9][A-HJ-NP-Z]{1,3}|[A-Z]{2}[1-9][A-HJ-NP-Z]{1,2})\d{4}$
            one_digit: compile(r"^(?:DL[1-9][A-HJ-NP-Z]{1,3}|[A-Z]{2}[1-9][A-HJ-NP-Z]{1,2})[0-9]{4}$"),
            // THREE_DIGITS = ^([A-Z]{2}\d{2}[A-HJ-NP-Z]{2,3}|DL[1-9][A-HJ-NP-Z]{3})\d{3}$
            three_digits: compile(r"^(?:[A-Z]{2}[0-9]{2}[A-HJ-NP-Z]{2,3}|DL[1-9][A-HJ-NP-Z]{3})[0-9]{3}$"),
            // TRADE = ^[A-Z]{2}\d{2}TC([A-HJ-NP-Z]\d{1,4}|\d{1,4}[A-Z]{2})$
            trade: compile(r"^[A-Z]{2}[0-9]{2}TC(?:[A-HJ-NP-Z][0-9]{1,4}|[0-9]{1,4}[A-Z]{2})$"),
            // Repair patterns of format_correct(); capture groups and their greedy / lazy
            // quantifiers are kept verbatim because they decide how a text is split.
            std_junk: compile(r"^([A-Z]{2})([A-Z0-9]{2})([A-Z]{1,3})([A-Z0-9]{4})$"),
            bh_junk: compile(r"^([0-9]{2})BH([A-Z0-9]{4})([A-Z]{1,2})$"),
            tc_junk: compile(r"^([A-Z]{2})([A-Z0-9]{2})TC([A-Z0-9]{1,4}?)([A-Z]?)$"),
            temp_junk: compile(r"^T([A-Z0-9]{4})([A-Z]{2})([A-Z0-9]{3,4})([A-Z]{1,2})$"),
        }
    }
}

/// Compiles one of the built-in patterns above. They are string literals exercised by the
/// unit tests, so a failure here is a programming error, never a reaction to input.
fn compile(pattern: &str) -> Regex {
    Regex::new(pattern).unwrap_or_else(|err| panic!("built-in plate pattern {pattern:?}: {err}"))
}

/// Canonical plate text: uppercase, ASCII letters and digits only.
///
/// Port of the reference `normalise`: `re.sub("[^A-Za-z0-9]", "", raw.strip().upper())`.
/// Separators, whitespace, punctuation and non-ASCII characters are dropped; characters are
/// never rewritten (no `O`→`0` style mapping here, that only happens inside digit slots in
/// [`format_correct`]).
///
/// Uppercasing is Python's full Unicode case mapping as the reference runs it (Python 3.11,
/// Unicode 14.0), frozen in a table so the result never depends on the Unicode version of
/// the Rust toolchain. Exactly 17 non-ASCII characters uppercase to text containing ASCII
/// letters, and those letters survive: `ß`→`SS`, `ı`→`I`, `ŉ`→`N`, `ſ`→`S`, `ǰ`→`J`,
/// `ẖ ẗ ẘ ẙ ẚ`→`H T W Y A`, and the ligatures `ﬀ ﬁ ﬂ ﬃ ﬄ ﬅ ﬆ`→`FF FI FL FFI FFL ST ST`.
/// Every other non-ASCII character is dropped. `tests/parity.rs` checks this against the
/// reference for every Unicode scalar value.
///
/// ```
/// assert_eq!(anpr_plate::normalise(" ka 05-mn.1234\n"), "KA05MN1234");
/// assert_eq!(anpr_plate::normalise("HR26BR9044"), "HR26BR9044"); // B is not turned into 8
/// assert_eq!(anpr_plate::normalise("Straße"), "STRASSE");
/// ```
pub fn normalise(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len().min(64));
    for c in raw.chars() {
        if c.is_ascii_alphanumeric() {
            out.push(c.to_ascii_uppercase());
        } else if !c.is_ascii() {
            out.push_str(upper_to_ascii(c));
        }
    }
    out
}

/// The ASCII letters and digits in the uppercase form of a non-ASCII character, as Python
/// 3.11 (Unicode 14.0) `str.upper()` produces it; `""` for every character not listed.
///
/// Comments give the reference's full uppercase mapping; combining marks and modifier
/// letters in it are not ASCII and are dropped by normalisation.
const fn upper_to_ascii(c: char) -> &'static str {
    match c {
        '\u{00DF}' => "SS",  // ß sharp s → SS
        '\u{0131}' => "I",   // ı dotless i → I
        '\u{0149}' => "N",   // ŉ n preceded by apostrophe → ʼN
        '\u{017F}' => "S",   // ſ long s → S
        '\u{01F0}' => "J",   // ǰ j with caron → J + U+030C
        '\u{1E96}' => "H",   // ẖ h with line below → H + U+0331
        '\u{1E97}' => "T",   // ẗ t with diaeresis → T + U+0308
        '\u{1E98}' => "W",   // ẘ w with ring above → W + U+030A
        '\u{1E99}' => "Y",   // ẙ y with ring above → Y + U+030A
        '\u{1E9A}' => "A",   // ẚ a with right half ring → Aʾ
        '\u{FB00}' => "FF",  // ﬀ
        '\u{FB01}' => "FI",  // ﬁ
        '\u{FB02}' => "FL",  // ﬂ
        '\u{FB03}' => "FFI", // ﬃ
        '\u{FB04}' => "FFL", // ﬄ
        '\u{FB05}' => "ST",  // ﬅ long s t
        '\u{FB06}' => "ST",  // ﬆ
        _ => "",
    }
}

/// `true` when two bytes starting at `start` form a code from [`STATES`](crate::STATES).
fn state_at(text: &[u8], start: usize) -> bool {
    text.get(start..start.saturating_add(2)).is_some_and(is_state)
}

/// `true` when normalised `t` is a whole, regular number as it stands, so that its letters are
/// letters and not misread digits: every strict format, and the numbers that
/// [`format_correct`] leaves alone although a repair would fit them (`GJ1AX3162` is not
/// `GJ14X3162`). Such a read is no evidence for any other number.
pub(crate) fn is_regular(t: &str) -> bool {
    let p = &*PATTERNS;
    classify_normalised(t).is_strict()
        || (state_at(t.as_bytes(), 0) && (p.one_digit.is_match(t) || p.three_digits.is_match(t) || p.trade.is_match(t)))
}

/// `true` for Delhi's own layout: a district of one digit, then the category letter and the
/// series (`DL3SBS9880`). Not an old format there, but the one that every new vehicle gets.
pub(crate) fn is_delhi(t: &str) -> bool {
    t.starts_with("DL") && PATTERNS.one_digit.is_match(t)
}

/// [`classify`] for text that is already normalised.
///
/// Same rules as the reference validator, so `is_valid` (their union) is unaffected by the
/// order; where two strict patterns overlap, the more specific one is reported: a
/// trade-certificate text that also fits the standard pattern (`PB20TC2168`, an example
/// from the reference itself) is [`PlateFormat::TradeCert`], and a Bharat-series text
/// ending in `TC` (`25BH9465TC`) is [`PlateFormat::BharatTrade`].
pub(crate) fn classify_normalised(t: &str) -> PlateFormat {
    let p = &*PATTERNS;
    let b = t.as_bytes();
    let state_head = state_at(b, 0);
    if state_head && p.tc.is_match(t) {
        PlateFormat::TradeCert
    } else if state_head && p.std.is_match(t) {
        PlateFormat::Standard
    } else if p.bhtc.is_match(t) {
        PlateFormat::BharatTrade
    } else if p.bh.is_match(t) {
        PlateFormat::Bharat
    } else if p.temp.is_match(t) && state_at(b, 5) {
        PlateFormat::Temporary
    } else if state_head && p.temp2.is_match(t) {
        PlateFormat::TemporaryKl
    } else if p.mil.is_match(t) {
        PlateFormat::Military
    } else if p.diplo.is_match(t) {
        PlateFormat::Diplomatic
    } else if state_head && has_digit_tail(b) {
        // Python: t[:2] in STATES and t[-4:].isdigit()
        PlateFormat::Legacy
    } else {
        PlateFormat::Unknown
    }
}

/// Python `t[-4:].isdigit()` on normalised text that starts with a two-letter state code:
/// a shorter text would put letters into its last four characters, so this is
/// "at least four characters, the last four all digits".
fn has_digit_tail(b: &[u8]) -> bool {
    b.len() >= 4 && b[b.len() - 4..].iter().all(u8::is_ascii_digit)
}

/// Which rule accepts `text` (normalised first); [`PlateFormat::Unknown`] if none does.
///
/// Uses exactly the reference validator's rules, so `classify(t) != Unknown` is
/// [`is_valid`]. Where two strict patterns both accept a text the more specific one is
/// reported: `PB20TC2168` (standard *and* trade-certificate shape) is
/// [`PlateFormat::TradeCert`], `25BH9465TC` is [`PlateFormat::BharatTrade`].
/// [`PlateFormat::Legacy`] is reported only when no strict pattern applies.
///
/// ```
/// use anpr_plate::{classify, PlateFormat};
/// assert_eq!(classify("KA05MN1234"), PlateFormat::Standard);
/// assert_eq!(classify("22 BH 1234 AB"), PlateFormat::Bharat);
/// assert_eq!(classify("PB20TC2168"), PlateFormat::TradeCert);
/// assert_eq!(classify("DL3CAB1234"), PlateFormat::Legacy);
/// assert_eq!(classify("HELLO"), PlateFormat::Unknown);
/// ```
pub fn classify(text: &str) -> PlateFormat {
    classify_normalised(&normalise(text))
}

/// `true` when `text` (normalised first) is a plausible Indian plate.
///
/// Exactly the reference `is_valid_indian_plate`: one of the strict formats
/// (standard, BH, trade certificate, T-series temporary, BH trade, Kerala `TEMP`, military,
/// diplomatic) or the legacy fallback (a known state code followed by anything ending in
/// four digits). Equivalent to `classify(text) != PlateFormat::Unknown`.
///
/// ```
/// assert!(anpr_plate::is_valid("MH 12 AB 1234"));
/// assert!(!anpr_plate::is_valid("XX12AB1234"));
/// ```
#[doc(alias = "is_valid_indian_plate")]
pub fn is_valid(text: &str) -> bool {
    classify(text).is_valid()
}

/// The reference `CONFUSE_DIGITS` map: letters OCR commonly emits in place of a digit.
/// Every other byte is returned unchanged.
pub(crate) fn confuse_digit(c: u8) -> u8 {
    match c {
        b'O' | b'Q' | b'D' => b'0',
        b'I' | b'L' | b'T' => b'1',
        b'S' => b'5',
        b'B' => b'8',
        b'Z' => b'2',
        b'A' => b'4',
        other => other,
    }
}

/// Appends `zone` with every confusable letter mapped to its digit.
fn push_digits(out: &mut String, zone: &str) {
    out.extend(zone.bytes().map(|c| char::from(confuse_digit(c))));
}

/// Text of capture group `i`, or `""` when it did not participate.
fn group<'t>(caps: &regex::Captures<'t>, i: usize) -> &'t str {
    caps.get(i).map_or("", |m| m.as_str())
}

/// Fixes OCR letter/digit confusions inside the digit slots of an otherwise valid plate.
///
/// Port of the reference `format_correct`: returns `(text, changed)` where `text` is the
/// normalised input, or a repaired copy when one of the standard / BH / trade-certificate /
/// T-series layouts fits after mapping `O Q D → 0`, `I L T → 1`, `S → 5`, `B → 8`,
/// `Z → 2`, `A → 4` in its digit zones. Letter zones are never touched, and text that is
/// already valid in a strict family is returned unchanged. So are regular numbers that a
/// repair would turn into another car's: one-digit districts (`DL3SBS9880`, `GJ1AX3162`) and
/// serials of three digits (`MH04CZ862`, which stays invalid and is reported as uncertain).
/// When `changed` is `true` the returned text always passes [`is_valid`].
///
/// ```
/// assert_eq!(anpr_plate::format_correct("KA O5 MN 1Z34"), ("KA05MN1234".to_string(), true));
/// assert_eq!(anpr_plate::format_correct("HR26BR9044"), ("HR26BR9044".to_string(), false));
/// assert_eq!(anpr_plate::format_correct("DL3SBS9880"), ("DL3SBS9880".to_string(), false));
/// ```
pub fn format_correct(text: &str) -> (String, bool) {
    let t = normalise(text);
    match repair_normalised(&t) {
        Some(fixed) => (fixed, true),
        None => (t, false),
    }
}

/// Body of [`format_correct`] on normalised text; `None` means "return the input as is".
fn repair_normalised(t: &str) -> Option<String> {
    let p = &*PATTERNS;
    let b = t.as_bytes();
    let state_head = state_at(b, 0);

    // Already valid in a strict family: nothing to fix.
    if state_head && p.std.is_match(t) {
        return None;
    }
    if p.bh.is_match(t) {
        return None;
    }
    if state_head && p.tc.is_match(t) {
        return None;
    }
    if p.temp.is_match(t) && state_at(b, 5) {
        return None;
    }
    if p.bhtc.is_match(t) || p.mil.is_match(t) || p.diplo.is_match(t) {
        return None;
    }
    // One-digit district (`DL3SBS9880`, a Delhi scooter, is not `DL35BS9880`), a serial of three
    // digits (`MH04CZ862` is not `MH04C2862`) or a trade plate with more letters
    // (`MH14TC206AN`): regular as they stand. A slip in the district (`MHO4CZ862`) leaves the
    // rest what it is.
    if state_head {
        let mut whole = String::with_capacity(t.len());
        whole.push_str(t.get(..2).unwrap_or_default());
        push_digits(&mut whole, t.get(2..4).unwrap_or_default());
        whole.push_str(t.get(4..).unwrap_or_default());
        if p.one_digit.is_match(t) || p.three_digits.is_match(&whole) || p.trade.is_match(&whole) {
            return None;
        }
    }

    // Standard plate with junk in its digit zones.
    if let Some(caps) = p.std_junk.captures(t) {
        let (state, district, series, number) =
            (group(&caps, 1), group(&caps, 2), group(&caps, 3), group(&caps, 4));
        if is_state(state.as_bytes()) && series != "TC" && series != "BH" {
            let mut fixed = String::with_capacity(t.len());
            fixed.push_str(state);
            push_digits(&mut fixed, district);
            fixed.push_str(series);
            push_digits(&mut fixed, number);
            if p.std.is_match(&fixed) {
                return Some(fixed);
            }
        }
    }

    // Bharat series with junk in the number.
    if let Some(caps) = p.bh_junk.captures(t) {
        let mut fixed = String::with_capacity(t.len());
        fixed.push_str(group(&caps, 1));
        fixed.push_str("BH");
        push_digits(&mut fixed, group(&caps, 2));
        fixed.push_str(group(&caps, 3));
        if p.bh.is_match(&fixed) {
            return Some(fixed);
        }
    }

    // Trade certificate with junk in the digit zones. The serial is lazy and the series
    // letter optional, so a trailing letter is kept as the series when possible.
    if let Some(caps) = p.tc_junk.captures(t) {
        let state = group(&caps, 1);
        if is_state(state.as_bytes()) {
            let mut fixed = String::with_capacity(t.len());
            fixed.push_str(state);
            push_digits(&mut fixed, group(&caps, 2));
            fixed.push_str("TC");
            push_digits(&mut fixed, group(&caps, 3));
            fixed.push_str(group(&caps, 4));
            if p.tc.is_match(&fixed) {
                return Some(fixed);
            }
        }
    }

    // T-series temporary with junk in the digit zones (serial is greedy: 4 before 3).
    if let Some(caps) = p.temp_junk.captures(t) {
        let state = group(&caps, 2);
        if is_state(state.as_bytes()) {
            let mut fixed = String::with_capacity(t.len());
            fixed.push('T');
            push_digits(&mut fixed, group(&caps, 1));
            fixed.push_str(state);
            push_digits(&mut fixed, group(&caps, 3));
            fixed.push_str(group(&caps, 4));
            if p.temp.is_match(&fixed) {
                return Some(fixed);
            }
        }
    }
    None
}

/// Normalises, format-corrects and classifies `text`, and extracts state and RTO.
///
/// `info.text` is what the reference pipeline publishes as the plate: the corrected text
/// (which equals the normalised input whenever no repair applies).
///
/// ```
/// use anpr_plate::{parse, PlateFormat};
/// let info = parse("ka o5 mn 1234");
/// assert_eq!(info.text, "KA05MN1234");
/// assert!(info.valid);
/// assert_eq!(info.format, PlateFormat::Standard);
/// assert_eq!(info.state_code.as_deref(), Some("KA"));
/// assert_eq!(info.state_name, Some("Karnataka"));
/// assert_eq!(info.rto_code.as_deref(), Some("KA05"));
/// ```
pub fn parse(text: &str) -> PlateInfo {
    let (text, _) = format_correct(text);
    let format = classify_normalised(&text);
    let state_code = state_code_of(&text, format);
    let state_name = state_code.and_then(state_name);
    // No state, no issuing RTO (see `PlateInfo::state_code`).
    let rto_code = state_code.and_then(|_| rto_code_of(&text, format));
    PlateInfo {
        valid: format.is_valid(),
        state_code: state_code.map(str::to_owned),
        state_name,
        rto_code,
        text,
        format,
    }
}

/// State code carried by a classified plate.
///
/// `BH` stands for a state only in the Bharat formats. Elsewhere the reference validator
/// accepts it in the state slot purely because `BH` is in its `STATES` set, so such text
/// stays valid but names no state.
fn state_code_of(t: &str, format: PlateFormat) -> Option<&str> {
    let code = match format {
        PlateFormat::Bharat | PlateFormat::BharatTrade => return Some("BH"),
        PlateFormat::Standard
        | PlateFormat::TradeCert
        | PlateFormat::TemporaryKl
        | PlateFormat::Legacy => t.get(..2),
        PlateFormat::Temporary => t.get(5..7),
        PlateFormat::Military | PlateFormat::Diplomatic | PlateFormat::Unknown => None,
    };
    code.filter(|&code| code != "BH")
}

/// Issuing-RTO prefix of a classified plate (only meaningful when it names a state).
fn rto_code_of(t: &str, format: PlateFormat) -> Option<String> {
    match format {
        // State code + two-digit district are fixed by the pattern.
        PlateFormat::Standard | PlateFormat::TradeCert | PlateFormat::TemporaryKl => {
            t.get(..4).map(str::to_owned)
        }
        // Old layouts: a one- or two-digit district right after the state, then a letter.
        PlateFormat::Legacy => {
            let b = t.as_bytes();
            let digits = b.iter().skip(2).take_while(|c| c.is_ascii_digit()).count();
            let followed_by_letter = b.get(2 + digits).is_some_and(u8::is_ascii_uppercase);
            if (1..=2).contains(&digits) && followed_by_letter {
                t.get(..2 + digits).map(str::to_owned)
            } else {
                None
            }
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_patterns_compile() {
        let p = &*PATTERNS;
        assert!(p.std.is_match("KA05MN1234"));
        assert!(p.bh.is_match("21BH2345AA"));
        assert!(p.tc.is_match("MH20TC744A"));
        assert!(p.temp.is_match("T1026HR4321A"));
        assert!(p.bhtc.is_match("25BH9465TC"));
        assert!(p.temp2.is_match("KL39PTEMP7834"));
        assert!(p.mil.is_match("26A123456X"));
        assert!(p.diplo.is_match("105UN123"));
        assert!(p.std_junk.is_match("KAO5MN1Z34"));
        assert!(p.bh_junk.is_match("21BHZ345AA"));
        assert!(p.tc_junk.is_match("MH2OTC744A"));
        assert!(p.temp_junk.is_match("T1O26HR4321A"));
    }

    #[test]
    fn normalise_strips_separators_and_uppercases() {
        assert_eq!(normalise("ka 05-mn.1234"), "KA05MN1234");
        assert_eq!(normalise("KA05\nMN1234"), "KA05MN1234"); // two-row bike plate
        assert_eq!(normalise("  \t "), "");
        assert_eq!(normalise(""), "");
        assert_eq!(normalise("↑26A123456X"), "26A123456X"); // military broad arrow
        assert_eq!(normalise("HR26BR9044"), "HR26BR9044");
    }

    #[test]
    fn normalise_follows_python_unicode_uppercasing() {
        // Python: "ß".upper() == "SS", "ﬁ".upper() == "FI", "ı".upper() == "I", ...
        assert_eq!(normalise("ß"), "SS");
        assert_eq!(normalise("ﬁ"), "FI");
        assert_eq!(normalise("ﬃ"), "FFI");
        assert_eq!(normalise("ı"), "I");
        assert_eq!(normalise("ſ"), "S");
        assert_eq!(normalise("ŉ"), "N");
        assert_eq!(normalise("ǰ"), "J");
        assert_eq!(normalise("ẖẗẘẙẚ"), "HTWYA");
        assert_eq!(normalise("ﬅﬆ"), "STST");
        // Non-ASCII letters / digits that do not uppercase to ASCII are dropped.
        assert_eq!(normalise("ＫＡ０５"), "");
        assert_eq!(normalise("é٣३K\u{212a}"), "K");
        assert_eq!(normalise("🚗 KA\u{200b}05"), "KA05");
    }

    #[test]
    fn normalise_does_not_follow_the_toolchain_unicode_tables() {
        // U+1DF95 is unassigned in Unicode 14.0 (Python 3.11, the reference): dropped. Newer
        // Unicode versions give it an uppercase "SS", which `char::to_uppercase` reports.
        assert_eq!(normalise("\u{1DF95}"), "");
        assert_eq!(format_correct("KA05MN\u{1DF95}1234"), ("KA05MN1234".to_string(), false));
        assert_eq!(classify("KA05MN\u{1DF95}1234"), PlateFormat::Standard);
    }

    #[test]
    fn normalise_keeps_only_ascii_alphanumerics_and_the_17_reference_mappings() {
        // Written out independently of `upper_to_ascii`, from Python 3.11 `str.upper()`.
        const MAPPED: [(char, &str); 17] = [
            ('ß', "SS"),
            ('ı', "I"),
            ('ŉ', "N"),
            ('ſ', "S"),
            ('ǰ', "J"),
            ('ẖ', "H"),
            ('ẗ', "T"),
            ('ẘ', "W"),
            ('ẙ', "Y"),
            ('ẚ', "A"),
            ('ﬀ', "FF"),
            ('ﬁ', "FI"),
            ('ﬂ', "FL"),
            ('ﬃ', "FFI"),
            ('ﬄ', "FFL"),
            ('ﬅ', "ST"),
            ('ﬆ', "ST"),
        ];
        let mut buf = [0u8; 4];
        let mut non_empty = 0usize;
        for c in (0..=u32::from(char::MAX)).filter_map(char::from_u32) {
            let got = normalise(c.encode_utf8(&mut buf));
            let want = if c.is_ascii_alphanumeric() {
                c.to_ascii_uppercase().to_string()
            } else {
                MAPPED
                    .iter()
                    .find(|(from, _)| *from == c)
                    .map_or_else(String::new, |(_, to)| (*to).to_string())
            };
            assert_eq!(got, want, "U+{:04X}", u32::from(c));
            non_empty += usize::from(!got.is_empty());
        }
        assert_eq!(non_empty, 62 + MAPPED.len());
    }

    #[test]
    fn classify_reports_each_family() {
        let cases = [
            ("KA05MN1234", PlateFormat::Standard),
            ("DL01CAB1234", PlateFormat::Standard),
            ("GJ13Y4287", PlateFormat::Standard),
            ("21BH2345AA", PlateFormat::Bharat),
            ("23BH5193X", PlateFormat::Bharat),
            ("MH20TC744A", PlateFormat::TradeCert),
            ("TN19TC9", PlateFormat::TradeCert),
            ("T1026HR4321A", PlateFormat::Temporary),
            ("KL39PTEMP7834", PlateFormat::TemporaryKl),
            ("25BH9465TC", PlateFormat::BharatTrade),
            ("26A123456X", PlateFormat::Military),
            ("77CD01", PlateFormat::Diplomatic),
            ("105UN123", PlateFormat::Diplomatic),
            ("DL3CAB1234", PlateFormat::Legacy),
            ("MH4705851", PlateFormat::Legacy),
            ("KA1234", PlateFormat::Legacy),
            ("XX05MN1234", PlateFormat::Unknown),
            ("KA05MN123", PlateFormat::Unknown),
            ("KA123", PlateFormat::Unknown),
            ("T1026XX4321A", PlateFormat::Unknown),
            ("", PlateFormat::Unknown),
        ];
        for (text, want) in cases {
            assert_eq!(classify(text), want, "{text}");
            assert_eq!(is_valid(text), want.is_valid(), "{text}");
        }
    }

    #[test]
    fn classify_reports_the_most_specific_overlapping_rule() {
        // Fits both STD (series "TC") and TC: a trade certificate (reference example).
        assert_eq!(classify("PB20TC2168"), PlateFormat::TradeCert);
        assert_eq!(classify("MH20TC1234"), PlateFormat::TradeCert);
        // Fits both BH (series "TC") and BHTC.
        assert_eq!(classify("25BH9465TC"), PlateFormat::BharatTrade);
        assert_eq!(classify("25BH9465TX"), PlateFormat::Bharat);
        // "BH" is a state code in the reference set, so BH01AB1234 is a standard plate.
        assert_eq!(classify("BH01AB1234"), PlateFormat::Standard);
        // A non-state head never makes a TC plate.
        assert_eq!(classify("XX20TC1234"), PlateFormat::Unknown);
    }

    #[test]
    fn format_correct_repairs_digit_slots_only() {
        // Expected values produced by the Python reference.
        let cases = [
            ("KAO5MN1234", "KA05MN1234", true),
            ("KA05MNI2S4", "KA05MN1254", true),
            ("ka o5 mn 1z34", "KA05MN1234", true),
            ("21BHZ345AA", "21BH2345AA", true),
            ("MH2OTC744A", "MH20TC744A", true),
            ("MH20TCO7", "MH20TC07", true),
            ("T1O26HR4321A", "T1026HR4321A", true),
            ("KA05MN1234", "KA05MN1234", false),
            ("HR26BR9044", "HR26BR9044", false),
            ("KA05BH1234", "KA05BH1234", false),
            ("XXO5MN1234", "XXO5MN1234", false),
            ("KAO5MN12E4", "KAO5MN12E4", false),
            ("", "", false),
        ];
        for (input, want, changed) in cases {
            assert_eq!(format_correct(input), (want.to_string(), changed), "{input}");
        }
    }

    #[test]
    fn format_correct_leaves_regular_numbers_alone() {
        // Delhi: district, category letter (S = two-wheeler), series. Never DL35BS9880.
        for t in [
            "DL3SBS9880", "DL8SNA6912", "DL3SG5928", "DL6ST7680", "GJ1AX3162", "GJ5BH7269", "MH04CZ862", "GJ01KD880",
            "NL06AGZ623", "DL3SBS988", "MH14TC206AN", "MH14TCD204", "MHO4CZ862", "MHI4TC206AN",
        ] {
            assert_eq!(format_correct(t), (t.to_string(), false), "{t}");
        }
        assert!(is_valid("DL3SBS9880") && is_valid("GJ1AX3162") && !is_valid("MH04CZ862"));
        // A slip of the OCR is still repaired: no district 0, no three-letter series outside
        // Delhi, and I and O are not given out as series letters.
        for (t, want) in [("KA0SMN1234", "KA05MN1234"), ("GJ1BKB1775", "GJ18KB1775"), ("KA05MNO234", "KA05MN0234"), ("MP1OP3321", "MP10P3321"), ("MH12AB12O4", "MH12AB1204")] {
            assert_eq!(format_correct(t), (want.to_string(), true), "{t}");
        }
    }

    #[test]
    fn format_correct_keeps_python_group_splits() {
        // TC junk: lazy serial + optional series letter keeps the last letter as series.
        assert_eq!(format_correct("MH2OTC7O4A"), ("MH20TC704A".to_string(), true));
        // Two letters behind the serial are a layout of their own, not a slip.
        assert_eq!(format_correct("MH2OTC74AB"), ("MH2OTC74AB".to_string(), false));
        // TEMP junk: the greedy 4-char serial swallows a trailing series letter when it can
        // (A becomes 4), even though "T1026HR432AB" would itself be valid.
        assert_eq!(format_correct("T1O26HR432AB"), ("T1026HR4324B".to_string(), true));
        assert_eq!(format_correct("T1O26HR432A"), ("T1026HR432A".to_string(), true));
        // Valid as read: returned untouched.
        assert_eq!(format_correct("T1026HR432AB"), ("T1026HR432AB".to_string(), false));
    }

    #[test]
    fn corrected_text_is_always_valid() {
        for input in ["KAO5MN1234", "21BHZ345AA", "MH2OTC744A", "T1O26HR4321A", "T1O26HR432AB"] {
            let (text, changed) = format_correct(input);
            assert!(changed, "{input}");
            assert!(is_valid(&text), "{input} -> {text}");
        }
    }

    #[test]
    fn parse_extracts_state_and_rto() {
        let std = parse("ka 05 mn 1234");
        assert_eq!(
            std,
            PlateInfo {
                text: "KA05MN1234".into(),
                valid: true,
                format: PlateFormat::Standard,
                state_code: Some("KA".into()),
                state_name: Some("Karnataka"),
                rto_code: Some("KA05".into()),
            }
        );

        let bh = parse("21 BH 2345 AA");
        assert_eq!(bh.format, PlateFormat::Bharat);
        assert_eq!(bh.state_code.as_deref(), Some("BH"));
        assert_eq!(bh.state_name, Some("Bharat series"));
        assert_eq!(bh.rto_code, None);

        let temp = parse("T1026HR4321A");
        assert_eq!(temp.format, PlateFormat::Temporary);
        assert_eq!(temp.state_code.as_deref(), Some("HR"));
        assert_eq!(temp.state_name, Some("Haryana"));
        assert_eq!(temp.rto_code, None);

        let tc = parse("MH2OTC744A");
        assert_eq!(tc.text, "MH20TC744A");
        assert_eq!(tc.format, PlateFormat::TradeCert);
        assert_eq!(tc.rto_code.as_deref(), Some("MH20"));

        let kl = parse("KL39PTEMP7834");
        assert_eq!(kl.format, PlateFormat::TemporaryKl);
        assert_eq!(kl.state_name, Some("Kerala"));
        assert_eq!(kl.rto_code.as_deref(), Some("KL39"));

        let bhtc = parse("25BH9465TC");
        assert_eq!(bhtc.format, PlateFormat::BharatTrade);
        assert_eq!(bhtc.state_code.as_deref(), Some("BH"));

        let legacy = parse("DL3CAB1234");
        assert_eq!(legacy.format, PlateFormat::Legacy);
        assert_eq!(legacy.state_name, Some("Delhi"));
        assert_eq!(legacy.rto_code.as_deref(), Some("DL3"));
        assert_eq!(parse("MH4705851").rto_code, None); // 7-digit run, no district marker

        let unstated = [
            ("26A123456X", PlateFormat::Military),
            ("77CD01", PlateFormat::Diplomatic),
        ];
        for (text, format) in unstated {
            let info = parse(text);
            assert_eq!(info.format, format);
            assert!(info.valid);
            assert_eq!((info.state_code, info.state_name, info.rto_code), (None, None, None));
        }

        let telangana = parse("TS07HM2684");
        assert_eq!(telangana.state_name, Some("Telangana"));
        assert_eq!(parse("LA02A0749").state_name, Some("Ladakh"));
    }

    #[test]
    fn bh_in_a_state_slot_is_valid_but_names_no_state() {
        // The reference accepts "BH" wherever a state code goes (it is in STATES), so these
        // stay valid with their format, but only the Bharat formats really are "BH".
        let cases = [
            ("BH01AB1234", PlateFormat::Standard),
            ("BH20TC744A", PlateFormat::TradeCert),
            ("BH39PTEMP7834", PlateFormat::TemporaryKl),
            ("T1026BH4321A", PlateFormat::Temporary),
            ("BH1234", PlateFormat::Legacy),
            ("BH3CAB1234", PlateFormat::Legacy),
        ];
        for (text, format) in cases {
            let info = parse(text);
            assert_eq!((info.format, info.valid), (format, true), "{text}");
            assert_eq!(info.text, text);
            assert_eq!((info.state_code, info.state_name, info.rto_code), (None, None, None), "{text}");
        }
        // Genuine Bharat series keeps its pseudo-state.
        for text in ["21BH2345AA", "25BH9465TC"] {
            let info = parse(text);
            assert_eq!(info.state_code.as_deref(), Some("BH"), "{text}");
            assert_eq!(info.state_name, Some("Bharat series"), "{text}");
            assert_eq!(info.rto_code, None, "{text}");
        }
        // A real state whose code merely contains B or H is unaffected.
        assert_eq!(parse("BR01AB1234").rto_code.as_deref(), Some("BR01"));
        assert_eq!(parse("HR26BR9044").state_name, Some("Haryana"));
    }

    #[test]
    fn parse_of_garbage_is_unknown() {
        for text in ["", "   ", "TERRANO", "XX05MN1234", "KA05MN123", "🚗"] {
            let info = parse(text);
            assert!(!info.valid, "{text}");
            assert_eq!(info.format, PlateFormat::Unknown);
            assert_eq!((info.state_code, info.state_name, info.rto_code), (None, None, None));
            assert_eq!(info.text, normalise(text));
        }
    }

    #[test]
    fn plate_format_names_match_serde() {
        for format in PlateFormat::ALL {
            let json = format!("\"{}\"", format.as_str());
            assert_eq!(format.to_string(), format.as_str());
            assert_eq!(serde_json::to_string(&format).ok().as_deref(), Some(json.as_str()));
            assert_eq!(serde_json::from_str::<PlateFormat>(&json).ok(), Some(format));
        }
        assert_eq!(PlateFormat::default(), PlateFormat::Unknown);
        assert!(PlateFormat::Legacy.is_valid() && !PlateFormat::Legacy.is_strict());
        assert!(PlateFormat::Standard.is_strict());
        assert!(!PlateFormat::Unknown.is_valid());
    }

    #[test]
    fn huge_and_hostile_inputs_do_not_panic() {
        let long = "KA05MN1234".repeat(10_000);
        assert!(!is_valid(&format!("{long}X")));
        let _ = format_correct(&long);
        let _ = parse(&long);
        let weird = "\u{0}\u{1c}\u{feff}\u{10ffff}ß\u{301}";
        let _ = parse(weird);
        assert_eq!(normalise(weird), "SS");
    }
}
