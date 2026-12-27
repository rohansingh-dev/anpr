//! Indian state / union-territory registration codes.

/// Two-letter registration-mark prefixes accepted by the validator: exactly the 40 codes of
/// the Python reference `STATES` set, sorted alphabetically.
///
/// * the 28 states and 8 union territories in use today
///   (`AN AP AR AS BR CG CH DD DL GA GJ HP HR JH JK KA KL LA LD MH ML MN MP MZ NL OD PB PY
///   RJ SK TG TN TR UK UP WB`),
/// * legacy codes still seen on the road: `OR` (Orissa, now `OD`), `TS` (Telangana
///   2014-2024, now `TG`) and `DN` (Dadra and Nagar Haveli, merged into `DD` in 2020),
/// * `BH`, the Bharat series, which the reference also accepts as a state head.
pub const STATES: &[&str] = &[
    "AN", "AP", "AR", "AS", "BH", "BR", "CG", "CH", "DD", "DL", "DN", "GA", "GJ", "HP", "HR",
    "JH", "JK", "KA", "KL", "LA", "LD", "MH", "ML", "MN", "MP", "MZ", "NL", "OD", "OR", "PB",
    "PY", "RJ", "SK", "TG", "TN", "TR", "TS", "UK", "UP", "WB",
];

/// Index of a two-uppercase-letter code in a 26x26 table.
const fn code_index(first: u8, second: u8) -> Option<usize> {
    if first.is_ascii_uppercase() && second.is_ascii_uppercase() {
        Some((first - b'A') as usize * 26 + (second - b'A') as usize)
    } else {
        None
    }
}

/// O(1) membership table for [`STATES`], built (and checked) at compile time.
static STATE_TABLE: [bool; 26 * 26] = build_state_table();

const fn build_state_table() -> [bool; 26 * 26] {
    let mut table = [false; 26 * 26];
    let mut i = 0;
    while i < STATES.len() {
        let code = STATES[i].as_bytes();
        // Compile-time checks: a malformed entry fails the build, never a run.
        assert!(code.len() == 2, "state codes have exactly two letters");
        match code_index(code[0], code[1]) {
            Some(k) => table[k] = true,
            None => panic!("state codes are uppercase ASCII letters"),
        }
        i += 1;
    }
    table
}

/// `true` when `code` is exactly one of [`STATES`] (two uppercase ASCII letters).
pub(crate) fn is_state(code: &[u8]) -> bool {
    match code {
        [first, second] => code_index(*first, *second)
            .and_then(|k| STATE_TABLE.get(k).copied())
            .unwrap_or(false),
        _ => false,
    }
}

/// Full name of the state / union territory behind a registration code.
///
/// Covers every entry of [`STATES`] (and nothing else), including the legacy aliases:
/// `OR` and `OD` both give "Odisha", `TS` and `TG` both give "Telangana", `DN` gives
/// "Dadra and Nagar Haveli" and `DD` the merged "Dadra and Nagar Haveli and Daman and Diu".
/// `BH` gives "Bharat series". Matching ignores ASCII case and surrounding whitespace.
///
/// ```
/// use anpr_plate::state_name;
/// assert_eq!(state_name("KA"), Some("Karnataka"));
/// assert_eq!(state_name("bh"), Some("Bharat series"));
/// assert_eq!(state_name("LA"), Some("Ladakh"));
/// assert_eq!(state_name("XX"), None);
/// ```
pub fn state_name(code: &str) -> Option<&'static str> {
    let [first, second] = code.trim().as_bytes() else {
        return None;
    };
    let name = match [first.to_ascii_uppercase(), second.to_ascii_uppercase()] {
        [b'A', b'N'] => "Andaman and Nicobar Islands",
        [b'A', b'P'] => "Andhra Pradesh",
        [b'A', b'R'] => "Arunachal Pradesh",
        [b'A', b'S'] => "Assam",
        [b'B', b'H'] => "Bharat series",
        [b'B', b'R'] => "Bihar",
        [b'C', b'G'] => "Chhattisgarh",
        [b'C', b'H'] => "Chandigarh",
        [b'D', b'D'] => "Dadra and Nagar Haveli and Daman and Diu",
        [b'D', b'L'] => "Delhi",
        [b'D', b'N'] => "Dadra and Nagar Haveli",
        [b'G', b'A'] => "Goa",
        [b'G', b'J'] => "Gujarat",
        [b'H', b'P'] => "Himachal Pradesh",
        [b'H', b'R'] => "Haryana",
        [b'J', b'H'] => "Jharkhand",
        [b'J', b'K'] => "Jammu and Kashmir",
        [b'K', b'A'] => "Karnataka",
        [b'K', b'L'] => "Kerala",
        [b'L', b'A'] => "Ladakh",
        [b'L', b'D'] => "Lakshadweep",
        [b'M', b'H'] => "Maharashtra",
        [b'M', b'L'] => "Meghalaya",
        [b'M', b'N'] => "Manipur",
        [b'M', b'P'] => "Madhya Pradesh",
        [b'M', b'Z'] => "Mizoram",
        [b'N', b'L'] => "Nagaland",
        [b'O', b'D'] | [b'O', b'R'] => "Odisha",
        [b'P', b'B'] => "Punjab",
        [b'P', b'Y'] => "Puducherry",
        [b'R', b'J'] => "Rajasthan",
        [b'S', b'K'] => "Sikkim",
        [b'T', b'G'] | [b'T', b'S'] => "Telangana",
        [b'T', b'N'] => "Tamil Nadu",
        [b'T', b'R'] => "Tripura",
        [b'U', b'K'] => "Uttarakhand",
        [b'U', b'P'] => "Uttar Pradesh",
        [b'W', b'B'] => "West Bengal",
        _ => return None,
    };
    Some(name)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn states_match_the_python_reference_set() {
        assert_eq!(STATES.len(), 40);
        let mut sorted = STATES.to_vec();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted, STATES, "STATES must be sorted and unique");
        for code in [
            "AP", "AR", "AS", "BR", "CG", "CH", "DD", "DL", "DN", "GA", "GJ", "HP", "HR", "JH",
            "JK", "KA", "KL", "LA", "LD", "MH", "ML", "MN", "MP", "MZ", "NL", "OD", "OR", "PB",
            "PY", "RJ", "SK", "TG", "TN", "TR", "TS", "UK", "UP", "WB", "AN", "BH",
        ] {
            assert!(STATES.contains(&code), "{code} missing");
        }
    }

    #[test]
    fn membership_table_agrees_with_the_list() {
        for a in b'A'..=b'Z' {
            for b in b'A'..=b'Z' {
                let code = [a, b];
                let listed = STATES.iter().any(|s| s.as_bytes() == code);
                assert_eq!(is_state(&code), listed, "{}", String::from_utf8_lossy(&code));
            }
        }
        for bad in [&b""[..], b"K", b"KAR", b"ka", b"K1", b"\xff\xff"] {
            assert!(!is_state(bad));
        }
    }

    #[test]
    fn every_state_code_has_a_name_and_nothing_else_does() {
        for code in STATES {
            assert!(state_name(code).is_some(), "{code} has no name");
        }
        for a in b'A'..=b'Z' {
            for b in b'A'..=b'Z' {
                let code = String::from_utf8_lossy(&[a, b]).into_owned();
                assert_eq!(state_name(&code).is_some(), STATES.contains(&code.as_str()), "{code}");
            }
        }
    }

    #[test]
    fn names_cover_new_and_legacy_codes() {
        assert_eq!(state_name("LA"), Some("Ladakh"));
        assert_eq!(state_name("DN"), Some("Dadra and Nagar Haveli"));
        assert_eq!(state_name("DD"), Some("Dadra and Nagar Haveli and Daman and Diu"));
        assert_eq!(state_name("TS"), Some("Telangana"));
        assert_eq!(state_name("TG"), Some("Telangana"));
        assert_eq!(state_name("OD"), Some("Odisha"));
        assert_eq!(state_name("OR"), Some("Odisha"));
        assert_eq!(state_name("BH"), Some("Bharat series"));
        assert_eq!(state_name("UK"), Some("Uttarakhand"));
        assert_eq!(state_name("AN"), Some("Andaman and Nicobar Islands"));
    }

    #[test]
    fn lookup_is_case_and_whitespace_tolerant_but_strict_on_length() {
        assert_eq!(state_name("ka"), Some("Karnataka"));
        assert_eq!(state_name(" Mh\t"), Some("Maharashtra"));
        assert_eq!(state_name(""), None);
        assert_eq!(state_name("K"), None);
        assert_eq!(state_name("KAR"), None);
        assert_eq!(state_name("UA"), None);
        assert_eq!(state_name("K\u{0}"), None);
        assert_eq!(state_name("Кa"), None); // Cyrillic K
    }
}
