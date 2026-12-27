//! Credential masking for camera URLs and for free text that may embed them
//! (ffmpeg/ffprobe stderr, error messages, log lines, logged command lines).
//!
//! A camera URL carries two kinds of secrets:
//! * the password of the user-info: `rtsp://user:password@host/...`;
//! * values of secret-looking `key=value` parameters anywhere after the host: the query string,
//!   path segments (XMEye/Sofia-style DVRs and NVRs put the credentials in the path:
//!   `/user=admin&password=x&channel=1&stream=0.sdp` or
//!   `/user=admin_password=x_channel=1_stream=0.sdp`), `;` parameters and the fragment.
//!
//! Installers paste passwords with unencoded reserved characters (`Admin@123`, `Pa#ss`, `a/b`),
//! so the parser is deliberately more forgiving than RFC 3986, and every ambiguity is resolved
//! towards masking more: a partly over-masked display is acceptable, a leaked password is not.
//! [`secret_ranges`] is the single source of truth; [`mask_url`], [`Scrubber`] and
//! [`mask_args`] are built on it.

use std::ops::Range;

/// Replacement text for every masked secret.
const MASK: &str = "***";
/// Lower-case fragments of parameter names whose values are secrets (`password`, `passwd`,
/// `loginpas`, `pwd`, `psw`, `access_token`, `api_key`, `auth`, `sig`/`signature`,
/// `credential`, `session`, ...). Over-masking an innocent parameter only affects display.
const SECRET_KEY_PARTS: &[&str] = &[
    "pas", "pwd", "psw", "pword", "token", "secret", "key", "auth", "sig", "cred", "session", "jwt", "hash",
];
/// Parameter names, or `_` / `-` / `.` separated words of a name, that hold secrets although
/// they are too short to match as fragments: `p=`, `pw=`, `pin=`.
const SECRET_KEY_WORDS: &[&str] = &["p", "pw", "pin"];
/// ffmpeg options whose value is secret in a logged command line (in addition to options with
/// secret-looking names such as `-passphrase` or `-decryption_key`).
const SECRET_OPTIONS: &[&str] = &["headers", "cookies", "srtp_in_params", "srtp_out_params"];
/// XMEye `user=admin_password=x_channel=1_stream=0.sdp` paths separate parameters with `_`, which
/// may also occur inside a password; a secret value ends right before one of these markers.
const UNDERSCORE_PARAM_ENDS: &[&str] = &["_channel=", "_stream="];
/// Literal secrets shorter than this are not replaced in free text (too likely to collide
/// with ordinary words or numbers); URL-embedded credentials are always masked.
const MIN_LITERAL_SECRET: usize = 4;

/// Returns `url` with its credentials replaced by `***`.
///
/// * `rtsp://user:pass@host/x` → `rtsp://user:***@host/x` (the user name is kept);
/// * passwords containing unencoded `@`, `:`, `#`, `?` or `/` are masked whole;
/// * values of secret-looking parameters (`password=`, `pwd=`, `pass=`, `p=`, `token=`,
///   `key=`, `auth=`, `sig=` ...) become `***` wherever they appear after the host: query,
///   path (XMEye/Sofia DVRs: `/user=admin&password=x&channel=1...`), `;` parameters, fragment.
///   A secret value runs to the next `&`, so unencoded `/ ? # ;` inside it are masked too;
/// * strings that are not URLs (file paths, webcam indices) are returned unchanged.
///
/// Never log, store in status or return to API clients an unmasked camera URL.
///
/// ```
/// use anpr_camera::mask_url;
///
/// assert_eq!(mask_url("rtsp://admin:s3cret@10.0.0.5:554/ch1"), "rtsp://admin:***@10.0.0.5:554/ch1");
/// assert_eq!(mask_url("rtsp://admin:Pa#ss@10.0.0.5/ch1"), "rtsp://admin:***@10.0.0.5/ch1");
/// assert_eq!(
///     mask_url("http://cam/video.cgi?user=admin&pwd=1234"),
///     "http://cam/video.cgi?user=admin&pwd=***"
/// );
/// assert_eq!(
///     mask_url("rtsp://10.0.0.9:554/user=admin&password=x1&channel=1&stream=0.sdp?real_stream"),
///     "rtsp://10.0.0.9:554/user=admin&password=***&channel=1&stream=0.sdp?real_stream"
/// );
/// ```
pub fn mask_url(url: &str) -> String {
    let ranges = secret_ranges(url);
    let mut out = String::with_capacity(url.len());
    let mut copied = 0;
    for range in ranges {
        out.push_str(&url[copied..range.start]);
        out.push_str(MASK);
        copied = range.end;
    }
    out.push_str(&url[copied..]);
    out
}

/// `true` for bytes allowed in a URL scheme (RFC 3986: ALPHA / DIGIT / "+" / "-" / ".").
pub(crate) fn is_scheme_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'+' | b'-' | b'.')
}

/// Byte index where the part after `scheme://` starts, or `None` when `url` is not a URL.
fn after_scheme(url: &str) -> Option<usize> {
    let sep = url.find("://")?;
    let scheme = &url[..sep];
    (!scheme.is_empty() && scheme.bytes().all(is_scheme_byte)).then_some(sep + 3)
}

/// Byte ranges of `url` holding secrets, sorted and non-overlapping: the user-info password
/// (possibly empty, still masked) and the values of secret-looking parameters. Empty for
/// strings that are not URLs.
fn secret_ranges(url: &str) -> Vec<Range<usize>> {
    let mut ranges = Vec::new();
    let Some(start) = after_scheme(url) else {
        return ranges;
    };
    let rest = &url[start..];
    let mut params_from = start;
    if let Some(at) = userinfo_end(rest) {
        if let Some(colon) = rest[..at].find(':') {
            ranges.push(start + colon + 1..start + at);
        }
        params_from = start + at + 1;
    }
    param_secret_ranges(url, params_from, &mut ranges);
    ranges
}

/// Index in `rest` (the text after `scheme://`) of the `@` that ends the user-info, if any.
///
/// ffmpeg (`av_url_split`) ends the authority at the first `/`, `?` or `#` and the user-info at
/// the last `@` before that. Passwords, however, contain `#`, `?` and `/` in practice, so:
/// 1. when the text before the first `/ ? #` is a convincing `host[:port]` (IP address, dotted
///    name, `localhost`), there are no credentials;
/// 2. otherwise the last `@` before the first `/` ends the user-info (covers `@ : # ?` in
///    passwords); if the host behind it is not convincing, a later `@` followed by a convincing
///    host wins (a password containing `/` and `@`);
/// 3. with no `@` before the first `/`, a password containing `/` is still possible: if the
///    text before it cannot be `host:port` (`admin:pa/ss@host`), the last `@` ends the
///    user-info; if it can (`nvr:554/...`), only a later `@` followed by a convincing host does.
fn userinfo_end(rest: &str) -> Option<usize> {
    let ffmpeg_end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    let ffmpeg_authority = &rest[..ffmpeg_end];
    if !ffmpeg_authority.contains('@') && is_host_port(ffmpeg_authority, true) {
        return None;
    }
    let slash = rest.find('/').unwrap_or(rest.len());
    let authority = &rest[..slash];
    if let Some(at) = authority.rfind('@') {
        if is_host_port(&authority[at + 1..], true) {
            return Some(at);
        }
        return Some(last_at_before_strong_host(rest, slash).unwrap_or(at));
    }
    if !authority.contains(':') {
        return None; // no password possible
    }
    if is_host_port(authority, false) {
        return last_at_before_strong_host(rest, slash);
    }
    rest[slash..].rfind('@').map(|i| slash + i)
}

/// The last `@` in `rest[from..]` that is followed by a convincing `host[:port]` and then the
/// end, `/`, `?` or `#`.
fn last_at_before_strong_host(rest: &str, from: usize) -> Option<usize> {
    rest[from..]
        .match_indices('@')
        .map(|(i, _)| from + i)
        .filter(|&at| {
            let host = &rest[at + 1..];
            let end = host.find(['/', '?', '#']).unwrap_or(host.len());
            is_host_port(&host[..end], true)
        })
        .last()
}

/// `host[:port]`, `[ipv6][:port]`. With `strong`, the host must be unmistakably one (IPv4,
/// IPv6, `localhost` or a dotted name ending in an alphabetic label such as `cam.example.com`),
/// not a bare word like `nvr` or `main` that could just as well be part of a password or path.
fn is_host_port(s: &str, strong: bool) -> bool {
    if let Some(v6) = s.strip_prefix('[') {
        let Some((addr, after)) = v6.split_once(']') else {
            return false;
        };
        let addr_ok = addr.contains(':')
            && addr.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b':' | b'.' | b'%' | b'-' | b'_'));
        return addr_ok && (after.is_empty() || after.strip_prefix(':').is_some_and(is_port_or_empty));
    }
    let (host, port) = match s.rsplit_once(':') {
        Some((host, port)) => (host, Some(port)),
        None => (s, None),
    };
    port.is_none_or(is_port_or_empty) && if strong { is_strong_host(host) } else { is_host_name(host) }
}

fn is_port_or_empty(s: &str) -> bool {
    s.len() <= 5 && s.bytes().all(|b| b.is_ascii_digit())
}

fn is_host_name(host: &str) -> bool {
    !host.is_empty() && host.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'.' | b'_'))
}

fn is_strong_host(host: &str) -> bool {
    if !is_host_name(host) {
        return false;
    }
    if host.eq_ignore_ascii_case("localhost") {
        return true;
    }
    let labels: Vec<&str> = host.split('.').collect();
    if labels.len() < 2 || labels.iter().any(|l| l.is_empty()) {
        return false;
    }
    let ipv4 = labels.len() == 4 && labels.iter().all(|l| l.len() <= 3 && l.bytes().all(|b| b.is_ascii_digit()));
    ipv4 || labels.last().is_some_and(|tld| tld.len() >= 2 && tld.bytes().all(|b| b.is_ascii_alphabetic()))
}

/// Bytes that can form a parameter name (`password`, `api_key`, `X-Amz-Signature`,
/// `auth[token]`, `pass%77ord`).
fn is_key_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.' | b'%' | b'[' | b']')
}

/// Appends to `out` the value ranges of secret-looking `key=value` parameters in `s[from..]`.
///
/// Every `=` is examined; its key is the run of name bytes before it (so `user=admin_password=x`
/// yields the keys `user` and `admin_password`). A secret value runs to the next `&` or to an
/// XMEye `_channel=` / `_stream=` marker; empty values are left alone.
fn param_secret_ranges(s: &str, from: usize, out: &mut Vec<Range<usize>>) {
    let bytes = s.as_bytes();
    let mut pos = from;
    while let Some(rel) = s[pos..].find('=') {
        let eq = pos + rel;
        let mut key_start = eq;
        while key_start > pos && is_key_byte(bytes[key_start - 1]) {
            key_start -= 1;
        }
        let value_start = eq + 1;
        if key_start < eq && is_secret_key(&s[key_start..eq]) {
            let value_end = secret_value_end(s, value_start);
            if value_end > value_start {
                out.push(value_start..value_end);
                pos = value_end;
                continue;
            }
        }
        pos = value_start;
    }
}

/// End of a secret value starting at `start`: the next `&`, an XMEye `_channel=` / `_stream=`
/// marker, or the end of `s`.
fn secret_value_end(s: &str, start: usize) -> usize {
    let tail = &s[start..];
    let mut end = tail.find('&').unwrap_or(tail.len());
    // ASCII lower-casing keeps byte offsets, so indices into `lower` are indices into `tail`.
    let lower = tail[..end].to_ascii_lowercase();
    for marker in UNDERSCORE_PARAM_ENDS {
        if let Some(i) = lower.find(marker) {
            end = end.min(i);
        }
    }
    start + end
}

/// `true` when a parameter (or ffmpeg option) name looks like it holds a secret.
fn is_secret_key(key: &str) -> bool {
    let key = percent_decode(key).to_ascii_lowercase();
    SECRET_KEY_PARTS.iter().any(|part| key.contains(part))
        || key
            .split(|c: char| !c.is_ascii_alphanumeric())
            .any(|word| SECRET_KEY_WORDS.contains(&word))
}

/// Decodes `%XX` escapes; invalid escapes are kept literally, invalid UTF-8 is replaced.
pub(crate) fn percent_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let (Some(hi), Some(lo)) = (hex_value(bytes[i + 1]), hex_value(bytes[i + 2])) {
                out.push(hi << 4 | lo);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn hex_value(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

/// Masks every URL embedded in `text`, then replaces literal `secrets` (raw and decoded
/// passwords / secret parameter values of the camera URL) with `***`.
pub(crate) fn mask_text(text: &str, secrets: &[String]) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(pos) = rest.find("://") {
        let bytes = rest.as_bytes();
        let mut start = pos;
        while start > 0 && is_scheme_byte(bytes[start - 1]) {
            start -= 1;
        }
        if start == pos {
            out.push_str(&rest[..pos + 3]);
            rest = &rest[pos + 3..];
            continue;
        }
        let end = rest[pos + 3..]
            .find(|c: char| c.is_whitespace() || matches!(c, '"' | '\'' | '<' | '>' | '`'))
            .map_or(rest.len(), |e| pos + 3 + e);
        out.push_str(&rest[..start]);
        out.push_str(&mask_url(&rest[start..end]));
        rest = &rest[end..];
    }
    out.push_str(rest);
    for secret in secrets {
        if secret.len() >= MIN_LITERAL_SECRET && out.contains(secret.as_str()) {
            out = out.replace(secret.as_str(), MASK);
        }
    }
    out
}

/// Literal secrets carried by `url` (the password and the secret parameter values, raw and
/// percent-decoded), longest first. Only secrets long enough to replace safely are kept.
pub(crate) fn url_secrets(url: &str) -> Vec<String> {
    let mut found = Vec::new();
    for range in secret_ranges(url) {
        let raw = &url[range];
        found.push(raw.to_owned());
        found.push(percent_decode(raw));
    }
    found.retain(|s| s.len() >= MIN_LITERAL_SECRET);
    // Longest first so a secret that contains another one is replaced whole.
    found.sort_by_key(|s| std::cmp::Reverse(s.len()));
    found.dedup();
    found
}

/// Advice for a URL that ffmpeg cannot parse because the password holds an unencoded `#`, `?`
/// or `/` (ffmpeg ends the host part at the first of them and then fails with errors such as
/// "Port missing in uri"). `None` when the URL has no such problem.
pub(crate) fn password_encoding_hint(url: &str) -> Option<String> {
    let start = after_scheme(url)?;
    let rest = &url[start..];
    let at = userinfo_end(rest)?;
    let (_, password) = rest[..at].split_once(':')?;
    let ffmpeg_end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    if is_host_port(&rest[..ffmpeg_end], false) {
        return None; // ffmpeg sees a plausible host: do not second-guess the URL
    }
    let bad: Vec<String> = [('#', "%23"), ('?', "%3F"), ('/', "%2F")]
        .iter()
        .filter(|(c, _)| password.contains(*c))
        .map(|(c, code)| format!("'{c}' as {code}"))
        .collect();
    (!bad.is_empty()).then(|| {
        format!(
            "the camera password contains characters ffmpeg cannot parse unencoded; write {} in the url",
            bad.join(", ")
        )
    })
}

/// Removes the credentials of one camera URL from arbitrary text.
#[derive(Debug, Clone, Default)]
pub(crate) struct Scrubber {
    secrets: Vec<String>,
}

impl Scrubber {
    /// Scrubber for text that may contain `url` (or fragments of its credentials).
    pub(crate) fn for_url(url: &str) -> Self {
        Self { secrets: url_secrets(url) }
    }

    /// Returns `text` with every embedded URL masked and every known secret replaced.
    pub(crate) fn scrub(&self, text: &str) -> String {
        mask_text(text, &self.secrets)
    }
}

/// Renders an ffmpeg argument list for logs and `Debug` output: URLs and known secrets are
/// scrubbed, and the value following a secret-looking option (`-headers`, `-cookies`,
/// `-passphrase`, `-decryption_key`, ...) is replaced by `***`.
pub(crate) fn mask_args(args: &[String], scrubber: &Scrubber) -> Vec<String> {
    let mut out = Vec::with_capacity(args.len());
    let mut hide_next = false;
    for arg in args {
        if std::mem::take(&mut hide_next) {
            out.push(MASK.to_owned());
            continue;
        }
        if let Some(name) = arg.strip_prefix('-') {
            let name = name.trim_start_matches('-');
            hide_next = !name.is_empty()
                && !name.bytes().all(|b| b.is_ascii_digit())
                && (SECRET_OPTIONS.contains(&name) || is_secret_key(name));
        }
        out.push(scrubber.scrub(arg));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Asserts that `masked` contains none of `secrets`.
    fn assert_hidden(masked: &str, secrets: &[&str]) {
        for secret in secrets {
            assert!(!masked.contains(secret), "'{secret}' leaked in {masked}");
        }
    }

    #[test]
    fn masks_password_keeps_user_host_path() {
        assert_eq!(
            mask_url("rtsp://admin:12345@192.168.1.20:554/Streaming/Channels/101"),
            "rtsp://admin:***@192.168.1.20:554/Streaming/Channels/101"
        );
        assert_eq!(mask_url("rtsps://u:p@h/x"), "rtsps://u:***@h/x");
        assert_eq!(mask_url("rtsp://user:@host/x"), "rtsp://user:***@host/x");
        assert_eq!(
            mask_url("rtsp://admin:pw@cam.example.com:8554/live?channel=1&subtype=0"),
            "rtsp://admin:***@cam.example.com:8554/live?channel=1&subtype=0"
        );
        assert_eq!(mask_url("rtsp://u:pw@[fe80::1]:554/x"), "rtsp://u:***@[fe80::1]:554/x");
    }

    #[test]
    fn user_without_password_and_plain_urls_unchanged() {
        for url in [
            "rtsp://user@host/x",
            "rtsp://host:554/x",
            "http://cam.local/mjpg/video.mjpg",
            "rtsp://[fe80::1]:554/x",
            "udp://@239.0.0.1:1234",
            "srt://10.0.0.3:9000?mode=caller&latency=200",
            "rtsp://10.0.0.5:554/cam/realmonitor?channel=1&subtype=0",
            "http://x-lh.akamaihd.net/i/channel_1@123456/master.m3u8",
        ] {
            assert_eq!(mask_url(url), url);
        }
    }

    #[test]
    fn non_urls_unchanged() {
        assert_eq!(mask_url("0"), "0");
        assert_eq!(mask_url(r"C:\clips\gate.mp4"), r"C:\clips\gate.mp4");
        assert_eq!(mask_url("/home/pi/clip.mp4"), "/home/pi/clip.mp4");
        assert_eq!(mask_url(""), "");
        assert_eq!(mask_url("://nothing"), "://nothing");
    }

    #[test]
    fn unencoded_at_and_slash_in_password_are_masked() {
        assert_eq!(mask_url("rtsp://admin:p@ss@10.0.0.1/live"), "rtsp://admin:***@10.0.0.1/live");
        assert_eq!(mask_url("rtsp://admin:Admin@123@10.0.0.1/live"), "rtsp://admin:***@10.0.0.1/live");
        assert_eq!(mask_url("rtsp://admin:a/b@10.0.0.1/live"), "rtsp://admin:***@10.0.0.1/live");
        assert_eq!(mask_url("rtsp://admin:a/b@nvr/live"), "rtsp://admin:***@nvr/live");
        assert_eq!(mask_url("rtsp://admin:12/34@10.0.0.1/live"), "rtsp://admin:***@10.0.0.1/live");
        assert_eq!(mask_url("rtsp://admin:p@ss/w0rd@10.0.0.1/live"), "rtsp://admin:***@10.0.0.1/live");
        assert!(!mask_url("rtsp://admin:p@ss:w0rd@10.0.0.1/live").contains("w0rd"));
    }

    #[test]
    fn hash_and_question_mark_in_password_are_masked() {
        assert_eq!(
            mask_url("rtsp://admin:Pa#ss1234@192.168.1.20:554/Streaming/Channels/101"),
            "rtsp://admin:***@192.168.1.20:554/Streaming/Channels/101"
        );
        assert_eq!(
            mask_url("rtsp://admin:Pa?ss1234@192.168.1.20:554/Streaming/Channels/101"),
            "rtsp://admin:***@192.168.1.20:554/Streaming/Channels/101"
        );
        assert_eq!(mask_url("rtsp://admin:Pa#ss1234@127.0.0.1:56178/stream"), "rtsp://admin:***@127.0.0.1:56178/stream");
        assert_eq!(mask_url("rtsp://admin:a#b?c/d@e@10.0.0.1/x"), "rtsp://admin:***@10.0.0.1/x");
        assert_eq!(mask_url("http://admin:x#y@cam/"), "http://admin:***@cam/");
        assert_eq!(mask_url("rtsp://admin:#?@10.0.0.1"), "rtsp://admin:***@10.0.0.1");
    }

    #[test]
    fn at_sign_in_path_or_query_is_not_a_password() {
        assert_eq!(mask_url("rtsp://host:554/live@main"), "rtsp://host:554/live@main");
        assert_eq!(mask_url("rtsp://10.0.0.1:554/live@main"), "rtsp://10.0.0.1:554/live@main");
        assert_eq!(mask_url("rtsp://cam.example.com/a@b.example.com/x"), "rtsp://cam.example.com/a@b.example.com/x");
        assert_eq!(mask_url("http://10.0.0.7:8080?email=a@b.com"), "http://10.0.0.7:8080?email=a@b.com");
        assert_eq!(mask_url("http://10.0.0.7/x?email=a@b.com&p=1"), "http://10.0.0.7/x?email=a@b.com&p=***");
    }

    #[test]
    fn xmeye_and_dahua_path_credentials_are_masked() {
        assert_eq!(
            mask_url("rtsp://192.168.1.10:554/user=admin&password=Secret123&channel=1&stream=0.sdp?real_stream"),
            "rtsp://192.168.1.10:554/user=admin&password=***&channel=1&stream=0.sdp?real_stream"
        );
        assert_eq!(
            mask_url("rtsp://192.168.1.10:554/user=admin_password=tlJwpbo6_channel=1_stream=0.sdp?real_stream"),
            "rtsp://192.168.1.10:554/user=admin_password=***_channel=1_stream=0.sdp?real_stream"
        );
        // a password that contains '_' or reserved characters is still masked whole
        let underscored = mask_url("rtsp://10.0.0.2/user=admin_password=my_pw_x_channel=2_stream=1.sdp");
        assert_eq!(underscored, "rtsp://10.0.0.2/user=admin_password=***_channel=2_stream=1.sdp");
        let reserved = mask_url("rtsp://10.0.0.2/user=admin&password=a/b?c#d;e&channel=1");
        assert_eq!(reserved, "rtsp://10.0.0.2/user=admin&password=***&channel=1");
        // the password is the last parameter of the path
        assert_eq!(
            mask_url("rtsp://10.0.0.2:554/user=admin_password=abc123"),
            "rtsp://10.0.0.2:554/user=admin_password=***"
        );
        // empty passwords stay visible (nothing to hide)
        assert_eq!(
            mask_url("rtsp://10.0.0.2/user=admin&password=&channel=1&stream=0.sdp"),
            "rtsp://10.0.0.2/user=admin&password=&channel=1&stream=0.sdp"
        );
        // ';' path parameters
        assert_eq!(mask_url("rtsp://cam/stream;user=a;password=xyz"), "rtsp://cam/stream;user=a;password=***");
    }

    #[test]
    fn secret_query_parameters_are_masked() {
        assert_eq!(
            mask_url("http://cam/videostream.cgi?loginuse=admin&loginpas=hunter2"),
            "http://cam/videostream.cgi?loginuse=admin&loginpas=***"
        );
        assert_eq!(mask_url("https://h/s.m3u8?token=abc&x=1#frag"), "https://h/s.m3u8?token=***&x=1#frag");
        assert_eq!(mask_url("http://h/v?Password=x&api_key=y"), "http://h/v?Password=***&api_key=***");
        assert_eq!(mask_url("http://h/v?pw=x&user=bob"), "http://h/v?pw=***&user=bob");
        assert_eq!(mask_url("http://10.0.0.7:8080/video?u=admin&p=Secret123"), "http://10.0.0.7:8080/video?u=admin&p=***");
        assert_eq!(mask_url("http://h/cgi?usr=admin&pass=x1&pwd=x2&psw=x3"), "http://h/cgi?usr=admin&pass=***&pwd=***&psw=***");
        assert_eq!(mask_url("http://h/v?user_pw=x&pin=1234"), "http://h/v?user_pw=***&pin=***");
        assert_eq!(mask_url("srt://10.0.0.3:9000?passphrase=longsecret&mode=caller"), "srt://10.0.0.3:9000?passphrase=***&mode=caller");
        assert_eq!(mask_url("https://h/a#access_token=abc"), "https://h/a#access_token=***");
        // percent-encoded key names and values with reserved characters
        assert_eq!(mask_url("http://h/v?pass%77ord=x&a=1"), "http://h/v?pass%77ord=***&a=1");
        assert_eq!(mask_url("http://h/v?token=ab/cd+ef==&a=1"), "http://h/v?token=***&a=1");
        // empty values and flags stay as they are
        assert_eq!(mask_url("http://h/v?token=&flag"), "http://h/v?token=&flag");
        // innocent parameters are untouched
        assert_eq!(mask_url("http://h/v?channel=1&subtype=0&resolution=640x480"), "http://h/v?channel=1&subtype=0&resolution=640x480");
    }

    #[test]
    fn user_info_and_parameters_are_masked_together() {
        let masked = mask_url("rtsp://admin:Pa#ss@10.0.0.1/x?token=tok123&ch=1");
        assert_eq!(masked, "rtsp://admin:***@10.0.0.1/x?token=***&ch=1");
    }

    #[test]
    fn percent_decoding() {
        assert_eq!(percent_decode("a%20b"), "a b");
        assert_eq!(percent_decode("p%40ss%2Fw"), "p@ss/w");
        assert_eq!(percent_decode("100%"), "100%");
        assert_eq!(percent_decode("%zz%4"), "%zz%4");
        assert_eq!(percent_decode("%E2%9C%93"), "\u{2713}");
        assert_eq!(percent_decode(""), "");
    }

    #[test]
    fn host_classification() {
        assert!(is_host_port("192.168.1.20:554", true));
        assert!(is_host_port("cam.example.com", true));
        assert!(is_host_port("localhost:8554", true));
        assert!(is_host_port("[fe80::1%25eth0]:554", true));
        assert!(!is_host_port("nvr", true), "bare words are not convincing");
        assert!(is_host_port("nvr:554", false));
        assert!(!is_host_port("admin:pa", false), "non-numeric port");
        assert!(!is_host_port("clip.mp4", true), "file names are not hosts");
        assert!(!is_host_port("1.2.3", true));
        assert!(!is_host_port("", false));
        assert!(!is_host_port("a b.com", true));
    }

    #[test]
    fn mask_text_masks_embedded_urls() {
        let line = "[in#0 @ 0000] Error opening input file rtsp://admin:Secret99@10.0.0.9:554/ch1.";
        let masked = mask_text(line, &[]);
        assert!(!masked.contains("Secret99"), "{masked}");
        assert!(masked.contains("rtsp://admin:***@10.0.0.9:554/ch1."), "{masked}");
        let quoted = mask_text("open 'rtsp://u:pw12@h/x' failed; retry http://a:b@c/", &[]);
        assert_eq!(quoted, "open 'rtsp://u:***@h/x' failed; retry http://a:***@c/");
        assert_eq!(mask_text("no urls here :// at all", &[]), "no urls here :// at all");
        let xmeye = "Error opening input file rtsp://127.0.0.1:54821/user=admin&password=Secret123&channel=1&stream=0.sdp?real_stream.";
        assert_hidden(&mask_text(xmeye, &[]), &["Secret123"]);
        let hash = "Error opening input file rtsp://admin:Pa#ss1234@127.0.0.1:56178/stream.";
        assert_hidden(&mask_text(hash, &[]), &["Pa#ss1234", "ss1234"]);
    }

    #[test]
    fn scrubber_replaces_literal_and_decoded_secrets() {
        let url = "rtsp://admin:p%40ssw0rd@10.0.0.1/live?token=tok-123456";
        let scrubber = Scrubber::for_url(url);
        let text = "auth failed for p@ssw0rd / p%40ssw0rd with tok-123456";
        let out = scrubber.scrub(text);
        assert_hidden(&out, &["ssw0rd", "tok-123456"]);
        // short secrets are only masked inside URLs, never globally
        let short = Scrubber::for_url("rtsp://a:1@h/x");
        assert_eq!(short.scrub("frame 1 of 10"), "frame 1 of 10");
        // path credentials and passwords with reserved characters reach the scrubber too
        let xmeye = Scrubber::for_url("rtsp://10.0.0.2/user=admin&password=Secret123&channel=1");
        assert_eq!(xmeye.scrub("bad password Secret123"), "bad password ***");
        let hash = Scrubber::for_url("rtsp://admin:Pa#ss1234@10.0.0.1/x");
        assert_eq!(hash.scrub("user admin / Pa#ss1234"), "user admin / ***");
    }

    #[test]
    fn url_secrets_extracts_password_and_parameter_values() {
        let s = url_secrets("http://u:longpass@h/v?pwd=another1&user=x");
        assert!(s.contains(&"longpass".to_owned()));
        assert!(s.contains(&"another1".to_owned()));
        assert!(!s.iter().any(|v| v == "x"));
        assert!(url_secrets("/local/file.mp4").is_empty());
        let path = url_secrets("rtsp://192.168.1.10:554/user=admin_password=tlJwpbo6_channel=1_stream=0.sdp");
        assert_eq!(path, ["tlJwpbo6"]);
        let reserved = url_secrets("rtsp://admin:Pa#ss%2F12@10.0.0.1/x");
        assert!(reserved.contains(&"Pa#ss%2F12".to_owned()) && reserved.contains(&"Pa#ss/12".to_owned()));
        let short = url_secrets("http://10.0.0.7:8080/video?u=admin&p=Secret123");
        assert_eq!(short, ["Secret123"]);
    }

    #[test]
    fn encoding_hint_only_for_urls_ffmpeg_cannot_parse() {
        let hint = password_encoding_hint("rtsp://admin:Pa#ss?1@10.0.0.1:554/x").unwrap_or_default();
        assert!(hint.contains("'#' as %23") && hint.contains("'?' as %3F"), "{hint}");
        assert!(!hint.contains("Pa#ss"), "the hint must not repeat the password: {hint}");
        assert!(password_encoding_hint("rtsp://admin:a/b@10.0.0.1/x").is_some_and(|h| h.contains("%2F")));
        for fine in [
            "rtsp://admin:Admin@123@10.0.0.1/x",
            "rtsp://admin:Pa%23ss@10.0.0.1/x",
            "rtsp://10.0.0.1/user=admin&password=a#b",
            "http://10.0.0.7:8080?email=a@b.com",
            "rtsp://cam/x",
            "clip.mp4",
        ] {
            assert_eq!(password_encoding_hint(fine), None, "{fine}");
        }
    }

    #[test]
    fn command_lines_hide_option_values_and_urls() {
        let args: Vec<String> = [
            "-headers",
            "Authorization: Basic YWRtaW46cHc=",
            "-passphrase",
            "srt-secret",
            "-stream_loop",
            "-1",
            "-i",
            "rtsp://admin:pw1234@10.0.0.1/x",
            "-pix_fmt",
            "rgb24",
        ]
        .iter()
        .map(|s| (*s).to_owned())
        .collect();
        let shown = mask_args(&args, &Scrubber::for_url("rtsp://admin:pw1234@10.0.0.1/x")).join(" ");
        assert_hidden(&shown, &["YWRtaW46cHc=", "srt-secret", "pw1234"]);
        assert!(shown.contains("-stream_loop -1"), "{shown}");
        assert!(shown.contains("-pix_fmt rgb24"), "{shown}");
        assert!(shown.contains("rtsp://admin:***@10.0.0.1/x"), "{shown}");
    }
}
