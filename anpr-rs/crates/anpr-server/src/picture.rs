//! Pictures sent to the API: as JSON (base64 or an address), as a form, or as the bare file.

use std::time::Duration;

use anpr_core::{DetectMode, RgbImage, imageops};
use anpr_store::{Reach, address_allowed};
use axum::body::Bytes;
use axum::extract::{FromRequest, Multipart, Request};
use axum::http::{StatusCode, header};
use base64::Engine;
use base64::engine::{DecodePaddingMode, GeneralPurpose, GeneralPurposeConfig};
use serde::Deserialize;

use crate::access::Caller;
use crate::http::{ApiError, ApiResult, parse_bool, parse_json, read_bytes, too_large_or};
use crate::state::AppState;

/// Most pixels a picture may have (8K video is 33 million): a tiny file can unpack to
/// hundreds of megabytes.
const MAX_PIXELS: u64 = 40_000_000;
/// Nothing can be seen in a picture narrower than this.
const MIN_SIDE: u32 = 16;
const MAX_IMAGE_URL_BYTES: usize = 40 * 1024 * 1024;
/// A picture that has not arrived completely after this time is given up.
const UPLOAD_TIME: Duration = Duration::from_secs(60);

/// What can be said about a picture, in JSON, as form fields or in the query string.
#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub struct Options {
    pub image_base64: Option<String>,
    pub image_url: Option<String>,
    pub camera_id: Option<String>,
    /// When the picture was taken, Unix time in milliseconds (`/v1/live`).
    pub ts_ms: Option<i64>,
    pub ocr: Option<bool>,
    pub plate_conf: Option<f32>,
    pub vehicle_conf: Option<f32>,
    pub roi: Option<[f32; 4]>,
    pub save: Option<bool>,
    pub annotate: Option<bool>,
    /// `false`: leave out the long `scene` object.
    pub detail: Option<bool>,
    /// `vehicle_first` | `full_frame`; default: the server's `[detect] mode`.
    pub detect_mode: Option<DetectMode>,
}

impl Options {
    /// Sets one option given as text; unknown names are ignored.
    fn set(&mut self, name: &str, v: &str) -> ApiResult<()> {
        let v = v.trim();
        if v.is_empty() {
            return Ok(());
        }
        let number = || v.parse::<f32>().ok().filter(|n| n.is_finite()).ok_or_else(|| ApiError::bad(format!("{name} must be a number, not {v:?}")));
        match name {
            "camera_id" => self.camera_id = Some(v.into()),
            "image_url" => self.image_url = Some(v.into()),
            "image_base64" => self.image_base64 = Some(v.into()),
            "ts_ms" => self.ts_ms = Some(v.parse().map_err(|_| ApiError::bad(format!("ts_ms must be Unix time in milliseconds, not {v:?}")))?),
            "ocr" => self.ocr = Some(parse_bool(v)),
            "plate_conf" => self.plate_conf = Some(number()?),
            "vehicle_conf" => self.vehicle_conf = Some(number()?),
            "save" => self.save = Some(parse_bool(v)),
            "annotate" => self.annotate = Some(parse_bool(v)),
            "detail" => self.detail = Some(parse_bool(v)),
            "detect_mode" => self.detect_mode = Some(parse_detect_mode(v)?),
            "roi" => {
                let n: Vec<f32> = v.trim_matches(|c| c == '[' || c == ']').split(',').filter_map(|x| x.trim().parse().ok()).collect();
                self.roi = Some(<[f32; 4]>::try_from(n).map_err(|_| ApiError::bad("roi must be four numbers from 0 to 1: x1,y1,x2,y2"))?);
            }
            _ => {}
        }
        Ok(())
    }

    /// Checks what serde cannot.
    fn check(&self) -> ApiResult<()> {
        if let Some(r) = self.roi
            && !(r.iter().all(|v| (0.0..=1.0).contains(v)) && r[2] > r[0] && r[3] > r[1])
        {
            return Err(ApiError::invalid("roi must be [x1, y1, x2, y2] with numbers from 0 to 1, x2 > x1 and y2 > y1"));
        }
        Ok(())
    }
}

fn parse_detect_mode(s: &str) -> ApiResult<DetectMode> {
    match s.to_ascii_lowercase().replace('-', "_").as_str() {
        "vehicle_first" => Ok(DetectMode::VehicleFirst),
        "full_frame" => Ok(DetectMode::FullFrame),
        other => Err(ApiError::bad(format!("detect_mode must be vehicle_first or full_frame, not {other:?}"))),
    }
}

/// A picture as it arrived; unpacking is work for a blocking thread.
pub enum Sent {
    Bytes(Bytes),
    Base64(String),
}

impl Sent {
    pub fn bytes(self) -> ApiResult<Bytes> {
        match self {
            Self::Bytes(b) => Ok(b),
            Self::Base64(text) => unbase64(&text).map(Bytes::from),
        }
    }
}

/// Base64 as people send it: with or without `data:` in front, padding and line breaks.
fn unbase64(text: &str) -> ApiResult<Vec<u8>> {
    let engine = GeneralPurpose::new(&base64::alphabet::STANDARD, GeneralPurposeConfig::new().with_decode_padding_mode(DecodePaddingMode::Indifferent));
    let data = match text.split_once(',') {
        Some((head, data)) if head.trim_start().starts_with("data:") => data,
        _ => text,
    };
    let data = data.trim();
    engine
        .decode(data)
        .or_else(|_| engine.decode(data.bytes().filter(|b| !b.is_ascii_whitespace()).collect::<Vec<u8>>()))
        .map_err(|_| ApiError::bad("image_base64 is not valid base64"))
}

/// Unpacks JPEG, PNG, BMP or WebP.
pub fn unpack(bytes: &[u8]) -> ApiResult<RgbImage> {
    let bad = |m: String| ApiError::new(StatusCode::UNPROCESSABLE_ENTITY, "invalid_image", m);
    let size = image::ImageReader::new(std::io::Cursor::new(bytes)).with_guessed_format().ok().and_then(|r| r.into_dimensions().ok());
    if let Some((w, h)) = size {
        if u64::from(w) * u64::from(h) > MAX_PIXELS {
            return Err(bad(format!("the picture has {w} x {h} pixels; the most is {} million", MAX_PIXELS / 1_000_000)));
        }
        if w.min(h) < MIN_SIDE {
            return Err(bad(format!("the picture has only {w} x {h} pixels")));
        }
    }
    imageops::decode_image(bytes).map_err(|e| bad(format!("{e:#}")))
}

/// Reads a picture with its options from a request.
pub async fn receive(state: &AppState, caller: &Caller, req: Request) -> ApiResult<(Options, Sent)> {
    let (options, sent) = tokio::time::timeout(UPLOAD_TIME, read(req))
        .await
        .map_err(|_| ApiError::new(StatusCode::REQUEST_TIMEOUT, "timeout", "the picture did not arrive within 60 seconds"))??;
    options.check()?;
    let mut options = options;
    let sent = match (sent, options.image_base64.take(), &options.image_url) {
        (Some(b), _, _) => Sent::Bytes(b),
        (None, Some(text), _) => Sent::Base64(text),
        (None, None, Some(url)) => {
            if !state.cfg.server.allow_image_url {
                return Err(ApiError::forbidden("image_url is disabled on this server"));
            }
            Sent::Bytes(fetch(url, image_reach(state, caller), caller.is_admin()).await?.into())
        }
        (None, None, None) => return Err(ApiError::bad("no picture: send image_base64 or image_url in JSON, a form field 'image', or the bare image file as body")),
    };
    Ok((options, sent))
}

async fn read(req: Request) -> ApiResult<(Options, Option<Bytes>)> {
    let ct = req.headers().get(header::CONTENT_TYPE).and_then(|v| v.to_str().ok()).unwrap_or("").to_ascii_lowercase();
    let mut o = Options::default();
    let mut image = None;
    if ct.starts_with("multipart/form-data") {
        let failed = |what: &str, e: axum::extract::multipart::MultipartError| too_large_or(e.status(), format!("{what}: {}", e.body_text()));
        let mut form = Multipart::from_request(req, &()).await.map_err(|e| ApiError::bad(format!("form: {}", e.body_text())))?;
        while let Some(field) = form.next_field().await.map_err(|e| failed("form", e))? {
            let name = field.name().unwrap_or("").to_string();
            if matches!(name.as_str(), "image" | "file") {
                image = Some(field.bytes().await.map_err(|e| failed("image field", e))?);
            } else {
                let text = field.text().await.map_err(|e| failed(&name, e))?;
                o.set(&name, &text)?;
            }
        }
    } else if ct.starts_with("application/json") {
        let body = read_bytes(req, &()).await?;
        // A wrong option is a 400 here as it is in a form or in the address.
        o = parse_json(&body).map_err(|e| ApiError::bad(e.to_string()))?;
    } else if ct.starts_with("image/") || ct == "application/octet-stream" {
        for (name, v) in query_pairs(req.uri().query().unwrap_or("")) {
            o.set(&name, &v)?;
        }
        image = Some(read_bytes(req, &()).await?);
    } else {
        return Err(ApiError::new(
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            "unsupported_media_type",
            "send JSON with image_base64 (Content-Type: application/json), a form with the field 'image' (multipart/form-data), or the bare picture (Content-Type: image/jpeg)",
        ));
    }
    Ok((o, image.filter(|b| !b.is_empty())))
}

/// Name-value pairs of a query string, decoded; unreadable ones count as none.
pub fn query_pairs(q: &str) -> Vec<(String, String)> {
    let Ok(uri) = format!("/?{q}").parse::<axum::http::Uri>() else { return Vec::new() };
    axum::extract::Query::<Vec<(String, String)>>::try_from_uri(&uri).map(|q| q.0).unwrap_or_default()
}

/// Where the server may fetch a picture for this caller.
fn image_reach(state: &AppState, caller: &Caller) -> Reach {
    match caller.member() {
        Some(m) => m.reach(),
        None if state.cfg.server.allow_private_image_url => Reach::Any,
        None => Reach::Public,
    }
}

async fn fetch(url: &str, reach: Reach, proxy: bool) -> ApiResult<Vec<u8>> {
    let parsed = reqwest::Url::parse(url).map_err(|_| ApiError::bad("image_url is not a valid URL"))?;
    if !matches!(parsed.scheme(), "http" | "https") {
        return Err(ApiError::bad("image_url must be http(s)"));
    }
    let host = parsed.host_str().ok_or_else(|| ApiError::bad("image_url has no host"))?.to_string();
    let bare = host.trim_matches(|c| c == '[' || c == ']').to_string();
    let port = parsed.port_or_known_default().unwrap_or(80);
    // Resolve once, check every address, then pin the connection to the checked address so
    // a DNS answer cannot change between the check and the request (rebinding).
    let addrs: Vec<std::net::SocketAddr> = tokio::net::lookup_host((bare.as_str(), port)).await.map(Iterator::collect).unwrap_or_default();
    // One answer for both cases: names inside this network are nobody's business.
    let first = addrs.first().copied().filter(|_| addrs.iter().all(|a| address_allowed(a.ip(), reach)));
    let first = first.ok_or_else(|| ApiError::forbidden("the host of image_url was not found or its address is not allowed (local addresses need the operator's permission)"))?;
    let mut builder = reqwest::Client::builder()
        .timeout(Duration::from_secs(15))
        .connect_timeout(Duration::from_secs(5))
        .redirect(reqwest::redirect::Policy::none());
    if !proxy {
        builder = builder.no_proxy(); // a proxy would look the host up again, unchecked
    }
    if bare.parse::<std::net::IpAddr>().is_err() {
        builder = builder.resolve(&host, first); // a domain: pin it to the address we checked
    }
    let client = builder.build().map_err(ApiError::internal)?;
    let mut resp = client.get(parsed).send().await.map_err(|e| ApiError::bad(format!("image_url fetch failed: {e}")))?;
    if !resp.status().is_success() {
        return Err(ApiError::bad(format!("image_url returned {} (redirects are not followed)", resp.status())));
    }
    let too_large = || ApiError::new(StatusCode::PAYLOAD_TOO_LARGE, "too_large", "the picture behind image_url is too large");
    if resp.content_length().is_some_and(|n| n > MAX_IMAGE_URL_BYTES as u64) {
        return Err(too_large());
    }
    let mut buf = Vec::new();
    while let Some(chunk) = resp.chunk().await.map_err(|e| ApiError::bad(format!("image_url read failed: {e}")))? {
        if buf.len() + chunk.len() > MAX_IMAGE_URL_BYTES {
            return Err(too_large());
        }
        buf.extend_from_slice(&chunk);
    }
    Ok(buf)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_in_every_usual_form() {
        for text in ["/9j/4AA=", "/9j/4AA", "data:image/jpeg;base64,/9j/4AA=", " /9j/\r\n4AA= \n"] {
            assert_eq!(unbase64(text).unwrap(), [0xff, 0xd8, 0xff, 0xe0, 0x00], "{text:?}");
        }
        assert!(unbase64("not base64!").is_err());
    }

    #[test]
    fn options_as_text() {
        let mut o = Options::default();
        for (k, v) in query_pairs("camera_id=gate%2D1&ts_ms=1797018800220&save=false&roi=0,0.1,1,0.9&detect_mode=full-frame&api_key=secret&x=1") {
            o.set(&k, &v).unwrap();
        }
        assert_eq!((o.camera_id.as_deref(), o.ts_ms, o.save), (Some("gate-1"), Some(1_797_018_800_220), Some(false)));
        assert_eq!((o.roi, o.detect_mode), (Some([0.0, 0.1, 1.0, 0.9]), Some(DetectMode::FullFrame)));
        assert!(o.set("roi", "1,2").is_err() && o.set("ts_ms", "now").is_err() && o.set("detect_mode", "plates").is_err());
        o.roi = Some([0.5, 0.0, 0.2, 1.0]);
        assert!(o.check().is_err());
    }

    #[test]
    fn huge_pictures_are_refused_before_unpacking() {
        // A PNG that announces 8000 x 8000 pixels and holds none.
        let chunk = |kind: &[u8; 4], data: &[u8]| {
            let body = [kind.as_slice(), data].concat();
            [&u32::try_from(data.len()).unwrap().to_be_bytes(), body.as_slice(), &crc32(&body).to_be_bytes()].concat()
        };
        let size = [&8000u32.to_be_bytes()[..], &8000u32.to_be_bytes(), &[8, 2, 0, 0, 0]].concat();
        let png = [&[0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a], chunk(b"IHDR", &size).as_slice(), &chunk(b"IDAT", &[]), &chunk(b"IEND", &[])].concat();
        let e = unpack(&png).unwrap_err();
        assert!(e.to_string().contains("8000 x 8000"), "{}", e.to_string());
        assert!(unpack(b"not a picture").is_err());
        for (w, h, fine) in [(1, 500, false), (500, 1, false), (15, 15, false), (16, 16, true)] {
            let line = RgbImage { width: w, height: h, data: vec![90; (w * h * 3) as usize] };
            assert_eq!(unpack(&imageops::encode_jpeg(&line.view(), 90).unwrap()).is_ok(), fine, "{w} x {h}");
        }
    }

    #[tokio::test]
    async fn unknown_hosts_and_local_ones_read_the_same() {
        let mut said = Vec::new();
        for url in ["http://no-such-host.invalid/a.jpg", "http://127.0.0.1:9/a.jpg", "http://192.168.1.1/a.jpg", "http://localhost/a.jpg"] {
            said.push(fetch(url, Reach::Public, false).await.unwrap_err().to_string());
        }
        assert!(said.windows(2).all(|w| w[0] == w[1]), "{said:?}");
    }

    fn crc32(data: &[u8]) -> u32 {
        !data.iter().fold(!0u32, |mut c, b| {
            c ^= u32::from(*b);
            for _ in 0..8 {
                c = if c & 1 == 1 { (c >> 1) ^ 0xedb8_8320 } else { c >> 1 };
            }
            c
        })
    }
}
