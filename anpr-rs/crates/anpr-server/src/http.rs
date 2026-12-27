//! Shared HTTP pieces: errors and bodies as JSON, small parsers.

use std::pin::Pin;
use std::task::{Context, Poll};
use std::time::Duration;

use anpr_store::StoreError;
use axum::Json;
use axum::body::{Body, Bytes};
use axum::extract::{FromRequest, Request};
use axum::http::{HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use futures_util::StreamExt;
use serde::de::DeserializeOwned;
use serde_json::json;
use tokio::sync::oneshot;

use crate::access::Refusal;

/// An error answer: `{"ok": false, "error": {"code", "message"}}`.
#[derive(Debug)]
pub struct ApiError {
    status: StatusCode,
    code: &'static str,
    message: String,
    retry_after_s: Option<u64>,
}

/// The error code of an answer, left in the response for the call log.
#[derive(Debug, Clone, Copy)]
pub struct ErrorCode(pub &'static str);

impl ApiError {
    pub fn new(status: StatusCode, code: &'static str, message: impl Into<String>) -> Self {
        Self { status, code, message: message.into(), retry_after_s: None }
    }
    pub fn bad(m: impl Into<String>) -> Self {
        Self::new(StatusCode::BAD_REQUEST, "bad_request", m)
    }
    pub fn invalid(m: impl Into<String>) -> Self {
        Self::new(StatusCode::UNPROCESSABLE_ENTITY, "invalid", m)
    }
    pub fn forbidden(m: impl Into<String>) -> Self {
        Self::new(StatusCode::FORBIDDEN, "forbidden", m)
    }
    pub fn not_found(m: impl Into<String>) -> Self {
        Self::new(StatusCode::NOT_FOUND, "not_found", m)
    }
    pub fn conflict(m: impl Into<String>) -> Self {
        Self::new(StatusCode::CONFLICT, "conflict", m)
    }
    pub fn internal(e: impl std::fmt::Display) -> Self {
        tracing::error!("internal error: {e}");
        Self::new(StatusCode::INTERNAL_SERVER_ERROR, "internal", "internal error (see server log)")
    }
    pub fn unauthorized() -> Self {
        Self::new(StatusCode::UNAUTHORIZED, "unauthorized", "invalid API key")
    }
    pub fn busy() -> Self {
        Self::new(StatusCode::SERVICE_UNAVAILABLE, "busy", "the server has more pictures than it can analyse right now; send this one again in a moment").retry_after(1)
    }
    pub fn retry_after(mut self, seconds: u64) -> Self {
        self.retry_after_s = Some(seconds.max(1));
        self
    }
}

impl std::fmt::Display for ApiError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for ApiError {}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let mut resp = (self.status, Json(json!({"ok": false, "error": {"code": self.code, "message": self.message}}))).into_response();
        if let Some(s) = self.retry_after_s {
            resp.headers_mut().insert(header::RETRY_AFTER, HeaderValue::from(s));
        }
        resp.extensions_mut().insert(ErrorCode(self.code));
        resp
    }
}

impl From<anyhow::Error> for ApiError {
    fn from(e: anyhow::Error) -> Self {
        let e = match e.downcast::<ApiError>() {
            Ok(api) => return api,
            Err(e) => e,
        };
        match e.downcast_ref::<StoreError>() {
            Some(StoreError::InvalidInput(m)) => Self::invalid(m.clone()),
            Some(StoreError::CompanyIdInUse(_) | StoreError::DuplicateEvent(_)) => Self::conflict(e.to_string()),
            // Only a backup can be that new: this program has opened its own database.
            Some(StoreError::SchemaTooNew { .. } | StoreError::InvalidSchemaVersion(_)) => Self::invalid(e.to_string()),
            _ => Self::internal(format!("{e:#}")),
        }
    }
}

impl From<Refusal> for ApiError {
    fn from(r: Refusal) -> Self {
        match r {
            Refusal::Revoked => Self::unauthorized(),
            Refusal::LastOnes => Self::busy(),
            Refusal::Disabled => Self::new(StatusCode::FORBIDDEN, "company_disabled", "access for this company is switched off; contact the operator of this server"),
            Refusal::Expired => Self::new(StatusCode::FORBIDDEN, "company_expired", "access for this company has ended; contact the operator of this server"),
            Refusal::TooManyCalls { limit, retry_s } => {
                Self::new(StatusCode::TOO_MANY_REQUESTS, "rate_limited", format!("more than {limit} calls in this minute")).retry_after(retry_s)
            }
            Refusal::DailyLimit { limit, retry_s } => {
                Self::new(StatusCode::TOO_MANY_REQUESTS, "daily_limit", format!("the {limit} pictures for today are used up; the count starts again at midnight")).retry_after(retry_s)
            }
        }
    }
}

pub type ApiResult<T> = Result<T, ApiError>;

/// Runs blocking work (database, files, inference) off the async threads.
pub async fn blocking<T: Send + 'static>(f: impl FnOnce() -> anyhow::Result<T> + Send + 'static) -> ApiResult<T> {
    tokio::task::spawn_blocking(f).await.map_err(ApiError::internal)?.map_err(ApiError::from)
}

/// The whole request body, within the configured size limit.
pub async fn read_bytes<S: Send + Sync>(req: Request, state: &S) -> ApiResult<Bytes> {
    Bytes::from_request(req, state).await.map_err(|e| too_large_or(e.status(), format!("the body could not be read: {e}")))
}

/// 413 when the size limit was hit, else 400 with `message`.
pub fn too_large_or(status: StatusCode, message: String) -> ApiError {
    if status == StatusCode::PAYLOAD_TOO_LARGE {
        return ApiError::new(status, "too_large", "the request is larger than this server accepts; send a smaller picture (JPEG, up to 1920 pixels wide is enough)");
    }
    ApiError::bad(message)
}

/// Most that is read, and for how long, only to be able to answer (see [`swallow`]).
const SWALLOW_BYTES: usize = 64 << 20;
const SWALLOW_TIME: Duration = Duration::from_secs(10);

/// A request body that comes back when its reader is done with it.
struct Lent {
    body: Option<Body>,
    back: Option<oneshot::Sender<Body>>,
}

/// Hands out a request body; what was not read of it can be taken back afterwards.
pub fn lend(body: Body) -> (Body, oneshot::Receiver<Body>) {
    let (back, rest) = oneshot::channel();
    (Body::new(Lent { body: Some(body), back: Some(back) }), rest)
}

impl http_body::Body for Lent {
    type Data = Bytes;
    type Error = axum::Error;

    fn poll_frame(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Result<http_body::Frame<Bytes>, axum::Error>>> {
        match &mut self.get_mut().body {
            Some(b) => Pin::new(b).poll_frame(cx),
            None => Poll::Ready(None),
        }
    }

    fn is_end_stream(&self) -> bool {
        self.body.as_ref().is_none_or(http_body::Body::is_end_stream)
    }

    fn size_hint(&self) -> http_body::SizeHint {
        self.body.as_ref().map(http_body::Body::size_hint).unwrap_or_default()
    }
}

impl Drop for Lent {
    fn drop(&mut self) {
        if let (Some(body), Some(back)) = (self.body.take(), self.back.take()) {
            let _ = back.send(body);
        }
    }
}

/// Reads and forgets the rest of a refused request. A server that answers and hangs up
/// while the picture is still on its way looks like a broken network to the sender, who
/// then never sees the answer.
pub async fn swallow(mut rest: oneshot::Receiver<Body>) {
    let Ok(body) = rest.try_recv() else { return };
    let mut data = body.into_data_stream();
    let mut read = 0;
    let all = async {
        while let Some(Ok(part)) = data.next().await {
            read += part.len();
            if read > SWALLOW_BYTES {
                break;
            }
        }
    };
    let _ = tokio::time::timeout(SWALLOW_TIME, all).await;
}

/// Reads JSON; broken JSON is 400, right JSON with wrong content is 422.
pub fn parse_json<T: DeserializeOwned>(bytes: &[u8]) -> ApiResult<T> {
    serde_json::from_slice(bytes).map_err(|e| if e.is_data() { ApiError::invalid(format!("JSON: {e}")) } else { ApiError::bad(format!("the body is not valid JSON: {e}")) })
}

/// A JSON body, whatever the `Content-Type` says (many clients forget it).
pub struct JsonBody<T>(pub T);

impl<S: Send + Sync, T: DeserializeOwned> FromRequest<S> for JsonBody<T> {
    type Rejection = ApiError;
    async fn from_request(req: Request, state: &S) -> ApiResult<Self> {
        parse_json(&read_bytes(req, state).await?).map(JsonBody)
    }
}

/// A JSON body that may be left out.
pub struct MaybeJson<T>(pub T);

impl<S: Send + Sync, T: DeserializeOwned + Default> FromRequest<S> for MaybeJson<T> {
    type Rejection = ApiError;
    async fn from_request(req: Request, state: &S) -> ApiResult<Self> {
        let bytes = read_bytes(req, state).await?;
        if bytes.iter().all(u8::is_ascii_whitespace) { Ok(MaybeJson(T::default())) } else { parse_json(&bytes).map(MaybeJson) }
    }
}

pub fn parse_bool(s: &str) -> bool {
    matches!(s.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on")
}

/// Epoch milliseconds, epoch seconds (below 100 000 000 000) or RFC 3339.
pub fn parse_time(s: &str) -> Option<i64> {
    let s = s.trim();
    if s.is_empty() {
        return None;
    }
    if let Ok(v) = s.parse::<i64>() {
        return Some(epoch_ms(v));
    }
    // The plus sign of "+05:30" arrives as a space when it was not encoded in the address.
    let plus = s.rfind(' ').filter(|&i| i > 10).map(|i| format!("{}+{}", &s[..i], &s[i + 1..]));
    chrono::DateTime::parse_from_rfc3339(plus.as_deref().unwrap_or(s)).ok().map(|d| d.timestamp_millis())
}

/// Seconds to milliseconds when the number can only be seconds.
pub fn epoch_ms(v: i64) -> i64 {
    if v.unsigned_abs() < 100_000_000_000 { v.saturating_mul(1000) } else { v }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn what_nobody_read_comes_back() {
        let parts = ["one", "two", "three"].map(|p| Ok::<_, std::io::Error>(Bytes::from(p)));
        let (body, mut rest) = lend(Body::from_stream(futures_util::stream::iter(parts)));
        let mut read = body.into_data_stream();
        assert_eq!(read.next().await.expect("a part").expect("readable"), "one");
        assert!(rest.try_recv().is_err(), "still being read");
        drop(read);
        let left = rest.try_recv().expect("the body is back");
        assert_eq!(axum::body::to_bytes(left, 100).await.expect("readable"), "twothree");
    }

    #[test]
    fn times_parse_as_ms() {
        assert_eq!(parse_time("1797018800"), Some(1_797_018_800_000));
        assert_eq!(parse_time("1797018800220"), Some(1_797_018_800_220));
        assert_eq!(parse_time("2026-12-12T01:23:20Z"), Some(1_797_038_600_000));
        assert_eq!(parse_time("2026-12-12T06:53:20+05:30"), Some(1_797_038_600_000));
        assert_eq!(parse_time("2026-12-12T06:53:20 05:30"), Some(1_797_038_600_000), "a plus sign that was not encoded");
        assert_eq!((parse_time("yesterday"), parse_time("kal subah 10 baje")), (None, None));
    }

    #[test]
    fn json_errors_tell_syntax_from_content() {
        #[derive(Debug, serde::Deserialize)]
        struct T {
            #[allow(dead_code)]
            n: u32,
        }
        assert_eq!(parse_json::<T>(b"{\"n\": 1").unwrap_err().status, StatusCode::BAD_REQUEST);
        assert_eq!(parse_json::<T>(b"{\"n\": \"x\"}").unwrap_err().status, StatusCode::UNPROCESSABLE_ENTITY);
    }
}
