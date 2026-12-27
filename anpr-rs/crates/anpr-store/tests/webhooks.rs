//! Webhook delivery against a local HTTP/1.1 server (plain tokio TCP): signature format,
//! retries with exponential backoff, dead-lettering, routing, persistence across restarts,
//! shutdown, and stored webhooks that change while the dispatcher runs.

mod common;

use std::collections::{HashMap, VecDeque};
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anpr_store::{
    DispatcherOptions, HEADER_ATTEMPT, HEADER_DELIVERY, HEADER_EVENT, HEADER_SIGNATURE, HEADER_TIMESTAMP, Reach,
    StoreError, StoredWebhook, WebhookDispatcher, WebhookEndpoint, verify_signature,
};
use common::{TempDir, now_ms, open};
use hmac::{Hmac, KeyInit, Mac};
use parking_lot::Mutex;
use serde_json::{Value, json};
use sha2::Sha256;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::watch;

/// The crate builds its client with `rustls-no-provider`; the server installs ring at
/// start-up, so tests do the same (the dispatcher would otherwise install it itself).
fn install_crypto_provider() {
    #[allow(deprecated)]
    let provider = rustls::crypto::ring::default_provider();
    let _ = provider.install_default();
}

#[derive(Clone, Copy, Debug)]
enum Reply {
    Status(u16),
    /// Read the request, then never answer.
    Hang,
}

#[derive(Clone, Debug)]
struct Request {
    at: Instant,
    method: String,
    path: String,
    headers: HashMap<String, String>,
    body: Vec<u8>,
}

impl Request {
    fn header(&self, name: &str) -> &str {
        self.headers.get(&name.to_ascii_lowercase()).map_or("", String::as_str)
    }
}

/// Answers requests with the scripted replies in order, then with `then` forever.
struct TestServer {
    addr: SocketAddr,
    requests: Arc<Mutex<Vec<Request>>>,
}

impl TestServer {
    async fn start(script: Vec<Reply>, then: Reply) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind test server");
        let addr = listener.local_addr().expect("test server address");
        let requests = Arc::new(Mutex::new(Vec::new()));
        let script = Arc::new(Mutex::new(VecDeque::from(script)));
        let recorded = Arc::clone(&requests);
        tokio::spawn(async move {
            while let Ok((socket, _)) = listener.accept().await {
                let recorded = Arc::clone(&recorded);
                let script = Arc::clone(&script);
                tokio::spawn(async move {
                    let _ = serve(socket, recorded, script, then).await;
                });
            }
        });
        Self { addr, requests }
    }

    fn url(&self) -> String {
        format!("http://{}/hooks/anpr?token=abc", self.addr)
    }

    fn requests(&self) -> Vec<Request> {
        self.requests.lock().clone()
    }

    fn count(&self) -> usize {
        self.requests.lock().len()
    }
}

async fn serve(
    mut socket: TcpStream,
    recorded: Arc<Mutex<Vec<Request>>>,
    script: Arc<Mutex<VecDeque<Reply>>>,
    then: Reply,
) -> std::io::Result<()> {
    let mut buf = Vec::new();
    let mut chunk = [0_u8; 4096];
    let head_end = loop {
        if let Some(i) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break i + 4;
        }
        let n = socket.read(&mut chunk).await?;
        if n == 0 {
            return Ok(());
        }
        buf.extend_from_slice(&chunk[..n]);
    };
    let head = String::from_utf8_lossy(&buf[..head_end]).into_owned();
    let mut lines = head.split("\r\n");
    let mut request_line = lines.next().unwrap_or_default().split(' ');
    let method = request_line.next().unwrap_or_default().to_owned();
    let path = request_line.next().unwrap_or_default().to_owned();
    let headers: HashMap<String, String> = lines
        .filter_map(|l| l.split_once(':'))
        .map(|(k, v)| (k.trim().to_ascii_lowercase(), v.trim().to_owned()))
        .collect();
    let len: usize = headers.get("content-length").and_then(|v| v.parse().ok()).unwrap_or(0);
    let mut body = buf[head_end..].to_vec();
    while body.len() < len {
        let n = socket.read(&mut chunk).await?;
        if n == 0 {
            break;
        }
        body.extend_from_slice(&chunk[..n]);
    }
    body.truncate(len);
    recorded.lock().push(Request { at: Instant::now(), method, path, headers, body });

    let reply = script.lock().pop_front().unwrap_or(then);
    match reply {
        Reply::Hang => tokio::time::sleep(Duration::from_secs(3_600)).await,
        Reply::Status(code) => {
            let text = if (200..300).contains(&code) { "ok" } else { "simulated failure\r\nsecond line" };
            let response = format!(
                "HTTP/1.1 {code} Test\r\nContent-Type: text/plain\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{text}",
                text.len()
            );
            socket.write_all(response.as_bytes()).await?;
            socket.shutdown().await?;
        }
    }
    Ok(())
}

/// `sha256=<hex HMAC-SHA256(secret, "<timestamp>.<body>")>`, computed independently.
fn expected_signature(secret: &str, timestamp: &str, body: &[u8]) -> String {
    let mut mac = Hmac::<Sha256>::new_from_slice(secret.as_bytes()).expect("HMAC accepts any key length");
    mac.update(timestamp.as_bytes());
    mac.update(b".");
    mac.update(body);
    format!("sha256={}", hex::encode(mac.finalize().into_bytes()))
}

fn endpoint(url: String, secret: &str) -> WebhookEndpoint {
    WebhookEndpoint { url, secret: secret.to_owned(), timeout_ms: 2_000, max_attempts: 5, ..Default::default() }
}

fn fast_options() -> DispatcherOptions {
    DispatcherOptions {
        backoff_unit_ms: 40,
        backoff_cap_ms: 2_000,
        idle_poll_ms: 100,
        shutdown_grace_ms: 200,
        ..DispatcherOptions::default()
    }
}

async fn wait_until(what: &str, timeout: Duration, mut condition: impl FnMut() -> bool) {
    let deadline = Instant::now() + timeout;
    while !condition() {
        assert!(Instant::now() < deadline, "timed out waiting for {what}");
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

async fn stop(tx: watch::Sender<bool>, task: tokio::task::JoinHandle<()>) {
    tx.send(true).expect("dispatcher still listening");
    tokio::time::timeout(Duration::from_secs(5), task)
        .await
        .expect("dispatcher stops promptly")
        .expect("dispatcher task does not panic");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn failed_deliveries_are_retried_with_backoff_and_every_attempt_is_signed() {
    install_crypto_provider();
    let dir = TempDir::new("wh-retry");
    let store = Arc::new(open(&dir, 30, 50.0));
    let server = TestServer::start(vec![Reply::Status(500), Reply::Status(502)], Reply::Status(200)).await;
    let secret = "s3cr3t-key";
    let dispatcher = WebhookDispatcher::with_options(
        Arc::clone(&store),
        vec![WebhookEndpoint { events: vec!["plate".into()], ..endpoint(server.url(), secret) }],
        fast_options(),
    );
    let (tx, rx) = watch::channel(false);
    let task = tokio::spawn(Arc::clone(&dispatcher).run(rx));

    let payload = json!({"id": "evt_1", "camera_id": "gate1", "plate_text": "KA05MN1234", "ts_ms": 1_797_038_600_000_i64});
    dispatcher.enqueue("plate", "gate1", &payload);
    wait_until("three attempts", Duration::from_secs(10), || server.count() >= 3).await;
    wait_until("the delivery to be recorded", Duration::from_secs(5), || dispatcher.stats()["delivered"] == 1).await;
    tokio::time::sleep(Duration::from_millis(300)).await;

    let requests = server.requests();
    assert_eq!(requests.len(), 3, "no attempts after the success");
    let delivery = requests[0].header(HEADER_DELIVERY).to_owned();
    assert!(delivery.starts_with("dlv_"), "{delivery}");
    for (i, r) in requests.iter().enumerate() {
        assert_eq!(r.method, "POST");
        assert_eq!(r.path, "/hooks/anpr?token=abc");
        assert_eq!(r.header("content-type"), "application/json");
        assert_eq!(r.header(HEADER_EVENT), "plate");
        assert_eq!(r.header(HEADER_DELIVERY), delivery, "the delivery id is stable across retries");
        assert_eq!(r.header(HEADER_ATTEMPT), (i + 1).to_string());
        assert_eq!(serde_json::from_slice::<Value>(&r.body).unwrap(), payload);
        let ts = r.header(HEADER_TIMESTAMP);
        let ts_ms: i64 = ts.parse().expect("numeric timestamp");
        assert!((now_ms() - ts_ms).abs() < 60_000, "timestamp is epoch milliseconds");
        let signature = r.header(HEADER_SIGNATURE);
        assert_eq!(signature, expected_signature(secret, ts, &r.body));
        assert!(verify_signature(secret, ts, &r.body, signature));
        assert!(!verify_signature("other-secret", ts, &r.body, signature));
        assert!(!verify_signature(secret, &(ts_ms + 1).to_string(), &r.body, signature));
    }
    // Backoff: 2 units (80 ms) after the first failure, 4 units (160 ms) after the second.
    let (gap1, gap2) = (requests[1].at - requests[0].at, requests[2].at - requests[1].at);
    assert!(gap1 >= Duration::from_millis(70), "first retry after {gap1:?}");
    assert!(gap2 >= Duration::from_millis(150), "second retry after {gap2:?}");
    assert!(gap2 < Duration::from_secs(3), "second retry after {gap2:?}");

    let stats = dispatcher.stats();
    assert_eq!(
        stats,
        json!({"endpoints": 1, "pending": 0, "delivered": 1, "dead": 0, "enqueued": 1,
               "attempts": 3, "failed_attempts": 2, "dropped": 0, "unrecorded": 0})
    );
    let health = &dispatcher.endpoint_stats()[0];
    assert_eq!((health["delivered"].as_u64(), health["failed_attempts"].as_u64()), (Some(1), Some(2)));
    assert_eq!(health["consecutive_failures"], 0);
    assert_eq!(health["signed"], true);
    let shown = health["url"].as_str().unwrap();
    assert!(shown.starts_with("http://127.0.0.1:") && !shown.contains("token"), "{shown}");
    stop(tx, task).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn deliveries_are_dead_lettered_after_max_attempts() {
    install_crypto_provider();
    let dir = TempDir::new("wh-dead");
    let store = Arc::new(open(&dir, 30, 50.0));
    let server = TestServer::start(Vec::new(), Reply::Status(503)).await;
    let dispatcher = WebhookDispatcher::with_options(
        Arc::clone(&store),
        vec![WebhookEndpoint { max_attempts: 3, ..endpoint(server.url(), "k") }],
        DispatcherOptions { backoff_unit_ms: 10, ..fast_options() },
    );
    let (tx, rx) = watch::channel(false);
    let task = tokio::spawn(Arc::clone(&dispatcher).run(rx));
    dispatcher.enqueue("alert", "gate9", &json!({"n": 1}));
    wait_until("the dead letter", Duration::from_secs(10), || dispatcher.stats()["dead"] == 1).await;
    tokio::time::sleep(Duration::from_millis(300)).await;

    assert_eq!(server.count(), 3, "no attempts after the last one");
    let stats = dispatcher.stats();
    assert_eq!((stats["pending"].as_i64(), stats["delivered"].as_i64()), (Some(0), Some(0)));
    assert_eq!((stats["attempts"].as_u64(), stats["failed_attempts"].as_u64()), (Some(3), Some(3)));
    let health = &dispatcher.endpoint_stats()[0];
    assert_eq!(health["dead"], 1);
    assert_eq!(health["consecutive_failures"], 3);
    let error = health["last_error"].as_str().unwrap();
    assert_eq!(error, "HTTP 503: simulated failure second line", "a single clean line");
    stop(tx, task).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn events_are_routed_by_kind_and_camera_and_test_events_reach_everyone() {
    install_crypto_provider();
    let dir = TempDir::new("wh-route");
    let store = Arc::new(open(&dir, 30, 50.0));
    let a = TestServer::start(Vec::new(), Reply::Status(200)).await;
    let b = TestServer::start(Vec::new(), Reply::Status(202)).await;
    let dispatcher = WebhookDispatcher::with_options(
        Arc::clone(&store),
        vec![
            WebhookEndpoint { events: vec!["plate".into()], cameras: vec!["gate1".into()], ..endpoint(a.url(), "secret-a") },
            WebhookEndpoint { events: vec!["ALERT".into()], ..endpoint(b.url(), "") },
            WebhookEndpoint { url: "ftp://files.example/".into(), ..WebhookEndpoint::default() },
            WebhookEndpoint { url: "not a url".into(), ..WebhookEndpoint::default() },
        ],
        fast_options(),
    );
    assert_eq!(dispatcher.endpoint_count(), 2, "invalid endpoints are ignored");
    dispatcher.enqueue("plate", "gate1", &json!({"k": "plate-gate1"}));
    dispatcher.enqueue("plate", "gate2", &json!({"k": "plate-gate2"}));
    dispatcher.enqueue("alert", "gate2", &json!({"k": "alert-gate2"}));
    dispatcher.enqueue("test", "test", &json!({"k": "test"}));
    let stats = dispatcher.stats();
    assert_eq!((stats["pending"].as_i64(), stats["enqueued"].as_u64()), (Some(4), Some(4)));

    let (tx, rx) = watch::channel(false);
    let task = tokio::spawn(Arc::clone(&dispatcher).run(rx));
    wait_until("all deliveries", Duration::from_secs(10), || dispatcher.stats()["delivered"] == 4).await;
    let kinds = |s: &TestServer| {
        let mut kinds: Vec<String> = s.requests().iter().map(|r| r.header(HEADER_EVENT).to_owned()).collect();
        kinds.sort();
        kinds
    };
    assert_eq!(kinds(&a), ["plate", "test"]);
    assert_eq!(kinds(&b), ["alert", "test"]);
    for r in a.requests() {
        assert_eq!(r.header(HEADER_SIGNATURE), expected_signature("secret-a", r.header(HEADER_TIMESTAMP), &r.body));
    }
    for r in b.requests() {
        // Without a secret the header is still sent, keyed with the empty string.
        assert_eq!(r.header(HEADER_SIGNATURE), expected_signature("", r.header(HEADER_TIMESTAMP), &r.body));
    }
    assert_eq!(dispatcher.endpoint_stats()[1]["signed"], false);
    assert_eq!(dispatcher.stats()["pending"], 0);
    stop(tx, task).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn queued_deliveries_survive_a_restart_and_removed_endpoints_are_dead_lettered() {
    install_crypto_provider();
    let dir = TempDir::new("wh-restart");
    let server = TestServer::start(Vec::new(), Reply::Status(200)).await;
    // Port 9 (discard) on loopback: never contacted, the endpoint is removed before running.
    let removed = "http://127.0.0.1:9/removed".to_owned();
    {
        let store = Arc::new(open(&dir, 30, 50.0));
        let first = WebhookDispatcher::with_options(
            Arc::clone(&store),
            vec![endpoint(server.url(), "k"), endpoint(removed.clone(), "k")],
            fast_options(),
        );
        first.enqueue("plate", "gate1", &json!({"n": 1}));
        first.enqueue("plate", "gate1", &json!({"n": 2}));
        assert_eq!(first.stats()["pending"], 4);
        // Dropped without running: a crash before anything was sent.
    }
    let store = Arc::new(open(&dir, 30, 50.0));
    let dispatcher =
        WebhookDispatcher::with_options(Arc::clone(&store), vec![endpoint(server.url(), "k")], fast_options());
    assert_eq!(dispatcher.stats()["pending"], 4, "queue counts are loaded from the outbox");

    let (tx, rx) = watch::channel(false);
    let task = tokio::spawn(Arc::clone(&dispatcher).run(rx));
    wait_until("redelivery", Duration::from_secs(10), || dispatcher.stats()["delivered"] == 2).await;
    wait_until("dead-lettering", Duration::from_secs(5), || dispatcher.stats()["dead"] == 2).await;
    assert_eq!(dispatcher.stats()["pending"], 0);
    let mut bodies: Vec<Value> = server.requests().iter().map(|r| serde_json::from_slice(&r.body).unwrap()).collect();
    bodies.sort_by_key(|b| b["n"].as_i64());
    assert_eq!(bodies, [json!({"n": 1}), json!({"n": 2})]);
    stop(tx, task).await;

    // The outcome is persistent.
    let reloaded = WebhookDispatcher::new(Arc::clone(&store), Vec::new());
    let stats = reloaded.stats();
    assert_eq!((stats["pending"].as_i64(), stats["delivered"].as_i64(), stats["dead"].as_i64()), (Some(0), Some(2), Some(2)));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn shutdown_does_not_wait_for_a_hanging_endpoint() {
    install_crypto_provider();
    let dir = TempDir::new("wh-shutdown");
    let store = Arc::new(open(&dir, 30, 50.0));
    let server = TestServer::start(Vec::new(), Reply::Hang).await;
    let dispatcher = WebhookDispatcher::with_options(
        Arc::clone(&store),
        vec![WebhookEndpoint { timeout_ms: 60_000, ..endpoint(server.url(), "k") }],
        fast_options(),
    );
    let (tx, rx) = watch::channel(false);
    let task = tokio::spawn(Arc::clone(&dispatcher).run(rx));
    dispatcher.enqueue("plate", "gate1", &json!({"n": 1}));
    wait_until("the request to be in flight", Duration::from_secs(10), || server.count() == 1).await;

    let started = Instant::now();
    stop(tx, task).await;
    assert!(started.elapsed() < Duration::from_secs(3), "stopped after {:?}", started.elapsed());
    let stats = dispatcher.stats();
    assert_eq!((stats["pending"].as_i64(), stats["delivered"].as_i64()), (Some(1), Some(0)), "still queued");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn without_endpoints_nothing_is_queued_and_run_waits_for_shutdown() {
    let dir = TempDir::new("wh-none");
    let store = Arc::new(open(&dir, 30, 50.0));
    let dispatcher = WebhookDispatcher::new(Arc::clone(&store), Vec::new());
    dispatcher.enqueue("plate", "gate1", &json!({"n": 1}));
    assert_eq!(
        dispatcher.stats(),
        json!({"endpoints": 0, "pending": 0, "delivered": 0, "dead": 0, "enqueued": 0,
               "attempts": 0, "failed_attempts": 0, "dropped": 0, "unrecorded": 0})
    );
    let (tx, rx) = watch::channel(false);
    let task = tokio::spawn(Arc::clone(&dispatcher).run(rx));
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert!(!task.is_finished(), "run() keeps going until shutdown");
    // A second run() while the first is active returns at once.
    let (_tx2, rx2) = watch::channel(false);
    tokio::time::timeout(Duration::from_secs(2), Arc::clone(&dispatcher).run(rx2))
        .await
        .expect("a second run() returns immediately");
    drop(tx);
    tokio::time::timeout(Duration::from_secs(2), task)
        .await
        .expect("dropping the sender also stops the dispatcher")
        .expect("no panic");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn oversized_payloads_are_dropped() {
    let dir = TempDir::new("wh-big");
    let store = Arc::new(open(&dir, 30, 50.0));
    let dispatcher = WebhookDispatcher::with_options(
        Arc::clone(&store),
        vec![endpoint("http://127.0.0.1:9/hook".into(), "k")],
        DispatcherOptions { max_body_bytes: 1_024, ..fast_options() },
    );
    dispatcher.enqueue("plate", "gate1", &json!({"blob": "x".repeat(2_000)}));
    dispatcher.enqueue("plate", "gate1", &json!({"small": true}));
    let stats = dispatcher.stats();
    assert_eq!((stats["dropped"].as_u64(), stats["pending"].as_i64()), (Some(1), Some(1)));
}

/// Makes every outbox update fail (as on a full disk or a read-only file system) until
/// the returned guard's `unblock` runs. Inserts keep working, so events can still queue.
struct OutboxWriteBlock(rusqlite::Connection);

impl OutboxWriteBlock {
    fn install(dir: &TempDir) -> Self {
        let conn = rusqlite::Connection::open(common::config(dir, 30, 50.0).db_path).expect("second connection");
        conn.busy_timeout(Duration::from_secs(10)).expect("busy timeout");
        conn.execute_batch(
            "CREATE TRIGGER block_outbox_updates BEFORE UPDATE ON webhook_outbox \
             BEGIN SELECT RAISE(ABORT, 'simulated write failure'); END;",
        )
        .expect("install trigger");
        Self(conn)
    }

    fn unblock(self) {
        self.0.execute_batch("DROP TRIGGER block_outbox_updates;").expect("drop trigger");
    }
}

/// A running dispatcher whose first attempts were made while the outbox was unwritable.
struct AfterOutage {
    _dir: TempDir,
    server: TestServer,
    dispatcher: Arc<WebhookDispatcher>,
    tx: watch::Sender<bool>,
    task: tokio::task::JoinHandle<()>,
}

/// Runs four deliveries against `reply` while the outbox cannot be written, checks that
/// each was sent exactly once and is held (not re-sent) until the outbox recovers, then
/// lets it recover.
async fn deliver_while_outbox_is_unwritable(tag: &str, reply: Reply) -> AfterOutage {
    install_crypto_provider();
    let dir = TempDir::new(tag);
    let store = Arc::new(open(&dir, 30, 50.0));
    let server = TestServer::start(Vec::new(), reply).await;
    let dispatcher = WebhookDispatcher::with_options(
        Arc::clone(&store),
        vec![endpoint(server.url(), "k")],
        DispatcherOptions { db_retry_ms: 50, ..fast_options() },
    );
    let block = OutboxWriteBlock::install(&dir);
    for n in 0..4 {
        dispatcher.enqueue("plate", "gate1", &json!({"n": n}));
    }
    let (tx, rx) = watch::channel(false);
    let task = tokio::spawn(Arc::clone(&dispatcher).run(rx));
    wait_until("the first attempts", Duration::from_secs(10), || server.count() == 4).await;
    wait_until("the outcomes to be held", Duration::from_secs(5), || dispatcher.stats()["unrecorded"] == 4).await;
    // Long enough for hundreds of sends if unrecorded outcomes were retried at once.
    tokio::time::sleep(Duration::from_millis(1_500)).await;

    assert_eq!(server.count(), 4, "nothing is sent again while outcomes cannot be written");
    let stats = dispatcher.stats();
    let counts = |keys: [&str; 4]| keys.map(|k| stats[k].as_i64());
    assert_eq!(counts(["pending", "delivered", "dead", "attempts"]), [Some(4), Some(0), Some(0), Some(4)], "{stats}");
    assert_eq!(dispatcher.endpoint_stats()[0]["delivered"], 0, "only recorded outcomes are counted");
    let mut ids: Vec<String> = server.requests().iter().map(|r| r.header(HEADER_DELIVERY).to_owned()).collect();
    ids.sort();
    ids.dedup();
    assert_eq!(ids.len(), 4, "four different deliveries, one attempt each");

    block.unblock();
    AfterOutage { _dir: dir, server, dispatcher, tx, task }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn successes_that_cannot_be_recorded_are_held_and_never_resent() {
    let AfterOutage { _dir, server, dispatcher, tx, task } =
        deliver_while_outbox_is_unwritable("wh-unwritable-ok", Reply::Status(200)).await;
    wait_until("the held outcomes to be written", Duration::from_secs(10), || dispatcher.stats()["delivered"] == 4).await;
    tokio::time::sleep(Duration::from_millis(300)).await;

    assert_eq!(server.count(), 4, "delivered once each, never re-sent");
    let stats = dispatcher.stats();
    assert_eq!((stats["pending"].as_i64(), stats["unrecorded"].as_i64()), (Some(0), Some(0)), "{stats}");
    assert_eq!(dispatcher.endpoint_stats()[0]["delivered"], 4);
    stop(tx, task).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn failures_that_cannot_be_recorded_keep_their_attempt_count() {
    let AfterOutage { _dir, server, dispatcher, tx, task } =
        deliver_while_outbox_is_unwritable("wh-unwritable-err", Reply::Status(500)).await;
    wait_until("the dead letters", Duration::from_secs(15), || dispatcher.stats()["dead"] == 4).await;
    tokio::time::sleep(Duration::from_millis(300)).await;

    // max_attempts = 5: exactly five attempts per delivery, numbered 1..=5, none lost or repeated.
    let mut attempts: HashMap<String, Vec<u32>> = HashMap::new();
    for r in server.requests() {
        let number = r.header(HEADER_ATTEMPT).parse().expect("numeric attempt");
        attempts.entry(r.header(HEADER_DELIVERY).to_owned()).or_default().push(number);
    }
    assert_eq!(attempts.len(), 4);
    for (id, mut numbers) in attempts {
        numbers.sort_unstable();
        assert_eq!(numbers, [1, 2, 3, 4, 5], "{id}");
    }
    let stats = dispatcher.stats();
    let counts = |keys: [&str; 4]| keys.map(|k| stats[k].as_i64());
    assert_eq!(counts(["pending", "unrecorded", "attempts", "failed_attempts"]), [Some(0), Some(0), Some(20), Some(20)], "{stats}");
    assert_eq!(dispatcher.endpoint_stats()[0]["dead"], 4);
    stop(tx, task).await;
}

fn stored(id: &str, owner: &str, endpoint: WebhookEndpoint) -> StoredWebhook {
    StoredWebhook { id: id.to_owned(), owner: owner.to_owned(), endpoint, created_ms: 0, updated_ms: 0 }
}

/// The numbers `n` in the bodies a server received, in order of arrival.
fn numbers(server: &TestServer) -> Vec<i64> {
    server
        .requests()
        .iter()
        .map(|r| serde_json::from_slice::<Value>(&r.body).unwrap()["n"].as_i64().unwrap())
        .collect()
}

/// `endpoint_stats` of the stored webhook `id`.
fn stats_of(dispatcher: &WebhookDispatcher, id: &str) -> Value {
    let all = dispatcher.endpoint_stats();
    all.as_array().unwrap().iter().find(|e| e["id"] == id).cloned().unwrap_or_default()
}

#[test]
fn webhooks_are_stored_replaced_and_deleted() {
    let dir = TempDir::new("wh-store");
    let store = open(&dir, 30, 50.0);
    let hook = |id: &str, owner: &str, url: &str, secret: &str| {
        let endpoint = WebhookEndpoint { url: url.into(), secret: secret.into(), reach: Reach::Public, ..Default::default() };
        store.webhook_upsert(&stored(id, owner, endpoint))
    };
    let first = hook("", "acme", " https://a.example/hook ", "one").expect("insert");
    assert!(first.id.starts_with("wh_") && first.id.len() == 35, "{}", first.id);
    assert_eq!(first.endpoint.url, "https://a.example/hook");
    assert!(first.created_ms > 0 && first.updated_ms > 0);

    let again = hook("", "acme", "https://a.example/hook", "two").expect("same url");
    assert_eq!((&again.id, again.created_ms), (&first.id, first.created_ms), "replaced, not added");
    let other = hook("", "beta", "https://a.example/hook", "three").expect("same url, other owner");
    assert_ne!(other.id, first.id);
    let moved = hook(&first.id, "acme", "https://b.example/hook", "two").expect("new url");
    assert_eq!(moved.id, first.id);

    let listed = store.webhook_list().expect("list");
    assert_eq!(listed.len(), 2);
    let acme = listed.iter().find(|h| h.owner == "acme").expect("acme's webhook");
    assert_eq!((acme.endpoint.url.as_str(), acme.endpoint.secret.as_str()), ("https://b.example/hook", "two"));
    assert_eq!((acme.endpoint.reach, acme.endpoint.max_attempts), (Reach::Public, 10), "limits are kept");

    let third = hook("", "acme", "https://c.example/hook", "x").expect("insert");
    let refused = [
        hook(&third.id, "acme", "https://b.example/hook", "x"),
        hook(&third.id, "beta", "https://d.example/hook", "x"),
        hook("", "acme", "http://10.0.0.5/hook", "x"),
        hook("", "acme", "https://user:pw@c.example/hook", "x"),
    ];
    for r in refused {
        let e = r.expect_err("refused");
        assert!(matches!(e.downcast_ref(), Some(StoreError::InvalidInput(_))), "{e:#}");
    }
    assert!(store.webhook_delete(&third.id).expect("delete"));
    assert!(!store.webhook_delete(&third.id).expect("delete again"));
    assert_eq!(store.webhook_list().expect("list").len(), 2);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn stored_webhooks_can_be_added_and_removed_while_running() {
    install_crypto_provider();
    let dir = TempDir::new("wh-live");
    let store = Arc::new(open(&dir, 30, 50.0));
    let config = TestServer::start(Vec::new(), Reply::Status(200)).await;
    let live = TestServer::start(Vec::new(), Reply::Status(200)).await;
    let dispatcher =
        WebhookDispatcher::with_options(Arc::clone(&store), vec![endpoint(config.url(), "c")], fast_options());
    let (tx, rx) = watch::channel(false);
    let task = tokio::spawn(Arc::clone(&dispatcher).run(rx));
    dispatcher.enqueue("plate", "gate1", &json!({"n": 1}));
    wait_until("the configured endpoint", Duration::from_secs(10), || config.count() == 1).await;

    dispatcher.add(&stored("wh_live", "", endpoint(live.url(), "s"))).expect("add");
    assert_eq!(dispatcher.endpoint_count(), 2);
    dispatcher.enqueue("plate", "gate1", &json!({"n": 2}));
    wait_until("the added webhook", Duration::from_secs(10), || live.count() == 1).await;
    let r = &live.requests()[0];
    assert_eq!(r.header(HEADER_SIGNATURE), expected_signature("s", r.header(HEADER_TIMESTAMP), &r.body));
    // A test of one address passes its filters and reaches nobody else.
    assert!(dispatcher.enqueue_to("wh_live", "test", "test", &json!({"n": 3})));
    assert!(!dispatcher.enqueue_to("wh_unknown", "test", "test", &json!({"n": 3})));
    assert!(!dispatcher.enqueue_to("", "test", "test", &json!({"n": 3})));
    wait_until("four outcomes", Duration::from_secs(10), || dispatcher.stats()["delivered"] == 4).await;
    assert_eq!((numbers(&config), numbers(&live)), (vec![1, 2], vec![2, 3]));

    let all = dispatcher.endpoint_stats();
    assert_eq!((&all[0]["id"], &all[0]["source"], &all[0]["company"]), (&json!(""), &json!("config"), &json!(null)));
    assert!(!all[0]["url"].as_str().unwrap().contains("token"), "shortened: {}", all[0]["url"]);
    assert_eq!((&all[1]["id"], &all[1]["source"], &all[1]["company"]), (&json!("wh_live"), &json!("api"), &json!(null)));
    assert_eq!((&all[1]["url"], &all[1]["delivered"]), (&json!(live.url()), &json!(2)));

    assert!(dispatcher.remove("wh_live"));
    assert!(!dispatcher.remove("wh_live") && !dispatcher.remove("") && !dispatcher.remove(&config.url()));
    dispatcher.enqueue("plate", "gate1", &json!({"n": 4}));
    assert!(!dispatcher.enqueue_to("wh_live", "test", "test", &json!({"n": 5})));
    wait_until("the configured endpoint", Duration::from_secs(10), || config.count() == 3).await;
    tokio::time::sleep(Duration::from_millis(200)).await;
    assert_eq!(live.count(), 2, "nothing after the removal");
    assert_eq!((dispatcher.endpoint_count(), dispatcher.stats()["pending"].as_i64()), (1, Some(0)));

    // The same id can come back.
    dispatcher.add(&stored("wh_live", "", endpoint(live.url(), "s"))).expect("add again");
    dispatcher.enqueue("plate", "gate1", &json!({"n": 6}));
    wait_until("the webhook that came back", Duration::from_secs(10), || live.count() == 3).await;
    stop(tx, task).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn removing_a_failing_webhook_dead_letters_its_queue_and_ends_a_hanging_request() {
    install_crypto_provider();
    let dir = TempDir::new("wh-remove");
    let store = Arc::new(open(&dir, 30, 50.0));
    let failing = TestServer::start(Vec::new(), Reply::Status(500)).await;
    let hanging = TestServer::start(Vec::new(), Reply::Hang).await;
    let dispatcher = WebhookDispatcher::with_options(Arc::clone(&store), Vec::new(), fast_options());
    let (tx, rx) = watch::channel(false);
    let task = tokio::spawn(Arc::clone(&dispatcher).run(rx));
    let baseline = Arc::strong_count(&dispatcher);
    dispatcher.add(&stored("wh_fail", "", endpoint(failing.url(), "k"))).expect("add");
    let slow = WebhookEndpoint { timeout_ms: 60_000, ..endpoint(hanging.url(), "k") };
    dispatcher.add(&stored("wh_hang", "", slow)).expect("add");
    dispatcher.enqueue("plate", "gate1", &json!({"n": 1}));
    wait_until("both first requests", Duration::from_secs(10), || failing.count() >= 1 && hanging.count() == 1).await;
    wait_until("the failure to be noted", Duration::from_secs(5), || stats_of(&dispatcher, "wh_fail")["failed_attempts"] != 0).await;

    assert!(dispatcher.remove("wh_fail") && dispatcher.remove("wh_hang"));
    let stats = dispatcher.stats();
    assert_eq!((stats["pending"].as_i64(), stats["dead"].as_i64()), (Some(0), Some(2)), "{stats}");
    let sent = failing.count();
    // The hanging request is cut off after the grace period, not after its 60 s timeout.
    wait_until("both lanes to end", Duration::from_secs(3), || Arc::strong_count(&dispatcher) <= baseline).await;
    tokio::time::sleep(Duration::from_millis(400)).await;
    assert!(failing.count() <= sent + 1, "at most the request that was already on its way");
    let stats = dispatcher.stats();
    assert_eq!((stats["pending"].as_i64(), stats["dead"].as_i64()), (Some(0), Some(2)), "{stats}");
    stop(tx, task).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn replacing_a_webhook_while_it_retries_keeps_the_queue_and_uses_the_new_address() {
    install_crypto_provider();
    let dir = TempDir::new("wh-replace");
    let store = Arc::new(open(&dir, 30, 50.0));
    let old = TestServer::start(Vec::new(), Reply::Status(500)).await;
    let new = TestServer::start(Vec::new(), Reply::Status(200)).await;
    let options = DispatcherOptions { backoff_unit_ms: 250, ..fast_options() };
    let dispatcher = WebhookDispatcher::with_options(Arc::clone(&store), Vec::new(), options);
    let (tx, rx) = watch::channel(false);
    let task = tokio::spawn(Arc::clone(&dispatcher).run(rx));
    dispatcher.add(&stored("wh_1", "acme", endpoint(old.url(), "old"))).expect("add");
    dispatcher.enqueue("plate", "acme.gate1", &json!({"n": 1}));
    dispatcher.enqueue("plate", "acme.gate1", &json!({"n": 2}));
    wait_until("the first failures", Duration::from_secs(10), || stats_of(&dispatcher, "wh_1")["failed_attempts"] == 2).await;

    dispatcher.add(&stored("wh_1", "acme", endpoint(new.url(), "new"))).expect("replace");
    assert_eq!(dispatcher.endpoint_count(), 1);
    assert_eq!(dispatcher.stats()["pending"], 2, "still queued");
    assert!(dispatcher.add(&stored("wh_1", "beta", endpoint(new.url(), "new"))).is_err(), "the queue is acme's");
    wait_until("both at the new address", Duration::from_secs(10), || dispatcher.stats()["delivered"] == 2).await;
    assert_eq!(old.count(), 2, "nothing more to the old address");
    let mut arrived = numbers(&new);
    arrived.sort_unstable();
    assert_eq!(arrived, [1, 2]);
    for r in new.requests() {
        assert_eq!(r.header(HEADER_ATTEMPT), "2", "attempts go on counting");
        assert_eq!(r.header(HEADER_SIGNATURE), expected_signature("new", r.header(HEADER_TIMESTAMP), &r.body));
    }
    stop(tx, task).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn queued_deliveries_of_stored_webhooks_survive_a_restart() {
    install_crypto_provider();
    let dir = TempDir::new("wh-stored-restart");
    let server = TestServer::start(Vec::new(), Reply::Status(200)).await;
    let (kept, deleted) = {
        let store = Arc::new(open(&dir, 30, 50.0));
        let kept = store.webhook_upsert(&stored("", "acme", endpoint(server.url(), "k"))).expect("save");
        let deleted = store
            .webhook_upsert(&stored("", "acme", endpoint("http://127.0.0.1:9/deleted".into(), "k")))
            .expect("save");
        let first = WebhookDispatcher::with_options(Arc::clone(&store), Vec::new(), fast_options());
        assert_eq!(first.endpoint_count(), 2, "stored webhooks are loaded");
        first.enqueue("plate", "acme.gate1", &json!({"n": 1}));
        assert_eq!(first.stats()["pending"], 2);
        // Dropped without running: a crash before anything was sent.
        (kept.id, deleted.id)
    };
    let store = Arc::new(open(&dir, 30, 50.0));
    // Deleted from the database only, as when the server stops between the two steps.
    assert!(store.webhook_delete(&deleted).expect("delete"));
    let dispatcher = WebhookDispatcher::with_options(Arc::clone(&store), Vec::new(), fast_options());
    let (tx, rx) = watch::channel(false);
    let task = tokio::spawn(Arc::clone(&dispatcher).run(rx));
    wait_until("the delivery", Duration::from_secs(10), || dispatcher.stats()["delivered"] == 1).await;
    let stats = dispatcher.stats();
    assert_eq!((stats["pending"].as_i64(), stats["dead"].as_i64()), (Some(0), Some(1)), "{stats}");
    assert_eq!(numbers(&server), [1]);
    assert_eq!(stats_of(&dispatcher, &kept)["delivered"], 1);
    stop(tx, task).await;

    // run() can be started again, also for a webhook added in between.
    let late = TestServer::start(Vec::new(), Reply::Status(200)).await;
    dispatcher.add(&stored("wh_late", "acme", endpoint(late.url(), "k"))).expect("add");
    dispatcher.enqueue("plate", "acme.gate1", &json!({"n": 2}));
    let (tx, rx) = watch::channel(false);
    let task = tokio::spawn(Arc::clone(&dispatcher).run(rx));
    wait_until("the second run", Duration::from_secs(10), || server.count() == 2 && late.count() == 1).await;
    stop(tx, task).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn owners_are_separated_and_see_no_response_details() {
    install_crypto_provider();
    let dir = TempDir::new("wh-owners");
    let store = Arc::new(open(&dir, 30, 50.0));
    let acme = TestServer::start(Vec::new(), Reply::Status(200)).await;
    let beta = TestServer::start(Vec::new(), Reply::Status(500)).await;
    let operator = TestServer::start(Vec::new(), Reply::Status(500)).await;
    let dispatcher = WebhookDispatcher::with_options(Arc::clone(&store), Vec::new(), fast_options());
    let only_gate1 = WebhookEndpoint { cameras: vec!["gate1".into()], ..endpoint(acme.url(), "a") };
    dispatcher.add(&stored("wh_acme", "acme", only_gate1)).expect("add");
    let once = |server: &TestServer| WebhookEndpoint { max_attempts: 1, ..endpoint(server.url(), "b") };
    dispatcher.add(&stored("wh_beta", "beta", once(&beta))).expect("add");
    dispatcher.add(&stored("wh_op", "", once(&operator))).expect("add");
    // Nothing listens on port 9 of this machine.
    let closed = WebhookEndpoint { max_attempts: 1, ..endpoint("http://127.0.0.1:9/hook".into(), "c") };
    dispatcher.add(&stored("wh_gone", "gone", closed)).expect("add");
    for (n, camera) in ["acme.gate1", "acme.gate2", "beta.gate1", "acme2.gate1", "gate1", "gone.x"].iter().enumerate() {
        dispatcher.enqueue("plate", camera, &json!({"n": n}));
    }
    dispatcher.enqueue("test", "test", &json!({"n": 6}));

    let (tx, rx) = watch::channel(false);
    let task = tokio::spawn(Arc::clone(&dispatcher).run(rx));
    wait_until("all outcomes", Duration::from_secs(20), || dispatcher.stats()["pending"] == 0).await;
    assert_eq!(numbers(&acme), [0]);
    assert_eq!(numbers(&beta), [2]);
    let mut all = numbers(&operator);
    all.sort_unstable();
    assert_eq!(all, [0, 1, 2, 3, 4, 5, 6], "the operator gets everything");

    assert_eq!(stats_of(&dispatcher, "wh_beta")["last_error"], "HTTP 500");
    assert_eq!(stats_of(&dispatcher, "wh_beta")["company"], "beta");
    let gone = stats_of(&dispatcher, "wh_gone")["last_error"].as_str().unwrap().to_owned();
    assert!(["connection failed", "timed out"].contains(&gone.as_str()), "{gone}");
    assert_eq!(stats_of(&dispatcher, "wh_op")["last_error"], "HTTP 500: simulated failure second line");
    stop(tx, task).await;

    let conn = rusqlite::Connection::open(common::config(&dir, 30, 50.0).db_path).expect("second connection");
    let kept: String = conn
        .query_row("SELECT last_error FROM webhook_outbox WHERE endpoint_url = 'wh_beta'", [], |r| r.get(0))
        .expect("beta's delivery");
    assert_eq!(kept, "HTTP 500", "the database holds no more than the report");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn host_names_that_lead_to_this_machine_are_refused_at_the_connection() {
    install_crypto_provider();
    let dir = TempDir::new("wh-reach");
    let store = Arc::new(open(&dir, 30, 50.0));
    let server = TestServer::start(Vec::new(), Reply::Status(200)).await;
    let url = format!("http://localhost:{}/hook", server.addr.port());
    let dispatcher = WebhookDispatcher::with_options(Arc::clone(&store), Vec::new(), fast_options());
    let reaches = [("wh_public", "a", Reach::Public), ("wh_lan", "b", Reach::Lan), ("wh_operator", "", Reach::Lan)];
    for (id, owner, reach) in reaches {
        let once = WebhookEndpoint { max_attempts: 1, reach, ..endpoint(url.clone(), "k") };
        dispatcher.add(&stored(id, owner, once)).expect("a name is checked later");
        assert!(dispatcher.enqueue_to(id, "test", "test", &json!({"n": 1})));
    }
    let (tx, rx) = watch::channel(false);
    let task = tokio::spawn(Arc::clone(&dispatcher).run(rx));
    wait_until("three refusals", Duration::from_secs(20), || dispatcher.stats()["dead"] == 3).await;
    assert_eq!(server.count(), 0, "never contacted");
    for id in ["wh_public", "wh_lan"] {
        assert_eq!(stats_of(&dispatcher, id)["last_error"], "host name not found or its address is not allowed");
    }
    let detail = stats_of(&dispatcher, "wh_operator")["last_error"].as_str().unwrap().to_owned();
    assert!(detail.contains("host 'localhost' leads to no address this webhook may use"), "{detail}");

    // The same address works once the reach allows it; the refused ones stay refused although
    // a connection to that server is known now.
    dispatcher.add(&stored("wh_any", "", endpoint(url.clone(), "k"))).expect("add");
    assert!(dispatcher.enqueue_to("wh_any", "test", "test", &json!({"n": 2})));
    wait_until("the delivery", Duration::from_secs(10), || dispatcher.stats()["delivered"] == 1).await;
    assert!(dispatcher.enqueue_to("wh_public", "test", "test", &json!({"n": 3})));
    wait_until("the fourth refusal", Duration::from_secs(20), || dispatcher.stats()["dead"] == 4).await;
    assert_eq!(numbers(&server), [2]);

    let literal = WebhookEndpoint { reach: Reach::Lan, ..endpoint(server.url(), "k") };
    let error = dispatcher.add(&stored("wh_literal", "a", literal)).expect_err("refused at once").to_string();
    assert!(error.contains("must not lead to this server"), "{error}");
    stop(tx, task).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_permission_taken_back_stops_deliveries_at_once() {
    install_crypto_provider();
    let dir = TempDir::new("wh-permission");
    let store = Arc::new(open(&dir, 30, 50.0));
    let server = TestServer::start(Vec::new(), Reply::Status(200)).await;
    let dispatcher = WebhookDispatcher::with_options(Arc::clone(&store), Vec::new(), fast_options());
    let by_name = format!("http://localhost:{}/hook", server.addr.port());
    for (id, owner, url) in [("wh_address", "acme", server.url()), ("wh_name", "acme", by_name), ("wh_other", "beta", server.url())] {
        let once = WebhookEndpoint { max_attempts: 1, reach: Reach::Any, ..endpoint(url, "k") };
        dispatcher.add(&stored(id, owner, once)).expect("add");
    }
    let send = |n: i32| ["wh_address", "wh_name", "wh_other"].map(|id| assert!(dispatcher.enqueue_to(id, "test", "test", &json!({"n": n}))));
    let (tx, rx) = watch::channel(false);
    let task = tokio::spawn(Arc::clone(&dispatcher).run(rx));
    send(1);
    wait_until("all three", Duration::from_secs(10), || dispatcher.stats()["delivered"] == 3).await;

    for reach in [Reach::Lan, Reach::Public] {
        dispatcher.set_reach("acme", reach);
        let (dead, delivered) = (dispatcher.stats()["dead"].as_i64().unwrap(), dispatcher.stats()["delivered"].as_i64().unwrap());
        send(2);
        wait_until("two refusals", Duration::from_secs(20), || dispatcher.stats()["dead"] == dead + 2).await;
        wait_until("the other company", Duration::from_secs(10), || dispatcher.stats()["delivered"] == delivered + 1).await;
        for id in ["wh_address", "wh_name"] {
            assert_eq!(stats_of(&dispatcher, id)["last_error"], "host name not found or its address is not allowed");
        }
    }
    dispatcher.set_reach("acme", Reach::Any);
    send(3);
    wait_until("allowed again", Duration::from_secs(10), || dispatcher.stats()["delivered"] == 8).await;
    stop(tx, task).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn owners_that_may_get_nothing_wait() {
    install_crypto_provider();
    let dir = TempDir::new("wh-closed");
    let store = Arc::new(open(&dir, 30, 50.0));
    let failing = TestServer::start(Vec::new(), Reply::Status(500)).await;
    let other = TestServer::start(Vec::new(), Reply::Status(200)).await;
    let options = DispatcherOptions { idle_poll_ms: 100, ..fast_options() };
    let dispatcher = WebhookDispatcher::with_options(Arc::clone(&store), Vec::new(), options);
    let closed = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let asked = Arc::clone(&closed);
    dispatcher.ask_first(move |owner| owner != "acme" || !asked.load(std::sync::atomic::Ordering::SeqCst));
    let (tx, rx) = watch::channel(false);
    let task = tokio::spawn(Arc::clone(&dispatcher).run(rx));
    let hook = WebhookEndpoint { max_attempts: 1_000, ..endpoint(failing.url(), "k") };
    dispatcher.add(&stored("wh_acme", "acme", hook)).expect("add");
    dispatcher.add(&stored("wh_beta", "beta", endpoint(other.url(), "k"))).expect("add");
    dispatcher.add(&stored("wh_admin", "", endpoint(other.url(), "k"))).expect("add");
    dispatcher.enqueue("plate", "acme.gate", &json!({"n": 1}));
    wait_until("the first attempts", Duration::from_secs(10), || failing.count() >= 2).await;

    closed.store(true, std::sync::atomic::Ordering::SeqCst);
    tokio::time::sleep(Duration::from_millis(300)).await; // what was on its way
    let sent = failing.count();
    assert!(!dispatcher.enqueue_to("wh_acme", "test", "test", &json!({"n": 2})), "not even a test");
    dispatcher.enqueue("plate", "acme.gate", &json!({"n": 3}));
    dispatcher.enqueue("plate", "beta.gate", &json!({"n": 4}));
    wait_until("the others", Duration::from_secs(10), || other.count() == 4).await;
    tokio::time::sleep(Duration::from_millis(600)).await;
    assert_eq!(failing.count(), sent, "nothing is sent while the owner is switched off");
    assert_eq!(dispatcher.stats()["pending"], 1, "what was queued before waits: {}", dispatcher.stats());

    closed.store(false, std::sync::atomic::Ordering::SeqCst);
    wait_until("the attempts to go on", Duration::from_secs(10), || failing.count() > sent).await;
    assert!(numbers(&failing).iter().all(|n| *n == 1));
    stop(tx, task).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn fifty_webhooks_added_and_removed_leave_no_lane_behind() {
    install_crypto_provider();
    let dir = TempDir::new("wh-lanes");
    let store = Arc::new(open(&dir, 30, 50.0));
    let server = TestServer::start(Vec::new(), Reply::Status(200)).await;
    let dispatcher = WebhookDispatcher::with_options(Arc::clone(&store), Vec::new(), fast_options());
    let (tx, rx) = watch::channel(false);
    let task = tokio::spawn(Arc::clone(&dispatcher).run(rx));
    tokio::time::sleep(Duration::from_millis(200)).await;
    let tasks = || tokio::runtime::Handle::current().metrics().num_alive_tasks();
    // Every lane is one task and holds one reference to the dispatcher.
    let (tasks_before, refs_before) = (tasks(), Arc::strong_count(&dispatcher));

    let hook = |i: usize| stored(&format!("wh_{i}"), "", endpoint(server.url(), "k"));
    for i in 0..50 {
        dispatcher.add(&hook(i)).expect("add");
    }
    dispatcher.enqueue("plate", "gate1", &json!({"n": 0}));
    wait_until("all fifty", Duration::from_secs(30), || dispatcher.stats()["delivered"] == 50).await;
    assert!(Arc::strong_count(&dispatcher) >= refs_before + 50, "fifty lanes at work");
    for i in 0..50 {
        assert!(dispatcher.remove(&format!("wh_{i}")));
    }
    // One after the other too, some with a delivery under way.
    for i in 0..50 {
        dispatcher.add(&hook(i)).expect("add");
        if i % 2 == 0 {
            dispatcher.enqueue("plate", "gate1", &json!({"n": i}));
            tokio::task::yield_now().await;
        }
        assert!(dispatcher.remove(&format!("wh_{i}")));
    }
    wait_until("the lanes to end", Duration::from_secs(5), || {
        tasks() <= tasks_before && Arc::strong_count(&dispatcher) <= refs_before
    })
    .await;
    assert_eq!((dispatcher.endpoint_count(), dispatcher.stats()["pending"].as_i64()), (0, Some(0)));
    let sent = server.count();
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert_eq!(server.count(), sent);
    stop(tx, task).await;
}
