//! The way to the network for the cameras of companies.
//!
//! A company chooses the address of its camera, and ffmpeg goes wherever that leads: to the
//! address a name has at that moment, after redirects, to the files a playlist names. So that
//! none of this ends at this server or in the operator's network, ffmpeg gets such a camera
//! only through a gate on 127.0.0.1, which looks the host up, checks its address and connects
//! to exactly that one:
//!
//! - `http`, `https` and HLS: the gate is ffmpeg's HTTP proxy and sees every connection. It
//!   does the encryption of `https` itself, because ffmpeg would need its protocol `httpproxy`
//!   for that, and a playlist could then send it past the gate with `httpproxy://`. So ffmpeg
//!   only ever gets to see `http` addresses, in the camera's address as well as in redirects
//!   and playlists; those that stand for `https` have a port above [`SECURE`].
//! - `rtsp`: the gate takes the place of the camera. An answer before `PLAY` can send ffmpeg
//!   on to another address (`Location:`), which it would follow around the gate; the gate ends
//!   the connection instead.

use std::fmt::Write as _;
use std::io;
use std::net::{IpAddr, SocketAddr};
use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use anpr_camera::CameraConfig;
use anyhow::Context;
use parking_lot::Mutex;
use rustls::client::danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier};
use rustls::pki_types::{CertificateDer, ServerName, UnixTime};
use rustls::{ClientConfig, DigitallySignedStruct, SignatureScheme};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream, lookup_host};
use tokio::task::{JoinHandle, JoinSet};
use tokio_rustls::TlsConnector;

/// What ffmpeg may open for such a camera. Everything here either goes through the gate or
/// cannot be named by what a camera sends; `httpproxy`, `tls` and `https` are not like that.
const WEB_PROTOCOLS: &str = "http,tcp,crypto";
const RTSP_PROTOCOLS: &str = "rtsp,rtp,tcp";
/// What a web camera may send: plain video, and HLS with what its segments can be. ffmpeg
/// knows some 300 more formats, among them lists of further files.
const WEB_FORMATS: &str = "hls,mpegts,mov,flv,matroska,asf,avi,mpeg,mpjpeg,mjpeg,jpeg_pipe,h264,hevc,aac,mp3,ac3,webvtt";
/// Added to the port of an `https` address in what ffmpeg gets to see of it.
const SECURE: u32 = 100_000;
/// Connections of one camera at the same time; further ones wait. ffmpeg uses two for every
/// quality an HLS stream comes in.
const MAX_CONNECTIONS: usize = 64;
const CONNECT_TIME: Duration = Duration::from_secs(8);
const MAX_HEAD: usize = 64 * 1024;
/// How a playlist begins, and how long one may be.
const PLAYLIST: &[u8] = b"#EXTM3U";
const MAX_PLAYLIST: usize = 2 * 1024 * 1024;

/// One answer for both cases: names inside this network are nobody's business.
pub const NOT_ALLOWED: &str =
    "the camera's host was not found or its address is not allowed; cameras in the server's own local network need the operator's permission";
const NO_VIDEO: &str = "there is no video at this address that can be used; it has to be RTSP, MJPEG or HLS";
const SENT_ON: &str = "the camera sends the server on to another address (redirect); enter the address it really has";

/// Open for as long as it lives.
pub struct Gate {
    port: u16,
    /// Host and port of an `rtsp` camera; `None`: the gate is an HTTP proxy.
    camera: Option<(String, u16)>,
    way: Arc<Way>,
    task: JoinHandle<()>,
}

/// The connections from the gate to the outside.
struct Way {
    allowed: Box<dyn Fn(IpAddr) -> bool + Send + Sync>,
    tls: TlsConnector,
    /// Why the last connection was not made.
    problem: Mutex<Option<String>>,
}

/// A connection to a web camera, encrypted or not.
trait Stream: AsyncRead + AsyncWrite + Send + Unpin {}
impl<T: AsyncRead + AsyncWrite + Send + Unpin> Stream for T {}

impl Gate {
    /// Whether this kind of camera goes through a gate. Only the operator can enter others
    /// for a company.
    pub fn is_for(url: &str) -> bool {
        let scheme = url.trim_start().split("://").next().unwrap_or("");
        ["rtsp", "http", "https"].iter().any(|s| scheme.eq_ignore_ascii_case(s))
    }

    /// Opens the gate for one camera; `allowed` decides about every address at the moment of
    /// the connection. Needs the runtime.
    pub fn open(url: &str, allowed: impl Fn(IpAddr) -> bool + Send + Sync + 'static) -> anyhow::Result<Self> {
        let (host, port) = network_address(url.trim()).map_err(anyhow::Error::msg)?;
        let camera = url.trim().to_ascii_lowercase().starts_with("rtsp://").then_some((host, port));
        let runtime = tokio::runtime::Handle::try_current().context("the camera gate needs the runtime")?;
        let listener = std::net::TcpListener::bind("127.0.0.1:0").context("opening the camera gate")?;
        listener.set_nonblocking(true)?;
        let port = listener.local_addr()?.port();
        let way = Arc::new(Way { allowed: Box::new(allowed), tls: tls()?, problem: Mutex::new(None) });
        let task = runtime.spawn(serve(TcpListener::from_std(listener)?, camera.clone(), way.clone()));
        Ok(Self { port, camera, way, task })
    }

    /// Makes ffmpeg reach the camera through the gate and no other way.
    pub fn apply(&self, cfg: &mut CameraConfig) {
        let here = self.here();
        if let Some((scheme, rest)) = cfg.url.trim().split_once("://") {
            // ffmpeg knows only this spelling.
            cfg.url = format!("{}://{rest}", scheme.to_ascii_lowercase());
        }
        let (protocols, formats) = if self.camera.is_some() {
            if let Some(place) = authority(&cfg.url) {
                cfg.url.replace_range(place, &here);
            }
            // Over UDP the camera would send to this server past the gate.
            cfg.rtsp_transport = "tcp".into();
            (RTSP_PROTOCOLS, "rtsp")
        } else {
            cfg.url = hide_https(&cfg.url);
            cfg.http_proxy = Some(format!("http://{here}"));
            (WEB_PROTOCOLS, WEB_FORMATS)
        };
        cfg.extra_input_args = ["-protocol_whitelist", protocols, "-format_whitelist", formats].map(String::from).into();
    }

    fn here(&self) -> String {
        format!("127.0.0.1:{}", self.port)
    }

    /// Why the camera cannot be reached, when that is the reason for `error` of ffmpeg; else
    /// that error with the addresses people know.
    pub fn explain(&self, error: &str) -> String {
        if let Some(p) = self.way.problem.lock().clone() {
            return p;
        }
        if error.contains("not on whitelist") {
            return NO_VIDEO.into();
        }
        match &self.camera {
            Some((host, port)) => error.replace(&self.here(), &format!("{host}:{port}")),
            None => show_https(error),
        }
    }
}

impl Drop for Gate {
    fn drop(&mut self) {
        self.task.abort(); // with all its connections
    }
}

async fn serve(listener: TcpListener, camera: Option<(String, u16)>, way: Arc<Way>) {
    let mut open = JoinSet::new();
    loop {
        tokio::select! {
            Some(_) = open.join_next() => {}
            // ffmpeg gives up on a camera when a connection is closed on it: the next one waits.
            came = listener.accept(), if open.len() < MAX_CONNECTIONS => match came {
                Ok((ffmpeg, _)) => {
                    let (camera, way) = (camera.clone(), way.clone());
                    open.spawn(async move {
                        let done = match &camera {
                            Some((host, port)) => way.rtsp(ffmpeg, host, *port).await,
                            None => way.web(ffmpeg).await,
                        };
                        // An end of the connection is no problem; ffmpeg reports it itself.
                        if let Err(e) = done {
                            tracing::debug!("camera gate: {e}");
                        }
                    });
                }
                Err(_) => tokio::time::sleep(Duration::from_millis(100)).await,
            }
        }
    }
}

impl Way {
    /// Connects to an address of the host that is allowed at this moment.
    async fn connect(&self, host: &str, port: u16) -> Result<TcpStream, String> {
        let no_answer = |why: &str| format!("no connection to the camera at {host}:{port}: {why}");
        let attempt = async {
            let found: Vec<SocketAddr> = match lookup_host((host.trim_matches(['[', ']']), port)).await {
                Ok(all) => all.filter(|a| (self.allowed)(a.ip())).collect(),
                Err(_) => Vec::new(),
            };
            // One that does not answer (often IPv6) leaves time for the others.
            let each = CONNECT_TIME / u32::try_from(found.len().clamp(1, 4)).unwrap_or(1);
            let mut result = Err(NOT_ALLOWED.to_string());
            for address in found {
                result = match tokio::time::timeout(each, TcpStream::connect(address)).await {
                    Ok(connected) => connected.map_err(|e| no_answer(&e.kind().to_string())),
                    Err(_) => Err(no_answer("timed out")),
                };
                if result.is_ok() {
                    break;
                }
            }
            result
        };
        let result = tokio::time::timeout(CONNECT_TIME, attempt).await.unwrap_or_else(|_| Err(no_answer("timed out")));
        *self.problem.lock() = result.as_ref().err().cloned();
        result
    }

    /// The same for a web camera, encrypted if it has to be.
    async fn connect_web(&self, to: &Destination<'_>) -> Result<Box<dyn Stream>, String> {
        let tcp = self.connect(to.host, to.port).await?;
        if !to.secure {
            return Ok(Box::new(tcp));
        }
        let encrypt = async {
            let name = ServerName::try_from(to.host.trim_matches(['[', ']']).to_string()).map_err(io::Error::other)?;
            self.tls.connect(name, tcp).await
        };
        let done = tokio::time::timeout(CONNECT_TIME, encrypt).await.unwrap_or_else(|_| Err(io::ErrorKind::TimedOut.into()));
        done.map(|s| Box::new(s) as Box<dyn Stream>).map_err(|e| {
            let problem = format!("no encrypted connection to the camera at {}:{}: {e}", to.host, to.port);
            *self.problem.lock() = Some(problem.clone());
            problem
        })
    }

    /// One request to the HTTP proxy.
    async fn web(&self, mut ffmpeg: TcpStream) -> anyhow::Result<()> {
        let (head, rest) = tokio::time::timeout(CONNECT_TIME, read_head(&mut ffmpeg, Vec::new())).await??;
        let mut lines = head.lines();
        let mut first = lines.next().unwrap_or_default().split(' ');
        let (method, target) = (first.next().unwrap_or_default(), first.next().unwrap_or_default());
        let refusal = |status: &str| format!("HTTP/1.1 {status}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
        let Some(to) = Destination::of(target) else {
            ffmpeg.write_all(refusal("400 Bad Request").as_bytes()).await?;
            anyhow::bail!("unusable request {method} {target}");
        };
        let mut camera = match self.connect_web(&to).await {
            Ok(c) => c,
            Err(e) => {
                ffmpeg.write_all(refusal("502 Bad Gateway").as_bytes()).await?;
                anyhow::bail!(e);
            }
        };
        camera.write_all(request_for_camera(method, &to, lines).as_bytes()).await?;
        camera.write_all(&rest).await?;
        camera.flush().await?;
        let ((mut from_ffmpeg, mut to_ffmpeg), (mut from_camera, mut to_camera)) = (ffmpeg.into_split(), tokio::io::split(camera));
        tokio::select! {
            // It sends nothing more, but ends the connection when it has seen enough.
            r = tokio::io::copy(&mut from_ffmpeg, &mut to_camera) => r.map(|_| ()).map_err(anyhow::Error::from),
            r = pass_on(&mut from_camera, &mut to_ffmpeg) => r,
        }
    }

    /// One connection to an RTSP camera.
    async fn rtsp(&self, ffmpeg: TcpStream, host: &str, port: u16) -> anyhow::Result<()> {
        let camera = self.connect(host, port).await.map_err(anyhow::Error::msg)?;
        let ((mut from_ffmpeg, mut to_ffmpeg), (mut from_camera, mut to_camera)) = (ffmpeg.into_split(), camera.into_split());
        // ffmpeg follows a redirect only while it connects, which ends with `PLAY`.
        let playing = AtomicBool::new(false);
        let requests = async {
            // The beginning of a request, after the empty line that ends the one before: the
            // word may also stand in a user name.
            let mut play = Finder::new(b"\n\nplay ");
            let mut buf = vec![0; 16 * 1024];
            loop {
                let n = from_ffmpeg.read(&mut buf).await?;
                if n == 0 {
                    return anyhow::Ok(());
                }
                if !playing.load(Ordering::Relaxed) && play.feed(&buf[..n]) {
                    playing.store(true, Ordering::Relaxed);
                }
                to_camera.write_all(&buf[..n]).await?;
            }
        };
        let answers = async {
            let mut redirect = Redirect::new();
            let mut buf = vec![0; 64 * 1024];
            loop {
                let n = from_camera.read(&mut buf).await?;
                if n == 0 {
                    return anyhow::Ok(());
                }
                if !playing.load(Ordering::Relaxed) && redirect.feed(&buf[..n]) {
                    *self.problem.lock() = Some(SENT_ON.into());
                    anyhow::bail!("redirect refused");
                }
                to_ffmpeg.write_all(&buf[..n]).await?;
            }
        };
        tokio::select! { r = requests => r, r = answers => r }
    }
}

/// The one the whole server uses (see `main`).
fn crypto() -> Arc<rustls::crypto::CryptoProvider> {
    #[allow(deprecated)] // only says that it has no post-quantum algorithms
    Arc::new(rustls::crypto::ring::default_provider())
}

/// The encryption for cameras with `https`. Whose certificate it is, is not checked, as ffmpeg
/// does not check it either: cameras make their own.
fn tls() -> anyhow::Result<TlsConnector> {
    let config = ClientConfig::builder_with_provider(crypto())
        .with_safe_default_protocol_versions()?
        .dangerous()
        .with_custom_certificate_verifier(Arc::new(AnyCertificate))
        .with_no_client_auth();
    Ok(TlsConnector::from(Arc::new(config)))
}

#[derive(Debug)]
struct AnyCertificate;

impl ServerCertVerifier for AnyCertificate {
    fn verify_server_cert(&self, _: &CertificateDer<'_>, _: &[CertificateDer<'_>], _: &ServerName<'_>, _: &[u8], _: UnixTime) -> Result<ServerCertVerified, rustls::Error> {
        Ok(ServerCertVerified::assertion())
    }

    fn verify_tls12_signature(&self, _: &[u8], _: &CertificateDer<'_>, _: &DigitallySignedStruct) -> Result<HandshakeSignatureValid, rustls::Error> {
        Ok(HandshakeSignatureValid::assertion())
    }

    fn verify_tls13_signature(&self, _: &[u8], _: &CertificateDer<'_>, _: &DigitallySignedStruct) -> Result<HandshakeSignatureValid, rustls::Error> {
        Ok(HandshakeSignatureValid::assertion())
    }

    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        use SignatureScheme as S;
        vec![
            S::ECDSA_NISTP256_SHA256, S::ECDSA_NISTP384_SHA384, S::ECDSA_NISTP521_SHA512, S::ED25519, S::RSA_PSS_SHA256, S::RSA_PSS_SHA384,
            S::RSA_PSS_SHA512, S::RSA_PKCS1_SHA256, S::RSA_PKCS1_SHA384, S::RSA_PKCS1_SHA512, S::ECDSA_SHA1_Legacy, S::RSA_PKCS1_SHA1,
        ]
    }
}

/// Where a request to the proxy leads.
struct Destination<'a> {
    /// A name or an address, an IPv6 one in brackets.
    host: &'a str,
    port: u16,
    secure: bool,
    /// What to ask for there.
    path: &'a str,
}

impl<'a> Destination<'a> {
    fn of(target: &'a str) -> Option<Self> {
        let place = authority(target)?;
        let (host, port) = host_and_port(&target[place.clone()])?;
        let port = port.unwrap_or(80);
        let secure = port > SECURE;
        let port = u16::try_from(if secure { port - SECURE } else { port }).ok()?;
        Some(Self { host, port, secure, path: &target[place.end..] })
    }
}

/// Passes the answer of a web camera on to ffmpeg. The `https` addresses in a redirect or a
/// playlist become those that lead through the gate.
async fn pass_on(camera: &mut (impl AsyncRead + Unpin), ffmpeg: &mut (impl AsyncWrite + Unpin)) -> anyhow::Result<()> {
    let (head, mut got) = read_head(camera, Vec::new()).await?;
    let header = |name: &str| {
        let mut all = head.lines().skip(1).filter_map(|l| l.split_once(':'));
        all.find(|(n, _)| n.trim().eq_ignore_ascii_case(name)).map(|(_, v)| v.trim().to_ascii_lowercase())
    };
    let success = head.split_whitespace().nth(1).is_some_and(|code| code.starts_with('2'));
    let chunked = header("transfer-encoding").is_some_and(|v| v.contains("chunked"));
    let mut content = Content::new(chunked, header("content-length").and_then(|v| v.parse().ok()));
    // As much of it as tells a playlist from a picture or a video.
    let mut playlist = success && content.add(&got);
    while playlist && content.bytes.len() < PLAYLIST.len() && !content.complete {
        let before = got.len();
        if read_more(camera, &mut got).await? == 0 {
            break;
        }
        playlist = content.add(&got[before..]);
    }
    if !playlist || !content.bytes.starts_with(PLAYLIST) {
        drop(content);
        ffmpeg.write_all(head_for_ffmpeg(&head, None).as_bytes()).await?;
        ffmpeg.write_all(&got).await?;
        tokio::io::copy(camera, ffmpeg).await?;
        return Ok(());
    }
    while !content.complete {
        got.clear();
        if read_more(camera, &mut got).await? == 0 {
            break;
        }
        anyhow::ensure!(content.add(&got) && content.bytes.len() <= MAX_PLAYLIST, "unusable playlist");
    }
    let list = String::from_utf8(content.bytes).map_or_else(|e| e.into_bytes(), |text| hide_https(&text).into_bytes());
    ffmpeg.write_all(head_for_ffmpeg(&head, Some(list.len())).as_bytes()).await?;
    ffmpeg.write_all(&list).await?;
    Ok(())
}

/// The content of an answer as it arrives, taken out of its chunks.
struct Content {
    bytes: Vec<u8>,
    chunked: bool,
    /// Bytes still to come, of this chunk or of everything; `None`: until the connection ends.
    left: Option<usize>,
    /// The line with the length of the next chunk, as far as it is here.
    line: Vec<u8>,
    complete: bool,
}

impl Content {
    fn new(chunked: bool, length: Option<usize>) -> Self {
        let left = if chunked { Some(0) } else { length };
        Self { bytes: Vec::new(), chunked, left, line: Vec::new(), complete: !chunked && length == Some(0) }
    }

    /// `false`: these are no chunks.
    fn add(&mut self, mut piece: &[u8]) -> bool {
        while !piece.is_empty() && !self.complete {
            if self.left != Some(0) {
                let (now, later) = piece.split_at(self.left.map_or(piece.len(), |left| left.min(piece.len())));
                self.bytes.extend_from_slice(now);
                self.left = self.left.map(|left| left - now.len());
                self.complete = !self.chunked && self.left == Some(0);
                piece = later;
                continue;
            }
            self.line.push(piece[0]);
            piece = &piece[1..];
            if self.line.len() > 1_000 {
                return false;
            }
            if self.line.ends_with(b"\n") {
                // An empty line ends the chunk before.
                let line = String::from_utf8_lossy(&std::mem::take(&mut self.line)).into_owned();
                let size = line.split(';').next().unwrap_or_default().trim();
                if !size.is_empty() {
                    let Ok(size) = usize::from_str_radix(size, 16) else { return false };
                    self.left = Some(size);
                    self.complete = size == 0;
                }
            }
        }
        true
    }
}

/// The head of a camera's answer for ffmpeg. It says that the connection ends with this
/// answer: the next request is checked again. `length`: that of a playlist.
fn head_for_ffmpeg(head: &str, length: Option<usize>) -> String {
    let mut lines = head.lines().filter(|l| !l.is_empty());
    let first = lines.next().unwrap_or_default();
    let mut out = format!("{}\r\n", if length.is_some() { "HTTP/1.1 200 OK" } else { first });
    for line in lines {
        let name = line.split(':').next().unwrap_or_default().trim();
        let is = |names: &[&str]| names.iter().any(|n| name.eq_ignore_ascii_case(n));
        if is(&["connection", "keep-alive", "proxy-connection"])
            || (length.is_some() && is(&["content-length", "content-range", "accept-ranges", "transfer-encoding"]))
        {
            continue;
        }
        out.push_str(&if is(&["location"]) { hide_https(line) } else { line.into() });
        out.push_str("\r\n");
    }
    if let Some(n) = length {
        let _ = write!(out, "Content-Length: {n}\r\n");
    }
    out.push_str("Connection: close\r\n\r\n");
    out
}

/// The `https` addresses in a text as the `http` ones that ffmpeg gets to see. Only where an
/// address begins: one inside another belongs to that one.
fn hide_https(text: &str) -> String {
    change_addresses(text, "https://", |port| {
        let port = port.unwrap_or(443);
        (port <= 0xffff).then_some(("http://", Some(port + SECURE)))
    })
}

/// The other way round, for people.
fn show_https(text: &str) -> String {
    change_addresses(text, "http://", |port| {
        let port = port?.checked_sub(SECURE)?;
        Some(("https://", (port != 443).then_some(port)))
    })
}

fn change_addresses(text: &str, scheme: &str, change: impl Fn(Option<u32>) -> Option<(&'static str, Option<u32>)>) -> String {
    let mut out = String::with_capacity(text.len() + 64);
    let mut done = 0;
    for (at, _) in text.match_indices(scheme) {
        let begins = text[..at].chars().next_back().is_none_or(|c| c.is_whitespace() || "\"'(".contains(c));
        let url = &text[at..];
        let url = &url[..url.find(|c: char| c.is_whitespace() || "\"'<>".contains(c)).unwrap_or(url.len())];
        let Some(place) = authority(url).filter(|_| begins && at >= done) else { continue };
        let Some((host, port)) = host_and_port(&url[place.clone()]) else { continue };
        let Some((new_scheme, new_port)) = change(port) else { continue };
        out.push_str(&text[done..at]);
        out.push_str(new_scheme);
        out.push_str(&url[scheme.len()..place.start]); // user name and password
        out.push_str(host);
        if let Some(p) = new_port {
            let _ = write!(out, ":{p}");
        }
        done = at + place.end;
    }
    out.push_str(&text[done..]);
    out
}

/// Finds a word in text that arrives in pieces, in any case and with any `\r` in it: ffmpeg
/// skips those wherever they are.
struct Finder {
    word: &'static [u8],
    /// The end of the text so far; it begins as if after an empty line.
    tail: Vec<u8>,
}

impl Finder {
    fn new(word: &'static [u8]) -> Self {
        Self { word, tail: b"\n\n".to_vec() }
    }

    fn feed(&mut self, piece: &[u8]) -> bool {
        self.tail.extend(piece.iter().filter(|b| **b != b'\r').map(u8::to_ascii_lowercase));
        let found = self.tail.windows(self.word.len()).any(|w| w == self.word);
        let old = self.tail.len().saturating_sub(self.word.len() - 1);
        self.tail.drain(..old);
        found
    }
}

/// Watches what an RTSP camera answers for a header `Location:`.
struct Redirect {
    at_line_start: Finder,
    anywhere: Finder,
    /// ffmpeg takes `$` for the start of a data packet and goes on reading after it, so
    /// a line may then begin where none seems to.
    packets: bool,
}

impl Redirect {
    fn new() -> Self {
        Self { at_line_start: Finder::new(b"\nlocation:"), anywhere: Finder::new(b"location:"), packets: false }
    }

    fn feed(&mut self, piece: &[u8]) -> bool {
        self.packets |= piece.contains(&b'$');
        let (line, word) = (self.at_line_start.feed(piece), self.anywhere.feed(piece));
        line || (word && self.packets)
    }
}

/// Reads the head of an HTTP message that begins with `got`, and what has already come
/// after it.
async fn read_head(from: &mut (impl AsyncRead + Unpin), mut got: Vec<u8>) -> anyhow::Result<(String, Vec<u8>)> {
    loop {
        if let Some(end) = end_of_head(&got) {
            let rest = got.split_off(end);
            return Ok((String::from_utf8_lossy(&got).into_owned(), rest));
        }
        if got.len() > MAX_HEAD || read_more(from, &mut got).await? == 0 {
            anyhow::bail!("incomplete head");
        }
    }
}

/// An empty line ends it; some cameras send only `\n`.
fn end_of_head(got: &[u8]) -> Option<usize> {
    let breaks = got.iter().enumerate().filter(|(_, b)| **b == b'\n');
    breaks.map(|(i, _)| i + 1).find_map(|next| match got[next..] {
        [b'\n', ..] => Some(next + 1),
        [b'\r', b'\n', ..] => Some(next + 2),
        _ => None,
    })
}

/// Reads what comes next; 0 at the end, also when an encrypted connection does not announce it.
async fn read_more(from: &mut (impl AsyncRead + Unpin), got: &mut Vec<u8>) -> io::Result<usize> {
    got.reserve(16 * 1024);
    match from.read_buf(got).await {
        Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => Ok(0),
        other => other,
    }
}

/// A request to a proxy the way a camera expects it, and the last one on its connection: the
/// next one is checked again. Compressed answers are not asked for; playlists are read here.
fn request_for_camera<'a>(method: &str, to: &Destination<'_>, headers: impl Iterator<Item = &'a str>) -> String {
    let slash = if to.path.starts_with('/') { "" } else { "/" };
    let usual = if to.secure { 443 } else { 80 };
    let port = if to.port == usual { String::new() } else { format!(":{}", to.port) };
    let mut out = format!("{method} {slash}{} HTTP/1.1\r\nHost: {}{port}\r\n", to.path, to.host);
    let not_passed = ["host", "connection", "keep-alive", "proxy-connection", "proxy-authorization", "accept-encoding"];
    for line in headers.filter(|l| !l.is_empty()) {
        let name = line.split(':').next().unwrap_or_default().trim();
        if !not_passed.iter().any(|n| name.eq_ignore_ascii_case(n)) {
            out.push_str(line);
            out.push_str("\r\n");
        }
    }
    out.push_str("Connection: close\r\n\r\n");
    out
}

/// Where `host[:port]` stands in an address, found the way ffmpeg does: up to the first `/`,
/// `?` or `#`, after the last `@`.
fn authority(url: &str) -> Option<Range<usize>> {
    let start = url.find("://")? + 3;
    let end = url[start..].find(['/', '?', '#']).map_or(url.len(), |i| start + i);
    let start = url[start..end].rfind('@').map_or(start, |i| start + i + 1);
    Some(start..end)
}

/// `host`, `host:port` or `[v6]:port` taken apart. The host keeps its brackets.
fn host_and_port(text: &str) -> Option<(&str, Option<u32>)> {
    let end = if text.starts_with('[') { text.find(']')? + 1 } else { text.find(':').unwrap_or(text.len()) };
    let (host, port) = text.split_at(end);
    let port = match port.strip_prefix(':') {
        Some("") => None,
        Some(p) => Some(p.parse().ok()?),
        None if port.is_empty() => None,
        None => return None,
    };
    (!host.trim_matches(['[', ']']).is_empty()).then_some((host, port))
}

/// Checks a company's camera address as text: a network camera this server connects to.
/// Returns host and port.
pub fn network_address(url: &str) -> Result<(String, u16), String> {
    let shape = "the camera address must look like rtsp://user:password@host:554/path";
    // Characters on which URL parsers disagree could hide another host, and a line break in
    // the user name could become one in a request.
    let encoded = |p: &str| p.get(..2).and_then(|hex| u8::from_str_radix(hex, 16).ok());
    if url.chars().any(|c| c == '\\' || c.is_control() || c.is_whitespace()) || url.split('%').skip(1).filter_map(encoded).any(|b| b.is_ascii_control()) {
        return Err(shape.into());
    }
    let parsed = reqwest::Url::parse(url).map_err(|_| shape.to_string())?;
    let default_port = match parsed.scheme() {
        "rtsp" => 554,
        "http" => 80,
        "https" => 443,
        _ => return Err("only rtsp, http and https cameras are possible; the operator of this server can enter others".into()),
    };
    let (host, port) = authority(url).and_then(|place| host_and_port(&url[place])).ok_or(shape)?;
    if !parsed.host_str().is_some_and(|h| h.eq_ignore_ascii_case(host)) {
        return Err("write the host of the camera as a plain name or address".into());
    }
    let port = port.map_or(Ok(default_port), u16::try_from).map_err(|_| shape)?;
    Ok((host.trim_matches(['[', ']']).to_string(), port))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn company_cameras_are_network_cameras_only() {
        for (url, host, port) in [
            ("rtsp://user:p%40ss@cam.example.com/stream1", "cam.example.com", 554),
            ("RTSP://203.0.113.7:8554/live", "203.0.113.7", 8554),
            ("https://cam.example.com/live.m3u8?token=a", "cam.example.com", 443),
            ("rtsp://user:p@ss@203.0.113.7/x", "203.0.113.7", 554),
            ("rtsp://[2001:db8::7]:555/x", "2001:db8::7", 555),
            ("http://cam.example.com?x=1", "cam.example.com", 80),
        ] {
            assert_eq!(network_address(url), Ok((host.to_string(), port)), "{url}");
            assert!(Gate::is_for(url));
        }
        for url in [
            "0", "video.mp4", "C:/secret.mp4", "file:///etc/passwd", "dshow://0", "v4l2:///dev/video0", "udp://@:1234", "tcp://0.0.0.0:99?listen=1",
            "srt://cam.example.com:9000", "rtmp://cam.example.com/live", "rtsps://cam.example.com/x", "http://cam.example.com\\@127.0.0.1/",
            "rtsp://a%0Aplay%20b:pw@cam.example.com/x", "http://cam.example.com/%00", "rtsp://cam.example.com /x", "http://2130706433/", "http://0x7f.1/", "rtsp://", "rtsp://host:99999/", "concat:a|b", "-i",
        ] {
            assert!(network_address(url).is_err(), "{url}");
        }
        assert!(!Gate::is_for("rtsps://cam.example.com/x") && !Gate::is_for("0"));
    }

    #[test]
    fn redirects_are_found_however_they_are_written() {
        let found = |pieces: &[&[u8]]| {
            let mut r = Redirect::new();
            pieces.iter().any(|p| r.feed(p))
        };
        let ok = b"RTSP/1.0 200 OK\r\nCSeq: 2\r\n";
        assert!(found(&[b"RTSP/1.0 302 Found\r\nLocation: rtsp://10.0.0.1/\r\n\r\n"]));
        assert!(found(&[ok, b"LOCA", b"TION", b": rtsp://10.0.0.1/\r\n"]), "cut in pieces");
        assert!(found(&[b"RTSP/1.0 302 Found\nLo\rca\rtion\r: rtsp://10.0.0.1/\n"]), "ffmpeg skips every \\r");
        assert!(found(&[ok, b"$\x00\x00\x02xxLocation: rtsp://10.0.0.1/\r\n"]), "after a data packet");
        assert!(found(&[b"Location: x"]));
        assert!(!found(&[ok, b"Content-Location: rtsp://cam/\r\n", b"x-location: y\r\n\r\ns=Location: gate\r\n"]));
    }

    #[test]
    fn requests_reach_the_camera_in_the_usual_form() {
        let headers = ["Host: cam:81", "Connection: keep-alive", "proxy-authorization: Basic x", "Authorization: Basic y", "", ""];
        let request = |target: &str| request_for_camera("GET", &Destination::of(target).expect(target), headers.into_iter());
        assert_eq!(request("http://cam:81/live?x=1"), "GET /live?x=1 HTTP/1.1\r\nHost: cam:81\r\nAuthorization: Basic y\r\nConnection: close\r\n\r\n");
        for (target, first) in [
            ("http://cam", "GET / HTTP/1.1\r\nHost: cam\r\n"),
            ("http://cam:80?x=1", "GET /?x=1 HTTP/1.1\r\nHost: cam\r\n"),
            ("http://cam:100443/x", "GET /x HTTP/1.1\r\nHost: cam\r\n"),
            ("http://[2001:db8::7]:108443/x", "GET /x HTTP/1.1\r\nHost: [2001:db8::7]:8443\r\n"),
        ] {
            assert!(request(target).starts_with(first), "{target}: {}", request(target));
        }
        let secure = |target: &str| Destination::of(target).map(|d| (d.port, d.secure));
        assert_eq!((secure("http://cam:65535/"), secure("http://cam:100001/"), secure("http://cam:165535/")), (Some((65535, false)), Some((1, true)), Some((65535, true))));
        for nonsense in ["cam:81", "/x", "http://", "http://:80/", "http://cam:65536/", "http://cam:165536/", "http://cam:-1/", "http://[::1]x/"] {
            assert!(Destination::of(nonsense).is_none(), "{nonsense}");
        }
    }

    #[test]
    fn https_is_hidden_from_ffmpeg_and_shown_to_people() {
        for (real, hidden) in [
            ("https://cam.example.com/x?a=https://b/", "http://cam.example.com:100443/x?a=https://b/"),
            ("https://u:p@ss@cam:8443", "http://u:p@ss@cam:108443"),
            ("https://[2001:db8::7]/x", "http://[2001:db8::7]:100443/x"),
            ("Location: https://cam/x", "Location: http://cam:100443/x"),
            (
                "#EXTM3U\r\n#EXT-X-KEY:METHOD=AES-128,URI=\"https://keys/k\"\r\nhttps://cdn:444/1.ts\r\nhttp://cdn/2.ts\nhttps://cdn/3.ts?u=1",
                "#EXTM3U\r\n#EXT-X-KEY:METHOD=AES-128,URI=\"http://keys:100443/k\"\r\nhttp://cdn:100444/1.ts\r\nhttp://cdn/2.ts\nhttp://cdn:100443/3.ts?u=1",
            ),
        ] {
            assert_eq!(hide_https(real), hidden);
            assert_eq!(show_https(hidden), real);
        }
        for same in ["", "https://", "https:///x", "https://cam:99999/x", "x.https://cam/", "http://cam/https://cam/", "ä https"] {
            assert_eq!(hide_https(same), same);
        }
        assert_eq!(show_https("Error when loading 'http://cam:108443/x': http://cam:81/y"), "Error when loading 'https://cam:8443/x': http://cam:81/y");
    }

    /// What ffmpeg gets of an answer that arrives in pieces of `n` bytes.
    async fn passed_on(answer: &str, n: usize) -> String {
        let (mut camera, mut here) = tokio::io::duplex(n);
        let bytes = answer.as_bytes().to_vec();
        let sends = tokio::spawn(async move { camera.write_all(&bytes).await });
        let mut out = Vec::new();
        let done = pass_on(&mut here, &mut out).await;
        drop(here);
        let _ = sends.await;
        done.map_or_else(|e| format!("{e}"), |()| String::from_utf8_lossy(&out).into_owned())
    }

    #[tokio::test]
    async fn answers_reach_ffmpeg_in_a_form_that_stays_in_the_gate() {
        let list = "#EXTM3U\nhttps://cdn/1.ts\n";
        let hidden = "#EXTM3U\nhttp://cdn:100443/1.ts\n";
        let whole = format!("HTTP/1.1 200 OK\r\nServer: x\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{hidden}", hidden.len());
        let chunks: String = list.split_inclusive('/').map(|part| format!("{:x};a=b\r\n{part}\r\n", part.len())).collect();
        for n in [1, 7, 4096] {
            for sent in [
                format!("HTTP/1.1 206 Partial Content\r\nServer: x\r\nContent-Range: bytes 0-9/10\r\nContent-Length: {}\r\n\r\n{list}and more", list.len()),
                format!("HTTP/1.0 200 OK\nServer: x\nconnection: keep-alive\n\n{list}"),
                format!("HTTP/1.1 200 OK\r\nServer: x\r\nTransfer-Encoding: Chunked\r\n\r\n{chunks}0\r\n\r\n"),
            ] {
                assert_eq!(passed_on(&sent, n).await, whole, "{n} bytes at a time of {sent:?}");
            }
            // Everything else goes through as it is.
            for (head, body) in [
                ("HTTP/1.1 200 OK\r\nContent-Type: image/jpeg\r\n", "https://cdn/1.ts"),
                ("HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n", "5\r\nabcde\r\n0\r\n\r\n"),
                ("HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n", "no chunks\r\n"),
                ("HTTP/1.1 200 OK\r\nContent-Length: 3\r\n", "abc"),
                ("HTTP/1.1 401 Unauthorized\r\nWWW-Authenticate: Digest realm=\"x\"\r\nContent-Length: 0\r\n", ""),
                ("HTTP/1.1 404 Not Found\r\n", "#EXTM3U\nhttps://cdn/1.ts\n"),
                ("ICY 200 OK\r\nicy-name: x\r\n", "abc"),
            ] {
                assert_eq!(passed_on(&format!("{head}\r\n{body}"), n).await, format!("{head}Connection: close\r\n\r\n{body}"));
            }
            let moved = passed_on("HTTP/1.1 302 Found\r\nlocation: https://cam/x\r\nContent-Length: 0\r\n\r\n", n).await;
            assert_eq!(moved, "HTTP/1.1 302 Found\r\nlocation: http://cam:100443/x\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
        }
        assert_eq!(passed_on(&format!("HTTP/1.1 200 OK\r\n\r\n#EXTM3U{}", "x".repeat(MAX_PLAYLIST)), 65_536).await, "unusable playlist");
        assert_eq!(passed_on(&"x".repeat(MAX_HEAD + 20_000), 4096).await, "incomplete head");
    }

    /// A camera in a test: answers every connection with `f` and counts them.
    struct Fake {
        address: SocketAddr,
        seen: Arc<Mutex<Vec<String>>>,
    }

    /// `answer(request number on this connection, request)`: what to send and whether to go on.
    async fn fake(ip: &str, answer: impl Fn(usize, &str) -> (Vec<u8>, bool) + Send + Sync + 'static) -> Fake {
        fake_with(ip, None, answer).await
    }

    /// A key and a certificate a camera has made itself; for this test only.
    fn certificate() -> tokio_rustls::TlsAcceptor {
        use rustls::pki_types::pem::PemObject;
        let key = rustls::pki_types::PrivateKeyDer::from_pem_slice(include_bytes!("../tests/camera-key.pem")).expect("key");
        let certificate = CertificateDer::from_pem_slice(include_bytes!("../tests/camera-certificate.pem")).expect("certificate");
        let config = rustls::ServerConfig::builder_with_provider(crypto());
        let config = config.with_safe_default_protocol_versions().expect("versions").with_no_client_auth();
        Arc::new(config.with_single_cert(vec![certificate], key).expect("fits")).into()
    }

    async fn fake_with(ip: &str, tls: Option<tokio_rustls::TlsAcceptor>, answer: impl Fn(usize, &str) -> (Vec<u8>, bool) + Send + Sync + 'static) -> Fake {
        let listener = TcpListener::bind((ip, 0)).await.expect("bind");
        let address = listener.local_addr().expect("address");
        let seen: Arc<Mutex<Vec<String>>> = Default::default();
        let (log, answer) = (seen.clone(), Arc::new(answer));
        tokio::spawn(async move {
            while let Ok((s, _)) = listener.accept().await {
                let (log, answer, tls) = (log.clone(), answer.clone(), tls.clone());
                tokio::spawn(async move {
                    let mut s: Box<dyn Stream> = match tls {
                        Some(tls) => match tls.accept(s).await {
                            Ok(s) => Box::new(s),
                            Err(_) => return,
                        },
                        None => Box::new(s),
                    };
                    let mut rest = Vec::new();
                    for n in 0.. {
                        let Ok((head, more)) = read_head(&mut s, rest).await else { return };
                        rest = more;
                        log.lock().push(head.clone());
                        let (bytes, more) = answer(n, &head);
                        if s.write_all(&bytes).await.is_err() || s.flush().await.is_err() || !more {
                            return;
                        }
                    }
                });
            }
        });
        Fake { address, seen }
    }

    /// Only 127.0.0.1 is allowed, so 127.0.0.2 stands for the operator's network.
    fn gate(url: &str) -> Gate {
        Gate::open(url, |ip| ip == IpAddr::from([127, 0, 0, 1])).expect("gate")
    }

    async fn say(gate: &Gate, text: &str) -> String {
        let mut s = TcpStream::connect(("127.0.0.1", gate.port)).await.expect("gate is open");
        s.write_all(text.as_bytes()).await.expect("send");
        let mut answer = Vec::new();
        let done = tokio::time::timeout(Duration::from_secs(5), s.read_to_end(&mut answer)).await;
        assert!(done.is_ok(), "the connection stays open after {answer:?}");
        String::from_utf8_lossy(&answer).into_owned()
    }

    fn ok(body: &str) -> (Vec<u8>, bool) {
        (format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n{body}", body.len()).into_bytes(), false)
    }

    #[tokio::test]
    async fn every_web_request_is_checked() {
        let outside = fake("127.0.0.1", |_, _| ok("picture")).await;
        let encrypted = fake_with("127.0.0.1", Some(certificate()), |_, _| ok("secret picture")).await;
        let inside = fake("127.0.0.2", |_, _| ok("secret")).await;
        let g = gate("http://cam.example.com/live");
        let get = |a: SocketAddr| format!("GET http://{a}/live?x=1 HTTP/1.1\r\nHost: {a}\r\nConnection: keep-alive\r\n\r\n");
        let get_https = |a: SocketAddr| format!("GET http://{}:{}/live HTTP/1.1\r\nHost: x\r\n\r\n", a.ip(), u32::from(a.port()) + SECURE);

        assert!(say(&g, &get(outside.address)).await.ends_with("picture"));
        assert!(outside.seen.lock()[0].starts_with(&format!("GET /live?x=1 HTTP/1.1\r\nHost: {}\r\n", outside.address)), "{:?}", outside.seen.lock());
        assert!(say(&g, &get_https(encrypted.address)).await.ends_with("\r\n\r\nsecret picture"));
        assert!(encrypted.seen.lock()[0].starts_with(&format!("GET /live HTTP/1.1\r\nHost: {}\r\n", encrypted.address)), "{:?}", encrypted.seen.lock());
        assert_eq!(g.explain("x http://cam:100443/"), "x https://cam/");
        for request in [get(inside.address), get_https(inside.address), get(inside.address).replace("127.0.0.2", "u:p@127.0.0.2")] {
            assert!(say(&g, &request).await.starts_with("HTTP/1.1 502 "), "{request}");
            assert_eq!(g.explain("x"), NOT_ALLOWED);
        }
        // A camera that does not know encryption.
        let plain = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let address = plain.local_addr().expect("address");
        tokio::spawn(async move {
            while let Ok((mut s, _)) = plain.accept().await {
                let _ = s.write_all(b"HTTP/1.1 400 Bad Request\r\n\r\n").await;
            }
        });
        assert!(say(&g, &get_https(address)).await.starts_with("HTTP/1.1 502 "));
        assert!(g.explain("x").starts_with(&format!("no encrypted connection to the camera at {address}: ")), "{}", g.explain("x"));
        assert!(say(&g, &get(outside.address)).await.ends_with("picture"));
        assert_eq!(g.explain("x"), "x", "the last connection was made");
        let connect = format!("CONNECT {} HTTP/1.1\r\n\r\n", outside.address);
        for nonsense in ["GET / HTTP/1.1\r\n\r\n", "CONNECT :99 HTTP/1.1\r\n\r\n", "\r\n\r\n", &connect] {
            assert!(say(&g, nonsense).await.starts_with("HTTP/1.1 400 "), "{nonsense:?}");
        }
        assert!(inside.seen.lock().is_empty(), "never contacted");

        // More connections than one camera may have wait until others end.
        let mut waiting = Vec::new();
        for _ in 0..MAX_CONNECTIONS {
            waiting.push(TcpStream::connect(("127.0.0.1", g.port)).await.expect("gate is open"));
        }
        let late = get(outside.address);
        let (_, answer) = tokio::join!(
            async {
                tokio::time::sleep(Duration::from_millis(200)).await;
                waiting.clear();
            },
            say(&g, &late)
        );
        assert!(answer.ends_with("picture"), "{answer}");

        let port = g.port;
        drop(g);
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert!(TcpStream::connect(("127.0.0.1", port)).await.is_err(), "closed with the camera");
    }

    #[tokio::test]
    async fn rtsp_cameras_cannot_send_the_server_on() {
        let answer = |n: usize, head: &str| match n {
            0 => (b"RTSP/1.0 200 OK\r\nCSeq: 1\r\nContent-Location: rtsp://x/\r\n\r\n".to_vec(), true),
            _ if head.starts_with("PLAY ") => (b"RTSP/1.0 200 OK\r\n\r\n$\x00\x00\x0c\nLocation: xx".to_vec(), false),
            _ => (b"RTSP/1.0 302 Moved\r\nCSeq: 2\r\nLocation: rtsp://127.0.0.2/\r\n\r\n".to_vec(), false),
        };
        let camera = fake("127.0.0.1", answer).await;
        let g = gate(&format!("rtsp://user:pw@{}/live", camera.address));
        let mut cfg = CameraConfig { url: format!("RTSP://user:p@w@{}/live?a=b@c", camera.address), rtsp_transport: "udp".into(), ..Default::default() };
        g.apply(&mut cfg);
        assert_eq!(cfg.url, format!("rtsp://user:p@w@127.0.0.1:{}/live?a=b@c", g.port));
        assert_eq!((cfg.rtsp_transport.as_str(), cfg.http_proxy.as_deref()), ("tcp", None));

        let redirected = say(&g, "OPTIONS x RTSP/1.0\r\n\r\nDESCRIBE x RTSP/1.0\r\n\r\n").await;
        assert!(!redirected.contains("302"), "{redirected}");
        assert_eq!(g.explain("x"), SENT_ON);
        let playing = say(&g, "OPTIONS x RTSP/1.0\r\n\r\nPLAY x RTSP/1.0\r\n\r\n").await;
        assert!(playing.contains("Content-Location") && playing.contains("\nLocation: xx"), "video may hold anything: {playing}");
        assert_eq!(g.explain(&format!("tcp://127.0.0.1:{}: end", g.port)), format!("tcp://{}: end", camera.address));

        // The word in a user name, as an older ffmpeg would send it, is no `PLAY`.
        let tricked = say(&g, "OPTIONS x RTSP/1.0\r\n\r\nDESCRIBE x RTSP/1.0\r\nAuthorization: Digest username=\"a\nplay b\"\r\n\r\n").await;
        assert!(!tricked.contains("302"), "{tricked}");

        let nobody = gate("rtsp://127.0.0.2/live");
        assert_eq!(say(&nobody, "OPTIONS x RTSP/1.0\r\n\r\n").await, "");
        assert_eq!(nobody.explain("x"), NOT_ALLOWED);
    }

    // ---- with ffmpeg itself, where it is installed ------------------------------------

    fn ffmpeg(args: &[&str]) -> Option<Vec<u8>> {
        let out = std::process::Command::new("ffmpeg").args(["-hide_banner", "-loglevel", "error"]).args(args).output().ok()?;
        Some(out.stdout).filter(|o| !o.is_empty())
    }

    /// The picture size ffmpeg gets from a camera through a gate, or its error.
    async fn grab(url: String) -> Result<(u32, u32), String> {
        let g = gate(&url);
        let mut cfg = CameraConfig { url, ..Default::default() };
        g.apply(&mut cfg);
        let got = tokio::task::spawn_blocking(move || anpr_camera::grab_frame(&cfg, 10_000)).await.expect("no panic");
        got.map(|f| (f.width, f.height)).map_err(|e| g.explain(&format!("{e:#}")))
    }

    fn web(kind: &str, body: &[u8]) -> (Vec<u8>, bool) {
        let head = format!("HTTP/1.1 200 OK\r\nContent-Type: {kind}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", body.len());
        ([head.as_bytes(), body].concat(), false)
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn ffmpeg_plays_through_the_gate_and_never_around_it() {
        // Longer than the part ffmpeg drops while it finds out what a stream contains.
        let source = ["-f", "lavfi", "-i", "testsrc=size=320x240:rate=10", "-t", "15"];
        let Some(jpeg) = ffmpeg(&[&source[..], &["-frames:v", "1", "-f", "mjpeg", "pipe:1"]].concat()) else {
            eprintln!("skipped: no ffmpeg here");
            return;
        };
        let ts = ffmpeg(&[&source[..], &["-c:v", "mpeg2video", "-f", "mpegts", "pipe:1"]].concat()).expect("a video");

        let inside = fake("127.0.0.2", |_, _| ok("secret")).await;
        let secret = inside.address;
        let (video, segment) = (ts.clone(), ts.clone());
        // Behind https: the segments, and a playlist in chunks that names them in full.
        let encrypted = fake_with("127.0.0.1", Some(certificate()), move |_, head| {
            let host = head.lines().find_map(|l| l.strip_prefix("Host: ")).unwrap_or_default();
            if head.starts_with("GET /part.ts") {
                return web("video/mp2t", &segment);
            }
            let list = format!("#EXTM3U\n#EXT-X-TARGETDURATION:15\n#EXTINF:15,\nhttps://{host}/part.ts\n#EXT-X-ENDLIST\n");
            (format!("HTTP/1.1 200 OK\r\nContent-Type: application/x-mpegURL\r\nTransfer-Encoding: chunked\r\n\r\n9\r\n{}\r\n{:x}\r\n{}\r\n0\r\n\r\n", &list[..9], list.len() - 9, &list[9..]).into_bytes(), false)
        })
        .await;
        let https = encrypted.address;
        let outside = fake("127.0.0.1", move |_, head| {
            let path = head.split(' ').nth(1).unwrap_or_default();
            let part = [b"--b\r\nContent-Type: image/jpeg\r\n\r\n", jpeg.as_slice(), b"\r\n"].concat();
            let list = |segment: &str| web("application/vnd.apple.mpegurl", format!("#EXTM3U\n#EXT-X-TARGETDURATION:2\n#EXTINF:2,\n{segment}\n#EXT-X-ENDLIST\n").as_bytes());
            match path {
                "/live" => web("multipart/x-mixed-replace; boundary=b", &part.repeat(20)),
                "/good.m3u8" => list("part.ts"),
                "/part.ts" => web("video/mp2t", &video),
                "/bad.m3u8" => list(&format!("http://{secret}/part.ts")),
                // The ways past the gate that ffmpeg has for a playlist.
                "/proxy.m3u8" => list(&format!("httpproxy://{secret}/part.ts")),
                "/tcp.m3u8" => list(&format!("tcp://{secret}")),
                "/key.m3u8" => list(&format!("part.ts\n#EXT-X-KEY:METHOD=AES-128,URI=\"httpproxy://{secret}/k\"\n#EXTINF:2,\npart.ts")),
                "/variant.m3u8" => web("application/vnd.apple.mpegurl", format!("#EXTM3U\n#EXT-X-STREAM-INF:BANDWIDTH=1\nhttpproxy://{secret}/a.m3u8\n").as_bytes()),
                "/files" => web("text/plain", b"ffconcat version 1.0\nfile part.ts\n"),
                // Most cameras want the password this way; it is valid for one path only.
                "/digest" if head.contains("username=\"user\"") && head.contains("uri=\"/digest\"") => web("video/mp2t", &video),
                "/digest" => (b"HTTP/1.1 401 Unauthorized\r\nWWW-Authenticate: Digest realm=\"cam\", nonce=\"1\", qop=\"auth\"\r\nContent-Length: 0\r\n\r\n".to_vec(), false),
                // Ten qualities, as transcoders make them.
                "/many.m3u8" => {
                    let one = |n: usize| format!("#EXT-X-STREAM-INF:BANDWIDTH={n}00000,RESOLUTION=320x240\ngood.m3u8?{n}\n");
                    web("application/vnd.apple.mpegurl", format!("#EXTM3U\n{}", (1..=10).map(one).collect::<String>()).as_bytes())
                }
                p if p.starts_with("/good.m3u8?") => list("part.ts?a"),
                "/part.ts?a" => web("video/mp2t", &video),
                "/https" => (format!("HTTP/1.1 301 Moved\r\nLocation: https://{https}/list.m3u8\r\nContent-Length: 0\r\n\r\n").into_bytes(), false),
                _ => (format!("HTTP/1.1 302 Found\r\nLocation: http://{secret}/live\r\nContent-Length: 0\r\n\r\n").into_bytes(), false),
            }
        })
        .await;
        let at = |path: &str| format!("http://{}{path}", outside.address);
        let (live, good, moved, bad) = tokio::join!(grab(at("/live")), grab(at("/good.m3u8")), grab(at("/moved")), grab(at("/bad.m3u8")));
        assert_eq!((live, good), (Ok((320, 240)), Ok((320, 240))));
        assert_eq!((moved, bad), (Err(NOT_ALLOWED.into()), Err(NOT_ALLOWED.into())));
        let (own, sent_on, many) = tokio::join!(grab(format!("HTTPS://user:pw@{https}/list.m3u8")), grab(at("/https")), grab(at("/many.m3u8")));
        assert_eq!((own, sent_on, many), (Ok((320, 240)), Ok((320, 240)), Ok((320, 240))));
        assert_eq!(grab(at("/files")).await, Err(NO_VIDEO.into()));
        assert_eq!(grab(at("/digest").replace("://", "://user:p%40ss@")).await, Ok((320, 240)));
        for path in ["/proxy.m3u8", "/tcp.m3u8", "/key.m3u8", "/variant.m3u8"] {
            let got = grab(at(path)).await;
            assert!(inside.seen.lock().is_empty(), "{path} leads past the gate: {got:?}");
        }

        // An RTSP camera: the video as MPEG-TS in RTP packets on the same connection.
        let answer = move |_: usize, head: &str| {
            let word = |name: &str| head.lines().find_map(|l| l.strip_prefix(name)).unwrap_or_default().trim().to_string();
            let done = |extra: &str, body: &[u8]| {
                let head = format!("RTSP/1.0 200 OK\r\nCSeq: {}\r\n{extra}\r\n", word("CSeq:"));
                ([head.as_bytes(), body].concat(), true)
            };
            match head.split(' ').next().unwrap_or_default() {
                "DESCRIBE" if head.contains("/moved") => (format!("RTSP/1.0 302 Found\r\nCSeq: {}\r\nLocation: rtsp://{secret}/live\r\n\r\n", word("CSeq:")).into_bytes(), true),
                "DESCRIBE" => {
                    let sdp = "v=0\r\no=- 0 0 IN IP4 0.0.0.0\r\ns=test\r\nt=0 0\r\nm=video 0 RTP/AVP 33\r\na=control:track1\r\n";
                    done(&format!("Content-Type: application/sdp\r\nContent-Length: {}\r\n", sdp.len()), sdp.as_bytes())
                }
                "SETUP" => done("Session: 7\r\nTransport: RTP/AVP/TCP;unicast;interleaved=0-1\r\n", b""),
                "PLAY" => {
                    let packets = ts.chunks(7 * 188).enumerate().flat_map(|(n, chunk)| {
                        let n = u16::try_from(n).unwrap_or(0);
                        let rtp = [&[0x80, 33][..], &n.to_be_bytes(), &(u32::from(n) * 900).to_be_bytes(), &7u32.to_be_bytes(), chunk].concat();
                        [&[b'$', 0][..], &u16::try_from(rtp.len()).unwrap_or(0).to_be_bytes(), &rtp].concat()
                    });
                    done("Session: 7\r\n", &packets.collect::<Vec<u8>>())
                }
                _ => done("Public: OPTIONS, DESCRIBE, SETUP, PLAY, TEARDOWN\r\n", b""),
            }
        };
        let camera = fake("127.0.0.1", answer).await;
        let at = |path: &str| format!("rtsp://user:pw@{}{path}", camera.address);
        let (live, moved) = tokio::join!(grab(at("/live")), grab(at("/moved")));
        assert_eq!((live, moved), (Ok((320, 240)), Err(SENT_ON.into())));
        assert!(inside.seen.lock().is_empty(), "never contacted: {:?}", inside.seen.lock());
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_running_playlist_is_read_again_and_again() {
        let source = ["-f", "lavfi", "-i", "testsrc=size=320x240:rate=10", "-t", "1", "-c:v", "mpeg2video", "-f", "mpegts", "pipe:1"];
        let Some(part) = ffmpeg(&source) else { return };
        let started = std::time::Instant::now();
        let server = fake_with("127.0.0.1", Some(certificate()), move |_, head| {
            if head.starts_with("GET /part") {
                return web("video/mp2t", &part);
            }
            let first = started.elapsed().as_secs();
            let parts: String = (first..first + 4).map(|n| format!("#EXT-X-DISCONTINUITY\n#EXTINF:1,\n/part{n}.ts\n")).collect();
            web("application/vnd.apple.mpegurl", format!("#EXTM3U\n#EXT-X-TARGETDURATION:1\n#EXT-X-MEDIA-SEQUENCE:{first}\n{parts}").as_bytes())
        })
        .await;
        let mut cfg = CameraConfig { id: "running".into(), url: format!("https://{}/live.m3u8", server.address), ..Default::default() };
        let g = gate(&cfg.url);
        g.apply(&mut cfg);
        let frames = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let count = frames.clone();
        let camera = anpr_camera::CameraHandle::start(cfg, move |_| {
            count.fetch_add(1, Ordering::Relaxed);
        })
        .expect("starts");
        tokio::time::sleep(Duration::from_secs(8)).await;
        let status = camera.status();
        tokio::task::spawn_blocking(move || camera.stop()).await.expect("stops");
        let lists = server.seen.lock().iter().filter(|r| r.starts_with("GET /live.m3u8")).count();
        let frames = frames.load(Ordering::Relaxed);
        assert!(lists >= 4 && frames >= 15 && status.last_error.is_none() && status.reconnects == 0, "{lists} playlists, {frames} pictures, {status:?}");
    }
}
