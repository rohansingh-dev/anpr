//! Who is connected and what they called lately, for the Connections page. In memory only.

use std::collections::{HashMap, VecDeque};
use std::net::IpAddr;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use parking_lot::Mutex;
use serde::Serialize;
use serde_json::{Value, json};

/// Calls kept in the log.
const KEEP_CALLS: usize = 2_000;
/// A client is listed this long after its last call.
const CLIENT_TTL_MS: i64 = 15 * 60_000;
/// Most clients remembered (wrong keys from many addresses must not fill the memory).
const MAX_CLIENTS: usize = 1_000;
/// Longest program name and path kept.
const MAX_TEXT: usize = 160;

/// One finished call.
#[derive(Debug, Clone, Serialize)]
pub struct Call {
    pub ts_ms: i64,
    /// Company id; `None` for the operator and for refused keys.
    pub company: Option<String>,
    /// Name of the key; `None` for the operator and for refused keys.
    pub key: Option<String>,
    pub ip: String,
    pub method: String,
    pub path: String,
    pub status: u16,
    pub ms: u64,
    pub bytes_in: u64,
    pub images: u32,
    pub plates: u32,
    pub error: Option<&'static str>,
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct ClientId {
    company: Option<String>,
    key: Option<String>,
    ip: IpAddr,
    /// A key that was not accepted (then `company` and `key` are empty).
    refused: bool,
}

struct Client {
    company_name: Option<String>,
    agent: String,
    first_ms: i64,
    last_ms: i64,
    requests: u64,
    errors: u64,
    last_error: Option<&'static str>,
    /// Calls per 10 seconds: `(number of the slot, calls)`.
    slots: [(i64, u32); 6],
    streams: Arc<AtomicU32>,
}

impl Client {
    fn hit(&mut self, now: i64) {
        let slot = now / 10_000;
        let s = &mut self.slots[usize::try_from(slot.rem_euclid(6)).unwrap_or(0)];
        if s.0 != slot {
            *s = (slot, 0);
        }
        s.1 += 1;
    }

    fn last_minute(&self, now: i64) -> u32 {
        let slot = now / 10_000;
        self.slots.iter().filter(|(n, _)| *n > slot - 6).map(|(_, c)| c).sum()
    }
}

/// Who made a call.
pub struct Who {
    pub company: Option<String>,
    pub company_name: Option<String>,
    pub key: Option<String>,
    pub refused: bool,
    pub ip: IpAddr,
    pub agent: String,
}

/// A client that has just called.
pub struct Arrived {
    /// Counts its open streams.
    pub streams: Arc<AtomicU32>,
    /// Its calls in the last minute, this one included.
    pub last_minute: u32,
}

#[derive(Default)]
pub struct Calls {
    ring: Mutex<VecDeque<Call>>,
    clients: Mutex<HashMap<ClientId, Client>>,
}

fn cut(s: &str) -> String {
    s.chars().filter(|c| !c.is_control()).take(MAX_TEXT).collect()
}

impl Calls {
    /// Notes that a client calls; it is added when it is new.
    pub fn arrive(&self, who: &Who) -> Arrived {
        let now = chrono::Utc::now().timestamp_millis();
        let id = ClientId { company: who.company.clone(), key: who.key.clone(), ip: who.ip, refused: who.refused };
        let mut clients = self.clients.lock();
        if !clients.contains_key(&id) && clients.len() >= MAX_CLIENTS {
            clients.retain(|_, c| now - c.last_ms < CLIENT_TTL_MS || c.streams.load(Ordering::Relaxed) > 0);
            if clients.len() >= MAX_CLIENTS {
                // Still full: forget the one that has been quiet the longest.
                if let Some(oldest) = clients.iter().min_by_key(|(_, c)| c.last_ms).map(|(k, _)| k.clone()) {
                    clients.remove(&oldest);
                }
            }
        }
        let c = clients.entry(id).or_insert_with(|| Client {
            company_name: who.company_name.clone(),
            agent: String::new(),
            first_ms: now,
            last_ms: now,
            requests: 0,
            errors: 0,
            last_error: None,
            slots: [(0, 0); 6],
            streams: Default::default(),
        });
        c.company_name.clone_from(&who.company_name);
        c.agent = cut(&who.agent);
        c.last_ms = now;
        c.requests += 1;
        c.hit(now);
        Arrived { streams: c.streams.clone(), last_minute: c.last_minute(now) }
    }

    /// Notes the outcome of a call; `log` also keeps it in the list of calls.
    pub fn finish(&self, who: &Who, mut call: Call, log: bool) {
        if let Some(error) = call.error {
            let id = ClientId { company: who.company.clone(), key: who.key.clone(), ip: who.ip, refused: who.refused };
            if let Some(c) = self.clients.lock().get_mut(&id) {
                c.errors += 1;
                c.last_error = Some(error);
            }
        }
        if !log {
            return;
        }
        call.path = cut(&call.path);
        let mut ring = self.ring.lock();
        if ring.len() >= KEEP_CALLS {
            ring.pop_front();
        }
        ring.push_back(call);
    }

    /// Clients seen in the last 15 minutes or with an open stream, latest first.
    pub fn clients(&self) -> Vec<Value> {
        let now = chrono::Utc::now().timestamp_millis();
        let mut clients = self.clients.lock();
        clients.retain(|_, c| now - c.last_ms < CLIENT_TTL_MS || c.streams.load(Ordering::Relaxed) > 0);
        let mut list: Vec<(&ClientId, &Client)> = clients.iter().collect();
        list.sort_by_key(|(_, c)| std::cmp::Reverse(c.last_ms));
        list.into_iter()
            .map(|(id, c)| {
                json!({
                    "company": id.company, "company_name": c.company_name, "key": id.key, "refused": id.refused,
                    "ip": id.ip.to_string(), "agent": c.agent, "first_seen_ms": c.first_ms, "last_seen_ms": c.last_ms,
                    "requests": c.requests, "last_minute": c.last_minute(now), "errors": c.errors,
                    "last_error": c.last_error, "open_streams": c.streams.load(Ordering::Relaxed),
                })
            })
            .collect()
    }

    /// The latest calls, newest first.
    pub fn recent(&self, company: Option<&str>, errors_only: bool, limit: usize) -> Vec<Call> {
        self.ring
            .lock()
            .iter()
            .rev()
            .filter(|c| company.is_none_or(|id| c.company.as_deref() == Some(id)) && (!errors_only || c.error.is_some() || c.status >= 400))
            .take(limit)
            .cloned()
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn who(company: Option<&str>, ip: &str, refused: bool) -> Who {
        Who {
            company: company.map(String::from),
            company_name: company.map(str::to_uppercase),
            key: company.map(|_| "Main".into()),
            refused,
            ip: ip.parse().unwrap(),
            agent: "test\r\n/1".into(),
        }
    }

    fn call(company: Option<&str>, status: u16, error: Option<&'static str>) -> Call {
        Call { ts_ms: 1, company: company.map(String::from), key: None, ip: "::1".into(), method: "GET".into(), path: "/v1/me".into(), status, ms: 1, bytes_in: 0, images: 0, plates: 0, error }
    }

    #[test]
    fn clients_and_calls_are_kept_apart() {
        let calls = Calls::default();
        let (acme, bad) = (who(Some("acme"), "10.0.0.5", false), who(None, "10.0.0.9", true));
        assert_eq!(calls.arrive(&acme).last_minute, 1);
        assert_eq!(calls.arrive(&acme).last_minute, 2);
        calls.finish(&acme, call(Some("acme"), 200, None), true);
        calls.arrive(&bad);
        calls.finish(&bad, call(None, 401, Some("unauthorized")), true);
        let list = calls.clients();
        assert_eq!(list.len(), 2);
        let a = list.iter().find(|c| c["company"] == "acme").unwrap();
        assert_eq!((a["requests"].as_u64(), a["last_minute"].as_u64(), a["agent"].as_str()), (Some(2), Some(2), Some("test/1")));
        let b = list.iter().find(|c| c["refused"] == true).unwrap();
        assert_eq!((b["errors"].as_u64(), b["last_error"].as_str()), (Some(1), Some("unauthorized")));
        assert_eq!(calls.recent(None, false, 10).len(), 2);
        assert_eq!(calls.recent(Some("acme"), false, 10).len(), 1);
        assert_eq!(calls.recent(None, true, 10)[0].status, 401);
    }

    #[test]
    fn memory_stays_bounded() {
        let calls = Calls::default();
        for i in 0..(MAX_CLIENTS as u32 + 50) {
            let w = Who { ip: std::net::Ipv4Addr::from(i).into(), ..who(None, "::1", true) };
            calls.arrive(&w);
            calls.finish(&w, call(None, 401, Some("unauthorized")), true);
        }
        for _ in 0..KEEP_CALLS {
            calls.finish(&who(None, "::1", true), call(None, 401, None), true);
        }
        assert!(calls.clients.lock().len() <= MAX_CLIENTS);
        assert_eq!(calls.ring.lock().len(), KEEP_CALLS);
    }
}
