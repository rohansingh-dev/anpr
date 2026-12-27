//! Which network addresses a customer-supplied URL may lead to.

use std::net::{IpAddr, SocketAddr};

use reqwest::dns::{Addrs, Name, Resolve, Resolving};

use crate::model::Reach;

/// Whether an address may be contacted under `reach`. An IPv4 address mapped into IPv6
/// (`::ffff:10.0.0.1`) counts as the IPv4 address.
pub fn address_allowed(ip: IpAddr, reach: Reach) -> bool {
    let ip = match ip {
        IpAddr::V6(v6) => v6.to_ipv4_mapped().map_or(ip, IpAddr::V4),
        IpAddr::V4(_) => ip,
    };
    match reach {
        Reach::Any => true,
        Reach::Lan => !is_local(ip),
        Reach::Public => !is_local(ip) && !is_private(ip),
    }
}

/// Resolver of the webhook client for one [`Reach`]: hands out allowed addresses only and
/// fails when a name has none. The client connects to exactly the addresses returned here,
/// so an answer that changes between a check and the connection cannot get around it.
/// Literal addresses never come this way ([`literal_address`] checks those).
pub(crate) struct ReachResolver(pub(crate) Reach);

impl Resolve for ReachResolver {
    fn resolve(&self, name: Name) -> Resolving {
        let reach = self.0;
        Box::pin(async move {
            // Port 0: the client puts in the port of the URL or the scheme's default.
            let found: Vec<SocketAddr> = tokio::net::lookup_host((name.as_str(), 0)).await?.collect();
            let allowed: Vec<SocketAddr> = found.into_iter().filter(|a| address_allowed(a.ip(), reach)).collect();
            if allowed.is_empty() {
                return Err(format!("host '{}' leads to no address this webhook may use", name.as_str()).into());
            }
            Ok(Box::new(allowed.into_iter()) as Addrs)
        })
    }
}

/// The address in the host part of `url` when it is written as an address, not as a name.
/// Parsing the URL has already turned forms like `http://0x7f.1/` into `127.0.0.1`.
pub(crate) fn literal_address(url: &reqwest::Url) -> Option<IpAddr> {
    let host = url.host_str()?;
    host.strip_prefix('[').and_then(|h| h.strip_suffix(']')).unwrap_or(host).parse().ok()
}

/// This machine, its direct link, or not a single host at all.
fn is_local(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v) => {
            v.is_loopback() || v.is_link_local() || v.is_unspecified() || v.is_broadcast() || v.is_multicast() || v.octets()[0] == 0
        }
        IpAddr::V6(v) => v.is_loopback() || v.is_unspecified() || v.is_multicast() || (v.segments()[0] & 0xffc0) == 0xfe80,
    }
}

/// Private, shared, documentation and other ranges that are not on the public internet.
fn is_private(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v) => {
            let o = v.octets();
            v.is_private()
                || v.is_documentation()
                || (o[0] == 100 && (o[1] & 0xc0) == 64) // 100.64.0.0/10, carrier NAT
                || (o[0] == 198 && (o[1] & 0xfe) == 18) // 198.18.0.0/15, benchmarks
                || o[0] >= 240 // reserved
        }
        IpAddr::V6(v) => {
            let s = v.segments();
            (s[0] & 0xfe00) == 0xfc00 // fc00::/7, unique local
                || (s[0] == 0x2001 && s[1] == 0x0db8) // documentation
                || (s[0] == 0x64 && s[1] == 0xff9b) // NAT64: leads to an embedded IPv4 address
                || s[0] == 0x2002 // 6to4: likewise
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn allowed(ip: &str, reach: Reach) -> bool {
        address_allowed(ip.parse().expect("address"), reach)
    }

    #[test]
    fn reach_decides_which_addresses_are_allowed() {
        for ip in ["127.0.0.1", "169.254.169.254", "0.0.0.0", "0.1.2.3", "255.255.255.255", "224.0.0.1", "::1", "::", "fe80::1", "ff02::1", "::ffff:127.0.0.1"] {
            assert!(!allowed(ip, Reach::Public) && !allowed(ip, Reach::Lan) && allowed(ip, Reach::Any), "{ip}");
        }
        for ip in ["10.1.2.3", "172.16.0.9", "192.168.1.20", "100.64.0.1", "198.18.0.1", "192.0.2.5", "240.0.0.1", "fd00::5", "2001:db8::1", "64:ff9b::a00:1", "2002:a00:1::", "::ffff:10.0.0.1"] {
            assert!(!allowed(ip, Reach::Public) && allowed(ip, Reach::Lan), "{ip}");
        }
        for ip in ["8.8.8.8", "103.21.244.1", "2606:4700::1111"] {
            assert!(allowed(ip, Reach::Public) && allowed(ip, Reach::Lan), "{ip}");
        }
    }

    #[test]
    fn literal_addresses_are_found_in_every_spelling() {
        let literal = |url: &str| literal_address(&reqwest::Url::parse(url).expect("url")).map(|ip| ip.to_string());
        for url in ["http://127.0.0.1/x", "http://2130706433", "http://0x7f.1/", "http://0177.0.0.1:81/", "http://127.0.0.1./"] {
            assert_eq!(literal(url).as_deref(), Some("127.0.0.1"), "{url}");
        }
        assert_eq!(literal("https://[::1]:8443/x").as_deref(), Some("::1"));
        assert_eq!(literal("https://hooks.example.com/"), None);
    }

    #[tokio::test]
    async fn the_resolver_returns_allowed_addresses_only() {
        let lookup = |reach| ReachResolver(reach).resolve("localhost".parse().expect("name"));
        assert!(lookup(Reach::Any).await.is_ok_and(|mut a| a.all(|a| a.ip().is_loopback())));
        for reach in [Reach::Lan, Reach::Public] {
            let error = lookup(reach).await.err().expect("refused").to_string();
            assert_eq!(error, "host 'localhost' leads to no address this webhook may use");
        }
    }
}
