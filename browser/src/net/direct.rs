//! The native route: TCP connections straight from this computer.
//!
//! Pages must not reach this computer or its local network, so every connection resolves the
//! host again, checks each resolved address with the relay's address policy, and connects only
//! to an address that passed. A name that later resolves to a private address (DNS rebinding) is
//! refused on that connection.

use std::net::{IpAddr, SocketAddr};
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

// The relay's list of addresses that are not public unicast destinations (one copy of the rules).
#[path = "../../relay/src/policy.rs"]
#[allow(dead_code)]
mod relay_policy;

pub use relay_policy::is_forbidden;

/// Which addresses connections may use.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Policy {
    allow_private: bool,
}

impl Policy {
    /// Public unicast addresses only. The default, and the only choice the shell offers.
    pub fn public() -> Self {
        Policy { allow_private: false }
    }

    /// Also allow loopback and private addresses, so tests can use a local server. It exists only
    /// in the crate's own test build.
    #[cfg(test)]
    pub fn allow_private_for_tests() -> Self {
        Policy { allow_private: true }
    }
}

/// The resolved addresses a connection may use, in resolver order.
pub fn allowed(host: &str, addrs: impl IntoIterator<Item = SocketAddr>, policy: Policy) -> Result<Vec<SocketAddr>, String> {
    let mut any = false;
    let ok: Vec<SocketAddr> = addrs
        .into_iter()
        .inspect(|_| any = true)
        .filter(|a| policy.allow_private || !(is_forbidden(a.ip()) || is_own_address(a.ip())))
        .collect();
    match (ok.is_empty(), any) {
        (false, _) => Ok(ok),
        (true, true) => Err(format!("{host} is a private or local address")),
        (true, false) => Err(format!("{host} was not found")),
    }
}

/// Whether `ip` belongs to this computer, so binding a socket to it works. Pages must not reach
/// services here through the computer's own public address either.
fn is_own_address(ip: IpAddr) -> bool {
    std::net::UdpSocket::bind(SocketAddr::new(ip, 0)).is_ok()
}

/// Resolve a URL host (`example.com`, `93.184.215.14` or `[2606:4700::1111]`) with the system
/// resolver. IP literals are used as they are.
pub async fn resolve(host: &str, port: u16) -> Result<Vec<SocketAddr>, String> {
    let bare = host.strip_prefix('[').and_then(|h| h.strip_suffix(']')).unwrap_or(host);
    if let Ok(ip) = bare.parse::<IpAddr>() {
        return Ok(vec![SocketAddr::new(ip, port)]);
    }
    match tokio::net::lookup_host((bare, port)).await {
        Ok(addrs) => Ok(addrs.collect()),
        Err(_) => Err(format!("{host} was not found")),
    }
}

pub struct TcpConn(TcpStream);

/// Resolve, check and connect, trying each allowed address in turn.
pub async fn connect(host: &str, port: u16, policy: Policy) -> Result<TcpConn, String> {
    let addrs = allowed(host, resolve(host, port).await?, policy)?;
    let last = addrs.len() - 1;
    for (i, addr) in addrs.into_iter().enumerate() {
        // A short wait per address while others remain (an unreachable IPv6 route, say).
        let wait = Duration::from_secs(if i < last { 4 } else { 10 });
        if let Ok(Ok(stream)) = tokio::time::timeout(wait, TcpStream::connect(addr)).await {
            let _ = stream.set_nodelay(true);
            return Ok(TcpConn(stream));
        }
    }
    Err(format!("Could not connect to {host}"))
}

impl TcpConn {
    pub async fn read(&mut self) -> Result<Option<Vec<u8>>, String> {
        let mut buf = vec![0u8; 32 * 1024];
        match self.0.read(&mut buf).await {
            Ok(0) => Ok(None),
            Ok(n) => {
                buf.truncate(n);
                Ok(Some(buf))
            }
            Err(e) => Err(format!("The connection failed ({e})")),
        }
    }

    pub async fn write(&mut self, data: &[u8]) -> Result<(), String> {
        self.0.write_all(data).await.map_err(|e| format!("The connection failed ({e})"))
    }
}

/// A future that resolves after `ms` milliseconds.
pub async fn sleep(ms: i32) {
    tokio::time::sleep(Duration::from_millis(ms.max(0) as u64)).await
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sa(s: &str) -> SocketAddr {
        s.parse().unwrap()
    }

    /// The address a URL's host resolves to without DNS (IP literals in every spelling the URL
    /// parser accepts), checked with the public policy.
    fn literal_refused(url: &str) -> bool {
        let url = url::Url::parse(url).unwrap();
        let host = url.host_str().unwrap().to_string();
        let addrs = futures::executor::block_on(resolve(&host, 443)).unwrap();
        allowed(&host, addrs, Policy::public()).is_err()
    }

    #[test]
    fn refuses_private_loopback_and_link_local_addresses() {
        for a in ["127.0.0.1:443", "10.0.0.8:443", "172.16.5.4:443", "192.168.1.1:80", "169.254.169.254:80", "100.64.0.1:443", "0.0.0.0:443"] {
            assert!(allowed("h.test", [sa(a)], Policy::public()).is_err(), "{a} should be refused");
        }
        for a in ["[::1]:443", "[fe80::1]:443", "[fd00::1]:443", "[::ffff:127.0.0.1]:443", "[::ffff:10.1.2.3]:443", "[64:ff9b::7f00:1]:443", "[2002:c0a8:101::1]:443", "[::]:443", "[::ffff:0:7f00:1]:443", "[64:ff9b:1::808:808]:443"] {
            assert!(allowed("h.test", [sa(a)], Policy::public()).is_err(), "{a} should be refused");
        }
        for a in ["93.184.215.14:443", "[2606:4700:4700::1111]:443", "[::ffff:8.8.8.8]:443"] {
            assert_eq!(allowed("h.test", [sa(a)], Policy::public()).unwrap(), vec![sa(a)]);
        }
        assert_eq!(allowed("h.test", [sa("127.0.0.1:8080")], Policy::allow_private_for_tests()).unwrap(), vec![sa("127.0.0.1:8080")]);
    }

    #[test]
    fn refuses_this_computers_own_addresses() {
        // The address this computer would send from, found without sending anything.
        let own = |target: &str| {
            let any = if target.starts_with('[') { "[::]:0" } else { "0.0.0.0:0" };
            let socket = std::net::UdpSocket::bind(any).ok()?;
            socket.connect(target).ok()?;
            socket.local_addr().ok().map(|a| a.ip())
        };
        assert!(!is_own_address("93.184.215.14".parse().unwrap()));
        if let Some(v4) = own("93.184.215.14:443") {
            assert!(is_own_address(v4));
            assert!(allowed("h.test", [SocketAddr::new(v4, 443)], Policy::public()).is_err());
        }
        // A global IPv6 address is public by its range, so only this check stops it.
        if let Some(v6) = own("[2606:4700:4700::1111]:443").filter(|ip| !is_forbidden(*ip)) {
            assert_eq!(allowed("h.test", [SocketAddr::new(v6, 443)], Policy::public()), Err("h.test is a private or local address".to_string()));
        }
    }

    #[test]
    fn refuses_every_spelling_of_a_loopback_url_host() {
        for url in [
            "https://127.0.0.1/", "https://127.1/", "https://0x7f.1/", "https://2130706433/", "https://017700000001/", "https://0/",
            "https://[::1]/", "https://[0:0:0:0:0:0:0:1]/", "https://[::ffff:127.0.0.1]/", "https://[::ffff:7f00:1]/", "https://[::127.0.0.1]/",
            "https://[fe80::1]/", "https://[64:ff9b::a9fe:a9fe]/", "https://169.254.169.254/", "https://[::ffff:0:7f00:1]/",
            "https://[64:ff9b:1::7f00:1]/",
        ] {
            assert!(literal_refused(url), "{url} should be refused");
        }
        assert!(!literal_refused("https://93.184.215.14/"));
        assert!(!literal_refused("https://[2606:4700:4700::1111]/"));
    }

    #[test]
    fn a_name_that_rebinds_to_a_private_address_is_refused_on_the_next_connection() {
        // Each connection resolves again and checks the fresh answer: the first answer is public,
        // the attacker's DNS then answers with loopback, then with both.
        let public = sa("93.184.215.14:443");
        let local = sa("127.0.0.1:443");
        let answers = [vec![public], vec![local], vec![local, public]];
        let checked: Vec<_> = answers.into_iter().map(|a| allowed("rebind.test", a, Policy::public())).collect();
        assert_eq!(checked[0], Ok(vec![public]));
        assert_eq!(checked[1], Err("rebind.test is a private or local address".to_string()));
        // Only the public address survives, so the connection can never land on loopback.
        assert_eq!(checked[2], Ok(vec![public]));
        assert_eq!(allowed("gone.test", [], Policy::public()), Err("gone.test was not found".to_string()));
    }
}
