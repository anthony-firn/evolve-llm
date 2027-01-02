//! The cookie jar, with the storage and retrieval rules of RFC 6265bis.
//!
//! - A cookie is identified by its name, domain, host-only flag and path. A cookie set without a
//!   Domain attribute belongs to its host alone (host-only). One that another host of the site
//!   sets for the whole site (`Domain=`) is a second cookie beside it, not a replacement.
//! - The Cookie header lists cookies with longer paths first, then older ones first. A cookie
//!   that replaces another keeps the older one's creation time.
//! - A name that starts with `__Secure-` needs Secure, one that starts with `__Host-` needs
//!   Secure, no Domain and `Path=/` (either in any case).
//! - A page that is not secure cannot set a Secure cookie, nor one with the name of a Secure
//!   cookie whose domain matches its domain either way and whose path holds its path.
//! - A script (`document.cookie`, and in the native shell the renderer process) cannot read an
//!   HttpOnly cookie or set one, nor set a cookie with the name of an HttpOnly cookie by the same
//!   test, so it can neither replace or expire one nor put a cookie beside it that a request
//!   under its path would list before it.
//!
//! Parsing, domain and path matching and expiry come from the `cookie_store` crate. The jar keeps
//! the cookies itself, because `cookie_store` leaves the host-only flag out of a cookie's
//! identity and keeps no creation order.

use super::policy;
use cookie::time::OffsetDateTime;
use cookie_store::{Cookie, CookieDomain};
use std::cmp::Reverse;
use url::Url;

/// Who sets or reads a cookie.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Api {
    /// A server's Set-Cookie header, and the Cookie header of a request
    Http,
    /// A page's script: `document.cookie`, and in the native shell the renderer process
    Script,
}

/// RFC 6265bis ignores a cookie whose name and value together pass 4096 bytes. The jar keeps at
/// most MAX_COOKIES cookies of at most MAX_JAR_BYTES together, so neither a page nor the native
/// shell's renderer process (which may set cookies for any site once a page takes it over) can
/// grow it without limit. Past the caps new cookies are ignored; cookies already there can still
/// be replaced or removed.
pub const MAX_COOKIE_BYTES: usize = 4096;
pub const MAX_COOKIES: usize = 3000;
pub const MAX_JAR_BYTES: usize = 4 << 20;

struct Entry {
    cookie: Cookie<'static>,
    /// When it was first set, as the jar counts time
    created: u64,
}

#[derive(Default)]
pub struct Jar {
    entries: Vec<Entry>,
    /// Counts the jar's operations: the order cookies were created in.
    clock: u64,
}

impl Jar {
    /// A jar saved by `to_json`, or by this program before it kept its own jar (the format of
    /// `cookie_store`, which has the host-only flag as the domain's `HostOnly` or `Suffix` tag).
    /// Cookies such a jar has no creation time for count as created in the order they are listed.
    /// Cookies the rules here would refuse now, and expired ones, are left out. None when it does
    /// not parse.
    pub fn load(json: &str) -> Option<Jar> {
        let list: Vec<serde_json::Value> = serde_json::from_str(json).ok()?;
        let mut entries = Vec::new();
        for (i, mut value) in list.into_iter().enumerate() {
            let created = value.as_object_mut().and_then(|o| o.remove("created")).and_then(|n| n.as_u64()).unwrap_or(i as u64);
            if let Ok(cookie) = serde_json::from_value::<Cookie<'static>>(value) {
                if storable(&cookie) {
                    entries.push(Entry { cookie, created });
                }
            }
        }
        entries.sort_by_key(|e| e.created);
        let mut jar = Jar { clock: entries.last().map_or(0, |e| e.created + 1), entries: vec![] };
        for entry in entries {
            if jar.fits(&entry.cookie, None) {
                jar.entries.push(entry);
            }
        }
        Some(jar)
    }

    /// Every cookie that has not expired, session cookies included, with its creation time.
    pub fn to_json(&self) -> String {
        let now = OffsetDateTime::now_utc();
        let mut list = Vec::new();
        for e in self.entries.iter().filter(|e| !e.cookie.expires.expires_by(&now)) {
            if let Ok(mut value) = serde_json::to_value(&e.cookie) {
                if let Some(o) = value.as_object_mut() {
                    o.insert("created".into(), e.created.into());
                }
                list.push(value);
            }
        }
        serde_json::Value::Array(list).to_string()
    }

    pub fn clear(&mut self) {
        self.entries.clear();
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// The bytes the caps count, for all cookies together.
    #[cfg(test)]
    pub fn bytes(&self) -> usize {
        self.entries.iter().map(|e| cookie_bytes(&e.cookie)).sum()
    }

    /// A cookie that has not expired, by domain, path and name, host-only or not.
    pub fn get(&self, domain: &str, path: &str, name: &str) -> Option<&Cookie<'static>> {
        self.entries.iter().map(|e| &e.cookie).find(|c| c.domain.as_cow().as_deref() == Some(domain) && &*c.path == path && c.name() == name && !c.is_expired())
    }

    fn tick(&mut self) -> u64 {
        self.clock += 1;
        self.clock
    }

    /// Store a cookie from a Set-Cookie header (Api::Http) or a script (Api::Script) on `url`, or
    /// remove one with an expired cookie. True when the jar changed.
    pub fn set(&mut self, url: &Url, text: &str, api: Api) -> bool {
        let Some(new) = create(url, text, api) else { return false };
        let now = OffsetDateTime::now_utc();
        let insecure = !secure(url) && new.secure() != Some(true);
        let guarded = |c: &Cookie| (insecure && c.secure() == Some(true)) || (api == Api::Script && c.http_only() == Some(true));
        let blocked = self.entries.iter().any(|e| {
            let c = &e.cookie;
            c.name() == new.name() && guarded(c) && !c.expires.expires_by(&now) && overlap(&c.domain, &new.domain) && path_match(&new.path, &c.path)
        });
        if blocked {
            return false;
        }
        let old = self.entries.iter().position(|e| same(&e.cookie, &new));
        if new.expires.expires_by(&now) {
            // It removes the cookie it names, or is ignored.
            return old.map(|i| self.entries.remove(i)).is_some();
        }
        if !self.fits(&new, old) {
            return false;
        }
        // Dropping expired cookies may have moved it.
        let old = self.entries.iter().position(|e| same(&e.cookie, &new));
        let created = match old {
            Some(i) => self.entries.remove(i).created,
            None => self.tick(),
        };
        self.entries.push(Entry { cookie: new, created });
        true
    }

    /// Whether `new` fits within the caps in place of the entry at `old`. Expired cookies stay
    /// until something removes them, so a full jar drops those first.
    fn fits(&mut self, new: &Cookie, old: Option<usize>) -> bool {
        let fits = |jar: &Jar, old: Option<usize>| {
            let others = jar.entries.iter().enumerate().filter(|(i, _)| Some(*i) != old);
            let (count, bytes) = others.fold((0, 0), |(n, b), (_, e)| (n + 1, b + cookie_bytes(&e.cookie)));
            count < MAX_COOKIES && bytes + cookie_bytes(new) <= MAX_JAR_BYTES
        };
        if fits(self, old) {
            return true;
        }
        let now = OffsetDateTime::now_utc();
        self.entries.retain(|e| !e.cookie.expires.expires_by(&now));
        let old = self.entries.iter().position(|e| same(&e.cookie, new));
        fits(self, old)
    }

    /// `name=value` for each cookie a request to `url` (Api::Http) or a script on it (Api::Script)
    /// gets and `keep` accepts (SameSite), in Cookie header order: longer paths first, then the
    /// older cookie first.
    pub fn cookies(&self, url: &Url, api: Api, keep: impl Fn(&Cookie<'static>) -> bool) -> Vec<String> {
        let now = OffsetDateTime::now_utc();
        let secure = secure(url);
        let mut hits: Vec<&Entry> = self
            .entries
            .iter()
            .filter(|e| {
                let c = &e.cookie;
                !c.expires.expires_by(&now)
                    && c.domain.matches(url)
                    && c.path.matches(url)
                    && (secure || c.secure() != Some(true))
                    && (api == Api::Http || c.http_only() != Some(true))
                    && keep(c)
            })
            .collect();
        hits.sort_by_key(|e| (Reverse(e.cookie.path.len()), e.created));
        hits.into_iter().map(|e| format!("{}={}", e.cookie.name(), e.cookie.value())).collect()
    }
}

/// RFC 6265bis ignores a cookie string with a control character other than tab, NUL included.
/// Stored, one such cookie would make every Cookie header for its site invalid, and the request
/// writer would leave out all of the site's cookies.
fn cookie_string_allowed(s: &str) -> bool {
    !s.bytes().any(|b| (b < 0x20 && b != b'\t') || b == 0x7f)
}

fn cookie_bytes(c: &Cookie) -> usize {
    c.name().len() + c.value().len() + c.domain.as_cow().map_or(0, |d| d.len()) + c.path.len()
}

/// The cookie `text` sets from `url`, or None when RFC 6265bis ignores it.
fn create(url: &Url, text: &str, api: Api) -> Option<Cookie<'static>> {
    if !cookie_string_allowed(text) {
        return None;
    }
    let raw = cookie::Cookie::parse(text.to_string()).ok()?;
    if raw.name().len() + raw.value().len() > MAX_COOKIE_BYTES || (api == Api::Script && raw.http_only() == Some(true)) {
        return None;
    }
    // Refuses a Domain attribute the host does not domain-match.
    let mut cookie = Cookie::try_from_raw_cookie(&raw, url).ok()?.into_owned();
    if matches!(cookie.domain, CookieDomain::Suffix(_)) && cookie.domain.is_public_suffix(policy::suffix_list()) {
        // A public suffix as the Domain: only that host itself may set it, and for itself alone.
        if !cookie.domain.host_is_identical(url) {
            return None;
        }
        cookie.domain = CookieDomain::host_only(url).ok()?;
    }
    if cookie.secure() == Some(true) && !secure(url) {
        return None;
    }
    prefix_ok(&cookie).then_some(cookie)
}

/// Whether a cookie from a saved jar could be set under the rules here (its origin is not known).
fn storable(c: &Cookie) -> bool {
    let public_suffix = matches!(c.domain, CookieDomain::Suffix(_)) && c.domain.is_public_suffix(policy::suffix_list());
    matches!(c.domain, CookieDomain::HostOnly(_) | CookieDomain::Suffix(_))
        && !public_suffix
        && !c.is_expired()
        && cookie_string_allowed(c.name())
        && cookie_string_allowed(c.value())
        && c.name().len() + c.value().len() <= MAX_COOKIE_BYTES
        && prefix_ok(c)
}

fn prefixed(name: &str, prefix: &str) -> bool {
    name.len() >= prefix.len() && name.as_bytes()[..prefix.len()].eq_ignore_ascii_case(prefix.as_bytes())
}

/// The `__Secure-` and `__Host-` name prefixes.
fn prefix_ok(c: &Cookie) -> bool {
    let secure = c.secure() == Some(true);
    if prefixed(c.name(), "__Secure-") && !secure {
        return false;
    }
    !prefixed(c.name(), "__Host-") || (secure && matches!(c.domain, CookieDomain::HostOnly(_)) && c.path.is_from_path_attr() && &*c.path == "/")
}

/// A secure page for cookies: https, or this computer, as `cookie_store` counts it.
fn secure(url: &Url) -> bool {
    url.scheme() == "https"
        || match url.host() {
            Some(url::Host::Domain(d)) => d == "localhost",
            Some(url::Host::Ipv4(ip)) => ip.is_loopback(),
            Some(url::Host::Ipv6(ip)) => ip.is_loopback(),
            None => false,
        }
}

/// The same cookie: name, domain, host-only flag and path.
fn same(a: &Cookie, b: &Cookie) -> bool {
    a.name() == b.name() && a.domain == b.domain && *a.path == *b.path
}

/// RFC 6265bis domain-match: `host` is `domain` or a name under it (not an IP address).
fn domain_match(host: &str, domain: &str) -> bool {
    host == domain
        || (host.len() > domain.len()
            && host.ends_with(domain)
            && host.as_bytes()[host.len() - domain.len() - 1] == b'.'
            && !host.starts_with('[')
            && host.parse::<std::net::Ipv4Addr>().is_err())
}

/// Whether either domain domain-matches the other.
fn overlap(a: &CookieDomain, b: &CookieDomain) -> bool {
    let (a, b) = (String::from(a), String::from(b));
    domain_match(&a, &b) || domain_match(&b, &a)
}

/// RFC 6265bis path-match: `path` is `cookie_path` or below it.
fn path_match(path: &str, cookie_path: &str) -> bool {
    path == cookie_path || (path.starts_with(cookie_path) && (cookie_path.ends_with('/') || path.as_bytes().get(cookie_path.len()) == Some(&b'/')))
}
