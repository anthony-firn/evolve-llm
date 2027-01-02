//! The cookie jar, with the storage and retrieval rules of RFC 6265bis.
//!
//! - A cookie is identified by its name, domain, host-only flag and path. A cookie set without a
//!   Domain attribute belongs to its host alone (host-only). One that another host of the site
//!   sets for the whole site (`Domain=`) is a second cookie beside it, not a replacement.
//! - The Cookie header lists cookies with longer paths first, then older ones first. A cookie
//!   that replaces another keeps the older one's creation time.
//! - A Domain attribute must be the host or a name above it within the host's own site
//!   (registrable domain), and not a public suffix. A host that is a suffix may name itself, and
//!   the cookie is then its own alone.
//! - A name that starts with `__Secure-` needs Secure, one that starts with `__Host-` needs
//!   Secure, no Domain and `Path=/` (either in any case).
//! - A page that is not secure cannot set a Secure cookie, nor one with the name of a Secure
//!   cookie whose domain matches its domain either way and whose path holds its path.
//! - A script (`document.cookie`, and in the native shell the renderer process) cannot read an
//!   HttpOnly cookie or set one, nor set a cookie with the name of an HttpOnly cookie by the same
//!   test, so it can neither replace or expire one nor put a cookie beside it that a request
//!   under its path would list before it.
//! - Each site (registrable domain, from the public suffix list) keeps at most
//!   MAX_SITE_COOKIES cookies of MAX_SITE_BYTES, and the jar MAX_COOKIES of MAX_JAR_BYTES. To
//!   make room for a new cookie a site over its cap loses its own least recently used cookies,
//!   those without Secure first, and a full jar loses cookies of the site that holds the most
//!   (by count, or by size when the jar is full by size) in the same order. So sites with few
//!   cookies keep them while others fill the jar. A script's cookie never pushes out an HttpOnly
//!   cookie of its own site, nor a cookie from a page that is not secure a Secure one: when
//!   nothing else of its site can go, that cookie is refused. Other sites filling the jar never
//!   make it refuse one.
//!
//! Parsing, domain and path matching and expiry come from the `cookie_store` crate. The jar keeps
//! the cookies itself, because `cookie_store` leaves the host-only flag out of a cookie's
//! identity and keeps no creation order.

use super::policy;
use cookie::time::OffsetDateTime;
use cookie_store::{Cookie, CookieDomain};
use std::cmp::Reverse;
use std::collections::HashMap;
use url::Url;

/// Who sets or reads a cookie.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Api {
    /// A server's Set-Cookie header, and the Cookie header of a request
    Http,
    /// A page's script: `document.cookie`, and in the native shell the renderer process
    Script,
}

/// RFC 6265bis ignores a cookie whose name and value together pass 4096 bytes.
pub const MAX_COOKIE_BYTES: usize = 4096;
/// The jar keeps at most MAX_COOKIES cookies of at most MAX_JAR_BYTES together, so neither a page
/// nor the native shell's renderer process (which may set cookies for any site once a page takes
/// it over) can grow it without limit.
pub const MAX_COOKIES: usize = 3000;
pub const MAX_JAR_BYTES: usize = 4 << 20;
/// What one site keeps, as other browsers do (about 180 cookies), so one site cannot fill the jar
/// and push out other sites' cookies. Filling it takes at least 17 sites by count and 16 by size.
/// A full jar then takes room from the sites with the most.
pub const MAX_SITE_COOKIES: usize = 180;
pub const MAX_SITE_BYTES: usize = 256 << 10;

struct Entry {
    cookie: Cookie<'static>,
    /// Its registrable domain, which the per-site caps count by
    site: String,
    /// What the caps count: name, value, domain and path
    bytes: usize,
    /// When it was first set and when it was last set, sent or read by a script, as the jar
    /// counts time
    created: u64,
    used: u64,
}

#[derive(Default)]
pub struct Jar {
    entries: Vec<Entry>,
    /// Their `bytes` together
    bytes: usize,
    /// The count and `bytes` of each site's cookies
    sites: HashMap<String, (usize, usize)>,
    /// Counts the jar's operations: the order cookies were created and used in.
    clock: u64,
}

impl Jar {
    /// A jar saved by `to_json`, or by this program before it kept its own jar (the format of
    /// `cookie_store`, which has the host-only flag as the domain's `HostOnly` or `Suffix` tag).
    /// Cookies such a jar has no creation or use time for count as created and used in the order
    /// they are listed. Cookies the rules here would refuse now, and expired ones, are left out,
    /// a cookie listed more than once is kept as created first, and of more than MAX_COOKIES the
    /// most recently used are kept. Their times become 0 to n in the same order, so no saved time
    /// can run the clock over. The caps then apply as cookies are added in the order they were
    /// created. None when it does not parse.
    pub fn load(json: &str) -> Option<Jar> {
        let list: Vec<serde_json::Value> = serde_json::from_str(json).ok()?;
        let mut entries = Vec::new();
        for (i, mut value) in list.into_iter().enumerate() {
            let mut time = |key: &str| value.as_object_mut().and_then(|o| o.remove(key)).and_then(|n| n.as_u64());
            let (created, used) = (time("created").unwrap_or(i as u64), time("used"));
            if let Ok(cookie) = serde_json::from_value::<Cookie<'static>>(value) {
                if storable(&cookie) {
                    entries.push(Entry::new(cookie, created, used.unwrap_or(created)));
                }
            }
        }
        // Stable sorts: cookies with the same time keep the order they are listed in.
        entries.sort_by_key(|e| e.created);
        let mut seen = std::collections::HashSet::new();
        entries.retain(|e| seen.insert((e.cookie.name().to_string(), e.cookie.domain.clone(), String::from(&*e.cookie.path))));
        if entries.len() > MAX_COOKIES {
            entries.sort_by_key(|e| Reverse((e.used, e.created)));
            entries.truncate(MAX_COOKIES);
            entries.sort_by_key(|e| e.created);
        }
        let mut by_use: Vec<usize> = (0..entries.len()).collect();
        by_use.sort_by_key(|&i| entries[i].used);
        for (n, i) in by_use.into_iter().enumerate() {
            entries[i].used = n as u64;
        }
        let mut jar = Jar { clock: entries.len() as u64, ..Jar::default() };
        for (n, mut entry) in entries.into_iter().enumerate() {
            entry.created = n as u64;
            jar.admit(entry, |_| true);
        }
        Some(jar)
    }

    /// Every cookie that has not expired, session cookies included, with its creation and use
    /// times.
    pub fn to_json(&self) -> String {
        let now = OffsetDateTime::now_utc();
        let mut list = Vec::new();
        for e in self.entries.iter().filter(|e| !e.cookie.expires.expires_by(&now)) {
            if let Ok(mut value) = serde_json::to_value(&e.cookie) {
                if let Some(o) = value.as_object_mut() {
                    o.insert("created".into(), e.created.into());
                    o.insert("used".into(), e.used.into());
                }
                list.push(value);
            }
        }
        serde_json::Value::Array(list).to_string()
    }

    pub fn clear(&mut self) {
        self.entries.clear();
        self.sites.clear();
        self.bytes = 0;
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
        self.bytes
    }

    /// The sites the per-site table counts cookies for.
    #[cfg(test)]
    pub fn sites(&self) -> usize {
        self.sites.len()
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
        // It replaces the cookie it names and keeps that one's creation time, or removes it when
        // it has expired.
        let old = self.entries.iter().position(|e| same(&e.cookie, &new)).map(|i| self.remove(i));
        if new.expires.expires_by(&now) {
            return old.is_some();
        }
        let tick = self.tick();
        let entry = Entry::new(new, old.as_ref().map_or(tick, |e| e.created), tick);
        self.admit(entry, |e| !guarded(&e.cookie)) || old.is_some()
    }

    fn remove(&mut self, i: usize) -> Entry {
        let e = self.entries.remove(i);
        self.bytes -= e.bytes;
        if let Some(site) = self.sites.get_mut(&e.site) {
            *site = (site.0 - 1, site.1 - e.bytes);
            if site.0 == 0 {
                self.sites.remove(&e.site);
            }
        }
        e
    }

    /// The count and bytes of a site's cookies.
    fn usage(&self, site: &str) -> (usize, usize) {
        self.sites.get(site).copied().unwrap_or_default()
    }

    /// Add `entry`, making room within the caps. Expired cookies go first. A site over
    /// MAX_SITE_COOKIES or MAX_SITE_BYTES then loses its own cookies, and a jar over MAX_COOKIES
    /// or MAX_JAR_BYTES those of the site holding the most cookies, or the most bytes when only
    /// MAX_JAR_BYTES is passed (`next_to_go`). Of the new cookie's own site only cookies `may_go`
    /// accepts are pushed out: not an HttpOnly cookie for a script's cookie, nor a Secure one for
    /// a cookie from a page on plain HTTP, as those could not remove them any other way. False,
    /// and nothing but expired cookies removed, when those cannot make room in its site. As a
    /// site's cap is far below the jar's, other sites' cookies can always make room in the jar.
    fn admit(&mut self, entry: Entry, may_go: impl Fn(&Entry) -> bool) -> bool {
        let site_full = |jar: &Jar| {
            let (count, bytes) = jar.usage(&entry.site);
            count >= MAX_SITE_COOKIES || bytes + entry.bytes > MAX_SITE_BYTES
        };
        let jar_full = |jar: &Jar| jar.entries.len() >= MAX_COOKIES || jar.bytes + entry.bytes > MAX_JAR_BYTES;
        if site_full(self) || jar_full(self) {
            let now = OffsetDateTime::now_utc();
            while let Some(i) = self.entries.iter().position(|e| e.cookie.expires.expires_by(&now)) {
                self.remove(i);
            }
            // Whether pushing out every cookie of its site that may go would make room there,
            // before any goes.
            let (count, bytes) = self.usage(&entry.site);
            let free = self.entries.iter().filter(|e| e.site == entry.site && may_go(e)).fold((0, 0), |(n, b), e| (n + 1, b + e.bytes));
            if count - free.0 >= MAX_SITE_COOKIES || bytes - free.1 + entry.bytes > MAX_SITE_BYTES {
                return false;
            }
        }
        while site_full(self) {
            let Some(i) = self.next_to_go(|e| e.site == entry.site && may_go(e), false, &may_go) else { return false };
            self.remove(i);
        }
        while jar_full(self) {
            let by_bytes = self.entries.len() < MAX_COOKIES;
            let Some(i) = self.next_to_go(|e| e.site != entry.site || may_go(e), by_bytes, &may_go) else { return false };
            self.remove(i);
        }
        self.bytes += entry.bytes;
        let site = self.sites.entry(entry.site.clone()).or_default();
        *site = (site.0 + 1, site.1 + entry.bytes);
        self.entries.push(entry);
        true
    }

    /// Of the cookies `pick` accepts, the one to push out first: one of the site holding the most
    /// cookies (with `by_bytes` the most bytes, counted in whole MAX_COOKIE_BYTES so that sites
    /// within one large cookie of each other hold as much), in that site those `may_go` refuses
    /// last, then those without Secure before those with it (RFC 6265bis's order), then the least
    /// recently used, and the older one when two were used together.
    fn next_to_go(&self, pick: impl Fn(&Entry) -> bool, by_bytes: bool, may_go: &impl Fn(&Entry) -> bool) -> Option<usize> {
        let size = |e: &Entry| {
            let (count, bytes) = self.usage(&e.site);
            if by_bytes { bytes / MAX_COOKIE_BYTES } else { count }
        };
        let entries = self.entries.iter().enumerate().filter(|(_, e)| pick(e));
        entries.min_by_key(|(_, e)| (Reverse(size(e)), !may_go(e), e.cookie.secure() == Some(true), e.used, e.created)).map(|(i, _)| i)
    }

    /// `name=value` for each cookie a request to `url` (Api::Http) or a script on it (Api::Script)
    /// gets and `keep` accepts (SameSite), in Cookie header order: longer paths first, then the
    /// older cookie first. They count as used now.
    pub fn cookies(&mut self, url: &Url, api: Api, keep: impl Fn(&Cookie<'static>) -> bool) -> Vec<String> {
        let now = OffsetDateTime::now_utc();
        let secure = secure(url);
        let tick = self.tick();
        let mut hits: Vec<&mut Entry> = self
            .entries
            .iter_mut()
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
        hits.into_iter()
            .map(|e| {
                e.used = tick;
                format!("{}={}", e.cookie.name(), e.cookie.value())
            })
            .collect()
    }
}

impl Entry {
    fn new(cookie: Cookie<'static>, created: u64, used: u64) -> Entry {
        let site = site(&cookie.domain.as_cow().unwrap_or_default());
        Entry { bytes: cookie_bytes(&cookie), site, cookie, created, used }
    }
}

/// The registrable domain of a cookie's domain. An IP address, or a name the public suffix list
/// has no registrable domain for (a public suffix itself, `localhost`), is a site of its own. A
/// name with a trailing dot is the same site as the name without it.
fn site(domain: &str) -> String {
    use publicsuffix::Psl;
    let domain = domain.strip_suffix('.').unwrap_or(domain);
    if ip_address(domain) {
        return domain.to_string();
    }
    policy::suffix_list().domain(domain.as_bytes()).and_then(|d| std::str::from_utf8(d.as_bytes()).ok().map(str::to_string)).unwrap_or_else(|| domain.to_string())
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
    if public_suffix(&cookie.domain) {
        // A public suffix as the Domain: only that host itself may set it, and for itself alone.
        if !cookie.domain.host_is_identical(url) {
            return None;
        }
        cookie.domain = CookieDomain::host_only(url).ok()?;
    }
    // A Domain above the host's own site is refused, as in other browsers: a host under
    // s3.amazonaws.com (a suffix) may not set a cookie for amazonaws.com (not one), as every site
    // under s3.amazonaws.com would get it.
    if let CookieDomain::Suffix(d) = &cookie.domain {
        if site(d) != site(url.host_str()?) {
            return None;
        }
    }
    if cookie.secure() == Some(true) && !secure(url) {
        return None;
    }
    prefix_ok(&cookie).then_some(cookie)
}

/// Whether a cookie from a saved jar could be set under the rules here. Its origin is not known,
/// so a Domain above the site of the host that set it cannot be told from a site's own.
fn storable(c: &Cookie) -> bool {
    matches!(c.domain, CookieDomain::HostOnly(_) | CookieDomain::Suffix(_))
        && !public_suffix(&c.domain)
        && !c.is_expired()
        && cookie_string_allowed(c.name())
        && cookie_string_allowed(c.value())
        && c.name().len() + c.value().len() <= MAX_COOKIE_BYTES
        && prefix_ok(c)
}

/// Whether a cookie's Domain attribute names a public suffix: a name that is its own suffix by the
/// public suffix list's rules, whether the list has it by name (`co.uk`), by a wildcard rule (`ck`,
/// under `*.ck`) or not at all (any name of one label, such as `test` or `localhost`, by the list's
/// default rule). `cookie_store`'s own test counts only the first. An IP address is not a suffix,
/// and a Domain naming one matches that address alone.
fn public_suffix(domain: &CookieDomain) -> bool {
    use publicsuffix::Psl;
    let CookieDomain::Suffix(d) = domain else { return false };
    let d = d.to_ascii_lowercase();
    !ip_address(&d) && policy::suffix_list().suffix(d.as_bytes()).is_some_and(|s| s == d.as_bytes())
}

/// An IPv4 address, or an IPv6 one in brackets as a URL's host has it.
fn ip_address(host: &str) -> bool {
    host.starts_with('[') || host.parse::<std::net::Ipv4Addr>().is_ok()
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
            && !ip_address(host))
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
