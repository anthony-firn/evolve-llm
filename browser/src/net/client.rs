//! The HTTP client: TLS (rustls) over Tor or Wisp streams in WebAssembly, or direct TCP natively;
//! connection pooling, redirects, cookies with SameSite rules, CORS for script requests, and
//! content decoding.

use super::cookies::{Api, Jar};
use super::http::{self, Framing, ResponseHead};
use super::{Credentials, FetchRequest, FetchResponse, LogEntry, Mode, Redirect};
use super::policy::{self, Context};
#[cfg(not(target_arch = "wasm32"))]
use super::direct::{self, Policy, TcpConn};
#[cfg(target_arch = "wasm32")]
use super::tor::{TorNet, TorStream};
#[cfg(target_arch = "wasm32")]
use super::wisp::{Mux, WispStream};
use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet};
use std::future::{poll_fn, Future};
use std::io::{Read, Write};
use std::pin::pin;
use std::rc::Rc;
use std::sync::Arc;
use std::task::{Poll, Waker};
use url::Url;
#[cfg(target_arch = "wasm32")]
use wasm_bindgen::prelude::*;
#[cfg(target_arch = "wasm32")]
use wasm_bindgen::JsCast;

const PER_HOST: usize = 6;
const TIMEOUT_MS: i32 = 45_000;
/// Idle connections kept for reuse: at most MAX_IDLE in all and PER_HOST per host, each for at most
/// IDLE_MS.
const MAX_IDLE: usize = 64;
const IDLE_MS: f64 = 60_000.0;

/// The route to websites: `tor:` (the Tor network over Snowflake) or a Wisp relay's ws(s):// URL.
pub const TOR_ROUTE: &str = "tor:";

enum Route {
    #[cfg(target_arch = "wasm32")]
    Tor(TorNet),
    #[cfg(target_arch = "wasm32")]
    Wisp(Mux),
    /// Native builds: TCP from this computer, public addresses only
    #[cfg(not(target_arch = "wasm32"))]
    Direct(Policy),
}

#[cfg(target_arch = "wasm32")]
impl Route {
    fn new(url: &str) -> Self {
        if url.trim().eq_ignore_ascii_case(TOR_ROUTE) || url.trim().eq_ignore_ascii_case("tor") {
            Route::Tor(TorNet::default())
        } else {
            Route::Wisp(Mux::new(url))
        }
    }
    fn url(&self) -> String {
        match self {
            Route::Tor(_) => TOR_ROUTE.into(),
            Route::Wisp(m) => m.url(),
        }
    }
}

/// One TCP connection to a website, over whichever route is in use.
enum Stream {
    #[cfg(target_arch = "wasm32")]
    Tor(TorStream),
    #[cfg(target_arch = "wasm32")]
    Wisp(WispStream),
    #[cfg(not(target_arch = "wasm32"))]
    Tcp(TcpConn),
}

impl Stream {
    async fn read(&mut self) -> Result<Option<Vec<u8>>, String> {
        match self {
            #[cfg(target_arch = "wasm32")]
            Stream::Tor(s) => s.read().await,
            #[cfg(target_arch = "wasm32")]
            Stream::Wisp(s) => s.read().await,
            #[cfg(not(target_arch = "wasm32"))]
            Stream::Tcp(s) => s.read().await,
        }
    }
    async fn write(&mut self, data: &[u8]) -> Result<(), String> {
        match self {
            #[cfg(target_arch = "wasm32")]
            Stream::Tor(s) => s.write(data).await,
            #[cfg(target_arch = "wasm32")]
            Stream::Wisp(s) => s.write(data).await,
            #[cfg(not(target_arch = "wasm32"))]
            Stream::Tcp(s) => s.write(data).await,
        }
    }
}

struct TlsConn {
    tls: rustls::ClientConnection,
    io: Stream,
    pending: Vec<u8>,
    eof: bool,
}

impl TlsConn {
    async fn connect(io: Stream, host: &str, config: Arc<rustls::ClientConfig>) -> Result<Self, String> {
        let name = rustls::pki_types::ServerName::try_from(host.to_string()).map_err(|_| format!("Invalid TLS server name {host}"))?;
        let tls = rustls::ClientConnection::new(config, name).map_err(|e| format!("TLS setup failed: {e}"))?;
        let mut conn = TlsConn { tls, io, pending: vec![], eof: false };
        while conn.tls.is_handshaking() {
            conn.flush().await?;
            if conn.tls.is_handshaking() && conn.tls.wants_read() && !conn.fill().await? {
                return Err(format!("{host} closed the connection during the TLS handshake"));
            }
        }
        conn.flush().await?;
        Ok(conn)
    }

    async fn flush(&mut self) -> Result<(), String> {
        while self.tls.wants_write() {
            let mut buf = Vec::new();
            self.tls.write_tls(&mut buf).map_err(|e| e.to_string())?;
            self.io.write(&buf).await?;
        }
        Ok(())
    }

    /// Feed more ciphertext into rustls. Returns false at end of stream.
    async fn fill(&mut self) -> Result<bool, String> {
        if self.pending.is_empty() {
            match self.io.read().await? {
                Some(data) => self.pending = data,
                None => {
                    self.eof = true;
                    return Ok(false);
                }
            }
        }
        let mut reader = &self.pending[..];
        let mut consumed = 0;
        while !reader.is_empty() {
            match self.tls.read_tls(&mut reader) {
                Ok(0) => break,
                Ok(n) => consumed += n,
                Err(e) if e.kind() == std::io::ErrorKind::Other => break, // plaintext buffer full
                Err(e) => return Err(format!("TLS read failed: {e}")),
            }
            self.tls.process_new_packets().map_err(|e| format!("TLS error: {e}"))?;
        }
        self.pending.drain(..consumed);
        Ok(true)
    }

    async fn write_all(&mut self, data: &[u8]) -> Result<(), String> {
        self.tls.writer().write_all(data).map_err(|e| e.to_string())?;
        self.flush().await
    }

    async fn read(&mut self) -> Result<Option<Vec<u8>>, String> {
        loop {
            let mut buf = vec![0u8; 32 * 1024];
            match self.tls.reader().read(&mut buf) {
                Ok(0) => return Ok(None),
                Ok(n) => {
                    buf.truncate(n);
                    return Ok(Some(buf));
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    if self.eof || !self.fill().await? {
                        return Ok(None);
                    }
                    self.flush().await?;
                }
                // Many servers close without close_notify; treat it as the end of the body.
                Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => return Ok(None),
                Err(e) => return Err(format!("TLS read failed: {e}")),
            }
        }
    }
}

enum Io {
    Plain(Stream),
    Tls(Box<TlsConn>),
}

struct Conn {
    io: Io,
    buf: Vec<u8>,
}

impl Conn {
    async fn read(&mut self) -> Result<Option<Vec<u8>>, String> {
        if !self.buf.is_empty() {
            return Ok(Some(std::mem::take(&mut self.buf)));
        }
        match &mut self.io {
            Io::Plain(s) => s.read().await,
            Io::Tls(t) => t.read().await,
        }
    }
    async fn write(&mut self, data: &[u8]) -> Result<(), String> {
        match &mut self.io {
            Io::Plain(s) => s.write(data).await,
            Io::Tls(t) => t.write_all(data).await,
        }
    }
}

enum ExchangeError {
    /// Failed before any response byte arrived: safe to retry on a fresh connection
    Stale(String),
    Fatal(String),
}

pub struct Client {
    route: RefCell<Route>,
    tls: Arc<rustls::ClientConfig>,
    pub jar: RefCell<Jar>,
    pool: RefCell<IdlePool<Conn>>,
    active: RefCell<HashMap<String, usize>>,
    /// Per host: (priority, arrival, waker); lowest priority value is served first, FIFO within.
    waiters: RefCell<HashMap<String, Vec<(u8, u64, Waker)>>>,
    seq: Cell<u64>,
    pub accept_language: RefCell<String>,
    pub cookies_changed: Cell<bool>,
    pub log: RefCell<Vec<LogEntry>>,
    /// HTTPS-only mode (on natively), see `policy::https_only`
    pub https_only: Cell<bool>,
    /// Origins the person typed with `http://` in this session (the client's lifetime)
    pub insecure_origins: RefCell<HashSet<String>>,
}

impl Client {
    #[cfg(target_arch = "wasm32")]
    pub fn new(relay_url: &str, cookies_json: Option<&str>) -> Self {
        Self::with_route(Route::new(relay_url), cookies_json)
    }

    /// The native client: direct TCP to public addresses, HTTPS-only.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn direct(policy: Policy, cookies_json: Option<&str>) -> Self {
        let client = Self::with_route(Route::Direct(policy), cookies_json);
        client.https_only.set(true);
        client
    }

    /// The same client with another TLS configuration (tests trust a local certificate this way).
    #[cfg(all(test, not(target_arch = "wasm32")))]
    pub fn with_tls_config(mut self, config: Arc<rustls::ClientConfig>) -> Self {
        self.tls = config;
        self
    }

    fn with_route(route: Route, cookies_json: Option<&str>) -> Self {
        let jar = cookies_json.and_then(Jar::load).unwrap_or_default();
        Client {
            route: RefCell::new(route),
            tls: super::tls::config(),
            jar: RefCell::new(jar),
            pool: RefCell::default(),
            active: RefCell::default(),
            waiters: RefCell::default(),
            seq: Cell::new(0),
            accept_language: RefCell::new("en-US,en;q=0.9".into()),
            cookies_changed: Cell::new(false),
            log: RefCell::default(),
            https_only: Cell::new(false),
            insecure_origins: RefCell::default(),
        }
    }

    /// Switch the route: `tor:` or a relay's ws(s):// URL. Open connections are dropped.
    #[cfg(target_arch = "wasm32")]
    pub fn set_relay(&self, url: &str) {
        if self.route.borrow().url() != Route::new(url).url() {
            *self.route.borrow_mut() = Route::new(url);
            self.pool.borrow_mut().idle.clear();
        }
    }

    /// Start connecting the route before the first request needs it (the Tor bridge and first
    /// circuit take several seconds).
    #[cfg(target_arch = "wasm32")]
    pub fn prepare(&self) {
        if let Route::Tor(t) = &*self.route.borrow() {
            let t = t.clone();
            wasm_bindgen_futures::spawn_local(async move {
                let _ = t.warm().await;
            });
        }
    }

    #[cfg(target_arch = "wasm32")]
    pub fn relay_url(&self) -> String {
        self.route.borrow().url()
    }

    #[cfg(target_arch = "wasm32")]
    pub fn relay_open(&self) -> bool {
        match &*self.route.borrow() {
            Route::Tor(t) => t.is_ready(),
            Route::Wisp(m) => m.is_open(),
        }
    }

    pub fn cookies_json(&self) -> String {
        self.jar.borrow().to_json()
    }

    pub fn clear_cookies(&self) {
        self.jar.borrow_mut().clear();
        self.cookies_changed.set(true);
    }

    /// `document.cookie` for a page: every matching cookie except HttpOnly ones.
    /// The address the first hop of `req` asks for (HTTPS-only may upgrade it), changing nothing.
    pub fn first_url(&self, req: &FetchRequest) -> Url {
        let mut url = req.url.clone();
        if self.https_only.get() && url.scheme() == "http" {
            let _ = https_only_hop(req, &mut url, 0, &mut self.insecure_origins.borrow().clone());
        }
        url
    }

    pub fn script_cookies(&self, url: &Url) -> String {
        self.jar.borrow_mut().cookies(url, Api::Script, |_| true).join("; ")
    }

    pub fn set_script_cookie(&self, url: &Url, value: &str) {
        if self.jar.borrow_mut().set(url, value, Api::Script) {
            self.cookies_changed.set(true);
        }
    }

    fn cookie_header(&self, url: &Url, initiator: Option<&Url>, ctx: Context) -> Option<String> {
        let pairs = self.jar.borrow_mut().cookies(url, Api::Http, |c| policy::cookie_allowed(c.same_site(), initiator, url, ctx));
        (!pairs.is_empty()).then(|| pairs.join("; "))
    }

    fn store_cookies(&self, url: &Url, head: &ResponseHead) {
        let mut jar = self.jar.borrow_mut();
        for value in head.all("set-cookie") {
            if jar.set(url, value, Api::Http) {
                self.cookies_changed.set(true);
            }
        }
    }

    pub async fn fetch(&self, mut req: FetchRequest) -> Result<FetchResponse, String> {
        let started = crate::clock::now();
        let mut first_url = req.url.to_string();
        let result = self.fetch_inner(&mut req, &mut first_url).await;
        let mut log = self.log.borrow_mut();
        if log.len() > 400 {
            log.drain(..200);
        }
        log.push(LogEntry {
            method: req.method.clone(),
            url: first_url,
            status: result.as_ref().map(|r| r.status).unwrap_or(0),
            bytes: result.as_ref().map(|r| r.body.len()).unwrap_or(0),
            ms: crate::clock::now() - started,
            dest: req.dest,
            error: result.as_ref().err().cloned(),
        });
        result
    }

    /// `first_url` becomes the address the first hop really asked for (after an upgrade to https).
    async fn fetch_inner(&self, req: &mut FetchRequest, first_url: &mut String) -> Result<FetchResponse, String> {
        let mut redirected = false;
        // The serialized origin of the initiator; becomes "null" after a cross-origin redirect.
        let mut origin = req.initiator.as_ref().map(|u| u.origin().ascii_serialization());
        for hop in 0..20 {
            match req.url.scheme() {
                "http" | "https" if policy::bad_port(&req.url) => return Err(format!("{} uses a blocked port", req.url.host_str().unwrap_or_default())),
                "http" | "https" if self.https_only.get() => {
                    let mut url = req.url.clone();
                    https_only_hop(req, &mut url, hop, &mut self.insecure_origins.borrow_mut())?;
                    req.url = url;
                }
                "http" | "https" => {}
                "data" => {
                    let (mime, body) = http::parse_data_url(req.url.as_str())?;
                    return Ok(FetchResponse { url: req.url.clone(), status: 200, status_text: "OK".into(), headers: vec![("Content-Type".into(), mime)], body, redirected });
                }
                "about" => {
                    return Ok(FetchResponse { url: req.url.clone(), status: 200, status_text: "OK".into(), headers: vec![("Content-Type".into(), "text/html".into())], body: vec![], redirected });
                }
                other => return Err(format!("The browser cannot load {other}: URLs")),
            }
            if hop == 0 {
                *first_url = req.url.to_string();
            }
            let cross_origin = req.mode == Mode::Cors && req.initiator.as_ref().is_some_and(|i| !policy::same_origin(i, &req.url));
            let with_credentials = match req.credentials {
                Credentials::Include => true,
                Credentials::SameOrigin => !cross_origin,
                Credentials::Omit => false,
            };
            if cross_origin && policy::needs_preflight(&req.method, &req.headers) {
                self.preflight(req, origin.as_deref().unwrap_or("null"), with_credentials).await?;
            }
            let ctx = match req.mode {
                Mode::Navigate => Context::Navigation { safe_method: matches!(req.method.as_str(), "GET" | "HEAD") },
                _ => Context::Subresource,
            };
            let cookie = if with_credentials { self.cookie_header(&req.url, req.initiator.as_ref(), ctx) } else { None };
            let (head, body) = self.send(req, cookie, cross_origin.then_some(origin.as_deref().unwrap_or("null"))).await?;
            if with_credentials {
                self.store_cookies(&req.url, &head);
            }
            let location = head.header("location").and_then(|l| req.url.join(l).ok());
            if matches!(head.status, 301 | 302 | 303 | 307 | 308) && location.is_some() {
                match req.redirect {
                    Redirect::Follow => {}
                    Redirect::Error => return Err("Redirects are not allowed for this request".into()),
                    Redirect::Manual => {
                        return Ok(FetchResponse { url: req.url.clone(), status: 0, status_text: String::new(), headers: vec![], body: vec![], redirected: true });
                    }
                }
                if cross_origin {
                    policy::cors_allows(&head.headers, origin.as_deref().unwrap_or("null"), with_credentials)?;
                }
                let next = location.unwrap();
                if (head.status == 303 && req.method != "HEAD") || (matches!(head.status, 301 | 302) && req.method == "POST") {
                    req.method = "GET".into();
                    req.body.clear();
                    req.headers.retain(|(k, _)| !k.eq_ignore_ascii_case("content-type"));
                }
                if req.mode == Mode::Cors && req.initiator.as_ref().is_some_and(|i| !policy::same_origin(i, &next)) && !policy::same_origin(&req.url, &next) {
                    origin = Some("null".into());
                }
                // Keep the initiator so SameSite rules still see the original site.
                req.url = next;
                redirected = true;
                continue;
            }
            if cross_origin {
                policy::cors_allows(&head.headers, origin.as_deref().unwrap_or("null"), with_credentials)?;
            }
            let headers = if req.mode == Mode::Cors { policy::exposed_headers(&head.headers, cross_origin) } else { head.headers.clone() };
            return Ok(FetchResponse { url: req.url.clone(), status: head.status, status_text: head.reason, headers, body, redirected });
        }
        Err("Too many redirects".into())
    }

    async fn preflight(&self, req: &FetchRequest, origin: &str, with_credentials: bool) -> Result<(), String> {
        let names: Vec<String> = req.headers.iter().map(|(k, _)| k.to_ascii_lowercase()).collect();
        let pre = FetchRequest {
            url: req.url.clone(),
            method: "OPTIONS".into(),
            headers: vec![
                ("Access-Control-Request-Method".into(), req.method.clone()),
                ("Access-Control-Request-Headers".into(), names.join(",")),
                ("Accept".into(), "*/*".into()),
            ],
            body: vec![],
            initiator: req.initiator.clone(),
            mode: Mode::NoCors,
            credentials: Credentials::Omit,
            redirect: Redirect::Error,
            dest: "empty",
            user_activated: false,
            typed: false,
        };
        let (head, _) = self.send(&pre, None, Some(origin)).await?;
        if !(200..300).contains(&head.status) {
            return Err(format!("CORS preflight failed with status {}", head.status));
        }
        policy::cors_allows(&head.headers, origin, with_credentials)?;
        policy::preflight_allows(&head.headers, &req.method, &req.headers, with_credentials)
    }

    fn request_headers(&self, req: &FetchRequest, cookie: Option<String>, cors_origin: Option<&str>) -> Vec<(String, String)> {
        let mut headers: Vec<(String, String)> = Vec::new();
        let has = |name: &str| req.headers.iter().any(|(k, _)| k.eq_ignore_ascii_case(name));
        headers.push(("User-Agent".into(), crate::identity::USER_AGENT.into()));
        if !has("accept") {
            let accept = match req.dest {
                "document" => "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8",
                "style" => "text/css,*/*;q=0.1",
                "image" => "image/avif,image/webp,image/apng,image/svg+xml,image/*,*/*;q=0.8",
                _ => "*/*",
            };
            headers.push(("Accept".into(), accept.into()));
        }
        if !has("accept-language") {
            headers.push(("Accept-Language".into(), self.accept_language.borrow().clone()));
        }
        headers.push(("Accept-Encoding".into(), "gzip, deflate, br".into()));
        for (k, v) in &req.headers {
            if !policy::forbidden_request_header(k, v) || req.mode != Mode::Cors && k.starts_with("Access-Control-Request") {
                headers.push((k.clone(), v.clone()));
            }
        }
        if let Some(cookie) = cookie {
            headers.push(("Cookie".into(), cookie));
        }
        // Referer: origin only when crossing sites (strict-origin-when-cross-origin)
        if let Some(initiator) = &req.initiator {
            let downgrade = initiator.scheme() == "https" && req.url.scheme() == "http";
            if !downgrade && matches!(initiator.scheme(), "http" | "https") {
                let referer = if policy::same_origin(initiator, &req.url) {
                    let mut r = initiator.clone();
                    r.set_fragment(None);
                    let _ = r.set_username("");
                    let _ = r.set_password(None);
                    r.to_string()
                } else {
                    format!("{}/", initiator.origin().ascii_serialization())
                };
                headers.push(("Referer".into(), referer));
            }
        }
        let origin = cors_origin.map(str::to_string).or_else(|| {
            (!matches!(req.method.as_str(), "GET" | "HEAD")).then(|| req.initiator.as_ref().map(|u| u.origin().ascii_serialization()).unwrap_or_else(|| "null".into()))
        });
        if let Some(origin) = origin {
            headers.push(("Origin".into(), origin));
        }
        let site = match &req.initiator {
            None => "none",
            Some(i) if policy::same_origin(i, &req.url) => "same-origin",
            Some(i) if policy::same_site(i, &req.url) => "same-site",
            Some(_) => "cross-site",
        };
        headers.push(("Sec-Fetch-Site".into(), site.into()));
        headers.push(("Sec-Fetch-Mode".into(), match req.mode { Mode::Navigate => "navigate", Mode::NoCors => "no-cors", Mode::Cors => "cors" }.into()));
        headers.push(("Sec-Fetch-Dest".into(), req.dest.into()));
        if req.mode == Mode::Navigate {
            if req.user_activated {
                headers.push(("Sec-Fetch-User".into(), "?1".into()));
            }
            headers.push(("Upgrade-Insecure-Requests".into(), "1".into()));
        }
        headers
    }

    async fn send(&self, req: &FetchRequest, cookie: Option<String>, cors_origin: Option<&str>) -> Result<(ResponseHead, Vec<u8>), String> {
        let host = req.url.host_str().ok_or("URL has no host")?.to_string();
        let port = req.url.port_or_known_default().ok_or("URL has no port")?;
        let tls = req.url.scheme() == "https";
        // Over Tor, connections belong to the first-party site they were opened for, so that
        // site's circuits are never shared with another site (first-party isolation).
        let first_party = match req.mode {
            Mode::Navigate => policy::site(&req.url),
            _ => req.initiator.as_ref().filter(|u| matches!(u.scheme(), "http" | "https")).map(policy::site).unwrap_or_else(|| policy::site(&req.url)),
        };
        #[cfg(target_arch = "wasm32")]
        let tor = matches!(&*self.route.borrow(), Route::Tor(_));
        #[cfg(not(target_arch = "wasm32"))]
        let tor = false;
        let key = if tor { format!("{}://{}:{}#{}", req.url.scheme(), host, port, first_party) } else { format!("{}://{}:{}", req.url.scheme(), host, port) };
        let host_header = match req.url.port() {
            Some(p) => format!("{host}:{p}"),
            None => host.clone(),
        };
        let mut target = req.url.path().to_string();
        if let Some(q) = req.url.query() {
            target.push('?');
            target.push_str(q);
        }
        let headers = self.request_headers(req, cookie, cors_origin);
        let bytes = http::build_request(&req.method, &target, &host_header, &headers, &req.body)?;

        let _slot = self.acquire(&key, req.dest).await;
        for attempt in 0..2 {
            let pooled = if attempt == 0 { self.pool.borrow_mut().take(&key, crate::clock::now()) } else { None };
            let reused = pooled.is_some();
            let mut conn = match pooled {
                Some(c) => c,
                None => self.open(&host, port, tls, &first_party).await?,
            };
            let exchange = self.exchange(&mut conn, &bytes, &req.method);
            match with_timeout(exchange, TIMEOUT_MS).await {
                None => return Err(format!("{host} did not respond within {} seconds", TIMEOUT_MS / 1000)),
                Some(Ok((head, body, reusable))) => {
                    if reusable {
                        self.pool.borrow_mut().put(key.clone(), conn, crate::clock::now());
                    }
                    return Ok((head, body));
                }
                Some(Err(ExchangeError::Stale(_))) if reused => continue,
                Some(Err(ExchangeError::Stale(e) | ExchangeError::Fatal(e))) => return Err(e),
            }
        }
        Err(format!("Could not complete the request to {host}"))
    }

    async fn open(&self, host: &str, port: u16, tls: bool, first_party: &str) -> Result<Conn, String> {
        let _ = first_party;
        let route = match &*self.route.borrow() {
            #[cfg(target_arch = "wasm32")]
            Route::Tor(t) => Route::Tor(t.clone()),
            #[cfg(target_arch = "wasm32")]
            Route::Wisp(m) => Route::Wisp(m.clone()),
            #[cfg(not(target_arch = "wasm32"))]
            Route::Direct(p) => Route::Direct(*p),
        };
        let stream = match route {
            #[cfg(not(target_arch = "wasm32"))]
            Route::Direct(policy) => match with_timeout(direct::connect(host, port, policy), 30_000).await {
                Some(stream) => Stream::Tcp(stream?),
                None => return Err(format!("Could not connect to {host}")),
            },
            // The first Tor connection also waits for the bridge and the first circuit.
            #[cfg(target_arch = "wasm32")]
            Route::Tor(t) => match with_timeout(t.connect(host, port, first_party), 90_000).await {
                Some(stream) => Stream::Tor(stream?),
                None => return Err(format!("Tor could not reach {host}:{port} within 90 seconds")),
            },
            #[cfg(target_arch = "wasm32")]
            Route::Wisp(m) => Stream::Wisp(m.connect(host, port).await?),
        };
        let io = if tls {
            match with_timeout(TlsConn::connect(stream, host, self.tls.clone()), 20_000).await {
                Some(r) => Io::Tls(Box::new(r?)),
                None => return Err(format!("The TLS handshake with {host} timed out")),
            }
        } else {
            Io::Plain(stream)
        };
        Ok(Conn { io, buf: vec![] })
    }

    async fn exchange(&self, conn: &mut Conn, request: &[u8], method: &str) -> Result<(ResponseHead, Vec<u8>, bool), ExchangeError> {
        conn.write(request).await.map_err(ExchangeError::Stale)?;
        let mut buf: Vec<u8> = Vec::new();
        let mut got_any = false;
        let (head, mut rest) = loop {
            if let Some((head, len)) = http::parse_head(&buf).map_err(ExchangeError::Fatal)? {
                let rest = buf.split_off(len);
                if (100..200).contains(&head.status) && head.status != 101 {
                    buf = rest;
                    continue;
                }
                break (head, rest);
            }
            match conn.read().await {
                Ok(Some(chunk)) => {
                    got_any = true;
                    buf.extend_from_slice(&chunk);
                }
                Ok(None) if !got_any => return Err(ExchangeError::Stale("The server closed the connection".into())),
                Ok(None) => return Err(ExchangeError::Fatal("The server closed the connection mid-response".into())),
                Err(e) if !got_any => return Err(ExchangeError::Stale(e)),
                Err(e) => return Err(ExchangeError::Fatal(e)),
            }
        };
        let framing = http::framing(method, &head).map_err(ExchangeError::Fatal)?;
        let mut body = Vec::new();
        let mut leftover = Vec::new();
        match framing {
            Framing::None => leftover = rest,
            Framing::Length(len) => {
                while rest.len() < len {
                    match conn.read().await.map_err(ExchangeError::Fatal)? {
                        Some(chunk) => rest.extend_from_slice(&chunk),
                        None => return Err(ExchangeError::Fatal("The response ended early".into())),
                    }
                }
                leftover = rest.split_off(len);
                body = rest;
            }
            Framing::Chunked => {
                let mut dec = http::ChunkedDecoder::default();
                let mut input = rest;
                loop {
                    let used = dec.feed(&input, &mut body).map_err(ExchangeError::Fatal)?;
                    if dec.done {
                        leftover = input.split_off(used);
                        break;
                    }
                    match conn.read().await.map_err(ExchangeError::Fatal)? {
                        Some(chunk) => input = chunk,
                        None => return Err(ExchangeError::Fatal("The chunked response ended early".into())),
                    }
                }
            }
            Framing::Close => {
                body = rest;
                while let Some(chunk) = conn.read().await.map_err(ExchangeError::Fatal)? {
                    body.extend_from_slice(&chunk);
                    if body.len() > http::MAX_BODY {
                        return Err(ExchangeError::Fatal("Response body is too large".into()));
                    }
                }
            }
        }
        let reusable = http::keep_alive(&head, framing) && leftover.is_empty();
        conn.buf = leftover;
        let body = http::decode_content(head.header("content-encoding"), body).map_err(ExchangeError::Fatal)?;
        Ok((head, body, reusable))
    }

    async fn acquire(&self, key: &str, dest: &str) -> SlotGuard<'_> {
        // Render-blocking resources first: documents, stylesheets, fonts, then scripts and data,
        // then images.
        let priority = match dest {
            "document" => 0,
            "style" => 1,
            "font" => 2,
            "script" | "empty" => 3,
            _ => 4,
        };
        let ticket = self.seq.get();
        self.seq.set(ticket + 1);
        let _ticket = Ticket { client: self, key: key.to_string(), ticket };
        poll_fn(|cx| {
            let mut active = self.active.borrow_mut();
            let n = active.entry(key.to_string()).or_default();
            let mut waiters = self.waiters.borrow_mut();
            let queue = waiters.entry(key.to_string()).or_default();
            queue.retain(|(_, t, _)| *t != ticket);
            let ahead = queue.iter().any(|(p, t, _)| (*p, *t) < (priority, ticket));
            if *n < PER_HOST && !ahead {
                *n += 1;
                // Free slots left: let the next waiter in line take one too.
                if *n < PER_HOST {
                    if let Some((_, _, w)) = queue.iter().min_by_key(|(p, t, _)| (*p, *t)) {
                        w.wake_by_ref();
                    }
                }
                Poll::Ready(())
            } else {
                queue.push((priority, ticket, cx.waker().clone()));
                Poll::Pending
            }
        })
        .await;
        SlotGuard { client: self, key: key.to_string() }
    }
}

struct SlotGuard<'a> {
    client: &'a Client,
    key: String,
}

impl Drop for SlotGuard<'_> {
    fn drop(&mut self) {
        let mut active = self.client.active.borrow_mut();
        if let Some(n) = active.get_mut(&self.key) {
            *n = n.saturating_sub(1);
            if *n == 0 {
                active.remove(&self.key);
            }
        }
        drop(active);
        // Wake the first waiter in priority order; it removes its own entry when polled.
        if let Some(waiters) = self.client.waiters.borrow().get(&self.key) {
            if let Some((_, _, w)) = waiters.iter().min_by_key(|(p, t, _)| (*p, *t)) {
                w.wake_by_ref();
            }
        }
    }
}

/// Removes a waiter's queue entry if its request is dropped while waiting.
struct Ticket<'a> {
    client: &'a Client,
    key: String,
    ticket: u64,
}

impl Drop for Ticket<'_> {
    fn drop(&mut self) {
        let mut waiters = self.client.waiters.borrow_mut();
        if let Some(q) = waiters.get_mut(&self.key) {
            let had = q.len();
            q.retain(|(_, t, _)| *t != self.ticket);
            if q.len() != had {
                if let Some((_, _, w)) = q.iter().min_by_key(|(p, t, _)| (*p, *t)) {
                    w.wake_by_ref();
                }
            }
            if q.is_empty() {
                waiters.remove(&self.key);
            }
        }
    }
}

/// Connections kept open for reuse, in the order they became idle, so the first is the one idle
/// longest. Each host keeps at most PER_HOST, all together at most MAX_IDLE, and one idle for
/// IDLE_MS is closed; past a cap the connection idle longest goes.
struct IdlePool<T> {
    idle: Vec<(String, T, f64)>,
}

impl<T> Default for IdlePool<T> {
    fn default() -> Self {
        IdlePool { idle: Vec::new() }
    }
}

impl<T> IdlePool<T> {
    /// The connection for `key` that became idle last, if one is left.
    fn take(&mut self, key: &str, now: f64) -> Option<T> {
        self.idle.retain(|(_, _, since)| now - since < IDLE_MS);
        let i = self.idle.iter().rposition(|(k, _, _)| k == key)?;
        Some(self.idle.remove(i).1)
    }

    fn put(&mut self, key: String, conn: T, now: f64) {
        self.idle.retain(|(_, _, since)| now - since < IDLE_MS);
        if self.idle.iter().filter(|(k, _, _)| *k == key).count() >= PER_HOST {
            let i = self.idle.iter().position(|(k, _, _)| *k == key).unwrap();
            self.idle.remove(i);
        }
        if self.idle.len() >= MAX_IDLE {
            self.idle.remove(0);
        }
        self.idle.push((key, conn, now));
    }
}

/// A future that resolves after `ms` milliseconds (uses the global `setTimeout`).
#[cfg(target_arch = "wasm32")]
pub fn sleep(ms: i32) -> wasm_bindgen_futures::JsFuture {
    let promise = js_sys::Promise::new(&mut |resolve, _| {
        let global = js_sys::global();
        if let Ok(f) = js_sys::Reflect::get(&global, &"setTimeout".into()) {
            if let Some(f) = f.dyn_ref::<js_sys::Function>() {
                let _ = f.call2(&global, &resolve, &JsValue::from(ms));
            }
        }
    });
    wasm_bindgen_futures::JsFuture::from(promise)
}

#[cfg(not(target_arch = "wasm32"))]
pub use direct::sleep;

/// Run a future with a deadline. `None` means it timed out.
pub async fn with_timeout<T>(fut: impl Future<Output = T>, ms: i32) -> Option<T> {
    let mut fut = pin!(fut);
    let mut timer = pin!(sleep(ms));
    poll_fn(|cx| {
        if let Poll::Ready(v) = fut.as_mut().poll(cx) {
            return Poll::Ready(Some(v));
        }
        if timer.as_mut().poll(cx).is_ready() {
            return Poll::Ready(None);
        }
        Poll::Pending
    })
    .await
}

#[allow(dead_code)]
fn _assert_rc(_: Rc<Client>) {}

/// HTTPS-only for one hop of `req`. Only the person's own request counts as typed, not where it
/// redirects.
fn https_only_hop(req: &FetchRequest, url: &mut Url, hop: usize, exceptions: &mut HashSet<String>) -> Result<(), String> {
    let top_level = req.mode == Mode::Navigate && req.dest == "document";
    policy::https_only(url, hop == 0 && req.typed, top_level, req.initiator.as_ref(), exceptions)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_cookie_string_with_a_control_character_is_ignored_whole() {
        let client = Client::direct(Policy::public(), None);
        let url = Url::parse("https://a.test/").unwrap();
        let set_cookie = ["a=1", "z=x\0y", "q=\u{7f}", "n\u{1}=1"];
        let head = ResponseHead { status: 200, reason: "OK".into(), headers: set_cookie.iter().map(|v| ("Set-Cookie".to_string(), v.to_string())).collect() };
        client.store_cookies(&url, &head);
        client.set_script_cookie(&url, "s=1\0");
        client.set_script_cookie(&url, "b=2");
        let mut got: Vec<String> = client.script_cookies(&url).split("; ").map(String::from).collect();
        got.sort();
        assert_eq!(got, ["a=1", "b=2"]);
    }

    #[test]
    fn the_cookie_jar_is_capped() {
        let client = Client::direct(Policy::public(), None);
        let site = |i: usize| Url::parse(&format!("https://s{i}.test/")).unwrap();
        for i in 0..MAX_COOKIES + 10 {
            client.set_script_cookie(&site(i), "a=1");
        }
        // Each is a site of its own: past the cap the least recently used go, and new ones stay.
        assert_eq!(count(&client), MAX_COOKIES);
        assert_eq!(client.script_cookies(&site(MAX_COOKIES + 9)), "a=1", "a new cookie is not refused");
        assert_eq!((client.script_cookies(&site(9)).as_str(), client.script_cookies(&site(10)).as_str()), ("", "a=1"));
        // Cookies already there can still be replaced or removed, and a removed one makes room.
        client.set_script_cookie(&site(10), "a=2");
        assert_eq!(client.script_cookies(&site(10)), "a=2");
        client.set_script_cookie(&site(11), "a=; Max-Age=0");
        assert_eq!(client.script_cookies(&site(11)), "");
        let head = ResponseHead { status: 200, reason: "OK".into(), headers: vec![("Set-Cookie".into(), "b=1".into())] };
        client.store_cookies(&site(MAX_COOKIES + 20), &head);
        assert_eq!(client.script_cookies(&site(MAX_COOKIES + 20)), "b=1");
        assert_eq!(count(&client), MAX_COOKIES);
        assert_eq!(client.script_cookies(&site(12)), "a=1", "the removed cookie made room");
        // A cookie over 4096 bytes is ignored, whoever sets it.
        let big = format!("c={}", "x".repeat(MAX_COOKIE_BYTES));
        client.set_script_cookie(&site(10), &big);
        client.store_cookies(&site(10), &ResponseHead { headers: vec![("Set-Cookie".into(), big.clone())], ..head.clone() });
        assert_eq!(client.script_cookies(&site(10)), "a=2");
        // And the total size: 4000-byte cookies fill 4 MB after about a thousand, and the newest
        // stay.
        let client = Client::direct(Policy::public(), None);
        let value = format!("d={}", "y".repeat(4000));
        for i in 0..1100 {
            client.set_script_cookie(&site(i), &value);
        }
        let bytes = client.jar.borrow().bytes();
        assert!(bytes <= MAX_JAR_BYTES && count(&client) < 1100, "{bytes}");
        assert_eq!((client.script_cookies(&site(0)).as_str(), client.script_cookies(&site(1099)).as_str()), ("", value.as_str()));
    }
    #[test]
    fn one_site_cannot_push_another_sites_cookies_out() {
        // A page on one site sets as many cookies as the whole jar holds. Another site's login
        // cookies, set before and after, are kept and sent.
        let client = Client::direct(Policy::public(), None);
        client.store_cookies(&url("https://bank.test/"), &set_cookie(&["old=1; Path=/; HttpOnly; Secure"]));
        let evil = url("https://evil.test/");
        for i in 0..MAX_COOKIES {
            client.set_script_cookie(&evil, &format!("c{i}=1; Max-Age=31536000"));
        }
        client.store_cookies(&url("https://bank.test/"), &set_cookie(&["sid=login; Path=/; HttpOnly; Secure"]));
        assert_eq!(sent(&client, "https://bank.test/"), "old=1; sid=login");
        let kept = client.script_cookies(&evil);
        assert_eq!(kept.split("; ").count(), MAX_SITE_COOKIES);
        assert!(kept.ends_with(&format!("; c{}=1", MAX_COOKIES - 1)), "the newest stay");
    }

    #[test]
    fn a_site_over_its_cap_loses_its_least_recently_used_cookie() {
        let client = Client::direct(Policy::public(), None);
        let page = url("https://a.test/");
        client.set_script_cookie(&page, "first=1; Path=/keep");
        for i in 0..MAX_SITE_COOKIES - 1 {
            client.set_script_cookie(&page, &format!("o{i}=1; Path=/other"));
        }
        // Sent with a request, the first cookie is now used more recently than the others.
        assert_eq!(sent(&client, "https://a.test/keep"), "first=1");
        client.set_script_cookie(&page, "new=1; Path=/other");
        assert_eq!(count(&client), MAX_SITE_COOKIES);
        assert_eq!(sent(&client, "https://a.test/keep"), "first=1");
        let other = sent(&client, "https://a.test/other");
        assert!(other.starts_with("o1=1; ") && other.ends_with("; new=1") && !other.contains("o0="), "{other}");
        // Cookies without Secure go first.
        let client = Client::direct(Policy::public(), None);
        client.set_script_cookie(&page, "s=1; Secure");
        for i in 0..MAX_SITE_COOKIES {
            client.set_script_cookie(&page, &format!("p{i}=1"));
        }
        assert!(client.script_cookies(&page).starts_with("s=1; p1=1; "));
        // A page's script never pushes out an HttpOnly cookie.
        let client = Client::direct(Policy::public(), None);
        client.store_cookies(&page, &set_cookie(&["sid=1; HttpOnly"]));
        for i in 0..MAX_SITE_COOKIES * 2 {
            client.set_script_cookie(&page, &format!("p{i}=1"));
        }
        assert_eq!(count(&client), MAX_SITE_COOKIES);
        assert!(sent(&client, "https://a.test/").starts_with("sid=1; "));
        // Nor does a page on plain HTTP push out a Secure cookie: with nothing else to push out,
        // its cookie is refused.
        let client = Client::direct(Policy::public(), None);
        for i in 0..MAX_SITE_COOKIES {
            client.store_cookies(&page, &set_cookie(&[&format!("s{i}=1; Secure")]));
        }
        client.store_cookies(&url("http://a.test/"), &set_cookie(&["plain=1"]));
        assert_eq!((count(&client), sent(&client, "http://a.test/").as_str()), (MAX_SITE_COOKIES, ""));
        // A site also keeps at most MAX_SITE_BYTES.
        let client = Client::direct(Policy::public(), None);
        let value = "v".repeat(4000);
        for i in 0..100 {
            client.set_script_cookie(&page, &format!("b{i}={value}"));
        }
        let all = client.script_cookies(&page);
        assert!(all.len() <= MAX_SITE_BYTES && count(&client) < 100 && all.ends_with(&format!("b99={value}")), "{}", count(&client));
    }

    /// `per` cookies from each of `n` sites, `https://s00.test/` and on.
    fn fill_sites(client: &Client, n: usize, per: usize, flags: &str) {
        for s in 0..n {
            let site = url(&format!("https://s{s:02}.test/"));
            for i in 0..per {
                client.store_cookies(&site, &set_cookie(&[&format!("k{i}=1; Path=/{flags}")]));
            }
        }
    }

    #[test]
    fn at_the_global_cap_the_site_with_the_most_cookies_loses_them() {
        // Seventeen sites fill the jar and use their cookies again and again, after the bank's
        // login was last used. The bank keeps it and can add another.
        let client = Client::direct(Policy::public(), None);
        let use_all = |client: &Client| (0..17).for_each(|s| drop(sent(client, &format!("https://s{s:02}.test/"))));
        fill_sites(&client, 17, MAX_SITE_COOKIES, "; Secure");
        client.store_cookies(&url("https://bank.test/"), &set_cookie(&["sid=1; Path=/; Secure; HttpOnly"]));
        assert_eq!(sent(&client, "https://bank.test/"), "sid=1");
        use_all(&client);
        for s in 0..17 {
            for i in 0..10 {
                client.store_cookies(&url(&format!("https://s{s:02}.test/")), &set_cookie(&[&format!("n{i}=1; Path=/; Secure")]));
            }
        }
        use_all(&client);
        client.store_cookies(&url("https://bank.test/"), &set_cookie(&["csrf=1; Path=/; Secure"]));
        assert_eq!((sent(&client, "https://bank.test/").as_str(), count(&client)), ("sid=1; csrf=1", MAX_COOKIES));
        // Filled by size, the site with the most bytes loses them, not the one with the most
        // cookies.
        let client = Client::direct(Policy::public(), None);
        let many = url("https://many.test/");
        for i in 0..170 {
            client.store_cookies(&many, &set_cookie(&[&format!("m{i}=1; Path=/")]));
        }
        let value = "v".repeat(4000);
        for s in 0..17 {
            for i in 0..64 {
                client.store_cookies(&url(&format!("https://s{s:02}.test/")), &set_cookie(&[&format!("b{i}={value}; Path=/")]));
            }
        }
        assert!(client.jar.borrow().bytes() <= MAX_JAR_BYTES && count(&client) < 17 * 64 + 170);
        assert_eq!(sent(&client, "https://many.test/").split("; ").count(), 170);
    }

    #[test]
    fn other_sites_filling_the_jar_do_not_block_a_new_cookie() {
        // Before, a script's cookie could push out no HttpOnly cookie and a cookie from a page on
        // plain HTTP no Secure one, so a jar full of such cookies refused both.
        let client = Client::direct(Policy::public(), None);
        fill_sites(&client, 17, MAX_SITE_COOKIES, "; Secure; HttpOnly");
        assert_eq!(count(&client), MAX_COOKIES);
        client.set_script_cookie(&url("https://fresh.test/"), "pref=1");
        assert_eq!(client.script_cookies(&url("https://fresh.test/")), "pref=1");
        client.store_cookies(&url("http://plain.test/"), &set_cookie(&["sid=1; Path=/"]));
        assert_eq!(sent(&client, "http://plain.test/"), "sid=1");
        assert_eq!(count(&client), MAX_COOKIES);
        // A site's own HttpOnly cookies still never make room for its script's cookie, even when
        // it holds the most cookies: the next site gives one up.
        let client = Client::direct(Policy::public(), None);
        let big = url("https://big.test/");
        for i in 0..MAX_SITE_COOKIES - 1 {
            client.store_cookies(&big, &set_cookie(&[&format!("h{i}=1; Path=/; HttpOnly")]));
        }
        fill_sites(&client, 17, 165, "");
        for i in 0..MAX_COOKIES - (MAX_SITE_COOKIES - 1) - 17 * 165 {
            client.store_cookies(&url("https://s17.test/"), &set_cookie(&[&format!("k{i}=1")]));
        }
        assert_eq!(count(&client), MAX_COOKIES);
        client.set_script_cookie(&big, "x=1");
        assert_eq!(client.script_cookies(&big), "x=1");
        assert_eq!((sent(&client, "https://big.test/").split("; ").count(), count(&client)), (MAX_SITE_COOKIES, MAX_COOKIES));
    }

    #[test]
    fn removed_replaced_and_cleared_cookies_free_their_room() {
        // A 4 KB cookie replaced 100 times and 60 removed ones leave room for 60 more of the
        // site's 256 KB, and clearing the jar leaves room for a full site again.
        let client = Client::direct(Policy::public(), None);
        let page = url("https://a.test/");
        let value = "v".repeat(4000);
        for _ in 0..100 {
            client.store_cookies(&page, &set_cookie(&[&format!("r={value}")]));
        }
        for i in 0..60 {
            client.store_cookies(&page, &set_cookie(&[&format!("d{i:02}={value}")]));
        }
        for i in 0..60 {
            client.store_cookies(&page, &set_cookie(&[&format!("d{i:02}=; Max-Age=0")]));
        }
        for i in 0..60 {
            client.store_cookies(&page, &set_cookie(&[&format!("n{i:02}={value}")]));
        }
        assert_eq!(count(&client), 61);
        client.clear_cookies();
        for i in 0..MAX_SITE_COOKIES {
            client.store_cookies(&page, &set_cookie(&[&format!("k{i}=1")]));
        }
        assert_eq!(count(&client), MAX_SITE_COOKIES);
        assert!(sent(&client, "https://a.test/").starts_with("k0=1; "));
    }

    #[test]
    fn the_site_table_forgets_a_site_with_no_cookies_left() {
        let client = Client::direct(Policy::public(), None);
        let sites = |client: &Client| client.jar.borrow().sites();
        // Its last cookie removed,
        client.store_cookies(&url("https://a.test/"), &set_cookie(&["x=1"]));
        client.store_cookies(&url("https://a.test/"), &set_cookie(&["x=; Max-Age=0"]));
        assert_eq!(sites(&client), 0);
        // pushed out of a full jar,
        for i in 0..MAX_COOKIES + 10 {
            client.store_cookies(&url(&format!("https://s{i}.test/")), &set_cookie(&["a=1"]));
        }
        assert_eq!(sites(&client), MAX_COOKIES);
        // or expired and cleared out to make room.
        client.store_cookies(&url("https://s20.test/"), &set_cookie(&["a=1; Max-Age=1"]));
        std::thread::sleep(std::time::Duration::from_millis(1100));
        client.store_cookies(&url("https://new.test/"), &set_cookie(&["a=1"]));
        assert_eq!((sites(&client), count(&client)), (MAX_COOKIES, MAX_COOKIES));
    }

    #[test]
    fn a_host_with_a_trailing_dot_is_the_same_site() {
        let client = Client::direct(Policy::public(), None);
        for host in ["https://s00.com/", "https://s00.com./"] {
            for i in 0..MAX_SITE_COOKIES {
                client.store_cookies(&url(host), &set_cookie(&[&format!("k{i}=1")]));
            }
        }
        assert_eq!(count(&client), MAX_SITE_COOKIES);
    }

    #[test]
    fn at_the_global_cap_the_least_recently_used_cookies_go() {
        let client = Client::direct(Policy::public(), None);
        let site = |i: usize| url(&format!("https://s{i}.test/"));
        for i in 0..MAX_COOKIES {
            client.store_cookies(&site(i), &set_cookie(&["a=1"]));
        }
        assert_eq!(sent(&client, "https://s0.test/"), "a=1");
        client.store_cookies(&site(MAX_COOKIES), &set_cookie(&["a=1"]));
        assert_eq!(count(&client), MAX_COOKIES);
        assert_eq!(sent(&client, &format!("https://s{MAX_COOKIES}.test/")), "a=1", "a new cookie is not refused");
        assert_eq!(sent(&client, "https://s0.test/"), "a=1", "used recently");
        assert_eq!(sent(&client, "https://s1.test/"), "", "the least recently used");
        // A page's script cannot push out an HttpOnly cookie there either, a server's header can.
        let client = Client::direct(Policy::public(), None);
        client.store_cookies(&url("https://bank.test/"), &set_cookie(&["sid=1; HttpOnly"]));
        for i in 1..MAX_COOKIES {
            client.store_cookies(&site(i), &set_cookie(&["a=1"]));
        }
        client.set_script_cookie(&url("https://evil.test/"), "e=1");
        assert_eq!(sent(&client, "https://s1.test/"), "", "the least recently used cookie a script may push out");
        client.store_cookies(&url("https://evil.test/"), &set_cookie(&["f=1"]));
        assert_eq!(sent(&client, "https://bank.test/"), "", "a server's header pushes out the least recently used one");
        assert_eq!(count(&client), MAX_COOKIES);
    }

    #[test]
    fn a_saved_jar_over_the_caps_is_cut_down_when_loaded() {
        // A jar saved before the per-site cap (the web panel keeps it across restarts), in the
        // format it was saved in: one site's cookies filling the jar, and another site's login.
        let cookie = |name: &str, domain: &str, flags: &str| format!(r#"{{"raw_cookie":"{name}=1{flags}","path":["/",true],"domain":{{"HostOnly":"{domain}"}},"expires":"SessionEnd"}}"#);
        let mut list: Vec<String> = (0..MAX_COOKIES - 1).map(|i| cookie(&format!("c{i}"), "evil.test", "; Path=/")).collect();
        list.push(cookie("sid", "bank.test", "; HttpOnly; Secure; Path=/"));
        let client = Client::direct(Policy::public(), Some(&format!("[{}]", list.join(","))));
        assert_eq!(sent(&client, "https://bank.test/"), "sid=1");
        assert_eq!(client.script_cookies(&url("https://evil.test/")).split("; ").count(), MAX_SITE_COOKIES);
    }


    #[test]
    fn a_saved_jar_is_numbered_again_and_cut_to_one_of_each_cookie_when_loaded() {
        let cookie = |name: &str, host: &str, times: &str| format!(r#"{{"raw_cookie":"{name}=1; Path=/","path":["/",true],"domain":{{"HostOnly":"{host}"}},"expires":"SessionEnd"{times}}}"#);
        // Times at the top of the range do not overflow the jar's clock. They become 0 to n in
        // the same order, and a cookie set after loading is newer than every loaded one.
        let max = u64::MAX;
        let saved = [cookie("m", "a.test", &format!(r#","created":{max},"used":{max}"#)), cookie("a", "a.test", r#","created":0,"used":5"#), cookie("b", "a.test", r#","created":7,"used":1"#)];
        let client = Client::direct(Policy::public(), Some(&format!("[{}]", saved.join(","))));
        let times: Vec<(String, u64, u64)> = serde_json::from_str::<Vec<serde_json::Value>>(&client.cookies_json()).unwrap().iter().map(|c| (c["raw_cookie"].as_str().unwrap()[..1].to_string(), c["created"].as_u64().unwrap(), c["used"].as_u64().unwrap())).collect();
        assert_eq!(times, [("a".into(), 0, 1), ("b".into(), 1, 0), ("m".into(), 2, 2)]);
        client.store_cookies(&url("https://a.test/"), &set_cookie(&["n=1; Path=/"]));
        assert_eq!(sent(&client, "https://a.test/"), "a=1; b=1; m=1; n=1");
        // A cookie listed twice is kept once, so removing it removes it.
        let one = cookie("d", "a.test", "");
        let client = Client::direct(Policy::public(), Some(&format!("[{one},{one}]")));
        assert_eq!(count(&client), 1);
        client.store_cookies(&url("https://a.test/"), &set_cookie(&["d=; Path=/; Max-Age=0"]));
        assert_eq!((count(&client), sent(&client, "https://a.test/").as_str()), (0, ""));
        // Of a list longer than the jar holds, the most recently used are kept.
        let n = MAX_COOKIES + 5;
        let list: Vec<String> = (0..n).map(|i| cookie(&format!("c{i}"), &format!("s{i}.test"), &format!(r#","created":{i},"used":{}"#, n - i))).collect();
        let client = Client::direct(Policy::public(), Some(&format!("[{}]", list.join(","))));
        assert_eq!(count(&client), MAX_COOKIES);
        assert_eq!((sent(&client, &format!("https://s{}.test/", MAX_COOKIES - 1)).as_str(), sent(&client, &format!("https://s{}.test/", n - 1)).as_str()), (format!("c{}=1", MAX_COOKIES - 1).as_str(), ""));
    }

    use crate::net::cookies::{MAX_COOKIES, MAX_COOKIE_BYTES, MAX_JAR_BYTES, MAX_SITE_BYTES, MAX_SITE_COOKIES};

    #[test]
    fn idle_connections_are_capped() {
        let mut pool = IdlePool::default();
        for i in 0..10 {
            pool.put("a".into(), i, 0.0);
        }
        assert_eq!(pool.idle.len(), PER_HOST);
        assert_eq!(pool.take("a", 1.0), Some(9), "the most recently used first");
        assert_eq!(pool.take("b", 1.0), None);
        for h in 0..100 {
            pool.put(format!("h{h}"), 100 + h, 2.0);
        }
        // The five left for "a" and h0 to h35 were idle longest.
        assert_eq!(pool.idle.len(), MAX_IDLE);
        assert_eq!((pool.take("a", 3.0), pool.take("h35", 3.0), pool.take("h36", 3.0)), (None, None, Some(136)));
        assert_eq!(pool.take("h50", 2.0 + IDLE_MS), None, "closed after IDLE_MS");
        assert!(pool.idle.is_empty());
    }

    #[test]
    fn request_slots_leave_nothing_behind() {
        // Each host has an entry while requests to it run or wait, and none after.
        use std::future::Future;
        let client = Client::direct(Policy::public(), None);
        let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
        for i in 0..20 {
            let key = format!("https://h{i}.test:443");
            let mut slots = vec![];
            for _ in 0..PER_HOST {
                let mut slot = Box::pin(client.acquire(&key, "image"));
                let std::task::Poll::Ready(slot) = slot.as_mut().poll(&mut cx) else { panic!("no free slot") };
                slots.push(slot);
            }
            let mut waiting = Box::pin(client.acquire(&key, "image"));
            assert!(waiting.as_mut().poll(&mut cx).is_pending());
            assert_eq!((client.active.borrow()[&key], client.waiters.borrow()[&key].len()), (PER_HOST, 1));
            drop(waiting);
            drop(slots);
        }
        let (active, waiters) = (client.active.borrow(), client.waiters.borrow());
        assert!(active.is_empty() && waiters.is_empty(), "{} hosts active, {} with waiters", active.len(), waiters.len());
    }

    fn count(client: &Client) -> usize {
        client.jar.borrow().len()
    }

    fn url(s: &str) -> Url {
        Url::parse(s).unwrap()
    }

    fn set_cookie(values: &[&str]) -> ResponseHead {
        ResponseHead { status: 200, reason: "OK".into(), headers: values.iter().map(|v| ("Set-Cookie".to_string(), v.to_string())).collect() }
    }

    /// The Cookie header of a request to `to` typed into the address bar.
    fn sent(client: &Client, to: &str) -> String {
        client.cookie_header(&url(to), None, Context::Navigation { safe_method: true }).unwrap_or_default()
    }

    #[test]
    fn a_host_only_cookie_is_a_cookie_of_its_own() {
        let client = Client::direct(Policy::public(), None);
        client.store_cookies(&url("https://example.test/"), &set_cookie(&["sid=real; Path=/"]));
        // A sibling sets the same name for the whole site: a second cookie, not a replacement.
        client.store_cookies(&url("https://sibling.example.test/"), &set_cookie(&["sid=evil; Domain=example.test; Path=/"]));
        assert_eq!(sent(&client, "https://example.test/"), "sid=real; sid=evil");
        assert_eq!(sent(&client, "https://sibling.example.test/"), "sid=evil", "a host-only cookie stays with its host");
        // The same for the site itself, with and without Domain. A replaced cookie keeps its
        // place, and removing one leaves the other.
        let site = url("https://example.test/");
        client.store_cookies(&site, &set_cookie(&["x=1", "x=2; Domain=example.test"]));
        assert_eq!(sent(&client, "https://example.test/"), "sid=real; sid=evil; x=1; x=2");
        client.store_cookies(&site, &set_cookie(&["x=3"]));
        assert_eq!(sent(&client, "https://example.test/"), "sid=real; sid=evil; x=3; x=2");
        client.store_cookies(&site, &set_cookie(&["x=; Domain=example.test; Max-Age=0"]));
        assert_eq!(sent(&client, "https://example.test/"), "sid=real; sid=evil; x=3");
        // Scripts of other hosts do not see a host-only cookie.
        client.set_script_cookie(&url("https://a.example.test/"), "h=1");
        assert_eq!(client.script_cookies(&url("https://b.example.test/")), "sid=evil");
        assert_eq!(client.script_cookies(&url("https://a.example.test/")), "sid=evil; h=1");
    }

    #[test]
    fn the_cookie_header_lists_longer_paths_first_then_older_cookies() {
        let client = Client::direct(Policy::public(), None);
        for (i, name) in ["k", "c", "x", "a", "q", "m", "b", "z"].iter().enumerate() {
            let path = ["/", "/docs", "/docs/api"][i % 3];
            client.store_cookies(&url("https://a.test/"), &set_cookie(&[&format!("{name}={i}; Path={path}")]));
        }
        let order = "x=2; m=5; c=1; q=4; z=7; k=0; a=3; b=6";
        assert_eq!(sent(&client, "https://a.test/docs/api/x"), order);
        assert_eq!(client.script_cookies(&url("https://a.test/docs/api/x")), order);
        // Kept when the jar is saved and loaded again.
        let again = Client::direct(Policy::public(), Some(&client.cookies_json()));
        assert_eq!(sent(&again, "https://a.test/docs/api/x"), order);
    }

    #[test]
    fn cookie_name_prefixes_are_enforced() {
        let client = Client::direct(Policy::public(), None);
        let page = url("https://a.test/page");
        let headers = [
            "__Secure-ok=1; Secure",
            "__Secure-no=1",
            "__SECURE-no2=1",
            "__Host-ok=1; Secure; Path=/",
            "__Host-domain=1; Secure; Path=/; Domain=a.test",
            "__Host-nopath=1; Secure",
            "__Host-subpath=1; Secure; Path=/dir",
            "__Host-insecure=1; Path=/",
            "__host-ok2=1; Secure; Path=/",
        ];
        client.store_cookies(&page, &set_cookie(&headers));
        for write in ["__Host-script=1; Path=/", "__Host-script2=1; Secure; Path=/", "__Secure-script=1"] {
            client.set_script_cookie(&page, write);
        }
        assert_eq!(client.script_cookies(&url("https://a.test/dir/x")), "__Secure-ok=1; __Host-ok=1; __host-ok2=1; __Host-script2=1");
    }

    #[test]
    fn an_insecure_page_cannot_set_or_overwrite_a_secure_cookie() {
        let client = Client::direct(Policy::public(), None);
        client.store_cookies(&url("https://example.test/"), &set_cookie(&["sid=real; Secure; Path=/"]));
        let insecure = url("http://example.test/");
        client.store_cookies(&insecure, &set_cookie(&["sid=evil; Path=/", "sid=evil; Path=/sub", "t=1; Secure", "other=1"]));
        client.store_cookies(&url("http://sub.example.test/"), &set_cookie(&["sid=evil; Domain=example.test"]));
        client.set_script_cookie(&insecure, "sid=evil");
        assert_eq!(sent(&client, "https://example.test/sub/x"), "sid=real; other=1");
        assert_eq!(sent(&client, "http://example.test/sub/x"), "other=1");
        // A secure page may replace it.
        client.store_cookies(&url("https://example.test/"), &set_cookie(&["sid=new; Secure; Path=/"]));
        assert_eq!(sent(&client, "https://example.test/"), "sid=new; other=1");
    }

    #[test]
    fn scripts_cannot_replace_expire_or_shadow_an_httponly_cookie() {
        let client = Client::direct(Policy::public(), None);
        let page = url("https://bank.test/account/home");
        client.store_cookies(&page, &set_cookie(&["sid=secret; Path=/; HttpOnly", "tok=1; Path=/app; HttpOnly"]));
        let writes = ["sid=evil; Path=/", "sid=evil; Path=/account", "sid=evil; Path=/; Domain=bank.test", "sid=; Path=/; Max-Age=0", "sid=evil; Path=/; HttpOnly", "tok=evil; Path=/app/deeper"];
        for write in writes {
            client.set_script_cookie(&page, write);
        }
        client.set_script_cookie(&url("https://www.bank.test/"), "sid=evil; Domain=bank.test; Path=/");
        assert_eq!(client.script_cookies(&page), "");
        assert_eq!(client.script_cookies(&url("https://www.bank.test/")), "");
        // A same-name cookie on a path the HttpOnly cookie does not cover is allowed. Under that
        // cookie's path the HttpOnly one is listed first.
        client.set_script_cookie(&page, "tok=2; Path=/");
        assert_eq!(sent(&client, "https://bank.test/app/x"), "tok=1; sid=secret; tok=2");
    }

    #[test]
    fn a_domain_cookie_for_a_public_suffix_is_refused() {
        // Suffixes the list has by a wildcard rule (np, ck), by name (co.uk) or not at all (a
        // top-level name it does not list, such as test): no page under one sets a cookie for it.
        let client = Client::direct(Policy::public(), None);
        let cases = [
            ("https://evil.com.np/", "t=1; Domain=np; Path=/", "https://bank.com.np/"),
            ("https://evil.co.ck/", "t=1; Domain=ck; Path=/", "https://bank.co.ck/"),
            ("https://a.co.uk/", "t=1; Domain=co.uk; Path=/", "https://b.co.uk/"),
            ("https://a.example.test/", "t=1; Domain=test; Path=/", "https://b.test/"),
        ];
        for (from, cookie, to) in cases {
            client.store_cookies(&url(from), &set_cookie(&[cookie]));
            assert_eq!((sent(&client, from), sent(&client, to)), (String::new(), String::new()), "{cookie} from {from}");
        }
        assert_eq!(count(&client), 0);
        // A registrable domain may be the Domain. A host that is a suffix itself may name itself,
        // and the cookie is its own alone, as is one without Domain.
        client.store_cookies(&url("https://a.example.com/"), &set_cookie(&["s=1; Domain=example.com; Path=/"]));
        assert_eq!(sent(&client, "https://www.example.com/"), "s=1");
        client.store_cookies(&url("http://localhost/"), &set_cookie(&["l=1; Domain=localhost; Path=/", "h=1; Path=/"]));
        assert_eq!((sent(&client, "http://localhost/").as_str(), sent(&client, "http://a.localhost/").as_str()), ("l=1; h=1", ""));
        client.store_cookies(&url("http://127.0.0.1/"), &set_cookie(&["v4=1; Path=/"]));
        assert_eq!(sent(&client, "http://127.0.0.1/"), "v4=1");
        // A saved jar with such cookies loads without them, whatever the case of the domain. An
        // IP address is not a suffix.
        let saved = |domain: &str| format!(r#"{{"raw_cookie":"t=1; Domain={domain}; Path=/","path":["/",true],"domain":{{"Suffix":"{domain}"}},"expires":"SessionEnd"}}"#);
        let list: Vec<String> = ["ck", "np", "co.uk", "Co.Uk", "test", "example.com", "[2001:db8::1]"].iter().map(|d| saved(d)).collect();
        let client = Client::direct(Policy::public(), Some(&format!("[{}]", list.join(","))));
        assert_eq!(count(&client), 2);
        assert_eq!(sent(&client, "https://bank.co.ck/"), "");
        assert_eq!((sent(&client, "https://www.example.com/").as_str(), sent(&client, "https://[2001:db8::1]/").as_str()), ("t=1", "t=1"));
    }

    #[test]
    fn a_domain_above_the_hosts_own_site_is_refused() {
        // amazonaws.com is not on the public suffix list and s3.amazonaws.com is, so a host under
        // s3.amazonaws.com is a site of its own and may not set a cookie for all of amazonaws.com,
        // whether its server or its script sets it. Nor may a host under x.kawasaki.jp (by the
        // rule *.kawasaki.jp) set one for kawasaki.jp. s3.amazonaws.com itself is a suffix.
        let client = Client::direct(Policy::public(), None);
        let evil = url("https://evil.s3.amazonaws.com/");
        client.store_cookies(&evil, &set_cookie(&["t=1; Domain=amazonaws.com; Path=/", "p=1; Domain=s3.amazonaws.com; Path=/"]));
        client.set_script_cookie(&evil, "s=1; Domain=amazonaws.com; Path=/");
        client.store_cookies(&url("https://evil.x.kawasaki.jp/"), &set_cookie(&["k=1; Domain=kawasaki.jp; Path=/"]));
        assert_eq!(count(&client), 0);
        for to in ["https://bank.execute-api.us-east-1.amazonaws.com/", "https://other.s3.amazonaws.com/", "https://kawasaki.jp/", "https://y.x.kawasaki.jp/"] {
            assert_eq!(sent(&client, to), "", "{to}");
        }
        // A Domain within the host's own site is kept, the site's name or one under it, and a
        // host under s3.amazonaws.com may name itself.
        let page = url("https://a.b.example.com/");
        client.store_cookies(&page, &set_cookie(&["d=1; Domain=b.example.com; Path=/", "e=1; Domain=example.com; Path=/"]));
        client.set_script_cookie(&page, "f=1; Domain=b.example.com; Path=/");
        assert_eq!((sent(&client, "https://c.b.example.com/").as_str(), sent(&client, "https://www.example.com/").as_str()), ("d=1; e=1; f=1", "e=1"));
        client.store_cookies(&evil, &set_cookie(&["own=1; Domain=evil.s3.amazonaws.com; Path=/"]));
        assert_eq!(sent(&client, "https://x.evil.s3.amazonaws.com/"), "own=1");
    }

    #[test]
    fn a_script_cannot_create_an_httponly_cookie() {
        let client = Client::direct(Policy::public(), None);
        client.set_script_cookie(&url("https://a.test/"), "h=1; HttpOnly; Path=/");
        assert_eq!((count(&client), sent(&client, "https://a.test/").as_str()), (0, ""));
    }

    #[test]
    fn localhost_is_a_secure_page_for_cookies() {
        let client = Client::direct(Policy::public(), None);
        client.store_cookies(&url("http://localhost/"), &set_cookie(&["s=1; Secure; Path=/"]));
        assert_eq!(sent(&client, "http://localhost/"), "s=1");
    }

    #[test]
    fn the_httponly_and_secure_guards_hold_only_under_their_path_and_domain() {
        // A path that only starts with the same letters is not under /app, and a host that only
        // ends with the same letters is not under bank.test.
        let client = Client::direct(Policy::public(), None);
        client.store_cookies(&url("https://bank.test/app/"), &set_cookie(&["tok=1; Path=/app; HttpOnly", "sec=1; Path=/app; Secure"]));
        client.set_script_cookie(&url("https://bank.test/apple"), "tok=2; Path=/apple");
        client.set_script_cookie(&url("https://evilbank.test/"), "tok=3; Path=/app");
        client.store_cookies(&url("http://bank.test/apple"), &set_cookie(&["sec=2; Path=/apple"]));
        client.store_cookies(&url("http://evilbank.test/"), &set_cookie(&["sec=3; Path=/app"]));
        assert_eq!(client.script_cookies(&url("https://bank.test/apple")), "tok=2; sec=2");
        assert_eq!(client.script_cookies(&url("https://evilbank.test/app")), "tok=3; sec=3");
    }

    #[test]
    fn a_cookie_its_site_has_no_room_for_pushes_nothing_out() {
        // 65 HttpOnly cookies of 4 KB come close to the site's 256 KB. A large script cookie does
        // not fit even without the site's one small script cookie, so it is refused and the small
        // one stays.
        let client = Client::direct(Policy::public(), None);
        let page = url("https://a.test/");
        let value = "v".repeat(4000);
        for i in 0..65 {
            client.store_cookies(&page, &set_cookie(&[&format!("h{i:02}={value}; HttpOnly")]));
        }
        client.set_script_cookie(&page, "s=1");
        client.set_script_cookie(&page, &format!("big={value}"));
        assert_eq!((client.script_cookies(&page).as_str(), count(&client)), ("s=1", 66));
    }

    #[test]
    fn a_jar_saved_before_loads_with_its_host_only_flags() {
        // The format cookie_store wrote. The __Host- cookie without Secure and the Domain cookie
        // for a public suffix would be refused now, so they are dropped, and the expired one is
        // not sent.
        let old = r#"[{"raw_cookie":"a=1; Path=/","path":["/",true],"domain":{"HostOnly":"example.test"},"expires":"SessionEnd"},
            {"raw_cookie":"p=1; Domain=co.uk; Path=/","path":["/",true],"domain":{"Suffix":"co.uk"},"expires":"SessionEnd"},
            {"raw_cookie":"b=2; Domain=example.test; Path=/","path":["/",true],"domain":{"Suffix":"example.test"},"expires":{"AtUtc":"2100-01-01T00:00:00Z"}},
            {"raw_cookie":"__Host-c=3; Path=/","path":["/",true],"domain":{"HostOnly":"example.test"},"expires":"SessionEnd"},
            {"raw_cookie":"gone=1; Path=/","path":["/",true],"domain":{"HostOnly":"example.test"},"expires":{"AtUtc":"2000-01-01T00:00:00Z"}}]"#;
        let client = Client::direct(Policy::public(), Some(old));
        assert_eq!(sent(&client, "https://example.test/"), "a=1; b=2");
        assert_eq!(sent(&client, "https://www.example.test/"), "b=2");
        assert_eq!(sent(&client, "https://shop.co.uk/"), "");
        let again = Client::direct(Policy::public(), Some(&client.cookies_json()));
        assert_eq!((sent(&again, "https://example.test/").as_str(), sent(&again, "https://www.example.test/").as_str()), ("a=1; b=2", "b=2"));
    }
}
