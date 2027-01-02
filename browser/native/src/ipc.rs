//! The channel between the broker (the window's process: network, cookies, files) and a renderer
//! process (one engine, nothing else). The broker treats the renderer as the attacker, so this
//! codec is written by hand and is strict:
//!
//! - A message is `[u32 LE length][u8 kind][payload]`. The length covers kind and payload. The
//!   reader checks the kind and that kind's maximum size before it allocates anything.
//! - Strings are `[u32 length][UTF-8]` and must be valid UTF-8 within a per-field cap. Byte arrays
//!   are `[u32 length][bytes]`, lists `[u32 count]` with a cap, numbers fixed-width little-endian,
//!   floats finite, booleans 0 or 1, enums one byte from a fixed table.
//! - An unknown kind, a field over its cap or trailing bytes are errors. An error in a message
//!   from a renderer ends that renderer.
//!
//! The renderer trims what it sends to the caps (titles, console text, menus), so only a renderer
//! that is not running this code goes over them.

use evolve_browser::host::{OutEvent, SelectOption};
use evolve_browser::net::{Credentials, FetchRequest, FetchResponse, Mode, Redirect};
use url::Url;

/// Response bodies, as the network client allows (`net/http.rs` MAX_BODY).
pub const MAX_BODY: usize = 64 << 20;
/// Request bodies a page sends (fetch, XMLHttpRequest, forms).
pub const MAX_UPLOAD: usize = 16 << 20;
/// Requests a renderer keeps open at once, and the bytes of their addresses, methods, headers and
/// bodies together (`request_size`). More wait inside the renderer. The broker ends a renderer
/// that goes over either, so both sides use these. One request within the caps below always fits.
pub const MAX_IN_FLIGHT: usize = 16;
pub const MAX_REQUEST_BYTES: usize = 40 << 20;
/// URLs, data: URLs included.
pub const MAX_URL: usize = 8 << 20;
pub const MAX_METHOD: usize = 64;
pub const MAX_HEADERS: usize = 256;
pub const MAX_HEADER_NAME: usize = 256;
pub const MAX_HEADER_VALUE: usize = 16 << 10;
/// Cookie strings for `document.cookie`, both ways.
pub const MAX_COOKIE: usize = 64 << 10;
/// Titles, console lines, dialogs, errors and other text meant for a person.
pub const MAX_TEXT: usize = 8 << 10;
pub const MAX_SNAPSHOT: usize = 4 << 20;
pub const MAX_OPTIONS: usize = 1000;
pub const MAX_OPTION_TEXT: usize = 2 << 10;
pub const MAX_CLIPBOARD: usize = 1 << 20;
/// Key names and composition text from the window. Typed addresses may be as long as any URL
/// and text (a paste) as long as the clipboard.
pub const MAX_INPUT: usize = 64 << 10;
/// Response headers from the network can be many; the broker is trusted.
const MAX_RESPONSE_HEADERS: usize = 64 << 10;
const MAX_RESPONSE_VALUE: usize = 256 << 10;
#[cfg(debug_assertions)]
const MAX_PROBE: usize = 64 << 10;

/// Larger than any header-and-fields overhead of a fetch, on top of its URLs, headers and body.
const SLACK: usize = 4096;
const MAX_FETCH: usize = SLACK + MAX_URL * 2 + MAX_METHOD + MAX_HEADERS * (8 + MAX_HEADER_NAME + MAX_HEADER_VALUE) + MAX_UPLOAD;
const MAX_FETCH_DONE: usize = SLACK + MAX_URL + MAX_TEXT + MAX_RESPONSE_HEADERS * 8 + MAX_HEAD_TOTAL + MAX_BODY;
/// All response headers together are bounded by the client's MAX_HEAD.
const MAX_HEAD_TOTAL: usize = 256 << 10;
const MAX_EVENT: usize = SLACK + MAX_URL + MAX_CLIPBOARD + MAX_OPTIONS * (2 * MAX_OPTION_TEXT + MAX_OPTION_TEXT + 16);

/// What the window (or the headless driver) asks the engine to do.
#[derive(Debug, Clone, PartialEq)]
pub enum Cmd {
    Navigate(String),
    Back,
    Forward,
    Reload,
    Resize { width: u32, height: u32, dpr: f32 },
    Pointer { kind: &'static str, x: f32, y: f32, button: i32, buttons: u32, mods: u32 },
    Wheel { x: f32, y: f32, dx: f64, dy: f64, mode: u32, mods: u32 },
    Key { kind: &'static str, key: String, code: String, mods: u32, repeat: bool },
    Text(String),
    Preedit(String),
}

const POINTER_KINDS: [&str; 4] = ["move", "down", "up", "leave"];
const KEY_KINDS: [&str; 2] = ["down", "up"];
/// The Fetch destinations the engine uses. Another one is sent as "empty".
const DESTS: [&str; 6] = ["document", "script", "style", "image", "font", "empty"];

/// What a headless run does once the page settles (the broker keeps the file name).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct HeadlessRun {
    pub screenshot: bool,
    pub scroll: u32,
    pub dump_text: bool,
    pub hold: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Init {
    /// A first address follows, so the page is not quiet until it has loaded.
    pub first_page: bool,
    pub javascript: bool,
    pub width: u32,
    pub height: u32,
    pub dpr: f32,
    pub timeout_ms: f64,
    pub headless: Option<HeadlessRun>,
}

/// What the renderer could lock down, sent once before it reads anything from the web.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Report {
    /// Descriptors past 2 closed and the descriptor, core and file-size limits set
    pub fds: bool,
    pub no_new_privs: bool,
    /// Landlock ABI version enforced, 0 when Landlock was not applied
    pub landlock_abi: u32,
    pub seccomp: bool,
    /// What failed, for the person and the log
    pub problems: String,
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct ScrollStats {
    pub frames: u32,
    pub median_ms: f64,
    pub p95_ms: f64,
    pub max_ms: f64,
    pub y: f64,
}

/// Broker to renderer.
#[derive(Debug)]
pub enum ToRenderer {
    Init(Init),
    Cmd(Cmd),
    FetchDone { id: u32, result: Result<FetchResponse, String> },
    FirstUrlIs(String),
    CookiesAre(String),
    Shutdown,
    /// Debug builds only: run a named action after lock-down, standing in for code a page got to
    /// run in the renderer. Only tests send it.
    #[cfg(debug_assertions)]
    Probe(String),
}

/// Renderer to broker.
#[derive(Debug)]
pub enum ToBroker {
    Hello(Report),
    /// `typed` is never sent: the broker decides it.
    Fetch { id: u32, req: FetchRequest },
    /// The address the first hop of a navigation asks for (HTTPS-only may upgrade it).
    FirstUrl(FetchRequest),
    GetCookies(Url),
    SetCookie { url: Url, value: String },
    Frame { width: u32, height: u32, paint_ms: f64, rgba: Vec<u8> },
    Event(OutEvent),
    Settled { secs: f64, timed_out: bool, paints: u32, median_ms: f64 },
    Scroll(ScrollStats),
    Snapshot { title: String, url: String, text: String },
    /// The frame a headless run saves as its screenshot, None when the engine has none.
    Shot(Option<(u32, u32, Vec<u8>)>),
    /// A headless run is done.
    Finished,
    #[cfg(debug_assertions)]
    ProbeResult(String),
}

#[derive(Debug, Clone, PartialEq)]
pub struct Error(pub String);

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

fn err<T>(what: &str) -> Result<T, Error> {
    Err(Error(what.to_string()))
}

// ------------------------------------------------------------------ primitives

#[derive(Default)]
struct W(Vec<u8>);

impl W {
    fn u8(&mut self, v: u8) -> &mut Self {
        self.0.push(v);
        self
    }
    fn bool(&mut self, v: bool) -> &mut Self {
        self.u8(v as u8)
    }
    fn u16(&mut self, v: u16) -> &mut Self {
        self.0.extend_from_slice(&v.to_le_bytes());
        self
    }
    fn u32(&mut self, v: u32) -> &mut Self {
        self.0.extend_from_slice(&v.to_le_bytes());
        self
    }
    fn i32(&mut self, v: i32) -> &mut Self {
        self.0.extend_from_slice(&v.to_le_bytes());
        self
    }
    /// Non-finite floats are sent as 0: the reader refuses them.
    fn f32(&mut self, v: f32) -> &mut Self {
        self.0.extend_from_slice(&(if v.is_finite() { v } else { 0.0 }).to_le_bytes());
        self
    }
    fn f64(&mut self, v: f64) -> &mut Self {
        self.0.extend_from_slice(&(if v.is_finite() { v } else { 0.0 }).to_le_bytes());
        self
    }
    fn bytes(&mut self, v: &[u8]) -> &mut Self {
        self.u32(v.len() as u32);
        self.0.extend_from_slice(v);
        self
    }
    fn str(&mut self, v: &str) -> &mut Self {
        self.bytes(v.as_bytes())
    }
    fn opt_str(&mut self, v: Option<&str>) -> &mut Self {
        match v {
            Some(s) => self.u8(1).str(s),
            None => self.u8(0),
        }
    }
    fn message(self, kind: u8) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.0.len() + 5);
        out.extend_from_slice(&((self.0.len() + 1) as u32).to_le_bytes());
        out.push(kind);
        out.extend_from_slice(&self.0);
        out
    }
}

struct R<'a>(&'a [u8]);

impl<'a> R<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], Error> {
        if n > self.0.len() {
            return err("message too short");
        }
        let (head, rest) = self.0.split_at(n);
        self.0 = rest;
        Ok(head)
    }
    fn u8(&mut self) -> Result<u8, Error> {
        Ok(self.take(1)?[0])
    }
    fn bool(&mut self) -> Result<bool, Error> {
        match self.u8()? {
            0 => Ok(false),
            1 => Ok(true),
            _ => err("bad boolean"),
        }
    }
    fn u16(&mut self) -> Result<u16, Error> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }
    fn u32(&mut self) -> Result<u32, Error> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn i32(&mut self) -> Result<i32, Error> {
        Ok(i32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn f32(&mut self) -> Result<f32, Error> {
        let v = f32::from_le_bytes(self.take(4)?.try_into().unwrap());
        if v.is_finite() {
            Ok(v)
        } else {
            err("non-finite number")
        }
    }
    fn f64(&mut self) -> Result<f64, Error> {
        let v = f64::from_le_bytes(self.take(8)?.try_into().unwrap());
        if v.is_finite() {
            Ok(v)
        } else {
            err("non-finite number")
        }
    }
    fn bytes(&mut self, max: usize) -> Result<&'a [u8], Error> {
        let n = self.u32()? as usize;
        if n > max {
            return err("field over its size limit");
        }
        self.take(n)
    }
    fn str(&mut self, max: usize) -> Result<String, Error> {
        match std::str::from_utf8(self.bytes(max)?) {
            Ok(s) => Ok(s.to_string()),
            Err(_) => err("text is not UTF-8"),
        }
    }
    fn opt_str(&mut self, max: usize) -> Result<Option<String>, Error> {
        Ok(if self.bool()? { Some(self.str(max)?) } else { None })
    }
    fn url(&mut self) -> Result<Url, Error> {
        Url::parse(&self.str(MAX_URL)?).or_else(|_| err("not a URL"))
    }
    fn count(&mut self, max: usize) -> Result<usize, Error> {
        let n = self.u32()? as usize;
        if n > max {
            return err("list over its size limit");
        }
        Ok(n)
    }
    fn pick(&mut self, table: &[&'static str]) -> Result<&'static str, Error> {
        table.get(self.u8()? as usize).copied().ok_or_else(|| Error("unknown value".into()))
    }
    fn end(self) -> Result<(), Error> {
        if self.0.is_empty() {
            Ok(())
        } else {
            err("trailing bytes")
        }
    }
}

fn index_of(table: &[&str], value: &str) -> u8 {
    table.iter().position(|v| *v == value).unwrap_or(table.len() - 1) as u8
}

/// `s` cut to at most `max` bytes at a character boundary.
pub fn clip(s: &str, max: usize) -> &str {
    if s.len() <= max {
        return s;
    }
    let mut end = max;
    while !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

// ------------------------------------------------------------------ framing

/// The kind and payload length from a message's first five bytes, checked against `max_len`
/// (None: unknown kind) before anything is allocated.
pub fn header(head: [u8; 5], max_len: impl Fn(u8) -> Option<usize>) -> Result<(u8, usize), Error> {
    let len = u32::from_le_bytes(head[..4].try_into().unwrap()) as usize;
    let kind = head[4];
    let Some(max) = max_len(kind) else { return err("unknown message kind") };
    if len == 0 || len - 1 > max {
        return err("message over its size limit");
    }
    Ok((kind, len - 1))
}

/// Read one whole message from a blocking reader. Ok(None) at a clean end of stream.
pub fn read_message(r: &mut impl std::io::Read, max_len: impl Fn(u8) -> Option<usize>) -> Result<Option<(u8, Vec<u8>)>, Error> {
    let mut head = [0u8; 5];
    let mut got = 0;
    while got < 5 {
        match r.read(&mut head[got..]) {
            Ok(0) if got == 0 => return Ok(None),
            Ok(0) => return err("stream ended inside a message"),
            Ok(n) => got += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(e) => return Err(Error(e.to_string())),
        }
    }
    let (kind, len) = header(head, max_len)?;
    let mut payload = vec![0u8; len];
    r.read_exact(&mut payload).map_err(|_| Error("stream ended inside a message".into()))?;
    Ok(Some((kind, payload)))
}

// ------------------------------------------------------------------ fetches

fn mode_byte(m: Mode) -> u8 {
    match m {
        Mode::Navigate => 0,
        Mode::NoCors => 1,
        Mode::Cors => 2,
    }
}

fn credentials_byte(c: Credentials) -> u8 {
    match c {
        Credentials::Omit => 0,
        Credentials::SameOrigin => 1,
        Credentials::Include => 2,
    }
}

fn redirect_byte(r: Redirect) -> u8 {
    match r {
        Redirect::Follow => 0,
        Redirect::Manual => 1,
        Redirect::Error => 2,
    }
}

fn write_request(w: &mut W, req: &FetchRequest) {
    w.str(req.url.as_str()).str(&req.method).u32(req.headers.len() as u32);
    for (k, v) in &req.headers {
        w.str(k).str(v);
    }
    w.bytes(&req.body).opt_str(req.initiator.as_ref().map(Url::as_str));
    w.u8(mode_byte(req.mode)).u8(credentials_byte(req.credentials)).u8(redirect_byte(req.redirect)).u8(index_of(&DESTS, req.dest)).bool(req.user_activated);
}

fn read_request(r: &mut R) -> Result<FetchRequest, Error> {
    let url = r.url()?;
    let method = r.str(MAX_METHOD)?;
    let n = r.count(MAX_HEADERS)?;
    let mut headers = Vec::with_capacity(n);
    for _ in 0..n {
        headers.push((r.str(MAX_HEADER_NAME)?, r.str(MAX_HEADER_VALUE)?));
    }
    let body = r.bytes(MAX_UPLOAD)?.to_vec();
    let initiator = match r.opt_str(MAX_URL)? {
        Some(s) => Some(Url::parse(&s).or_else(|_| err("not a URL"))?),
        None => None,
    };
    let mode = match r.u8()? {
        0 => Mode::Navigate,
        1 => Mode::NoCors,
        2 => Mode::Cors,
        _ => return err("unknown mode"),
    };
    let credentials = match r.u8()? {
        0 => Credentials::Omit,
        1 => Credentials::SameOrigin,
        2 => Credentials::Include,
        _ => return err("unknown credentials mode"),
    };
    let redirect = match r.u8()? {
        0 => Redirect::Follow,
        1 => Redirect::Manual,
        2 => Redirect::Error,
        _ => return err("unknown redirect mode"),
    };
    let dest = r.pick(&DESTS)?;
    let user_activated = r.bool()?;
    Ok(FetchRequest { url, method, headers, body, initiator, mode, credentials, redirect, dest, user_activated, typed: false })
}

/// Whether the renderer can send `req` within the caps; a larger request fails inside it.
pub fn request_fits(req: &FetchRequest) -> bool {
    req.url.as_str().len() <= MAX_URL
        && req.method.len() <= MAX_METHOD
        && req.headers.len() <= MAX_HEADERS
        && req.headers.iter().all(|(k, v)| k.len() <= MAX_HEADER_NAME && v.len() <= MAX_HEADER_VALUE)
        && req.body.len() <= MAX_UPLOAD
        && req.initiator.as_ref().is_none_or(|u| u.as_str().len() <= MAX_URL)
}

/// What a request counts against MAX_REQUEST_BYTES while it is open.
pub fn request_size(req: &FetchRequest) -> usize {
    let headers: usize = req.headers.iter().map(|(k, v)| k.len() + v.len()).sum();
    req.url.as_str().len() + req.initiator.as_ref().map_or(0, |u| u.as_str().len()) + req.method.len() + headers + req.body.len()
}

// ------------------------------------------------------------------ broker to renderer

impl ToRenderer {
    pub fn encode(&self) -> Vec<u8> {
        let mut w = W::default();
        let kind = match self {
            ToRenderer::Init(i) => {
                w.bool(i.first_page).bool(i.javascript).u32(i.width).u32(i.height).f32(i.dpr).f64(i.timeout_ms);
                match &i.headless {
                    Some(h) => w.u8(1).bool(h.screenshot).u32(h.scroll).bool(h.dump_text).bool(h.hold),
                    None => w.u8(0),
                };
                1
            }
            ToRenderer::Cmd(cmd) => match cmd {
                Cmd::Navigate(s) => {
                    w.str(clip(s, MAX_URL));
                    2
                }
                Cmd::Back => 3,
                Cmd::Forward => 4,
                Cmd::Reload => 5,
                Cmd::Resize { width, height, dpr } => {
                    w.u32(*width).u32(*height).f32(*dpr);
                    6
                }
                Cmd::Pointer { kind, x, y, button, buttons, mods } => {
                    w.u8(index_of(&POINTER_KINDS, kind)).f32(*x).f32(*y).i32(*button).u32(*buttons).u32(*mods);
                    7
                }
                Cmd::Wheel { x, y, dx, dy, mode, mods } => {
                    w.f32(*x).f32(*y).f64(*dx).f64(*dy).u32(*mode).u32(*mods);
                    8
                }
                Cmd::Key { kind, key, code, mods, repeat } => {
                    w.u8(index_of(&KEY_KINDS, kind)).str(clip(key, MAX_INPUT)).str(clip(code, MAX_INPUT)).u32(*mods).bool(*repeat);
                    9
                }
                Cmd::Text(s) => {
                    w.str(clip(s, MAX_CLIPBOARD));
                    10
                }
                Cmd::Preedit(s) => {
                    w.str(clip(s, MAX_INPUT));
                    11
                }
            },
            ToRenderer::FetchDone { id, result } => {
                w.u32(*id);
                match result {
                    Ok(res) => {
                        let headers: Vec<_> = res.headers.iter().take(MAX_RESPONSE_HEADERS).collect();
                        w.u8(1).str(res.url.as_str()).u16(res.status).str(clip(&res.status_text, MAX_TEXT)).u32(headers.len() as u32);
                        for (k, v) in headers {
                            w.str(clip(k, MAX_RESPONSE_VALUE)).str(clip(v, MAX_RESPONSE_VALUE));
                        }
                        w.bytes(&res.body[..res.body.len().min(MAX_BODY)]).bool(res.redirected);
                    }
                    Err(e) => {
                        w.u8(0).str(clip(e, MAX_TEXT));
                    }
                }
                12
            }
            ToRenderer::FirstUrlIs(s) => {
                w.str(s);
                13
            }
            ToRenderer::CookiesAre(s) => {
                w.str(clip(s, MAX_COOKIE));
                14
            }
            ToRenderer::Shutdown => 15,
            #[cfg(debug_assertions)]
            ToRenderer::Probe(s) => {
                w.str(clip(s, MAX_PROBE));
                200
            }
        };
        w.message(kind)
    }

    /// The largest payload of each kind a renderer accepts; None for an unknown kind.
    pub fn max_len(kind: u8) -> Option<usize> {
        Some(match kind {
            1 => 64,
            2 => 4 + MAX_URL,
            10 => 4 + MAX_CLIPBOARD,
            11 => 4 + MAX_INPUT,
            3..=5 | 15 => 0,
            6 => 12,
            7 => 21,
            8 => 32,
            9 => 64 + 2 * MAX_INPUT,
            12 => MAX_FETCH_DONE,
            // An upgrade from http to https adds a letter.
            13 => 4 + MAX_URL + 1,
            14 => 4 + MAX_COOKIE,
            #[cfg(debug_assertions)]
            200 => 4 + MAX_PROBE,
            _ => return None,
        })
    }

    pub fn decode(kind: u8, payload: &[u8]) -> Result<Self, Error> {
        let mut r = R(payload);
        let msg = match kind {
            1 => {
                let (first_page, javascript, width, height, dpr, timeout_ms) = (r.bool()?, r.bool()?, r.u32()?, r.u32()?, r.f32()?, r.f64()?);
                let headless = if r.bool()? { Some(HeadlessRun { screenshot: r.bool()?, scroll: r.u32()?, dump_text: r.bool()?, hold: r.bool()? }) } else { None };
                ToRenderer::Init(Init { first_page, javascript, width, height, dpr, timeout_ms, headless })
            }
            2 => ToRenderer::Cmd(Cmd::Navigate(r.str(MAX_URL)?)),
            3 => ToRenderer::Cmd(Cmd::Back),
            4 => ToRenderer::Cmd(Cmd::Forward),
            5 => ToRenderer::Cmd(Cmd::Reload),
            6 => ToRenderer::Cmd(Cmd::Resize { width: r.u32()?, height: r.u32()?, dpr: r.f32()? }),
            7 => ToRenderer::Cmd(Cmd::Pointer { kind: r.pick(&POINTER_KINDS)?, x: r.f32()?, y: r.f32()?, button: r.i32()?, buttons: r.u32()?, mods: r.u32()? }),
            8 => ToRenderer::Cmd(Cmd::Wheel { x: r.f32()?, y: r.f32()?, dx: r.f64()?, dy: r.f64()?, mode: r.u32()?, mods: r.u32()? }),
            9 => ToRenderer::Cmd(Cmd::Key { kind: r.pick(&KEY_KINDS)?, key: r.str(MAX_INPUT)?, code: r.str(MAX_INPUT)?, mods: r.u32()?, repeat: r.bool()? }),
            10 => ToRenderer::Cmd(Cmd::Text(r.str(MAX_CLIPBOARD)?)),
            11 => ToRenderer::Cmd(Cmd::Preedit(r.str(MAX_INPUT)?)),
            12 => {
                let id = r.u32()?;
                let result = if r.bool()? {
                    let (url, status, status_text) = (r.url()?, r.u16()?, r.str(MAX_TEXT)?);
                    let n = r.count(MAX_RESPONSE_HEADERS)?;
                    let mut headers = Vec::with_capacity(n.min(256));
                    for _ in 0..n {
                        headers.push((r.str(MAX_RESPONSE_VALUE)?, r.str(MAX_RESPONSE_VALUE)?));
                    }
                    let body = r.bytes(MAX_BODY)?.to_vec();
                    Ok(FetchResponse { url, status, status_text, headers, body, redirected: r.bool()? })
                } else {
                    Err(r.str(MAX_TEXT)?)
                };
                ToRenderer::FetchDone { id, result }
            }
            13 => ToRenderer::FirstUrlIs(r.str(MAX_URL + 1)?),
            14 => ToRenderer::CookiesAre(r.str(MAX_COOKIE)?),
            15 => ToRenderer::Shutdown,
            #[cfg(debug_assertions)]
            200 => ToRenderer::Probe(r.str(MAX_PROBE)?),
            _ => return err("unknown message kind"),
        };
        r.end()?;
        Ok(msg)
    }
}

// ------------------------------------------------------------------ renderer to broker

/// A `Frame` message straight from the engine's pixels, without copying them twice.
pub fn frame_message(width: u32, height: u32, paint_ms: f64, rgba: &[u8]) -> Vec<u8> {
    let mut w = W(Vec::with_capacity(rgba.len() + 20));
    w.u32(width).u32(height).f64(paint_ms).bytes(rgba);
    w.message(FRAME_KIND)
}

const EVENT_KIND: u8 = 7;
pub const FRAME_KIND: u8 = 6;

impl ToBroker {
    /// Encode, trimming text meant for a person to the caps the broker enforces.
    pub fn encode(&self) -> Vec<u8> {
        let mut w = W::default();
        let kind = match self {
            ToBroker::Hello(rep) => {
                w.bool(rep.fds).bool(rep.no_new_privs).u32(rep.landlock_abi).bool(rep.seccomp).str(clip(&rep.problems, MAX_TEXT));
                1
            }
            ToBroker::Fetch { id, req } => {
                w.u32(*id);
                write_request(&mut w, req);
                2
            }
            ToBroker::FirstUrl(req) => {
                write_request(&mut w, req);
                3
            }
            ToBroker::GetCookies(url) => {
                w.str(url.as_str());
                4
            }
            ToBroker::SetCookie { url, value } => {
                w.str(url.as_str()).str(clip(value, MAX_COOKIE));
                5
            }
            ToBroker::Frame { width, height, paint_ms, rgba } => return frame_message(*width, *height, *paint_ms, rgba),
            ToBroker::Event(event) => {
                write_event(&mut w, event);
                EVENT_KIND
            }
            ToBroker::Settled { secs, timed_out, paints, median_ms } => {
                w.f64(*secs).bool(*timed_out).u32(*paints).f64(*median_ms);
                8
            }
            ToBroker::Scroll(s) => {
                w.u32(s.frames).f64(s.median_ms).f64(s.p95_ms).f64(s.max_ms).f64(s.y);
                9
            }
            ToBroker::Snapshot { title, url, text } => {
                w.str(clip(title, MAX_TEXT)).str(clip(url, MAX_URL)).str(clip(text, MAX_SNAPSHOT));
                10
            }
            ToBroker::Shot(shot) => {
                match shot {
                    Some((width, height, rgba)) => w.u8(1).u32(*width).u32(*height).bytes(rgba),
                    None => w.u8(0),
                };
                11
            }
            ToBroker::Finished => 12,
            #[cfg(debug_assertions)]
            ToBroker::ProbeResult(s) => {
                w.str(clip(s, MAX_PROBE));
                200
            }
        };
        w.message(kind)
    }

    /// The largest payload of each kind the broker accepts; `frame_bytes` is the largest frame
    /// the broker currently expects. None for an unknown kind.
    pub fn max_len(kind: u8, frame_bytes: usize) -> Option<usize> {
        Some(match kind {
            1 => 16 + MAX_TEXT,
            2 => 4 + MAX_FETCH,
            3 => MAX_FETCH,
            4 => 4 + MAX_URL,
            5 => 8 + MAX_URL + MAX_COOKIE,
            FRAME_KIND => 20 + frame_bytes,
            EVENT_KIND => MAX_EVENT,
            8 => 21,
            9 => 36,
            10 => 12 + MAX_TEXT + MAX_URL + MAX_SNAPSHOT,
            11 => 13 + frame_bytes,
            12 => 0,
            #[cfg(debug_assertions)]
            200 => 4 + MAX_PROBE,
            _ => return None,
        })
    }

    pub fn decode(kind: u8, payload: &[u8]) -> Result<Self, Error> {
        let mut r = R(payload);
        let msg = match kind {
            1 => ToBroker::Hello(Report { fds: r.bool()?, no_new_privs: r.bool()?, landlock_abi: r.u32()?, seccomp: r.bool()?, problems: r.str(MAX_TEXT)? }),
            2 => ToBroker::Fetch { id: r.u32()?, req: read_request(&mut r)? },
            3 => ToBroker::FirstUrl(read_request(&mut r)?),
            4 => ToBroker::GetCookies(r.url()?),
            5 => ToBroker::SetCookie { url: r.url()?, value: r.str(MAX_COOKIE)? },
            FRAME_KIND => {
                let (width, height, paint_ms) = (r.u32()?, r.u32()?, r.f64()?);
                ToBroker::Frame { width, height, paint_ms, rgba: read_pixels(&mut r, width, height)? }
            }
            EVENT_KIND => ToBroker::Event(read_event(&mut r)?),
            8 => ToBroker::Settled { secs: r.f64()?, timed_out: r.bool()?, paints: r.u32()?, median_ms: r.f64()? },
            9 => ToBroker::Scroll(ScrollStats { frames: r.u32()?, median_ms: r.f64()?, p95_ms: r.f64()?, max_ms: r.f64()?, y: r.f64()? }),
            10 => ToBroker::Snapshot { title: r.str(MAX_TEXT)?, url: r.str(MAX_URL)?, text: r.str(MAX_SNAPSHOT)? },
            11 => ToBroker::Shot(if r.bool()? {
                let (width, height) = (r.u32()?, r.u32()?);
                Some((width, height, read_pixels(&mut r, width, height)?))
            } else {
                None
            }),
            12 => ToBroker::Finished,
            #[cfg(debug_assertions)]
            200 => ToBroker::ProbeResult(r.str(MAX_PROBE)?),
            _ => return err("unknown message kind"),
        };
        r.end()?;
        Ok(msg)
    }
}

/// RGBA pixels, exactly width x height x 4 bytes (the header already bounded the total).
fn read_pixels(r: &mut R, width: u32, height: u32) -> Result<Vec<u8>, Error> {
    let rgba = r.bytes(usize::MAX)?;
    if (width as u64).checked_mul(height as u64).and_then(|n| n.checked_mul(4)) != Some(rgba.len() as u64) {
        return err("frame size does not match its pixels");
    }
    Ok(rgba.to_vec())
}

fn write_event(w: &mut W, event: &OutEvent) {
    match event {
        OutEvent::Title { title } => w.u8(1).str(clip(title, MAX_TEXT)),
        OutEvent::Url { url, can_back, can_forward } => w.u8(2).str(clip(url, MAX_URL)).bool(*can_back).bool(*can_forward),
        OutEvent::Loading { loading, url } => w.u8(3).bool(*loading).str(clip(url, MAX_URL)),
        OutEvent::Cursor { cursor } => w.u8(4).str(clip(cursor, MAX_TEXT)),
        OutEvent::Console { level, text } => w.u8(5).str(clip(level, MAX_TEXT)).str(clip(text, MAX_TEXT)),
        OutEvent::Dialog { kind, text } => w.u8(6).str(clip(kind, MAX_TEXT)).str(clip(text, MAX_TEXT)),
        OutEvent::Clipboard { text } => w.u8(7).str(clip(text, MAX_CLIPBOARD)),
        OutEvent::Storage => w.u8(8),
        OutEvent::Cookies => w.u8(9),
        OutEvent::Error { text } => w.u8(10).str(clip(text, MAX_TEXT)),
        OutEvent::Download { url, name } => w.u8(11).str(clip(url, MAX_URL)).str(clip(name, MAX_TEXT)),
        OutEvent::Ime { enabled, x, y, w: width, h } => w.u8(12).bool(*enabled).f32(*x).f32(*y).f32(*width).f32(*h),
        OutEvent::Select { id, x, y, w: width, h, multiple, options } => {
            let options = &options[..options.len().min(MAX_OPTIONS)];
            w.u8(13).f64(*id).f32(*x).f32(*y).f32(*width).f32(*h).bool(*multiple).u32(options.len() as u32);
            for o in options {
                w.str(clip(&o.label, MAX_OPTION_TEXT)).str(clip(&o.value, MAX_OPTION_TEXT)).bool(o.selected).bool(o.disabled).opt_str(o.group.as_deref().map(|g| clip(g, MAX_OPTION_TEXT)));
            }
            w
        }
        OutEvent::Network { route, state, detail } => w.u8(14).str(clip(route, MAX_TEXT)).str(clip(state, MAX_TEXT)).str(clip(detail, MAX_TEXT)),
    };
}

fn read_event(r: &mut R) -> Result<OutEvent, Error> {
    Ok(match r.u8()? {
        1 => OutEvent::Title { title: r.str(MAX_TEXT)? },
        2 => OutEvent::Url { url: r.str(MAX_URL)?, can_back: r.bool()?, can_forward: r.bool()? },
        3 => OutEvent::Loading { loading: r.bool()?, url: r.str(MAX_URL)? },
        4 => OutEvent::Cursor { cursor: r.str(MAX_TEXT)? },
        5 => OutEvent::Console { level: r.str(MAX_TEXT)?, text: r.str(MAX_TEXT)? },
        6 => OutEvent::Dialog { kind: r.str(MAX_TEXT)?, text: r.str(MAX_TEXT)? },
        7 => OutEvent::Clipboard { text: r.str(MAX_CLIPBOARD)? },
        8 => OutEvent::Storage,
        9 => OutEvent::Cookies,
        10 => OutEvent::Error { text: r.str(MAX_TEXT)? },
        11 => OutEvent::Download { url: r.str(MAX_URL)?, name: r.str(MAX_TEXT)? },
        12 => OutEvent::Ime { enabled: r.bool()?, x: r.f32()?, y: r.f32()?, w: r.f32()?, h: r.f32()? },
        13 => {
            let (id, x, y, w, h, multiple) = (r.f64()?, r.f32()?, r.f32()?, r.f32()?, r.f32()?, r.bool()?);
            let n = r.count(MAX_OPTIONS)?;
            let mut options = Vec::with_capacity(n);
            for _ in 0..n {
                options.push(SelectOption { label: r.str(MAX_OPTION_TEXT)?, value: r.str(MAX_OPTION_TEXT)?, selected: r.bool()?, disabled: r.bool()?, group: r.opt_str(MAX_OPTION_TEXT)? });
            }
            OutEvent::Select { id, x, y, w, h, multiple, options }
        }
        14 => OutEvent::Network { route: r.str(MAX_TEXT)?, state: r.str(MAX_TEXT)?, detail: r.str(MAX_TEXT)? },
        _ => return err("unknown event"),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn split(bytes: &[u8]) -> (u8, &[u8]) {
        let len = u32::from_le_bytes(bytes[..4].try_into().unwrap()) as usize;
        assert_eq!(len + 4, bytes.len());
        (bytes[4], &bytes[5..])
    }

    fn to_renderer(msg: ToRenderer) -> ToRenderer {
        let bytes = msg.encode();
        let (kind, payload) = split(&bytes);
        assert!(payload.len() <= ToRenderer::max_len(kind).unwrap(), "{kind}");
        ToRenderer::decode(kind, payload).unwrap()
    }

    fn to_broker(msg: ToBroker) -> ToBroker {
        let bytes = msg.encode();
        let (kind, payload) = split(&bytes);
        assert!(payload.len() <= ToBroker::max_len(kind, 64 << 20).unwrap(), "{kind}");
        ToBroker::decode(kind, payload).unwrap()
    }

    fn request() -> FetchRequest {
        let mut req = FetchRequest::get(Url::parse("https://a.test/x?y=1").unwrap(), Some(Url::parse("https://b.test/").unwrap()), Mode::Cors, "image");
        req.method = "POST".into();
        req.headers = vec![("X-A".into(), "1".into()), ("Content-Type".into(), "text/plain".into())];
        req.body = b"body".to_vec();
        req.user_activated = true;
        req.typed = true;
        req
    }

    #[test]
    fn every_message_round_trips() {
        let cmds = [
            Cmd::Navigate("example.org".into()),
            Cmd::Back,
            Cmd::Forward,
            Cmd::Reload,
            Cmd::Resize { width: 800, height: 600, dpr: 1.5 },
            Cmd::Pointer { kind: "leave", x: 1.5, y: 2.0, button: -1, buttons: 3, mods: 5 },
            Cmd::Wheel { x: 1.0, y: 2.0, dx: -3.5, dy: 120.0, mode: 1, mods: 0 },
            Cmd::Key { kind: "up", key: "é".into(), code: "KeyE".into(), mods: 1, repeat: true },
            Cmd::Text("日本".into()),
            Cmd::Preedit("に".into()),
        ];
        for cmd in cmds {
            match to_renderer(ToRenderer::Cmd(cmd.clone())) {
                ToRenderer::Cmd(back) => assert_eq!(back, cmd),
                other => panic!("{other:?}"),
            }
        }
        let init = Init { first_page: true, javascript: false, width: 10, height: 20, dpr: 2.0, timeout_ms: 1500.0, headless: Some(HeadlessRun { screenshot: true, scroll: 3, dump_text: true, hold: false }) };
        assert!(matches!(to_renderer(ToRenderer::Init(init.clone())), ToRenderer::Init(i) if i == init));
        let res = FetchResponse { url: Url::parse("https://a.test/").unwrap(), status: 201, status_text: "Created".into(), headers: vec![("a".into(), "b".into())], body: vec![0, 255, 7], redirected: true };
        match to_renderer(ToRenderer::FetchDone { id: 9, result: Ok(res) }) {
            ToRenderer::FetchDone { id: 9, result: Ok(r) } => assert!(r.status == 201 && r.body == [0, 255, 7] && r.redirected && r.headers.len() == 1 && r.status_text == "Created"),
            other => panic!("{other:?}"),
        }
        assert!(matches!(to_renderer(ToRenderer::FetchDone { id: 1, result: Err("nope".into()) }), ToRenderer::FetchDone { id: 1, result: Err(e) } if e == "nope"));
        assert!(matches!(to_renderer(ToRenderer::CookiesAre("a=1".into())), ToRenderer::CookiesAre(s) if s == "a=1"));
        assert!(matches!(to_renderer(ToRenderer::Shutdown), ToRenderer::Shutdown));

        match to_broker(ToBroker::Fetch { id: 4, req: request() }) {
            ToBroker::Fetch { id: 4, req } => {
                let want = request();
                assert_eq!((req.url, req.method, req.headers, req.body, req.initiator), (want.url, want.method, want.headers, want.body, want.initiator));
                assert!(req.mode == Mode::Cors && req.credentials == Credentials::SameOrigin && req.redirect == Redirect::Follow && req.dest == "image" && req.user_activated);
                assert!(!req.typed, "typed never crosses the channel");
            }
            other => panic!("{other:?}"),
        }
        let rep = Report { fds: true, no_new_privs: true, landlock_abi: 10, seccomp: true, problems: String::new() };
        assert!(matches!(to_broker(ToBroker::Hello(rep.clone())), ToBroker::Hello(r) if r == rep));
        assert!(matches!(to_broker(ToBroker::Frame { width: 2, height: 1, paint_ms: 3.0, rgba: vec![1; 8] }), ToBroker::Frame { width: 2, height: 1, rgba, .. } if rgba == [1; 8]));
        let select = OutEvent::Select { id: 2.0, x: 1.0, y: 2.0, w: 3.0, h: 4.0, multiple: true, options: vec![SelectOption { label: "a".into(), value: "b".into(), selected: true, disabled: false, group: Some("g".into()) }] };
        let events = [
            OutEvent::Title { title: "t".into() },
            OutEvent::Url { url: "https://a.test/".into(), can_back: true, can_forward: false },
            OutEvent::Loading { loading: true, url: "u".into() },
            OutEvent::Cursor { cursor: "pointer".into() },
            OutEvent::Console { level: "error".into(), text: "x".into() },
            OutEvent::Dialog { kind: "alert".into(), text: "y".into() },
            OutEvent::Clipboard { text: "c".into() },
            OutEvent::Storage,
            OutEvent::Cookies,
            OutEvent::Error { text: "e".into() },
            OutEvent::Download { url: "https://a.test/f".into(), name: "f".into() },
            OutEvent::Ime { enabled: true, x: 1.0, y: 2.0, w: 3.0, h: 4.0 },
            select,
            OutEvent::Network { route: "tor".into(), state: "ready".into(), detail: String::new() },
        ];
        for event in events {
            let want = format!("{event:?}");
            match to_broker(ToBroker::Event(event)) {
                ToBroker::Event(e) => assert_eq!(format!("{e:?}"), want),
                other => panic!("{other:?}"),
            }
        }
        assert!(matches!(to_broker(ToBroker::Snapshot { title: "t".into(), url: "u".into(), text: "x\ny".into() }), ToBroker::Snapshot { text, .. } if text == "x\ny"));
        assert!(matches!(to_broker(ToBroker::Shot(Some((1, 1, vec![9; 4])))), ToBroker::Shot(Some((1, 1, p))) if p == [9; 4]));
        assert!(matches!(to_broker(ToBroker::Shot(None)), ToBroker::Shot(None)));
        assert!(matches!(to_broker(ToBroker::Finished), ToBroker::Finished));
    }

    #[test]
    fn malformed_messages_are_refused() {
        let good = ToBroker::Event(OutEvent::Title { title: "ok".into() }).encode();
        let (kind, payload) = split(&good);
        assert!(ToBroker::decode(kind, payload).is_ok());
        // Trailing bytes, a cut-off field and an unknown kind.
        let mut long = payload.to_vec();
        long.push(0);
        assert!(ToBroker::decode(kind, &long).is_err());
        assert!(ToBroker::decode(kind, &payload[..payload.len() - 1]).is_err());
        assert!(ToBroker::decode(99, payload).is_err());
        assert!(ToBroker::max_len(99, 0).is_none() && ToRenderer::max_len(99).is_none());
        // Text that is not UTF-8.
        let mut bad = payload.to_vec();
        *bad.last_mut().unwrap() = 0xff;
        assert_eq!(ToBroker::decode(kind, &bad).unwrap_err().0, "text is not UTF-8");
        // A field longer than its cap, though the message is short.
        let mut w = W::default();
        w.u8(1).u32(MAX_TEXT as u32 + 1);
        assert!(ToBroker::decode(EVENT_KIND, &w.0).is_err());
        // A boolean that is neither 0 nor 1, a non-finite float and an unknown enum value.
        assert!(ToBroker::decode(11, &[2]).is_err());
        assert!(ToBroker::decode(12, &[0]).is_err(), "Finished has no payload");
        let mut w = W::default();
        w.u8(12).bool(true).u32(f32::NAN.to_bits()).f32(0.0).f32(0.0).f32(0.0);
        assert!(ToBroker::decode(EVENT_KIND, &w.0).is_err());
        let mut w = W::default();
        w.u32(1);
        write_request(&mut w, &request());
        let mut fetch = w.0;
        let dest = fetch.len() - 2;
        fetch[dest] = 6;
        assert_eq!(ToBroker::decode(2, &fetch).unwrap_err().0, "unknown value");
        // A frame whose pixel count does not match its size.
        let mut w = W::default();
        w.u32(2).u32(2).f64(1.0).bytes(&[0; 15]);
        assert!(ToBroker::decode(FRAME_KIND, &w.0).is_err());
        // A URL that does not parse.
        let mut w = W::default();
        w.str("not a url");
        assert_eq!(ToBroker::decode(4, &w.0).unwrap_err().0, "not a URL");
    }

    #[test]
    fn the_header_is_checked_before_anything_is_allocated() {
        let max = |kind| ToBroker::max_len(kind, 100);
        let mut head = [0xff, 0xff, 0xff, 0xff, EVENT_KIND];
        assert!(header(head, max).is_err(), "a 4 GB message");
        head = [0, 0, 0, 0, EVENT_KIND];
        assert!(header(head, max).is_err(), "an empty length");
        head = [5, 0, 0, 0, 250];
        assert_eq!(header(head, max).unwrap_err().0, "unknown message kind");
        let frame = (121u32).to_le_bytes();
        assert!(header([frame[0], frame[1], frame[2], frame[3], FRAME_KIND], max).is_ok());
        let frame = (122u32).to_le_bytes();
        assert!(header([frame[0], frame[1], frame[2], frame[3], FRAME_KIND], max).is_err(), "a frame larger than expected");
        // A stream that ends inside a message, or right after a whole one.
        let bytes = ToRenderer::Shutdown.encode();
        assert!(read_message(&mut &bytes[..3], ToRenderer::max_len).is_err());
        assert!(matches!(read_message(&mut &bytes[..], ToRenderer::max_len), Ok(Some((15, _)))));
        assert!(matches!(read_message(&mut &[][..], ToRenderer::max_len), Ok(None)));
    }

    #[test]
    fn the_renderer_trims_text_to_the_caps() {
        let long = "é".repeat(MAX_TEXT);
        let clipped = clip(&long, MAX_TEXT);
        assert!(clipped.len() <= MAX_TEXT && clipped.len() > MAX_TEXT - 2);
        match to_broker(ToBroker::Event(OutEvent::Dialog { kind: "alert".into(), text: long.clone() })) {
            ToBroker::Event(OutEvent::Dialog { text, .. }) => assert_eq!(text, clipped),
            other => panic!("{other:?}"),
        }
        let options = vec![SelectOption { label: "x".repeat(5000), value: String::new(), selected: false, disabled: false, group: None }; MAX_OPTIONS + 5];
        match to_broker(ToBroker::Event(OutEvent::Select { id: 1.0, x: 0.0, y: 0.0, w: 0.0, h: 0.0, multiple: false, options })) {
            ToBroker::Event(OutEvent::Select { options, .. }) => assert!(options.len() == MAX_OPTIONS && options[0].label.len() == MAX_OPTION_TEXT),
            other => panic!("{other:?}"),
        }
        let mut req = request();
        assert!(request_fits(&req));
        req.method = "X".repeat(MAX_METHOD + 1);
        assert!(!request_fits(&req));
        req.method = "POST".into();
        req.body = vec![0; MAX_UPLOAD + 1];
        assert!(!request_fits(&req));
    }

    #[test]
    fn one_request_within_the_caps_always_fits_the_budget() {
        let mut req = request();
        assert_eq!(request_size(&req), "https://a.test/x?y=1".len() + "https://b.test/".len() + "POST".len() + "X-A1".len() + "Content-Typetext/plain".len() + "body".len());
        let name = "N".repeat(MAX_HEADER_NAME);
        req.url = Url::parse(&format!("data:,{}", "u".repeat(MAX_URL - 6))).unwrap();
        req.initiator = Some(Url::parse(&format!("https://b.test/{}", "i".repeat(MAX_URL - 15))).unwrap());
        req.method = "M".repeat(MAX_METHOD);
        req.headers = vec![(name, "v".repeat(MAX_HEADER_VALUE)); MAX_HEADERS];
        req.body = vec![0; MAX_UPLOAD];
        assert!(request_fits(&req));
        assert!(request_size(&req) <= MAX_REQUEST_BYTES, "{}", request_size(&req));
    }

    #[test]
    fn frame_sizes_that_overflow_are_refused() {
        // 2^31 x 2^31 x 4 is 2^64, which wraps to 0 without a checked multiplication.
        let mut w = W::default();
        w.u32(1 << 31).u32(1 << 31).f64(0.0).bytes(&[]);
        assert_eq!(ToBroker::decode(FRAME_KIND, &w.0).unwrap_err().0, "frame size does not match its pixels");
    }

    #[test]
    fn long_typed_addresses_and_pastes_arrive_whole() {
        let address = format!("data:text/html,{}", "x".repeat(300 << 10));
        assert!(matches!(to_renderer(ToRenderer::Cmd(Cmd::Navigate(address.clone()))), ToRenderer::Cmd(Cmd::Navigate(a)) if a == address));
        let paste = "y".repeat(500 << 10);
        assert!(matches!(to_renderer(ToRenderer::Cmd(Cmd::Text(paste.clone()))), ToRenderer::Cmd(Cmd::Text(t)) if t == paste));
    }
}
