//! The broker (Linux): the window's side of the renderer process. It owns the network client
//! (TLS, DNS, the address policy, HTTPS-only state) and the cookie jar, starts one renderer
//! process per window, and treats everything the renderer sends as coming from an attacker:
//!
//! - Every message is checked by the codec (`ipc.rs`) and again here: request URLs, methods and
//!   headers, cookie URLs, frame sizes against the size it asked for, event text. A message no
//!   honest renderer sends ends that renderer; the window gets the stopped page in a fresh one.
//! - The broker decides what the renderer may not: whether a navigation is the one the person
//!   typed (HTTPS-only lets a typed http address through), and whether a person acted in the last
//!   second (Sec-Fetch-User). Stage 1 still takes the renderer's word for which page started a
//!   request (`initiator`), so a compromised renderer can ask for other sites with their cookies.
//! - Text from the renderer reaches the terminal and the window title escaped once by
//!   `host::printable`: console messages, dialogs, errors and the text dump where they are
//!   printed (`session::report`, `session::print_text`), everything else (titles, its stderr,
//!   which arrives through a pipe) here, by `clean`.
//! - A renderer that crashes, is killed by the sandbox or goes quiet on its channel takes only
//!   its page with it.

use crate::ipc::{self, Cmd, Init, Report, ToBroker, ToRenderer, MAX_IN_FLIGHT, MAX_REQUEST_BYTES};
use crate::session::{self, Options, Panics, Ui, UiEvent};
use evolve_browser::host::{self, OutEvent};
use evolve_browser::net::client::Client;
use evolve_browser::net::direct::Policy;
use evolve_browser::net::{http, policy, FetchRequest, FetchResponse, Mode};
use std::cell::{Cell, RefCell};
use std::collections::VecDeque;
use std::future::poll_fn;
use std::io::{BufRead, BufReader, Read};
use std::os::fd::OwnedFd;
use std::os::unix::process::ExitStatusExt;
use std::process::{Child, ChildStderr, Command, Stdio};
use std::rc::Rc;
use std::task::Poll;
use std::time::{Duration, Instant};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::sync::mpsc::{channel, unbounded_channel, Receiver, UnboundedReceiver, UnboundedSender};
use url::Url;

/// Bytes the broker may hold for one renderer that it has not written to it yet, replies left out:
/// answers and the window's commands. A renderer that stops reading its channel is ended past
/// this. Replies do not count, so an honest renderer busy in a long script is not ended when
/// several large replies arrive. They are bounded another way: each belongs to one of at most
/// MAX_IN_FLIGHT open requests, and a request stays open until its reply is written, so at most
/// 16 replies of at most a 64 MB body, an 8 MB address and their headers wait at once.
const QUEUE_LIMIT: usize = 256 << 20;
const HELLO_TIMEOUT: Duration = Duration::from_secs(10);
/// How recent a person's input must be for a navigation to count as theirs (Sec-Fetch-User).
const ACTIVATION: Duration = Duration::from_secs(1);

pub fn spawn(opts: Options, rx: UnboundedReceiver<Cmd>, ui: Option<Ui>) -> std::thread::JoinHandle<()> {
    std::thread::Builder::new()
        .name("broker".into())
        .stack_size(16 << 20)
        .spawn(move || {
            let runtime = tokio::runtime::Builder::new_current_thread().enable_all().build().expect("tokio runtime");
            tokio::task::LocalSet::new().block_on(&runtime, drive(opts, rx, ui));
        })
        .expect("broker thread")
}

/// How the renderer was locked down, as the person is told.
#[derive(Debug, Clone, PartialEq)]
pub enum Verdict {
    /// no_new_privs, seccomp, descriptor limits and Landlock
    Full,
    /// As Full but without Landlock (why in the text)
    Partial(String),
    /// A required layer failed: pages are not loaded
    Blocked(String),
    /// --no-sandbox
    Off,
}

pub fn verdict(sandbox: bool, report: &Report) -> Verdict {
    if !sandbox {
        Verdict::Off
    } else if !(report.fds && report.no_new_privs && report.seccomp) {
        Verdict::Blocked(if report.problems.is_empty() { "the renderer could not lock itself down".into() } else { report.problems.clone() })
    } else if report.landlock_abi == 0 {
        Verdict::Partial(report.problems.clone())
    } else {
        Verdict::Full
    }
}

impl Verdict {
    /// What the window title adds, None when fully sandboxed.
    pub fn note(&self) -> Option<String> {
        match self {
            Verdict::Full => None,
            Verdict::Partial(_) => Some("partly sandboxed".into()),
            Verdict::Blocked(_) => Some("sandbox failed, pages blocked".into()),
            Verdict::Off => Some("not sandboxed".into()),
        }
    }

    fn line(&self, id: u32, pid: u32, report: &Report) -> String {
        let clean = |s: &str| clean(s, 400);
        match self {
            Verdict::Full => format!("sandbox on, renderer {id} (pid {pid}) locked down with no_new_privs, seccomp and Landlock ABI {}", report.landlock_abi),
            Verdict::Partial(why) => format!("sandbox partial, renderer {id} (pid {pid}) locked down with no_new_privs and seccomp, without Landlock ({})", clean(why)),
            Verdict::Blocked(why) => format!("error sandbox failed ({}). Pages are not loaded. --no-sandbox runs them without it (development only)", clean(why)),
            Verdict::Off => format!("sandbox off with --no-sandbox, renderer {id} (pid {pid}) runs pages with your user's rights (development only)"),
        }
    }
}

enum Outgoing {
    Msg(Vec<u8>),
    /// A fetch's answer: its request, of this `ipc::request_size`, stops counting as in flight
    /// once this is written.
    Reply(Vec<u8>, usize),
    /// An answer to a cookie or first-address question: the renderer may ask again once this is
    /// written. An honest renderer waits for the answer, so it never asks while one is queued.
    Answer(Vec<u8>),
}

impl Outgoing {
    fn bytes(&self) -> &[u8] {
        match self {
            Outgoing::Msg(b) | Outgoing::Reply(b, _) | Outgoing::Answer(b) => b,
        }
    }

    /// The bytes QUEUE_LIMIT counts: all but replies.
    fn counted(&self) -> usize {
        match self {
            Outgoing::Reply(..) => 0,
            other => other.bytes().len(),
        }
    }
}

/// What the broker holds for one renderer until it is written to the channel. A request stops
/// counting when its reply is written, before the renderer can read it, so the broker's counts
/// are never above the renderer's own.
#[derive(Default)]
struct Held {
    /// Bytes queued and not written yet, replies left out (QUEUE_LIMIT)
    queued: Cell<usize>,
    /// Requests in flight and their `ipc::request_size` together
    requests: Cell<usize>,
    request_bytes: Cell<usize>,
    /// A question's answer is queued and not written yet
    answering: Cell<bool>,
}

enum Incoming {
    Msg(ToBroker),
    /// The codec refused what the renderer sent.
    Bad(String),
    Closed,
}

/// What the broker loop waits for: a window command, a message from the renderer or a finished
/// fetch.
enum Next {
    Cmd(Option<Cmd>),
    From(Incoming),
    Fetched(u32, usize, Result<FetchResponse, String>),
}

/// One renderer process and the broker's record of it.
struct Renderer {
    id: u32,
    child: Child,
    out: UnboundedSender<Outgoing>,
    held: Rc<Held>,
    /// A channel of one: while the loop handles a message, one more can wait here decoded and the
    /// reader can have read and decoded the next, which then waits for room.
    incoming: Receiver<Incoming>,
    fetched: UnboundedReceiver<(u32, usize, Result<FetchResponse, String>)>,
    fetched_tx: UnboundedSender<(u32, usize, Result<FetchResponse, String>)>,
    /// Fetches still running for it, stopped when it ends.
    fetches: Vec<tokio::task::AbortHandle>,
    /// Device sizes asked for since the last frame the broker accepted, that one first. The
    /// renderer applies resizes in order, so a frame must have one of these sizes.
    sizes: Rc<RefCell<VecDeque<(u32, u32)>>>,
    /// The address the person typed last, until its navigation request arrives.
    typed: Option<Url>,
    last_input: Option<Instant>,
    text: TextLimit,
    /// Its frame and settled lines on stderr, limited like its text
    lines: TextLimit,
    reaped: bool,
}

impl Drop for Renderer {
    fn drop(&mut self) {
        for fetch in &self.fetches {
            fetch.abort();
        }
    }
}

impl Renderer {
    /// Queue bytes for the renderer. Err once more than QUEUE_LIMIT bytes other than replies wait
    /// to be written.
    fn queue(&self, item: Outgoing) -> Result<(), String> {
        let n = item.counted();
        // A writer that has stopped means the renderer has gone; its channel says why.
        if self.out.send(item).is_ok() {
            self.held.queued.set(self.held.queued.get() + n);
        }
        if self.held.queued.get() > QUEUE_LIMIT {
            return Err(format!("did not read the {} MB the broker had for it", QUEUE_LIMIT >> 20));
        }
        Ok(())
    }

    fn send(&self, msg: ToRenderer) -> Result<(), String> {
        self.queue(Outgoing::Msg(msg.encode()))
    }

    fn answer(&self, msg: ToRenderer) -> Result<(), String> {
        self.held.answering.set(true);
        self.queue(Outgoing::Answer(msg.encode()))
    }

    /// Start counting a request from the renderer, or say why it may not have one more open.
    fn open(&self, size: usize) -> Result<(), String> {
        let held = &self.held;
        if held.requests.get() >= MAX_IN_FLIGHT {
            return Err(format!("sent more than {MAX_IN_FLIGHT} requests at once"));
        }
        if held.request_bytes.get() + size > MAX_REQUEST_BYTES {
            return Err(format!("sent more than {} MB of requests at once", MAX_REQUEST_BYTES >> 20));
        }
        held.requests.set(held.requests.get() + 1);
        held.request_bytes.set(held.request_bytes.get() + size);
        Ok(())
    }

    fn reply(&self, id: u32, size: usize, result: Result<FetchResponse, String>) -> Result<(), String> {
        self.queue(Outgoing::Reply(reply(id, result), size))
    }

    fn expect_size(&self, size: (u32, u32)) {
        let mut sizes = self.sizes.borrow_mut();
        if sizes.back() != Some(&size) {
            sizes.push_back(size);
        }
        // A renderer that never paints still gets a bounded list.
        while sizes.len() > 256 {
            sizes.pop_front();
        }
    }

    /// Whether a frame of `size` can come from this renderer now. Sizes asked for before it are
    /// then forgotten: the renderer has applied them already.
    fn accept_frame(&self, size: (u32, u32)) -> bool {
        let mut sizes = self.sizes.borrow_mut();
        match sizes.iter().position(|s| *s == size) {
            Some(i) => {
                sizes.drain(..i);
                true
            }
            None => false,
        }
    }

    fn is_typed(&self, req: &FetchRequest) -> bool {
        req.mode == Mode::Navigate && req.initiator.is_none() && req.method == "GET" && self.typed.as_ref() == Some(&req.url)
    }

    fn recent_input(&self) -> bool {
        self.last_input.is_some_and(|t| t.elapsed() < ACTIVATION)
    }

    /// Whether one more line about its frames or settling may go to stderr: at most
    /// TEXT_PER_SECOND a second, like its text, with a count of those dropped.
    fn status_line(&mut self) -> bool {
        let (show, dropped) = self.lines.allow(Instant::now());
        if dropped > 0 {
            eprintln!("error renderer {} sent {dropped} more frames and settled notices in a second than are shown", self.id);
        }
        show
    }

    /// Note what the window sends that is the person's own: the address they typed, and input that
    /// counts as acting (a held key's repeats do not).
    fn input(&mut self, cmd: &Cmd) {
        match cmd {
            Cmd::Navigate(text) => {
                self.typed = evolve_browser::engine::typed_url(text);
                self.last_input = Some(Instant::now());
            }
            Cmd::Back | Cmd::Forward | Cmd::Reload | Cmd::Text(_) | Cmd::Key { kind: "down", repeat: false, .. } | Cmd::Pointer { kind: "down" | "up", .. } => self.last_input = Some(Instant::now()),
            _ => {}
        }
    }

    /// Whether a request the renderer says the person started comes after their input. A
    /// navigation uses the input up, so one click opens one page.
    fn activation(&mut self, req: &FetchRequest) -> bool {
        let active = req.user_activated && self.recent_input();
        if active && req.mode == Mode::Navigate {
            self.last_input = None;
        }
        active
    }

    /// End the process and say how it ended (nothing when that was said already).
    fn kill(&mut self) -> String {
        if std::mem::replace(&mut self.reaped, true) {
            return String::new();
        }
        let _ = self.child.kill();
        describe(self.child.wait().ok())
    }

    /// The process closed its channel: give it a moment to exit on its own, then end it.
    async fn reap(&mut self) -> String {
        for _ in 0..100 {
            if let Ok(Some(status)) = self.child.try_wait() {
                self.reaped = true;
                return describe(Some(status));
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        self.kill()
    }
}

fn describe(status: Option<std::process::ExitStatus>) -> String {
    match status {
        Some(s) if s.signal() == Some(libc::SIGSYS) => " (stopped by the sandbox for a system call it may not make)".into(),
        Some(s) if s.signal() == Some(libc::SIGKILL) => " (killed)".into(),
        Some(s) if s.signal().is_some() => format!(" (signal {})", s.signal().unwrap()),
        Some(s) => format!(" (exit status {})", s.code().unwrap_or(-1)),
        None => String::new(),
    }
}

/// Start a renderer: a socket pair, this program again with `--renderer`, an empty environment,
/// the socket as standard input, nothing as standard output and a pipe as standard error. `fail`
/// is only ever set in debug builds (`--renderer-fail`).
fn launch(id: u32, sandbox: bool, fail: Option<&str>) -> std::io::Result<Renderer> {
    let (ours, theirs) = std::os::unix::net::UnixStream::pair()?;
    let mut cmd = Command::new("/proc/self/exe");
    cmd.arg("--renderer");
    if !sandbox {
        cmd.arg("--no-sandbox");
    }
    if let Some(fail) = fail {
        cmd.arg(format!("--test-fail={fail}"));
    }
    cmd.env_clear().stdin(Stdio::from(OwnedFd::from(theirs))).stdout(Stdio::null()).stderr(Stdio::piped());
    let mut child = cmd.spawn()?;
    let stderr = child.stderr.take();
    let _ = std::thread::Builder::new().name(format!("renderer {id} stderr")).spawn(move || relay_stderr(id, stderr));
    ours.set_nonblocking(true)?;
    let (mut rd, mut wr) = tokio::net::UnixStream::from_std(ours)?.into_split();
    let sizes: Rc<RefCell<VecDeque<(u32, u32)>>> = Rc::default();
    let held = Rc::new(Held::default());
    let (out, mut out_rx) = unbounded_channel::<Outgoing>();
    let (in_tx, incoming) = channel::<Incoming>(1);
    let (fetched_tx, fetched) = unbounded_channel();
    let written = held.clone();
    tokio::task::spawn_local(async move {
        while let Some(item) = out_rx.recv().await {
            if wr.write_all(item.bytes()).await.is_err() {
                break;
            }
            written.queued.set(written.queued.get() - item.counted());
            match item {
                Outgoing::Reply(_, size) => {
                    written.requests.set(written.requests.get() - 1);
                    written.request_bytes.set(written.request_bytes.get() - size);
                }
                Outgoing::Answer(_) => written.answering.set(false),
                Outgoing::Msg(_) => {}
            }
        }
    });
    let expected = sizes.clone();
    tokio::task::spawn_local(async move {
        loop {
            // Reads use read(), never recvmsg(): descriptors a renderer tries to pass are
            // discarded by the kernel.
            let mut head = [0u8; 5];
            if rd.read_exact(&mut head).await.is_err() {
                let _ = in_tx.send(Incoming::Closed).await;
                return;
            }
            // The largest frame expected now, not when the wait for this message began.
            let frame_bytes = expected.borrow().iter().map(|(w, h)| *w as usize * *h as usize * 4).max().unwrap_or(0);
            let (kind, len) = match ipc::header(head, |k| ToBroker::max_len(k, frame_bytes)) {
                Ok(h) => h,
                Err(e) => {
                    let _ = in_tx.send(Incoming::Bad(e.0)).await;
                    return;
                }
            };
            let mut payload = vec![0u8; len];
            if rd.read_exact(&mut payload).await.is_err() {
                let _ = in_tx.send(Incoming::Bad("the stream ended inside a message".into())).await;
                return;
            }
            let msg = match ToBroker::decode(kind, &payload) {
                Ok(m) => Incoming::Msg(m),
                Err(e) => Incoming::Bad(e.0),
            };
            drop(payload);
            let stop = matches!(msg, Incoming::Bad(_));
            if in_tx.send(msg).await.is_err() || stop {
                return;
            }
        }
    });
    Ok(Renderer { id, child, out, held, incoming, fetched, fetched_tx, fetches: vec![], sizes, typed: None, last_input: None, text: TextLimit::new(), lines: TextLimit::new(), reaped: false })
}

/// Copy a renderer's stderr to ours, line by line, escaped by `clean`, at most 200 lines a second,
/// each prefixed with the renderer's number.
fn relay_stderr(id: u32, stderr: Option<ChildStderr>) {
    let Some(stderr) = stderr else { return };
    let mut reader = BufReader::new(stderr);
    let mut line = Vec::new();
    let (mut second, mut lines) = (Instant::now(), 0u32);
    loop {
        line.clear();
        match (&mut reader).take(4096).read_until(b'\n', &mut line) {
            Ok(0) | Err(_) => return,
            Ok(_) => {}
        }
        if second.elapsed() >= Duration::from_secs(1) {
            (second, lines) = (Instant::now(), 0);
        }
        lines += 1;
        if lines <= 200 {
            let text = line.strip_suffix(b"\n").unwrap_or(&line);
            eprintln!("renderer {id} says {}", clean(&String::from_utf8_lossy(text), 2048));
        }
    }
}

/// `text` cut to its first `max` characters, then escaped by `host::printable` as one line: the
/// same rule as page text the program prints, so a renderer cannot send the terminal commands,
/// start a line that reads as the program's own or hide text.
pub fn clean(text: &str, max: usize) -> String {
    let cut = text.char_indices().nth(max).map_or(text, |(i, _)| &text[..i]);
    host::printable(cut, false).into_owned()
}

/// The broker's checks on a request from a renderer, on top of the codec's and the client's.
/// A page's own script can ask for any of these (a `mailto:` link, a method with a line break),
/// so a failed check refuses the request; it does not end the renderer.
pub fn check_request(req: &FetchRequest) -> Result<(), String> {
    if !matches!(req.url.scheme(), "http" | "https" | "data" | "about") {
        return Err(format!("The browser cannot load {} addresses", clean(req.url.scheme(), 32)));
    }
    if !http::is_token(&req.method) {
        return Err("The request method is not an HTTP token".into());
    }
    // The engine refuses these too, but a renderer that was taken over skips its own checks.
    if policy::forbidden_method(&req.method) {
        return Err(format!("{} requests are not allowed", req.method.to_ascii_uppercase()));
    }
    for (name, value) in &req.headers {
        if !http::is_token(name) {
            return Err("A header name is not an HTTP token".into());
        }
        if !http::valid_header_value(value) {
            return Err("A header value holds NUL, CR or LF".into());
        }
    }
    Ok(())
}

/// A fetch's answer as the renderer gets it. Cookies stay with the broker: the client has stored
/// what a response sets, and its Set-Cookie headers, HttpOnly cookies included, never reach the
/// renderer (navigations and no-cors responses came with every header).
fn reply(id: u32, result: Result<FetchResponse, String>) -> Vec<u8> {
    let result = result.map(|mut res| {
        res.headers.retain(|(name, _)| !name.eq_ignore_ascii_case("set-cookie") && !name.eq_ignore_ascii_case("set-cookie2"));
        res
    });
    ToRenderer::FetchDone { id, result }.encode()
}

/// Console messages, dialogs and errors one renderer may show in a second; the rest are counted
/// and dropped, so a renderer cannot flood the terminal or the window.
const TEXT_PER_SECOND: u32 = 100;

struct TextLimit {
    since: Instant,
    shown: u32,
    dropped: u32,
}

impl TextLimit {
    fn new() -> Self {
        TextLimit { since: Instant::now(), shown: 0, dropped: 0 }
    }

    /// Whether one more message may be shown at `now`, and how many were dropped in the second
    /// before, told once when a new second starts.
    fn allow(&mut self, now: Instant) -> (bool, u32) {
        let mut dropped = 0;
        if now.saturating_duration_since(self.since) >= Duration::from_secs(1) {
            dropped = std::mem::take(&mut self.dropped);
            (self.since, self.shown) = (now, 0);
        }
        if self.shown < TEXT_PER_SECOND {
            self.shown += 1;
            (true, dropped)
        } else {
            self.dropped += 1;
            (false, dropped)
        }
    }
}

/// A `document.cookie` write from a renderer, taken as a script's: the client refuses one that
/// would replace, expire or shadow an HttpOnly cookie, and it never pushes an HttpOnly cookie of
/// its own site out of the jar to make room. A full jar takes room from the site that holds the
/// most, whose HttpOnly cookies go last but can go (`evolve_browser::net::cookies`).
fn set_cookie(client: &Client, url: &Url, value: &str) {
    if on_the_web(url) {
        client.set_script_cookie(url, value);
    }
}

/// The answer to a `document.cookie` read: the cookies scripts may read for `url`.
fn cookie_answer(client: &Client, url: &Url) -> String {
    if on_the_web(url) {
        client.script_cookies(url)
    } else {
        String::new()
    }
}

/// Cookies exist only for pages on the web; a data: or about: page has none.
fn on_the_web(url: &Url) -> bool {
    matches!(url.scheme(), "http" | "https")
}

/// The frame size the engine paints for a CSS size and scale, as `Engine::resize` clamps them.
pub fn device_size(width: u32, height: u32, dpr: f32) -> (u32, u32) {
    let dpr = if dpr.is_finite() { dpr.clamp(0.5, 3.0) } else { 1.0 };
    let (w, h) = (width.clamp(1, 8192), height.clamp(1, 8192));
    (((w as f32) * dpr).round().max(1.0) as u32, ((h as f32) * dpr).round().max(1.0) as u32)
}

/// An event from a renderer made safe to show, None to drop it, Err when no honest renderer
/// would send it. `css` is the page size in CSS pixels.
pub fn sanitize(event: OutEvent, css: (u32, u32)) -> Result<Option<OutEvent>, String> {
    let page = |v: f32, max: u32| v.clamp(0.0, max as f32);
    // The parsed address as the URL parser writes it, never the string the renderer sent: the
    // parser percent-encodes control characters rather than refuse them.
    let address = |url: String| if url.is_empty() { Ok(url) } else { Url::parse(&url).map(String::from).map_err(|_| "an address that is not a URL".to_string()) };
    Ok(Some(match event {
        OutEvent::Title { title } => OutEvent::Title { title: clean(&title, 256) },
        OutEvent::Url { url, can_back, can_forward } => OutEvent::Url { url: address(url)?, can_back, can_forward },
        OutEvent::Loading { loading, url } => OutEvent::Loading { loading, url: address(url)? },
        OutEvent::Cursor { cursor } => {
            let ok = cursor.len() <= 32 && cursor.bytes().all(|b| b.is_ascii_lowercase() || b == b'-');
            OutEvent::Cursor { cursor: if ok { cursor } else { "default".into() } }
        }
        // Escaped and cut once, where they are printed (`session::for_terminal`).
        OutEvent::Console { level, text } => OutEvent::Console { level: ipc::clip(&level, 16).into(), text },
        OutEvent::Dialog { kind, text } => OutEvent::Dialog { kind: ipc::clip(&kind, 16).into(), text },
        OutEvent::Error { text } => OutEvent::Error { text },
        // The window does not act on these yet.
        OutEvent::Clipboard { .. } | OutEvent::Download { .. } | OutEvent::Select { .. } => return Ok(None),
        OutEvent::Storage | OutEvent::Cookies => return Ok(None),
        OutEvent::Ime { enabled, x, y, w, h } => OutEvent::Ime { enabled, x: page(x, css.0), y: page(y, css.1), w: page(w, css.0), h: page(h, css.1) },
        OutEvent::Network { .. } => return Err("a network event, which only the web panel sends".into()),
    }))
}

enum Flow {
    Go,
    /// A headless run is over, with this exit status.
    Exit(i32),
}

struct Broker {
    opts: Options,
    ui: Option<Ui>,
    client: Rc<Client>,
    panics: Panics,
    next_id: u32,
    /// CSS size and scale the window asked for last.
    size: (u32, u32, f32),
    /// The page address the person opened or the renderer reported last, for the stopped page's
    /// "Try again".
    last_url: String,
    shot_failed: bool,
    /// Renderers that ended since a page the person asked for last settled or the person opened
    /// an address.
    ended: u32,
    /// A page the person asked for (an address, back, forward, reload, a link they clicked, the
    /// first page) has not settled yet: the next Settled may reset `ended`, once.
    resettable: bool,
    /// Since the broker last opened a page for the person (as for `resettable`, and the stopped
    /// page), the window has not heard that a page settled.
    unsettled: bool,
    /// The headless results taken so far (`Broker::once`).
    results: Cell<u8>,
}

/// Headless results the broker takes once per run.
const SHOT: u8 = 1;
const SCROLL: u8 = 2;
const SNAPSHOT: u8 = 4;
const FINISHED: u8 = 8;

async fn drive(opts: Options, mut rx: UnboundedReceiver<Cmd>, ui: Option<Ui>) {
    let size = (opts.width, opts.height, opts.dpr);
    let mut b = Broker { opts, ui, client: Rc::new(Client::direct(Policy::public(), None)), panics: Panics::default(), next_id: 1, size, last_url: String::new(), shot_failed: false, ended: 0, resettable: false, unsettled: false, results: Cell::new(0) };
    let first = b.opts.url.clone();
    let probe = b.opts.probe.take();
    let mut current = b.start(first.as_deref(), probe).await;
    loop {
        let Some(mut r) = current.take() else {
            if b.opts.headless.is_some() {
                std::process::exit(3);
            }
            // No renderer (the sandbox failed, or renderers keep ending): the window stays up,
            // its title saying why, and an address the person opens starts a new one.
            loop {
                match rx.recv().await {
                    None => return,
                    Some(Cmd::Resize { width, height, dpr }) => b.size = (width, height, dpr),
                    Some(Cmd::Navigate(text)) => {
                        b.ended = 0;
                        current = b.start(Some(&text), None).await;
                        break;
                    }
                    Some(_) => {}
                }
            }
            continue;
        };
        let next = poll_fn(|cx| {
            if let Poll::Ready(m) = r.incoming.poll_recv(cx) {
                return Poll::Ready(Next::From(m.unwrap_or(Incoming::Closed)));
            }
            if let Poll::Ready(Some((id, size, result))) = r.fetched.poll_recv(cx) {
                return Poll::Ready(Next::Fetched(id, size, result));
            }
            rx.poll_recv(cx).map(Next::Cmd)
        })
        .await;
        let outcome = match next {
            Next::Cmd(Some(cmd)) => {
                // The person opened an address: renderers may be started for it again.
                if let Cmd::Navigate(_) = cmd {
                    b.ended = 0;
                }
                b.forward(&mut r, cmd).map(|()| Flow::Go)
            }
            Next::Cmd(None) => {
                r.kill();
                return;
            }
            Next::Fetched(id, size, result) => r.reply(id, size, result).map(|()| Flow::Go),
            Next::From(Incoming::Msg(msg)) => b.handle(&mut r, msg),
            Next::From(Incoming::Bad(why)) => Err(format!("sent a bad message ({why})")),
            Next::From(Incoming::Closed) => {
                let how = r.reap().await;
                Err(format!("closed its channel{how}"))
            }
        };
        let ended = match outcome {
            Ok(Flow::Go) => {
                current = Some(r);
                continue;
            }
            Ok(Flow::Exit(code)) => {
                r.kill();
                if code != 0 {
                    std::process::exit(code);
                }
                return;
            }
            Err(why) => format!("it {why}{}", r.kill()),
        };
        eprintln!("error renderer {} ended because {ended}", r.id);
        current = b.replace().await;
        if current.is_none() && b.opts.headless.is_some() {
            eprintln!("error no page left to show");
            std::process::exit(1);
        }
    }
}

/// The address `session::after_panic` is given after a renderer ended. Web addresses may be tried
/// again and data: addresses (the stopped pages among them) keep it from offering the same page
/// twice. Anything else, or no address yet, counts as a page the program made.
fn retry_url(last: &str) -> &str {
    if ["https://", "http://", "data:"].iter().any(|p| last.starts_with(p)) {
        last
    } else {
        "data:"
    }
}

/// Renderers that may be replaced in a row, with no page the person asked for settling in
/// between. When one more ends the broker starts no new one until the person opens an address.
const MAX_ENDED: u32 = 3;

impl Broker {
    /// Start a renderer, wait for its report and, unless the sandbox failed, give it its size and
    /// first page. None when no renderer could be started or the sandbox failed.
    async fn start(&mut self, url: Option<&str>, probe: Option<String>) -> Option<Renderer> {
        let id = self.next_id;
        self.next_id += 1;
        let failed = |ui: &Option<Ui>| {
            if let Some(ui) = ui {
                let _ = ui.proxy.send_event(UiEvent::Sandbox(Some("renderer did not start".into())));
            }
        };
        let mut r = match launch(id, self.opts.sandbox, self.opts.fail.as_deref()) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("error could not start a renderer ({e})");
                failed(&self.ui);
                return None;
            }
        };
        let report = match tokio::time::timeout(HELLO_TIMEOUT, r.incoming.recv()).await {
            Ok(Some(Incoming::Msg(ToBroker::Hello(report)))) => report,
            _ => {
                eprintln!("error renderer {id} did not start{}", r.kill());
                failed(&self.ui);
                return None;
            }
        };
        let verdict = verdict(self.opts.sandbox, &report);
        eprintln!("{}", verdict.line(id, r.child.id(), &report));
        if let Some(ui) = &self.ui {
            let _ = ui.proxy.send_event(UiEvent::Sandbox(verdict.note()));
        }
        if let Verdict::Blocked(_) = verdict {
            r.kill();
            return None;
        }
        let (width, height, dpr) = self.size;
        r.expect_size(device_size(width, height, dpr));
        let headless = self.opts.headless.as_ref().map(session::Headless::run);
        // Nothing is queued yet, so these cannot go over QUEUE_LIMIT.
        let _ = r.send(ToRenderer::Init(Init { first_page: url.is_some(), javascript: self.opts.javascript, width, height, dpr, timeout_ms: self.opts.timeout_ms, headless }));
        #[cfg(debug_assertions)]
        if let Some(action) = probe {
            let _ = r.send(ToRenderer::Probe(action));
        }
        #[cfg(not(debug_assertions))]
        let _ = probe;
        if let Some(url) = url {
            let _ = self.forward(&mut r, Cmd::Navigate(url.to_string()));
        }
        Some(r)
    }

    /// After a renderer ended: the stopped page in a fresh one, as the engine does after a panic.
    async fn replace(&mut self) -> Option<Renderer> {
        if let Some(ui) = &self.ui {
            ui.frame.lock().unwrap().pixels.fill(0xffffff);
            let _ = ui.proxy.send_event(UiEvent::Frame);
        }
        self.ended += 1;
        if self.ended > MAX_ENDED {
            eprintln!("error renderers keep ending. A new one starts when you open an address");
            if let Some(ui) = &self.ui {
                let _ = ui.proxy.send_event(UiEvent::Sandbox(Some("pages stopped".into())));
            }
            return None;
        }
        let next = session::after_panic(retry_url(&self.last_url), self.panics.stopped());
        // Nothing left to try: a renderer with no page, so the person can type another address.
        if next.is_none() && self.opts.headless.is_some() {
            return None;
        }
        let r = self.start(next.as_deref(), None).await;
        // The stopped page is the broker's own, not one the person asked for.
        self.resettable = false;
        r
    }

    /// Whether a headless result of this kind is the first of the run. The broker prints one
    /// screenshot, scroll timing and text dump, and ignores any that come after them or after
    /// Finished, and any Finished after the first.
    fn once(&self, kind: u8) -> bool {
        let seen = self.results.get();
        self.results.set(seen | kind);
        seen & (kind | FINISHED) == 0
    }

    /// What a Settled from the renderer does. It resets the count of renderers that ended in a row
    /// once per page the window asked for, so a renderer that keeps saying it settled cannot keep
    /// that count down. It says whether to print a status line, within the renderer's limit, and
    /// whether to tell the window, which hears it once for each renderer and each page the person
    /// asked for whatever that limit (a windowed screenshot waits for it).
    fn settled(&mut self, r: &mut Renderer) -> (bool, bool) {
        if std::mem::take(&mut self.resettable) {
            self.ended = 0;
        }
        (r.status_line(), std::mem::take(&mut self.unsettled))
    }

    /// Pass a window command on. Err when the renderer has left too much unread.
    fn forward(&mut self, r: &mut Renderer, cmd: Cmd) -> Result<(), String> {
        self.panics.commands(std::slice::from_ref(&cmd));
        r.input(&cmd);
        match &cmd {
            Cmd::Navigate(_) => {
                self.last_url = r.typed.as_ref().map(Url::to_string).unwrap_or_default();
                (self.resettable, self.unsettled) = (true, true);
            }
            Cmd::Back | Cmd::Forward | Cmd::Reload => (self.resettable, self.unsettled) = (true, true),
            Cmd::Resize { width, height, dpr } => {
                self.size = (*width, *height, *dpr);
                r.expect_size(device_size(*width, *height, *dpr));
            }
            _ => {}
        }
        r.send(ToRenderer::Cmd(cmd))
    }

    /// Act on one message. Err says what the renderer did that no honest one does; it is ended.
    fn handle(&mut self, r: &mut Renderer, msg: ToBroker) -> Result<Flow, String> {
        let headless = self.opts.headless.as_ref();
        // An honest renderer waits for each answer before it asks again.
        if matches!(msg, ToBroker::FirstUrl(_) | ToBroker::GetCookies(_)) && r.held.answering.get() {
            return Err("asked for cookies or an address again before reading the answer".into());
        }
        match msg {
            ToBroker::Hello(_) => return Err("sent a second report".into()),
            ToBroker::Fetch { id, mut req } => {
                let size = ipc::request_size(&req);
                r.open(size)?;
                if let Err(why) = check_request(&req) {
                    r.reply(id, size, Err(why))?;
                    return Ok(Flow::Go);
                }
                req.typed = r.is_typed(&req);
                if req.typed {
                    r.typed = None;
                }
                req.user_activated = r.activation(&req);
                // A link the person clicked (the broker saw the input) is a page they asked for.
                if req.user_activated && req.mode == Mode::Navigate {
                    (self.resettable, self.unsettled) = (true, true);
                }
                let (client, done) = (self.client.clone(), r.fetched_tx.clone());
                let task = tokio::task::spawn_local(async move { client.fetch(req).await });
                r.fetches.retain(|f| !f.is_finished());
                r.fetches.push(task.abort_handle());
                tokio::task::spawn_local(async move {
                    // A request that panics still gets an answer, as natively.
                    let result = task.await.unwrap_or_else(|_| Err("The request failed".into()));
                    let _ = done.send((id, size, result));
                });
            }
            ToBroker::FirstUrl(mut req) => {
                let url = if check_request(&req).is_ok() {
                    req.typed = r.is_typed(&req);
                    self.client.first_url(&req)
                } else {
                    req.url
                };
                r.answer(ToRenderer::FirstUrlIs(url.to_string()))?;
            }
            ToBroker::GetCookies(url) => r.answer(ToRenderer::CookiesAre(cookie_answer(&self.client, &url)))?,
            ToBroker::SetCookie { url, value } => set_cookie(&self.client, &url, &value),
            ToBroker::Frame { width, height, paint_ms, rgba } => {
                if !r.accept_frame((width, height)) {
                    return Err(format!("sent a {width}x{height} frame, not the size asked for"));
                }
                if r.status_line() {
                    eprintln!("frame {width}x{height} paint {paint_ms:.1} ms");
                }
                if let Some(ui) = &self.ui {
                    session::copy_frame(width, height, &rgba, &ui.frame);
                    let _ = ui.proxy.send_event(UiEvent::Frame);
                }
            }
            ToBroker::Event(event) => {
                let Some(event) = sanitize(event, (self.size.0, self.size.1)).map_err(|e| format!("sent {e}"))? else { return Ok(Flow::Go) };
                match &event {
                    OutEvent::Url { url, .. } => self.last_url = url.clone(),
                    OutEvent::Loading { loading: false, url } => {
                        self.panics.loaded(url);
                        self.last_url = url.clone();
                    }
                    OutEvent::Console { .. } | OutEvent::Dialog { .. } | OutEvent::Error { .. } => {
                        let (show, dropped) = r.text.allow(Instant::now());
                        if dropped > 0 {
                            eprintln!("error renderer {} sent {dropped} more messages in a second than are shown", r.id);
                        }
                        if !show {
                            return Ok(Flow::Go);
                        }
                    }
                    _ => {}
                }
                match &self.ui {
                    Some(ui) => ui.engine(event),
                    None => session::report(event, self.opts.verbose),
                }
            }
            ToBroker::Settled { secs, timed_out, paints, median_ms } => {
                let (line, tell) = self.settled(r);
                if line {
                    let settled = session::Settled { secs, timed_out, paints, median_ms };
                    eprintln!("{}", session::settled_line(&settled, self.client.log.borrow().len()));
                }
                if let (true, Some(ui)) = (tell, &self.ui) {
                    let _ = ui.proxy.send_event(UiEvent::Settled);
                }
            }
            ToBroker::Shot(shot) => {
                let Some(path) = headless.and_then(|h| h.screenshot.as_ref()) else { return Err("sent a screenshot nobody asked for".into()) };
                if let Some((w, h, _)) = &shot {
                    if !r.accept_frame((*w, *h)) {
                        return Err("sent a screenshot of the wrong size".into());
                    }
                }
                if self.once(SHOT) {
                    self.shot_failed = !session::save_screenshot(path, shot.as_ref().map(|(w, h, rgba)| (*w, *h, &rgba[..])));
                }
            }
            ToBroker::Scroll(s) if headless.is_some_and(|h| h.scroll > 0) => {
                if self.once(SCROLL) {
                    session::print_scroll(&s);
                }
            }
            // print_text escapes it, as for the engine in this process.
            ToBroker::Snapshot { title, url, text } if headless.is_some_and(|h| h.dump_text) => {
                if self.once(SNAPSHOT) {
                    session::print_text(&title, &url, &text);
                }
            }
            ToBroker::Scroll(_) | ToBroker::Snapshot { .. } => return Err("sent headless results nobody asked for".into()),
            ToBroker::Finished => match headless {
                Some(h) if self.once(FINISHED) && !h.hold => return Ok(Flow::Exit(if self.shot_failed { 1 } else { 0 })),
                Some(_) => {}
                None => return Err("sent headless results nobody asked for".into()),
            },
            #[cfg(debug_assertions)]
            ToBroker::ProbeResult(answer) => eprintln!("probe {}", clean(&answer, 2048)),
        }
        Ok(Flow::Go)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use evolve_browser::net::Credentials;

    fn req(url: &str, mode: Mode) -> FetchRequest {
        FetchRequest::get(Url::parse(url).unwrap(), None, mode, "document")
    }

    /// A renderer record with no process behind it, and the queue nothing reads.
    fn renderer() -> (Renderer, UnboundedReceiver<Outgoing>) {
        let (out, unread) = unbounded_channel();
        let (_, incoming) = channel(1);
        let (fetched_tx, fetched) = unbounded_channel();
        let child = Command::new("true").spawn().unwrap();
        let r = Renderer { id: 1, child, out, held: Rc::default(), incoming, fetched, fetched_tx, fetches: vec![], sizes: Rc::default(), typed: None, last_input: None, text: TextLimit::new(), lines: TextLimit::new(), reaped: false };
        (r, unread)
    }

    fn broker() -> Broker {
        let opts = Options { url: None, javascript: true, width: 800, height: 600, dpr: 1.0, timeout_ms: 1000.0, verbose: false, headless: None, sandbox: true, probe: None, fail: None };
        Broker { opts, ui: None, client: Rc::new(Client::direct(Policy::public(), None)), panics: Panics::default(), next_id: 1, size: (800, 600, 1.0), last_url: String::new(), shot_failed: false, ended: 0, resettable: false, unsettled: false, results: Cell::new(0) }
    }

    #[test]
    fn a_renderer_that_stops_reading_is_ended() {
        let (r, _unread) = renderer();
        // Zeroed and never written, so these take address space, not memory.
        assert!(r.send(ToRenderer::Shutdown).is_ok());
        assert!(r.queue(Outgoing::Msg(vec![0; QUEUE_LIMIT / 2])).is_ok());
        assert_eq!(r.held.queued.get(), QUEUE_LIMIT / 2 + 5);
        assert_eq!(r.queue(Outgoing::Answer(vec![0; QUEUE_LIMIT / 2])).unwrap_err(), "did not read the 256 MB the broker had for it");
        let _ = { r }.kill();
    }

    #[test]
    fn replies_a_busy_renderer_has_not_read_do_not_end_it() {
        // An honest renderer in a long script reads nothing for a while, and the replies to all
        // its open requests wait for it, more than QUEUE_LIMIT together.
        let (r, _unread) = renderer();
        for _ in 0..MAX_IN_FLIGHT {
            r.open(0).unwrap();
            assert!(r.queue(Outgoing::Reply(vec![0; 32 << 20], 0)).is_ok());
        }
        assert_eq!(r.held.queued.get(), 0);
        // No request is open beyond them, so no reply can come beyond them.
        assert!(r.open(0).is_err());
        assert!(r.send(ToRenderer::Shutdown).is_ok());
        let _ = { r }.kill();
    }

    fn res(body: Vec<u8>) -> FetchResponse {
        FetchResponse { url: Url::parse("https://a.test/").unwrap(), status: 200, status_text: "OK".into(), headers: vec![], body, redirected: false }
    }

    #[test]
    fn a_question_is_not_asked_again_before_its_answer_is_written() {
        let (mut b, (mut r, _unread)) = (broker(), renderer());
        let url = Url::parse("https://a.test/").unwrap();
        assert!(b.handle(&mut r, ToBroker::GetCookies(url.clone())).is_ok());
        let again = [ToBroker::GetCookies(url.clone()), ToBroker::FirstUrl(req("https://a.test/", Mode::Navigate))];
        for msg in again {
            assert_eq!(b.handle(&mut r, msg).err().unwrap(), "asked for cookies or an address again before reading the answer");
        }
        // Once the writer has put the answer on the channel the renderer may ask again.
        r.held.answering.set(false);
        assert!(b.handle(&mut r, ToBroker::FirstUrl(req("http://a.test/", Mode::Navigate))).is_ok());
        assert!(r.held.answering.get());
        let _ = r.kill();
    }

    #[test]
    fn requests_in_flight_are_capped_by_count_and_size() {
        let (r, _unread) = renderer();
        assert!(r.open(MAX_REQUEST_BYTES - 10).is_ok());
        assert_eq!(r.open(11).unwrap_err(), "sent more than 40 MB of requests at once");
        assert!((1..MAX_IN_FLIGHT).all(|_| r.open(0).is_ok()));
        assert_eq!(r.open(0).unwrap_err(), "sent more than 16 requests at once");
        let _ = { r }.kill();
    }

    #[test]
    fn user_activation_is_used_up_and_key_repeats_do_not_renew_it() {
        let (mut r, _unread) = renderer();
        let mut nav = req("https://a.test/", Mode::Navigate);
        nav.user_activated = true;
        r.input(&Cmd::Key { kind: "down", key: "a".into(), code: "KeyA".into(), mods: 0, repeat: true });
        assert!(!r.activation(&nav), "a held key's repeats are not the person acting");
        r.input(&Cmd::Pointer { kind: "down", x: 1.0, y: 1.0, button: 0, buttons: 1, mods: 0 });
        let mut image = req("https://a.test/i.png", Mode::NoCors);
        image.user_activated = true;
        assert!(r.activation(&image) && r.activation(&image), "a subresource does not use it up");
        assert!(r.activation(&nav));
        assert!(!r.activation(&nav), "one click, one navigation");
        nav.user_activated = false;
        r.input(&Cmd::Key { kind: "down", key: "Enter".into(), code: "Enter".into(), mods: 0, repeat: false });
        assert!(!r.activation(&nav), "only when the renderer says the person started it");
        let _ = r.kill();
    }

    #[test]
    fn only_a_page_the_window_asked_for_resets_the_ended_count() {
        let (mut b, (mut r, _unread)) = (broker(), renderer());
        let settled = || ToBroker::Settled { secs: 1.0, timed_out: false, paints: 1, median_ms: 1.0 };
        b.ended = 2;
        b.handle(&mut r, settled()).unwrap();
        assert_eq!(b.ended, 2, "no page the window asked for");
        b.forward(&mut r, Cmd::Reload).unwrap();
        b.handle(&mut r, settled()).unwrap();
        assert_eq!(b.ended, 0);
        b.ended = 2;
        b.handle(&mut r, settled()).unwrap();
        assert_eq!(b.ended, 2, "once per page");
        let _ = r.kill();
    }

    #[test]
    fn the_window_hears_that_a_page_settled_whatever_the_status_line_limit() {
        // A windowed screenshot waits for it. Frames can use up the status lines of a second.
        let (mut b, (mut r, _unread)) = (broker(), renderer());
        b.forward(&mut r, Cmd::Reload).unwrap();
        while r.status_line() {}
        assert_eq!(b.settled(&mut r), (false, true));
        assert!(!b.settled(&mut r).1, "once per page");
        b.forward(&mut r, Cmd::Navigate("https://a.test/".into())).unwrap();
        assert!(b.settled(&mut r).1);
        // And after a link the person clicked.
        let runtime = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
        tokio::task::LocalSet::new().block_on(&runtime, async {
            r.input(&Cmd::Pointer { kind: "down", x: 1.0, y: 1.0, button: 0, buttons: 1, mods: 0 });
            let mut nav = req("data:,x", Mode::Navigate);
            nav.user_activated = true;
            b.handle(&mut r, ToBroker::Fetch { id: 1, req: nav }).unwrap();
        });
        assert!(b.settled(&mut r).1);
        let _ = r.kill();
    }

    #[test]
    fn headless_results_are_taken_once() {
        let b = broker();
        assert!(b.once(SNAPSHOT) && !b.once(SNAPSHOT), "one text dump");
        assert!(b.once(SCROLL) && b.once(SHOT) && !b.once(SHOT));
        assert!(b.once(FINISHED) && !b.once(FINISHED), "a second Finished is ignored");
        let b = broker();
        assert!(b.once(FINISHED));
        assert!(!b.once(SNAPSHOT) && !b.once(SCROLL) && !b.once(SHOT), "nothing after Finished");
    }

    #[test]
    fn a_dead_renderers_fetches_are_stopped() {
        let runtime = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
        tokio::task::LocalSet::new().block_on(&runtime, async {
            let (mut r, _unread) = renderer();
            let fetch = tokio::task::spawn_local(std::future::pending::<()>());
            r.fetches.push(fetch.abort_handle());
            let _ = r.kill();
            drop(r);
            let ended = tokio::time::timeout(Duration::from_secs(5), fetch).await;
            assert!(ended.is_ok_and(|done| done.unwrap_err().is_cancelled()), "the fetch kept running");
        });
    }

    #[test]
    fn text_events_are_rate_limited() {
        let mut limit = TextLimit::new();
        let start = limit.since;
        assert!((0..TEXT_PER_SECOND).all(|_| limit.allow(start) == (true, 0)));
        assert_eq!(limit.allow(start), (false, 0));
        assert_eq!(limit.allow(start + Duration::from_millis(999)), (false, 0));
        assert_eq!(limit.allow(start + Duration::from_secs(1)), (true, 2), "a new second, and how many were dropped");
    }

    #[test]
    fn a_renderer_cannot_replace_or_read_an_httponly_cookie() {
        // The client refuses these since the engine's own HttpOnly fix; here through the broker's
        // handlers, with the values a renderer that was taken over can send.
        let client = Client::direct(Policy::public(), None);
        let url = Url::parse("https://bank.test/").unwrap();
        assert!(client.jar.borrow_mut().set(&url, "sid=secret; HttpOnly; Path=/", evolve_browser::net::cookies::Api::Http));
        for write in ["sid=evil; Path=/", "sid=; Path=/; Max-Age=0", "sid=evil; Path=/; HttpOnly", "sid=evil; Path=/; Expires=Thu, 01 Jan 1970 00:00:00 GMT"] {
            set_cookie(&client, &url, write);
        }
        assert_eq!(client.jar.borrow().get("bank.test", "/", "sid").map(|c| c.value().to_string()).as_deref(), Some("secret"));
        assert_eq!(cookie_answer(&client, &url), "", "HttpOnly cookies are not for scripts");
        set_cookie(&client, &url, "theme=dark");
        assert_eq!(cookie_answer(&client, &url), "theme=dark");
        // No cookies for pages off the web.
        set_cookie(&client, &Url::parse("data:,x").unwrap(), "a=1");
        assert_eq!(cookie_answer(&client, &Url::parse("data:,x").unwrap()), "");
    }

    #[test]
    fn requests_from_a_renderer_are_checked() {
        assert!(check_request(&req("https://a.test/", Mode::Navigate)).is_ok());
        assert!(check_request(&req("data:,x", Mode::NoCors)).is_ok());
        for url in ["file:///etc/passwd", "ftp://a.test/", "javascript:alert(1)", "blob:https://a.test/x", "mailto:a@a.test"] {
            assert!(check_request(&req(url, Mode::NoCors)).is_err(), "{url}");
        }
        assert!(on_the_web(&Url::parse("https://a.test/").unwrap()) && !on_the_web(&Url::parse("data:,x").unwrap()));
        let mut r = req("https://a.test/", Mode::Cors);
        r.method = "GET /x HTTP/1.1\r\nX-Evil: 1\r\n\r\nGET".into();
        assert_eq!(check_request(&r).unwrap_err(), "The request method is not an HTTP token");
        r.method = "PATCH".into();
        r.headers = vec![("X-Ok".into(), "a b".into())];
        assert!(check_request(&r).is_ok());
        r.headers = vec![("X-Bad Name".into(), "v".into())];
        assert!(check_request(&r).is_err());
        r.headers = vec![("X-A".into(), "v\r\nCookie: stolen".into())];
        assert!(check_request(&r).is_err());
        r.headers = vec![("X-A".into(), "v\0".into())];
        assert!(check_request(&r).is_err());
        r.headers = vec![];
        for method in ["M-SEARCH", "PROPFIND", "patch"] {
            r.method = method.into();
            assert!(check_request(&r).is_ok(), "{method}");
        }
        // The Fetch standard's forbidden methods, which only the engine refused before.
        for method in ["CONNECT", "trace", "Track"] {
            r.method = method.into();
            assert!(check_request(&r).unwrap_err().ends_with("requests are not allowed"), "{method}");
        }
        for method in ["", "GET ", "GÉT"] {
            r.method = method.into();
            assert!(check_request(&r).is_err(), "{method:?}");
        }
        let _ = Credentials::Omit;
    }

    #[test]
    fn only_the_typed_navigation_counts_as_typed() {
        let (mut r, _unread) = renderer();
        r.typed = evolve_browser::engine::typed_url("http://bank.test/");
        let typed = req("http://bank.test/", Mode::Navigate);
        assert!(r.is_typed(&typed));
        // The same address from a page, as a subresource, as a POST or another address is not.
        let mut from_page = typed.clone();
        from_page.initiator = Some(Url::parse("https://evil.test/").unwrap());
        let mut post = typed.clone();
        post.method = "POST".into();
        for other in [from_page, post, req("http://bank.test/", Mode::NoCors), req("http://other.test/", Mode::Navigate)] {
            assert!(!r.is_typed(&other), "{}", other.url);
        }
        // Text that is not a URL is typed as the engine reads it.
        r.typed = evolve_browser::engine::typed_url("example.org");
        assert!(r.is_typed(&req("https://example.org/", Mode::Navigate)));
        // A person acted only if the broker saw input in the last second.
        assert!(!r.recent_input());
        r.last_input = Some(Instant::now());
        assert!(r.recent_input());
        r.last_input = Instant::now().checked_sub(Duration::from_secs(2));
        assert!(!r.recent_input());
        let _ = r.kill();
    }

    #[test]
    fn text_from_a_renderer_cannot_drive_the_terminal() {
        // Shown as escapes, one rule for all text the program prints (host::printable).
        assert_eq!(clean("a\u{1b}]52;c;ZXZpbA==\u{7}b\nsettled 1 s", 100), r"a\x1b]52;c;ZXZpbA==\x07b\nsettled 1 s");
        assert_eq!(clean("x\u{202e}y\u{9b}z\\x1b", 100), r"x\u{202e}y\x9bz\\x1b");
        // Cut first, then escaped: a cut cannot split an escape.
        assert_eq!(clean("long", 2), "lo");
        assert_eq!(clean("é\u{1b}é", 2), r"é\x1b");
        let title = sanitize(OutEvent::Title { title: "\u{1b}]0;fake\u{7}".repeat(100) }, (800, 600)).unwrap().unwrap();
        assert!(matches!(&title, OutEvent::Title { title } if title.starts_with(r"\x1b]0;fake\x07") && !title.contains(['\u{1b}', '\u{7}'])), "{title:?}");
        // Console text is left for session::for_terminal, which escapes it once where it is printed.
        let console = sanitize(OutEvent::Console { level: "error-and-more-than-16".into(), text: "a\u{1b}b".into() }, (1, 1)).unwrap().unwrap();
        assert!(matches!(&console, OutEvent::Console { level, text } if level == "error-and-more-t" && text == "a\u{1b}b"), "{console:?}");
        assert!(matches!(session::for_terminal(console), OutEvent::Console { text, .. } if text == r"a\x1bb"));
        assert!(sanitize(OutEvent::Network { route: "tor".into(), state: "ready".into(), detail: String::new() }, (1, 1)).is_err());
        assert!(sanitize(OutEvent::Url { url: "not a url".into(), can_back: false, can_forward: false }, (1, 1)).is_err());
        assert!(sanitize(OutEvent::Clipboard { text: "x".into() }, (1, 1)).unwrap().is_none());
        assert!(matches!(sanitize(OutEvent::Cursor { cursor: "url(x)".into() }, (1, 1)).unwrap(), Some(OutEvent::Cursor { cursor }) if cursor == "default"));
        assert!(matches!(sanitize(OutEvent::Ime { enabled: true, x: -5.0, y: 1e9, w: 3.0, h: 4.0 }, (800, 600)).unwrap(), Some(OutEvent::Ime { x, y, .. }) if x == 0.0 && y == 600.0));
    }

    #[test]
    fn no_reply_carries_a_set_cookie_header() {
        // Navigations and no-cors responses came with every header, HttpOnly cookies included.
        let headers = [("Set-Cookie", "sid=secret; HttpOnly"), ("content-type", "text/html"), ("set-cookie2", "old=1"), ("SET-COOKIE", "b=2"), ("X-Other", "set-cookie")];
        let res = FetchResponse { headers: headers.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect(), ..res(b"x".to_vec()) };
        let bytes = reply(7, Ok(res));
        let len = u32::from_le_bytes(bytes[..4].try_into().unwrap()) as usize;
        match ToRenderer::decode(bytes[4], &bytes[5..4 + len]).unwrap() {
            ToRenderer::FetchDone { id: 7, result: Ok(res) } => {
                let names: Vec<&str> = res.headers.iter().map(|(k, _)| k.as_str()).collect();
                assert_eq!(names, ["content-type", "X-Other"]);
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn addresses_from_a_renderer_are_passed_on_as_parsed() {
        // The URL parser percent-encodes control characters instead of failing (and drops them at
        // either end), so the string a renderer sent is replaced by the parsed address.
        let raw = "https://a.test/p\u{7f}?q=\u{9b}#\u{1b}]52;c;aGk=\u{7}x\u{7}";
        let parsed = "https://a.test/p%7F?q=%C2%9B#%1B]52;c;aGk=%07x";
        let url = |event: Option<OutEvent>| match event {
            Some(OutEvent::Url { url, .. } | OutEvent::Loading { url, .. }) => url,
            other => panic!("{other:?}"),
        };
        assert_eq!(url(sanitize(OutEvent::Url { url: raw.into(), can_back: true, can_forward: false }, (1, 1)).unwrap()), parsed);
        assert_eq!(url(sanitize(OutEvent::Loading { loading: false, url: raw.into() }, (1, 1)).unwrap()), parsed);
        assert_eq!(url(sanitize(OutEvent::Loading { loading: true, url: "data:text/html,a\u{1b}[2Jb".into() }, (1, 1)).unwrap()), "data:text/html,a%1B[2Jb");
        assert_eq!(url(sanitize(OutEvent::Loading { loading: true, url: String::new() }, (1, 1)).unwrap()), "");
    }

    #[test]
    fn frames_must_have_a_size_asked_for_since_the_last_frame() {
        let (mut r, _unread) = renderer();
        r.expect_size((800, 600));
        // A window drag: many sizes before the renderer reads any of them.
        for w in 0..20 {
            r.expect_size((900 + w, 600));
        }
        r.expect_size((800, 600));
        assert!(r.accept_frame((800, 600)), "the size before the drag");
        assert!(r.accept_frame((905, 600)), "a size during the drag");
        assert!(!r.accept_frame((903, 600)), "a size the renderer has already passed");
        assert!(!r.accept_frame((801, 600)) && !r.accept_frame((1, 1)));
        assert!(r.accept_frame((800, 600)), "the last size");
        assert!(!r.accept_frame((919, 600)));
        let _ = r.kill();
    }

    #[test]
    fn a_stopped_page_that_ends_its_renderer_is_not_shown_again() {
        let stopped = session::after_panic("data:", 1).unwrap();
        assert!(session::after_panic(retry_url(&stopped), 2).is_none());
        assert_eq!(retry_url("https://a.test/"), "https://a.test/");
        for other in ["", "about:blank", "javascript:alert(1)"] {
            assert_eq!(retry_url(other), "data:");
        }
    }

    #[test]
    fn frame_sizes_follow_the_engine() {
        assert_eq!(device_size(1280, 800, 1.0), (1280, 800));
        assert_eq!(device_size(1280, 800, 1.5), (1920, 1200));
        assert_eq!(device_size(0, 20000, 9.0), (3, 24576));
        assert_eq!(device_size(100, 100, f32::NAN), (100, 100));
        assert_eq!(device_size(333, 111, 1.25), (416, 139));
    }

    #[test]
    fn the_verdict_fails_closed() {
        let full = Report { fds: true, no_new_privs: true, landlock_abi: 10, seccomp: true, problems: String::new() };
        assert_eq!(verdict(true, &full), Verdict::Full);
        assert!(verdict(true, &full).note().is_none());
        assert!(matches!(verdict(true, &Report { landlock_abi: 0, problems: "Landlock is not in this kernel".into(), ..full.clone() }), Verdict::Partial(_)));
        for broken in [Report { seccomp: false, ..full.clone() }, Report { no_new_privs: false, ..full.clone() }, Report { fds: false, ..full.clone() }, Report::default()] {
            assert!(matches!(verdict(true, &broken), Verdict::Blocked(_)), "{broken:?}");
        }
        assert_eq!(verdict(false, &Report::default()), Verdict::Off);
        assert_eq!(verdict(false, &full).note().as_deref(), Some("not sandboxed"));
    }
}
