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

use crate::ipc::{self, Cmd, Init, Report, ToBroker, ToRenderer};
use crate::session::{self, Options, Panics, Ui, UiEvent};
use evolve_browser::host::OutEvent;
use evolve_browser::host;
use evolve_browser::net::client::Client;
use evolve_browser::net::direct::Policy;
use evolve_browser::net::{http, policy, FetchRequest, Mode};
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
use tokio::sync::mpsc::{unbounded_channel, UnboundedReceiver, UnboundedSender};
use url::Url;

/// Requests one renderer may have open; its own loader queues the rest (`renderer.rs`).
pub const MAX_IN_FLIGHT: usize = crate::renderer::MAX_IN_FLIGHT;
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
    /// A fetch's answer: its request stops counting as in flight once this is written.
    Reply(Vec<u8>),
}

enum Incoming {
    Msg(ToBroker),
    /// The codec refused what the renderer sent.
    Bad(String),
    Closed,
}

/// One renderer process and the broker's record of it.
struct Renderer {
    id: u32,
    child: Child,
    out: UnboundedSender<Outgoing>,
    incoming: UnboundedReceiver<Incoming>,
    /// Device sizes asked for since the last frame the broker accepted, that one first. The
    /// renderer applies resizes in order, so a frame must have one of these sizes.
    sizes: Rc<RefCell<VecDeque<(u32, u32)>>>,
    in_flight: Rc<Cell<usize>>,
    /// The address the person typed last, until its navigation request arrives.
    typed: Option<Url>,
    last_input: Option<Instant>,
}

impl Renderer {
    fn send(&self, msg: ToRenderer) {
        let _ = self.out.send(Outgoing::Msg(msg.encode()));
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

    /// End the process and say how it ended.
    fn kill(&mut self) -> String {
        let _ = self.child.kill();
        describe(self.child.wait().ok())
    }

    /// The process closed its channel: give it a moment to exit on its own, then end it.
    async fn reap(&mut self) -> String {
        for _ in 0..100 {
            if let Ok(Some(status)) = self.child.try_wait() {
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
/// the socket as standard input, nothing as standard output and a pipe as standard error.
fn launch(id: u32, sandbox: bool) -> std::io::Result<Renderer> {
    let (ours, theirs) = std::os::unix::net::UnixStream::pair()?;
    let mut cmd = Command::new("/proc/self/exe");
    cmd.arg("--renderer");
    if !sandbox {
        cmd.arg("--no-sandbox");
    }
    cmd.env_clear().stdin(Stdio::from(OwnedFd::from(theirs))).stdout(Stdio::null()).stderr(Stdio::piped());
    let mut child = cmd.spawn()?;
    let stderr = child.stderr.take();
    let _ = std::thread::Builder::new().name(format!("renderer {id} stderr")).spawn(move || relay_stderr(id, stderr));
    ours.set_nonblocking(true)?;
    let (mut rd, mut wr) = tokio::net::UnixStream::from_std(ours)?.into_split();
    let sizes: Rc<RefCell<VecDeque<(u32, u32)>>> = Rc::default();
    let in_flight = Rc::new(Cell::new(0usize));
    let (out, mut out_rx) = unbounded_channel::<Outgoing>();
    let (in_tx, incoming) = unbounded_channel::<Incoming>();
    let flight = in_flight.clone();
    tokio::task::spawn_local(async move {
        while let Some(item) = out_rx.recv().await {
            let (bytes, reply) = match item {
                Outgoing::Msg(b) => (b, false),
                Outgoing::Reply(b) => (b, true),
            };
            if wr.write_all(&bytes).await.is_err() {
                break;
            }
            if reply {
                flight.set(flight.get().saturating_sub(1));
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
                let _ = in_tx.send(Incoming::Closed);
                return;
            }
            // The largest frame expected now, not when the wait for this message began.
            let frame_bytes = expected.borrow().iter().map(|(w, h)| *w as usize * *h as usize * 4).max().unwrap_or(0);
            let (kind, len) = match ipc::header(head, |k| ToBroker::max_len(k, frame_bytes)) {
                Ok(h) => h,
                Err(e) => {
                    let _ = in_tx.send(Incoming::Bad(e.0));
                    return;
                }
            };
            let mut payload = vec![0u8; len];
            if rd.read_exact(&mut payload).await.is_err() {
                let _ = in_tx.send(Incoming::Bad("the stream ended inside a message".into()));
                return;
            }
            let msg = match ToBroker::decode(kind, &payload) {
                Ok(m) => Incoming::Msg(m),
                Err(e) => Incoming::Bad(e.0),
            };
            let stop = matches!(msg, Incoming::Bad(_));
            if in_tx.send(msg).is_err() || stop {
                return;
            }
        }
    });
    Ok(Renderer { id, child, out, incoming, sizes, in_flight, typed: None, last_input: None })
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
            return Err("A header value has a line break".into());
        }
    }
    Ok(())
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
    let web_address = |url: &str| url.is_empty() || Url::parse(url).is_ok();
    Ok(Some(match event {
        OutEvent::Title { title } => OutEvent::Title { title: clean(&title, 256) },
        OutEvent::Url { url, can_back, can_forward } if web_address(&url) => OutEvent::Url { url, can_back, can_forward },
        OutEvent::Loading { loading, url } if web_address(&url) => OutEvent::Loading { loading, url },
        OutEvent::Url { .. } | OutEvent::Loading { .. } => return Err("an address that is not a URL".into()),
        OutEvent::Cursor { cursor } => {
            let ok = cursor.len() <= 32 && cursor.bytes().all(|b| b.is_ascii_lowercase() || b == b'-');
            OutEvent::Cursor { cursor: if ok { cursor } else { "default".into() } }
        }
        // Escaped and cut once, where they are printed (`session::for_terminal`).
        OutEvent::Console { level, text } => OutEvent::Console { level: ipc::clip(&level, 16).into(), text },
        OutEvent::Dialog { kind, text } => OutEvent::Dialog { kind: ipc::clip(&kind, 16).into(), text },
        OutEvent::Error { text } => OutEvent::Error { text },
        // The window does not act on these yet.
        OutEvent::Clipboard { .. } | OutEvent::Download { .. } => return Ok(None),
        OutEvent::Storage | OutEvent::Cookies => return Ok(None),
        OutEvent::Ime { enabled, x, y, w, h } => OutEvent::Ime { enabled, x: page(x, css.0), y: page(y, css.1), w: page(w, css.0), h: page(h, css.1) },
        OutEvent::Select { id, x, y, w, h, multiple, mut options } => {
            for o in &mut options {
                o.label = clean(&o.label, 512);
                o.group = o.group.as_deref().map(|g| clean(g, 512));
            }
            OutEvent::Select { id, x: page(x, css.0), y: page(y, css.1), w: page(w, css.0), h: page(h, css.1), multiple, options }
        }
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
    /// Renderers that ended since a page last settled or the person opened an address.
    ended: u32,
}

async fn drive(opts: Options, mut rx: UnboundedReceiver<Cmd>, ui: Option<Ui>) {
    let size = (opts.width, opts.height, opts.dpr);
    let mut b = Broker { opts, ui, client: Rc::new(Client::direct(Policy::public(), None)), panics: Panics::default(), next_id: 1, size, last_url: String::new(), shot_failed: false, ended: 0 };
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
                return Poll::Ready(Err(m.unwrap_or(Incoming::Closed)));
            }
            rx.poll_recv(cx).map(Ok)
        })
        .await;
        let ended = match next {
            Ok(Some(cmd)) => {
                // The person opened an address: renderers may be started for it again.
                if let Cmd::Navigate(_) = cmd {
                    b.ended = 0;
                }
                b.forward(&mut r, cmd);
                current = Some(r);
                continue;
            }
            Ok(None) => {
                r.kill();
                return;
            }
            Err(Incoming::Msg(msg)) => match b.handle(&mut r, msg) {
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
                Err(why) => format!("it sent {why}{}", r.kill()),
            },
            Err(Incoming::Bad(why)) => format!("it sent a bad message ({why}){}", r.kill()),
            Err(Incoming::Closed) => format!("it closed its channel{}", r.reap().await),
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

/// Renderers that may end in a row, with no page settling in between, before the broker stops
/// starting new ones until the person opens an address.
const MAX_ENDED: u32 = 3;

impl Broker {
    /// Start a renderer, wait for its report and, unless the sandbox failed, give it its size and
    /// first page. None when no renderer could be started or the sandbox failed.
    async fn start(&mut self, url: Option<&str>, probe: Option<String>) -> Option<Renderer> {
        let id = self.next_id;
        self.next_id += 1;
        let mut r = match launch(id, self.opts.sandbox) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("error could not start a renderer ({e})");
                return None;
            }
        };
        let report = match tokio::time::timeout(HELLO_TIMEOUT, r.incoming.recv()).await {
            Ok(Some(Incoming::Msg(ToBroker::Hello(report)))) => report,
            _ => {
                eprintln!("error renderer {id} did not start{}", r.kill());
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
        r.send(ToRenderer::Init(Init { first_page: url.is_some(), javascript: self.opts.javascript, width, height, dpr, timeout_ms: self.opts.timeout_ms, headless }));
        #[cfg(debug_assertions)]
        if let Some(action) = probe {
            r.send(ToRenderer::Probe(action));
        }
        #[cfg(not(debug_assertions))]
        let _ = probe;
        if let Some(url) = url {
            self.forward(&mut r, Cmd::Navigate(url.to_string()));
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
        self.start(next.as_deref(), None).await
    }

    fn forward(&mut self, r: &mut Renderer, cmd: Cmd) {
        self.panics.commands(std::slice::from_ref(&cmd));
        match &cmd {
            Cmd::Navigate(text) => {
                r.typed = evolve_browser::engine::typed_url(text);
                r.last_input = Some(Instant::now());
                self.last_url = r.typed.as_ref().map(Url::to_string).unwrap_or_default();
            }
            Cmd::Resize { width, height, dpr } => {
                self.size = (*width, *height, *dpr);
                r.expect_size(device_size(*width, *height, *dpr));
            }
            Cmd::Back | Cmd::Forward | Cmd::Reload | Cmd::Text(_) | Cmd::Key { kind: "down", .. } | Cmd::Pointer { kind: "down" | "up", .. } => r.last_input = Some(Instant::now()),
            _ => {}
        }
        r.send(ToRenderer::Cmd(cmd));
    }

    fn handle(&mut self, r: &mut Renderer, msg: ToBroker) -> Result<Flow, String> {
        let headless = self.opts.headless.as_ref();
        match msg {
            ToBroker::Hello(_) => return Err("a second report".into()),
            ToBroker::Fetch { id, mut req } => {
                if r.in_flight.get() >= MAX_IN_FLIGHT {
                    return Err(format!("more than {MAX_IN_FLIGHT} requests at once"));
                }
                r.in_flight.set(r.in_flight.get() + 1);
                if let Err(why) = check_request(&req) {
                    let _ = r.out.send(Outgoing::Reply(ToRenderer::FetchDone { id, result: Err(why) }.encode()));
                    return Ok(Flow::Go);
                }
                req.typed = r.is_typed(&req);
                if req.typed {
                    r.typed = None;
                }
                req.user_activated &= r.recent_input();
                let (client, out) = (self.client.clone(), r.out.clone());
                tokio::task::spawn_local(async move {
                    // A request that panics still gets an answer, as natively.
                    let task = tokio::task::spawn_local(async move { client.fetch(req).await });
                    let result = task.await.unwrap_or_else(|_| Err("The request failed".into()));
                    let _ = out.send(Outgoing::Reply(ToRenderer::FetchDone { id, result }.encode()));
                });
            }
            ToBroker::FirstUrl(mut req) => {
                let url = if check_request(&req).is_ok() {
                    req.typed = r.is_typed(&req);
                    self.client.first_url(&req)
                } else {
                    req.url
                };
                r.send(ToRenderer::FirstUrlIs(url.to_string()));
            }
            ToBroker::GetCookies(url) => r.send(ToRenderer::CookiesAre(if on_the_web(&url) { self.client.script_cookies(&url) } else { String::new() })),
            ToBroker::SetCookie { url, value } => {
                if on_the_web(&url) {
                    self.client.set_script_cookie(&url, &value);
                }
            }
            ToBroker::Frame { width, height, paint_ms, rgba } => {
                if !r.accept_frame((width, height)) {
                    return Err(format!("a {width}x{height} frame, not the size asked for"));
                }
                eprintln!("frame {width}x{height} paint {paint_ms:.1} ms");
                if let Some(ui) = &self.ui {
                    session::copy_frame(width, height, &rgba, &ui.frame);
                    let _ = ui.proxy.send_event(UiEvent::Frame);
                }
            }
            ToBroker::Event(event) => {
                let Some(event) = sanitize(event, (self.size.0, self.size.1))? else { return Ok(Flow::Go) };
                match &event {
                    OutEvent::Url { url, .. } => self.last_url = url.clone(),
                    OutEvent::Loading { loading: false, url } => {
                        self.panics.loaded(url);
                        self.last_url = url.clone();
                    }
                    _ => {}
                }
                match &self.ui {
                    Some(ui) => {
                        let _ = ui.proxy.send_event(UiEvent::Engine(event));
                    }
                    None => session::report(event, self.opts.verbose),
                }
            }
            ToBroker::Settled { secs, timed_out, paints, median_ms } => {
                self.ended = 0;
                let settled = session::Settled { secs, timed_out, paints, median_ms };
                eprintln!("{}", session::settled_line(&settled, self.client.log.borrow().len()));
                if let Some(ui) = &self.ui {
                    let _ = ui.proxy.send_event(UiEvent::Settled);
                }
            }
            ToBroker::Shot(shot) => {
                let Some(path) = headless.and_then(|h| h.screenshot.as_ref()) else { return Err("a screenshot nobody asked for".into()) };
                if let Some((w, h, _)) = &shot {
                    if !r.accept_frame((*w, *h)) {
                        return Err("a screenshot of the wrong size".into());
                    }
                }
                self.shot_failed = !session::save_screenshot(path, shot.as_ref().map(|(w, h, rgba)| (*w, *h, &rgba[..])));
            }
            ToBroker::Scroll(s) if headless.is_some_and(|h| h.scroll > 0) => session::print_scroll(&s),
            // print_text escapes it, as for the engine in this process.
            ToBroker::Snapshot { title, url, text } if headless.is_some_and(|h| h.dump_text) => session::print_text(&title, &url, &text),
            ToBroker::Scroll(_) | ToBroker::Snapshot { .. } => return Err("headless results nobody asked for".into()),
            ToBroker::Finished => match headless {
                Some(h) if !h.hold => return Ok(Flow::Exit(if self.shot_failed { 1 } else { 0 })),
                Some(_) => {}
                None => return Err("headless results nobody asked for".into()),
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
        let (tx, _rx) = unbounded_channel();
        let (_tx2, incoming) = unbounded_channel();
        let child = Command::new("true").spawn().unwrap();
        let mut r = Renderer { id: 1, child, out: tx, incoming, sizes: Rc::default(), in_flight: Rc::default(), typed: None, last_input: None };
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
    fn frames_must_have_a_size_asked_for_since_the_last_frame() {
        let (tx, _rx) = unbounded_channel();
        let (_tx2, incoming) = unbounded_channel();
        let child = Command::new("true").spawn().unwrap();
        let mut r = Renderer { id: 1, child, out: tx, incoming, sizes: Rc::default(), in_flight: Rc::default(), typed: None, last_input: None };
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
