//! One engine's loop: apply the window's commands, tick the engine, report frames and events,
//! notice when the page settles. On Linux it runs in a renderer process behind the broker
//! (`renderer.rs`, `broker.rs`); elsewhere on an engine thread in this process with the direct
//! network client and a single-threaded tokio runtime.

pub use crate::ipc::Cmd;
use crate::ipc::{HeadlessRun, ScrollStats};
use evolve_browser::clock;
use evolve_browser::engine::Engine;
use evolve_browser::host::{self, OutEvent};
use evolve_browser::native;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use winit::event_loop::EventLoopProxy;

/// How long the page must stay quiet (not loading, no requests in flight) to count as settled.
const QUIET_MS: f64 = 1500.0;

pub enum UiEvent {
    Frame,
    Engine(OutEvent),
    Settled,
    /// How far pages are kept from the computer, for the window title: None when fully
    /// sandboxed, else a short note such as "not sandboxed".
    Sandbox(Option<String>),
}

/// The latest page frame as 0RGB pixels, softbuffer's format.
#[derive(Default)]
pub struct Frame {
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<u32>,
}

/// What a headless run does once the page settles.
pub struct Headless {
    pub dump_text: bool,
    pub screenshot: Option<PathBuf>,
    pub scroll: u32,
    pub hold: bool,
}

impl Headless {
    pub fn run(&self) -> HeadlessRun {
        HeadlessRun { screenshot: self.screenshot.is_some(), scroll: self.scroll, dump_text: self.dump_text, hold: self.hold }
    }
}

pub struct Options {
    pub url: Option<String>,
    pub javascript: bool,
    pub width: u32,
    pub height: u32,
    pub dpr: f32,
    pub timeout_ms: f64,
    pub verbose: bool,
    pub headless: Option<Headless>,
    /// Linux: lock the renderer process down (false only with --no-sandbox, for development)
    pub sandbox: bool,
    /// Debug builds: an action the first renderer runs after lock-down (tests of the broker)
    pub probe: Option<String>,
    /// Debug builds: the `--test-fail=` each renderer is started with (tests of the fail-closed
    /// gates)
    pub fail: Option<String>,
}

/// The window's end of the engine thread.
pub struct Ui {
    pub proxy: EventLoopProxy<UiEvent>,
    pub frame: Arc<Mutex<Frame>>,
    pub backlog: Backlog,
}

impl Ui {
    /// Send a page event to the window, unless the window has `Backlog::MAX` waiting already:
    /// then it is dropped rather than queued.
    pub fn engine(&self, event: OutEvent) {
        let weight = Backlog::weight(&event);
        if self.backlog.take(weight) && self.proxy.send_event(UiEvent::Engine(event)).is_err() {
            self.backlog.done(weight);
        }
    }
}

/// Page events sent to the window and not handled yet, so a page (or a renderer that was taken
/// over) cannot queue them without limit.
#[derive(Clone, Default)]
pub struct Backlog(Arc<AtomicUsize>);

impl Backlog {
    /// At most 16 MB, each event counted as its text and 64 KB more: 256 events at most, or one
    /// with the longest address a renderer may send (8 MB) and 128 small ones.
    pub const MAX: usize = 16 << 20;

    pub fn weight(event: &OutEvent) -> usize {
        let text = match event {
            OutEvent::Title { title: a } | OutEvent::Url { url: a, .. } | OutEvent::Loading { url: a, .. } | OutEvent::Cursor { cursor: a } | OutEvent::Clipboard { text: a } | OutEvent::Error { text: a } => a.len(),
            OutEvent::Console { level: a, text: b } | OutEvent::Dialog { kind: a, text: b } | OutEvent::Download { url: a, name: b } => a.len() + b.len(),
            OutEvent::Network { route, state, detail } => route.len() + state.len() + detail.len(),
            OutEvent::Select { options, .. } => options.iter().map(|o| o.value.len() + o.label.len() + o.group.as_ref().map_or(0, String::len) + 16).sum(),
            OutEvent::Storage | OutEvent::Cookies | OutEvent::Ime { .. } => 0,
        };
        (64 << 10) + text
    }

    /// Count an event of this weight, or false when it does not fit. An empty backlog takes any
    /// event, so none is too large to ever be shown.
    pub fn take(&self, weight: usize) -> bool {
        self.0.fetch_update(Ordering::AcqRel, Ordering::Acquire, |n| (n == 0 || n + weight <= Self::MAX).then_some(n + weight)).is_ok()
    }

    /// The window handled an event of this weight.
    pub fn done(&self, weight: usize) {
        let _ = self.0.fetch_update(Ordering::AcqRel, Ordering::Acquire, |n| Some(n.saturating_sub(weight)));
    }
}

macro_rules! fonts {
    ($($name:literal),*) => { &[$(($name, include_bytes!(concat!("../../fonts/", $name)) as &[u8])),*] };
}

/// The bundled fonts, compiled into the program so they live in shared read-only memory.
static FONTS: &[(&str, &[u8])] = fonts!(
    "DejaVuSans.ttf", "DroidSansFallbackFull.ttf", "LiberationMono-Bold.ttf", "LiberationMono-Regular.ttf",
    "LiberationSans-Bold.ttf", "LiberationSans-BoldItalic.ttf", "LiberationSans-Italic.ttf", "LiberationSans-Regular.ttf",
    "LiberationSerif-Bold.ttf", "LiberationSerif-BoldItalic.ttf", "LiberationSerif-Italic.ttf", "LiberationSerif-Regular.ttf"
);

/// A font context over the bundled fonts whose names start with one of `prefixes` (all if empty).
pub fn fonts(prefixes: &[&str]) -> parley::FontContext {
    let files: Vec<(String, Arc<&'static [u8]>)> = FONTS
        .iter()
        .filter(|(name, _)| prefixes.is_empty() || prefixes.iter().any(|p| name.starts_with(p)))
        .map(|(name, bytes)| (name.to_string(), Arc::new(*bytes)))
        .collect();
    evolve_browser::fonts::font_context(&files)
}

/// Start the engine thread in this process (no sandbox). Heavy pages recurse deeply in layout and
/// scripts, so it gets a large stack (reserved address space, only touched pages use memory).
#[cfg_attr(target_os = "linux", allow(dead_code))]
pub fn spawn(opts: Options, rx: tokio::sync::mpsc::UnboundedReceiver<Cmd>, ui: Option<Ui>) -> std::thread::JoinHandle<()> {
    std::thread::Builder::new().name("engine".into()).stack_size(ENGINE_STACK).spawn(move || in_process::run(opts, rx, ui)).expect("engine thread")
}

pub const ENGINE_STACK: usize = 256 << 20;

/// The same page the engine is given, the same way, wherever it runs.
pub fn start_engine(engine: &mut Engine, javascript: bool, width: u32, height: u32, dpr: f32) {
    engine.javascript = javascript;
    engine.resize(width, height, dpr);
}

/// One engine's loop state, shared by the in-process engine thread and the renderer process.
pub struct Driver {
    timeout_ms: f64,
    start: f64,
    loading: bool,
    quiet_since: Option<f64>,
    settled: bool,
    paints: Vec<f64>,
    cmds: Vec<Cmd>,
    panics: Panics,
}

/// What one turn of the loop produced.
pub struct Step {
    pub events: Vec<OutEvent>,
    /// The engine painted a new frame (`engine.last_frame()`).
    pub frame: bool,
    /// The engine stopped and even the fixed page could not be shown: show nothing rather than
    /// the old page's frame.
    pub blank: bool,
    /// Set once, on the turn the page first counts as settled.
    pub settled: Option<Settled>,
    /// How long to wait for a command before the next turn, in milliseconds.
    pub wait_ms: f64,
}

pub struct Settled {
    pub secs: f64,
    pub timed_out: bool,
    pub paints: u32,
    pub median_ms: f64,
}

impl Driver {
    /// `loading`: a first address was given, so the page is not quiet until it loads.
    pub fn new(timeout_ms: f64, loading: bool) -> Self {
        Driver { timeout_ms, start: clock::now(), loading, quiet_since: None, settled: false, paints: vec![], cmds: vec![], panics: Panics::default() }
    }

    pub fn push(&mut self, cmd: Cmd) {
        self.cmds.push(cmd);
    }

    pub fn step(&mut self, engine: &mut Engine) -> Step {
        let now = clock::now();
        let batch = coalesce(std::mem::take(&mut self.cmds));
        self.panics.commands(&batch);
        // A panic inside the engine (a Boa or Blitz bug on some page) must not take the window
        // with it: drop that page and say so. A stack overflow still ends the engine's process.
        let (next, blank) = match catch_unwind(AssertUnwindSafe(|| {
            for cmd in batch {
                apply(engine, cmd);
            }
            engine.tick(now)
        })) {
            Ok(next) => (next, false),
            Err(_) => (0.0, !recover(engine, self.panics.stopped())),
        };
        let events = host::OUT.with(|o| o.borrow_mut().drain(..).collect::<Vec<_>>());
        for event in &events {
            if let OutEvent::Loading { loading, url } = event {
                self.loading = *loading;
                if !loading {
                    self.panics.loaded(url);
                }
            }
        }
        let frame = engine.take_frame().is_some();
        if frame {
            self.paints.push(engine.last_paint_ms);
        }
        let quiet = !self.loading && !native::busy();
        if !quiet {
            self.quiet_since = None;
        } else if self.quiet_since.is_none() {
            self.quiet_since = Some(now);
        }
        let timed_out = now - self.start >= self.timeout_ms;
        let mut settled = None;
        if !self.settled && (self.quiet_since.is_some_and(|q| now - q >= QUIET_MS) || timed_out) {
            self.settled = true;
            settled = Some(Settled { secs: (now - self.start) / 1000.0, timed_out, paints: self.paints.len() as u32, median_ms: median(&mut self.paints.clone()) });
        }
        let mut wait = if next < 0.0 { 60_000.0 } else { next };
        if !self.settled {
            wait = wait.min(self.quiet_since.map(|q| QUIET_MS - (now - q)).unwrap_or(250.0));
        }
        // Like other browsers, timers that are always due still leave the thread a breather.
        Step { events, frame, blank, settled, wait_ms: wait.max(1.0) }
    }
}

pub fn frame_line(engine: &Engine) -> String {
    let (w, h) = engine.frame_size();
    format!("frame {w}x{h} paint {:.1} ms", engine.last_paint_ms)
}

pub fn settled_line(s: &Settled, requests: usize) -> String {
    format!("settled {:.1} s{} requests {requests} paints {} median paint {:.1} ms", s.secs, if s.timed_out { " (timeout)" } else { "" }, s.paints, s.median_ms)
}

/// Counts the engine's panics. Only the person earns another "Try again": a page that loads after
/// they clicked, typed or used the strip starts the count again, so a page that comes back and
/// stops the engine on its own gets the fixed page. The broker counts renderers that ended the
/// same way.
#[derive(Default)]
pub struct Panics {
    count: u32,
    acted: bool,
}

impl Panics {
    pub fn commands(&mut self, batch: &[Cmd]) {
        for cmd in batch {
            match cmd {
                Cmd::Navigate(_) => (self.count, self.acted) = (0, true),
                Cmd::Back | Cmd::Forward | Cmd::Reload | Cmd::Key { kind: "down", repeat: false, .. } | Cmd::Text(_) | Cmd::Pointer { kind: "down", .. } => self.acted = true,
                _ => {}
            }
        }
    }

    pub fn loaded(&mut self, url: &str) {
        if self.acted && !url.is_empty() && !url.starts_with("data:") {
            self.count = 0;
        }
    }

    pub fn stopped(&mut self) -> u32 {
        self.acted = false;
        self.count += 1;
        self.count
    }
}

/// After a panic: drop the page and everything it queued, which would otherwise run with no page
/// behind it, then show the stopped page. False when there is nothing left to show.
fn recover(engine: &mut Engine, panics: u32) -> bool {
    let url = engine.page.as_ref().map(|p| p.state.url.to_string()).unwrap_or_default();
    eprintln!("error the engine stopped on {url}");
    let page = engine.discard_page();
    // Dropping a page that stopped mid-script can fail too; then it is leaked.
    let _ = catch_unwind(AssertUnwindSafe(move || drop(page)));
    match after_panic(&url, panics) {
        Some(next) => {
            engine.navigate_typed(&next);
            true
        }
        None => false,
    }
}

/// Where to go after a panic: the first one offers to try the page again. A panic on a page this
/// shell made, or another one before a page loads, gets a fixed page with nothing taken from the
/// page. If that page itself stops the engine there is nowhere left to go.
pub fn after_panic(url: &str, panics: u32) -> Option<String> {
    if panics == 1 && !url.starts_with("data:") {
        Some(stopped_page(Some(url)))
    } else if !url.contains(STOPPED_AGAIN) {
        Some(stopped_page(None))
    } else {
        None
    }
}

const STOPPED_AGAIN: &str = "The%20engine%20stopped%20again";

fn stopped_page(retry: Option<&str>) -> String {
    let body = match retry {
        Some(url) => format!("<h1 style=\"font-size:22px\">This page stopped the engine</h1><p><a href=\"{}\">Try again</a></p>", url.replace('&', "&amp;").replace('"', "&quot;").replace('<', "&lt;")),
        None => "<h1 style=\"font-size:22px\">The engine stopped again</h1><p>Type another address</p>".into(),
    };
    let html = format!("<!doctype html><title>Stopped</title><body style=\"font:16px system-ui,sans-serif;margin:12vh auto;max-width:640px;padding:0 24px\">{body}");
    let mut out = String::from("data:text/html,");
    out.extend(html.bytes().map(|b| if b.is_ascii_alphanumeric() || b"<>/=!.,:;-".contains(&b) { (b as char).to_string() } else { format!("%{b:02X}") }));
    out
}

/// Drop pointer moves that a later move replaces, and add up consecutive wheel turns.
fn coalesce(cmds: Vec<Cmd>) -> Vec<Cmd> {
    let mut out: Vec<Cmd> = Vec::with_capacity(cmds.len());
    for cmd in cmds {
        if matches!((out.last(), &cmd), (Some(Cmd::Pointer { kind: "move", .. }), Cmd::Pointer { kind: "move", .. })) {
            out.pop();
        }
        if let (Some(Cmd::Wheel { dx, dy, mode, .. }), Cmd::Wheel { dx: ndx, dy: ndy, mode: nmode, .. }) = (out.last_mut(), &cmd) {
            if *mode == *nmode {
                *dx += *ndx;
                *dy += *ndy;
                continue;
            }
        }
        out.push(cmd);
    }
    out
}

fn apply(engine: &mut Engine, cmd: Cmd) {
    match cmd {
        Cmd::Navigate(url) => engine.navigate_typed(&url),
        Cmd::Back => engine.back(),
        Cmd::Forward => engine.forward(),
        Cmd::Reload => engine.reload(),
        Cmd::Resize { width, height, dpr } => engine.resize(width, height, dpr),
        Cmd::Pointer { kind, x, y, button, buttons, mods } => engine.pointer(kind, x, y, button, buttons, mods),
        Cmd::Wheel { x, y, dx, dy, mode, mods } => engine.wheel(x, y, dx, dy, mode, mods),
        Cmd::Key { kind, key, code, mods, repeat } => engine.key(kind, &key, &code, mods, repeat),
        Cmd::Text(text) => engine.ime_commit(&text),
        Cmd::Preedit(text) => engine.ime_preedit(&text),
    }
}

/// Convert RGBA pixels (premultiplied, opaque: pages are painted on white) to 0RGB for the window.
pub fn copy_frame(w: u32, h: u32, rgba: &[u8], frame: &Mutex<Frame>) {
    let mut f = frame.lock().unwrap();
    f.width = w;
    f.height = h;
    f.pixels.resize((w * h) as usize, 0);
    for (dst, src) in f.pixels.iter_mut().zip(rgba.chunks_exact(4)) {
        *dst = (src[0] as u32) << 16 | (src[1] as u32) << 8 | src[2] as u32;
    }
}

/// The event with the page text that gets printed escaped for the terminal (`host::printable`)
/// and cut to `host::TEXT_LIMIT` bytes (the engine leaves clipboard text whole). Other events,
/// and the window's uses of them, are left as they are.
pub fn for_terminal(event: OutEvent) -> OutEvent {
    let p = |s: String| host::printable(&host::clip(s), false).into_owned();
    match event {
        OutEvent::Error { text } => OutEvent::Error { text: p(text) },
        OutEvent::Dialog { kind, text } => OutEvent::Dialog { kind: p(kind), text: p(text) },
        OutEvent::Console { level, text } => OutEvent::Console { level: p(level), text: p(text) },
        other => other,
    }
}

/// Print an event for a headless run: page text escaped once, here (`for_terminal`).
pub fn report(event: OutEvent, verbose: bool) {
    match for_terminal(event) {
        OutEvent::Error { text } => eprintln!("error {text}"),
        OutEvent::Dialog { kind, text } => eprintln!("dialog {kind} {text}"),
        OutEvent::Console { level, text } if verbose || level == "error" => eprintln!("console {level} {text}"),
        OutEvent::Url { url, .. } if verbose => eprintln!("url {}", host::printable(&url, false)),
        _ => {}
    }
}

/// Headless, once the page settles: the screenshot (`shot` gets the engine after a fresh paint),
/// scroll timing and the agent text snapshot (title, address, text).
pub fn finish(engine: &mut Engine, run: &HeadlessRun, shot: impl FnOnce(&Engine)) -> (Option<ScrollStats>, Option<(String, String, String)>) {
    if run.screenshot {
        host::request_redraw();
        engine.tick(clock::now());
        let _ = engine.take_frame();
        shot(engine);
    }
    let mut scroll = None;
    if run.scroll > 0 {
        let (cx, cy) = (engine.css_width as f32 / 2.0, engine.css_height as f32 / 2.0);
        let mut times = vec![];
        for _ in 0..run.scroll {
            engine.wheel(cx, cy, 0.0, 120.0, 0, 0);
            engine.tick(clock::now());
            if engine.take_frame().is_some() {
                times.push(engine.last_paint_ms);
            }
        }
        let n = times.len();
        let max_ms = times.iter().cloned().fold(0.0, f64::max);
        times.sort_by(|a, b| a.total_cmp(b));
        let p95_ms = times.get((n * 95 / 100).min(n.saturating_sub(1))).copied().unwrap_or(0.0);
        let y = engine.snapshot(200)["scrollY"].as_f64().unwrap_or(0.0);
        scroll = Some(ScrollStats { frames: n as u32, median_ms: median(&mut times), p95_ms, max_ms, y });
    }
    let text = run.dump_text.then(|| {
        let snap = engine.snapshot(50_000);
        let field = |k: &str| snap[k].as_str().unwrap_or("").to_string();
        (field("title"), field("url"), field("text"))
    });
    (scroll, text)
}

/// Save the screenshot and say so. False when it could not be written or there was no frame
/// (the engine stopped and the fixed page could not be shown).
pub fn save_screenshot(path: &std::path::Path, frame: Option<(u32, u32, &[u8])>) -> bool {
    match frame.map(|(w, h, rgba)| write_png(path, w, h, rgba)) {
        Some(Ok(())) => {
            eprintln!("screenshot {}", path.display());
            true
        }
        Some(Err(e)) => {
            eprintln!("error screenshot {e}");
            false
        }
        None => {
            eprintln!("error screenshot no frame, nothing was painted");
            false
        }
    }
}

pub fn print_scroll(s: &ScrollStats) {
    eprintln!("scroll frames {} median {:.1} ms p95 {:.1} ms max {:.1} ms, now at y={:.0}", s.frames, s.median_ms, s.p95_ms, s.max_ms, s.y);
}

/// The text dump of a headless run, escaped once, here: the title and address on one line each,
/// the page text keeping its line breaks. The title and text keep soft hyphens and zero-width
/// joiners (`host::printable_dump`).
pub fn print_text(title: &str, url: &str, text: &str) {
    println!("{}", host::printable_dump(title, false));
    println!("{}", host::printable(url, false));
    println!();
    println!("{}", host::printable_dump(text, true));
}

pub fn write_png(path: &std::path::Path, w: u32, h: u32, rgba: &[u8]) -> Result<(), String> {
    let file = std::fs::File::create(path).map_err(|e| e.to_string())?;
    let mut enc = png::Encoder::new(std::io::BufWriter::new(file), w, h);
    enc.set_color(png::ColorType::Rgba);
    enc.set_depth(png::BitDepth::Eight);
    enc.write_header().and_then(|mut wr| wr.write_image_data(rgba)).map_err(|e| e.to_string())
}

fn median(v: &mut [f64]) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(|a, b| a.total_cmp(b));
    v[v.len() / 2]
}

/// The engine on a thread of this process, with the direct network client: macOS and other
/// systems where the renderer sandbox does not exist yet. Linux builds it too, for its tests.
#[cfg_attr(target_os = "linux", allow(dead_code))]
mod in_process {
    use super::*;
    use evolve_browser::net::client::Client;
    use evolve_browser::net::direct::Policy;
    use std::future::{poll_fn, Future};
    use std::pin::pin;
    use std::rc::Rc;
    use std::task::Poll;
    use tokio::sync::mpsc::UnboundedReceiver;

    pub fn run(opts: Options, rx: UnboundedReceiver<Cmd>, ui: Option<Ui>) {
        let runtime = tokio::runtime::Builder::new_current_thread().enable_all().build().expect("tokio runtime");
        let local = tokio::task::LocalSet::new();
        local.block_on(&runtime, drive(opts, rx, ui));
    }

    async fn drive(opts: Options, mut rx: UnboundedReceiver<Cmd>, ui: Option<Ui>) {
        let client = Rc::new(Client::direct(Policy::public(), None));
        let notify = Rc::new(tokio::sync::Notify::new());
        let n = notify.clone();
        native::install(client.clone(), move || n.notify_one());
        let mut engine = Engine::new(fonts(&[]), None);
        start_engine(&mut engine, opts.javascript, opts.width, opts.height, opts.dpr);
        if let Some(url) = &opts.url {
            engine.navigate_typed(url);
        }
        let mut driver = Driver::new(opts.timeout_ms, opts.url.is_some());
        loop {
            while let Ok(cmd) = rx.try_recv() {
                driver.push(cmd);
            }
            let step = driver.step(&mut engine);
            if let (true, Some(ui)) = (step.blank, &ui) {
                ui.frame.lock().unwrap().pixels.fill(0xffffff);
                let _ = ui.proxy.send_event(UiEvent::Frame);
            }
            for event in step.events {
                match &ui {
                    Some(ui) => ui.engine(event),
                    None => report(event, opts.verbose),
                }
            }
            client.cookies_changed.set(false);
            if step.frame {
                eprintln!("{}", frame_line(&engine));
                if let (Some(ui), Some(rgba)) = (&ui, engine.last_frame()) {
                    let (w, h) = engine.frame_size();
                    copy_frame(w, h, rgba, &ui.frame);
                    let _ = ui.proxy.send_event(UiEvent::Frame);
                }
            }
            if let Some(settled) = step.settled {
                eprintln!("{}", settled_line(&settled, client.log.borrow().len()));
                if let Some(ui) = &ui {
                    let _ = ui.proxy.send_event(UiEvent::Settled);
                }
                if let Some(headless) = &opts.headless {
                    let mut saved = true;
                    let (scroll, text) = finish(&mut engine, &headless.run(), |engine| {
                        if let Some(path) = &headless.screenshot {
                            let (w, h) = engine.frame_size();
                            saved = save_screenshot(path, engine.last_frame().map(|rgba| (w, h, rgba)));
                        }
                    });
                    if let Some(s) = &scroll {
                        print_scroll(s);
                    }
                    if let Some((title, url, text)) = &text {
                        print_text(title, url, text);
                    }
                    if !headless.hold {
                        if !saved {
                            std::process::exit(1);
                        }
                        return;
                    }
                }
            }
            match wait_for(&mut rx, &notify, step.wait_ms).await {
                Ok(Some(cmd)) => driver.push(cmd),
                Ok(None) => {}
                Err(()) => return,
            }
        }
    }

    /// Sleep until a command arrives (returned), the engine wakes or `ms` pass. Err when the
    /// window has gone.
    async fn wait_for(rx: &mut UnboundedReceiver<Cmd>, notify: &tokio::sync::Notify, ms: f64) -> Result<Option<Cmd>, ()> {
        let mut woken = pin!(notify.notified());
        let mut timer = pin!(tokio::time::sleep(std::time::Duration::from_micros((ms * 1000.0) as u64)));
        poll_fn(|cx| {
            match rx.poll_recv(cx) {
                Poll::Ready(Some(cmd)) => return Poll::Ready(Ok(Some(cmd))),
                Poll::Ready(None) => return Poll::Ready(Err(())),
                Poll::Pending => {}
            }
            if woken.as_mut().poll(cx).is_ready() || timer.as_mut().poll(cx).is_ready() {
                return Poll::Ready(Ok(None));
            }
            Poll::Pending
        })
        .await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use evolve_browser::net::client::Client;
    use evolve_browser::net::direct::Policy;
    use std::rc::Rc;

    /// Off Linux the engine runs in this process, unsandboxed; Linux builds keep that path
    /// compiled, and this runs it headless on a page.
    #[test]
    fn the_in_process_engine_used_off_linux_still_paints_pages() {
        let shot = std::env::temp_dir().join(format!("evolve-in-process-{}.png", std::process::id()));
        let headless = Headless { dump_text: false, screenshot: Some(shot.clone()), scroll: 0, hold: false };
        let url = "data:text/html,<body style=background:%23123456>x".to_string();
        let opts = Options { url: Some(url), javascript: true, width: 64, height: 48, dpr: 1.0, timeout_ms: 10_000.0, verbose: false, headless: Some(headless), sandbox: false, probe: None, fail: None };
        let (_tx, rx) = tokio::sync::mpsc::unbounded_channel();
        spawn(opts, rx, None).join().unwrap();
        let png = std::fs::read(&shot).unwrap();
        let _ = std::fs::remove_file(&shot);
        assert_eq!(&png[1..4], b"PNG");
        let size = |at: usize| u32::from_be_bytes(png[at..at + 4].try_into().unwrap());
        assert_eq!((size(16), size(20)), (64, 48));
    }

    #[test]
    fn the_window_backlog_is_bounded() {
        let backlog = Backlog::default();
        let small = Backlog::weight(&OutEvent::Cookies);
        assert_eq!(small, 64 << 10);
        assert_eq!((0..1000).take_while(|_| backlog.take(small)).count(), 256);
        backlog.done(small);
        assert!(backlog.take(small) && !backlog.take(small));
        let url = OutEvent::Url { url: "x".repeat(8 << 20), can_back: false, can_forward: false };
        assert!(!backlog.take(Backlog::weight(&url)));
        for _ in 0..300 {
            backlog.done(small);
        }
        assert!(backlog.take(Backlog::weight(&url)), "done() never goes below zero");
        assert_eq!((0..1000).take_while(|_| backlog.take(small)).count(), 127);
        backlog.done(Backlog::MAX);
        assert!(backlog.take(Backlog::MAX * 2), "an empty backlog takes any event");
    }

    #[test]
    fn coalesces_pointer_moves_and_wheel_turns() {
        let mv = |x: f32| Cmd::Pointer { kind: "move", x, y: 0.0, button: 0, buttons: 0, mods: 0 };
        let wheel = |dy: f64| Cmd::Wheel { x: 1.0, y: 1.0, dx: 0.0, dy, mode: 1, mods: 0 };
        let down = Cmd::Pointer { kind: "down", x: 3.0, y: 0.0, button: 0, buttons: 1, mods: 0 };
        let out = coalesce(vec![mv(1.0), mv(2.0), down, mv(4.0), wheel(1.0), wheel(2.0), Cmd::Reload, wheel(1.0)]);
        let summary: Vec<String> = out
            .iter()
            .map(|c| match c {
                Cmd::Pointer { kind, x, .. } => format!("{kind}{x}"),
                Cmd::Wheel { dy, .. } => format!("wheel{dy}"),
                Cmd::Reload => "reload".into(),
                _ => "other".into(),
            })
            .collect();
        assert_eq!(summary, ["move2", "down3", "move4", "wheel3", "reload", "wheel1"]);
    }

    #[test]
    fn the_stopped_page_is_a_safe_data_url() {
        let url = stopped_page(Some("https://a.test/?q=\"><script>x</script>#frag"));
        assert!(url.starts_with("data:text/html,"));
        assert!(!url.contains('#') && !url.contains(' ') && !url.contains("<script>"));
        assert!(url.contains("This%20page%20stopped%20the%20engine"));
    }

    #[test]
    fn repeated_panics_get_a_fixed_page_and_never_grow_the_address() {
        let first = after_panic("https://a.test/?q=%41", 1).unwrap();
        assert!(first.contains("a.test"));
        // A panic on the stopped page itself, or a second one, does not wrap the address again.
        let fixed = after_panic(&first, 1).unwrap();
        assert!(!fixed.contains("a.test") && fixed.contains("again"));
        assert!(fixed.contains(STOPPED_AGAIN));
        assert_eq!(after_panic("https://b.test/", 2), Some(fixed.clone()));
        assert_eq!(after_panic("https://c.test/", 7), Some(fixed.clone()));
        // Only a panic on the fixed page itself leaves nowhere to go.
        assert_eq!(after_panic(&fixed, 2), None);
    }

    #[test]
    fn only_the_person_earns_another_try_again() {
        let page = "https://a.test/";
        let click = || [Cmd::Pointer { kind: "down", x: 1.0, y: 1.0, button: 0, buttons: 1, mods: 0 }];
        let mut panics = Panics::default();
        assert_eq!(panics.stopped(), 1);
        // The person clicks Try again and the page loads: the count starts again.
        panics.commands(&click());
        panics.loaded(page);
        assert_eq!(panics.stopped(), 1);
        // The page comes back on its own (no input) and stops the engine again: the fixed page,
        // and then nowhere left to go, however often it loads.
        panics.commands(&[Cmd::Pointer { kind: "move", x: 2.0, y: 2.0, button: 0, buttons: 0, mods: 0 }]);
        panics.loaded(page);
        let n = panics.stopped();
        let fixed = after_panic(page, n).unwrap();
        assert!(fixed.contains(STOPPED_AGAIN));
        panics.loaded(page);
        panics.loaded(&fixed);
        assert_eq!(after_panic(&fixed, panics.stopped()), None);
        // Typing an address starts afresh.
        panics.commands(&[Cmd::Navigate("b.test".into())]);
        assert_eq!(panics.stopped(), 1);
    }

    /// Run `engine` until its navigation is done, nothing is queued and `ready` holds.
    async fn settle(engine: &mut Engine, notify: &tokio::sync::Notify, ready: impl Fn(&Engine) -> bool) {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
        let mut loading = true;
        loop {
            let next = engine.tick(clock::now());
            for event in host::OUT.with(|o| o.borrow_mut().drain(..).collect::<Vec<_>>()) {
                if let OutEvent::Loading { loading: l, .. } = event {
                    loading = l;
                }
            }
            if !loading && !native::busy() && ready(engine) {
                return;
            }
            assert!(std::time::Instant::now() < deadline, "the engine did not settle");
            let wait = if next < 0.0 { 50.0 } else { next.min(50.0) };
            let _ = tokio::time::timeout(std::time::Duration::from_micros((wait * 1000.0) as u64), notify.notified()).await;
        }
    }

    #[test]
    fn retrying_a_refused_page_address_from_the_strip_sends_no_plain_http() {
        // A page sends the tab to plain http: upgraded to https and failing (as when port 443 is
        // blocked), or refused for naming a port. The person then focuses the strip and presses
        // Enter on what it shows.
        for (target, shown) in [("http://bank.test/", "https://bank.test/"), ("http://bank.test:81/", "http://bank.test:81/")] {
            let runtime = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
            tokio::task::LocalSet::new().block_on(&runtime, async {
                let client = Rc::new(Client::direct(Policy::public(), None));
                let notify = Rc::new(tokio::sync::Notify::new());
                let n = notify.clone();
                native::install(client.clone(), move || n.notify_one());
                let mut engine = Engine::new(fonts(&[]), None);
                engine.resize(800, 600, 1.0);
                let url = |e: &Engine| e.page.as_ref().map(|p| p.state.url.to_string()).unwrap_or_default();
                engine.navigate_typed(&format!("data:text/html,<script>location = '{target}'</script>"));
                settle(&mut engine, &notify, |e| url(e) == shown).await;
                let mut strip = crate::chrome::Chrome::new(fonts(&["LiberationSans-Regular"]), true);
                strip.set_url(&url(&engine));
                strip.focus();
                match strip.key("Enter", false, false, false) {
                    crate::chrome::Action::Reload => engine.reload(),
                    crate::chrome::Action::Go(text) => engine.navigate_typed(&text),
                    crate::chrome::Action::None => {}
                }
                settle(&mut engine, &notify, |e| url(e) == shown).await;
                let log = client.log.borrow();
                let asked: Vec<_> = log.iter().filter(|e| e.url.starts_with("http") && e.url.contains("bank.test")).collect();
                assert_eq!(asked.len(), 2, "{log:?}");
                assert!(asked.iter().all(|e| e.url.starts_with("https://") || e.error.as_deref() == Some("bank.test is not encrypted")), "{log:?}");
                assert!(client.insecure_origins.borrow().is_empty());
            });
        }
    }

    #[test]
    fn nothing_a_page_queued_runs_after_it_stops_the_engine() {
        // The person typed an http address earlier, so that origin may use plain http. Then a
        // page queues a form post to it and stops the engine before the post runs. With no page
        // behind it the post would count as the person's own and go out as plain http.
        let runtime = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
        tokio::task::LocalSet::new().block_on(&runtime, async {
            let client = Rc::new(Client::direct(Policy::public(), None));
            let notify = Rc::new(tokio::sync::Notify::new());
            let n = notify.clone();
            native::install(client.clone(), move || n.notify_one());
            let mut engine = Engine::new(fonts(&[]), None);
            engine.resize(800, 600, 1.0);
            engine.navigate_typed("http://localhost:8080/");
            settle(&mut engine, &notify, |e| e.page.is_some()).await;
            assert!(client.insecure_origins.borrow().contains("http://localhost:8080"));
            let script = "const f = document.getElementById('f'); f.action = 'http://localhost:8080/x'; f.method = 'post'; f.submit()";
            engine.navigate_typed(&format!("data:text/html,<form id=f></form><script>{script}</script>"));
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
            while !host::NAVS.with(|n| !n.borrow().is_empty()) {
                assert!(std::time::Instant::now() < deadline, "the form was not submitted");
                engine.tick(clock::now());
                let _ = tokio::time::timeout(std::time::Duration::from_millis(20), notify.notified()).await;
            }
            assert!(engine.last_frame().is_some());
            // What the drive loop does when the engine panics at this point.
            assert!(recover(&mut engine, 1));
            assert!(engine.last_frame().is_none(), "the stopped page's frame must not be the old one");
            settle(&mut engine, &notify, |_| true).await;
            let log = client.log.borrow();
            assert!(!log.iter().any(|e| e.url.starts_with("http") && e.url.ends_with(":8080/x")), "{log:?}");
            assert!(engine.page.as_ref().is_some_and(|p| p.state.url.as_str().contains(STOPPED_AGAIN)));
        });
    }
}
