//! The engine thread: one engine, the direct network client and a single-threaded tokio runtime.
//! The window (or the headless driver) sends `Cmd`s; the thread answers with frames and events.

use evolve_browser::clock;
use evolve_browser::engine::Engine;
use evolve_browser::host::{self, OutEvent};
use evolve_browser::native;
use evolve_browser::net::client::Client;
use evolve_browser::net::direct::Policy;
use std::future::{poll_fn, Future};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::PathBuf;
use std::pin::pin;
use std::rc::Rc;
use std::sync::{Arc, Mutex};
use std::task::Poll;
use tokio::sync::mpsc::UnboundedReceiver;
use winit::event_loop::EventLoopProxy;

/// How long the page must stay quiet (not loading, no requests in flight) to count as settled.
const QUIET_MS: f64 = 1500.0;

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

pub enum UiEvent {
    Frame,
    Engine(OutEvent),
    Settled,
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

pub struct Options {
    pub url: Option<String>,
    pub javascript: bool,
    pub width: u32,
    pub height: u32,
    pub dpr: f32,
    pub timeout_ms: f64,
    pub verbose: bool,
    pub headless: Option<Headless>,
}

/// The window's end of the engine thread.
pub struct Ui {
    pub proxy: EventLoopProxy<UiEvent>,
    pub frame: Arc<Mutex<Frame>>,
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

/// Start the engine thread. Heavy pages recurse deeply in layout and scripts, so it gets a large
/// stack (reserved address space, only touched pages use memory).
pub fn spawn(opts: Options, rx: UnboundedReceiver<Cmd>, ui: Option<Ui>) -> std::thread::JoinHandle<()> {
    std::thread::Builder::new().name("engine".into()).stack_size(256 << 20).spawn(move || run(opts, rx, ui)).expect("engine thread")
}

fn run(opts: Options, rx: UnboundedReceiver<Cmd>, ui: Option<Ui>) {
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
    engine.javascript = opts.javascript;
    engine.resize(opts.width, opts.height, opts.dpr);
    if let Some(url) = &opts.url {
        engine.navigate_typed(url);
    }
    let start = clock::now();
    let mut loading = opts.url.is_some();
    let mut quiet_since: Option<f64> = None;
    let mut settled = false;
    let mut paints: Vec<f64> = vec![];
    let mut cmds: Vec<Cmd> = vec![];
    let mut panics = Panics::default();
    loop {
        while let Ok(cmd) = rx.try_recv() {
            cmds.push(cmd);
        }
        let now = clock::now();
        let batch = coalesce(std::mem::take(&mut cmds));
        panics.commands(&batch);
        // A panic inside the engine (a Boa or Blitz bug on some page) must not take the window
        // with it: drop that page and say so. A stack overflow still ends the program.
        let next = match catch_unwind(AssertUnwindSafe(|| {
            for cmd in batch {
                apply(&mut engine, cmd);
            }
            engine.tick(now)
        })) {
            Ok(next) => next,
            Err(_) => {
                // Even the fixed page stopped: show nothing rather than the old page's frame.
                if !recover(&mut engine, panics.stopped()) {
                    if let Some(ui) = &ui {
                        let mut f = ui.frame.lock().unwrap();
                        f.pixels.fill(0xffffff);
                        drop(f);
                        let _ = ui.proxy.send_event(UiEvent::Frame);
                    }
                }
                0.0
            }
        };
        for event in host::OUT.with(|o| o.borrow_mut().drain(..).collect::<Vec<_>>()) {
            if let OutEvent::Loading { loading: l, url } = &event {
                loading = *l;
                if !l {
                    panics.loaded(url);
                }
            }
            match &ui {
                Some(ui) => {
                    let _ = ui.proxy.send_event(UiEvent::Engine(event));
                }
                None => report(event, opts.verbose),
            }
        }
        client.cookies_changed.set(false);
        if engine.take_frame().is_some() {
            paints.push(engine.last_paint_ms);
            let (w, h) = engine.frame_size();
            eprintln!("frame {w}x{h} paint {:.1} ms", engine.last_paint_ms);
            if let Some(ui) = &ui {
                copy_frame(&engine, &ui.frame);
                let _ = ui.proxy.send_event(UiEvent::Frame);
            }
        }
        let quiet = !loading && !native::busy();
        if !quiet {
            quiet_since = None;
        } else if quiet_since.is_none() {
            quiet_since = Some(now);
        }
        let timed_out = now - start >= opts.timeout_ms;
        if !settled && (quiet_since.is_some_and(|q| now - q >= QUIET_MS) || timed_out) {
            settled = true;
            let requests = client.log.borrow().len();
            eprintln!("settled {:.1} s{} requests {requests} paints {} median paint {:.1} ms", (now - start) / 1000.0, if timed_out { " (timeout)" } else { "" }, paints.len(), median(&mut paints.clone()));
            if let Some(ui) = &ui {
                let _ = ui.proxy.send_event(UiEvent::Settled);
            }
            if let Some(headless) = &opts.headless {
                finish(&mut engine, headless);
                if !headless.hold {
                    return;
                }
            }
        }
        let mut wait = if next < 0.0 { 60_000.0 } else { next };
        if !settled {
            wait = wait.min(quiet_since.map(|q| QUIET_MS - (now - q)).unwrap_or(250.0));
        }
        // Like other browsers, timers that are always due still leave the thread a breather.
        let wait = wait.max(1.0);
        match wait_for(&mut rx, &notify, wait).await {
            Ok(Some(cmd)) => cmds.push(cmd),
            Ok(None) => {}
            Err(()) => return,
        }
    }
}

/// Counts the engine's panics. Only the person earns another "Try again": a page that loads after
/// they clicked, typed or used the strip starts the count again, so a page that comes back and
/// stops the engine on its own gets the fixed page.
#[derive(Default)]
struct Panics {
    count: u32,
    acted: bool,
}

impl Panics {
    fn commands(&mut self, batch: &[Cmd]) {
        for cmd in batch {
            match cmd {
                Cmd::Navigate(_) => (self.count, self.acted) = (0, true),
                Cmd::Back | Cmd::Forward | Cmd::Reload | Cmd::Key { kind: "down", repeat: false, .. } | Cmd::Text(_) | Cmd::Pointer { kind: "down", .. } => self.acted = true,
                _ => {}
            }
        }
    }

    fn loaded(&mut self, url: &str) {
        if self.acted && !url.is_empty() && !url.starts_with("data:") {
            self.count = 0;
        }
    }

    fn stopped(&mut self) -> u32 {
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
fn after_panic(url: &str, panics: u32) -> Option<String> {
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

/// Convert the engine's RGBA frame (premultiplied, opaque: pages are painted on white) to 0RGB.
fn copy_frame(engine: &Engine, frame: &Mutex<Frame>) {
    let (w, h) = engine.frame_size();
    let Some(rgba) = engine.last_frame() else { return };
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

fn report(event: OutEvent, verbose: bool) {
    match for_terminal(event) {
        OutEvent::Error { text } => eprintln!("error {text}"),
        OutEvent::Dialog { kind, text } => eprintln!("dialog {kind} {text}"),
        OutEvent::Console { level, text } if verbose || level == "error" => eprintln!("console {level} {text}"),
        OutEvent::Url { url, .. } if verbose => eprintln!("url {}", host::printable(&url, false)),
        _ => {}
    }
}

/// Headless: screenshot, scroll timing and the agent text snapshot. A screenshot that could not
/// be written ends the program with status 1 once the rest is done.
fn finish(engine: &mut Engine, headless: &Headless) {
    let mut failed = false;
    if let Some(path) = &headless.screenshot {
        host::request_redraw();
        engine.tick(clock::now());
        let _ = engine.take_frame();
        let (w, h) = engine.frame_size();
        // There is no frame when the engine stopped and the fixed page could not be shown.
        match engine.last_frame().map(|rgba| write_png(path, w, h, rgba)) {
            Some(Ok(())) => eprintln!("screenshot {}", path.display()),
            Some(Err(e)) => {
                eprintln!("error screenshot {e}");
                failed = true;
            }
            None => {
                eprintln!("error screenshot no frame, nothing was painted");
                failed = true;
            }
        }
    }
    if headless.scroll > 0 {
        let (cx, cy) = (engine.css_width as f32 / 2.0, engine.css_height as f32 / 2.0);
        let mut times = vec![];
        for _ in 0..headless.scroll {
            engine.wheel(cx, cy, 0.0, 120.0, 0, 0);
            engine.tick(clock::now());
            if engine.take_frame().is_some() {
                times.push(engine.last_paint_ms);
            }
        }
        let n = times.len();
        let max = times.iter().cloned().fold(0.0, f64::max);
        times.sort_by(|a, b| a.total_cmp(b));
        let p95 = times.get((n * 95 / 100).min(n.saturating_sub(1))).copied().unwrap_or(0.0);
        let y = engine.snapshot(200)["scrollY"].as_f64().unwrap_or(0.0);
        eprintln!("scroll frames {n} median {:.1} ms p95 {p95:.1} ms max {max:.1} ms, now at y={y:.0}", median(&mut times));
    }
    if headless.dump_text {
        let snap = engine.snapshot(50_000);
        let field = |name: &str, lines: bool| host::printable(snap[name].as_str().unwrap_or(""), lines).into_owned();
        println!("{}", field("title", false));
        println!("{}", field("url", false));
        println!();
        println!("{}", field("text", true));
    }
    if failed && !headless.hold {
        std::process::exit(1);
    }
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

#[cfg(test)]
mod tests {
    use super::*;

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
