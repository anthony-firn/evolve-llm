//! Evolve Browser as a native program: one window on Wayland, pages painted on the CPU by the
//! engine, HTTPS straight from this computer. On Linux pages run in a locked-down renderer
//! process (`broker.rs`, `renderer.rs`, `sandbox.rs`). Not for passwords yet (see
//! docs/browser.md). The command line is for agents and tests; people use the window.

mod app;
#[cfg(target_os = "linux")]
mod broker;
mod chrome;
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
mod ipc;
#[cfg(target_os = "linux")]
mod renderer;
#[cfg(target_os = "linux")]
mod sandbox;
mod session;

use session::{Cmd, Headless, Options, Ui};
use std::path::PathBuf;
use tokio::sync::mpsc::UnboundedReceiver;

const HELP: &str = "evolve-browser-native [options] [URL]

  --headless          no window (agents, tests, memory measurement)
  --dump-text         headless: print the page's agent text snapshot once it settles
  --screenshot FILE   save a PNG once the page settles (headless: the engine's frame;
                      window: the window's own pixels, then quit)
  --no-js             run pages without JavaScript
  --size WxH          page size in CSS pixels (default 1280x800)
  --scroll N          headless: time N wheel scrolls after the page settles
  --hold              headless: keep the page open after it settles (memory sampling)
  --timeout S         stop waiting for the page to settle after S seconds (default 30)
  --verbose           print console messages and address changes
  --no-sandbox        run pages without the renderer sandbox (Linux, development only)

Stderr gets one line per repaint (frame time), one per window present and a settled line.";

fn main() {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    // A renderer keeps the default panic message: the broker escapes all of its stderr once.
    #[cfg(target_os = "linux")]
    if argv.first().map(String::as_str) == Some("--renderer") {
        renderer::main(&argv);
    }
    // Panic messages can carry page text: print them escaped, like the page's own messages.
    evolve_browser::host::set_panic_hook();
    let mut args = argv.into_iter();
    let mut opts = Options { url: None, javascript: true, width: 1280, height: 800, dpr: 1.0, timeout_ms: 30_000.0, verbose: false, headless: None, sandbox: true, probe: None, fail: None };
    let mut headless = false;
    let mut extra = Headless { dump_text: false, screenshot: None, scroll: 0, hold: false };
    while let Some(arg) = args.next() {
        let mut value = |name: &str| args.next().unwrap_or_else(|| fail(&format!("{name} needs a value")));
        match arg.as_str() {
            "--headless" => headless = true,
            "--dump-text" => extra.dump_text = true,
            "--screenshot" => extra.screenshot = Some(PathBuf::from(value("--screenshot"))),
            "--no-js" => opts.javascript = false,
            "--size" => {
                let v = value("--size");
                let (w, h) = v.split_once('x').and_then(|(w, h)| Some((w.parse().ok()?, h.parse().ok()?))).unwrap_or_else(|| fail("--size takes WxH"));
                (opts.width, opts.height) = (w, h);
            }
            "--scroll" => extra.scroll = value("--scroll").parse().unwrap_or_else(|_| fail("--scroll takes a number")),
            "--hold" => extra.hold = true,
            "--timeout" => opts.timeout_ms = value("--timeout").parse::<f64>().unwrap_or_else(|_| fail("--timeout takes seconds")) * 1000.0,
            "--verbose" => opts.verbose = true,
            "--no-sandbox" => opts.sandbox = false,
            // Debug builds: a sandbox probe for the first renderer (tests of the broker).
            #[cfg(debug_assertions)]
            "--renderer-probe" => opts.probe = Some(value("--renderer-probe")),
            // Debug builds: a required layer every renderer leaves out (tests of the fail-closed
            // gates), `seccomp` or `seccomp,stay`.
            #[cfg(debug_assertions)]
            "--renderer-fail" => opts.fail = Some(value("--renderer-fail")),
            "-h" | "--help" => {
                println!("{HELP}");
                return;
            }
            s if s.starts_with('-') => fail(&format!("unknown option {s}")),
            _ => opts.url = Some(arg),
        }
    }
    if headless {
        if opts.url.is_none() {
            fail("--headless needs a URL");
        }
        opts.headless = Some(extra);
        // The sender stays alive until the engine thread finishes on its own.
        let (_tx, rx) = tokio::sync::mpsc::unbounded_channel();
        let _ = spawn_engine(opts, rx, None).join();
        return;
    }
    if let Err(e) = app::run(opts, extra.screenshot) {
        fail(&e);
    }
}

/// The engine behind the window or headless run: on Linux a locked-down renderer process behind
/// the broker, elsewhere a thread of this process, with your user's rights.
pub fn spawn_engine(opts: Options, rx: UnboundedReceiver<Cmd>, ui: Option<Ui>) -> std::thread::JoinHandle<()> {
    #[cfg(target_os = "linux")]
    {
        broker::spawn(opts, rx, ui)
    }
    #[cfg(not(target_os = "linux"))]
    {
        eprintln!("sandbox off, not available on this system yet. Pages run in this program with your user's rights");
        if let Some(ui) = &ui {
            let _ = ui.proxy.send_event(session::UiEvent::Sandbox(Some("not sandboxed".into())));
        }
        session::spawn(opts, rx, ui)
    }
}

fn fail(message: &str) -> ! {
    eprintln!("{message}\n\n{HELP}");
    std::process::exit(2);
}
