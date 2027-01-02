//! Evolve Browser as a native program: one window on Wayland, pages painted on the CPU by the
//! engine, HTTPS straight from this computer. Not for passwords yet (no sandbox, see
//! docs/browser.md). The command line is for agents and tests; people use the window.

mod app;
mod chrome;
mod session;

use session::{Headless, Options};
use std::path::PathBuf;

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

Stderr gets one line per repaint (frame time), one per window present and a settled line.";

fn main() {
    // Panic messages can carry page text: print them escaped, like the page's own messages.
    evolve_browser::host::set_panic_hook();
    let mut args = std::env::args().skip(1);
    let mut opts = Options { url: None, javascript: true, width: 1280, height: 800, dpr: 1.0, timeout_ms: 30_000.0, verbose: false, headless: None };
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
        let _ = session::spawn(opts, rx, None).join();
        return;
    }
    if let Err(e) = app::run(opts, extra.screenshot) {
        fail(&e);
    }
}

fn fail(message: &str) -> ! {
    eprintln!("{message}\n\n{HELP}");
    std::process::exit(2);
}
