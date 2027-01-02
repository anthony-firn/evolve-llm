//! Glue between Blitz's provider traits and the engine's single-threaded event loop.
//!
//! Blitz requires `Send + Sync` providers, but everything here runs on one thread (a Web
//! Worker in the browser). Providers are zero-sized handles that push work into thread-local
//! queues; `Engine::tick` drains them.

use crate::net::{FetchRequest, FetchResponse, Mode};
use blitz_traits::navigation::{NavigationOptions, NavigationProvider};
use blitz_traits::net::{Body, NetHandler, NetProvider, Request};
use blitz_traits::shell::ShellProvider;
use std::cell::{Cell, RefCell};
use std::collections::VecDeque;
use std::rc::Rc;
use url::Url;

/// Fetches resources for the engine. In the browser this is the rustls/Wisp client; natively
/// (tests) it is an in-memory site.
pub trait Loader {
    fn fetch(&self, req: FetchRequest, done: Box<dyn FnOnce(Result<FetchResponse, String>)>);
    /// The address the first hop of `req` really asks for (natively HTTPS-only may upgrade it).
    fn first_url(&self, req: &FetchRequest) -> Url {
        req.url.clone()
    }
    fn script_cookies(&self, url: &Url) -> String;
    fn set_script_cookie(&self, url: &Url, value: &str);
}

pub enum Task {
    /// A Blitz subresource (stylesheet, image, font, iframe)
    Resource { page: u64, handler: Box<dyn NetHandler>, result: Result<FetchResponse, String> },
    Navigation { nav: u64, result: Result<FetchResponse, String> },
    Script { page: u64, index: usize, result: Result<FetchResponse, String> },
    JsFetch { page: u64, id: u32, result: Result<FetchResponse, String> },
    Module { page: u64, sender: futures::channel::oneshot::Sender<Result<FetchResponse, String>>, result: Result<FetchResponse, String> },
}

#[derive(Debug, Clone, serde::Serialize)]
#[serde(tag = "type", rename_all = "camelCase")]
pub enum OutEvent {
    Title { title: String },
    Url { url: String, can_back: bool, can_forward: bool },
    Loading { loading: bool, url: String },
    Cursor { cursor: String },
    Console { level: String, text: String },
    Dialog { kind: String, text: String },
    Clipboard { text: String },
    Storage,
    Cookies,
    Error { text: String },
    Download { url: String, name: String },
    Ime { enabled: bool, x: f32, y: f32, w: f32, h: f32 },
    /// The person clicked a <select>: show a menu. `id` is passed back to chooseOption.
    Select { id: f64, x: f32, y: f32, w: f32, h: f32, multiple: bool, options: Vec<SelectOption> },
    /// Progress of the network route: route "tor" | "relay", state "connecting" | "ready" | "failed".
    Network { route: String, state: String, detail: String },
}

/// Characters besides C0 and C1 controls that `printable` escapes, as inclusive ranges: every
/// format character (general category Cf, the same in Unicode 15 and 17), such as bidi controls,
/// zero-width spaces and the tag characters that can hide text, the line and paragraph
/// separators, and the Hangul fillers that show as nothing.
const INVISIBLE: &[(char, char)] = &[
    ('\u{ad}', '\u{ad}'),
    ('\u{600}', '\u{605}'),
    ('\u{61c}', '\u{61c}'),
    ('\u{6dd}', '\u{6dd}'),
    ('\u{70f}', '\u{70f}'),
    ('\u{890}', '\u{891}'),
    ('\u{8e2}', '\u{8e2}'),
    ('\u{115f}', '\u{1160}'),
    ('\u{180e}', '\u{180e}'),
    ('\u{200b}', '\u{200f}'),
    ('\u{2028}', '\u{202e}'),
    ('\u{2060}', '\u{2064}'),
    ('\u{2066}', '\u{206f}'),
    ('\u{3164}', '\u{3164}'),
    ('\u{feff}', '\u{feff}'),
    ('\u{ffa0}', '\u{ffa0}'),
    ('\u{fff9}', '\u{fffb}'),
    ('\u{110bd}', '\u{110bd}'),
    ('\u{110cd}', '\u{110cd}'),
    ('\u{13430}', '\u{1343f}'),
    ('\u{1bca0}', '\u{1bca3}'),
    ('\u{1d173}', '\u{1d17a}'),
    ('\u{e0000}', '\u{e007f}'),
];

/// Page text made safe to print to a terminal or a log. Control characters (C0, DEL and C1), the
/// characters in `INVISIBLE` and backslashes become escapes such as `\x1b`, `\n`, `\u{202e}` or
/// `\\`, so a page cannot send the terminal commands, show text in another order than it is,
/// hide text, write something that reads as one of these escapes, or start a line that reads as
/// the program's own. Tabs stay, and with `lines` newlines too (a text dump).
pub fn printable(text: &str, lines: bool) -> std::borrow::Cow<'_, str> {
    escape(text, lines, false)
}

/// `printable` for the text dump (`--dump-text`), which also keeps the soft hyphen (U+00AD) and
/// the zero-width non-joiner and joiner (U+200C, U+200D): they are part of words in many
/// languages and of emoji. Other output (console messages, dialogs, errors, the window title)
/// still shows them as escapes.
pub fn printable_dump(text: &str, lines: bool) -> std::borrow::Cow<'_, str> {
    escape(text, lines, true)
}

fn escape(text: &str, lines: bool, words: bool) -> std::borrow::Cow<'_, str> {
    let escaped = |c: char| match c {
        '\t' => false,
        '\n' => !lines,
        '\u{ad}' | '\u{200c}' | '\u{200d}' if words => false,
        '\\' | '\0'..='\u{1f}' | '\u{7f}'..='\u{9f}' => true,
        ' '..='~' => false,
        c => INVISIBLE.iter().any(|&(first, last)| (first..=last).contains(&c)),
    };
    if !text.chars().any(escaped) {
        return text.into();
    }
    let mut out = String::with_capacity(text.len() + 16);
    for c in text.chars() {
        match c {
            c if !escaped(c) => out.push(c),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            c if c <= '\u{ff}' => out.push_str(&format!("\\x{:02x}", c as u32)),
            c => out.push_str(&format!("\\u{{{:x}}}", c as u32)),
        }
    }
    out.into()
}

/// Print each panic on one line with its message cut to TEXT_LIMIT bytes and escaped by
/// `printable`, and where it happened (then a backtrace when RUST_BACKTRACE asks for one). A
/// panic inside the engine can carry page text (a Boa or Blitz bug on some page), which must not
/// reach the terminal raw. A stderr that cannot be written is ignored: `eprintln!` would panic
/// inside the hook, and that aborts the program. Panics caught with `catch_unwind` are still
/// caught.
pub fn set_panic_hook() {
    std::panic::set_hook(Box::new(|info| {
        use std::io::Write;
        let payload = info.payload();
        let message = payload.downcast_ref::<&str>().copied().or_else(|| payload.downcast_ref::<String>().map(String::as_str)).unwrap_or("Box<dyn Any>");
        let place = info.location().map(|l| format!("{}:{}:{}", l.file(), l.line(), l.column())).unwrap_or_default();
        let thread = std::thread::current();
        let name = printable(thread.name().unwrap_or("<unnamed>"), false).into_owned();
        let mut stderr = std::io::stderr().lock();
        let _ = writeln!(stderr, "thread '{name}' panicked at {}: {}", printable(&place, false), printable(&clip(message.to_string()), false));
        let backtrace = std::backtrace::Backtrace::capture();
        if backtrace.status() == std::backtrace::BacktraceStatus::Captured {
            let _ = writeln!(stderr, "{backtrace}");
        }
    }));
}

/// The most bytes of text one console message, dialog or error carries.
pub const TEXT_LIMIT: usize = 2000;

/// `text` cut to `TEXT_LIMIT` bytes on a character boundary, with "…" added when it was cut.
pub fn clip(mut text: String) -> String {
    if text.len() > TEXT_LIMIT {
        text.truncate(text.floor_char_boundary(TEXT_LIMIT));
        text.push('…');
    }
    text
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct SelectOption {
    pub label: String,
    pub value: String,
    pub selected: bool,
    pub disabled: bool,
    pub group: Option<String>,
}

pub struct NavRequest {
    /// The page that asked; the engine drops the request once another page has replaced it.
    pub page: u64,
    pub options: NavigationOptions,
    pub replace: bool,
    pub user_activated: bool,
}

thread_local! {
    pub static LOADER: RefCell<Option<Rc<dyn Loader>>> = const { RefCell::new(None) };
    pub static TASKS: RefCell<VecDeque<Task>> = RefCell::new(VecDeque::new());
    pub static NAVS: RefCell<Vec<NavRequest>> = const { RefCell::new(Vec::new()) };
    pub static OUT: RefCell<Vec<OutEvent>> = const { RefCell::new(Vec::new()) };
    pub static REDRAW: Cell<bool> = const { Cell::new(true) };
    pub static WAKER: RefCell<Option<Box<dyn Fn()>>> = const { RefCell::new(None) };
    /// Set while a user gesture is being handled, so navigations it causes are marked as such.
    pub static USER_GESTURE: Cell<bool> = const { Cell::new(false) };
    pub static PENDING_FETCHES: Cell<usize> = const { Cell::new(0) };
}

/// Ask the host to run `Engine::tick` soon.
pub fn wake() {
    WAKER.with(|w| {
        if let Some(w) = &*w.borrow() {
            w()
        }
    });
}

pub fn push_task(task: Task) {
    TASKS.with(|t| t.borrow_mut().push_back(task));
    wake();
}

/// Queue an event for the host. Console messages, dialogs and errors are cut with `clip`: a page
/// can make them as long as it likes. Clipboard text is what the page copied, not a message, and
/// the web panel puts all of it on the clipboard.
pub fn emit(event: OutEvent) {
    let event = match event {
        OutEvent::Console { level, text } => OutEvent::Console { level, text: clip(text) },
        OutEvent::Error { text } => OutEvent::Error { text: clip(text) },
        OutEvent::Dialog { kind, text } if kind != "clipboard" => OutEvent::Dialog { kind, text: clip(text) },
        other => other,
    };
    OUT.with(|o| o.borrow_mut().push(event));
    wake();
}

pub fn request_redraw() {
    REDRAW.with(|r| r.set(true));
    wake();
}

pub fn loader() -> Rc<dyn Loader> {
    LOADER.with(|l| l.borrow().clone().expect("loader installed"))
}

/// Start a fetch whose result is delivered as a task.
pub fn start_fetch(req: FetchRequest, make_task: impl FnOnce(Result<FetchResponse, String>) -> Task + 'static) {
    PENDING_FETCHES.with(|p| p.set(p.get() + 1));
    loader().fetch(
        req,
        Box::new(move |result| {
            PENDING_FETCHES.with(|p| p.set(p.get().saturating_sub(1)));
            push_task(make_task(result));
        }),
    );
}

/// Blitz's subresource fetcher for one page.
pub struct PageNet {
    pub page: u64,
    pub initiator: Url,
}

impl NetProvider for PageNet {
    fn fetch(&self, _doc_id: usize, request: Request, handler: Box<dyn NetHandler>) {
        let dest = guess_dest(&request.url);
        let mut req = FetchRequest::get(request.url.clone(), Some(self.initiator.clone()), Mode::NoCors, dest);
        req.method = request.method.to_string();
        for (k, v) in request.headers.iter() {
            if let Ok(v) = v.to_str() {
                req.headers.push((k.to_string(), v.to_string()));
            }
        }
        if let Body::Bytes(b) = &request.body {
            req.body = b.to_vec();
        }
        let page = self.page;
        start_fetch(req, move |result| Task::Resource { page, handler, result });
    }
}

fn guess_dest(url: &Url) -> &'static str {
    let path = url.path().to_ascii_lowercase();
    let query = url.query().unwrap_or("").to_ascii_lowercase();
    if path.ends_with(".css") || path.contains(".css") || query.contains("only=styles") || query.contains("type=css") || path.ends_with("/css") {
        "style"
    } else if [".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg", ".ico", ".avif", ".bmp"].iter().any(|e| path.ends_with(e)) {
        "image"
    } else if [".woff", ".woff2", ".ttf", ".otf"].iter().any(|e| path.ends_with(e)) {
        "font"
    } else {
        "empty"
    }
}

pub struct PageNavigation {
    pub page: u64,
}

impl NavigationProvider for PageNavigation {
    fn navigate_to(&self, options: NavigationOptions) {
        let user_activated = USER_GESTURE.with(|g| g.get());
        NAVS.with(|n| n.borrow_mut().push(NavRequest { page: self.page, options, replace: false, user_activated }));
        wake();
    }
}

pub struct PageShell;

impl ShellProvider for PageShell {
    fn request_redraw(&self) {
        request_redraw();
    }
    fn set_cursor(&self, icon: Option<cursor_icon::CursorIcon>) {
        let cursor = icon.map(|c| c.name().to_string()).unwrap_or_else(|| "default".into());
        emit(OutEvent::Cursor { cursor });
    }
    fn set_window_title(&self, _title: String) {
        // The engine reads the title from the document itself (see Engine::tick): Blitz reports
        // any <title> that changes, including detached ones built by scripts.
    }
    fn set_ime_enabled(&self, enabled: bool) {
        emit(OutEvent::Ime { enabled, x: 0.0, y: 0.0, w: 0.0, h: 0.0 });
    }
    fn set_ime_cursor_area(&self, x: f32, y: f32, w: f32, h: f32) {
        emit(OutEvent::Ime { enabled: true, x, y, w, h });
    }
    fn set_clipboard_text(&self, text: String) -> Result<(), blitz_traits::shell::ClipboardError> {
        emit(OutEvent::Clipboard { text });
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{emit, printable, printable_dump, OutEvent, OUT};

    /// The panic hook prints one line with the message cut and escaped, and a stderr that cannot
    /// be written (its reader gone) does not turn a panic into an abort. The test runs its own
    /// binary again as the child that panics.
    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn a_panic_prints_one_cut_escaped_line_and_survives_a_closed_stderr() {
        const CHILD: &str = "EVOLVE_PANIC_HOOK_CHILD";
        if std::env::var_os(CHILD).is_some() {
            super::set_panic_hook();
            panic!("osc \u{1b}]0;owned\u{7} {}", "long ".repeat(1000));
        }
        let name = "host::tests::a_panic_prints_one_cut_escaped_line_and_survives_a_closed_stderr";
        let child = |stderr: std::process::Stdio| {
            let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
            cmd.args(["--exact", name, "--nocapture", "--test-threads=1"]).env(CHILD, "1").env_remove("RUST_BACKTRACE").env_remove("RUST_LIB_BACKTRACE");
            cmd.stdout(std::process::Stdio::null()).stderr(stderr);
            cmd
        };
        let (reader, writer) = std::io::pipe().unwrap();
        drop(reader);
        let status = child(writer.into()).status().unwrap();
        assert_eq!(status.code(), Some(101), "the child's test should fail, not abort: {status:?}");
        let out = child(std::process::Stdio::piped()).output().unwrap();
        let stderr = String::from_utf8_lossy(&out.stderr);
        let line = stderr.lines().find(|l| l.contains(" panicked at ")).unwrap_or_else(|| panic!("{stderr}"));
        assert!(line.contains(r"osc \x1b]0;owned\x07 long long") && line.ends_with('\u{2026}') && line.len() < super::TEXT_LIMIT + 200, "{line}");
    }

    #[test]
    fn printable_escapes_what_a_terminal_would_act_on() {
        assert!(matches!(printable("plain\ttext, émoji 👍🏽", false), std::borrow::Cow::Borrowed(_)));
        assert_eq!(printable("a\x1b]52;c;aGk=\x07b\u{9b}2J\u{7f}", false), r"a\x1b]52;c;aGk=\x07b\x9b2J\x7f");
        assert_eq!(printable("one\r\ntwo\u{2028}three", false), r"one\r\ntwo\u{2028}three");
        assert_eq!(printable("one\r\ntwo", true), "one\\r\ntwo");
        // The text dump keeps what is part of words, nothing else.
        let words = "Stra\u{ad}\u{df}e \u{645}\u{6cc}\u{200c}\u{62e}\u{648}\u{627}\u{647}\u{645} \u{1f469}\u{200d}\u{1f4bb}";
        assert_eq!(printable_dump(words, true), words);
        assert_eq!(printable(words, true), words.replace('\u{ad}', r"\xad").replace('\u{200c}', r"\u{200c}").replace('\u{200d}', r"\u{200d}"));
        assert_eq!(printable_dump("a\u{200b}\u{202e}\u{1b}\nb", false), r"a\u{200b}\u{202e}\x1b\nb");
        assert_eq!(printable("\u{202e}exe.txt\u{2066}\u{200f}\u{61c}", true), r"\u{202e}exe.txt\u{2066}\u{200f}\u{61c}");
    }

    #[test]
    fn printable_escapes_backslashes_and_every_invisible_character() {
        // A backslash from the page cannot pass for an escape the program wrote.
        assert_eq!(printable(r"C:\x1b\n", false), r"C:\\x1b\\n");
        assert_eq!(printable("a\\\nb", true), "a\\\\\nb");
        // Format characters (Cf), separators and fillers that show as nothing, with the tag
        // characters that can hide text from a person reading it.
        let hidden = "\u{ad}\u{600}\u{61c}\u{6dd}\u{70f}\u{890}\u{8e2}\u{115f}\u{1160}\u{180e}\u{200b}\u{200d}\u{2029}\u{2060}\u{2064}\u{206f}\u{3164}\u{feff}\u{ffa0}\u{fff9}\u{fffb}\u{110bd}\u{110cd}\u{13430}\u{1343f}\u{1bca0}\u{1d173}\u{1d17a}\u{e0000}\u{e0041}\u{e007f}";
        let out = printable(hidden, true);
        assert!(out.chars().all(|c| c.is_ascii_graphic()), "{out}");
        assert_eq!(out.matches('\\').count(), hidden.chars().count(), "{out}");
        assert!(out.starts_with(r"\xad\u{600}") && out.ends_with(r"\u{e0041}\u{e007f}"), "{out}");
        // Visible neighbours and other scripts stay as they are.
        assert!(matches!(printable("\u{ac}\u{ae}\u{606}\u{2070}\u{fffc} 한국어 עברית", false), std::borrow::Cow::Borrowed(_)));
    }

    #[test]
    fn dialog_and_error_text_is_cut_like_console_text() {
        let long = "\u{20ac}".repeat(1000); // 3000 bytes, and byte 2000 is inside a character
        emit(OutEvent::Dialog { kind: "alert".into(), text: long.clone() });
        emit(OutEvent::Error { text: long.clone() });
        emit(OutEvent::Console { level: "error".into(), text: format!("Uncaught {long}") });
        emit(OutEvent::Dialog { kind: "clipboard".into(), text: long.clone() });
        let events = OUT.with(|o| o.borrow_mut().drain(..).collect::<Vec<_>>());
        let texts: Vec<&str> = events
            .iter()
            .map(|e| match e {
                OutEvent::Dialog { text, .. } | OutEvent::Error { text } | OutEvent::Console { text, .. } => text.as_str(),
                _ => "",
            })
            .collect();
        assert_eq!(texts[0], format!("{}\u{2026}", "\u{20ac}".repeat(666)));
        assert_eq!(texts[1], texts[0]);
        assert!(texts[2].len() <= 2000 + '\u{2026}'.len_utf8() && texts[2].ends_with('\u{2026}'), "{}", texts[2].len());
        // What a page copies is not a message: the web panel puts all of it on the clipboard.
        assert_eq!(texts[3], long);
    }

    #[test]
    fn panics_print_escaped_on_one_line() {
        // The hook is for the whole process, so a second run of this test binary installs it.
        const CHILD: &str = "EVOLVE_BROWSER_PANIC_HOOK_CHILD";
        if std::env::var_os(CHILD).is_some() {
            super::set_panic_hook();
            let text = "owned \u{1b}[2J\r\nsettled 0.0 s forged";
            assert!(std::panic::catch_unwind(|| panic!("page text \u{1b}]0;owned\u{7}\nsettled 0.0 s forged \\x1b")).is_err());
            assert!(std::panic::catch_unwind(|| panic!("{text}")).is_err());
            println!("recovered");
            return;
        }
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["host::tests::panics_print_escaped_on_one_line", "--exact", "--nocapture", "--test-threads=1"])
            .env(CHILD, "1")
            .env_remove("RUST_BACKTRACE")
            .env_remove("RUST_LIB_BACKTRACE")
            .output()
            .unwrap();
        let (stdout, stderr) = (String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
        assert!(out.status.success() && stdout.contains("recovered"), "{stdout}{stderr}");
        assert!(!stderr.contains(['\u{1b}', '\u{7}', '\r']), "{stderr:?}");
        assert!(!stderr.lines().any(|l| l.starts_with("settled")), "{stderr:?}");
        let lines: Vec<&str> = stderr.lines().filter(|l| l.contains("panicked")).collect();
        assert_eq!(lines.len(), 2, "{stderr:?}");
        assert!(lines[0].contains(r"page text \x1b]0;owned\x07\nsettled 0.0 s forged \\x1b") && lines[0].contains("host.rs:"), "{stderr:?}");
        assert!(lines[1].contains(r"owned \x1b[2J\r\nsettled 0.0 s forged"), "{stderr:?}");
    }
}
