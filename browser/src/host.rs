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

/// Page text made safe to print to a terminal or a log. Control characters (C0, DEL and C1),
/// bidi controls and line separators become escapes such as `\x1b`, `\n` or `\u{202e}`, so a page
/// cannot send the terminal commands, show text in another order than it is, or start a line
/// that reads as the program's own. Tabs stay, and with `lines` newlines too (a text dump).
pub fn printable(text: &str, lines: bool) -> std::borrow::Cow<'_, str> {
    let escaped = |c: char| match c {
        '\t' => false,
        '\n' => !lines,
        '\0'..='\u{1f}' | '\u{7f}'..='\u{9f}' | '\u{61c}' | '\u{200e}' | '\u{200f}' | '\u{2028}'..='\u{202e}' | '\u{2066}'..='\u{2069}' => true,
        _ => false,
    };
    if !text.chars().any(escaped) {
        return text.into();
    }
    let mut out = String::with_capacity(text.len() + 16);
    for c in text.chars() {
        match c {
            c if !escaped(c) => out.push(c),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            c if c <= '\u{ff}' => out.push_str(&format!("\\x{:02x}", c as u32)),
            c => out.push_str(&format!("\\u{{{:x}}}", c as u32)),
        }
    }
    out.into()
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

pub fn emit(event: OutEvent) {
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
    use super::printable;

    #[test]
    fn printable_escapes_what_a_terminal_would_act_on() {
        assert!(matches!(printable("plain\ttext, émoji 👍🏽", false), std::borrow::Cow::Borrowed(_)));
        assert_eq!(printable("a\x1b]52;c;aGk=\x07b\u{9b}2J\u{7f}", false), r"a\x1b]52;c;aGk=\x07b\x9b2J\x7f");
        assert_eq!(printable("one\r\ntwo\u{2028}three", false), r"one\r\ntwo\u{2028}three");
        assert_eq!(printable("one\r\ntwo", true), "one\\r\ntwo");
        assert_eq!(printable("\u{202e}exe.txt\u{2066}\u{200f}\u{61c}", true), r"\u{202e}exe.txt\u{2066}\u{200f}\u{61c}");
    }
}
