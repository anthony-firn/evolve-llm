//! The window: winit for input, softbuffer to show CPU frames, the address strip on top and the
//! engine thread's latest frame below it.

use crate::chrome::{self, Action, Chrome};
use crate::session::{self, Backlog, Cmd, Frame, Options, Ui, UiEvent};
use std::num::NonZeroU32;
use std::path::PathBuf;
use std::rc::Rc;
use std::str::FromStr;
use std::sync::{Arc, Mutex};
use std::time::Instant;
use tokio::sync::mpsc::UnboundedSender;
use winit::application::ApplicationHandler;
use winit::dpi::{LogicalSize, PhysicalPosition, PhysicalSize};
use winit::event::{ElementState, Ime, KeyEvent, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::keyboard::{Key, ModifiersState, NamedKey, PhysicalKey};
use winit::platform::modifier_supplement::KeyEventExtModifierSupplement;
use winit::window::{CursorIcon, Window, WindowId};

type Surface = softbuffer::Surface<Rc<Window>, Rc<Window>>;

struct App {
    tx: UnboundedSender<Cmd>,
    frame: Arc<Mutex<Frame>>,
    size: (u32, u32),
    window: Option<Rc<Window>>,
    surface: Option<Surface>,
    _context: Option<softbuffer::Context<Rc<Window>>>,
    chrome: Chrome,
    mods: ModifiersState,
    cursor: PhysicalPosition<f64>,
    buttons: u32,
    in_page: bool,
    dragging: bool,
    page_ime: bool,
    settled: bool,
    screenshot: Option<PathBuf>,
    verbose: bool,
    /// The page's title, and what the title adds when pages are not fully sandboxed.
    title: String,
    sandbox_note: Option<String>,
    backlog: Backlog,
}

/// Open the window and run until it closes. `screenshot`: save the window's pixels once the page
/// settles, then quit (a short smoke test).
pub fn run(opts: Options, screenshot: Option<PathBuf>) -> Result<(), String> {
    let event_loop = EventLoop::<UiEvent>::with_user_event().build().map_err(|e| e.to_string())?;
    let frame = Arc::new(Mutex::new(Frame::default()));
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
    let backlog = Backlog::default();
    let ui = Ui { proxy: event_loop.create_proxy(), frame: frame.clone(), backlog: backlog.clone() };
    let (size, verbose, has_url) = ((opts.width, opts.height), opts.verbose, opts.url.is_some());
    let engine = crate::spawn_engine(opts, rx, Some(ui));
    let mut chrome = Chrome::new(session::fonts(&["LiberationSans-Regular", "DejaVuSans"]), chrome::system_dark());
    if !has_url {
        chrome.focus();
    }
    let mut app = App {
        tx,
        frame,
        size,
        window: None,
        surface: None,
        _context: None,
        chrome,
        mods: ModifiersState::empty(),
        cursor: PhysicalPosition::new(0.0, 0.0),
        buttons: 0,
        in_page: false,
        dragging: false,
        page_ime: false,
        settled: false,
        screenshot,
        verbose,
        title: String::new(),
        sandbox_note: None,
        backlog,
    };
    let result = event_loop.run_app(&mut app).map_err(|e| e.to_string());
    drop(app);
    let _ = engine.join();
    result
}

impl ApplicationHandler<UiEvent> for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }
        let height = self.size.1 as f64 + chrome::HEIGHT;
        let attrs = Window::default_attributes().with_title(window_title(&self.title, self.sandbox_note.as_deref())).with_inner_size(LogicalSize::new(self.size.0 as f64, height));
        let window = match event_loop.create_window(attrs) {
            Ok(w) => Rc::new(w),
            Err(e) => {
                eprintln!("error window {e}");
                return event_loop.exit();
            }
        };
        let context = softbuffer::Context::new(window.clone()).expect("softbuffer context");
        self.surface = Some(softbuffer::Surface::new(&context, window.clone()).expect("softbuffer surface"));
        self._context = Some(context);
        window.set_ime_allowed(self.chrome.focused());
        self.window = Some(window);
        self.resize();
    }

    fn user_event(&mut self, _: &ActiveEventLoop, event: UiEvent) {
        if let UiEvent::Engine(event) = &event {
            self.backlog.done(Backlog::weight(event));
        }
        if let UiEvent::Sandbox(note) = event {
            self.sandbox_note = note;
            if let Some(window) = &self.window {
                window.set_title(&window_title(&self.title, self.sandbox_note.as_deref()));
            }
            return;
        }
        let Some(window) = self.window.clone() else { return };
        match event {
            UiEvent::Sandbox(_) => {}
            UiEvent::Frame => window.request_redraw(),
            UiEvent::Settled => {
                self.settled = true;
                window.request_redraw();
            }
            UiEvent::Engine(event) => self.engine_event(&window, event),
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _: WindowId, event: WindowEvent) {
        let Some(window) = self.window.clone() else { return };
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(_) | WindowEvent::ScaleFactorChanged { .. } => {
                self.resize();
                window.request_redraw();
            }
            WindowEvent::RedrawRequested => self.present(event_loop),
            WindowEvent::Focused(true) => {
                let dark = chrome::system_dark();
                if dark != self.chrome.dark {
                    self.chrome.dark = dark;
                    self.chrome.changed();
                    window.request_redraw();
                }
            }
            WindowEvent::ModifiersChanged(m) => self.mods = m.state(),
            WindowEvent::CursorMoved { position, .. } => self.pointer_moved(&window, position),
            WindowEvent::CursorLeft { .. } => {
                if self.in_page && !self.dragging {
                    self.in_page = false;
                    self.send(Cmd::Pointer { kind: "leave", x: 0.0, y: 0.0, button: 0, buttons: 0, mods: self.mod_bits() });
                }
            }
            WindowEvent::MouseInput { state, button, .. } => self.mouse(&window, state, button),
            WindowEvent::MouseWheel { delta, .. } => self.wheel(&window, delta),
            WindowEvent::KeyboardInput { event, is_synthetic: false, .. } => self.key(event_loop, &window, event),
            WindowEvent::Ime(ime) => match ime {
                Ime::Commit(text) if self.chrome.focused() => {
                    self.chrome.insert(&text);
                    window.request_redraw();
                }
                Ime::Commit(text) => self.send(Cmd::Text(text)),
                Ime::Preedit(text, _) if !self.chrome.focused() => self.send(Cmd::Preedit(text)),
                _ => {}
            },
            _ => {}
        }
    }
}

impl App {
    fn send(&self, cmd: Cmd) {
        let _ = self.tx.send(cmd);
    }

    fn scale(&self) -> f64 {
        self.window.as_ref().map(|w| w.scale_factor()).unwrap_or(1.0)
    }

    fn chrome_px(&self) -> f64 {
        Chrome::height_px(self.scale()) as f64
    }

    fn mod_bits(&self) -> u32 {
        let m = self.mods;
        (m.shift_key() as u32) | (m.control_key() as u32) << 1 | (m.alt_key() as u32) << 2 | (m.super_key() as u32) << 3
    }

    /// The pointer in page CSS pixels, or None over the address strip (unless dragging).
    fn page_point(&self) -> Option<(f32, f32)> {
        let (s, top) = (self.scale(), self.chrome_px());
        if self.cursor.y < top && !self.dragging {
            return None;
        }
        Some(((self.cursor.x / s) as f32, ((self.cursor.y - top).max(0.0) / s) as f32))
    }

    fn resize(&mut self) {
        let Some(window) = &self.window else { return };
        let size = window.inner_size();
        let scale = window.scale_factor();
        let top = Chrome::height_px(scale);
        let width = ((size.width as f64 / scale).round() as u32).max(1);
        let height = ((size.height.saturating_sub(top) as f64 / scale).round() as u32).max(1);
        self.send(Cmd::Resize { width, height, dpr: scale as f32 });
        self.chrome.changed();
    }

    fn engine_event(&mut self, window: &Window, event: evolve_browser::host::OutEvent) {
        use evolve_browser::host::OutEvent;
        match session::for_terminal(event) {
            OutEvent::Title { title } => {
                self.title = title;
                window.set_title(&window_title(&self.title, self.sandbox_note.as_deref()));
            }
            OutEvent::Url { url, .. } => {
                self.chrome.set_url(&url);
                window.request_redraw();
            }
            OutEvent::Loading { loading, .. } => {
                self.chrome.loading = loading;
                self.chrome.changed();
                window.request_redraw();
            }
            OutEvent::Cursor { cursor } if self.in_page => window.set_cursor(CursorIcon::from_str(&cursor).unwrap_or_default()),
            OutEvent::Ime { enabled, x, y, w, h } => {
                self.page_ime = enabled;
                if !self.chrome.focused() {
                    window.set_ime_allowed(enabled);
                    if enabled {
                        let s = self.scale();
                        let top = self.chrome_px();
                        window.set_ime_cursor_area(PhysicalPosition::new(x as f64 * s, y as f64 * s + top), PhysicalSize::new(w as f64 * s, h as f64 * s));
                    }
                }
            }
            OutEvent::Error { text } => eprintln!("error {text}"),
            OutEvent::Dialog { kind, text } => eprintln!("dialog {kind} {text}"),
            OutEvent::Console { level, text } if self.verbose || level == "error" => eprintln!("console {level} {text}"),
            _ => {}
        }
    }

    fn pointer_moved(&mut self, window: &Window, position: PhysicalPosition<f64>) {
        self.cursor = position;
        match self.page_point() {
            Some((x, y)) => {
                self.in_page = true;
                self.send(Cmd::Pointer { kind: "move", x, y, button: 0, buttons: self.buttons, mods: self.mod_bits() });
            }
            None => {
                if self.in_page {
                    self.in_page = false;
                    self.send(Cmd::Pointer { kind: "leave", x: 0.0, y: 0.0, button: 0, buttons: 0, mods: self.mod_bits() });
                }
                window.set_cursor(CursorIcon::Text);
            }
        }
    }

    fn mouse(&mut self, window: &Window, state: ElementState, button: MouseButton) {
        let (bit, index) = match button {
            MouseButton::Left => (1, 0),
            MouseButton::Right => (2, 2),
            MouseButton::Middle => (4, 1),
            MouseButton::Back => (8, 3),
            MouseButton::Forward => (16, 4),
            MouseButton::Other(_) => return,
        };
        let pressed = state == ElementState::Pressed;
        match button {
            MouseButton::Back if pressed => return self.send(Cmd::Back),
            MouseButton::Forward if pressed => return self.send(Cmd::Forward),
            MouseButton::Back | MouseButton::Forward => return,
            _ => {}
        }
        match self.page_point() {
            Some((x, y)) => {
                if pressed {
                    self.buttons |= bit;
                    self.dragging = true;
                    if self.chrome.focused() {
                        self.chrome.blur();
                        window.set_ime_allowed(self.page_ime);
                        window.request_redraw();
                    }
                } else {
                    self.buttons &= !bit;
                    self.dragging = self.buttons != 0;
                }
                let kind = if pressed { "down" } else { "up" };
                self.send(Cmd::Pointer { kind, x, y, button: index, buttons: self.buttons, mods: self.mod_bits() });
            }
            None if pressed && button == MouseButton::Left => {
                self.chrome.click(self.cursor.x, self.scale());
                window.set_ime_allowed(true);
                window.request_redraw();
            }
            None => {}
        }
    }

    fn wheel(&mut self, window: &Window, delta: MouseScrollDelta) {
        let _ = window;
        let Some((x, y)) = self.page_point() else { return };
        let mods = self.mod_bits();
        // winit's positive deltas move the content down; the DOM's positive deltaY scrolls down.
        let cmd = match delta {
            MouseScrollDelta::LineDelta(dx, dy) => Cmd::Wheel { x, y, dx: -dx as f64, dy: -dy as f64, mode: 1, mods },
            MouseScrollDelta::PixelDelta(p) => {
                let s = self.scale();
                Cmd::Wheel { x, y, dx: -p.x / s, dy: -p.y / s, mode: 0, mods }
            }
        };
        self.send(cmd);
    }

    fn key(&mut self, event_loop: &ActiveEventLoop, window: &Window, event: KeyEvent) {
        let pressed = event.state == ElementState::Pressed;
        let (ctrl, alt, logo) = (self.mods.control_key(), self.mods.alt_key(), self.mods.super_key());
        let name = dom_key(&event.logical_key);
        if pressed {
            match shortcut(&name, ctrl, alt, logo) {
                Some(Shortcut::Address) => {
                    self.chrome.focus();
                    window.set_ime_allowed(true);
                    return window.request_redraw();
                }
                Some(Shortcut::Quit) => return event_loop.exit(),
                Some(Shortcut::Send(cmd)) => return self.send(cmd),
                None => {}
            }
        }
        let text = typed(&event.logical_key, event.text.as_deref(), event.text_with_all_modifiers(), ctrl, alt, logo).filter(|_| pressed);
        if self.chrome.focused() {
            if pressed {
                match self.chrome.key(&name, ctrl, alt, logo) {
                    Action::Go(url) => self.send(Cmd::Navigate(url)),
                    Action::Reload => self.send(Cmd::Reload),
                    Action::None => {}
                }
                if !self.chrome.focused() {
                    window.set_ime_allowed(self.page_ime);
                }
                if let Some(text) = text {
                    self.chrome.insert(&text);
                }
                window.request_redraw();
            }
            return;
        }
        let kind = if pressed { "down" } else { "up" };
        self.send(Cmd::Key { kind, key: name, code: dom_code(event.physical_key), mods: self.mod_bits(), repeat: event.repeat });
        if let Some(text) = text {
            self.send(Cmd::Text(text));
        }
    }

    /// Show the address strip and the latest page frame; log how long it took.
    fn present(&mut self, event_loop: &ActiveEventLoop) {
        let (Some(window), Some(surface)) = (self.window.clone(), self.surface.as_mut()) else { return };
        let started = Instant::now();
        let size = window.inner_size();
        let (Some(nw), Some(nh)) = (NonZeroU32::new(size.width), NonZeroU32::new(size.height)) else { return };
        if surface.resize(nw, nh).is_err() {
            return;
        }
        let (w, h) = (size.width as usize, size.height as usize);
        let scale = window.scale_factor();
        let top = (Chrome::height_px(scale) as usize).min(h);
        let bg = self.chrome.background();
        let strip = self.chrome.pixels(size.width, scale);
        let Ok(mut buf) = surface.buffer_mut() else { return };
        for (dst, src) in buf[..w * top].iter_mut().zip(strip.chunks_exact(4)) {
            *dst = (src[0] as u32) << 16 | (src[1] as u32) << 8 | src[2] as u32;
        }
        {
            let f = self.frame.lock().unwrap();
            let (fw, fh) = (f.width as usize, f.height as usize);
            for y in 0..h - top {
                let row = &mut buf[(top + y) * w..(top + y + 1) * w];
                if y < fh && fw > 0 {
                    let n = w.min(fw);
                    row[..n].copy_from_slice(&f.pixels[y * fw..y * fw + n]);
                    row[n..].fill(bg);
                } else {
                    row.fill(bg);
                }
            }
        }
        let mut quit = false;
        if self.settled {
            if let Some(path) = self.screenshot.take() {
                let rgba: Vec<u8> = buf.iter().flat_map(|p| [(p >> 16) as u8, (p >> 8) as u8, *p as u8, 255]).collect();
                match session::write_png(&path, size.width, size.height, &rgba) {
                    Ok(()) => eprintln!("screenshot {}", path.display()),
                    Err(e) => eprintln!("error screenshot {e}"),
                }
                quit = true;
            }
        }
        let _ = buf.present();
        eprintln!("present {w}x{h} {:.1} ms", started.elapsed().as_secs_f64() * 1000.0);
        if quit {
            event_loop.exit();
        }
    }
}

/// The page title, or "Evolve", after a note when pages are not fully sandboxed: first, so a long
/// title cannot push it out of sight.
fn window_title(title: &str, note: Option<&str>) -> String {
    let title = if title.is_empty() { "Evolve" } else { title };
    match note {
        Some(note) => format!("({note}) {title}"),
        None => title.to_string(),
    }
}

/// A key the window takes before the page sees it.
enum Shortcut {
    Address,
    Quit,
    Send(Cmd),
}

/// The window's own keys: Ctrl+L (or Alt+D), Ctrl+R, Ctrl+W and Ctrl+Q, or on macOS, where Ctrl
/// and Option keys edit text, Cmd+L, Cmd+R, Cmd+W and Cmd+Q as in other Mac browsers. F6 and F5
/// and the history keys work on both.
fn shortcut(name: &str, ctrl: bool, alt: bool, logo: bool) -> Option<Shortcut> {
    let mac = cfg!(target_os = "macos");
    let held = if mac { logo && !ctrl && !alt } else { ctrl && !alt };
    match name {
        "F6" => Some(Shortcut::Address),
        "l" if held => Some(Shortcut::Address),
        "d" if alt && !ctrl && !mac => Some(Shortcut::Address),
        "F5" => Some(Shortcut::Send(Cmd::Reload)),
        "r" if held => Some(Shortcut::Send(Cmd::Reload)),
        "q" | "w" if held => Some(Shortcut::Quit),
        _ => history_key(name, ctrl, alt, logo).map(Shortcut::Send),
    }
}

/// Back and forward: Alt+Left and Alt+Right, or on macOS, where Option+Left and Option+Right move
/// by word in text, Cmd+[ and Cmd+] as in other Mac browsers.
fn history_key(name: &str, ctrl: bool, alt: bool, logo: bool) -> Option<Cmd> {
    let (held, back, forward) = if cfg!(target_os = "macos") { (logo && !alt, "[", "]") } else { (alt, "ArrowLeft", "ArrowRight") };
    if ctrl || !held {
        None
    } else if name == back {
        Some(Cmd::Back)
    } else if name == forward {
        Some(Cmd::Forward)
    } else {
        None
    }
}

/// The text a key types, from winit's `text` or, for an Option key on macOS, the characters the
/// layout gives the key with its modifiers. Ctrl and Super (Cmd) keys type nothing, nor do Alt
/// keys except on macOS, where Option types what the layout composes (Option+2 types ™). There an
/// Option key the layout gives no character types nothing: an arrow, or an accent key such as
/// Option+E, whose winit text is the bare letter and whose accent comes as an input method commit.
fn typed(key: &Key, text: Option<&str>, composed: Option<&str>, ctrl: bool, alt: bool, logo: bool) -> Option<String> {
    let text = if !alt {
        text
    } else if cfg!(target_os = "macos") && matches!(key, Key::Character(_)) {
        composed
    } else {
        None
    };
    text.filter(|t| !ctrl && !logo && !t.chars().any(char::is_control)).map(str::to_string)
}

/// The DOM `key` value. winit's named keys use the DOM names, except Space and Super.
fn dom_key(key: &Key) -> String {
    match key {
        Key::Character(s) => s.to_string(),
        Key::Named(NamedKey::Space) => " ".into(),
        Key::Named(NamedKey::Super) => "Meta".into(),
        Key::Named(named) => format!("{named:?}"),
        Key::Dead(_) => "Dead".into(),
        _ => "Unidentified".into(),
    }
}

/// The DOM `code` value. winit's key codes use the DOM names, except the Super keys.
fn dom_code(code: PhysicalKey) -> String {
    match code {
        PhysicalKey::Code(c) => format!("{c:?}").replace("Super", "Meta"),
        PhysicalKey::Unidentified(_) => "Unidentified".into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use winit::keyboard::KeyCode;

    #[test]
    fn the_sandbox_note_comes_before_the_page_title() {
        assert_eq!(window_title("", None), "Evolve");
        assert_eq!(window_title("News", None), "News");
        assert_eq!(window_title("News", Some("not sandboxed")), "(not sandboxed) News");
        assert_eq!(window_title(&"x".repeat(500), Some("partly sandboxed")).find("partly"), Some(1));
    }

    #[test]
    fn keys_map_to_dom_names() {
        assert_eq!(dom_key(&Key::Character("a".into())), "a");
        assert_eq!(dom_key(&Key::Named(NamedKey::Space)), " ");
        for (named, dom) in [(NamedKey::Enter, "Enter"), (NamedKey::Backspace, "Backspace"), (NamedKey::ArrowLeft, "ArrowLeft"), (NamedKey::Tab, "Tab"), (NamedKey::Escape, "Escape"), (NamedKey::Super, "Meta"), (NamedKey::PageDown, "PageDown")] {
            assert_eq!(dom_key(&Key::Named(named)), dom);
        }
        for (code, dom) in [(KeyCode::KeyA, "KeyA"), (KeyCode::Digit1, "Digit1"), (KeyCode::Enter, "Enter"), (KeyCode::SuperLeft, "MetaLeft"), (KeyCode::ArrowUp, "ArrowUp"), (KeyCode::Space, "Space")] {
            assert_eq!(dom_code(PhysicalKey::Code(code)), dom);
        }
    }

    #[test]
    fn option_arrows_reach_the_page_on_macos() {
        let mac = cfg!(target_os = "macos");
        let back = |name, ctrl, alt, logo| matches!(history_key(name, ctrl, alt, logo), Some(Cmd::Back));
        let forward = |name, ctrl, alt, logo| matches!(history_key(name, ctrl, alt, logo), Some(Cmd::Forward));
        assert_eq!(back("ArrowLeft", false, true, false), !mac);
        assert_eq!(forward("ArrowRight", false, true, false), !mac);
        assert_eq!(back("ArrowLeft", false, true, true), !mac, "Alt+Super+Left went back before");
        assert_eq!(back("[", false, false, true), mac);
        assert_eq!(forward("]", false, false, true), mac);
        for (name, ctrl, alt, logo) in [("ArrowLeft", true, true, false), ("ArrowLeft", false, false, false), ("ArrowLeft", false, false, true), ("[", false, false, false), ("[", true, false, true), ("[", false, true, true), ("ArrowUp", false, true, false)] {
            assert!(history_key(name, ctrl, alt, logo).is_none(), "{name} {ctrl} {alt} {logo}");
        }
    }

    #[test]
    fn shell_keys_use_cmd_on_macos() {
        let mac = cfg!(target_os = "macos");
        let address = |name, ctrl, alt, logo| matches!(shortcut(name, ctrl, alt, logo), Some(Shortcut::Address));
        let reload = |name, ctrl, alt, logo| matches!(shortcut(name, ctrl, alt, logo), Some(Shortcut::Send(Cmd::Reload)));
        let quit = |name, ctrl, alt, logo| matches!(shortcut(name, ctrl, alt, logo), Some(Shortcut::Quit));
        assert_eq!(address("l", false, false, true), mac, "Cmd+L");
        assert_eq!(reload("r", false, false, true), mac, "Cmd+R");
        assert_eq!(quit("w", false, false, true), mac, "Cmd+W");
        assert_eq!(quit("q", false, false, true), mac, "Cmd+Q");
        assert_eq!(address("l", true, false, false), !mac, "Ctrl+L");
        assert_eq!(reload("r", true, false, false), !mac, "Ctrl+R");
        assert_eq!(quit("w", true, false, false), !mac, "Ctrl+W");
        assert_eq!(quit("q", true, false, false), !mac, "Ctrl+Q");
        // Linux ignores Super with Ctrl as before, and keeps Alt+D, which types ∂ on a Mac.
        assert_eq!(address("l", true, false, true), !mac, "Ctrl+Super+L");
        assert_eq!(address("d", false, true, false), !mac, "Alt+D");
        assert!(address("F6", false, false, false) && reload("F5", false, false, false));
        assert_eq!(matches!(shortcut("[", false, false, true), Some(Shortcut::Send(Cmd::Back))), mac, "Cmd+[");
        for name in ["l", "r", "w", "q"] {
            assert!(shortcut(name, true, true, false).is_none() && shortcut(name, false, true, true).is_none(), "{name} with Alt");
            assert!(shortcut(name, false, false, false).is_none() && shortcut(name, false, true, false).is_none(), "{name}");
        }
        // The keys text fields edit with stay with the page (Alt+Left and Alt+Right are history on Linux).
        for name in ["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", "Backspace", "Delete", "Home", "End", "a", "e", "k", "c", "x", "v", "z"] {
            for (ctrl, alt, logo) in [(false, false, true), (false, true, false), (true, false, false), (false, true, true), (true, false, true)] {
                let history = !mac && alt && !ctrl && matches!(name, "ArrowLeft" | "ArrowRight");
                assert_eq!(shortcut(name, ctrl, alt, logo).is_none(), !history, "{name} {ctrl} {alt} {logo}");
            }
        }
    }

    #[test]
    fn option_types_composed_characters_on_macos() {
        let mac = cfg!(target_os = "macos");
        let c = |s: &str| -> Key { Key::Character(s.into()) };
        let named = |n: NamedKey| -> Key { Key::Named(n) };
        // What winit sends for Option+2 and Option+Shift+2 on a US layout.
        assert_eq!(typed(&c("™"), Some("™"), Some("™"), false, true, false).as_deref(), mac.then_some("™"));
        assert_eq!(typed(&c("€"), Some("€"), Some("€"), false, true, false).as_deref(), mac.then_some("€"));
        // Option+E outside a text field, and Option+Left with AppKit's arrow character.
        assert_eq!(typed(&c("e"), Some("e"), None, false, true, false), None);
        assert_eq!(typed(&named(NamedKey::ArrowLeft), None, Some("\u{f702}"), false, true, false), None);
        assert_eq!(typed(&named(NamedKey::ArrowRight), Some("\u{f703}"), Some("\u{f703}"), false, true, false), None);
        for (key, t) in [(NamedKey::Backspace, "\u{8}"), (NamedKey::Enter, "\r"), (NamedKey::Tab, "\t"), (NamedKey::Escape, "\u{1b}")] {
            assert_eq!(typed(&named(key), Some(t), Some(t), false, true, false), None, "{t:?}");
        }
        // Shortcuts type nothing: Cmd+R, Cmd+Option+L, Ctrl+R, Ctrl+Option+K.
        assert_eq!(typed(&c("r"), Some("r"), Some("r"), false, false, true), None);
        assert_eq!(typed(&c("l"), Some("l"), Some("¬"), false, true, true), None);
        assert_eq!(typed(&c("r"), Some("r"), Some("\u{12}"), true, false, false), None);
        assert_eq!(typed(&c("k"), Some("k"), Some("˚"), true, true, false), None);
        // Keys without Option type winit's text as before.
        assert_eq!(typed(&c("a"), Some("a"), Some("a"), false, false, false).as_deref(), Some("a"));
        assert_eq!(typed(&named(NamedKey::Space), Some(" "), Some(" "), false, false, false).as_deref(), Some(" "));
        assert_eq!(typed(&named(NamedKey::Enter), Some("\r"), Some("\r"), false, false, false), None);
    }
}
