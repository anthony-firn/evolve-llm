//! The address field, the window's only chrome. Drawn with the engine's own text (Parley) and
//! painter (vello_cpu) in the system's dark or light colours. No words: a field, a caret, a thin
//! line while loading, and an amber frame with a warning mark on plain http pages.

use anyrender::{ImageRenderer, PaintScene};
use anyrender_vello_cpu::VelloCpuImageRenderer;
use kurbo::{Affine, BezPath, Rect, RoundedRect, Stroke};
use parley::{Affinity, Cursor, FontContext, Layout, LayoutContext, PositionedLayoutItem, StyleProperty};
use peniko::{Color, Fill};

/// Height of the strip in logical pixels.
pub const HEIGHT: f64 = 40.0;
const FONT_SIZE: f32 = 14.0;

pub struct Chrome {
    /// The page's address, shown when the field is not being edited
    pub url: String,
    pub loading: bool,
    pub dark: bool,
    text: String,
    /// Whether the person changed the text since it last showed the page's address
    edited: bool,
    caret: usize,
    all: bool,
    focused: bool,
    fonts: FontContext,
    layouts: LayoutContext<()>,
    renderer: Option<VelloCpuImageRenderer>,
    rgba: Vec<u8>,
    size: (u32, u32),
    dirty: bool,
    /// Left edge of the text and its horizontal scroll, for mapping clicks to the caret
    text_x: f64,
    scroll: f64,
}

pub enum Action {
    None,
    /// Open what the person typed
    Go(String),
    /// Enter on the page's own address, unchanged
    Reload,
}

impl Chrome {
    pub fn new(fonts: FontContext, dark: bool) -> Self {
        Chrome {
            url: String::new(),
            loading: false,
            dark,
            text: String::new(),
            edited: false,
            caret: 0,
            all: false,
            focused: false,
            fonts,
            layouts: LayoutContext::new(),
            renderer: None,
            rgba: vec![],
            size: (0, 0),
            dirty: true,
            text_x: 0.0,
            scroll: 0.0,
        }
    }

    pub fn height_px(scale: f64) -> u32 {
        (HEIGHT * scale).round() as u32
    }

    pub fn focused(&self) -> bool {
        self.focused
    }

    pub fn insecure(&self) -> bool {
        self.url.starts_with("http:")
    }

    pub fn changed(&mut self) {
        self.dirty = true;
    }

    pub fn set_url(&mut self, url: &str) {
        self.url = url.to_string();
        if !self.focused {
            self.text = self.url.clone();
            self.edited = false;
        }
        self.dirty = true;
    }

    /// Focus the field with everything selected (click, Ctrl+L).
    pub fn focus(&mut self) {
        if !self.focused {
            self.text = self.url.clone();
            self.edited = false;
        }
        self.focused = true;
        self.all = true;
        self.caret = self.text.len();
        self.dirty = true;
    }

    pub fn blur(&mut self) {
        self.focused = false;
        self.all = false;
        self.text = self.url.clone();
        self.edited = false;
        self.dirty = true;
    }

    /// A click at `x` (physical pixels) inside the strip.
    pub fn click(&mut self, x: f64, scale: f64) {
        if !self.focused || self.all {
            return self.focus_then_place(x, scale);
        }
        self.place(x, scale);
    }

    fn focus_then_place(&mut self, x: f64, scale: f64) {
        let was = self.focused;
        self.focus();
        if was {
            self.all = false;
            self.place(x, scale);
        }
    }

    fn place(&mut self, x: f64, scale: f64) {
        let layout = self.layout(&self.text.clone(), scale);
        let cursor = Cursor::from_point(&layout, (x - self.text_x + self.scroll) as f32, 1.0);
        self.caret = cursor.index().min(self.text.len());
        self.all = false;
        self.dirty = true;
    }

    pub fn insert(&mut self, s: &str) {
        if s.is_empty() || s.chars().any(char::is_control) {
            return;
        }
        if self.all {
            self.text.clear();
            self.caret = 0;
            self.all = false;
        }
        self.text.insert_str(self.caret, s);
        self.caret += s.len();
        self.edited = true;
        self.dirty = true;
    }

    /// A named key while focused, with Ctrl, Alt (Option) and Super (Cmd) held or not. Returns
    /// what the window should do. On macOS the keys are those of Mac text fields: Option moves and
    /// deletes by word, Cmd moves to the start and end and deletes to the start, Cmd+A selects all,
    /// and Ctrl+A, Ctrl+E and Ctrl+K go to the start and end and delete to the end.
    pub fn key(&mut self, name: &str, ctrl: bool, alt: bool, logo: bool) -> Action {
        let mac = cfg!(target_os = "macos");
        let (word, line, emacs) = (mac && alt && !ctrl && !logo, mac && logo && !ctrl && !alt, mac && ctrl && !alt && !logo);
        let name = match name {
            "ArrowUp" if word || line => "Home",
            "ArrowDown" if word || line => "End",
            "a" if emacs => "Home",
            "e" if emacs => "End",
            name => name,
        };
        let char_next = self.caret + self.text[self.caret..].chars().next().map(char::len_utf8).unwrap_or(0);
        let prev = if line {
            0
        } else if word {
            let before = self.text[..self.caret].trim_end_matches(|c: char| !c.is_alphanumeric());
            before.trim_end_matches(char::is_alphanumeric).len()
        } else {
            self.text[..self.caret].char_indices().next_back().map(|(i, _)| i).unwrap_or(0)
        };
        let next = if line {
            self.text.len()
        } else if word {
            let after = self.text[self.caret..].trim_start_matches(|c: char| !c.is_alphanumeric());
            self.text.len() - after.trim_start_matches(char::is_alphanumeric).len()
        } else {
            char_next
        };
        match name {
            "Enter" => {
                // Only text the person typed is a typed address (which may start plain http).
                let (go, edited) = (self.text.trim().to_string(), self.edited);
                self.blur();
                if !edited {
                    return Action::Reload;
                }
                if !go.is_empty() {
                    return Action::Go(go);
                }
            }
            "Escape" => self.blur(),
            // Only a key that changes the text counts as an edit.
            "Backspace" | "Delete" if self.all => {
                self.edited |= !self.text.is_empty();
                self.text.clear();
                self.caret = 0;
                self.all = false;
            }
            "Backspace" => {
                self.edited |= prev < self.caret;
                self.text.replace_range(prev..self.caret, "");
                self.caret = prev;
            }
            "Delete" => {
                let next = if line { char_next } else { next };
                self.edited |= next > self.caret;
                self.text.replace_range(self.caret..next, "");
            }
            "k" if emacs => {
                let from = if self.all { 0 } else { self.caret };
                self.edited |= from < self.text.len();
                self.text.truncate(from);
                self.caret = from;
                self.all = false;
            }
            "ArrowLeft" => {
                self.caret = if self.all { 0 } else { prev };
                self.all = false;
            }
            "ArrowRight" => {
                self.caret = if self.all { self.text.len() } else { next };
                self.all = false;
            }
            "Home" => {
                self.caret = 0;
                self.all = false;
            }
            "End" => {
                self.caret = self.text.len();
                self.all = false;
            }
            "a" if (if mac { line } else { ctrl }) => self.all = true,
            _ => return Action::None,
        }
        self.dirty = true;
        Action::None
    }

    fn layout(&mut self, text: &str, scale: f64) -> Layout<()> {
        let mut builder = self.layouts.ranged_builder(&mut self.fonts, text, 1.0, true);
        builder.push_default(StyleProperty::FontSize(FONT_SIZE * scale as f32));
        let mut layout = builder.build(text);
        layout.break_all_lines(None);
        layout
    }

    /// Redraw the strip if anything changed. Returns its RGBA pixels (premultiplied, opaque).
    pub fn pixels(&mut self, width: u32, scale: f64) -> &[u8] {
        let height = Self::height_px(scale);
        if !self.dirty && self.size == (width, height) {
            return &self.rgba;
        }
        self.dirty = false;
        if self.size != (width, height) || self.renderer.is_none() {
            self.renderer = Some(VelloCpuImageRenderer::new(width, height));
            self.size = (width, height);
        }
        let s = scale;
        let (w, h) = (width as f64, height as f64);
        let (bg, field_bg, fg, accent, select) = if self.dark {
            (rgb(0x1f, 0x22, 0x27), rgb(0x2c, 0x30, 0x37), rgb(0xe6, 0xe8, 0xeb), rgb(0x6c, 0xa0, 0xff), rgb(0x2f, 0x4f, 0x80))
        } else {
            (rgb(0xee, 0xef, 0xf1), rgb(0xff, 0xff, 0xff), rgb(0x1d, 0x24, 0x33), rgb(0x2a, 0x6a, 0xe0), rgb(0xb8, 0xd2, 0xfb))
        };
        let amber = rgb(0xe0, 0x8a, 0x00);
        let field = Rect::new(8.0 * s, 6.0 * s, (w - 8.0 * s).max(9.0 * s), h - 6.0 * s);
        let rounded = RoundedRect::from_rect(field, 6.0 * s);
        let insecure = self.insecure() && !self.focused;
        let icon = if insecure { 18.0 * s } else { 0.0 };
        self.text_x = field.x0 + 10.0 * s + icon;
        let shown = self.text.clone();
        let layout = self.layout(&shown, s);
        let caret_x = Cursor::from_byte_index(&layout, self.caret, Affinity::Downstream).geometry(&layout, 1.0).x0;
        let room = (field.x1 - 10.0 * s - self.text_x).max(1.0);
        self.scroll = if self.focused && caret_x > room { caret_x - room } else { 0.0 };
        let tx = self.text_x - self.scroll;
        let ty = field.y0 + ((field.height() - layout.height() as f64) / 2.0).round();
        let (focused, all, loading) = (self.focused, self.all, self.loading);
        let renderer = self.renderer.as_mut().unwrap();
        renderer.reset();
        renderer.render_to_vec(
            |scene| {
                scene.fill(Fill::NonZero, Affine::IDENTITY, bg, None, &Rect::new(0.0, 0.0, w, h));
                scene.fill(Fill::NonZero, Affine::IDENTITY, field_bg, None, &rounded);
                if insecure {
                    scene.stroke(&Stroke::new(1.5 * s), Affine::IDENTITY, amber, None, &rounded);
                    let (cx, cy, r) = (field.x0 + 14.0 * s, field.y0 + field.height() / 2.0, 6.0 * s);
                    let mut tri = BezPath::new();
                    tri.move_to((cx, cy - r));
                    tri.line_to((cx + r, cy + r * 0.8));
                    tri.line_to((cx - r, cy + r * 0.8));
                    tri.close_path();
                    scene.fill(Fill::NonZero, Affine::IDENTITY, amber, None, &tri);
                } else if focused {
                    scene.stroke(&Stroke::new(1.5 * s), Affine::IDENTITY, accent, None, &rounded);
                }
                scene.push_clip_layer(Fill::NonZero, Affine::IDENTITY, &Rect::new(field.x0 + 4.0 * s, field.y0, field.x1 - 4.0 * s, field.y1));
                if focused && all && !shown.is_empty() {
                    let sel = Rect::new(tx, ty, tx + layout.width() as f64, ty + layout.height() as f64);
                    scene.fill(Fill::NonZero, Affine::IDENTITY, select, None, &sel);
                }
                for line in layout.lines() {
                    for item in line.items() {
                        if let PositionedLayoutItem::GlyphRun(run) = item {
                            let glyphs = run.positioned_glyphs().map(|g| anyrender::Glyph { id: g.id as u32, x: g.x, y: g.y });
                            let r = run.run();
                            scene.draw_glyphs(r.font(), r.font_size(), true, &[], kurbo::Vec2::ZERO, Fill::NonZero, fg, 1.0, Affine::translate((tx, ty)), None, glyphs);
                        }
                    }
                }
                if focused && !all {
                    let x = (tx + caret_x).round();
                    scene.fill(Fill::NonZero, Affine::IDENTITY, fg, None, &Rect::new(x, ty, x + (1.5 * s).max(1.0), ty + layout.height() as f64));
                }
                scene.pop_layer();
                if loading {
                    scene.fill(Fill::NonZero, Affine::IDENTITY, accent, None, &Rect::new(0.0, h - 2.0 * s, w, h));
                }
            },
            &mut self.rgba,
        );
        &self.rgba
    }

    /// The colour behind pages before their first frame, as 0RGB.
    pub fn background(&self) -> u32 {
        if self.dark {
            0x1f2227
        } else {
            0xffffff
        }
    }
}

fn rgb(r: u8, g: u8, b: u8) -> Color {
    Color::from_rgb8(r, g, b)
}

/// The system's dark or light setting: COSMIC's own flag, else light.
pub fn system_dark() -> bool {
    let Some(home) = std::env::var_os("HOME") else { return false };
    let path = std::path::Path::new(&home).join(".config/cosmic/com.system76.CosmicTheme.Mode/v1/is_dark");
    std::fs::read_to_string(path).map(|s| s.trim() == "true").unwrap_or(false)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chrome() -> Chrome {
        let mut c = Chrome::new(crate::session::fonts(&["LiberationSans-Regular"]), true);
        c.set_url("https://example.com/");
        c
    }

    #[test]
    fn editing_the_address() {
        let mut c = chrome();
        c.focus();
        c.insert("wikii");
        assert!(matches!(c.key("Backspace", false, false, false), Action::None));
        c.insert("pedia.org");
        assert!(matches!(c.key("Enter", false, false, false), Action::Go(ref s) if s == "wikipedia.org"));
        assert!(!c.focused());
        // Escape puts the page's address back.
        c.focus();
        c.insert("typo");
        c.key("Escape", false, false, false);
        assert_eq!(c.text, "https://example.com/");
        // Arrows, Home and Delete edit by character, also across multi-byte text.
        c.focus();
        c.insert("aé");
        c.key("Home", false, false, false);
        c.key("Delete", false, false, false);
        c.key("End", false, false, false);
        c.key("ArrowLeft", false, false, false);
        c.insert("x");
        assert_eq!(c.text, "xé");
        // Ctrl+A, or Cmd+A on macOS, selects all.
        let mac = cfg!(target_os = "macos");
        c.key("a", !mac, false, mac);
        c.key("Backspace", false, false, false);
        assert_eq!(c.text, "");
        c.insert("\r");
        assert_eq!(c.text, "", "control characters are not typed");
    }

    #[test]
    fn enter_on_the_unchanged_address_reloads_and_typed_text_opens() {
        let mut c = chrome();
        c.set_url("http://bank.test:81/");
        c.focus();
        assert!(matches!(c.key("Enter", false, false, false), Action::Reload));
        // Moving the caret is not an edit, and neither is a key or an input method commit that
        // changes nothing.
        c.focus();
        c.key("End", false, false, false);
        assert!(matches!(c.key("Enter", false, false, false), Action::Reload));
        c.focus();
        c.key("End", false, false, false);
        c.key("Delete", false, false, false);
        assert!(matches!(c.key("Enter", false, false, false), Action::Reload));
        c.focus();
        c.key("Home", false, false, false);
        c.key("Backspace", false, false, false);
        assert!(matches!(c.key("Enter", false, false, false), Action::Reload));
        c.focus();
        c.insert("");
        assert!(matches!(c.key("Enter", false, false, false), Action::Reload));
        assert_eq!(c.text, "http://bank.test:81/");
        // Typing the same address afresh is.
        c.focus();
        c.insert("http://bank.test:81/");
        assert!(matches!(c.key("Enter", false, false, false), Action::Go(ref s) if s == "http://bank.test:81/"));
        // An http page the person opened shows the warning.
        c.set_url("http://bank.test:81/");
        assert!(c.insecure());
    }

    #[test]
    fn mac_editing_keys_on_macos() {
        let mac = cfg!(target_os = "macos");
        let mut c = chrome();
        let at_end = |c: &mut Chrome| {
            c.blur();
            c.focus();
            c.key("End", false, false, false);
        };
        // https://example.com/ is 20 bytes: Option+Left stops before com and after the slashes.
        at_end(&mut c);
        let mut carets = vec![];
        for (name, ctrl, alt, logo) in [("ArrowLeft", false, true, false), ("ArrowLeft", false, true, false), ("ArrowRight", false, true, false), ("ArrowLeft", false, false, true), ("ArrowRight", false, false, true), ("ArrowUp", false, false, true), ("ArrowDown", false, true, false)] {
            c.key(name, ctrl, alt, logo);
            carets.push(c.caret);
        }
        assert_eq!(carets, if mac { [16, 8, 15, 0, 20, 0, 20] } else { [19, 18, 19, 18, 19, 19, 19] });
        assert!(matches!(c.key("Enter", false, false, false), Action::Reload), "moving is not an edit");
        // Ctrl+A and Ctrl+E go to the start and end on macOS, where Cmd+A selects all.
        at_end(&mut c);
        c.key("a", true, false, false);
        assert_eq!((c.caret, c.all), if mac { (0, false) } else { (20, true) });
        c.key("e", true, false, false);
        assert_eq!((c.caret, c.all), if mac { (20, false) } else { (20, true) });
        at_end(&mut c);
        c.key("a", false, false, true);
        assert_eq!(c.all, mac);
        // Option+Backspace deletes the word before the caret, Cmd+Backspace to the start.
        at_end(&mut c);
        c.key("Backspace", false, true, false);
        assert_eq!(c.text, if mac { "https://example." } else { "https://example.com" });
        c.key("Backspace", false, false, true);
        assert_eq!(c.text, if mac { "" } else { "https://example.co" });
        // Option+Delete deletes the next word, Cmd+Delete one character, and Ctrl+K to the end.
        at_end(&mut c);
        c.key("Home", false, false, false);
        c.key("Delete", false, true, false);
        assert_eq!(c.text, if mac { "://example.com/" } else { "ttps://example.com/" });
        c.key("Delete", false, false, true);
        assert_eq!(c.text, if mac { "//example.com/" } else { "tps://example.com/" });
        c.key("ArrowRight", false, true, false);
        c.key("k", true, false, false);
        assert_eq!(c.text, if mac { "//example" } else { "tps://example.com/" });
        c.key("k", true, false, false);
        assert_eq!(c.text, if mac { "//example" } else { "tps://example.com/" });
        // Words are letters and digits in any script, and the caret stays on character boundaries.
        c.focus();
        c.insert("aé.b");
        c.key("ArrowLeft", false, true, false);
        assert_eq!(c.caret, 4);
        c.key("ArrowLeft", false, true, false);
        assert_eq!(c.caret, if mac { 0 } else { 3 });
    }

    #[test]
    fn draws_the_strip_and_the_warning_state() {
        let mut c = chrome();
        let px = c.pixels(400, 2.0).to_vec();
        assert_eq!(px.len(), 400 * 80 * 4);
        assert!(!c.insecure());
        c.set_url("http://example.com/");
        assert!(c.insecure());
        let warned = c.pixels(400, 2.0).to_vec();
        // The amber frame changes the field's left edge.
        assert_ne!(px, warned);
        assert!(warned.chunks_exact(4).any(|p| p[0] > 0xc0 && p[1] > 0x60 && p[1] < 0xa0 && p[2] < 0x40));
    }
}
