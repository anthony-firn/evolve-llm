//! How the engine identifies itself to sites. There is one identity, EvolveBrowser, and it names
//! no other browser: `Mozilla/5.0` and the platform token are the generic prefix nearly every
//! browser sends, and the only product token is this engine's own. See docs/browser.md,
//! "How the engine identifies itself".

/// The HTTP `User-Agent` header and `navigator.userAgent`.
pub const USER_AGENT: &str = concat!("Mozilla/5.0 (X11; Linux x86_64) EvolveBrowser/", env!("CARGO_PKG_VERSION"));

/// The navigator values the prelude exposes, derived from `USER_AGENT`.
pub fn navigator_json() -> String {
    serde_json::json!({
        "userAgent": USER_AGENT,
        "appVersion": &USER_AGENT["Mozilla/".len()..],
        "version": env!("CARGO_PKG_VERSION"),
        "majorVersion": env!("CARGO_PKG_VERSION_MAJOR"),
    }).to_string()
}
