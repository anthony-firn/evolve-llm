# Changelog

## Unreleased

### Browser: the engine identifies itself honestly (breaking)

The embedded browser engine now has one identity. The HTTP `User-Agent` header and
`navigator.userAgent` are `Mozilla/5.0 (X11; Linux x86_64) EvolveBrowser/<version>`,
`navigator.vendor` is empty, `navigator.userAgentData` lists one brand, `EvolveBrowser`, and
`navigator.webdriver` is `true` because an agent can drive any page. Previously the default
user-agent also carried Chrome and Safari product tokens, `navigator.vendor` was `Google Inc.`
and `navigator.webdriver` was `false`.

Removed, because the engine identifies itself honestly and needs no alternatives:

- `Browser.setIdentity()` and `Browser.setTlsProfile()` in the WebAssembly API, with the
  `legacy`, `firefox-esr`, `firefox` and `chrome` identities and the `firefox-order` TLS
  cipher order. TLS is always rustls's default configuration with certificate verification.
- `BrowserClient.setProfiles()`, the `identityProfile` and `tlsProfile` properties and
  constructor options, and the panel's "Compatibility experiments" controls. Previously saved
  `evolve-browser-identity` and `evolve-browser-tls` settings are ignored.
- `tests/browser_identity_live_test.py`.

Callers should drop these calls; there is no replacement. Some sites that look for a known
browser may now serve a basic page or report the browser as unsupported (see
[docs/browser.md](docs/browser.md#limits)).
