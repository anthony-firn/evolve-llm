# Changelog

## Unreleased

### Browser: a native Linux window (stage 1)

`browser/native` runs the engine in its own Wayland window with an address strip, a direct
route to public addresses only and HTTPS-only. It has no sandbox yet and is not for passwords or
sign-ins. See [docs/browser.md](docs/browser.md#native-window-linux-stage-1).

Engine changes the web panel shares:

- A wheel turn down scrolls down (it scrolled up), and agent scrolls go the way they ask.
- Requests to the Fetch standard's bad ports (mail, SSH and the like) are refused.
- A failed `fetch()` rejects with a bare "Failed to fetch", and a module that fails to load says
  only "Failed to load module <url>". The reason goes to the console log, not to the page.
- `history.back()`, `forward()` and `go(n)` from a page are sent as that page's navigation, with
  its `Sec-Fetch-Site` and `Referer`, as links already were.
- A link or form a page started is dropped once another page has replaced it. It used to run as
  the new page's own, with that page's site and cookies.
- `onload`, `onerror`, `onmessage` and the other handler properties of `XMLHttpRequest`,
  `WebSocket`, `AbortSignal`, `MessagePort` and `matchMedia` lists run once per event. They ran
  twice, so a handler that sent a request sent it twice.
- A link clicked while another page is still loading opens, as in other browsers. It was dropped
  when the earlier page arrived in the same moment.
- `fetch()` and `XMLHttpRequest` reject a method that is not a valid HTTP token or is CONNECT,
  TRACE or TRACK, and a header whose name is not a token or whose value holds NUL, CR or LF.
  Before, a page could put line breaks into the method and add headers or a second request of its
  own, and names such as `Transfer-Encoding ` with a trailing space or `Host` with a tab got past
  the forbidden header list. A method override header that names a forbidden method is dropped.

The native program on Linux and macOS:

- Console messages, dialogs and errors a page prints to the terminal, and the title and text of
  `--dump-text`, show control characters, bidi controls and line separators as escapes such as
  `\x1b`. A page could send the terminal that started the browser escape sequences, for example
  one some terminals take as a clipboard write, and print lines that read as the program's own.

Native window only, on macOS (the web panel gets none of these):

- In the native macOS build, Backspace deletes in text fields (it did nothing there), and
  Option+Backspace and Cmd+Backspace delete a word and to the line start. The web panel is
  unchanged.
- In the native macOS build, text fields take the other standard Mac editing keys too. Option+Left
  and Option+Right move by word, Cmd+Left and Cmd+Right to the line start and end, Cmd+Up and
  Cmd+Down to the start and end of the text, and Shift with any of them selects. Ctrl+A and Ctrl+E
  move to the line start and end, Ctrl+K deletes to the line end and Option with forward Delete
  (Fn+Option+Delete on a laptop) deletes the next word. Back and forward are Cmd+[ and Cmd+]
  there, so Option+Left and Option+Right reach the page.
  The web panel is unchanged.
- In the native macOS build, the window's own keys use Cmd as in other Mac browsers. Cmd+L goes
  to the address, Cmd+R reloads and Cmd+W or Cmd+Q closes, and Ctrl+L, Ctrl+R, Ctrl+W and Ctrl+Q
  reach the page. Linux is unchanged.
- In the native macOS build, Option types the characters the keyboard layout gives it, such as ™
  for Option+2 and å for Option+A, in the address strip and in pages. They were dropped.
- In the native macOS build, the address strip takes the Mac editing keys too. Option+Left and
  Option+Right move by word, Cmd+Left and Cmd+Right (or Cmd+Up and Cmd+Down) to the start and
  end, Option+Backspace and Cmd+Backspace delete a word and to the start, Option with forward
  Delete deletes the next word and Cmd+A selects all. Ctrl+A and Ctrl+E go to the start and end
  and Ctrl+K deletes to the end.

### Evolve VM: the host decides GitHub writes (breaking for programs that call the API)

`evolve.http_fetch` now classifies every request to GitHub. Reads (GET, HEAD, GraphQL queries)
pass as before. A write returns `{error}` when the person keeps commits local, and otherwise goes
out only after a yes: to `gh`'s own question for exactly that push, pull request or merge, or to
a question the host asks in its own words. When pushing freely, git objects, pull requests and
moves of other branches without force pass. Forced moves, GraphQL mutations, and paths that are
percent-encoded or have doubled slashes always ask. `gh` works as before; a program that wrote to
GitHub directly now gets a question or an error. See [docs/workbench.md](docs/workbench.md).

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
