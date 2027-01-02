# Changelog

## Unreleased

### Browser: a native Linux window (stage 1)

`browser/native` runs the engine in its own Wayland window with an address strip, a direct
route to public addresses only and HTTPS-only. It is not for passwords or sign-ins. See
[docs/browser.md](docs/browser.md#native-window-linux-stage-1).

On Linux pages run in a separate renderer process that locks itself down first (descriptor limits,
no_new_privs, Landlock and seccomp) and reaches the network, cookies and screen only through the
window process, which checks every message and bounds what a renderer can make it hold, under 2 GB
at worst by an estimate from the code. A renderer that misbehaves, crashes or goes past those bounds
is replaced without taking the window down. If the descriptor limits, no_new_privs or seccomp cannot
be applied no page loads. Without Landlock pages load with the other layers and the program says
they are partly sandboxed. On macOS pages still run unsandboxed, and the program says so.

What it does not stop yet. A page that takes over its renderer can ask for any public address
with that site's cookies and read the replies, read the cookies scripts may read for any site and
set cookies for any site (not HttpOnly ones, and it cannot replace those). The
renderer stays for the window's later pages, typed addresses included, until it ends, so such a
page also sees and controls those. See [the renderer sandbox](docs/browser.md#renderer-sandbox-linux)
for the rest.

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
- A GET or HEAD request with a body is refused by the engine itself, so a page that replaces
  `String.prototype.toUpperCase` can no longer send one. Forbidden request headers are checked,
  then dropped without an error, as the Fetch standard does: two `Set-Cookie` headers no longer
  make `fetch()` throw, and a forbidden header whose value holds NUL, CR or LF still does. A
  `Blob` type with a line break in it is emptied, so `sendBeacon()` sends such a blob without a
  Content-Type instead of throwing.
- A cookie whose text holds a control character, NUL included, is ignored, whether a page sets it
  or a server does. One such cookie made the engine leave out every cookie for its site.
- `document.cookie` can no longer replace or expire a cookie the site set as HttpOnly.
- Cookies follow RFC 6265bis more closely. A cookie set without a Domain attribute goes only to
  the host that set it and is a cookie of its own beside a Domain cookie with the same name and
  path. The Cookie header lists longer paths first, then older cookies. A `__Host-` cookie needs
  Secure, Path=/ and no Domain, and a `__Secure-` cookie needs Secure. A page on plain HTTP
  (localhost aside) cannot set a Secure cookie, nor one with the same name on a path under a
  Secure cookie's path. A page's script cannot set a cookie with the name of an HttpOnly cookie
  on a path under that cookie's path, so it cannot put one before it in a request. Saved cookies
  still load (see [browser/API.md](browser/API.md)).
- A page can no longer set a cookie for a whole top-level name with a Domain attribute. The check
  counted only the public suffixes the list names, so `Domain=ck` from a page under `co.ck`, or
  `Domain=test`, was kept and sent to every site under that name. Saved cookies like that are
  dropped when the jar loads.
- A host can no longer set a cookie for a name above its own site. `Domain=amazonaws.com` from a
  host under `s3.amazonaws.com`, a public suffix, was kept and sent to every host under
  `amazonaws.com`. A saved cookie does not say which host set it, so saved cookies like that still
  load.
- The cookie jar keeps at most 180 cookies of 256 KB together for each site (registrable domain)
  and 3000 cookies of 4 MB in all. To make room for a new cookie, the least recently used
  cookies of its site go first. A full jar takes room from the site that holds the most, so sites
  with few cookies keep theirs while others fill it. A cookie a script sets never pushes out an
  HttpOnly cookie of its own site, and one from a page on plain HTTP never pushes out a Secure one
  of its own site. When nothing else of that site can go, the cookie is refused.
- Dialog and error text is cut at 2000 bytes, as console messages already were, and so are the
  console errors the engine writes itself, such as uncaught exceptions. Text a page copies stays
  whole.

The native program on Linux and macOS:

- Console messages, dialogs and errors a page prints to the terminal, panic messages, and the
  title, address and text of `--dump-text` show control characters, format characters such as
  bidi controls and zero-width spaces, line separators, invisible fillers and backslashes as
  escapes such as `\x1b` or `\\`. A page could send the terminal that started the browser escape
  sequences, for example one some terminals take as a clipboard write. Each console message,
  dialog and error stays on one line. The text of `--dump-text` keeps its line breaks, so tools
  must not read the dump as log lines. The title and text of `--dump-text` keep soft hyphens and
  zero-width joiners and non-joiners, which are part of words and emoji.
- Panic messages are cut at 2000 bytes, and a panic while stderr cannot be written does not
  become an abort.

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
