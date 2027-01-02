# Evolve Browser

A web browser engine compiled to WebAssembly, running in a worker inside the workbench page. It
loads real websites, runs their JavaScript, keeps cookies and lets you log in. You and Pi use
the same live page at the same time.

Open it with the **Browser** button in the workbench toolbar.

## How it works

```
workbench page                    Web Worker                                 how bytes reach websites
┌────────────────────────────┐    ┌──────────────────────────────────────┐ wss ┌─────────────────────┐
│ browser panel: canvas,     │◄──►│ Browser (Rust → WebAssembly)         │◄──►│ Tor (default):       │
│ address bar, menus, input  │    │  HTML parser, DOM, CSS, layout, text │    │ Snowflake bridge →   │
│ Pi browser tools           │    │  JavaScript (Boa)                    │    │ 3 volunteer relays   │
└────────────────────────────┘    │  HTTP/1.1 · TLS (rustls) · cookies   │ ws ├─────────────────────┤
                                  │  Tor client (Arti tor-proto, webtor) │◄──►│ or evolve-relay     │
                                  └──────────────────────────────────────┘    │ (yours or community) │
                                                                               └─────────────────────┘
```

| Part | Implementation |
|---|---|
| HTML, DOM, events, forms | [Blitz](https://github.com/DioxusLabs/blitz) 0.3 (html5ever parser) |
| CSS | Stylo, the style engine of Firefox and Servo |
| Layout | Taffy (block, inline, flexbox, grid, tables, floats) |
| Text | Parley and Swash, with bundled fonts |
| Painting | vello_cpu, rasterized in the worker and drawn on a canvas |
| JavaScript | Boa, with the DOM and web APIs written in JavaScript over a small host API (`browser/src/js/prelude.js`, `host_api.rs`) |
| Network | HTTP/1.1 (gzip, deflate, Brotli, chunked, keep-alive) over rustls TLS, over Tor streams (Arti's `tor-proto` via webtor) or Wisp relay streams |

The engine is `browser/` (crate `evolve-browser`); its interfaces are in
[browser/API.md](../browser/API.md). The panel is `web/browser-client.mjs`, the worker
`web/browser-worker.mjs` and `web/browser-host.mjs`, and Pi's tools are in `web/pi-agent.mjs`.

Fonts: Liberation Sans, Serif and Mono (metric-compatible with Arial, Times New Roman and Courier
New; registered under common family names), DejaVu Sans, and Droid Sans Fallback for Chinese,
Japanese and Korean. Licences are in `browser/fonts/`.

## How pages reach websites

A web page cannot open TCP connections, so something outside the page has to carry the engine's
bytes. Nothing in this workbench is hosted for that: by default the engine joins the **Tor
network**, which thousands of volunteers already run, and it can also use an `evolve-relay` on
your own computer or one that someone else announces. Pick the route with the button at the
right of the address bar.

| Route | What carries the bytes | Who sees what |
|---|---|---|
| **Automatic** (default) | Tor. When the workbench itself is served from localhost and a relay answers on `ws://127.0.0.1:8787/` (1.2 s check), that relay. A public page never probes your local network. | as below |
| **Tor network** | A WebSocket to Tor's Snowflake bridge, then a three-hop circuit through volunteer relays to an exit, which opens the TCP connection. | The bridge sees your address, not your sites; the exit sees the site's name, not you. |
| **Relay on this computer** | `evolve-relay`, Wisp v1 to plain TCP. Fastest; sites see your own address. | Only you. |
| **Community relay** | An `evolve-relay --public` that its operator announces on Nostr (`Find community relays`). | Its operator sees your address and the site names. |
| **Another relay** | Any Wisp v1 server you name (`wss://…`). | Its operator. |

In every route **TLS runs inside the engine** (rustls with the Mozilla root store), so neither a
relay nor a Tor exit can read or change pages, form fields, cookies or passwords on `https://`
sites. They see what any network hop sees: host names, timing and sizes. Plain `http://` pages
are not encrypted.

### The Tor route

The engine contains a Tor client: Arti's `tor-proto` (the Tor Project's Rust implementation)
through [webtor](https://github.com/ethereum/webtor-rs), vendored in `browser/vendor/` with the
changes listed there. On start it:

1. loads the relay list (consensus) from the snapshot webtor's CI commits every day, or from the
   copy bundled with the workbench (`web/browser-tor/`, refreshed at build time), skipping copies
   older than three days; if nothing fresh loads, it fetches the consensus through the bridge;
2. opens a WebSocket to the Snowflake bridge (`wss://snowflake.torproject.net/`, then the second
   bridge) and, inside it, the Tor link (Turbo → KCP → SMUX → TLS), checking the bridge's
   identity fingerprint;
3. builds three-hop circuits and opens one Tor stream per TCP connection. The exit resolves host
   names, so there are no DNS lookups outside Tor.

Circuits are **isolated by first-party site**, like Tor Browser: everything a site's pages load
shares that site's circuits, and two sites never share one. The engine starts connecting when the
panel opens; the toolbar button shows `Tor` with an amber dot until the first circuit is ready.

It uses Snowflake's direct WebSocket bridge rather than its WebRTC volunteer proxies: WebRTC is not
available in a Web Worker, the direct path was more reliable in testing, and it leaves the
volunteer proxies to people in censored countries, who depend on them.

Limits of the Tor route: it is slower than a direct connection (each circuit has three hops), many
sites challenge or block Tor exits (Cloudflare checks, Google, Reddit, some logins), and a site may
ask you to sign in again when a circuit changes. The consensus is read without checking the
directory authorities' signatures (webtor does not implement that yet). Whoever forges it chooses
the middle and exit relay of every circuit (the first hop is always the Snowflake bridge), so they
see which sites you visit and can read and change plain `http://` pages; `https://` content stays
protected by the engine's own TLS. The route is experimental and is not Tor Browser, so do not rely
on it for anonymity: the relay list is unchecked, and the engine names itself to every site
([below](#how-the-engine-identifies-itself)).

### Run your own relay

```sh
cargo build --release --manifest-path browser/relay/Cargo.toml
browser/relay/target/release/evolve-relay          # ws://127.0.0.1:8787/
```

Then choose **Relay on this computer** (or use Automatic on a locally served workbench). The relay
refuses private, loopback and link-local addresses (so pages cannot reach your local network),
ports other than 80 and 443, and WebSocket connections from pages other than the workbench
origins. Flags: `--listen`, `--allow-origin`, `--allow-port`, `--allow-private`, `--verbose`,
`--public`. See [browser/relay/README.md](../browser/relay/README.md), which also explains how to
join the community relay network with `--public --announce`.

A deployment can preset the default route in `web/browser-config.json`
(`{"relayUrl": "tor:"}`, `"auto"` or a `wss://` URL); the person's own choice wins.

## Using it with Pi

- The page is drawn on a canvas. Click, scroll and type as usual; text goes through a hidden
  field, so IME input and paste work. `<select>` menus open as panel menus.
- Ask the main chat to browse ("go to news.ycombinator.com and open the top story") or open
  Browser from Settings (for developers) and use it yourself. Pi reads the page as a numbered outline
  (`[4] textbox "Email" value=""`) and acts with the same pointer and keyboard events you produce,
  so page scripts see ordinary input. An overlay shows where Pi clicks.
- You and Pi can act at once. If you touch the page while Pi is working, Pi's next action is
  refused as stale ("You took over"), and Pi looks at the page again.
- **You log in; Pi never types passwords.** Password, one-time-code and card fields show as
  `(value hidden)` in Pi's outline, and Pi's typing tool refuses them. Pi asks you before clicks
  that buy, send, post, delete or change an account, before sending what it typed into a page
  (typing with submit, Enter, or clicking or choosing anything but a text field after typing; a
  search box on a site you named or let Pi open is the exception), and before opening an address that did not come from your messages,
  a search result or the page shown (it could carry data out). A page can still list addresses
  and lead Pi to open some of them, which tells that page's owner which ones were chosen; an
  address a page only repeats from Pi's own request does not count, but anyone can publish a page
  that lists addresses. Page text is treated as untrusted data.

## Cookies, storage and security

- Cookies follow browser rules: Secure, HttpOnly (hidden from page scripts, which cannot replace
  or expire them either), path and domain matching with the public suffix list, and SameSite (Lax
  when unspecified), so a site cannot make your logged-in requests to another site.
- `fetch()` and `XMLHttpRequest` enforce CORS (preflights included); cross-origin responses are
  readable only when the server allows it, and credentials need its explicit permission.
- Cookies and `localStorage` are saved in this browser's IndexedDB, on this device only, and come
  back after a reload. There is no profile sync.
- The engine has no access to the workbench page, your real browser's cookies or saved passwords.

HTML parsing uses scripting-enabled rules, including for `innerHTML`: markup inside `noscript`
stays inert. In particular, a site's no-JavaScript fallback stylesheet cannot hide its scripted
sign-in page. Dynamically inserted scripts with `async = false` download concurrently and run
in insertion order; ordinary async scripts can still run while those scripts wait.

Constructed `CSSStyleSheet` objects support `replaceSync`, `replace`, `insertRule`, `deleteRule`,
disabling, media conditions and adoption by a document or shadow root. Shared sheets update all
adopters. Rules are exposed as a live list of `CSSRule` objects with `cssText`; editing individual
rule declarations and a complete grouping-rule CSSOM are not implemented. Shadow-root adoption
uses the same light-DOM approximation as the rest of this engine.

## What works

Measured in Chrome on Linux (1280×900 panel), over the **Tor route** with nothing installed
(`tests/browser_tor_live_test.py`, two runs on 2026-11-14; Tor ready 1.6–2 s after the panel
opens):

| Site | Loaded over Tor | Requests |
|---|---|---|
| example.com | 3.9–5.6 s | 2 |
| Hacker News front page | 5.5–7.1 s | 6 |
| Wikipedia article (WebAssembly) | 10.9–12.3 s | 41–45 |
| Lobsters | 6–13 s | 33–38 |
| rust-lang.org | 15–41 s | 62 |
| GitHub repository page | 25–33 s | 52–58 |
| MDN (HTML reference) | 35 s | 172, 1 failed |

Through a relay on the same computer the same pages load 2–10 times faster:

| Site | Loaded through a local relay | Requests |
|---|---|---|
| example.com | 2.7 s | 2 |
| Hacker News front page | 2.6 s | 8 |
| Wikipedia article (WebAssembly), including its script-built Appearance panel | 3–4.5 s | 41–53 |
| Lobsters | 3.4–4.6 s | 86 |
| rust-lang.org | 3.3 s | 148 |
| MDN (HTML reference) | 3.1 s | 224 |
| GitHub repository page | first paint < 1 s after the HTML; scripts keep loading for ~15 s | 320 |

A login on a public practice site (the-internet.herokuapp.com) worked end to end, through a
local relay and again over Tor: the person typed the username and password into the canvas, Pi
was refused the password field, Pi clicked **Login**, and the session cookie carried through the
redirect to the secure area.

Diagnostics: setting `localStorage['evolve-browser-tor-log'] = '1'` logs the Tor client
(circuits, extends, streams) to the worker console, and `getBrowser().request('torStats')`
returns byte and frame counters for each Snowflake layer.

Tests: 20 engine tests (`cargo test --manifest-path browser/Cargo.toml --test engine`: scripts,
modules and import maps, DOM APIs, events, forms, timers, fetch, cookies, history, the select
menu, the agent sharing a page), 16 unit tests for HTTP, Wisp, cookie and CORS rules and the
snapshot, 29 relay tests (Wisp, limits, Nostr announcements with the BIP-340 vectors), 6 tests for
finding community relays (`tests/relay-directory.test.mjs`), `tests/browser_view_browser_test.py`,
which drives the real engine in Chrome through the relay with the agent and the person on the same
page, and `tests/browser_tor_live_test.py`, which loads real sites over the live Tor network.

`python3 -B tests/browser_google_live_test.py --runtime web --screens /tmp/google-ui` checks
Google's public sign-in page over Tor: visible canvas pixels and the response to clicking Next
with an empty identifier. It uses a temporary Chrome profile and never supplies account details.
Passing this test establishes UI compatibility, not authenticated sign-in or Google approval of
this client. Google can still reject an embedded browser or a Tor exit during authentication.
The modern Google page rendered and responded to empty-field validation in 17.2 seconds in the
2026-11-19 UTC run. No Google-specific CSS override or user-agent change was needed: the fixes
are the parser's scripting flag, ordered dynamic scripts and constructed stylesheets. That run
used the engine's earlier default user-agent, which carried a Chrome compatibility token; with
the current identity (below) Google may serve a different page, so results can differ.

**Google account authentication is currently unsupported in this panel.** A later nonempty
identifier test reproduced a stalled modern form. Google's basic form completed the identifier
request, but an owner-authorized real-account attempt returned “This browser or app may not be
secure” before a password prompt. No password or verification code was entered. This follows
Google's [supported-browser guidance](https://support.google.com/accounts/answer/7675428?hl=en).
The notice on ordinary Google sign-in and rejection pages offers **Open Google in new tab**.
It starts a separate sign-in in the visitor's regular browser, retaining only the service,
language and return destination. It does not copy panel session tokens or sign the panel in,
and it does not rewrite OAuth grant URLs or account challenges.

## How the engine identifies itself

The engine names itself and no other browser. The HTTP `User-Agent` header and
`navigator.userAgent` are the same string:

```text
Mozilla/5.0 (X11; Linux x86_64) EvolveBrowser/0.1.0
```

`Mozilla/5.0` and the platform token are the generic prefix nearly every browser sends; the
version is the `evolve-browser` crate's. There is no Chrome, Firefox, Safari or WebKit product
token, `navigator.vendor` is empty, and `navigator.userAgentData` lists one brand,
`EvolveBrowser`. There is no setting to change this, and the engine does not impersonate another
browser even where a site would then serve a fuller page (see [Limits](#limits)).

Other new engines add another browser's token for compatibility: as of December 2026
[Ladybird](https://github.com/LadybirdBrowser/ladybird/blob/8df0e61b479f5810d26fcb61f36eb08ad4debd3e/Libraries/LibWebCommon/Loader/UserAgent.h#L65-L88)
appends a Chrome/Safari token, and
[Servo](https://github.com/servo/servo/blob/881701241e8c35bb771c5a8ecd7954aef11a47e5/components/config/prefs.rs#L723-L755)
appends a Firefox token. The HTML standard's [`navigator.appVersion`](https://html.spec.whatwg.org/multipage/system-state.html#dom-navigator-appversion)
expects the `Mozilla/5.0 (` prefix, and its [`navigator.vendor`](https://html.spec.whatwg.org/multipage/system-state.html#dom-navigator-vendor)
allows only `""`, Apple's or Google's name, so the engine uses `""`.

`navigator.webdriver` is `true` on every page. The engine is built to be driven by an agent,
and the agent and the person share the same page, so it does not try to tell which of them is
acting at a given moment.

TLS is rustls with the Mozilla root store (`webpki-roots`), TLS 1.2/1.3, and certificate and
hostname verification always on; an in-memory handshake test checks that an untrusted
certificate is rejected. Only HTTP/1.1 is implemented, so `h2` is not advertised.

Google account sign-in is unsupported in this panel (above). Google's
[browser requirements](https://developers.googleblog.com/guidance-to-developers-affected-by-our-effort-to-block-less-secure-browsers-and-applications/)
ask that a browser identify itself clearly and not use another browser's user-agent; the engine
meets both. They also exclude embedded browsers and browsers with automation features, and this
panel is both. The engine makes no attempt to pass any service's automated-traffic checks.

## Native window (Linux, stage 1)

`browser/native` (crate `evolve-browser-native`) runs the same engine as a native program: one
window on Wayland (winit), frames painted on the CPU by the engine and shown with softbuffer, and
an address strip drawn with the engine's own text and painter in the system's dark or light
colours. There are no tabs yet. Keys: Ctrl+L or F6 for the address, Alt+Left and Alt+Right for
back and forward, F5 or Ctrl+R to reload, Ctrl+W or Ctrl+Q to close. On macOS the Ctrl keys
become Cmd (Cmd+L, Cmd+R, Cmd+W, Cmd+Q), back and forward are Cmd+[ and Cmd+], F6 and F5 work as
on Linux, and Ctrl keys reach the page.
Only the person drives it: there is no Pi in this window, and `--dump-text` only reads the page. It
identifies itself as the panel does ([above](#how-the-engine-identifies-itself)),
`navigator.webdriver` included.

**It is not yet for passwords or sign-ins.** Cookies stay in memory as plain values, a page that
takes over its renderer can still ask for other sites with their cookies (see below), and there is
no mixed-content blocking beyond HTTPS-only, no HSTS, no certificate revocation and no
post-quantum key exchange. On macOS pages run in this program with your user's rights. Use it for
reading.

### Renderer sandbox (Linux)

On Linux the window's pages run in a separate renderer process, started from the same program,
that locks itself down before it reads anything from the web. The window process (the broker)
keeps the network, TLS, the cookie jar and the screen. The renderer asks it for every request,
cookie and address over one Unix socket, and sends back frames and events. Before the first page
the renderer

- closes every descriptor it inherited past standard error and may open no new ones
  (`RLIMIT_NOFILE` 3), write no files and leave no core dump
- sets no_new_privs, is not dumpable (other programs of your user cannot read its memory or
  environment) and is killed when the broker goes
- applies a Landlock ruleset that grants none of the rights it handles. It handles every right
  that both the running kernel's Landlock version and this program know (up to ABI 10), so on a
  current kernel it cannot open, create or run files, bind or connect TCP and UDP ports or reach
  abstract Unix sockets outside its own domain. An older kernel handles fewer of these, the
  network rights only from ABI 4 and the Unix socket scope from ABI 6. seccomp refuses sockets
  on any kernel.
- installs a seccomp filter on all its threads that lets through 33 system calls on x86_64, some
  only with checked arguments. Memory must be private and never executable, futexes take no
  priority-inheritance operations, `madvise` only frees memory (other advice fails), `fcntl`
  only reads and sets descriptor flags and signals go only to itself. The arguments of `read`
  and `write` are not checked. The only descriptors it has are its socket, standard output
  (which goes nowhere) and the standard error pipe.
  Opening or looking up files fails with EACCES. Any other call ends the process, which covers
  sockets, starting programs or threads, ptrace and other processes, io_uring, terminal ioctls,
  shared and executable memory.

The broker checks the size of every message before it allocates, decodes it strictly and refuses
requests for schemes other than http, https, data and about, methods that are not HTTP tokens or are
CONNECT, TRACE or TRACK, header names that are not tokens and header values with line breaks or NUL.
It decides by itself whether a navigation is the one the person typed (the HTTPS-only exception) and
whether the person acted in the last second (Sec-Fetch-User). One input counts for one navigation,
and a held key's repeats do not count. A click is a press and a release, and each starts the second
again. A frame must have a size the broker asked for. Replies never carry `Set-Cookie` headers to
the renderer. Addresses the renderer reports are parsed and shown as the parser writes them, so
control characters in them appear as `%1B` and the like. Other text from the renderer reaches the
terminal and the window title with control and invisible characters shown as escapes such as `\x1b`
(see below).

The broker also bounds what a renderer can make it hold. A renderer may have 16 requests open at
once, of at most 40 MB together with request bodies of at most 16 MB, and one cookie or address
question unanswered. Replies are at most 64 MB each, the engine's limit, and a request stays open
until its reply is written to the renderer, so at most 16 replies wait for it. Besides replies, the
broker keeps at most 256 MB of answers and window input the renderer has not read yet. It checks the
size of each message from the renderer before reading it. While it handles one message, the next can
wait decoded and the one after that be read and decoded, about 108 MB at most (more only for frames
of a window larger than 4K in device pixels). The window keeps at most 16 MB of page events it has
not shown yet and drops the rest. Console messages, dialogs and errors past 100 a second are dropped
with a count on stderr, and so are frame and settled lines. These two limits drop messages and do
not end the renderer. A headless run takes one screenshot, scroll timing and text dump and ignores
any that come again or after the end of the run. The cookie jar keeps at most 180 cookies of 256 KB
together for each site (registrable domain) and 3000 cookies of 4 MB in all, and ignores a cookie
over 4096 bytes. To make room for a new cookie, a site over its cap loses its own least recently
used cookies, those without Secure first. A full jar loses cookies of the site that holds the most,
in the same order, counted by cookies or, when the jar is full by size, by size in steps of 4 KB.
So a site with few cookies keeps them while other sites fill the jar. Among the sites that hold the
most, a cookie a script sets pushes out HttpOnly cookies last, and one from a page on plain HTTP
pushes out Secure cookies last. A cookie a script sets never pushes out an HttpOnly cookie of its
own site, and a cookie from a page on plain HTTP never pushes out a Secure one of its own site.
When nothing else of that site can go, the cookie is refused. If it was to replace a cookie of the
same name, domain and path, that cookie is gone all the same. Other sites filling the jar never
make it refuse a cookie. In the worst case one renderer can make the broker hold under 2 GB. That
is an estimate from the code, not a measurement. Readings of the code so far give about 1.5 to 1.9
GB, and most of it is 16 replies of 64 MB with their addresses, arriving from the network or
waiting for the renderer. A renderer that sends
what no honest one would, crashes, is stopped by the sandbox or goes past one of the limits that end
it is ended and replaced by a new one with the stopped page, and the window keeps running. A
renderer is replaced at most 3 times in a row: when a fourth ends with no page the person asked for
settling in between, no new one starts until the person opens an address.

The first line on stderr says what happened, for example `sandbox on, renderer 1 (pid 4242)
locked down with no_new_privs, seccomp and Landlock ABI 10`. When seccomp, no_new_privs or the
descriptor limits cannot be applied, the renderer exits after saying so, no page is loaded and
the window title says the sandbox failed. Without Landlock (an older kernel, or Landlock turned
off) pages load with the other layers and the line and title say partly sandboxed.
`--no-sandbox` turns it off for development, and the line and title say so. When a renderer
cannot be started at all the title says so. On macOS the line and title say pages are not
sandboxed.

What it does not stop yet. A page that takes over its renderer can ask the broker for any public
address with that site's cookies and read the replies, name any page as the one that started a
request, read the cookies scripts may read for any site, set cookies for any site (not HttpOnly
ones, and it cannot replace those) and report a false address or title. Any page, taken over or
not, can still push another site's cookies out of the jar, HttpOnly and Secure ones included, by
loading from so many sites whose servers set cookies that none of them holds more than that site.
A site that holds k cookies starts to lose them once about 3000 / k sites holding as many have set
theirs, so about 3000 sites of one cookie reach a site with one, and 16 full sites of 180 reach a
site at that cap. By size, about 1050 sites that each set one cookie of just under 4 KB reach a
site whose cookies come to less than 4 KB. Flooding cookies without Secure can take a site whose
cookies are Secure down to its last cookie, but not that one. Each name under a suffix
on the public suffix list, such as a hosting service's, is a site of its own, so a determined page
can do this. A page that takes over its renderer can do the same without any server, by setting
cookies for about 3000 hosts of different sites itself. That way it can push out every cookie of
another site except one HttpOnly cookie, if that site has one. The renderer stays for the window's later pages, typed addresses included, so a page
that takes it over sees and controls every page opened in that window after it, until that
renderer ends. It can use as much CPU and memory in its own process as your user may, since no
limit is set on it yet, and make the broker hold the memory above for as long as it runs. Nothing
ends a renderer for what it leaves unread within those limits, and no time limit applies yet. A
page's script, taken over or not, can still set a cookie with the name of an HttpOnly cookie on a
path outside that cookie's path, for example `/` for an
HttpOnly cookie on `/app`: requests under `/app` list the HttpOnly cookie first, and requests
elsewhere carry only the page's cookie. A server on another host of the same site can still set
a cookie of the same name for the whole site, as in other browsers. System fonts are out of its
reach, so SVG text that needs them is not drawn.

What is tested. `browser/native/tests/sandbox.rs` starts the real program and checks with the
kernel: each layer on its own and all together, with a control run without the sandbox; the two
fail-closed gates (the renderer exits, and the broker loads no page) each on its own, with a
debug-only option that makes a renderer leave seccomp out; and the broker against renderers that
send hostile or malformed messages, crash, flood it with requests, questions or status lines, or
send headless results again. Landlock checks that need a newer kernel than the one running are
skipped. The broker's message checks, caps and rate limits have unit tests in
`browser/native/src/broker.rs` and `ipc.rs` that use in-memory channels and a stand-in process, not
a real renderer, and the cookie rules have unit tests in `browser/src/net/client.rs`. The window is
not opened in tests, and the memory estimate and the macOS build are not tested here.

The network route is direct: TCP from this computer, the engine's rustls TLS (ring provider,
Mozilla roots) and HTTP/1.1. Every connection resolves the host again and connects only to an
address that passes the relay's policy (`browser/relay/src/policy.rs`) and is not one of this
computer's own addresses, so pages cannot reach loopback, private, link-local or carrier-grade
NAT addresses, also not through DNS rebinding. Other devices on the local network that have
global IPv6 addresses, and the router's public address reached back through its own NAT, look
public and are not refused; there only certificate validation keeps their content from pages.
Ports on the Fetch standard's bad-port list (mail, SSH and the like) are refused. When a request fails, page scripts only learn "Failed to fetch";
the reason goes to the shell's log and its own error page.

HTTPS-only is on: plain `http://` requests are upgraded to `https://`, or refused when they name
a port. A failed page shows the `https://` address when the request was upgraded, and the original
address when it was refused. The one exception is an `http://` address the person types into the
strip (pressing Enter on the address it already shows reloads instead). That origin (scheme, host
and port) may then use plain http until the program ends, for the person's reload, back and
forward, and for its own pages' requests, links, forms and history moves within the same origin.
Pages from any other origin, which includes every https page, never get plain http, not even by a
link, form or `history.back()` to that origin. The strip shows an amber frame with a warning mark
while an `http://` page is open.

```sh
cd browser
cargo build -p evolve-browser-native
target/debug/evolve-browser-native https://en.wikipedia.org/wiki/WebAssembly
target/debug/evolve-browser-native --headless https://news.ycombinator.com/ --dump-text   # agents
target/debug/evolve-browser-native --help
cargo test --workspace          # engine, shell and the native route's loopback tests (src/native_tests.rs)
```

Stderr gets one line per repaint with its time (style, layout and painting) and one per window
present. `--headless` loads a page without a window; `--dump-text` then prints the agent text
snapshot (`src/agent.rs`), `--screenshot` saves the engine's frame as PNG (exit status 1 when it has none) and `--no-js` runs
pages without JavaScript. `browser/native/measure.py` compares memory with Firefox; the results
are in `browser/native/MEMORY.md`.

Page text the program prints (console messages, dialogs, errors and panic messages on stderr,
and the title, address and text of `--dump-text` on stdout) shows control characters, format
characters such as bidi controls and zero-width spaces, line separators, invisible fillers and
backslashes as escapes such as `\x1b`, `\u{200b}` or `\\`, so a page cannot send the terminal
commands. Each console message, dialog and error keeps at most its first 2000 bytes of text and
stays on one line of stderr. The text of `--dump-text` keeps its line breaks, so a page can put lines on stdout that
look like the program's output, a `settled` line for example. Tools must not parse the dump as
log lines. Its first line is the title, the second the address and the third is empty. Everything
after that is page text.

## Limits

- **JavaScript is interpreted.** Boa has no JIT, so script-heavy apps are slow and some large
  bundles hit Boa bugs: GitHub's React-rendered file list and some of MDN's custom elements do not
  appear. Server-rendered pages work best.
- **Heavy script apps can wedge the engine.** After a GitHub repository page, the next navigation
  may not finish, or the engine may stop with a stack overflow; the panel then restarts the engine
  (cookies and storage survive). Reload or navigate again.
- **Missing web APIs:** canvas 2D and WebGL, audio and video playback, Web Workers, page
  WebSockets, IndexedDB, Service Workers and WebAuthn. Shadow DOM is approximated in the light
  DOM. Embedded-frame scripts do not run, and `iframe.contentWindow` is not implemented.
  `Intl` is a small built-in subset (no ICU data).
- **HTTP/1.1 only**, six connections per host, with stylesheets and documents first. Pages with
  hundreds of scripts load slowly, more so over Tor, where each connection is a Tor stream with
  its own TLS handshake; HTTP/2 would help.
- **Sign-in limits:** sites that screen automated traffic (Google, Cloudflare challenges, Reddit)
  may not accept this engine or a Tor exit or relay address, and the engine makes no attempt to
  pass such checks. Passkeys and your real browser's password manager do not reach pages inside
  the engine.
- **Unrecognized browser:** because the user-agent names only EvolveBrowser, some sites serve a
  basic page or say the browser is unsupported.
- **Rendering:** Blitz 0.3 is a beta. Some whitespace between inline elements collapses, icon
  spacing in flex layouts can differ, and there is no printing.
- **Size:** the engine is 21.0 MB of WebAssembly after `wasm-opt`, plus 8.6 MB of fonts, both
  downloaded once.

## Build and test

```sh
node tools/build_workbench.mjs --browser-only     # engine → web/browser-pkg, fonts → web/browser-fonts
EVOLVE_SKIP_BROWSER=1 node tools/build_workbench.mjs   # everything else, without the slow browser build
cargo test --manifest-path browser/Cargo.toml     # engine and unit tests (native)
cargo test --manifest-path browser/relay/Cargo.toml
npm test
python3 tests/browser_view_browser_test.py --runtime web
python3 tests/browser_tor_live_test.py --runtime web   # real pages through the live Tor network
node --test tests/relay-directory.test.mjs            # Nostr announcements, BIP-340 vectors
cargo run --manifest-path browser/Cargo.toml --example render -- https://site/ saved-dir/ out.png
```

Hosting the workbench needs `https://raw.githubusercontent.com wss:` (Tor's consensus snapshot, the
Snowflake bridge, Nostr and community relays) and `ws://127.0.0.1:* ws://localhost:*` (a relay on
the visitor's computer) in the content security policy's `connect-src`.
