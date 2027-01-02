//! End-to-end engine tests against an in-memory site: parsing, CSS, layout, painting,
//! JavaScript, events, forms, timers, fetch, cookies and modules.

use evolve_browser::testing::Harness;

fn h() -> Harness {
    Harness::new()
}

#[test]
fn identifies_itself_as_evolve_browser_and_names_no_other_browser() {
    use evolve_browser::identity::USER_AGENT;
    assert!(USER_AGENT.starts_with("Mozilla/5.0 (X11; Linux x86_64) EvolveBrowser/"), "{USER_AGENT}");
    for other in ["Chrome", "Chromium", "Firefox", "Safari", "AppleWebKit", "Gecko", "Edg", "OPR"] {
        assert!(!USER_AGENT.contains(other), "{USER_AGENT} names {other}");
    }
    let mut t = h();
    t.site.add("https://a.test/", "text/html", "<script>window.initialUA = navigator.userAgent</script>");
    t.site.add("https://b.test/", "text/html", "<p>another origin</p>");
    t.open("https://a.test/");
    let expected = serde_json::to_string(USER_AGENT).unwrap();
    assert_eq!(t.eval("initialUA"), expected);
    t.open("https://b.test/");
    assert_eq!(t.eval("navigator.userAgent"), expected);
    assert_eq!(t.eval("'Mozilla/' + navigator.appVersion === navigator.userAgent"), "true");
    assert_eq!(t.eval("navigator.vendor"), "\"\"");
    assert_eq!(t.eval("navigator.userAgentData.brands.map(b => b.brand).join()"), "\"EvolveBrowser\"");
    // An agent can drive any page, so pages are always told so.
    assert_eq!(t.eval("navigator.webdriver"), "true");
}

#[test]
fn renders_a_styled_page() {
    let mut t = h();
    t.site.add("https://a.test/", "text/html", "<!doctype html><title>Hello</title><style>body{background:#204080;margin:0} h1{color:white}</style><h1>Hi there</h1>");
    t.open("https://a.test/");
    let (w, hgt) = t.engine.frame_size();
    assert_eq!((w, hgt), (800, 600));
    let frame = t.engine.take_frame().expect("a frame").to_vec();
    // Background color fills the viewport
    let px = &frame[(500 * 800 + 400) * 4..][..4];
    assert_eq!(&px[..3], &[0x20, 0x40, 0x80], "background pixel {px:?}");
    // Some white text pixels near the top
    let white = frame.chunks(4).take(800 * 60).filter(|p| p[0] > 200 && p[1] > 200 && p[2] > 200).count();
    assert!(white > 50, "expected heading text, found {white} white pixels");
    assert!(t.events.iter().any(|e| matches!(e, evolve_browser::host::OutEvent::Title { title } if title == "Hello")));
}

#[test]
fn noscript_fallbacks_are_inert_in_documents_and_html_fragments() {
    let mut t = h();
    t.site.add("https://a.test/", "text/html", r#"<!doctype html><head>
      <noscript><style>body { opacity: 0; }</style><link rel=stylesheet href=/fallback.css></noscript>
      </head><body><p>Visible sign-in page</p><div id=host></div>
      <noscript><script>window.fallbackRan = true</script><img src=/fallback.png></noscript>
      <script>window.scriptRan = true</script></body>"#);
    t.open("https://a.test/");
    assert_eq!(t.eval("getComputedStyle(document.body).opacity"), "\"1\"");
    assert_eq!(t.eval("scriptRan && !window.fallbackRan"), "true");
    assert_eq!(t.eval("document.querySelectorAll('noscript style, noscript img, noscript script').length"), "0");
    assert!(!t.site.requests.borrow().iter().any(|r| r.url.path().starts_with("/fallback")));
    t.eval("document.getElementById('host').innerHTML = '<noscript><style>body { opacity: 0; }</style></noscript>'");
    assert_eq!(t.eval("getComputedStyle(document.body).opacity"), "\"1\"");
    assert_eq!(t.eval("document.querySelectorAll('noscript style').length"), "0");
}

#[test]
fn runs_scripts_in_order_and_mutates_the_dom() {
    let mut t = h();
    t.site.add("https://a.test/", "text/html", r#"<p id=out>start</p>
      <script>window.log = ['inline1'];</script>
      <script src="/a.js"></script>
      <script defer src="/d.js"></script>
      <script>log.push('inline2'); document.getElementById('out').textContent = 'changed';
        document.addEventListener('DOMContentLoaded', () => log.push('dcl'));
        window.addEventListener('load', () => log.push('load'));</script>"#);
    t.site.add("https://a.test/a.js", "text/javascript", "log.push('external')");
    t.site.add("https://a.test/d.js", "text/javascript", "log.push('deferred')");
    t.open("https://a.test/");
    assert_eq!(t.eval("log.join(',')"), "\"inline1,external,inline2,deferred,dcl,load\"");
    assert_eq!(t.eval("document.querySelector('#out').textContent"), "\"changed\"");
    assert_eq!(t.eval("document.readyState"), "\"complete\"");
}

#[test]
fn dom_apis_behave_like_a_browser() {
    let mut t = h();
    t.site.add("https://a.test/", "text/html", "<div id=root class='a b'><span>one</span><span>two</span></div>");
    t.open("https://a.test/");
    let checks = [
        ("document.querySelectorAll('span').length", "2"),
        ("document.getElementById('root').classList.contains('b')", "true"),
        ("(() => { const d = document.createElement('div'); d.id = 'new'; d.innerHTML = '<b>bold</b>'; document.body.appendChild(d); return document.querySelector('#new b').textContent })()", "\"bold\""),
        ("document.getElementById('root').children[1].previousElementSibling.textContent", "\"one\""),
        ("(() => { const r = document.getElementById('root'); r.dataset.fooBar = 'x'; return r.getAttribute('data-foo-bar') })()", "\"x\""),
        ("(() => { const r = document.getElementById('root'); r.style.color = 'red'; return r.style.color })()", "\"red\""),
        ("getComputedStyle(document.getElementById('root')).display", "\"block\""),
        ("document.getElementById('root').getBoundingClientRect().width > 100", "true"),
        ("document.body.contains(document.querySelector('span'))", "true"),
        ("(() => { const f = document.createDocumentFragment(); f.append('a', document.createElement('i')); document.body.append(f); return document.body.lastChild.nodeName })()", "\"I\""),
        ("new URL('../x?y=1#z', 'https://a.test/p/q').href", "\"https://a.test/x?y=1#z\""),
        ("new URLSearchParams('a=1&b=two%20words').get('b')", "\"two words\""),
        ("btoa('hello') + atob('aGk=')", "\"aGVsbG8=hi\""),
        ("typeof crypto.randomUUID()", "\"string\""),
        ("(() => { localStorage.setItem('k', 'v'); return localStorage.getItem('k') })()", "\"v\""),
        ("location.hostname", "\"a.test\""),
        ("navigator.userAgent.includes('EvolveBrowser')", "true"),
        ("matchMedia('(min-width: 600px)').matches", "true"),
        ("document.querySelector('span') instanceof HTMLSpanElement && document.body instanceof HTMLElement", "true"),
        ("new Intl.NumberFormat('en-US').format(1234567.891)", "\"1,234,567.891\""),
        ("new TextDecoder().decode(new TextEncoder().encode('héllo'))", "\"héllo\""),
    ];
    for (code, want) in checks {
        assert_eq!(t.eval(code), want, "{code}");
    }
}

#[test]
fn constructed_stylesheets_update_rendered_layout_and_live_rule_lists() {
    let mut t = h();
    t.site.add("https://a.test/", "text/html", "<style>#box { width: 10px; height: 10px; }</style><div id=box></div>");
    t.open("https://a.test/");
    t.eval("window.sheet = new CSSStyleSheet(); window.rules = sheet.cssRules; sheet.replaceSync('#box { width: 123px; }'); document.adoptedStyleSheets = [sheet]");
    assert_eq!(t.eval("document.getElementById('box').getBoundingClientRect().width"), "123");
    assert_eq!(t.eval("rules.length === 1 && rules[0] instanceof CSSRule && rules[0].parentStyleSheet === sheet"), "true");
    assert_eq!(t.eval("document.styleSheets.length"), "1");
    t.eval("sheet.insertRule('#box { height: 45px; }', 1)");
    assert_eq!(t.eval("document.getElementById('box').getBoundingClientRect().height"), "45");
    assert_eq!(t.eval("rules.length"), "2");
    t.eval("sheet.deleteRule(1); sheet.replace('#box { width: 88px; }').then(s => window.replaced = s === sheet)");
    assert_eq!(t.eval("replaced"), "true");
    assert_eq!(t.eval("document.getElementById('box').getBoundingClientRect().width"), "88");
    t.eval("sheet.disabled = true");
    assert_eq!(t.eval("document.getElementById('box').getBoundingClientRect().width"), "10");
    t.eval("sheet.disabled = false");
    assert_eq!(t.eval("document.getElementById('box').getBoundingClientRect().width"), "88");
    t.eval("document.adoptedStyleSheets.pop()");
    assert_eq!(t.eval("document.getElementById('box').getBoundingClientRect().width"), "10");
}

#[test]
fn constructed_stylesheets_handle_css_boundaries_and_atomic_adoption() {
    let mut t = h();
    t.site.add("https://a.test/", "text/html", "<div id=host></div>");
    t.open("https://a.test/");
    t.eval(r#"window.sheet = new CSSStyleSheet(); sheet.replaceSync('/* heading */ @import "skip.css"; @media screen { p { color: red; } } p::before { content: "};{"; }'); window.rules = sheet.cssRules"#);
    assert_eq!(t.eval("rules.length"), "2");
    assert_eq!(t.eval("(() => { try { sheet.insertRule('p{} q{}'); } catch (e) { return e.name; } })()"), "\"SyntaxError\"");
    assert_eq!(t.eval("(() => { try { sheet.insertRule('@import \"x.css\";'); } catch (e) { return e.name; } })()"), "\"SyntaxError\"");
    assert_eq!(t.eval("(() => { try { sheet.deleteRule(2); } catch (e) { return e.name; } })()"), "\"IndexSizeError\"");
    t.eval("document.adoptedStyleSheets.push(sheet); window.shadow = document.getElementById('host').attachShadow({mode:'open'}); shadow.adoptedStyleSheets = [sheet]");
    assert_eq!(t.eval("document.adoptedStyleSheets[0] === sheet && shadow.adoptedStyleSheets[0] === sheet"), "true");
    assert_eq!(t.eval("(() => { try { document.adoptedStyleSheets = [sheet, {}]; } catch (e) { return e.name; } })()"), "\"NotAllowedError\"");
    assert_eq!(t.eval("document.adoptedStyleSheets.length"), "1");
    assert_eq!(t.eval("(() => { try { document.adoptedStyleSheets.push({}); } catch (e) { return e.name; } })()"), "\"NotAllowedError\"");
    assert_eq!(t.eval("document.adoptedStyleSheets.length"), "1");
}

#[test]
fn dynamic_async_false_scripts_wait_for_dependencies_but_async_scripts_do_not() {
    use evolve_browser::{host::{self, Loader}, net::{FetchRequest, FetchResponse}, testing::SiteLoader};
    use std::{cell::RefCell, rc::Rc};
    type Completion = Box<dyn FnOnce(Result<FetchResponse, String>)>;
    struct Delayed {
        site: SiteLoader,
        pending: RefCell<Option<(FetchRequest, Completion)>>,
    }
    impl Loader for Delayed {
        fn fetch(&self, req: FetchRequest, done: Completion) {
            if req.url.path() == "/slow.js" { *self.pending.borrow_mut() = Some((req, done)); }
            else { self.site.fetch(req, done); }
        }
        fn script_cookies(&self, url: &url::Url) -> String { self.site.script_cookies(url) }
        fn set_script_cookie(&self, url: &url::Url, value: &str) { self.site.set_script_cookie(url, value); }
    }
    let mut t = h();
    t.site.add("https://a.test/", "text/html", r#"<script>
      window.order = []; window.defaults = document.createElement('script').async;
      for (const [src, ordered] of [['/slow.js', true], ['/dependent.js', true], ['/async.js', false]]) {
        const s = document.createElement('script'); s.src = src;
        if (ordered) s.async = false;
        document.head.appendChild(s);
      }
    </script>"#);
    t.site.add("https://a.test/slow.js", "text/javascript", "window.Dependency = function() {}; order.push('first')");
    t.site.add("https://a.test/dependent.js", "text/javascript", "new Dependency(); order.push('second')");
    t.site.add("https://a.test/async.js", "text/javascript", "order.push('async')");
    let loader = Rc::new(Delayed { site: SiteLoader(t.site.clone()), pending: RefCell::new(None) });
    host::LOADER.with(|l| *l.borrow_mut() = Some(loader.clone()));
    t.open("https://a.test/");
    assert_eq!(t.eval("defaults"), "true");
    assert_eq!(t.eval("document.querySelector('script').async"), "false");
    assert_eq!(t.eval("order.join(',')"), "\"async\"");
    let (req, done) = loader.pending.borrow_mut().take().unwrap();
    loader.site.fetch(req, done);
    t.settle();
    assert_eq!(t.eval("order.join(',')"), "\"async,first,second\"");
    assert!(!t.console().iter().any(|s| s.contains("ReferenceError")), "{:?}", t.console());
}

#[test]
fn clicks_reach_listeners_and_inline_handlers() {
    let mut t = h();
    t.site.add("https://a.test/", "text/html", r#"<style>button{width:200px;height:60px;display:block}</style>
      <button id=b onclick="this.dataset.inline = 'yes'">Press</button><p id=o></p>
      <script>let n = 0; document.getElementById('b').addEventListener('click', e => { n++; document.getElementById('o').textContent = 'clicked ' + n + ' ' + e.isTrusted; });</script>"#);
    t.open("https://a.test/");
    let r: Vec<f64> = serde_json::from_str(&t.eval("JSON.stringify((() => { const r = document.getElementById('b').getBoundingClientRect(); return [r.x, r.y, r.width, r.height] })())").trim_matches('"').replace("\\\"", "\"")).unwrap_or_default();
    let (x, y) = if r.len() == 4 { ((r[0] + r[2] / 2.0) as f32, (r[1] + r[3] / 2.0) as f32) } else { (100.0, 30.0) };
    t.engine.pointer("move", x, y, 0, 0, 0);
    t.engine.pointer("down", x, y, 0, 1, 0);
    t.engine.pointer("up", x, y, 0, 0, 0);
    t.settle();
    assert_eq!(t.eval("document.getElementById('o').textContent"), "\"clicked 1 true\"");
    assert_eq!(t.eval("document.getElementById('b').dataset.inline"), "\"yes\"");
}

#[test]
fn wheel_and_agent_scroll_use_dom_signs() {
    let mut t = h();
    t.site.add("https://a.test/", "text/html", r#"<div style="height:5000px">tall</div>
      <script>document.addEventListener('wheel', e => { document.title = 'deltaY ' + e.deltaY; });</script>"#);
    t.open("https://a.test/");
    t.engine.wheel(100.0, 100.0, 0.0, 120.0, 0, 0);
    t.settle();
    assert_eq!(t.engine.snapshot(100)["scrollY"].as_f64(), Some(120.0));
    assert_eq!(t.eval("document.title"), "\"deltaY 120\"");
    assert_eq!(t.engine.agent_scroll(-50.0)["scrollY"].as_f64(), Some(70.0));
}

#[test]
fn timers_promises_and_animation_frames_run() {
    let mut t = h();
    t.site.add("https://a.test/", "text/html", r#"<script>
      window.seen = [];
      setTimeout(() => seen.push('timeout'), 20);
      Promise.resolve().then(() => seen.push('micro'));
      requestAnimationFrame(() => seen.push('raf'));
      const id = setInterval(() => { seen.push('tick'); if (seen.filter(s => s === 'tick').length === 2) clearInterval(id); }, 5);
      (async () => { await new Promise(r => setTimeout(r, 30)); seen.push('async'); })();
    </script>"#);
    t.open("https://a.test/");
    let seen = t.eval("seen.slice().sort().join(',')");
    assert_eq!(seen, "\"async,micro,raf,tick,tick,timeout\"");
}

#[test]
fn fetch_and_xhr_with_cors_rules() {
    let mut t = h();
    t.site.add("https://a.test/", "text/html", "<p id=o></p>");
    t.site.add("https://a.test/data.json", "application/json", r#"{"name":"evolve"}"#);
    t.site.add("https://other.test/secret", "application/json", r#"{"secret":1}"#);
    t.site.add_with("https://open.test/public", 200, "application/json", r#"{"open":true}"#, &[("Access-Control-Allow-Origin", "*")]);
    t.open("https://a.test/");
    t.eval("fetch('/data.json').then(r => r.json()).then(j => { document.getElementById('o').textContent = j.name })");
    assert_eq!(t.eval("document.getElementById('o').textContent"), "\"evolve\"");
    t.eval("window.x = ''; const q = new XMLHttpRequest(); q.open('GET', '/data.json'); q.onload = () => { x = q.status + ':' + JSON.parse(q.responseText).name }; q.send()");
    assert_eq!(t.eval("x"), "\"200:evolve\"");
    // Cross-origin without CORS headers is blocked; with ACAO it's readable.
    t.eval("window.c1 = ''; fetch('https://other.test/secret').then(() => c1 = 'read', e => c1 = 'blocked')");
    // (The in-memory loader doesn't enforce CORS; the rustls client does. Here we only check the
    // request was made in CORS mode without credentials.)
    let req = t.site.requests.borrow().iter().find(|r| r.url.as_str() == "https://other.test/secret").cloned().unwrap();
    assert_eq!(req.mode, evolve_browser::net::Mode::Cors);
    assert_eq!(req.credentials, evolve_browser::net::Credentials::SameOrigin);
}

#[test]
fn event_handler_properties_run_once_per_event() {
    let mut t = h();
    t.site.add("https://a.test/", "text/html", "<p>hi</p>");
    t.site.add("https://a.test/data.json", "application/json", "{}");
    t.open("https://a.test/");
    t.eval(
        "window.n = {}; const count = k => () => { n[k] = (n[k] || 0) + 1 }; \
         const q = new XMLHttpRequest(); q.open('GET', '/data.json'); \
         for (const e of ['readystatechange', 'loadstart', 'progress', 'load', 'loadend']) q['on' + e] = count('xhr ' + e); q.send(); \
         const ws = new WebSocket('wss://a.test/'); ws.onerror = count('ws error'); ws.onclose = count('ws close'); \
         const a = new AbortController(); a.signal.onabort = count('abort'); a.abort(); \
         const c = new MessageChannel(); c.port2.onmessage = count('message'); c.port1.postMessage(1); \
         matchMedia('(min-width: 600px)').onchange = count('change')",
    );
    t.engine.resize(500, 600, 1.0);
    t.settle();
    // readystatechange fires for HEADERS_RECEIVED, LOADING and DONE.
    assert_eq!(
        t.eval("Object.entries(n).sort().join(' ')"),
        "\"abort,1 change,1 message,1 ws close,1 ws error,1 xhr load,1 xhr loadend,1 xhr loadstart,1 xhr progress,1 xhr readystatechange,3\""
    );
}

#[test]
fn a_link_clicked_while_another_navigation_is_pending_wins() {
    let mut t = h();
    t.site.add("https://a.test/", "text/html", "<a id=l href=/c>c</a>");
    t.site.add("https://a.test/b", "text/html", "<p>b");
    t.site.add("https://a.test/c", "text/html", "<p>c");
    t.open("https://a.test/");
    // The answer for /b is already queued when the link is clicked on the page still shown.
    t.engine.navigate_typed("https://a.test/b");
    t.engine.evaluate("document.getElementById('l').click()");
    t.settle();
    assert_eq!(t.eval("location.href"), "\"https://a.test/c\"");
    assert_eq!(t.engine.dropped_navigations, 0);
}

#[test]
fn cookies_from_responses_and_script() {
    let mut t = h();
    t.site.add_with("https://a.test/", 200, "text/html", "<p>hi</p>", &[("Set-Cookie", "session=abc; HttpOnly; Path=/"), ("Set-Cookie", "theme=dark; Path=/")]);
    t.open("https://a.test/");
    assert_eq!(t.eval("document.cookie"), "\"theme=dark\"");
    t.eval("document.cookie = 'lang=en; path=/'");
    let c = t.eval("document.cookie");
    assert!(c.contains("theme=dark") && c.contains("lang=en") && !c.contains("session"), "{c}");
}

#[test]
fn forms_submit_with_script_interception() {
    let mut t = h();
    t.site.add("https://a.test/login", "text/html", r#"<style>input,button{display:block;width:200px;height:30px}</style>
      <form id=f method=post action="/session"><input name=user id=u><input type=password name=pass id=p><button id=go>Log in</button></form>
      <script>window.submits = 0; document.getElementById('f').addEventListener('submit', e => { submits++; if (!window.allow) e.preventDefault(); });</script>"#);
    t.site.add("https://a.test/session", "text/html", "<title>Welcome</title><p>Logged in</p>");
    t.open("https://a.test/login");
    t.eval("document.getElementById('u').value = 'anthony'; document.getElementById('p').value = 'hunter2'");
    t.eval("document.getElementById('go').click()");
    assert_eq!(t.eval("submits"), "1");
    assert!(!t.site.requests.borrow().iter().any(|r| r.url.path() == "/session"), "prevented submit must not navigate");
    t.eval("window.allow = true; document.getElementById('go').click()");
    t.settle();
    let post = t.site.requests.borrow().iter().find(|r| r.url.path() == "/session").cloned().expect("POST sent");
    assert_eq!(post.method, "POST");
    assert_eq!(String::from_utf8_lossy(&post.body), "user=anthony&pass=hunter2");
    assert_eq!(t.eval("document.title"), "\"Welcome\"");
}

#[test]
fn dynamic_scripts_and_modules_load() {
    let mut t = h();
    t.site.add("https://a.test/", "text/html", r#"<script type=importmap>{"imports":{"lib":"/lib.js"}}</script>
      <script type=module>import { greet } from 'lib'; import two from './two.js'; window.mod = greet() + two;</script>
      <script>const s = document.createElement('script'); s.src = '/dyn.js'; s.onload = () => window.dynLoaded = true; document.head.appendChild(s);</script>"#);
    t.site.add("https://a.test/lib.js", "text/javascript", "export function greet() { return 'hi' }");
    t.site.add("https://a.test/two.js", "text/javascript", "export default 2");
    t.site.add("https://a.test/dyn.js", "text/javascript", "window.dyn = 'ran'");
    t.open("https://a.test/");
    assert_eq!(t.eval("window.mod"), "\"hi2\"", "console: {:?}", t.console());
    assert_eq!(t.eval("window.dyn + ',' + window.dynLoaded"), "\"ran,true\"");
}

#[test]
fn history_and_fragments() {
    let mut t = h();
    t.site.add("https://a.test/one", "text/html", "<a id=l href='/two'>two</a>");
    t.site.add("https://a.test/two", "text/html", "<title>Two</title><div style='height:3000px'></div><p id=end>end</p>");
    t.open("https://a.test/one");
    t.eval("document.getElementById('l').click()");
    t.settle();
    assert_eq!(t.eval("location.pathname"), "\"/two\"");
    t.eval("history.pushState({n:1}, '', '/two?x=1')");
    assert_eq!(t.eval("location.search"), "\"?x=1\"");
    t.eval("window.pops = 0; addEventListener('popstate', () => pops++); history.back()");
    t.settle();
    assert_eq!(t.eval("location.search + ':' + pops"), "\":1\"");
    t.engine.back();
    t.settle();
    assert_eq!(t.eval("location.pathname"), "\"/one\"");
}

#[test]
fn console_errors_are_reported_not_fatal() {
    let mut t = h();
    t.site.add("https://a.test/", "text/html", "<script>throw new Error('boom')</script><script>window.after = 1; console.log('still', {a: 1})</script>");
    t.open("https://a.test/");
    assert_eq!(t.eval("after"), "1");
    let console = t.console();
    assert!(console.iter().any(|l| l.contains("boom")), "{console:?}");
    assert!(console.iter().any(|l| l.contains("still {a: 1}")), "{console:?}");
}

#[test]
fn agent_snapshot_and_actions_share_the_page() {
    let mut t = h();
    t.site.add("https://a.test/login", "text/html", r#"<title>Sign in</title><style>input,button{display:block;width:240px;height:30px;margin:6px}</style>
      <h1>Sign in</h1><form method=post action="/session"><label>Email <input name=email></label><label>Password <input type=password name=pw></label>
      <select name=plan><option value=free>Free</option><option value=pro>Pro</option></select><button>Continue</button></form>"#);
    t.site.add("https://a.test/session", "text/html", "<title>Done</title><p>ok</p>");
    t.open("https://a.test/login");
    let snap = t.engine.snapshot(4000);
    let text = snap["text"].as_str().unwrap().to_string();
    assert!(text.contains("Sign in"), "{text}");
    let find = |needle: &str| -> usize {
        let line = text.split('[').find(|seg| seg.to_lowercase().contains(needle)).unwrap_or_else(|| panic!("{needle} in {text}"));
        line.split(']').next().unwrap().parse().unwrap()
    };
    let email = find("email");
    let pw = find("password");
    let plan = find("combobox");
    assert!(!text.contains("hunter"), "{text}");
    let r = t.engine.agent_type(email, "me@example.com", false);
    assert_eq!(r["ok"], true, "{r}");
    t.settle();
    assert_eq!(t.eval("document.querySelector('[name=email]').value"), "\"me@example.com\"");
    let r = t.engine.agent_type(pw, "secret", false);
    assert_eq!(r["error"], "password", "{r}");
    // The person types the password themselves; the agent's old refs are now stale.
    t.eval("document.querySelector('[name=pw]').focus()");
    t.engine.ime_commit("hunter2");
    t.settle();
    let r = t.engine.agent_select(plan, "pro");
    assert_eq!(r["error"], "stale", "{r}");
    let snap = t.engine.snapshot(4000);
    let text = snap["text"].as_str().unwrap().to_string();
    assert!(!text.contains("hunter2"), "password value leaked: {text}");
    let find = |needle: &str| -> usize {
        let line = text.split('[').find(|seg| seg.to_lowercase().contains(needle)).unwrap();
        line.split(']').next().unwrap().parse().unwrap()
    };
    let r = t.engine.agent_select(find("combobox"), "pro");
    assert_eq!(r["ok"], true, "{r}");
    // A point inside the button finds its number; a point on empty page finds nothing.
    let button = t.eval("JSON.stringify(document.querySelector('button').getBoundingClientRect())");
    let rect: serde_json::Value = serde_json::from_str(&serde_json::from_str::<String>(&button).unwrap()).unwrap();
    let (cx, cy) = (rect["x"].as_f64().unwrap() + 20.0, rect["y"].as_f64().unwrap() + 10.0);
    let at = t.engine.agent_ref_at(cx as f32, cy as f32);
    assert_eq!(at["ref"].as_u64(), Some(find("continue") as u64), "{at}");
    assert_eq!(t.engine.agent_ref_at(700.0, 590.0)["ok"], false);
    assert!(t.engine.snapshot(4000)["viewportWidth"].as_f64().unwrap() > 0.0);
    let r = t.engine.agent_click(find("continue"));
    assert_eq!(r["ok"], true, "{r}");
    t.settle();
    let post = t.site.requests.borrow().iter().find(|r| r.url.path() == "/session").cloned().expect("submitted");
    assert_eq!(String::from_utf8_lossy(&post.body), "email=me%40example.com&pw=hunter2&plan=pro");
    assert_eq!(t.eval("document.title"), "\"Done\"");
}

#[test]
fn replaced_children_stay_usable_by_scripts() {
    let mut t = h();
    t.site.add("https://a.test/", "text/html", "<div id=a><b>1</b><i>2</i></div><div id=b></div>");
    t.open("https://a.test/");
    // jQuery's buildFragment pattern: keep childNodes, clear the container, move them elsewhere.
    let r = t.eval("(() => { const a = document.getElementById('a'); const kids = [...a.childNodes]; a.textContent = ''; const b = document.getElementById('b'); kids.forEach(k => b.appendChild(k)); const tmp = document.createElement('div'); tmp.innerHTML = '<u>3</u>'; const u = tmp.firstChild; tmp.innerHTML = ''; b.appendChild(u); return b.textContent + '|' + a.childNodes.length })()");
    assert_eq!(r, "\"123|0\"");
}

#[test]
fn person_select_menu_and_choice() {
    let mut t = h();
    t.site.add("https://a.test/", "text/html", "<style>select{width:200px;height:30px}</style><select id=s onchange=\"document.title='picked '+this.value\"><option value=a>Alpha</option><optgroup label=G><option value=b>Beta</option></optgroup></select>");
    t.open("https://a.test/");
    t.events.clear();
    t.engine.pointer("move", 20.0, 20.0, 0, 0, 0);
    t.engine.pointer("down", 20.0, 20.0, 0, 1, 0);
    t.engine.pointer("up", 20.0, 20.0, 0, 0, 0);
    t.settle();
    let menu = t.events.iter().find_map(|e| match e { evolve_browser::host::OutEvent::Select { id, options, .. } => Some((*id, options.clone())), _ => None }).expect("select menu");
    assert_eq!(menu.1.len(), 2);
    assert_eq!(menu.1[1].group.as_deref(), Some("G"));
    assert!(menu.1[0].selected);
    t.engine.choose_option(menu.0, 1);
    t.settle();
    assert_eq!(t.eval("document.getElementById('s').value + ',' + document.title"), "\"b,picked b\"");
}

#[test]
fn typing_inserts_each_character_once() {
    let mut t = h();
    t.site.add("https://a.test/", "text/html", "<style>input{width:200px;height:30px}</style><input id=i><script>window.keys='';document.getElementById('i').addEventListener('keydown',e=>keys+=e.key)</script>");
    t.open("https://a.test/");
    t.engine.pointer("down", 20.0, 15.0, 0, 1, 0);
    t.engine.pointer("up", 20.0, 15.0, 0, 0, 0);
    for c in ["h", "i"] {
        t.engine.key("down", c, &format!("Key{}", c.to_uppercase()), 0, false);
        t.engine.ime_commit(c);
        t.engine.key("up", c, &format!("Key{}", c.to_uppercase()), 0, false);
    }
    t.engine.key("down", "Backspace", "Backspace", 0, false);
    t.engine.key("up", "Backspace", "Backspace", 0, false);
    t.settle();
    assert_eq!(t.eval("document.getElementById('i').value + ':' + keys"), "\"h:hiBackspace\"");
}

#[test]
fn editing_keys_follow_the_platform() {
    // Blitz binds editing keys per platform: on macOS Cmd is the shortcut key, Option deletes
    // words and Backspace works only as a Cocoa key binding command.
    let mac = cfg!(target_os = "macos");
    let (action, word) = if mac { (8, 4) } else { (2, 2) };
    fn press(t: &mut Harness, key: &str, mods: u32) {
        let code = if key.len() == 1 { format!("Key{}", key.to_uppercase()) } else { key.to_string() };
        t.engine.key("down", key, &code, mods, false);
        t.engine.key("up", key, &code, mods, false);
    }
    let value = |t: &mut Harness| t.eval("document.activeElement.id + ':' + document.activeElement.value");
    let mut t = h();
    t.site.add("https://a.test/", "text/html", "<style>input,button{display:block;width:300px;height:30px}</style><form><input id=i><input id=j><button>Go</button></form>
      <script>window.inputs = 0; window.sent = 0; const i = document.getElementById('i'); i.addEventListener('input', () => inputs++); i.addEventListener('keydown', e => { if (window.block) e.preventDefault() });
      document.forms[0].addEventListener('submit', e => { sent++; e.preventDefault() })</script>");
    t.open("https://a.test/");
    t.engine.pointer("down", 20.0, 15.0, 0, 1, 0);
    t.engine.pointer("up", 20.0, 15.0, 0, 0, 0);
    t.engine.ime_commit("one two three");
    t.eval("inputs = 0");
    press(&mut t, "Backspace", 0);
    assert_eq!(value(&mut t), "\"i:one two thre\"");
    press(&mut t, "ArrowLeft", 0);
    press(&mut t, "ArrowLeft", 0);
    press(&mut t, "Delete", 0);
    assert_eq!(value(&mut t), "\"i:one two the\"");
    press(&mut t, "Home", 0);
    press(&mut t, "Delete", 0);
    press(&mut t, "End", 0);
    press(&mut t, "Backspace", word);
    assert_eq!(value(&mut t), "\"i:ne two \"");
    t.eval("block = true");
    press(&mut t, "Backspace", 0);
    t.eval("block = false");
    assert_eq!(t.eval("document.getElementById('i').value + ':' + inputs"), "\"ne two :4\"", "a cancelled keydown must not edit");
    press(&mut t, "a", action);
    press(&mut t, "Backspace", 0);
    assert_eq!(value(&mut t), "\"i:\"");
    t.engine.ime_commit("cut me");
    press(&mut t, "a", action);
    press(&mut t, "x", action);
    assert_eq!(value(&mut t), "\"i:\"");
    if mac {
        t.engine.ime_commit("one two");
        press(&mut t, "Backspace", 8);
        assert_eq!(value(&mut t), "\"i:\"", "Cmd+Backspace deletes to the line start");
    }
    press(&mut t, "Tab", 0);
    t.engine.ime_commit("k");
    assert_eq!(value(&mut t), "\"j:k\"");
    press(&mut t, "Enter", 0);
    assert_eq!(t.eval("sent"), "1");
}

#[test]
fn mac_text_keys_move_and_select_as_on_a_mac() {
    // macOS gets AppKit's standard key bindings. Elsewhere the same keys keep Blitz's meanings
    // (Alt and Meta arrows move one character, Ctrl+A selects all), so this also checks those.
    let mac = cfg!(target_os = "macos");
    let action = if mac { 8 } else { 2 };
    let (shift, ctrl, alt, meta) = (1, 2, 4, 8);
    fn press(t: &mut Harness, key: &str, mods: u32) {
        let code = if key.len() == 1 { format!("Key{}", key.to_uppercase()) } else { key.to_string() };
        t.engine.key("down", key, &code, mods, false);
        t.engine.key("up", key, &code, mods, false);
    }
    let mut t = h();
    t.site.add("https://a.test/", "text/html", "<style>input,textarea{display:block;width:300px;height:30px}textarea{height:90px}</style><input id=i><textarea id=t></textarea>");
    t.open("https://a.test/");
    // Each case fills a field (the caret ends at the end), moves the caret, presses the key and
    // types | or, with Shift, # over the selection. A / in the text is a line break.
    let (line, lines) = ((15.0, "one two three"), (75.0, "one/two/three four"));
    let (start, last_line, mid) = (&[("Home", action)][..], &[("Home", 0)][..], &[("Home", 0), ("ArrowUp", 0)][..]);
    let cases = [
        // (field, caret moves, key, modifiers, value on macOS, value elsewhere)
        (line, &[][..], "ArrowLeft", alt, "i:one two |three", "i:one two thre|e"),
        (line, &[][..], "ArrowLeft", alt | shift, "i:one two #", "i:one two thre#"),
        (line, start, "ArrowRight", alt, "i:one| two three", "i:o|ne two three"),
        (line, start, "ArrowRight", alt | shift, "i:# two three", "i:#ne two three"),
        // Known difference: AppKit would leave the space ("| two three"), Parley deletes it too.
        (line, start, "Delete", alt, "i:|two three", "i:|ne two three"),
        (lines, &[][..], "ArrowLeft", meta, "t:one/two/|three four", "t:one/two/three fou|r"),
        (lines, &[][..], "ArrowLeft", meta | shift, "t:one/two/#", "t:one/two/three fou#"),
        (lines, last_line, "ArrowRight", meta, "t:one/two/three four|", "t:one/two/t|hree four"),
        (lines, last_line, "ArrowRight", meta | shift, "t:one/two/#", "t:one/two/#hree four"),
        (lines, last_line, "ArrowUp", meta, "t:|one/two/three four", "t:one/|two/three four"),
        (lines, last_line, "ArrowUp", meta | shift, "t:#three four", "t:one/#three four"),
        (lines, start, "ArrowDown", meta, "t:one/two/three four|", "t:one/|two/three four"),
        (lines, start, "ArrowDown", meta | shift, "t:#", "t:#two/three four"),
        (lines, &[][..], "a", ctrl, "t:one/two/|three four", "t:|"),
        (lines, &[][..], "A", ctrl | shift, "t:one/two/#", "t:one/two/three four#"),
        (lines, mid, "e", ctrl, "t:one/two|/three four", "t:one/|two/three four"),
        (lines, mid, "E", ctrl | shift, "t:one/#/three four", "t:one/#two/three four"),
        (lines, mid, "k", ctrl, "t:one/|/three four", "t:one/|two/three four"),
    ];
    let mut wrong = Vec::new();
    for ((y, text), moves, key, mods, on_mac, elsewhere) in cases {
        t.engine.pointer("down", 20.0, y, 0, 1, 0);
        t.engine.pointer("up", 20.0, y, 0, 0, 0);
        press(&mut t, "a", action);
        t.engine.ime_commit(&text.replace('/', "\n"));
        for &(k, m) in moves {
            press(&mut t, k, m);
        }
        press(&mut t, key, mods);
        t.engine.ime_commit(if mods & shift != 0 { "#" } else { "|" });
        let got = t.eval("document.activeElement.id + ':' + document.activeElement.value.split('\\n').join('/')");
        let want = format!("\"{}\"", if mac { on_mac } else { elsewhere });
        if got != want {
            wrong.push(format!("{key} with modifiers {mods}: {got}, expected {want}"));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[test]
fn import_meta_and_blob_scripts() {
    let mut t = h();
    t.site.add("https://a.test/app/", "text/html", r#"<script type=module src="/assets/main.js"></script>
      <script>const b = new Blob(["window.fromBlob = 'yes'"], {type: 'text/javascript'}); const s = document.createElement('script'); s.src = URL.createObjectURL(b); document.head.appendChild(s);</script>"#);
    t.site.add("https://a.test/assets/main.js", "text/javascript", "window.meta = import.meta.url + '|' + import.meta.resolve('./chunk.js');");
    t.open("https://a.test/app/");
    assert_eq!(t.eval("window.meta"), "\"https://a.test/assets/main.js|https://a.test/assets/chunk.js\"", "{:?}", t.console());
    assert_eq!(t.eval("window.fromBlob"), "\"yes\"");
}

#[test]
fn the_host_refuses_a_get_body_and_drops_forbidden_headers_without_throwing() {
    let mut t = h();
    t.site.add("https://a.test/", "text/html", "<p>x</p>");
    for path in ["get", "head", "cookie", "beacon", "bad"] {
        t.site.add(&format!("https://a.test/{path}"), "text/plain", "ok");
    }
    t.open("https://a.test/");
    // Page code can replace the string methods the prelude checks the method with, so the host
    // checks again. Two Set-Cookie headers are joined with a line break, and a Blob type can hold
    // one too: neither may make the request throw. A forbidden header whose value no header may
    // have still throws, as the Fetch standard checks a header before it drops it.
    t.eval(
        "(async () => { const out = []; const up = String.prototype.toUpperCase; \
         const attempt = async (f) => { try { const r = await f(); out.push(r === true ? 'true' : 'sent'); } catch (e) { out.push(e.name); } }; \
         String.prototype.toUpperCase = function () { return String(this); }; \
         await attempt(() => fetch('/get', { method: 'get', body: 'secret' })); \
         await attempt(() => fetch('/head', { method: 'head', body: 'secret' })); \
         String.prototype.toUpperCase = up; \
         await attempt(() => fetch('/cookie', { headers: [['Set-Cookie', 'a=1'], ['Set-Cookie', 'b=2'], ['X-Ok', '1']] })); \
         await attempt(() => navigator.sendBeacon('/beacon', new Blob(['hi'], { type: 'text/plain' + String.fromCharCode(13, 10) + 'X-Injected: 1' }))); \
         await attempt(() => fetch('/bad', { headers: { 'Cookie': 'a' + String.fromCharCode(0) + 'b' } })); \
         window.out = out.join(); })()",
    );
    assert_eq!(t.eval("window.out"), "\"TypeError,TypeError,sent,true,TypeError\"", "{:?}", t.console());
    let requests = t.site.requests.borrow();
    let find = |path: &str| requests.iter().find(|r| r.url.path() == path);
    assert!(find("/get").is_none() && find("/head").is_none() && find("/bad").is_none());
    let cookie = find("/cookie").expect("the request with Set-Cookie headers");
    assert!(cookie.headers.iter().any(|(k, v)| k == "x-ok" && v == "1"), "{:?}", cookie.headers);
    assert!(!cookie.headers.iter().any(|(k, _)| k.eq_ignore_ascii_case("set-cookie")), "{:?}", cookie.headers);
    let beacon = find("/beacon").expect("the beacon");
    assert_eq!((beacon.method.as_str(), beacon.body.as_slice()), ("POST", &b"hi"[..]));
    assert!(!beacon.headers.iter().any(|(k, _)| k.eq_ignore_ascii_case("content-type") || k.eq_ignore_ascii_case("x-injected")), "{:?}", beacon.headers);
}
