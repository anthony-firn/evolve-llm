//! The native route against servers on this computer: TLS through the engine's rustls client, the
//! private-address block (and the test-only policy that lifts it, which only exists in test
//! builds), HTTPS-only, and pages loaded by the engine through the native loader.

use crate::engine::Engine;
use crate::net::client::Client;
use crate::net::direct::Policy;
use crate::net::{FetchRequest, FetchResponse, Mode};
use rustls::pki_types::{CertificateDer, PrivateKeyDer, PrivatePkcs8KeyDer};
use std::future::Future;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::rc::Rc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use url::Url;

const CERT: &[u8] = include_bytes!("../tests/fixtures/tls/localhost.der");
const KEY: &[u8] = include_bytes!("../tests/fixtures/tls/localhost-test-only-key.der");

type Pages = &'static [(&'static str, &'static str, &'static str)];

struct Server {
    port: u16,
    connections: Arc<AtomicUsize>,
    /// The head of every request received
    heads: Arc<Mutex<Vec<String>>>,
}

/// Serve `pages` (path, content type, body) on 127.0.0.1, over TLS when `tls`.
fn serve(tls: bool, pages: Pages) -> Server {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let connections = Arc::new(AtomicUsize::new(0));
    let counter = connections.clone();
    let heads = Arc::new(Mutex::new(Vec::new()));
    let log = heads.clone();
    let config = tls.then(|| {
        let key = PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(KEY.to_vec()));
        Arc::new(
            rustls::ServerConfig::builder_with_provider(Arc::new(rustls::crypto::ring::default_provider()))
                .with_safe_default_protocol_versions()
                .unwrap()
                .with_no_client_auth()
                .with_single_cert(vec![CertificateDer::from(CERT.to_vec())], key)
                .unwrap(),
        )
    });
    std::thread::spawn(move || {
        for stream in listener.incoming().flatten() {
            counter.fetch_add(1, Ordering::SeqCst);
            let (config, log) = (config.clone(), log.clone());
            std::thread::spawn(move || match config {
                Some(c) => answer(rustls::StreamOwned::new(rustls::ServerConnection::new(c).unwrap(), stream), pages, &log),
                None => answer(stream, pages, &log),
            });
        }
    });
    Server { port, connections, heads }
}

/// Answer one request and close.
fn answer(mut s: impl Read + Write, pages: Pages, heads: &Mutex<Vec<String>>) {
    let mut req = Vec::new();
    let mut buf = [0u8; 4096];
    while !req.windows(4).any(|w| w == b"\r\n\r\n") {
        match s.read(&mut buf) {
            Ok(0) | Err(_) => return,
            Ok(n) => req.extend_from_slice(&buf[..n]),
        }
    }
    let head = String::from_utf8_lossy(&req).into_owned();
    let path = head.split_whitespace().nth(1).unwrap_or("/");
    let (status, ct, body) = pages.iter().find(|(p, _, _)| *p == path).map(|(_, ct, b)| ("200 OK", *ct, *b)).unwrap_or(("404 Not Found", "text/plain", "missing"));
    heads.lock().unwrap().push(head.clone());
    let _ = write!(s, "HTTP/1.1 {status}\r\nContent-Type: {ct}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len());
    let _ = s.flush();
}

/// A native client that trusts only the test certificate.
fn client(policy: Policy) -> Rc<Client> {
    let mut roots = rustls::RootCertStore::empty();
    roots.add(CertificateDer::from(CERT.to_vec())).unwrap();
    let mut config = rustls::ClientConfig::builder_with_provider(Arc::new(rustls::crypto::ring::default_provider()))
        .with_safe_default_protocol_versions()
        .unwrap()
        .with_root_certificates(roots)
        .with_no_client_auth();
    config.alpn_protocols = vec![b"http/1.1".to_vec()];
    Rc::new(Client::direct(policy, None).with_tls_config(Arc::new(config)))
}

fn run<T>(f: impl Future<Output = T>) -> T {
    let runtime = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
    tokio::task::LocalSet::new().block_on(&runtime, f)
}

/// A page's image request, or with no `initiator` an address the person typed.
fn get(client: &Client, url: &str, initiator: Option<&str>) -> Result<FetchResponse, String> {
    let url = Url::parse(url).unwrap();
    let req = match initiator {
        Some(page) => FetchRequest::get(url, Some(Url::parse(page).unwrap()), Mode::NoCors, "image"),
        None => FetchRequest { typed: true, ..FetchRequest::get(url, None, Mode::Navigate, "document") },
    };
    run(client.fetch(req))
}

/// An engine that loads through `client` on this thread, and its wake-up signal.
fn engine(client: &Rc<Client>) -> (Engine, Rc<tokio::sync::Notify>) {
    let notify = Rc::new(tokio::sync::Notify::new());
    let n = notify.clone();
    crate::native::install(client.clone(), move || n.notify_one());
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("fonts");
    let mut engine = Engine::new(crate::fonts::font_context(&crate::fonts::load_dir(&dir)), None);
    engine.resize(800, 600, 1.0);
    (engine, notify)
}

/// Run the engine until its navigation has finished, nothing is queued and `ready` holds.
async fn settle(engine: &mut Engine, notify: &tokio::sync::Notify, mut ready: impl FnMut(&mut Engine) -> bool) {
    let deadline = Instant::now() + Duration::from_secs(20);
    let mut loading = true;
    loop {
        let next = engine.tick(crate::clock::now());
        for event in crate::host::OUT.with(|o| o.borrow_mut().drain(..).collect::<Vec<_>>()) {
            if let crate::host::OutEvent::Loading { loading: l, .. } = event {
                loading = l;
            }
        }
        if !loading && !crate::native::busy() && ready(engine) {
            return;
        }
        assert!(Instant::now() < deadline, "the engine did not settle");
        let wait = if next < 0.0 { 50.0 } else { next.min(50.0) };
        let _ = tokio::time::timeout(Duration::from_micros((wait * 1000.0) as u64), notify.notified()).await;
    }
}

fn page_url(engine: &Engine) -> String {
    engine.page.as_ref().map(|p| p.state.url.to_string()).unwrap_or_default()
}

fn leak(pages: Vec<(&'static str, &'static str, String)>) -> Pages {
    Box::leak(pages.into_iter().map(|(p, ct, body)| (p, ct, &*Box::leak(body.into_boxed_str()))).collect::<Vec<_>>().into_boxed_slice())
}

#[test]
fn fetches_a_page_over_tls_from_a_local_test_server() {
    let server = serve(true, &[("/", "text/html", "<title>Local</title><p>hello over TLS")]);
    let client = client(Policy::allow_private_for_tests());
    let resp = get(&client, &format!("https://localhost:{}/", server.port), None).unwrap();
    assert_eq!(resp.status, 200);
    assert!(String::from_utf8_lossy(&resp.body).contains("hello over TLS"));
    // The native route names the engine as the panel does.
    assert!(server.heads.lock().unwrap()[0].contains(&format!("\r\nUser-Agent: {}\r\n", crate::identity::USER_AGENT)));
}

#[test]
fn refuses_loopback_after_resolution_without_the_test_only_flag() {
    let server = serve(true, &[("/", "text/html", "secret")]);
    let client = client(Policy::public());
    for host in ["localhost", "127.0.0.1", "[::1]", "0x7f.0.0.1"] {
        let err = get(&client, &format!("https://{host}:{}/", server.port), None).unwrap_err();
        assert!(err.contains("is a private or local address"), "{host}: {err}");
    }
    assert_eq!(server.connections.load(Ordering::SeqCst), 0, "nothing may connect to the local server");
}

#[test]
fn https_only_refuses_page_http_and_allows_a_typed_http_address() {
    let server = serve(false, &[("/", "text/html", "plain page"), ("/a.png", "image/png", "png")]);
    let client = client(Policy::allow_private_for_tests());
    let plain = format!("http://127.0.0.1:{}/", server.port);
    // A page asks for plain http on a non-default port: no upgrade is possible, so it is refused.
    let err = get(&client, &plain, Some("https://example.test/")).unwrap_err();
    assert_eq!(err, "127.0.0.1 is not encrypted");
    assert_eq!(server.connections.load(Ordering::SeqCst), 0);
    // The person types the address: plain http is allowed (the shell shows the warning state).
    let resp = get(&client, &plain, None).unwrap();
    assert_eq!((resp.status, resp.url.scheme()), (200, "http"));
    // That host's page may then load its own http resources.
    let resp = get(&client, &format!("{plain}a.png"), Some(&plain)).unwrap();
    assert_eq!(resp.status, 200);
}

#[test]
fn the_engine_loads_pages_through_the_native_loader_with_and_without_javascript() {
    static PAGES: Pages = &[
        ("/", "text/html", "<!doctype html><title>Native</title><link rel=stylesheet href=/s.css><h1>Loaded natively</h1><p id=p>static text</p><script>document.getElementById('p').textContent = 'script ran, webdriver ' + navigator.webdriver</script>"),
        ("/s.css", "text/css", "h1 { color: green }"),
    ];
    let server = serve(true, PAGES);
    let url = format!("https://localhost:{}/", server.port);
    let text = |javascript: bool| {
        run(async {
            let client = client(Policy::allow_private_for_tests());
            let (mut engine, notify) = engine(&client);
            engine.javascript = javascript;
            engine.navigate_typed(&url);
            let deadline = Instant::now() + Duration::from_secs(20);
            loop {
                let next = engine.tick(crate::clock::now());
                let snap = engine.snapshot(2000);
                let text = snap["text"].as_str().unwrap_or("").to_string();
                if text.contains("Loaded natively") && !crate::native::busy() && engine.take_frame().is_some() {
                    assert!(client.log.borrow().iter().any(|e| e.url.ends_with("/s.css") && e.status == 200), "stylesheet fetched");
                    return text;
                }
                assert!(Instant::now() < deadline, "the page did not load: {text}");
                let wait = if next < 0.0 { 50.0 } else { next.min(50.0) };
                let _ = tokio::time::timeout(Duration::from_micros((wait * 1000.0) as u64), notify.notified()).await;
            }
        })
    };
    assert!(text(true).contains("script ran, webdriver true"));
    let without = text(false);
    assert!(without.contains("static text") && !without.contains("script ran"), "{without}");
}

#[test]
fn reloading_a_refused_http_address_does_not_send_plain_http() {
    let plain = serve(false, &[("/", "text/html", "plain page")]);
    let target = format!("http://127.0.0.1:{}/", plain.port);
    let site = serve(true, leak(vec![("/", "text/html", format!("<script>location = '{target}'</script>"))]));
    run(async {
        let client = client(Policy::allow_private_for_tests());
        let (mut engine, notify) = engine(&client);
        engine.navigate_typed(&format!("https://localhost:{}/", site.port));
        // The page's plain http navigation is refused, and the error page keeps its address.
        settle(&mut engine, &notify, |e| page_url(e) == target).await;
        engine.reload();
        settle(&mut engine, &notify, |_| true).await;
        assert_eq!(page_url(&engine), target);
        assert_eq!(plain.connections.load(Ordering::SeqCst), 0, "nothing may reach the plain server");
        assert!(client.insecure_origins.borrow().is_empty());
    });
}

#[test]
fn reloading_after_a_failed_upgrade_asks_for_https_again() {
    // http://127.0.0.1/ is upgraded to https on port 443, where nothing answers. The error page
    // shows the address that was tried, and its reload asks for https again.
    let site = serve(true, &[("/", "text/html", "<script>location = 'http://127.0.0.1/'</script>")]);
    run(async {
        let client = client(Policy::allow_private_for_tests());
        let (mut engine, notify) = engine(&client);
        engine.navigate_typed(&format!("https://localhost:{}/", site.port));
        settle(&mut engine, &notify, |e| page_url(e) == "https://127.0.0.1/").await;
        engine.reload();
        settle(&mut engine, &notify, |_| true).await;
        let asked: Vec<String> = client.log.borrow().iter().map(|e| e.url.clone()).filter(|u| u.contains("127.0.0.1")).collect();
        assert_eq!(asked, vec!["https://127.0.0.1/", "https://127.0.0.1/"]);
        assert!(client.insecure_origins.borrow().is_empty());
    });
}

#[test]
fn history_traversal_to_a_refused_http_address_does_not_send_plain_http() {
    let plain = serve(false, &[("/", "text/html", "plain page")]);
    let target = format!("http://127.0.0.1:{}/", plain.port);
    let first_visit = format!("<script>if (!sessionStorage.seen) {{ sessionStorage.seen = 1; location = '{target}' }}</script><p>page a");
    let site = serve(true, leak(vec![("/a", "text/html", first_visit)]));
    let a = format!("https://localhost:{}/a", site.port);
    run(async {
        let client = client(Policy::allow_private_for_tests());
        let (mut engine, notify) = engine(&client);
        engine.navigate_typed(&a);
        settle(&mut engine, &notify, |e| page_url(e) == target).await;
        engine.back();
        settle(&mut engine, &notify, |e| page_url(e) == a).await;
        engine.evaluate("history.forward()");
        settle(&mut engine, &notify, |e| page_url(e) == target).await;
        assert_eq!(plain.connections.load(Ordering::SeqCst), 0, "nothing may reach the plain server");
        assert!(client.insecure_origins.borrow().is_empty());
    });
}

#[test]
fn page_script_cannot_tell_a_local_name_from_a_missing_one() {
    run(async {
        let client = client(Policy::public());
        let (mut engine, notify) = engine(&client);
        let script = "(async () => { const out = []; for (const u of ['https://localhost:8443/', 'https://missing.invalid/']) { const t = performance.now(); \
            await fetch(u).catch(e => out.push(e.name + ' ' + e.message)); out.push(performance.now() - t); \
            out.push(await import(u + 'm.js').then(() => 'loaded', e => e.message.replace(u, ''))) } document.title = JSON.stringify(out) })()";
        engine.navigate_typed(&format!("data:text/html,<title>wait</title><script>{script}</script>"));
        settle(&mut engine, &notify, |e| e.snapshot(100)["title"].as_str() != Some("wait")).await;
        let title = engine.snapshot(100)["title"].as_str().unwrap_or("").to_string();
        let out: Vec<serde_json::Value> = serde_json::from_str(&title).unwrap_or_else(|_| panic!("{title}"));
        assert_eq!(out.len(), 6, "{title}");
        assert_eq!((out[0].as_str(), out[2].as_str()), (Some("TypeError Failed to fetch"), Some("Failed to load module m.js")), "{title}");
        assert_eq!((&out[0], &out[2]), (&out[3], &out[5]), "{title}");
        // Both fail after one name lookup and no connection, with no slow path for either.
        assert!(out[1].as_f64().unwrap() < 2000.0 && out[4].as_f64().unwrap() < 2000.0, "{title}");
    });
}

#[test]
fn a_typed_http_address_loads_and_reloads_over_plain_http() {
    let plain = serve(false, &[("/", "text/html", "<title>Plain</title><p>plain page")]);
    let target = format!("http://127.0.0.1:{}/", plain.port);
    run(async {
        let client = client(Policy::allow_private_for_tests());
        let (mut engine, notify) = engine(&client);
        engine.navigate_typed(&target);
        settle(&mut engine, &notify, |e| page_url(e) == target && e.snapshot(100)["title"] == "Plain").await;
        engine.reload();
        settle(&mut engine, &notify, |e| e.snapshot(100)["title"] == "Plain").await;
        assert_eq!(plain.connections.load(Ordering::SeqCst), 2);
        assert!(client.insecure_origins.borrow().contains(target.trim_end_matches('/')));
    });
}

#[test]
fn a_page_cannot_go_back_to_a_typed_http_address_over_plain_http() {
    let plain = serve(false, &[("/", "text/html", "<title>Plain</title><p>plain page")]);
    let target = format!("http://127.0.0.1:{}/", plain.port);
    let site = serve(true, &[("/b", "text/html", "<script>history.back()</script><p>page b")]);
    run(async {
        let client = client(Policy::allow_private_for_tests());
        let (mut engine, notify) = engine(&client);
        engine.navigate_typed(&target);
        settle(&mut engine, &notify, |e| e.snapshot(100)["title"] == "Plain").await;
        // An https page sends the tab back to that entry: refused, as for its links and forms.
        engine.navigate_typed(&format!("https://localhost:{}/b", site.port));
        settle(&mut engine, &notify, |e| page_url(e) == target).await;
        assert_eq!(plain.connections.load(Ordering::SeqCst), 1, "the page's traversal must not reach the plain server");
        // The person reloading it still may.
        engine.reload();
        settle(&mut engine, &notify, |e| e.snapshot(100)["title"] == "Plain").await;
        assert_eq!(plain.connections.load(Ordering::SeqCst), 2);
    });
}

/// A page starts a request that fails at once (a blocked port), and in the same script sends the
/// tab to an address that is refused at once. The request's error handler submits a form, which
/// is queued until the next turn. By then the refused address's error page has replaced the page.
fn queue_a_form_behind_a_refused_navigation(action: &str, location: &str) -> Server {
    let script = format!(
        "<form id=f></form><script>const f = document.getElementById('f'); const x = new XMLHttpRequest(); x.open('GET', 'https://localhost:25/'); \
         x.onerror = () => {{ f.action = '{action}'; f.method = 'post'; f.submit() }}; x.send(); location = '{location}'</script>"
    );
    serve(true, leak(vec![("/", "text/html", script)]))
}

#[test]
fn a_form_a_page_queued_cannot_post_plain_http_as_the_next_page() {
    let plain = serve(false, &[("/", "text/html", "plain page")]);
    let typed = format!("http://127.0.0.1:{}/", plain.port);
    let site = queue_a_form_behind_a_refused_navigation(&format!("{typed}x"), &format!("{typed}y"));
    run(async {
        let client = client(Policy::allow_private_for_tests());
        let (mut engine, notify) = engine(&client);
        engine.navigate_typed(&typed);
        settle(&mut engine, &notify, |e| page_url(e) == typed).await;
        engine.navigate_typed(&format!("https://localhost:{}/", site.port));
        settle(&mut engine, &notify, |e| page_url(e).starts_with(&typed) && page_url(e) != typed).await;
        // The refused address's error page is the same origin as the typed one; the form is not.
        assert_eq!(plain.connections.load(Ordering::SeqCst), 1, "{:?}", plain.heads.lock().unwrap());
        assert!(!client.log.borrow().iter().any(|e| e.url.ends_with("/x")));
        assert_eq!(page_url(&engine), format!("{typed}y"));
        assert_eq!(engine.dropped_navigations, 1, "the form was queued and then dropped");
    });
}

#[test]
fn a_form_a_page_queued_does_not_post_as_the_next_pages_site() {
    let bank = serve(true, &[("/", "text/html", "<script>document.cookie = 's=1; SameSite=Strict; Secure; Path=/'</script><p>bank")]);
    let bank_url = format!("https://localhost:{}/", bank.port);
    // The error page of https://localhost:25/ is the same site as the bank; the page that queued
    // the form, on 127.0.0.1, is not.
    let site = queue_a_form_behind_a_refused_navigation(&format!("{bank_url}transfer"), "https://localhost:25/");
    run(async {
        let client = client(Policy::allow_private_for_tests());
        let (mut engine, notify) = engine(&client);
        engine.navigate_typed(&bank_url);
        settle(&mut engine, &notify, |e| page_url(e) == bank_url).await;
        assert!(client.script_cookies(&Url::parse(&bank_url).unwrap()).contains("s=1"));
        engine.navigate_typed(&format!("https://127.0.0.1:{}/", site.port));
        settle(&mut engine, &notify, |e| page_url(e).starts_with("https://localhost:") && page_url(e) != bank_url).await;
        let heads = bank.heads.lock().unwrap();
        assert!(!heads.iter().any(|h| h.contains("/transfer") || h.contains("Cookie:")), "{heads:?}");
        assert_eq!(page_url(&engine), "https://localhost:25/");
        assert_eq!(engine.dropped_navigations, 1, "the form was queued and then dropped");
    });
}

#[test]
fn page_script_cannot_replace_or_expire_an_http_only_cookie() {
    static PAGES: Pages = &[(
        "/",
        "text/html",
        "<!doctype html><title>wait</title><script>(async () => { \
         document.cookie = 'sid=evil; path=/'; \
         document.cookie = 'keep=; expires=Thu, 01 Jan 1970 00:00:00 GMT; path=/'; \
         document.cookie = 'mine=2; path=/'; \
         await fetch('/after'); document.title = 'done ' + document.cookie })()</script>",
    )];
    let server = serve(true, PAGES);
    let origin = format!("https://localhost:{}/", server.port);
    run(async {
        let client = client(Policy::allow_private_for_tests());
        // The site set these itself with HttpOnly, which keeps them from page scripts.
        for cookie in ["sid=secret; HttpOnly; Path=/", "keep=1; HttpOnly; Path=/"] {
            assert!(client.jar.borrow_mut().set(&Url::parse(&origin).unwrap(), cookie, crate::net::cookies::Api::Http));
        }
        let (mut engine, notify) = engine(&client);
        engine.navigate_typed(&origin);
        settle(&mut engine, &notify, |e| e.snapshot(100)["title"].as_str().is_some_and(|t| t.starts_with("done"))).await;
        let heads = server.heads.lock().unwrap();
        let after = heads.iter().find(|h| h.starts_with("GET /after ")).expect("the page's request");
        assert_eq!(cookie_pairs(after), ["keep=1", "mine=2", "sid=secret"], "{after:?}");
        assert_eq!(engine.snapshot(100)["title"].as_str(), Some("done mine=2"));
    });
}

#[test]
fn page_script_cannot_break_the_request_head() {
    // Each try would add a header of its own, smuggle a second request line, or send a header
    // name or byte that servers and proxies split differently. A method override may not name a
    // method pages cannot use. Line breaks in the address are dropped by the URL parser. The last
    // request shows the page still reaches the server.
    static PAGES: Pages = &[(
        "/",
        "text/html",
        "<!doctype html><title>wait</title><script>(async () => { \
         const nl = String.fromCharCode(13, 10), nul = String.fromCharCode(0), out = []; \
         const xhr = (method) => new Promise((ok, fail) => { const q = new XMLHttpRequest(); q.open(method, '/x'); q.onload = ok; q.onerror = fail; q.send(); }); \
         const tries = [ \
           () => fetch('/m', { method: 'GET /s HTTP/1.1' + nl + 'X-Injected: method' + nl + 'X-Pad:' }), \
           () => xhr('GET /s HTTP/1.1' + nl + 'X-Injected: xhr' + nl + 'X-Pad:'), \
           () => fetch('/n', { headers: [['X-Injected: name' + nl + 'X-Pad', 'v']] }), \
           () => fetch('/s', { headers: { 'Transfer-Encoding ': 'chunked' } }), \
           () => fetch('/h', { headers: [['Host' + String.fromCharCode(9), 'evil.test']] }), \
           () => fetch('/z', { headers: { 'X-Zero': 'a' + nul + 'b' } }), \
           () => fetch('/c', { method: 'CONNECT' }), \
           () => fetch('/t', { method: 'trace' }), \
           () => fetch('/o', { method: 'POST', headers: { 'X-HTTP-Method-Override': 'TRACE' } }), \
           () => fetch('/u' + nl + 'X-Url: 1'), \
         ]; \
         for (const t of tries) { try { await t(); out.push('sent'); } catch (e) { out.push(e.name); } } \
         await fetch('/done'); document.title = JSON.stringify(out) })()</script>",
    )];
    let server = serve(true, PAGES);
    run(async {
        let client = client(Policy::allow_private_for_tests());
        let (mut engine, notify) = engine(&client);
        engine.navigate_typed(&format!("https://localhost:{}/", server.port));
        settle(&mut engine, &notify, |e| e.snapshot(100)["title"].as_str().is_some_and(|t| t.starts_with('['))).await;
        let title = engine.snapshot(100)["title"].as_str().unwrap_or("").to_string();
        let heads = server.heads.lock().unwrap();
        for head in heads.iter() {
            let lower = head.to_ascii_lowercase();
            assert!(!["x-injected", "transfer-encoding", "evil.test", "method-override", "\0"].iter().any(|bad| lower.contains(bad)), "{head:?}");
            assert!(!head.starts_with("CONNECT") && !head.starts_with("TRACE"), "{head:?}");
        }
        for line in ["POST /o HTTP/1.1\r\n", "GET /uX-Url:%201 HTTP/1.1\r\n", "GET /done HTTP/1.1\r\n"] {
            assert!(heads.iter().any(|h| h.starts_with(line)), "{line:?} {heads:?}");
        }
        assert_eq!(title, r#"["TypeError","TypeError","TypeError","TypeError","TypeError","TypeError","TypeError","TypeError","sent","sent"]"#);
    });
}

#[test]
fn the_client_refuses_a_method_that_would_break_the_request_line() {
    let server = serve(true, &[("/", "text/html", "ok")]);
    let client = client(Policy::allow_private_for_tests());
    let url = Url::parse(&format!("https://localhost:{}/", server.port)).unwrap();
    let req = FetchRequest { method: "GET /s HTTP/1.1\r\nX-Injected: 1\r\nX-Pad:".into(), ..FetchRequest::get(url, None, Mode::Navigate, "document") };
    let result = run(client.fetch(req));
    assert!(result.is_err(), "{:?}", server.heads.lock().unwrap());
    assert_eq!(server.connections.load(Ordering::SeqCst), 0);
}

/// The cookies a request head carries, sorted (the jar has no fixed order).
fn cookie_pairs(head: &str) -> Vec<&str> {
    let mut pairs: Vec<&str> = head.lines().find_map(|l| l.strip_prefix("Cookie: ")).map(|c| c.split("; ").collect()).unwrap_or_default();
    pairs.sort();
    pairs
}

#[test]
fn a_cookie_with_a_control_character_is_refused_and_the_others_still_go_out() {
    // Once stored, a cookie holding NUL made the whole Cookie header invalid, and the request
    // writer left it out, so the site got none of its cookies.
    static PAGES: Pages = &[(
        "/",
        "text/html",
        "<!doctype html><title>wait</title><script>(async () => { \
         const c = String.fromCharCode; \
         document.cookie = 'a=1; path=/'; \
         document.cookie = 'z=x' + c(0) + 'y; path=/'; \
         document.cookie = 'q=' + c(127) + '; path=/'; \
         document.cookie = 'b=2; path=/'; \
         await fetch('/after'); document.title = 'done ' + document.cookie.split('; ').sort().join(' ') })()</script>",
    )];
    let server = serve(true, PAGES);
    run(async {
        let client = client(Policy::allow_private_for_tests());
        let (mut engine, notify) = engine(&client);
        engine.navigate_typed(&format!("https://localhost:{}/", server.port));
        settle(&mut engine, &notify, |e| e.snapshot(100)["title"].as_str().is_some_and(|t| t.starts_with("done"))).await;
        let heads = server.heads.lock().unwrap();
        let after = heads.iter().find(|h| h.starts_with("GET /after ")).expect("the page's request");
        assert_eq!(cookie_pairs(after), ["a=1", "b=2"], "{after:?}");
        assert_eq!(engine.snapshot(100)["title"].as_str(), Some("done a=1 b=2"));
    });
}
