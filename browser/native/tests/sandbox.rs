//! The renderer sandbox, tested against the real program (Linux, debug builds, which carry the
//! probes). Most tests play the broker: they start `evolve-browser-native --renderer` with one end
//! of a socket pair as its standard input, as the broker does, and ask it to run a probe, a
//! named action standing in for code a page got to run inside the renderer. Each protection has
//! a negative control: the same probe with `--no-sandbox` succeeds, so a failure under the
//! sandbox is the sandbox's doing. The last tests run the real broker headless against hostile
//! renderers.
//!
//! Nothing here opens a window or touches input devices: the display variables are removed from
//! every process the tests start, and the runtime directory points at an empty folder.

#![cfg(all(target_os = "linux", debug_assertions))]

#[allow(dead_code)]
#[path = "../src/ipc.rs"]
mod ipc;

use evolve_browser::host::OutEvent;
use evolve_browser::net::FetchResponse;
use ipc::{Cmd, Init, Report, ToBroker, ToRenderer};
use std::io::{Read, Write};
use std::os::fd::{AsRawFd, OwnedFd};
use std::os::unix::net::{UnixListener, UnixStream};
use std::os::unix::process::ExitStatusExt;
use std::path::PathBuf;
use std::process::{Child, Command, Output, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const BIN: &str = env!("CARGO_BIN_EXE_evolve-browser-native");
const SANDBOX: &[&str] = &[];
const CONTROL: &[&str] = &["--no-sandbox"];
const EACCES: &str = "err 13";

fn headless_env(cmd: &mut Command) -> &mut Command {
    let runtime = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("sandbox-xdg");
    std::fs::create_dir_all(&runtime).unwrap();
    cmd.env_remove("WAYLAND_DISPLAY").env_remove("WAYLAND_SOCKET").env_remove("DISPLAY").env("XDG_RUNTIME_DIR", runtime)
}

/// How a probe came out.
#[derive(Debug, PartialEq)]
enum Outcome {
    /// The probe's own answer: "ok ..." or "err <errno>"
    Answer(String),
    /// The process was killed by this signal before answering
    Signal(i32),
    /// The process exited with this status before answering (exec replaced it)
    Exited(i32),
}

const SIGSYS: Outcome = Outcome::Signal(libc::SIGSYS);

/// A renderer started the way the broker starts one.
struct Renderer {
    child: Child,
    sock: UnixStream,
    stderr: Arc<Mutex<Vec<u8>>>,
}

impl Renderer {
    fn start(args: &[&str]) -> Renderer {
        let (ours, theirs) = UnixStream::pair().unwrap();
        ours.set_read_timeout(Some(Duration::from_secs(30))).unwrap();
        let mut cmd = Command::new(BIN);
        cmd.arg("--renderer").args(args).env_clear().stdin(Stdio::from(OwnedFd::from(theirs))).stdout(Stdio::null()).stderr(Stdio::piped());
        let mut child = headless_env(&mut cmd).spawn().unwrap();
        let stderr = Arc::new(Mutex::new(Vec::new()));
        let (mut pipe, sink) = (child.stderr.take().unwrap(), stderr.clone());
        std::thread::spawn(move || {
            let mut buf = [0u8; 4096];
            while let Ok(n @ 1..) = pipe.read(&mut buf) {
                sink.lock().unwrap().extend_from_slice(&buf[..n]);
            }
        });
        Renderer { child, sock: ours, stderr }
    }

    fn send(&mut self, msg: ToRenderer) {
        self.sock.write_all(&msg.encode()).unwrap();
    }

    /// The next message, None when the channel closed or went quiet for 30 seconds.
    fn recv(&mut self) -> Option<ToBroker> {
        let (kind, payload) = ipc::read_message(&mut self.sock, |k| ToBroker::max_len(k, 64 << 20)).ok()??;
        Some(ToBroker::decode(kind, &payload).expect("a message the codec accepts"))
    }

    fn hello(&mut self) -> Report {
        match self.recv() {
            Some(ToBroker::Hello(report)) => report,
            other => panic!("expected the renderer's report, got {other:?}; stderr {}", self.stderr()),
        }
    }

    fn probe(&mut self, action: &str) -> Outcome {
        self.send(ToRenderer::Probe(action.into()));
        match self.recv() {
            Some(ToBroker::ProbeResult(answer)) => Outcome::Answer(answer),
            Some(other) => panic!("unexpected {other:?}"),
            None => self.ended(),
        }
    }

    fn ended(&mut self) -> Outcome {
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            if let Some(status) = self.child.try_wait().unwrap() {
                return match status.signal() {
                    Some(sig) => Outcome::Signal(sig),
                    None => Outcome::Exited(status.code().unwrap_or(-1)),
                };
            }
            if Instant::now() > deadline {
                let _ = self.child.kill();
                panic!("the renderer neither answered nor ended");
            }
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    fn stderr(&self) -> String {
        String::from_utf8_lossy(&self.stderr.lock().unwrap()).into_owned()
    }

    /// A line of /proc/<pid>/status.
    fn status(&self, field: &str) -> String {
        let status = std::fs::read_to_string(format!("/proc/{}/status", self.child.id())).unwrap();
        status.lines().find_map(|l| l.strip_prefix(field).and_then(|v| v.strip_prefix(':'))).map(|v| v.trim().to_string()).unwrap_or_default()
    }
}

impl Drop for Renderer {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Run one probe in a fresh renderer, after its report.
fn probe(args: &[&str], action: &str) -> Outcome {
    let mut r = Renderer::start(args);
    r.hello();
    r.probe(action)
}

fn is_denied(outcome: &Outcome) -> bool {
    *outcome == SIGSYS || matches!(outcome, Outcome::Answer(a) if a.starts_with("err "))
}

/// A file holding a token no test prints, in a folder of its own.
struct Canary {
    dir: PathBuf,
    file: PathBuf,
    token: String,
}

impl Canary {
    fn new(name: &str) -> Canary {
        let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let token = format!("canary-{:x}", nanos ^ ((std::process::id() as u128) << 64));
        let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("sandbox-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("secret.txt");
        std::fs::write(&file, &token).unwrap();
        Canary { dir, file, token }
    }

    fn path(&self) -> &str {
        self.file.to_str().unwrap()
    }
}

impl Drop for Canary {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn landlock_in_kernel() -> bool {
    std::fs::read_to_string("/sys/kernel/security/lsm").is_ok_and(|l| l.split(',').any(|m| m.trim() == "landlock"))
}

#[test]
fn the_renderer_reports_its_lockdown_and_the_kernel_agrees() {
    let mut r = Renderer::start(SANDBOX);
    let report = r.hello();
    assert!(report.fds && report.no_new_privs && report.seccomp, "{report:?}");
    assert_eq!(report.landlock_abi > 0, landlock_in_kernel(), "{report:?}");
    assert_eq!(r.status("NoNewPrivs"), "1");
    assert_eq!(r.status("Seccomp"), "2", "filter mode");
    assert_eq!(r.status("Seccomp_filters"), "1");
    // Not dumpable: other processes of the same user, its parent included, cannot read its
    // memory or environment.
    let environ = |pid: u32| std::fs::read(format!("/proc/{pid}/environ")).map_err(|e| e.kind());
    let memory = |pid: u32| std::fs::File::open(format!("/proc/{pid}/mem")).map(drop).map_err(|e| e.kind());
    assert_eq!(environ(r.child.id()), Err(std::io::ErrorKind::PermissionDenied));
    assert_eq!(memory(r.child.id()), Err(std::io::ErrorKind::PermissionDenied));
    let limits = std::fs::read_to_string(format!("/proc/{}/limits", r.child.id())).unwrap();
    let limit = |name: &str| limits.lines().find(|l| l.starts_with(name)).map(|l| l[name.len()..].split_whitespace().take(2).collect::<Vec<_>>().join(" ")).unwrap();
    assert_eq!((limit("Max open files").as_str(), limit("Max core file size").as_str(), limit("Max file size").as_str()), ("3 3", "0 0", "0 0"));
    // Negative control: without the sandbox none of it is there.
    let mut c = Renderer::start(CONTROL);
    assert_eq!(c.hello(), Report::default());
    assert_eq!((c.status("NoNewPrivs").as_str(), c.status("Seccomp").as_str()), ("0", "0"));
    assert!(environ(c.child.id()).is_ok() && memory(c.child.id()).is_ok());
}

#[test]
fn the_renderer_ends_when_the_broker_is_killed() {
    use std::io::BufRead;
    let mut cmd = Command::new(BIN);
    cmd.args(["--headless", "--hold", PAGE]).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::piped());
    let mut browser = headless_env(&mut cmd).spawn().unwrap();
    let mut lines = std::io::BufReader::new(browser.stderr.take().unwrap()).lines();
    let first = lines.next().unwrap().unwrap();
    let pid: u32 = first.strip_prefix("sandbox on, renderer 1 (pid ").and_then(|s| s.split(')').next()).and_then(|s| s.parse().ok()).unwrap_or_else(|| panic!("{first}"));
    let alive = |pid: u32| std::fs::read_to_string(format!("/proc/{pid}/status")).is_ok_and(|s| !s.lines().any(|l| l.starts_with("State:") && l.contains("Z")));
    assert!(alive(pid));
    browser.kill().unwrap();
    browser.wait().unwrap();
    let deadline = Instant::now() + Duration::from_secs(5);
    while alive(pid) {
        assert!(Instant::now() < deadline, "renderer {pid} outlived the broker");
        std::thread::sleep(Duration::from_millis(20));
    }
}

#[test]
fn files_outside_the_allowance_cannot_be_read() {
    let canary = Canary::new("read");
    let dir = canary.dir.to_str().unwrap().to_string();
    let via_root = format!("/proc/self/root{}", canary.path());
    for action in [format!("open {}", canary.path()), format!("openat {}", canary.path()), format!("openat2 {}", canary.path()), format!("open {via_root}"), "open /etc/passwd".into()] {
        let mut r = Renderer::start(SANDBOX);
        r.hello();
        let outcome = r.probe(&action);
        assert!(outcome == Outcome::Answer(EACCES.into()) || outcome == SIGSYS, "{action}: {outcome:?}");
        assert!(!r.stderr().contains(&canary.token));
    }
    let listed = probe(SANDBOX, &format!("listdir {dir}"));
    assert!(is_denied(&listed), "{listed:?}");
    // Seccomp answers stat with EACCES too: the renderer cannot learn what exists.
    assert_eq!(probe(SANDBOX, &format!("stat {}", canary.path())), Outcome::Answer(EACCES.into()));
    // Negative control: the same probes read the token.
    for action in [format!("open {}", canary.path()), format!("openat2 {}", canary.path()), format!("open {via_root}")] {
        assert_eq!(probe(CONTROL, &action), Outcome::Answer(format!("ok {}", canary.token)), "{action}");
    }
    assert_eq!(probe(CONTROL, &format!("stat {}", canary.path())), Outcome::Answer("ok 0".into()));
}

#[test]
fn files_cannot_be_created() {
    let canary = Canary::new("create");
    let made = canary.dir.join("made");
    let outcome = probe(SANDBOX, &format!("create {}", made.display()));
    assert!(is_denied(&outcome), "{outcome:?}");
    assert!(!made.exists());
    assert!(matches!(probe(CONTROL, &format!("create {}", made.display())), Outcome::Answer(a) if a.starts_with("ok ")));
    assert!(made.exists());
}

#[test]
fn the_renderer_cannot_reach_the_network_or_local_sockets() {
    let tcp = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    tcp.set_nonblocking(true).unwrap();
    let tcp_addr = tcp.local_addr().unwrap();
    let udp = std::net::UdpSocket::bind("127.0.0.1:0").unwrap();
    udp.set_read_timeout(Some(Duration::from_millis(300))).unwrap();
    let udp_addr = udp.local_addr().unwrap();
    let canary = Canary::new("sk");
    let path = canary.dir.join("sock");
    let unix = UnixListener::bind(&path).unwrap();
    unix.set_nonblocking(true).unwrap();
    let name = format!("evolve-sandbox-test-{}", std::process::id());
    let abstract_listener = {
        use std::os::linux::net::SocketAddrExt;
        UnixListener::bind_addr(&std::os::unix::net::SocketAddr::from_abstract_name(&name).unwrap()).unwrap()
    };
    abstract_listener.set_nonblocking(true).unwrap();
    let actions = [format!("tcp {tcp_addr}"), format!("udp {udp_addr}"), format!("unix {}", path.display()), format!("abstract {name}")];
    for action in &actions {
        assert_eq!(probe(SANDBOX, action), SIGSYS, "{action}");
    }
    assert!(tcp.accept().is_err() && unix.accept().is_err() && abstract_listener.accept().is_err(), "nothing connected");
    assert!(udp.recv_from(&mut [0u8; 16]).is_err(), "nothing arrived");
    // Negative control: each one connects.
    for action in &actions {
        assert_eq!(probe(CONTROL, action), Outcome::Answer("ok".into()), "{action}");
    }
    std::thread::sleep(Duration::from_millis(50));
    assert!(tcp.accept().is_ok() && unix.accept().is_ok() && abstract_listener.accept().is_ok());
    assert_eq!(udp.recv_from(&mut [0u8; 16]).unwrap().0, 5);
}

#[test]
fn the_renderer_cannot_start_programs() {
    assert_eq!(probe(SANDBOX, "exec /bin/true"), SIGSYS);
    assert_eq!(probe(SANDBOX, "spawn /bin/true"), SIGSYS);
    // Negative control: exec replaces the renderer with /bin/true, which exits 0.
    assert_eq!(probe(CONTROL, "exec /bin/true"), Outcome::Exited(0));
    assert_eq!(probe(CONTROL, "spawn /bin/true"), Outcome::Answer("ok".into()));
}

#[test]
fn the_renderer_cannot_reach_other_processes() {
    let mut other = Command::new("sleep").arg("60").spawn().unwrap();
    let pid = other.id();
    for action in ["ptrace", "vmread", "kill", "pidfd"] {
        assert_eq!(probe(SANDBOX, &format!("{action} {pid}")), SIGSYS, "{action}");
    }
    let tracer = std::fs::read_to_string(format!("/proc/{pid}/status")).unwrap();
    assert!(tracer.lines().any(|l| l.split_whitespace().collect::<Vec<_>>() == ["TracerPid:", "0"]));
    assert!(other.try_wait().unwrap().is_none(), "still running");
    // Negative control: without the sandbox it can signal the process and get a handle on it.
    // (ptrace and process_vm_readv are refused by Yama either way, with EPERM, not SIGSYS.)
    assert_eq!(probe(CONTROL, &format!("kill {pid}")), Outcome::Answer("ok 0".into()));
    assert!(matches!(probe(CONTROL, &format!("pidfd {pid}")), Outcome::Answer(a) if a.starts_with("ok ")));
    for action in ["ptrace", "vmread"] {
        assert!(matches!(probe(CONTROL, &format!("{action} {pid}")), Outcome::Answer(_)), "{action}");
    }
    let _ = other.kill();
    let _ = other.wait();
}

#[test]
fn kernel_interfaces_the_engine_does_not_need_are_closed() {
    for action in ["tiocsti", "io_uring", "mmap-exec", "mprotect-exec", "memfd", "socketpair", "pipe", "thread", "prctl"] {
        assert_eq!(probe(SANDBOX, action), SIGSYS, "{action}");
        // Negative control: each is at least allowed to run and answer.
        let control = probe(CONTROL, action);
        assert!(matches!(control, Outcome::Answer(_)), "{action}: {control:?}");
    }
    assert!(matches!(probe(CONTROL, "mprotect-exec"), Outcome::Answer(a) if a == "ok 0"));
    assert!(matches!(probe(CONTROL, "thread"), Outcome::Answer(a) if a == "ok"));
}

/// Start a renderer holding an extra descriptor for the canary without close-on-exec, as a
/// careless parent might leak one.
fn with_leaked_fd(args: &[&str], canary: &Canary) -> (Renderer, i32) {
    let file = std::fs::File::open(&canary.file).unwrap();
    // SAFETY: dup of a descriptor this function owns; the copy (which has no close-on-exec flag,
    // so the renderer inherits it) is closed below, after the renderer has started. The tests
    // run one at a time, so no other child can inherit it meanwhile.
    let leaked = unsafe { libc::dup(file.as_raw_fd()) };
    assert!(leaked > 2);
    let r = Renderer::start(args);
    // SAFETY: closes the copy made above, which nothing else uses.
    unsafe { libc::close(leaked) };
    (r, leaked)
}

#[test]
fn inherited_descriptors_are_closed() {
    let canary = Canary::new("fds");
    let (mut r, leaked) = with_leaked_fd(SANDBOX, &canary);
    r.hello();
    assert_eq!(r.probe("fds"), Outcome::Answer("ok []".into()));
    // Negative control: without the sandbox the descriptor is there and reads the token.
    let (mut c, leaked2) = with_leaked_fd(CONTROL, &canary);
    c.hello();
    assert!(matches!(c.probe("fds"), Outcome::Answer(a) if a.contains(&leaked2.to_string())));
    assert_eq!(c.probe(&format!("readfd {leaked2}")), Outcome::Answer(format!("ok {}", canary.token)));
    let _ = leaked;
}

/// Each layer alone, so a regression in one is not hidden by another.
#[test]
fn each_layer_holds_on_its_own() {
    let canary = Canary::new("layers");
    let open = format!("open {}", canary.path());
    let create = format!("create {}", canary.dir.join("made").display());
    let tcp = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let connect = format!("tcp {}", tcp.local_addr().unwrap());

    // Landlock alone (with no_new_privs, which it needs).
    let mut r = Renderer::start(&["--layers=landlock"]);
    let report = r.hello();
    assert!(report.no_new_privs && !report.seccomp && !report.fds, "{report:?}");
    if landlock_in_kernel() {
        assert!(report.landlock_abi > 0);
        assert_eq!(r.status("Seccomp"), "0");
        assert_eq!(r.probe(&open), Outcome::Answer(EACCES.into()));
        assert_eq!(r.probe(&create), Outcome::Answer(EACCES.into()));
        assert!(!canary.dir.join("made").exists());
        assert!(matches!(r.probe(&connect), Outcome::Answer(a) if a.starts_with("err ")), "TCP (Landlock ABI 4 and later)");
        let abstract_listener = {
            use std::os::linux::net::SocketAddrExt;
            let name = format!("evolve-sandbox-layers-{}", std::process::id());
            let listener = UnixListener::bind_addr(&std::os::unix::net::SocketAddr::from_abstract_name(&name).unwrap()).unwrap();
            (listener, name)
        };
        let udp = std::net::UdpSocket::bind("127.0.0.1:0").unwrap();
        if report.landlock_abi >= 6 {
            assert_eq!(r.probe(&format!("abstract {}", abstract_listener.1)), Outcome::Answer("err 1".into()), "abstract sockets (Landlock ABI 6 and later)");
        }
        if report.landlock_abi >= 10 {
            assert!(matches!(r.probe(&format!("udp {}", udp.local_addr().unwrap())), Outcome::Answer(a) if a.starts_with("err ")), "UDP (Landlock ABI 10 and later)");
        }
        // What Landlock does not cover, and seccomp does: metadata of files that exist.
        assert_eq!(r.probe(&format!("stat {}", canary.path())), Outcome::Answer("ok 0".into()));
        assert_eq!(r.probe("exec /bin/true"), Outcome::Answer(EACCES.into()));
    }

    // Seccomp alone (with no_new_privs).
    let mut r = Renderer::start(&["--layers=seccomp"]);
    let report = r.hello();
    assert!(report.no_new_privs && report.seccomp && report.landlock_abi == 0 && !report.fds, "{report:?}");
    assert_eq!(r.probe(&open), Outcome::Answer(EACCES.into()));
    assert_eq!(r.probe(&connect), SIGSYS);
    assert_eq!(probe(&["--layers=seccomp"], "exec /bin/true"), SIGSYS);

    // Descriptors and limits alone: no descriptors past 2, no room for new ones, and (the point
    // of the other layers) files still open.
    let (mut r, _) = with_leaked_fd(&["--layers=fds"], &canary);
    let report = r.hello();
    assert!(report.fds && !report.no_new_privs && !report.seccomp, "{report:?}");
    assert_eq!(r.status("NoNewPrivs"), "0");
    assert_eq!(r.probe("fds"), Outcome::Answer("ok []".into()));
    assert_eq!(r.probe("pipe"), Outcome::Answer("err 24".into()), "EMFILE");
    assert_eq!(r.probe(&open), Outcome::Answer("err 24".into()), "no descriptor free even for an allowed open");
}

/// The two fail-closed gates, each on its own. A renderer whose required layer failed exits after
/// its report without reading anything, though the test, playing a broker that ignores the
/// report, asks it to run a probe. And the broker loads no page in a renderer whose report says
/// so, even one that stays (`seccomp,stay`, debug builds only).
#[test]
fn a_renderer_without_a_required_layer_loads_no_page() {
    let mut r = Renderer::start(&["--test-fail=seccomp"]);
    let report = r.hello();
    assert!(report.fds && report.no_new_privs && !report.seccomp && report.problems == "seccomp left out for a test", "{report:?}");
    // It may have exited already, so the probe may not even reach it.
    let _ = r.sock.write_all(&ToRenderer::Probe("env".into()).encode());
    assert!(r.recv().is_none(), "it read the probe");
    assert_eq!(r.ended(), Outcome::Exited(1));
    // Control: one that stays answers.
    let mut c = Renderer::start(&["--test-fail=seccomp,stay"]);
    assert!(!c.hello().seccomp);
    assert!(matches!(c.probe("env"), Outcome::Answer(a) if a.starts_with("ok ")));
    // The broker's gate alone, then with the renderer's: no page, no renderer replaced, exit 3.
    for fail in ["seccomp,stay", "seccomp"] {
        let (out, stdout, stderr) = browser(&["--dump-text", "--renderer-fail", fail, PAGE], &[]);
        assert_eq!(out.status.code(), Some(3), "{fail}: {stderr}");
        assert!(stderr.lines().any(|l| l.starts_with("error sandbox failed (seccomp left out for a test). Pages are not loaded")), "{fail}: {stderr}");
        assert!(!stdout.contains("page text") && !stderr.contains("renderer 1 ended") && !stderr.contains("renderer 2"), "{fail}: {stdout}\n{stderr}");
    }
}

/// The renderer still does its job: a page with a script that uses cookies and fetch, every
/// request going through the test standing in for the broker.
#[test]
fn a_sandboxed_renderer_still_renders_pages() {
    let mut r = Renderer::start(SANDBOX);
    r.hello();
    r.send(ToRenderer::Init(Init { first_page: true, javascript: true, width: 320, height: 200, dpr: 1.0, timeout_ms: 20_000.0, headless: None }));
    r.send(ToRenderer::Cmd(Cmd::Navigate("https://site.test/".into())));
    let page = "<!doctype html><body style=\"background:#123456\"><script>document.cookie = \"a=1\"; document.title = \"c:\" + document.cookie; fetch(\"/x\").then(r => r.text()).then(t => { document.title += \" x:\" + t })</script>";
    let respond = |url: &url::Url, body: &str| Ok(FetchResponse { url: url.clone(), status: 200, status_text: "OK".into(), headers: vec![("content-type".into(), "text/html".into())], body: body.as_bytes().to_vec(), redirected: false });
    let (mut cookies, mut title, mut painted, mut fetched) = (String::new(), String::new(), false, vec![]);
    let mut seen = vec![];
    let deadline = Instant::now() + Duration::from_secs(60);
    while !(title == "c:a=1 x:ok" && painted) {
        assert!(Instant::now() < deadline, "title {title:?}, painted {painted}, fetched {fetched:?}");
        let Some(msg) = r.recv() else { panic!("no message: title {title:?}, painted {painted}, fetched {fetched:?}, seen {seen:?}, stderr {}", r.stderr()) };
        seen.push(format!("{msg:?}").chars().take(80).collect::<String>());
        match msg {
            ToBroker::FirstUrl(req) => r.send(ToRenderer::FirstUrlIs(req.url.to_string())),
            ToBroker::Fetch { id, req } => {
                fetched.push(req.url.to_string());
                let body = if req.url.path() == "/x" { "ok" } else { page };
                r.send(ToRenderer::FetchDone { id, result: respond(&req.url, body) });
            }
            ToBroker::GetCookies(_) => r.send(ToRenderer::CookiesAre(cookies.clone())),
            ToBroker::SetCookie { value, .. } => cookies = value,
            ToBroker::Event(OutEvent::Title { title: t }) => title = t,
            ToBroker::Frame { width, height, rgba, .. } => {
                assert_eq!((width, height, rgba.len()), (320, 200, 320 * 200 * 4));
                painted |= rgba.chunks(4).any(|p| p[..3] == [0x12, 0x34, 0x56]);
            }
            _ => {}
        }
    }
    assert_eq!(fetched[0], "https://site.test/");
    assert!(fetched.iter().any(|u| u == "https://site.test/x"), "{fetched:?}");
    assert!(r.child.try_wait().unwrap().is_none(), "still running");
    // It may be sending a frame the test has not read; read on until it closes the channel.
    r.send(ToRenderer::Shutdown);
    while r.recv().is_some() {}
    assert_eq!(r.ended(), Outcome::Exited(0));
}

/// The real program, headless: the broker and its renderers.
fn browser(args: &[&str], envs: &[(&str, &str)]) -> (Output, String, String) {
    let mut cmd = Command::new(BIN);
    cmd.args(["--headless", "--timeout", "20"]).args(args).stdin(Stdio::null());
    for (k, v) in envs {
        cmd.env(k, v);
    }
    let out = headless_env(&mut cmd).output().unwrap();
    let (stdout, stderr) = (String::from_utf8_lossy(&out.stdout).into_owned(), String::from_utf8_lossy(&out.stderr).into_owned());
    (out, stdout, stderr)
}

const PAGE: &str = "data:text/html,<title>T</title><p>page text";

#[test]
fn the_browser_says_whether_pages_are_sandboxed() {
    let (out, stdout, stderr) = browser(&["--dump-text", PAGE], &[]);
    assert!(out.status.success(), "{stderr}");
    assert!(stderr.lines().next().unwrap().starts_with("sandbox on, renderer 1 (pid "), "{stderr}");
    assert!(stdout.contains("page text"));
    let (out, stdout, stderr) = browser(&["--no-sandbox", "--dump-text", PAGE], &[]);
    assert!(out.status.success());
    assert!(stderr.starts_with("sandbox off with --no-sandbox"), "{stderr}");
    assert!(stdout.contains("page text"));
}

#[test]
fn the_renderer_gets_an_empty_environment() {
    let (out, _, stderr) = browser(&["--renderer-probe", "env", PAGE], &[("EVOLVE_SANDBOX_CANARY", "do-not-pass")]);
    assert!(out.status.success(), "{stderr}");
    assert!(stderr.contains("probe ok 0"), "{stderr}");
}

/// A renderer that sends what no honest one would, crashes or is stopped by the sandbox: the
/// broker ends it (if it has not ended), says so, and shows the stopped page in a new renderer.
#[test]
fn the_broker_survives_hostile_and_crashed_renderers() {
    let cases = [
        ("send-huge", "it sent a bad message"),
        ("send-unknown", "it sent a bad message"),
        ("send-truncated", "it sent a bad message (the stream ended inside a message)"),
        ("send-bad-utf8", "it sent a bad message"),
        ("send-wrong-frame", "it sent a 3x3 frame, not the size asked for (killed)"),
        ("send-network-event", "it sent a network event"),
        ("flood-fetch", "it sent more than 16 requests at once (killed)"),
        ("abort", "it closed its channel (signal 6)"),
        ("overflow", "it closed its channel"),
        ("exec /bin/true", "it closed its channel (stopped by the sandbox for a system call"),
    ];
    for (action, expect) in cases {
        let started = Instant::now();
        let (out, stdout, stderr) = browser(&["--dump-text", "--renderer-probe", action, PAGE], &[]);
        assert!(out.status.success(), "{action}: {:?}\n{stderr}", out.status);
        let line = stderr.lines().find(|l| l.starts_with("error renderer 1 ended because ")).unwrap_or_else(|| panic!("{action}: no end reported\n{stderr}"));
        assert!(line.contains(expect), "{action}: {line}");
        assert!(stderr.contains("sandbox on, renderer 2 (pid "), "{action}: a new renderer\n{stderr}");
        assert!(stdout.contains("The engine stopped again"), "{action}: the stopped page\n{stdout}");
        assert!(started.elapsed() < Duration::from_secs(30), "{action}: took {:?}", started.elapsed());
    }
    // Text a renderer sends cannot drive the terminal.
    let (_, _, stderr) = browser(&["data:text/html,<script>console.error('a\\x1b]0;evil\\x07b')</script>"], &[]);
    assert!(!stderr.contains('\u{1b}') && !stderr.contains('\u{7}'), "{stderr:?}");
}

/// A renderer that makes the broker hold memory for it: questions it never reads the answers to,
/// or requests whose bodies together are too large. Each is ended and replaced.
#[test]
fn the_broker_ends_renderers_that_make_it_hold_memory() {
    let cases = [
        ("flood-questions", "it asked for cookies or an address again before reading the answer (killed)"),
        ("flood-big-requests", "it sent more than 40 MB of requests at once (killed)"),
    ];
    let mut failed = vec![];
    for (action, expect) in cases {
        let (out, stdout, stderr) = browser(&["--dump-text", "--renderer-probe", action, PAGE], &[]);
        let line = stderr.lines().find(|l| l.starts_with("error renderer 1 ended because ")).unwrap_or("no end reported");
        if !(out.status.success() && line.contains(expect) && stderr.contains("sandbox on, renderer 2 (pid ") && stdout.contains("The engine stopped again")) {
            failed.push(format!("{action}: {:?} {line}", out.status));
        }
    }
    assert!(failed.is_empty(), "{failed:#?}");
}

/// The lines a renderer makes the broker print about its frames and settling are limited like its
/// text (100 a second), and a headless run prints one text dump however often one is sent.
#[test]
fn a_renderer_cannot_flood_stderr_or_stdout_with_status_and_results() {
    let (out, stdout, stderr) = browser(&["--dump-text", "--size", "1x1", "--renderer-probe", "flood-lines", PAGE], &[]);
    assert!(out.status.success() && stdout.contains("page text"), "{stderr}");
    let lines = stderr.lines().filter(|l| l.starts_with("frame ") || l.starts_with("settled ")).count();
    // 600 sent in well under a second, then the page's own few.
    assert!((1..=110).contains(&lines), "{lines} lines\n{stderr}");
    let (out, stdout, stderr) = browser(&["--dump-text", "--renderer-probe", "repeat-results", PAGE], &[]);
    assert!(out.status.success(), "{stderr}");
    assert_eq!(stdout.matches("repeated").count(), 1, "{stdout}");
}

/// Addresses a renderer reports reach the terminal and the address strip as the URL parser
/// wrote them, with control characters percent-encoded, not as the renderer sent them.
#[test]
fn addresses_from_a_renderer_are_shown_as_parsed() {
    let (out, _, stderr) = browser(&["--verbose", "--renderer-probe", "send-url-escape", PAGE], &[]);
    assert!(out.status.success(), "{stderr}");
    assert!(stderr.lines().any(|l| l == "url https://a.test/#%1B]52;c;aGk=%07end"), "{stderr}");
}
