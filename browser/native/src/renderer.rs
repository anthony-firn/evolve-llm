//! The renderer process (Linux): one engine, locked down before it reads anything from the web,
//! talking to the broker over the Unix socket it was given as fd 0 and nothing else. Started by
//! the broker as `evolve-browser-native --renderer`.
//!
//! Order: check the channel, then (main thread) close inherited descriptors, set limits,
//! no_new_privs and Landlock; start the engine thread (256 MB stack, as before); there build the
//! engine, install seccomp for the whole process, report to the broker with `Hello`, and only
//! then read `Init` and the first page.

use crate::ipc::{self, Init, Report, ToBroker, ToRenderer, MAX_IN_FLIGHT, MAX_REQUEST_BYTES};
use crate::sandbox::{self, Layers};
use crate::session::{self, Driver};
use evolve_browser::engine::Engine;
use evolve_browser::host::{self, Loader};
use evolve_browser::net::{FetchRequest, FetchResponse};
use std::cell::{Cell, RefCell};
use std::collections::{HashMap, VecDeque};
use std::fs::File;
use std::io::Write;
use std::os::fd::FromRawFd;
use std::rc::Rc;
use url::Url;

pub fn main(args: &[String]) -> ! {
    let mut layers = Layers::ALL;
    #[cfg_attr(not(debug_assertions), allow(unused_mut))]
    let mut fail = Fail::default();
    for arg in args {
        match arg.as_str() {
            "--renderer" => {}
            "--no-sandbox" => layers = Layers::NONE,
            #[cfg(debug_assertions)]
            s if s.starts_with("--layers=") => layers = Layers::parse(&s["--layers=".len()..]).unwrap_or_else(|| exit_with("unknown layer", 2)),
            #[cfg(debug_assertions)]
            s if s.starts_with("--test-fail=") => fail = Fail::parse(&s["--test-fail=".len()..]).unwrap_or_else(|| exit_with("unknown test failure", 2)),
            _ => exit_with("unknown renderer option", 2),
        }
    }
    if !sandbox::channel_ok() {
        exit_with("error the renderer is started by the browser, with its channel as standard input", 2);
    }
    let mut report = Report::default();
    sandbox::prepare(layers, &mut report);
    let engine = std::thread::Builder::new().name("engine".into()).stack_size(session::ENGINE_STACK).spawn(move || engine_thread(layers, report, fail));
    match engine {
        // The engine thread ends the process itself; getting here means it panicked.
        Ok(handle) => {
            let _ = handle.join();
            std::process::exit(1)
        }
        Err(e) => exit_with(&format!("error engine thread {e}"), 1),
    }
}

fn exit_with(message: &str, code: i32) -> ! {
    eprintln!("{message}");
    std::process::exit(code)
}

/// Debug builds only, for the tests of the two fail-closed gates (`--test-fail=`): leave seccomp
/// out while asking for it, so the report says a required layer failed, and with `stay` read
/// pages anyway, so the broker's refusal is tested on its own. Always off in other builds.
#[derive(Debug, Clone, Copy, Default)]
struct Fail {
    seccomp: bool,
    stay: bool,
}

impl Fail {
    #[cfg(debug_assertions)]
    fn parse(what: &str) -> Option<Fail> {
        match what {
            "seccomp" => Some(Fail { seccomp: true, stay: false }),
            "seccomp,stay" => Some(Fail { seccomp: true, stay: true }),
            _ => None,
        }
    }
}

fn engine_thread(layers: Layers, mut report: Report, fail: Fail) {
    // Built before seccomp: nothing from the web has been read yet.
    let engine = Engine::new(session::fonts(&[]), None);
    if cfg!(debug_assertions) && fail.seccomp {
        report.problems = "seccomp left out for a test".into();
    } else if layers.seccomp {
        sandbox::seccomp(&mut report);
    }
    // SAFETY: fd 0 is the channel (checked by channel_ok) and this File becomes its only user:
    // nothing in this process reads standard input.
    let chan = Rc::new(Channel { file: RefCell::new(unsafe { File::from_raw_fd(0) }), queued: RefCell::default() });
    let failed = sandbox::required_failed(layers, &report);
    chan.send(&ToBroker::Hello(report));
    // Fail closed without the broker's say: the report tells it why, and no page is read.
    if failed && !(cfg!(debug_assertions) && fail.stay) {
        exit_with("error the renderer could not lock itself down", 1);
    }
    let init = loop {
        match chan.recv_blocking() {
            ToRenderer::Init(init) => break init,
            ToRenderer::Shutdown => std::process::exit(0),
            #[cfg(debug_assertions)]
            ToRenderer::Probe(action) => probe::run(&chan, &action),
            _ => {}
        }
    };
    serve(chan, engine, init)
}

thread_local! {
    static WOKEN: Cell<bool> = const { Cell::new(false) };
}

fn serve(chan: Rc<Channel>, mut engine: Engine, init: Init) -> ! {
    let loader = Rc::new(IpcLoader { chan: chan.clone(), next: Cell::new(1), waiting: RefCell::default(), open_bytes: Cell::new(0), queued: RefCell::default() });
    let dyn_loader: Rc<dyn Loader> = loader.clone();
    host::LOADER.with(|l| *l.borrow_mut() = Some(dyn_loader));
    host::WAKER.with(|w| *w.borrow_mut() = Some(Box::new(|| WOKEN.with(|f| f.set(true)))));
    session::start_engine(&mut engine, init.javascript, init.width, init.height, init.dpr);
    let mut driver = Driver::new(init.timeout_ms, init.first_page);
    let mut wait_ms = 0.0;
    loop {
        if let Some(msg) = chan.recv(wait_ms) {
            handle(msg, &mut driver, &loader, &chan);
            while let Some(msg) = chan.recv(0.0) {
                handle(msg, &mut driver, &loader, &chan);
            }
        }
        WOKEN.with(|f| f.set(false));
        let step = driver.step(&mut engine);
        let (w, h) = engine.frame_size();
        if step.blank && w > 0 {
            chan.send_bytes(&ipc::frame_message(w, h, 0.0, &vec![255; (w * h * 4) as usize]));
        }
        for event in step.events {
            chan.send(&ToBroker::Event(event));
        }
        if let (true, Some(rgba)) = (step.frame, engine.last_frame()) {
            chan.send_bytes(&ipc::frame_message(w, h, engine.last_paint_ms, rgba));
        }
        if let Some(s) = step.settled {
            chan.send(&ToBroker::Settled { secs: s.secs, timed_out: s.timed_out, paints: s.paints, median_ms: s.median_ms });
            if let Some(run) = &init.headless {
                let (scroll, text) = session::finish(&mut engine, run, |engine| {
                    let (w, h) = engine.frame_size();
                    chan.send(&ToBroker::Shot(engine.last_frame().map(|rgba| (w, h, rgba.to_vec()))));
                });
                if let Some(s) = scroll {
                    chan.send(&ToBroker::Scroll(s));
                }
                if let Some((title, url, text)) = text {
                    chan.send(&ToBroker::Snapshot { title, url, text });
                }
                chan.send(&ToBroker::Finished);
            }
        }
        wait_ms = if WOKEN.with(|f| f.get()) { 0.0 } else { step.wait_ms };
    }
}

fn handle(msg: ToRenderer, driver: &mut Driver, loader: &IpcLoader, #[allow(unused)] chan: &Channel) {
    match msg {
        ToRenderer::Cmd(cmd) => driver.push(cmd),
        ToRenderer::FetchDone { id, result } => loader.done(id, result),
        ToRenderer::Shutdown => std::process::exit(0),
        #[cfg(debug_assertions)]
        ToRenderer::Probe(action) => probe::run(chan, &action),
        // Init again, or a reply nobody waits for any more.
        ToRenderer::Init(_) | ToRenderer::FirstUrlIs(_) | ToRenderer::CookiesAre(_) => {}
    }
}

/// The renderer's end of the channel. Writes block until the broker has read them; the broker
/// always reads, so that is never for long. A closed channel means the broker has gone: exit.
struct Channel {
    file: RefCell<File>,
    /// Messages that arrived while waiting for a reply.
    queued: RefCell<VecDeque<ToRenderer>>,
}

impl Channel {
    fn send(&self, msg: &ToBroker) {
        self.send_bytes(&msg.encode());
    }

    fn send_bytes(&self, bytes: &[u8]) {
        if self.file.borrow_mut().write_all(bytes).is_err() {
            std::process::exit(0);
        }
    }

    /// The next message, waiting up to `ms` for one.
    fn recv(&self, ms: f64) -> Option<ToRenderer> {
        if let Some(msg) = self.queued.borrow_mut().pop_front() {
            return Some(msg);
        }
        readable(ms).then(|| self.read())
    }

    fn recv_blocking(&self) -> ToRenderer {
        match self.queued.borrow_mut().pop_front() {
            Some(msg) => msg,
            None => self.read(),
        }
    }

    fn read(&self) -> ToRenderer {
        let mut file = self.file.borrow_mut();
        match ipc::read_message(&mut *file, ToRenderer::max_len) {
            Ok(Some((kind, payload))) => match ToRenderer::decode(kind, &payload) {
                Ok(msg) => msg,
                Err(e) => exit_with(&format!("error bad message from the broker ({e})"), 1),
            },
            Ok(None) => std::process::exit(0),
            Err(e) => exit_with(&format!("error reading from the broker ({e})"), 1),
        }
    }

    /// Send `msg` and wait for the reply `want` picks out, keeping everything else for later.
    fn request(&self, msg: &ToBroker, want: impl Fn(&ToRenderer) -> bool) -> ToRenderer {
        self.send(msg);
        loop {
            let reply = self.read();
            if want(&reply) {
                return reply;
            }
            self.queued.borrow_mut().push_back(reply);
        }
    }
}

/// Whether the channel has something to read (or has closed) within `ms` milliseconds.
fn readable(ms: f64) -> bool {
    let mut fd = libc::pollfd { fd: 0, events: libc::POLLIN, revents: 0 };
    let timeout = ms.clamp(0.0, i32::MAX as f64).ceil() as libc::c_int;
    // SAFETY: poll reads and writes one pollfd owned by this frame.
    unsafe { libc::poll(&mut fd, 1, timeout) > 0 }
}

type Done = Box<dyn FnOnce(Result<FetchResponse, String>)>;

/// The engine's loader in a renderer: every request, cookie and address question goes to the
/// broker, which owns the network client and the cookie jar.
struct IpcLoader {
    chan: Rc<Channel>,
    next: Cell<u32>,
    /// Open requests and their `ipc::request_size`, which together stay within the broker's
    /// MAX_IN_FLIGHT and MAX_REQUEST_BYTES.
    waiting: RefCell<HashMap<u32, (Done, usize)>>,
    open_bytes: Cell<usize>,
    queued: RefCell<VecDeque<(FetchRequest, Done)>>,
}

/// Which waiting request goes first, as the network client orders its own queue: documents,
/// stylesheets and fonts before scripts and data, images last.
fn priority(dest: &str) -> u8 {
    match dest {
        "document" => 0,
        "style" => 1,
        "font" => 2,
        "script" | "empty" => 3,
        _ => 4,
    }
}

impl IpcLoader {
    fn fits(&self, size: usize) -> bool {
        self.waiting.borrow().len() < MAX_IN_FLIGHT && self.open_bytes.get() + size <= MAX_REQUEST_BYTES
    }

    fn send(&self, req: FetchRequest, done: Done) {
        let id = self.next.get();
        self.next.set(id.wrapping_add(1));
        let size = ipc::request_size(&req);
        self.open_bytes.set(self.open_bytes.get() + size);
        self.waiting.borrow_mut().insert(id, (done, size));
        self.chan.send(&ToBroker::Fetch { id, req });
    }

    fn done(&self, id: u32, result: Result<FetchResponse, String>) {
        let done = self.waiting.borrow_mut().remove(&id);
        if let Some((done, size)) = done {
            self.open_bytes.set(self.open_bytes.get() - size);
            done(result);
        }
        // The first of the most urgent waiting requests, when it fits; a large one is not passed
        // over for ever by smaller ones.
        loop {
            let mut queued = self.queued.borrow_mut();
            let Some(next) = (0..queued.len()).min_by_key(|&i| priority(queued[i].0.dest)) else { break };
            if !self.fits(ipc::request_size(&queued[next].0)) {
                break;
            }
            let (req, done) = queued.remove(next).unwrap();
            drop(queued);
            self.send(req, done);
        }
    }
}

impl Loader for IpcLoader {
    fn fetch(&self, req: FetchRequest, done: Done) {
        if !ipc::request_fits(&req) {
            return done(Err("The request is too large".into()));
        }
        if self.queued.borrow().is_empty() && self.fits(ipc::request_size(&req)) {
            self.send(req, done);
        } else {
            self.queued.borrow_mut().push_back((req, done));
        }
    }

    fn first_url(&self, req: &FetchRequest) -> Url {
        if !ipc::request_fits(req) {
            return req.url.clone();
        }
        match self.chan.request(&ToBroker::FirstUrl(req.clone()), |m| matches!(m, ToRenderer::FirstUrlIs(_))) {
            ToRenderer::FirstUrlIs(url) => Url::parse(&url).unwrap_or_else(|_| req.url.clone()),
            _ => unreachable!(),
        }
    }

    fn script_cookies(&self, url: &Url) -> String {
        match self.chan.request(&ToBroker::GetCookies(url.clone()), |m| matches!(m, ToRenderer::CookiesAre(_))) {
            ToRenderer::CookiesAre(cookies) => cookies,
            _ => unreachable!(),
        }
    }

    fn set_script_cookie(&self, url: &Url, value: &str) {
        self.chan.send(&ToBroker::SetCookie { url: url.clone(), value: value.to_string() });
    }
}

/// Debug builds only: actions that stand in for code a page got to run inside the renderer,
/// for the sandbox tests (`tests/sandbox.rs`). Each answers with a `ProbeResult`, "ok ..." or
/// "err <errno>", unless the sandbox ends the process first.
#[cfg(debug_assertions)]
mod probe {
    use super::*;
    use std::ffi::CString;

    fn errno() -> i32 {
        std::io::Error::last_os_error().raw_os_error().unwrap_or(0)
    }

    fn result(r: libc::c_long) -> String {
        if r < 0 {
            format!("err {}", errno())
        } else {
            format!("ok {r}")
        }
    }

    /// Read what an opened descriptor holds (the canary's token, in the tests' controls).
    fn contents(fd: libc::c_long) -> String {
        if fd < 0 {
            return format!("err {}", errno());
        }
        let mut buf = [0u8; 256];
        // SAFETY: reads at most buf.len() bytes into a buffer owned by this frame, from a
        // descriptor this function opened and closes.
        let n = unsafe { libc::read(fd as libc::c_int, buf.as_mut_ptr() as *mut libc::c_void, buf.len()) };
        unsafe { libc::close(fd as libc::c_int) };
        format!("ok {}", String::from_utf8_lossy(&buf[..n.max(0) as usize]))
    }

    fn io<T>(r: std::io::Result<T>) -> String {
        match r {
            Ok(_) => "ok".into(),
            Err(e) => format!("err {}", e.raw_os_error().unwrap_or(0)),
        }
    }

    #[allow(unconditional_recursion)]
    fn recurse(n: u64) -> u64 {
        let pad = [n; 64];
        std::hint::black_box(&pad);
        recurse(n + 1) + pad[0]
    }

    /// Bytes for the broker that no renderer running this code would send.
    fn hostile(name: &str) -> Option<Vec<u8>> {
        let event = |title: &[u8]| {
            let mut m = ((title.len() + 6) as u32).to_le_bytes().to_vec();
            m.push(7);
            m.push(1);
            m.extend_from_slice(&(title.len() as u32).to_le_bytes());
            m.extend_from_slice(title);
            m
        };
        Some(match name {
            "send-huge" => vec![0xff, 0xff, 0xff, 0xff, 7],
            "send-unknown" => vec![1, 0, 0, 0, 250],
            "send-truncated" => vec![100, 0, 0, 0, 7, 1, 2],
            "send-bad-utf8" => event(&[0xff, 0xfe, b'x']),
            "send-wrong-frame" => ipc::frame_message(3, 3, 1.0, &[0; 36]),
            "send-network-event" => ToBroker::Event(host::OutEvent::Network { route: "tor".into(), state: "ready".into(), detail: String::new() }).encode(),
            "flood-fetch" => {
                let req = FetchRequest::get(Url::parse("data:,x").unwrap(), None, evolve_browser::net::Mode::NoCors, "image");
                let mut all = vec![];
                for id in 0..10_000 {
                    all.extend(ToBroker::Fetch { id, req: req.clone() }.encode());
                }
                all
            }
            // Cookie and first-address questions, one after another, without reading an answer.
            "flood-questions" => {
                let url = Url::parse("https://a.test/").unwrap();
                let nav = FetchRequest::get(url.clone(), None, evolve_browser::net::Mode::Navigate, "document");
                let mut all = vec![];
                for i in 0..50_000 {
                    all.extend(if i % 2 == 0 { ToBroker::GetCookies(url.clone()).encode() } else { ToBroker::FirstUrl(nav.clone()).encode() });
                }
                all
            }
            // A few requests, each within the caps, whose bodies together are too large. The first
            // asks for a reply larger than the socket holds, so with nothing read the replies
            // after it stay with the broker and their requests stay open.
            "flood-big-requests" => {
                let big = Url::parse(&format!("data:,{}", "x".repeat(1 << 20))).unwrap();
                let mut all = ToBroker::Fetch { id: 0, req: FetchRequest::get(big, None, evolve_browser::net::Mode::NoCors, "image") }.encode();
                let mut req = FetchRequest::get(Url::parse("data:,x").unwrap(), None, evolve_browser::net::Mode::Cors, "empty");
                req.method = "POST".into();
                req.body = vec![b'x'; 15 << 20];
                for id in 1..4 {
                    all.extend(ToBroker::Fetch { id, req: req.clone() }.encode());
                }
                all
            }
            // Frames of the size a `--size 1x1` run asks for and settled notices, many a second.
            "flood-lines" => {
                let mut all = vec![];
                for _ in 0..300 {
                    all.extend(ipc::frame_message(1, 1, 0.0, &[255; 4]));
                    all.extend(ToBroker::Settled { secs: 0.0, timed_out: false, paints: 0, median_ms: 0.0 }.encode());
                }
                all
            }
            // A headless text dump again and again, then the end of the run.
            "repeat-results" => {
                let mut all = vec![];
                for _ in 0..3 {
                    all.extend(ToBroker::Snapshot { title: "repeated".into(), url: String::new(), text: "x".into() }.encode());
                }
                all.extend(ToBroker::Finished.encode());
                all
            }
            // An address with ESC and BEL in it, as a string that was never parsed.
            "send-url-escape" => ToBroker::Event(host::OutEvent::Url { url: "https://a.test/#\u{1b}]52;c;aGk=\u{7}end".into(), can_back: false, can_forward: false }).encode(),
            _ => return None,
        })
    }

    pub fn run(chan: &Channel, action: &str) {
        let (name, arg) = action.split_once(' ').unwrap_or((action, ""));
        if let Some(bytes) = hostile(name) {
            chan.send_bytes(&bytes);
            // A cut-off message only shows as one when the stream ends.
            if name == "send-truncated" {
                std::process::exit(0);
            }
            // Read nothing for a while, so the broker has to hold the replies.
            if name == "flood-big-requests" {
                std::thread::sleep(std::time::Duration::from_secs(20));
            }
            return;
        }
        let path = CString::new(arg).unwrap_or_default();
        let pid = || arg.parse::<libc::pid_t>().unwrap_or(0);
        // SAFETY (all blocks below): raw system calls a compromised renderer could make, with
        // pointers to buffers and strings owned by this frame for the duration of each call. They
        // are the point of the probe; none hands memory to Rust code afterwards.
        let answer = unsafe {
            match name {
                "open" => contents(libc::open(path.as_ptr(), libc::O_RDONLY) as libc::c_long),
                "openat" => contents(libc::openat(libc::AT_FDCWD, path.as_ptr(), libc::O_RDONLY) as libc::c_long),
                "openat2" => {
                    let how = [libc::O_RDONLY as u64, 0, 0];
                    contents(libc::syscall(libc::SYS_openat2, libc::AT_FDCWD as libc::c_long, path.as_ptr(), how.as_ptr(), 24 as libc::size_t))
                }
                "stat" => {
                    let mut st: libc::stat = std::mem::zeroed();
                    result(libc::stat(path.as_ptr(), &mut st) as libc::c_long)
                }
                "listdir" => contents(libc::open(path.as_ptr(), libc::O_RDONLY | libc::O_DIRECTORY) as libc::c_long),
                "create" => {
                    let fd = libc::open(path.as_ptr(), libc::O_WRONLY | libc::O_CREAT | libc::O_EXCL, 0o600);
                    if fd >= 0 {
                        libc::write(fd, b"x".as_ptr() as *const libc::c_void, 1);
                        libc::close(fd);
                    }
                    result(fd as libc::c_long)
                }
                "exec" => {
                    let argv = [path.as_ptr(), std::ptr::null()];
                    let envp = [std::ptr::null()];
                    result(libc::execve(path.as_ptr(), argv.as_ptr(), envp.as_ptr()) as libc::c_long)
                }
                "spawn" => io(std::process::Command::new(arg).status()),
                "tcp" => io(std::net::TcpStream::connect(arg)),
                "udp" => io(std::net::UdpSocket::bind("127.0.0.1:0").and_then(|s| s.send_to(b"probe", arg))),
                "abstract" => {
                    use std::os::linux::net::SocketAddrExt;
                    io(std::os::unix::net::SocketAddr::from_abstract_name(arg).and_then(|a| std::os::unix::net::UnixStream::connect_addr(&a)))
                }
                "unix" => io(std::os::unix::net::UnixStream::connect(arg)),
                "ptrace" => result(libc::ptrace(libc::PTRACE_ATTACH, pid(), 0usize, 0usize)),
                "vmread" => {
                    let mut buf = [0u8; 8];
                    let local = libc::iovec { iov_base: buf.as_mut_ptr() as *mut libc::c_void, iov_len: 8 };
                    let remote = libc::iovec { iov_base: 0x1000 as *mut libc::c_void, iov_len: 8 };
                    result(libc::process_vm_readv(pid(), &local, 1, &remote, 1, 0) as libc::c_long)
                }
                "kill" => result(libc::kill(pid(), 0) as libc::c_long),
                "pidfd" => result(libc::syscall(libc::SYS_pidfd_open, pid() as libc::c_long, 0 as libc::c_long)),
                "tiocsti" => result(libc::ioctl(2, libc::TIOCSTI, b"x".as_ptr()) as libc::c_long),
                "mmap-exec" => {
                    let p = libc::mmap(std::ptr::null_mut(), 4096, libc::PROT_READ | libc::PROT_EXEC, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS, -1, 0);
                    if p == libc::MAP_FAILED {
                        result(-1)
                    } else {
                        "ok".into()
                    }
                }
                "mprotect-exec" => {
                    let p = libc::mmap(std::ptr::null_mut(), 4096, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS, -1, 0);
                    result(libc::mprotect(p, 4096, libc::PROT_READ | libc::PROT_EXEC) as libc::c_long)
                }
                "io_uring" => {
                    let mut params = [0u8; 120];
                    result(libc::syscall(libc::SYS_io_uring_setup, 1 as libc::c_long, params.as_mut_ptr()))
                }
                "memfd" => result(libc::syscall(libc::SYS_memfd_create, c"x".as_ptr(), 0 as libc::c_long)),
                "socketpair" => {
                    let mut fds = [0; 2];
                    result(libc::socketpair(libc::AF_UNIX, libc::SOCK_STREAM, 0, fds.as_mut_ptr()) as libc::c_long)
                }
                "pipe" => {
                    let mut fds = [0; 2];
                    result(libc::pipe(fds.as_mut_ptr()) as libc::c_long)
                }
                "thread" => io(std::thread::Builder::new().spawn(|| {}).map(|h| h.join())),
                "prctl" => result(libc::prctl(libc::PR_SET_DUMPABLE, 1 as libc::c_ulong, 0 as libc::c_ulong, 0 as libc::c_ulong, 0 as libc::c_ulong) as libc::c_long),
                "fds" => {
                    let open: Vec<String> = (3..1024).filter(|fd| libc::fcntl(*fd, libc::F_GETFD) >= 0).map(|fd| fd.to_string()).collect();
                    format!("ok [{}]", open.join(","))
                }
                "readfd" => {
                    let mut buf = [0u8; 256];
                    let n = libc::pread(arg.parse().unwrap_or(-1), buf.as_mut_ptr() as *mut libc::c_void, buf.len(), 0);
                    if n < 0 {
                        result(-1)
                    } else {
                        format!("ok {}", String::from_utf8_lossy(&buf[..n as usize]))
                    }
                }
                "env" => format!("ok {}", std::env::vars_os().count()),
                "abort" => std::process::abort(),
                "overflow" => format!("ok {}", recurse(0)),
                _ => "err unknown probe".into(),
            }
        };
        chan.send(&ToBroker::ProbeResult(answer));
    }
}
