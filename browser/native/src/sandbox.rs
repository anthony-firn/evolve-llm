//! Locks a renderer process down before it reads anything from the web (Linux).
//!
//! Layers, in the order they are applied:
//!
//! 1. Descriptors. Everything past 0 (the broker channel), 1 (/dev/null) and 2 (a pipe to the
//!    broker) is closed, and RLIMIT_NOFILE is set to 3 so no new descriptor can exist. Core dumps
//!    and file writes are limited to 0 bytes. The process dies with its parent and cannot be
//!    traced or dumped by other processes of the same user (`PR_SET_DUMPABLE` 0).
//! 2. `no_new_privs`, which Landlock and seccomp need: nothing it runs could gain privileges.
//! 3. Landlock with a ruleset that handles every access right the kernel knows and allows none:
//!    no file or directory can be opened, run or created, no TCP or UDP connection made, no
//!    abstract or outside Unix socket reached, no outside process signalled. Applied on the main
//!    thread before the engine thread exists, so both threads are in the domain.
//! 4. seccomp, from the engine thread with TSYNC so it covers both threads: a short allowlist of
//!    system calls (memory, futexes, reading and writing the descriptors it has, time, random
//!    numbers, exiting). Calls that take a path fail with EACCES so libraries cope; every other
//!    call, `socket`, `execve`, `clone`, `ptrace`, `ioctl` and `prctl` among them, kills the
//!    process. Memory can never be made executable.
//!
//! Each step reports what it did. The broker refuses to load pages unless layers 1, 2 and 4
//! worked; Landlock missing (an old kernel, or left out of the LSM list) is shown as a warning.
//!
//! Every `unsafe` block here is a raw system call whose arguments are plain integers or
//! pointers to memory this function owns for the duration of the call.

use crate::ipc::Report;

/// Which layers to apply. Production uses all; debug builds let tests pick some, to show what
/// each layer alone stops.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Layers {
    pub fds: bool,
    pub landlock: bool,
    pub seccomp: bool,
}

impl Layers {
    pub const ALL: Layers = Layers { fds: true, landlock: true, seccomp: true };
    pub const NONE: Layers = Layers { fds: false, landlock: false, seccomp: false };

    /// `fds,landlock,seccomp` in any order (debug builds, for the tests' `--layers=`).
    #[cfg(debug_assertions)]
    pub fn parse(list: &str) -> Option<Layers> {
        let mut l = Layers::NONE;
        for name in list.split(',').filter(|s| !s.is_empty()) {
            match name {
                "fds" => l.fds = true,
                "landlock" => l.landlock = true,
                "seccomp" => l.seccomp = true,
                _ => return None,
            }
        }
        Some(l)
    }
}

fn errno() -> i32 {
    std::io::Error::last_os_error().raw_os_error().unwrap_or(0)
}

fn problem(report: &mut Report, text: String) {
    if !report.problems.is_empty() {
        report.problems.push_str(", ");
    }
    report.problems.push_str(&text);
}

/// Whether fd 0 is a connected Unix stream socket, the only channel a renderer is given.
pub fn channel_ok() -> bool {
    let mut ty: libc::c_int = 0;
    let mut domain: libc::c_int = 0;
    let mut len = std::mem::size_of::<libc::c_int>() as libc::socklen_t;
    // SAFETY: getsockopt writes at most `len` bytes into `ty`, a c_int owned by this frame.
    let a = unsafe { libc::getsockopt(0, libc::SOL_SOCKET, libc::SO_TYPE, &mut ty as *mut _ as *mut libc::c_void, &mut len) };
    let mut len2 = std::mem::size_of::<libc::c_int>() as libc::socklen_t;
    // SAFETY: as above, into `domain`.
    let b = unsafe { libc::getsockopt(0, libc::SOL_SOCKET, libc::SO_DOMAIN, &mut domain as *mut _ as *mut libc::c_void, &mut len2) };
    a == 0 && b == 0 && ty == libc::SOCK_STREAM && domain == libc::AF_UNIX
}

/// Layers 1 to 3, on the main thread before any other thread exists.
pub fn prepare(layers: Layers, report: &mut Report) {
    // SAFETY: prctl with integer arguments only.
    unsafe {
        libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL as libc::c_ulong, 0 as libc::c_ulong, 0 as libc::c_ulong, 0 as libc::c_ulong);
    }
    if layers.fds {
        report.fds = close_inherited(report) && limits(report);
        // SAFETY: prctl with integer arguments only.
        if unsafe { libc::prctl(libc::PR_SET_DUMPABLE, 0 as libc::c_ulong, 0 as libc::c_ulong, 0 as libc::c_ulong, 0 as libc::c_ulong) } != 0 {
            report.fds = false;
            problem(report, format!("PR_SET_DUMPABLE failed (errno {})", errno()));
        }
    }
    if layers.landlock || layers.seccomp {
        // SAFETY: prctl with integer arguments only.
        report.no_new_privs = unsafe { libc::prctl(libc::PR_SET_NO_NEW_PRIVS, 1 as libc::c_ulong, 0 as libc::c_ulong, 0 as libc::c_ulong, 0 as libc::c_ulong) } == 0;
        if !report.no_new_privs {
            problem(report, format!("no_new_privs failed (errno {})", errno()));
        }
    }
    if layers.landlock && report.no_new_privs {
        match landlock() {
            Ok(abi) => report.landlock_abi = abi,
            Err(e) => problem(report, e),
        }
    }
    // Set last: Landlock needs one descriptor for its ruleset.
    if layers.fds && report.fds {
        let none = libc::rlimit { rlim_cur: 3, rlim_max: 3 };
        // SAFETY: setrlimit reads one rlimit owned by this frame.
        if unsafe { libc::setrlimit(libc::RLIMIT_NOFILE, &none) } != 0 {
            report.fds = false;
            problem(report, format!("RLIMIT_NOFILE failed (errno {})", errno()));
        }
    }
}

/// Close every descriptor from 3 up. Landlock does not reach descriptors opened before it, so a
/// descriptor the broker's process leaked (a library that forgot close-on-exec) must go first.
fn close_inherited(report: &mut Report) -> bool {
    // SAFETY: close_range takes integers; closing descriptors this process does not use is the
    // point, and no Rust object owns a descriptor above 2 at this moment (nothing is open yet).
    if unsafe { libc::syscall(libc::SYS_close_range, 3 as libc::c_ulong, libc::c_uint::MAX as libc::c_ulong, 0 as libc::c_ulong) } == 0 {
        return true;
    }
    if errno() != libc::ENOSYS {
        problem(report, format!("close_range failed (errno {})", errno()));
        return false;
    }
    // Kernels before 5.9: close one by one up to the descriptor limit.
    let mut lim = libc::rlimit { rlim_cur: 0, rlim_max: 0 };
    // SAFETY: getrlimit writes one rlimit owned by this frame.
    let max = if unsafe { libc::getrlimit(libc::RLIMIT_NOFILE, &mut lim) } == 0 { lim.rlim_cur.min(1 << 20) } else { 1 << 16 };
    for fd in 3..max as libc::c_int {
        // SAFETY: as for close_range above.
        unsafe {
            libc::close(fd);
        }
    }
    true
}

fn limits(report: &mut Report) -> bool {
    let zero = libc::rlimit { rlim_cur: 0, rlim_max: 0 };
    for (resource, name) in [(libc::RLIMIT_CORE, "RLIMIT_CORE"), (libc::RLIMIT_FSIZE, "RLIMIT_FSIZE")] {
        // SAFETY: setrlimit reads one rlimit owned by this frame.
        if unsafe { libc::setrlimit(resource, &zero) } != 0 {
            problem(report, format!("{name} failed (errno {})", errno()));
            return false;
        }
    }
    true
}

// ------------------------------------------------------------------ Landlock

const LANDLOCK_CREATE_RULESET_VERSION: u32 = 1;

/// struct landlock_ruleset_attr up to `scoped` (ABI 6); later fields are zero when absent.
#[repr(C)]
struct RulesetAttr {
    handled_access_fs: u64,
    handled_access_net: u64,
    scoped: u64,
}

/// Every right the kernel's ABI version knows, from include/uapi/linux/landlock.h.
fn landlock_rights(abi: u32) -> RulesetAttr {
    let mut fs: u64 = (1 << 13) - 1; // ABI 1: EXECUTE .. MAKE_SYM
    if abi >= 2 {
        fs |= 1 << 13; // REFER
    }
    if abi >= 3 {
        fs |= 1 << 14; // TRUNCATE
    }
    if abi >= 5 {
        fs |= 1 << 15; // IOCTL_DEV
    }
    if abi >= 9 {
        fs |= 1 << 16; // RESOLVE_UNIX
    }
    let mut net: u64 = 0;
    if abi >= 4 {
        net |= 0b11; // BIND_TCP, CONNECT_TCP
    }
    if abi >= 10 {
        net |= 0b1100; // BIND_UDP, CONNECT_SEND_UDP
    }
    let scoped = if abi >= 6 { 0b11 } else { 0 }; // ABSTRACT_UNIX_SOCKET, SIGNAL
    RulesetAttr { handled_access_fs: fs, handled_access_net: net, scoped }
}

/// Enforce a Landlock domain with no rules. Ok(ABI version) or why not.
fn landlock() -> Result<u32, String> {
    // SAFETY: the version query passes a null attribute pointer and size 0, as documented.
    let abi = unsafe { libc::syscall(libc::SYS_landlock_create_ruleset, std::ptr::null::<RulesetAttr>(), 0 as libc::size_t, LANDLOCK_CREATE_RULESET_VERSION as libc::c_ulong) };
    if abi < 1 {
        return Err(match errno() {
            libc::ENOSYS => "Landlock is not in this kernel".to_string(),
            libc::EOPNOTSUPP => "Landlock is turned off on this system".to_string(),
            e => format!("Landlock failed (errno {e})"),
        });
    }
    let abi = abi as u32;
    let attr = landlock_rights(abi);
    // Kernels before ABI 4 or 6 read fewer fields; the size tells them how many follow.
    let size = if abi >= 6 { 24 } else if abi >= 4 { 16 } else { 8 };
    // SAFETY: `attr` is a repr(C) struct owned by this frame, at least `size` bytes long.
    let fd = unsafe { libc::syscall(libc::SYS_landlock_create_ruleset, &attr as *const RulesetAttr, size as libc::size_t, 0 as libc::c_ulong) };
    if fd < 0 {
        return Err(format!("Landlock ruleset failed (errno {})", errno()));
    }
    // SAFETY: integers only; `fd` is the ruleset descriptor just created and closed right after.
    let restricted = unsafe { libc::syscall(libc::SYS_landlock_restrict_self, fd as libc::c_ulong, 0 as libc::c_ulong) };
    let e = errno();
    // SAFETY: closes the ruleset descriptor this function created; nothing else refers to it.
    unsafe {
        libc::close(fd as libc::c_int);
    }
    if restricted != 0 {
        return Err(format!("Landlock restrict_self failed (errno {e})"));
    }
    Ok(abi)
}

// ------------------------------------------------------------------ seccomp

/// Install the system call filter for every thread of the process. Call it from the thread that
/// will run pages, after everything that needs other calls (the engine thread exists, the engine
/// is built) and before anything from the web is read.
pub fn seccomp(report: &mut Report) {
    if !report.no_new_privs {
        problem(report, "seccomp needs no_new_privs".into());
        return;
    }
    let Some(program) = filter(std::process::id()) else {
        problem(report, "seccomp has no filter for this processor yet".into());
        return;
    };
    let prog = libc::sock_fprog { len: program.len() as libc::c_ushort, filter: program.as_ptr() as *mut libc::sock_filter };
    // SAFETY: `prog` points to `program`, which outlives the call; the kernel copies the filter.
    let r = unsafe { libc::syscall(libc::SYS_seccomp, libc::SECCOMP_SET_MODE_FILTER as libc::c_ulong, libc::SECCOMP_FILTER_FLAG_TSYNC, &prog as *const libc::sock_fprog) };
    if r == 0 {
        report.seccomp = true;
    } else if r > 0 {
        problem(report, format!("seccomp could not cover thread {r}"));
    } else {
        problem(report, format!("seccomp failed (errno {})", errno()));
    }
}

const RET_KILL: u32 = libc::SECCOMP_RET_KILL_PROCESS;
const RET_ALLOW: u32 = libc::SECCOMP_RET_ALLOW;
const RET_EACCES: u32 = libc::SECCOMP_RET_ERRNO | libc::EACCES as u32;
/// Offsets in struct seccomp_data: nr, arch, then six 64-bit arguments from byte 16 (the low
/// half first on little-endian processors, the only ones supported here).
const NR: u32 = 0;
const ARCH: u32 = 4;
fn arg_lo(i: u32) -> u32 {
    16 + 8 * i
}
fn arg_hi(i: u32) -> u32 {
    20 + 8 * i
}

fn stmt(code: u32, k: u32) -> libc::sock_filter {
    libc::sock_filter { code: code as u16, jt: 0, jf: 0, k }
}
fn jump(code: u32, k: u32, jt: u8, jf: u8) -> libc::sock_filter {
    libc::sock_filter { code: code as u16, jt, jf, k }
}
const LD: u32 = libc::BPF_LD | libc::BPF_W | libc::BPF_ABS;
const JEQ: u32 = libc::BPF_JMP | libc::BPF_JEQ | libc::BPF_K;
const JSET: u32 = libc::BPF_JMP | libc::BPF_JSET | libc::BPF_K;
const RET: u32 = libc::BPF_RET | libc::BPF_K;

/// What the filter does with one system call.
enum Rule {
    Allow,
    Eacces,
    /// Allowed when this argument has none of these bits (PROT_EXEC for memory calls).
    AllowWithout { arg: u32, bits: u32 },
    /// Allowed when this argument's low 32 bits are one of these values (fcntl commands, the
    /// process's own pid); killed otherwise.
    AllowIf { arg: u32, values: &'static [u32] },
    AllowIfPid { arg: u32 },
}

#[cfg(target_arch = "x86_64")]
const AUDIT_ARCH: u32 = 0xC000_003E; // EM_X86_64 | 64-bit | little-endian
#[cfg(target_arch = "aarch64")]
const AUDIT_ARCH: u32 = 0xC000_00B7; // EM_AARCH64 | 64-bit | little-endian

const FCNTL_OK: &[u32] = &[libc::F_GETFD as u32, libc::F_SETFD as u32, libc::F_GETFL as u32, libc::F_SETFL as u32];

/// The renderer's system calls. Taken from `strace -f` of the renderer on local pages with
/// scripts, images, styles, timers and storage; anything missing kills the renderer, which the
/// broker reports and answers with the stopped page.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn rules() -> Vec<(libc::c_long, Rule)> {
    use libc::*;
    let no_exec = || Rule::AllowWithout { arg: 2, bits: PROT_EXEC as u32 };
    let mut rules = vec![
        (SYS_read, Rule::Allow),
        (SYS_write, Rule::Allow),
        (SYS_readv, Rule::Allow),
        (SYS_writev, Rule::Allow),
        (SYS_close, Rule::Allow),
        (SYS_fstat, Rule::Allow),
        (SYS_ppoll, Rule::Allow),
        (SYS_mmap, no_exec()),
        (SYS_mprotect, no_exec()),
        (SYS_munmap, Rule::Allow),
        (SYS_mremap, Rule::Allow),
        (SYS_madvise, Rule::Allow),
        (SYS_brk, Rule::Allow),
        (SYS_futex, Rule::Allow),
        (SYS_getrandom, Rule::Allow),
        (SYS_rt_sigaction, Rule::Allow),
        (SYS_rt_sigprocmask, Rule::Allow),
        (SYS_rt_sigreturn, Rule::Allow),
        (SYS_sigaltstack, Rule::Allow),
        (SYS_sched_yield, Rule::Allow),
        (SYS_getpid, Rule::Allow),
        (SYS_gettid, Rule::Allow),
        (SYS_clock_gettime, Rule::Allow),
        (SYS_clock_getres, Rule::Allow),
        (SYS_gettimeofday, Rule::Allow),
        (SYS_clock_nanosleep, Rule::Allow),
        (SYS_nanosleep, Rule::Allow),
        (SYS_restart_syscall, Rule::Allow),
        (SYS_exit, Rule::Allow),
        (SYS_exit_group, Rule::Allow),
        (SYS_fcntl, Rule::AllowIf { arg: 1, values: FCNTL_OK }),
        // abort() signals its own thread.
        (SYS_tgkill, Rule::AllowIfPid { arg: 0 }),
        (SYS_openat, Rule::Eacces),
        (SYS_openat2, Rule::Eacces),
        (SYS_faccessat, Rule::Eacces),
        (SYS_faccessat2, Rule::Eacces),
        (SYS_readlinkat, Rule::Eacces),
        (SYS_newfstatat, Rule::Eacces),
        (SYS_statx, Rule::Eacces),
    ];
    #[cfg(target_arch = "x86_64")]
    rules.extend([
        (SYS_poll, Rule::Allow),
        (SYS_open, Rule::Eacces),
        (SYS_creat, Rule::Eacces),
        (SYS_access, Rule::Eacces),
        (SYS_readlink, Rule::Eacces),
        (SYS_stat, Rule::Eacces),
        (SYS_lstat, Rule::Eacces),
    ]);
    rules
}

/// The BPF program for this process (`pid` is its own, for tgkill), or None on a processor this
/// filter does not know.
pub fn filter(pid: u32) -> Option<Vec<libc::sock_filter>> {
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    {
        let mut p = vec![
            // Only this processor's system call table: a foreign one (x86's 32-bit entry point,
            // say) would number calls differently.
            stmt(LD, ARCH),
            jump(JEQ, AUDIT_ARCH, 1, 0),
            stmt(RET, RET_KILL),
            stmt(LD, NR),
        ];
        // The x32 calling convention shares the x86_64 arch value with bit 30 set in nr.
        #[cfg(target_arch = "x86_64")]
        p.extend([jump(JSET, 0x4000_0000, 0, 1), stmt(RET, RET_KILL)]);
        for (nr, rule) in rules() {
            let block: Vec<libc::sock_filter> = match rule {
                Rule::Allow => vec![stmt(RET, RET_ALLOW)],
                Rule::Eacces => vec![stmt(RET, RET_EACCES)],
                Rule::AllowWithout { arg, bits } => vec![stmt(LD, arg_lo(arg)), jump(JSET, bits, 1, 0), stmt(RET, RET_ALLOW), stmt(RET, RET_KILL)],
                Rule::AllowIf { arg, values } => {
                    let mut b = vec![stmt(LD, arg_lo(arg))];
                    let n = values.len();
                    for (i, v) in values.iter().enumerate() {
                        // Matches jump over the remaining tests and the kill, to the allow.
                        b.push(jump(JEQ, *v, (n - i) as u8, 0));
                    }
                    b.extend([stmt(RET, RET_KILL), stmt(RET, RET_ALLOW)]);
                    b
                }
                Rule::AllowIfPid { arg } => vec![stmt(LD, arg_hi(arg)), jump(JEQ, 0, 0, 2), stmt(LD, arg_lo(arg)), jump(JEQ, pid, 1, 0), stmt(RET, RET_KILL), stmt(RET, RET_ALLOW)],
            };
            // nr matches: fall into the block; else jump over it to the next rule. The
            // accumulator is reloaded with nr after each block, which always returns.
            p.push(jump(JEQ, nr as u32, 0, block.len() as u8));
            p.extend(block);
            if p.last().is_some_and(|i| i.code as u32 != RET) {
                unreachable!("every block ends in a return");
            }
            p.push(stmt(LD, NR));
        }
        p.pop();
        p.push(stmt(RET, RET_KILL));
        Some(p)
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        let _ = pid;
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A small interpreter for the subset of classic BPF the filter uses, to check decisions
    /// without installing anything in the test process.
    fn run(p: &[libc::sock_filter], arch: u32, nr: i64, args: [u64; 6]) -> u32 {
        let mut data = vec![0u8; 64];
        data[0..4].copy_from_slice(&(nr as u32).to_le_bytes());
        data[4..8].copy_from_slice(&arch.to_le_bytes());
        for (i, a) in args.iter().enumerate() {
            data[16 + 8 * i..24 + 8 * i].copy_from_slice(&a.to_le_bytes());
        }
        let (mut pc, mut acc) = (0usize, 0u32);
        loop {
            let i = p[pc];
            match i.code as u32 {
                LD => acc = u32::from_le_bytes(data[i.k as usize..i.k as usize + 4].try_into().unwrap()),
                JEQ => pc += if acc == i.k { i.jt } else { i.jf } as usize,
                JSET => pc += if acc & i.k != 0 { i.jt } else { i.jf } as usize,
                RET => return i.k,
                c => panic!("unexpected instruction {c:#x}"),
            }
            pc += 1;
        }
    }

    #[test]
    fn the_filter_allows_the_list_and_kills_the_rest() {
        let pid = 4242;
        let p = filter(pid).unwrap();
        assert!(p.len() < 4096, "BPF programs are limited to 4096 instructions");
        let call = |nr: libc::c_long, args: [u64; 6]| run(&p, AUDIT_ARCH, nr as i64, args);
        let none = [0u64; 6];
        for nr in [libc::SYS_read, libc::SYS_write, libc::SYS_futex, libc::SYS_exit_group, libc::SYS_ppoll, libc::SYS_getrandom] {
            assert_eq!(call(nr, none), RET_ALLOW, "{nr}");
        }
        for nr in [libc::SYS_openat, libc::SYS_openat2, libc::SYS_statx, libc::SYS_newfstatat] {
            assert_eq!(call(nr, none), RET_EACCES, "{nr}");
        }
        for nr in [libc::SYS_socket, libc::SYS_connect, libc::SYS_execve, libc::SYS_execveat, libc::SYS_clone, libc::SYS_clone3, libc::SYS_ptrace, libc::SYS_kill, libc::SYS_tkill, libc::SYS_ioctl, libc::SYS_prctl, libc::SYS_seccomp, libc::SYS_io_uring_setup, libc::SYS_memfd_create, libc::SYS_process_vm_readv, libc::SYS_pidfd_open, libc::SYS_sendmsg, libc::SYS_recvmsg, libc::SYS_sendto, libc::SYS_recvfrom, libc::SYS_socketpair, libc::SYS_bpf, libc::SYS_unshare, libc::SYS_landlock_create_ruleset] {
            assert_eq!(call(nr, none), RET_KILL, "{nr}");
        }
        // Memory may never become executable.
        let rw = (libc::PROT_READ | libc::PROT_WRITE) as u64;
        let rx = (libc::PROT_READ | libc::PROT_EXEC) as u64;
        assert_eq!(call(libc::SYS_mmap, [0, 4096, rw, 0, 0, 0]), RET_ALLOW);
        assert_eq!(call(libc::SYS_mmap, [0, 4096, rx, 0, 0, 0]), RET_KILL);
        assert_eq!(call(libc::SYS_mprotect, [0, 4096, rw, 0, 0, 0]), RET_ALLOW);
        assert_eq!(call(libc::SYS_mprotect, [0, 4096, libc::PROT_EXEC as u64, 0, 0, 0]), RET_KILL);
        // fcntl only reads and sets flags; duplicating descriptors kills.
        for cmd in [libc::F_GETFD, libc::F_SETFD, libc::F_GETFL, libc::F_SETFL] {
            assert_eq!(call(libc::SYS_fcntl, [0, cmd as u64, 0, 0, 0, 0]), RET_ALLOW, "{cmd}");
        }
        for cmd in [libc::F_DUPFD, libc::F_DUPFD_CLOEXEC, libc::F_SETOWN, libc::F_SETLK] {
            assert_eq!(call(libc::SYS_fcntl, [0, cmd as u64, 0, 0, 0, 0]), RET_KILL, "{cmd}");
        }
        // tgkill only at this process, not another (its low half equal, its high half not).
        assert_eq!(call(libc::SYS_tgkill, [pid as u64, 1, 6, 0, 0, 0]), RET_ALLOW);
        assert_eq!(call(libc::SYS_tgkill, [pid as u64 + 1, 1, 6, 0, 0, 0]), RET_KILL);
        assert_eq!(call(libc::SYS_tgkill, [(1 << 32) | pid as u64, 1, 6, 0, 0, 0]), RET_KILL);
        // Another architecture's table, and x32 numbers on x86_64, are killed outright.
        assert_eq!(run(&p, 0x4000_0003, libc::SYS_read as i64, none), RET_KILL);
        #[cfg(target_arch = "x86_64")]
        assert_eq!(call(libc::SYS_read | 0x4000_0000, none), RET_KILL);
        // Numbers past the table.
        assert_eq!(call(999, none), RET_KILL);
    }

    #[test]
    fn landlock_handles_every_right_each_abi_knows() {
        assert_eq!(landlock_rights(1).handled_access_fs, 0x1fff);
        assert_eq!((landlock_rights(1).handled_access_net, landlock_rights(1).scoped), (0, 0));
        assert_eq!(landlock_rights(3).handled_access_fs, 0x7fff);
        assert_eq!(landlock_rights(4).handled_access_net, 0b11);
        assert_eq!(landlock_rights(6).scoped, 0b11);
        assert_eq!(landlock_rights(9).handled_access_fs, 0x1ffff);
        assert_eq!(landlock_rights(10).handled_access_net, 0b1111);
        assert_eq!(Layers::parse("seccomp,fds"), Some(Layers { fds: true, landlock: false, seccomp: true }));
        assert_eq!(Layers::parse("nope"), None);
    }
}
