//! What the headless program prints for a page. Page text (console messages, dialogs, the title
//! and the text dump) reaches the terminal with no control character a terminal would act on and
//! no line that reads as the program's own.

use std::process::Command;

#[test]
fn page_text_is_printed_escaped() {
    // The page builds ESC, BEL, CR, a C1 CSI, a bidi override and a line break itself, so the
    // address stays plain ASCII. OSC 52 asks some terminals to set the clipboard, OSC 0 sets the
    // window title and ESC [201~ ends a bracketed paste.
    let script = "const c = (n) => String.fromCharCode(n), esc = c(27), bel = c(7); \
        console.error('clip ' + esc + ']52;c;aGk=' + bel + ' csi ' + c(0x9b) + '2J rlo ' + c(0x202e) + 'gpj.exe' + c(10) + 'settled 0.0 s forged'); \
        alert('osc ' + esc + ']0;owned' + bel + c(13) + 'dialog alert forged'); \
        navigator.clipboard.writeText('paste ' + esc + '[201~'); \
        console.error('fake ' + c(92) + 'x1b[31m zw' + c(0x200b) + 'j tag' + String.fromCodePoint(0xe0041) + ' filler' + c(0x3164)); \
        document.title = 'title ' + esc + '[2J'; \
        document.body.textContent = 'body ' + esc + '[31mred ' + c(92) + 'x1b';";
    let url = format!("data:text/html,<body><script>{script}</script>");
    let out = Command::new(env!("CARGO_BIN_EXE_evolve-browser-native"))
        .args(["--headless", "--dump-text", "--timeout", "15", &url])
        .output()
        .expect("run evolve-browser-native");
    let (stdout, stderr) = (String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    for (name, text) in [("stdout", &stdout), ("stderr", &stderr)] {
        let bad: Vec<char> = text.chars().filter(|&c| matches!(c, '\0'..='\u{8}' | '\u{b}'..='\u{1f}' | '\u{7f}'..='\u{9f}' | '\u{200b}' | '\u{202e}' | '\u{3164}' | '\u{e0000}'..='\u{e007f}')).collect();
        assert!(bad.is_empty(), "{name} has {bad:?}:\n{text}");
    }
    // The text still shows, escaped, and each page message stays on one line.
    assert!(stderr.contains(r"console error clip \x1b]52;c;aGk=\x07 csi \x9b2J rlo \u{202e}gpj.exe\nsettled 0.0 s forged"), "{stderr}");
    assert!(stderr.contains(r"dialog alert osc \x1b]0;owned\x07\rdialog alert forged"), "{stderr}");
    assert!(stderr.contains(r"dialog clipboard paste \x1b[201~"), "{stderr}");
    // A backslash from the page is doubled, so it cannot pass for one of these escapes, and
    // characters that show as nothing are escaped too.
    assert!(stderr.contains(r"console error fake \\x1b[31m zw\u{200b}j tag\u{e0041} filler\u{3164}"), "{stderr}");
    assert!(!stderr.lines().any(|l| l.starts_with("settled 0.0 s forged")), "{stderr}");
    assert_eq!(stdout.lines().next(), Some(r"title \x1b[2J"), "{stdout}");
    assert!(stdout.contains(r"body \x1b[31mred \\x1b"), "{stdout}");
}

/// The text dump keeps the soft hyphen and the zero-width non-joiner and joiner, which are part of
/// words and emoji, in the title and the text. Console messages on stderr still show them as
/// escapes.
#[test]
fn the_text_dump_keeps_soft_hyphens_and_joiners() {
    let script = "const w = 'soft' + String.fromCharCode(0xad) + 'hyphen zw' + String.fromCharCode(0x200c) + 'nj zw' + String.fromCharCode(0x200d) + 'j'; \
        document.title = w; document.body.textContent = w; console.error(w);";
    let url = format!("data:text/html,<body><script>{script}</script>");
    let out = Command::new(env!("CARGO_BIN_EXE_evolve-browser-native")).args(["--headless", "--dump-text", "--timeout", "15", &url]).output().expect("run evolve-browser-native");
    let (stdout, stderr) = (String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    let word = "soft\u{ad}hyphen zw\u{200c}nj zw\u{200d}j";
    assert_eq!(stdout.lines().next(), Some(word), "{stdout}");
    assert!(stdout.lines().skip(3).any(|l| l.contains(word)), "{stdout}");
    assert!(stderr.contains(r"soft\xadhyphen zw\u{200c}nj zw\u{200d}j"), "{stderr}");
}

/// Builds without debug assertions (release builds) carry no sandbox probes: the options that run
/// one are refused. Runs only in such a build, for example `cargo test --release`.
#[cfg(not(debug_assertions))]
#[test]
fn builds_without_debug_assertions_refuse_the_probe_options() {
    let run = |args: &[&str]| Command::new(env!("CARGO_BIN_EXE_evolve-browser-native")).args(args).stdin(std::process::Stdio::null()).output().expect("run evolve-browser-native");
    let out = run(&["--headless", "--renderer-probe", "env", "data:,x"]);
    assert_eq!(out.status.code(), Some(2), "{out:?}");
    assert!(String::from_utf8_lossy(&out.stderr).starts_with("unknown option --renderer-probe"), "{out:?}");
    let out = run(&["--headless", "--renderer-fail", "seccomp", "data:,x"]);
    assert_eq!(out.status.code(), Some(2), "{out:?}");
    assert!(String::from_utf8_lossy(&out.stderr).starts_with("unknown option --renderer-fail"), "{out:?}");
    #[cfg(target_os = "linux")]
    for option in ["--layers=fds", "--test-fail=seccomp,stay"] {
        let out = run(&["--renderer", option]);
        assert_eq!(out.status.code(), Some(2), "{out:?}");
        assert!(String::from_utf8_lossy(&out.stderr).starts_with("unknown renderer option"), "{out:?}");
    }
}
