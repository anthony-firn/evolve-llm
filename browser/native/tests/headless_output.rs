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
        document.title = 'title ' + esc + '[2J'; \
        document.body.textContent = 'body ' + esc + '[31mred';";
    let url = format!("data:text/html,<body><script>{script}</script>");
    let out = Command::new(env!("CARGO_BIN_EXE_evolve-browser-native"))
        .args(["--headless", "--dump-text", "--timeout", "15", &url])
        .output()
        .expect("run evolve-browser-native");
    let (stdout, stderr) = (String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    for (name, text) in [("stdout", &stdout), ("stderr", &stderr)] {
        let bad: Vec<char> = text.chars().filter(|&c| matches!(c, '\0'..='\u{8}' | '\u{b}'..='\u{1f}' | '\u{7f}'..='\u{9f}' | '\u{202e}')).collect();
        assert!(bad.is_empty(), "{name} has {bad:?}:\n{text}");
    }
    // The text still shows, escaped, and each page message stays on one line.
    assert!(stderr.contains(r"console error clip \x1b]52;c;aGk=\x07 csi \x9b2J rlo \u{202e}gpj.exe\nsettled 0.0 s forged"), "{stderr}");
    assert!(stderr.contains(r"dialog alert osc \x1b]0;owned\x07\rdialog alert forged"), "{stderr}");
    assert!(stderr.contains(r"dialog clipboard paste \x1b[201~"), "{stderr}");
    assert!(!stderr.lines().any(|l| l.starts_with("settled 0.0 s forged")), "{stderr}");
    assert_eq!(stdout.lines().next(), Some(r"title \x1b[2J"), "{stdout}");
    assert!(stdout.contains(r"body \x1b[31mred"), "{stdout}");
}
