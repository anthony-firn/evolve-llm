# Memory: native shell against Firefox

Measured 2026-12-30 with `measure.py` on one Linux laptop (COSMIC, Wayland), one run per cell. The
shell was a dev build (dependencies at opt-level 2, the engine crate at opt-level 0). Firefox
(system package) ran headless with software rendering in a fresh temporary profile, one tab.
Each browser ran alone in its own systemd user scope, at 1280x800. The engine still sent its
earlier user-agent with a Chrome token; with the EvolveBrowser-only one some sites may serve
other pages, so these numbers may move.

Cells are MB: PSS 10 s after the page settled (PSS at 60 s in brackets) / cgroup anon / cgroup
memory.peak. PSS sums every process in the scope (ours is one process, Firefox twelve) and shares
library pages among their users. memory.peak only counts pages charged to the scope, so it can be
lower than PSS. Firefox was sampled 30 s and 80 s after start, as it gives no settled signal. A
settle time of "over 45" means the page had not settled after 45 s, and sampling started then.
"Loaded correctly" is judged by eye from the engine's own framebuffer, not from Firefox.

Medians: ours 68 MB PSS with JavaScript (19 pages sampled) and 41 MB without (20), Firefox 693 MB
(564 MB at 60 s). On the nine pages ours renders correctly with JavaScript (1, 4 to 10, 14) the
medians are 58 MB against 663 MB. Heavy pages that ours does not render (12, 13, 15, 17 to 19) are
not a fair comparison: ours did less work there.

| # | Page | Ours, JS on | Ours, JS off | Firefox | Loaded correctly (ours, by eye) | Settle s (on/off) | Median paint ms |
|---|---|---|---|---|---|---|---|
| 0 | about:blank (baseline) | 52 (52) / 25 / 26 | 32 (32) / 11 / 12 | 559 (498) / 447 / 1041 | JS on: blank page, as expected. JS off: blank page, as expected | 2.0 / 2.0 | 19.2 / 18.6 |
| 1 | https://example.com/ (floor) | 58 (58) / 25 / 26 | 35 (35) / 11 / 13 | 663 (518) / 543 / 726 | JS on: works. JS off: works (English text only, the other languages need JS) | 2.0 / 2.0 | 14.8 / 11.1 |
| 2 | https://info.cern.ch/hypertext/WWW/TheProject.html (plain 1990s HTML) | 51 (46) / 25 / 27 | 34 (33) / 12 / 15 | 600 (510) / 481 / 1005 | JS on: error page, correct (the site's certificate expired 2026-11-24). JS off: same | 2.5 / 3.0 | 14.8 / 35.8 |
| 3 | https://www.gnu.org/philosophy/free-sw.html (static article with CSS) | 53 (53) / 26 / 39 | 39 (39) / 17 / 20 | 570 (545) / 449 / 977 | JS on: mostly (banner text dark on dark, link targets printed after links). JS off: same | 3.0 / 3.0 | 18.6 / 107.7 |
| 4 | https://news.ycombinator.com/ (tables, tiny JS) | 55 (55) / 26 / 61 | 38 (38) / 15 / 16 | 684 (524) / 563 / 1026 | JS on: works. JS off: works | 2.5 / 2.0 | 4.9 / 4.7 |
| 5 | https://duckduckgo.com/html/?q=wayland (search results) | 55 (55) / 26 / 29 | 41 (41) / 17 / 20 | 676 (517) / 552 / 817 | JS on: works. JS off: works | 3.0 / 3.0 | 3.1 / 3.3 |
| 6 | https://lobste.rs/ (server-rendered forum) | 55 (55) / 26 / 29 | 40 (40) / 16 / 19 | 574 (536) / 447 / 761 | JS on: works. JS off: works | 3.0 / 3.0 | 4.4 / 3.5 |
| 7 | https://docs.python.org/3/library/functions.html (long docs page) | 68 (68) / 39 / 41 | 54 (54) / 30 / 32 | 601 (541) / 481 / 790 | JS on: works (small overlap in the top bar). JS off: works (same overlap) | 2.5 / 2.0 | 40.8 / 39.7 |
| 8 | https://doc.rust-lang.org/std/vec/struct.Vec.html (large DOM, JS sidebar) | 109 (109) / 79 / 104 | 93 (93) / 70 / 75 | 649 (582) / 520 / 923 | JS on: works. JS off: works (no search bar, as expected) | 3.0 / 2.5 | 129.5 / 113.7 |
| 9 | https://en.wikipedia.org/wiki/WebAssembly (article) | 116 (116) / 86 / 91 | 56 (56) / 32 / 35 | 718 (632) / 595 / 824 | JS on: works. JS off: works | 3.0 / 2.0 | 4.9 / 5.0 |
| 10 | https://www.rust-lang.org/ (marketing page) | 57 (57) / 28 / 32 | 42 (42) / 18 / 42 | 660 (528) / 541 / 823 | JS on: works. JS off: works | 3.5 / 3.0 | 10.2 / 3.4 |
| 11 | https://developer.mozilla.org/en-US/docs/Web/HTML/Element (many requests, custom elements) | 84 (83) / 53 / 72 | 48 (48) / 25 / 55 | 702 (543) / 581 / 905 | JS on: partly (a nav menu stays open over the content). JS off: works | 6.0 / 2.5 | 29.8 / 48.4 |
| 12 | https://stackoverflow.com/questions/11227809 (popular Q&A) | 125 (125) / 96 / 144 | 35 (35) / 12 / 48 | 1347 (1321) / 1108 / 1714 | JS on: blocked by the Cloudflare bot check. JS off: blocked (asks for JS) | 8.5 / 2.0 | 3.5 / 19.4 |
| 13 | https://old.reddit.com/r/rust/ (server-rendered, may block) | 290 (289) / 262 / 294 | 40 (39) / 18 / 46 | 789 (698) / 593 / 1002 | JS on: blank (script error). JS off: blank | 11.0 / 3.0 | 0.7 / 0.8 |
| 14 | https://www.theguardian.com/international (heavy news) | 122 (122) / 94 / 157 | 63 (63) / 40 / 124 | 764 (656) / 610 / 1116 | JS on: works. JS off: works | 9.5 / 3.0 | 5.1 / 5.6 |
| 15 | https://github.com/rust-lang/rust (React islands) | 571 (570) / 541 / 676 | 72 (72) / 49 / 149 | 812 (582) / 692 / 966 | JS on: engine panic in Boa module linking, recovered to the error page. JS off: works (file list, JS-loaded parts empty) | 20.5 / 3.0 | 10.5 / 15.6 |
| 16 | https://github.com/rust-lang/rust/issues (heavier React) | no sample | 75 (67) / 53 / 148 | 823 (717) / 704 / 1171 | JS on: loaded (logo and first menu item clipped), then the process aborted on a stack overflow before the sample. JS off: works (same clipping) | 14.0 / 2.5 | 60.9 / 12.6 |
| 17 | https://crates.io/ (Ember SPA) | 64 (64) / 40 / 59 | 40 (40) / 20 / 24 | 729 (632) / 595 / 926 | JS on: does not render (empty Ember app). JS off: no-JS notice, as expected | 3.0 / 2.5 | 0.3 / 0.5 |
| 18 | https://www.openstreetmap.org/ (map tiles and canvas) | 164 (164) / 135 / 227 | 41 (41) / 20 / 29 | 794 (672) / 592 / 1020 | JS on: partly (header only, no map). JS off: header and no-JS notice, as expected | 4.0 / 2.5 | 3.4 / 16.2 |
| 19 | https://www.youtube.com/watch?v=aqz-KE-bpKQ (video (Big Buck Bunny, CC BY)) | 852 (856) / 823 / 826 | 72 (72) / 50 / 51 | 929 (865) / 702 / 1015 | JS on: partly (player says it cannot play video, rest placeholders). JS off: partly (poster image, rest placeholders) | over 45 / 3.0 | 2.4 / 3.3 |

Not measured: a Google Doc (no stable public address), three runs per cell, and Firefox with a
window and GPU. Rerun with
`python3 browser/native/measure.py --binary target/debug/evolve-browser-native --out DIR`, then
`--report DIR/results.jsonl --verdicts verdicts.json` after looking at the screenshots.
