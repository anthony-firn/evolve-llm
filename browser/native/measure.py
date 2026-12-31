#!/usr/bin/env python3
"""Memory comparison: the native shell (JavaScript on and off) against Firefox, one page at a time.

For agents, not people. Each browser runs alone in its own systemd user scope. After the page
settles the script samples the scope's cgroup (memory.current, memory.peak, anon) and the summed
PSS of every process in it, 10 s and 60 s later. Firefox runs headless with software rendering (no GPU) in a fresh
temporary profile with --no-remote, so it never touches a running Firefox or its profile, and its
scope is stopped afterwards. Our screenshots come from the engine's own framebuffer.

    python3 browser/native/measure.py --binary target/debug/evolve-browser-native --out DIR
    python3 browser/native/measure.py --report DIR/results.jsonl --verdicts verdicts.json

Verdicts are written by whoever looked at the screenshots: {"4": {"js": "works", "nojs": "works"}}.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time

PAGES = [
    (0, "about:blank", "baseline"),
    (1, "https://example.com/", "floor"),
    (2, "https://info.cern.ch/hypertext/WWW/TheProject.html", "plain 1990s HTML"),
    (3, "https://www.gnu.org/philosophy/free-sw.html", "static article with CSS"),
    (4, "https://news.ycombinator.com/", "tables, tiny JS"),
    (5, "https://duckduckgo.com/html/?q=wayland", "search results"),
    (6, "https://lobste.rs/", "server-rendered forum"),
    (7, "https://docs.python.org/3/library/functions.html", "long docs page"),
    (8, "https://doc.rust-lang.org/std/vec/struct.Vec.html", "large DOM, JS sidebar"),
    (9, "https://en.wikipedia.org/wiki/WebAssembly", "article"),
    (10, "https://www.rust-lang.org/", "marketing page"),
    (11, "https://developer.mozilla.org/en-US/docs/Web/HTML/Element", "many requests, custom elements"),
    (12, "https://stackoverflow.com/questions/11227809", "popular Q&A"),
    (13, "https://old.reddit.com/r/rust/", "server-rendered, may block"),
    (14, "https://www.theguardian.com/international", "heavy news"),
    (15, "https://github.com/rust-lang/rust", "React islands"),
    (16, "https://github.com/rust-lang/rust/issues", "heavier React"),
    (17, "https://crates.io/", "Ember SPA"),
    (18, "https://www.openstreetmap.org/", "map tiles and canvas"),
    (19, "https://www.youtube.com/watch?v=aqz-KE-bpKQ", "video (Big Buck Bunny, CC BY)"),
]

FIREFOX_PREFS = """
user_pref("browser.aboutwelcome.enabled", false);
user_pref("browser.startup.homepage_override.mstone", "ignore");
user_pref("startup.homepage_welcome_url", "");
user_pref("startup.homepage_welcome_url.additional", "");
user_pref("browser.shell.checkDefaultBrowser", false);
user_pref("datareporting.policy.dataSubmissionEnabled", false);
user_pref("toolkit.telemetry.reportingpolicy.firstRun", false);
user_pref("browser.tabs.warnOnClose", false);
user_pref("layers.acceleration.disabled", true);
user_pref("gfx.webrender.software", true);
user_pref("media.hardware-video-decoding.enabled", false);
"""


def mem_available_mb():
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) // 1024
    return 0


def cgroup_dir(unit):
    out = subprocess.run(["systemctl", "--user", "show", "-p", "ControlGroup", "--value", unit], capture_output=True, text=True).stdout.strip()
    return "/sys/fs/cgroup" + out if out else None


def sample(unit):
    cg = cgroup_dir(unit)
    if not cg or not os.path.isdir(cg):
        return None

    def read(name):
        try:
            with open(os.path.join(cg, name)) as f:
                return f.read()
        except OSError:
            return ""

    stat = dict(line.split() for line in read("memory.stat").splitlines() if line.strip())
    pss = pss_anon = 0
    pids = [p for p in read("cgroup.procs").split() if p]
    for pid in pids:
        try:
            with open(f"/proc/{pid}/smaps_rollup") as f:
                for line in f:
                    if line.startswith("Pss:"):
                        pss += int(line.split()[1])
                    elif line.startswith("Pss_Anon:"):
                        pss_anon += int(line.split()[1])
        except OSError:
            pass
    mb = lambda b: round(int(b or 0) / 1048576, 1)
    return {
        "current_mb": mb(read("memory.current").strip()),
        "peak_mb": mb(read("memory.peak").strip()),
        "anon_mb": mb(stat.get("anon", 0)),
        "file_mb": mb(stat.get("file", 0)),
        "pss_mb": round(pss / 1024, 1),
        "pss_anon_mb": round(pss_anon / 1024, 1),
        "processes": len(pids),
    }


def stop(unit, proc):
    subprocess.run(["systemctl", "--user", "stop", unit], capture_output=True)
    try:
        proc.wait(timeout=20)
    except subprocess.TimeoutExpired:
        proc.kill()


def wait_for_memory(minimum):
    for _ in range(60):
        if mem_available_mb() >= minimum:
            return True
        time.sleep(10)
    return False


def run_one(args, number, url, config):
    unit = f"evb-mem-{number}-{config}-{os.getpid()}.scope"
    log_path = os.path.join(args.out, f"{number:02d}-{config}.log")
    profile = None
    if config == "firefox":
        profile = os.path.join(args.out, f"ff-profile-{number:02d}")
        shutil.rmtree(profile, ignore_errors=True)
        os.makedirs(profile)
        with open(os.path.join(profile, "user.js"), "w") as f:
            f.write(FIREFOX_PREFS)
        w, h = args.size.split("x")
        cmd = ["env", "MOZ_HEADLESS=1", "LIBGL_ALWAYS_SOFTWARE=1", args.firefox, "--headless", "--no-remote", "--new-instance", "--profile", profile, f"--window-size={w},{h}", url]
        cap = "3G"
    else:
        shot = os.path.join(args.out, f"{number:02d}-{config}.png")
        cmd = [args.binary, "--headless", url, "--hold", "--size", args.size, "--timeout", "30", "--screenshot", shot]
        if config == "nojs":
            cmd.append("--no-js")
        cap = "2G"
    scope = ["systemd-run", "--user", "--scope", "-q", f"--unit={unit}", "-p", f"MemoryMax={cap}", "--"]
    started = time.time()
    log = open(log_path, "w")
    proc = subprocess.Popen(scope + cmd, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    settle_s = None
    if config == "firefox":
        time.sleep(args.firefox_load)
    else:
        deadline = started + 45
        while time.time() < deadline and proc.poll() is None:
            with open(log_path) as f:
                text = f.read()
            if "\nsettled " in text or text.startswith("settled "):
                settle_s = round(time.time() - started, 1)
                break
            time.sleep(0.5)
    result = {"page": number, "url": url, "config": config, "settle_s": settle_s, "exited": proc.poll()}
    time.sleep(10)
    result["at10"] = sample(unit)
    time.sleep(50)
    result["at60"] = sample(unit)
    stop(unit, proc)
    log.close()
    if profile:
        shutil.rmtree(profile, ignore_errors=True)
    if config != "firefox":
        with open(log_path) as f:
            lines = f.read().splitlines()
        result["settled_line"] = next((l for l in lines if l.startswith("settled ")), None)
        paints = [float(l.split("paint ")[1].split()[0]) for l in lines if l.startswith("frame ") and "paint " in l]
        result["paints"] = len(paints)
        result["paint_median_ms"] = sorted(paints)[len(paints) // 2] if paints else None
    return result


def report(results_path, verdicts_path):
    """A markdown table: memory at 10 s after settling (60 s in brackets), PSS and anon in MB."""
    verdicts = json.load(open(verdicts_path)) if verdicts_path else {}
    rows = {}
    for line in open(results_path):
        r = json.loads(line)
        rows.setdefault(r["page"], {})[r["config"]] = r
    def cell(r):
        if not r or r.get("skipped") or not r.get("at10"):
            return "not run" if not r or r.get("skipped") else "no sample"
        a, b = r["at10"], r.get("at60") or {}
        return f"{a['pss_mb']:.0f} ({b.get('pss_mb', 0):.0f}) / {a['anon_mb']:.0f} / {a['peak_mb']:.0f}"
    out = ["| # | Page | Ours, JS on | Ours, JS off | Firefox | Loaded correctly (ours, by eye) | Settle s (on/off) | Median paint ms |", "|---|---|---|---|---|---|---|---|"]
    for number, url, what in PAGES:
        r = rows.get(number)
        if not r:
            continue
        v = verdicts.get(str(number), {})
        js, nojs = r.get("js") or {}, r.get("nojs") or {}
        settle = " / ".join("-" if not c else "over 45" if c.get("settle_s") is None else str(c["settle_s"]) for c in (js, nojs))
        paint = f"{js.get('paint_median_ms', '-')} / {nojs.get('paint_median_ms', '-')}"
        seen = f"JS on: {v.get('js', '?')}. JS off: {v.get('nojs', '?')}"
        out.append(f"| {number} | {url} ({what}) | {cell(r.get('js'))} | {cell(r.get('nojs'))} | {cell(r.get('firefox'))} | {seen} | {settle} | {paint} |")
    return "\n".join(out)


def main():
    if "--report" in sys.argv:
        p = argparse.ArgumentParser()
        p.add_argument("--report", required=True)
        p.add_argument("--verdicts")
        a = p.parse_args()
        print(report(a.report, a.verdicts))
        return
    p = argparse.ArgumentParser()
    p.add_argument("--binary", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--firefox", default="/usr/lib/firefox/firefox")
    p.add_argument("--size", default="1280x800")
    p.add_argument("--pages", default="0-19")
    p.add_argument("--configs", default="js,nojs,firefox")
    p.add_argument("--firefox-load", type=float, default=20.0, help="seconds to let Firefox load before sampling")
    p.add_argument("--min-available-mb", type=int, default=3000)
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    lo, _, hi = args.pages.partition("-")
    wanted = range(int(lo), int(hi or lo) + 1)
    results_path = os.path.join(args.out, "results.jsonl")
    for number, url, _ in PAGES:
        if number not in wanted:
            continue
        for config in args.configs.split(","):
            if not wait_for_memory(args.min_available_mb):
                result = {"page": number, "url": url, "config": config, "skipped": f"MemAvailable below {args.min_available_mb} MB"}
            else:
                result = run_one(args, number, url, config)
            with open(results_path, "a") as f:
                f.write(json.dumps(result) + "\n")
            print(json.dumps(result), flush=True)


if __name__ == "__main__":
    sys.exit(main())
