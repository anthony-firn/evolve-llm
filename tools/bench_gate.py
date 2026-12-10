#!/usr/bin/env python3
"""Local speed-regression gate built on `evolve-llm bench`.

Runs the bench on two small models already on disk, takes the median of RUNS runs of the
warm round's decode speed, and compares it with the recorded speed in docs/frontier.json.
Exits 1 when a model is slower than recorded by more than TOLERANCE, 2 when it cannot run.

  python3 tools/bench_gate.py                  # the gate (2 warm-ups + 6 timed runs, about 25 s of GPU)
  python3 tools/bench_gate.py --calibrate 7    # N runs per model, print raw numbers and spread
  python3 tools/bench_gate.py --binary PATH    # default target/release/evolve-llm

Use the shared GPU queue if one is in play: prefix the command with it. The environment is
passed to the bench unchanged, so EVOLVE_LLM_GEMV_LANES=1 (a slower kernel setting) shows the
gate failing. See docs/benchmark.md, "Speed-regression gate".
"""
import argparse, json, os, re, statistics, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.expanduser("~/.cache/evolve-llm/models")
# (name in docs/frontier.json, file in the model cache)
MODELS = [
    ("SmolLM2 135M", "SmolLM2-135M-Instruct-Q8_0.gguf"),
    ("Qwen2.5 0.5B", "qwen2.5-0.5b-instruct-q4_k_m.gguf"),
]
RUNS = 3          # runs per model; the median is compared
TOLERANCE = 0.15  # fraction below the recorded speed that still passes; see docs/benchmark.md
LINE = re.compile(r"round 1: .*decode \d+ tokens ([0-9.]+) tok/s")


def bench_once(binary, path):
    out = subprocess.run([binary, "bench", path], capture_output=True, text=True, timeout=300)
    m = LINE.search(out.stdout)
    if out.returncode or not m:
        raise RuntimeError(f"bench failed for {path}: {out.stderr[-300:]}")
    return float(m.group(1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--binary", default=os.path.join(ROOT, "target/release/evolve-llm"))
    ap.add_argument("--calibrate", type=int, metavar="N", help="N runs per model, print raw numbers and spread")
    ap.add_argument("--tolerance", type=float, default=TOLERANCE)
    a = ap.parse_args()
    if not os.access(a.binary, os.X_OK):
        print(f"no binary at {a.binary}: cargo build --release -j2", file=sys.stderr)
        sys.exit(2)
    recorded = {m["name"]: m["tok_s"] for m in json.load(open(os.path.join(ROOT, "docs/frontier.json")))["models"] if "tok_s" in m}
    failed = False
    for name, fname in MODELS:
        path = os.path.join(MODEL_DIR, fname)
        if not os.path.exists(path):
            print(f"model missing: {path}", file=sys.stderr)
            sys.exit(2)
        try:
            bench_once(a.binary, path)  # untimed warm-up: file cache and clocks
            runs = [bench_once(a.binary, path) for _ in range(a.calibrate or RUNS)]
        except Exception as e:
            print(e, file=sys.stderr)
            sys.exit(2)
        med = statistics.median(runs)
        if a.calibrate:
            print(f"{name}: runs {runs} median {med:.1f} spread (max-min)/median {(max(runs) - min(runs)) / med:.3f} "
                  f"recorded {recorded[name]} median/recorded {med / recorded[name]:.3f}")
            continue
        floor = recorded[name] * (1 - a.tolerance)
        ok = med >= floor
        failed |= not ok
        print(f"{'PASS' if ok else 'FAIL'} {name}: median of {RUNS} {med:.1f} tok/s {runs}, recorded {recorded[name]}, floor {floor:.1f}")
    if failed:
        print("speed regression: slower than recorded by more than the tolerance", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
