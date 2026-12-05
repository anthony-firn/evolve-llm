#!/usr/bin/env python3
"""Run the agent benchmark (tests/agent_bench.py) for every model in results/models.json, in
both wordings, one task per browser process, and write the results:

    python3 tools/build_web.py     # the app to benchmark, in dist/
    python3 tools/bench_run.py     # every model and wording; --models, --tasks, --wordings to narrow

results/DATE/ gets one results file per model and wording (results/schema.json), otlp/ with each
task's trace as OpenTelemetry (tools/trace_otlp.py), and raw/ with what tests/agent_bench.py
wrote. docs/benchmark.md's tables are rewritten from all results files.

Resumable: a task with a file in raw/ is not run again, so after a stop the same command carries
on (on a later day, add --out results/DATE). A results file is written once all of its tasks
are in. Models are never downloaded: each must be in $EVOLVE_LLM_MODELS (default
~/.cache/evolve-llm/models) and match its sha256 in web/models.js.

--dry-run checks the plumbing without Chrome, a GPU or a model: a recorded trace
(tests/fixtures/trace-qwen3-4b.jsonl) stands in for every task, nothing is scored, and the files
go to a temporary folder (or --out), marked dry_run; docs/benchmark.md is left alone.
"""
import argparse
import ast
import datetime
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_results  # noqa: E402
import trace_otlp  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
BENCH = ROOT / "tests/agent_bench.py"
FIXTURE = ROOT / "tests/fixtures/trace-qwen3-4b.jsonl"
MODELS_DIR = Path(os.environ.get("EVOLVE_LLM_MODELS", Path.home() / ".cache/evolve-llm/models"))


def bench_tasks():
    """agent_bench.py's task names, kinds and needs, read from its source: importing it needs
    Playwright and Chrome."""
    found = {}
    for node in ast.parse(BENCH.read_text()).body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id in ("TASKS", "KIND", "NEEDS"):
            name = node.targets[0].id
            found[name] = [k.value for k in node.value.keys] if name == "TASKS" else ast.literal_eval(node.value)
    return found["TASKS"], found["KIND"], found["NEEDS"]


def catalog(model_id):
    """A model's entry in web/models.js: name, repo, file, sha256, quantization, image encoder."""
    m = re.search(r"\{ id: '" + re.escape(model_id) + r"',.*?(?=\n  \{ id: |\n\];)", (ROOT / "web/models.js").read_text(), re.S)
    if not m:
        return None
    get = lambda key: (re.search(rf"\b{key}: '([^']*)'", m[0]) or [None, None])[1]  # noqa: E731
    vision = re.search(r"vision: \{ file: '([^']*)'", m[0])
    return {"id": model_id, "name": get("name"), "repo": get("repo"), "file": get("file"), "sha256": get("sha256"),
            "quantization": get("quant"), "vision": vision[1] if vision else None}


def agent_sampler():
    """How the app samples on agent turns, read from web/app.js."""
    m = re.search(r"type:'agent_turn'.*?sampler:\{([^}]*)\}", (ROOT / "web/app.js").read_text())
    pairs = dict(kv.split(":") for kv in m[1].split(","))
    return {k: int(v) if re.fullmatch(r"-?\d+", v) else float(v) for k, v in pairs.items()}


def build_info(runtime):
    git = lambda *args: subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True)  # noqa: E731
    head = git("rev-parse", "--short", "HEAD").stdout.strip() or None
    dirty = git("diff", "--quiet", "HEAD", "--", ".", ":!*__pycache__*").returncode == 1  # the repo tracks some bytecode
    built = runtime / "pkg/BUILD.json"
    return {"commit": head and head + ("-dirty" if dirty else ""),
            "wasm_sha256": json.loads(built.read_text()).get("wasm_sha256") if built.exists() else None}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    return h.hexdigest()


def replay(model, wording, task, raw_json, raw_trace, cfg):
    """The dry run's stand-in for a model: the recorded trace's last run, as if this task had made
    it, never scored."""
    events = trace_otlp.read(FIXTURE)
    run = trace_otlp.runs(events)[-1]
    raw_trace.write_text("".join(json.dumps(e) + "\n" for e in run["before"] + [run["start"], *run["events"], run["end"]]))
    s = trace_otlp.summary(run)
    row = {"task": task, "seconds": round(run["end"]["ms"] / 1000), "timed_out": False, "turns": s["turns"], "calls": s["tool_calls"],
           "failed": s["failed_calls"], "repairs": s["repairs"], "reply": run["end"].get("answer", ""),
           "questions": [[e["question"], e["allowed"]] for e in run["events"] if e["type"] == "ask"], "page_errors": [],
           "ok": False, "detail": "dry run: a recorded trace replayed, not scored"}
    settings = {"temperature": 0, "maxTokens": 2048, "ctx": cfg["ctx"], "thinking": False}
    raw_json.write_text(json.dumps({"model": model["file"], "gpu": cfg["gpu"], "wording": wording, "seed": cfg.get("harness_seed"), "settings": settings, "rows": [row]}))
    return True


def bench(model, wording, task, raw_json, raw_trace, cfg, runtime):
    """One task in its own browser process; the raw files appear only when it finished."""
    tmp_json, tmp_trace = raw_json.with_suffix(".json.tmp"), raw_trace.with_suffix(".jsonl.tmp")
    cmd = [sys.executable, "-B", str(BENCH), "--runtime", str(runtime), str(MODELS_DIR / model["file"]), "--tasks", task, "--wording", str(wording),
           "--gpu", cfg["gpu"], "--ctx", str(cfg["ctx"]), "--minutes", str(cfg["minutes_per_task"]), "--out", str(tmp_json), "--trace", str(tmp_trace)]
    cmd += ["--seed", str(cfg["harness_seed"])] if cfg.get("harness_seed") is not None else []
    cmd += ["--vision", str(MODELS_DIR / model["vision"])] if model.get("vision") else []
    tmp_json.unlink(missing_ok=True)
    # Its own process group, so a timeout or Ctrl-C also ends the Chrome it started (and frees the GPU).
    proc = subprocess.Popen(cmd, start_new_session=True)
    try:
        code = proc.wait(timeout=(cfg["minutes_per_task"] + 20) * 60)
    except (subprocess.TimeoutExpired, KeyboardInterrupt) as e:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
        if isinstance(e, KeyboardInterrupt):
            raise
        code = "timeout"
    rows = json.loads(tmp_json.read_text())["rows"] if tmp_json.exists() else []
    if code != 0 or not rows:
        print(f"  {task}: no result ({'exit ' + str(code) if code != 0 else 'skipped by agent_bench, see above'}); it runs again next time", flush=True)
        return False
    tmp_trace.replace(raw_trace)
    tmp_json.replace(raw_json)
    return True


def task_row(row, events, kind, otlp=None):
    """One task in results/schema.json's terms, from agent_bench's row and the task's trace."""
    rs = trace_otlp.runs(events)
    sums = [trace_otlp.summary(r)["tokens"] for r in rs]
    computed = [s["input_computed"] for s in sums if s["input_computed"] is not None]
    asked = row.get("questions") or []
    declined = sum(not allowed for _, allowed in asked)
    stopped = sum(bool(r["end"] and r["end"].get("stopped")) for r in rs)
    return {"task": row["task"], "kind": kind, "ok": bool(row["ok"]), "detail": row["detail"], "seconds": row["seconds"], "timed_out": row["timed_out"],
            "turns": row["turns"], "tool_calls": row["calls"], "failed_calls": row["failed"], "repairs": row["repairs"],
            "approvals": {"requested": len(asked), "declined": declined}, "interventions": declined + stopped,
            "tokens": {"input": sum(s["input"] for s in sums), "input_computed": sum(computed) if computed else None, "output": sum(s["output"] for s in sums)},
            "otlp": otlp}


def assemble(model, wording, names, kinds, out, run, cfg, dry):
    """The results file for one model and wording, and each task's OTLP file."""
    rows, first = [], None
    for name in names:
        stem = f"{model['id']}-w{wording}-{name}"
        raw = json.loads((out / "raw" / f"{stem}.json").read_text())
        first = first or raw
        events = trace_otlp.read(out / "raw" / f"{stem}.jsonl")
        row = raw["rows"][0]
        meta = {"task": name, "kind": kinds.get(name, "other"), "wording": wording, "ok": bool(row["ok"]), "detail": row["detail"]}
        (out / "otlp").mkdir(exist_ok=True)
        trace_otlp.write(out / "otlp" / f"{stem}.json", trace_otlp.to_otlp(events, meta, {"evolve.model.file": model["file"], "evolve.build.commit": run["build"]["commit"]}))
        rows.append(task_row(row, events, meta["kind"], f"otlp/{stem}.json"))
    s = first["settings"]
    doc = {"schema": "evolve-llm-bench/1", "date": run["date"], **({"dry_run": True} if dry else {}), "build": run["build"], "machine": cfg.get("machine"),
           "model": {k: model.get(k) for k in ("id", "name", "repo", "file", "quantization", "sha256", "vision")}, "sampler": run["sampler"],
           "settings": {"ctx": s["ctx"], "max_tokens": s["maxTokens"], "thinking": s["thinking"], "gpu": first["gpu"],
                        "minutes_per_task": cfg["minutes_per_task"], "harness_seed": first.get("seed")},
           "wording": wording, "tasks": rows}
    (out / f"{model['id']}-w{wording}.json").write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=RESULTS / "models.json")
    ap.add_argument("--models", help="model ids, comma-separated (default: all in the config)")
    ap.add_argument("--tasks", help="default: every task (the vision task for models with an image encoder)")
    ap.add_argument("--wordings", help="default: the config's")
    ap.add_argument("--runtime", type=Path, default=ROOT / "dist", help="the built app (python3 tools/build_web.py)")
    ap.add_argument("--out", type=Path, help="default: results/DATE, or a temporary folder with --dry-run")
    ap.add_argument("--dry-run", action="store_true", help="a recorded trace instead of Chrome and a model; nothing scored")
    a = ap.parse_args(argv)
    cfg = json.loads(a.config.read_text())
    names, kinds, needs = bench_tasks()
    if a.tasks:
        unknown = set(a.tasks.split(",")) - set(names)
        if unknown:
            raise SystemExit(f"unknown tasks: {', '.join(sorted(unknown))} (tasks: {', '.join(names)})")
        names = [n for n in names if n in a.tasks.split(",")]
    wordings = [int(w) for w in a.wordings.split(",")] if a.wordings else cfg["wordings"]
    chosen = a.models.split(",") if a.models else [m["id"] for m in cfg["models"]]
    models, problems = [], []
    for mid in chosen:
        entry = catalog(mid)
        if not entry:
            problems.append(f"{mid}: not in web/models.js")
            continue
        models.append(entry)
        if a.dry_run:
            entry["sha256"] = None  # nothing was read, so nothing was checked
            continue
        for f in filter(None, (entry["file"], entry["vision"])):
            if not (MODELS_DIR / f).exists():
                problems.append(f"{mid}: {MODELS_DIR / f} is missing (from https://huggingface.co/{entry['repo']})")
    if not a.dry_run:
        if not (a.runtime / "index.html").exists():
            problems.append(f"no built app in {a.runtime}: python3 tools/build_web.py")
        relay = (ROOT / "browser/relay/target/release/evolve-relay").exists() or shutil.which("evolve-relay")
        if any(needs.get(n, {}).get("browser") for n in names) and not ((a.runtime / "browser-pkg/browser.js").exists() and relay):
            problems.append("browser tasks need the browser engine: node tools/build_workbench.mjs, and the relay: cargo build --release --manifest-path browser/relay/Cargo.toml")
    if problems:
        raise SystemExit("Cannot start:\n  " + "\n  ".join(problems))

    out = a.out or (Path(tempfile.mkdtemp(prefix="evolve-bench-dry-")) if a.dry_run else RESULTS / datetime.datetime.now(datetime.timezone.utc).date().isoformat())
    (out / "raw").mkdir(parents=True, exist_ok=True)
    run_file = out / "raw" / "run.json"
    build = build_info(a.runtime)
    if run_file.exists():
        run = json.loads(run_file.read_text())
        if run["build"] != build:
            raise SystemExit(f"{out} was started on build {run['build']}, this is {build}: finish it on that build or use a new --out")
    else:
        run = {"date": out.name if re.fullmatch(r"\d{4}-\d{2}-\d{2}", out.name) else datetime.datetime.now(datetime.timezone.utc).date().isoformat(),
               "build": build, "sampler": agent_sampler()}
        run_file.write_text(json.dumps(run, indent=1) + "\n")

    counts = {"ran": 0, "skipped": 0, "failed": 0, "results": 0, "incomplete": 0}
    for model in models:
        if not a.dry_run:
            got = sha256(MODELS_DIR / model["file"])
            if model["sha256"] and got != model["sha256"]:
                print(f"{model['id']}: {model['file']} does not match web/models.js's sha256; skipped", flush=True)
                counts["failed"] += 1
                continue
            model["sha256"] = got
        tasks = [n for n in names if model["vision"] or not needs.get(n, {}).get("vision")]
        for wording in wordings if tasks else []:
            done = 0
            for name in tasks:
                stem = f"{model['id']}-w{wording}-{name}"
                raw_json, raw_trace = out / "raw" / f"{stem}.json", out / "raw" / f"{stem}.jsonl"
                if raw_json.exists():
                    counts["skipped"] += 1
                    done += 1
                    continue
                print(f"{model['name']}, wording {wording}: {name}", flush=True)
                ok = (replay(model, wording, name, raw_json, raw_trace, cfg) if a.dry_run
                      else bench(model, wording, name, raw_json, raw_trace, cfg, a.runtime))
                counts["ran" if ok else "failed"] += 1
                done += ok
            if done == len(tasks):
                assemble(model, wording, tasks, kinds, out, run, cfg, a.dry_run)
                counts["results"] += 1
            else:
                counts["incomplete"] += 1
    if not a.dry_run:
        bench_results.update(ROOT / "docs/benchmark.md", bench_results.load())
    print(f"\n{out}: {counts['ran']} tasks run, {counts['skipped']} already done, {counts['failed']} without a result; "
          f"{counts['results']} results files, {counts['incomplete']} incomplete" + (" (dry run: nothing scored)" if a.dry_run else ""))
    return {**counts, "out": out}


if __name__ == "__main__":
    main()
