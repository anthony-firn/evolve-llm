#!/usr/bin/env python3
"""Run the agent benchmark (tests/agent_bench.py) for every model in results/models.json, in
both wordings, one task per browser process, and write the results:

    python3 tools/build_web.py     # the app to benchmark, in dist/ (commit your changes first)
    python3 tools/bench_run.py     # every model and wording; --models, --tasks, --wordings to narrow

results/DATE/ gets one results file per model and wording (results/schema.json), otlp/ with each
task's trace as OpenTelemetry (tools/trace_otlp.py), and raw/ with what tests/agent_bench.py
wrote. docs/benchmark.md's tables are rewritten from all results files.

A real run names the code that made it: it refuses uncommitted changes, and a dist/ built from
another commit. Resumable: a task with a file in raw/ is not run again, so after a stop the same
command carries on (on a later day, add --out results/DATE); raw/run.json holds the run's
conditions (build, settings, sampler, Chrome, dry run or not), and a resume under other
conditions is refused. A results file is written once all of its tasks are in. Models are never
downloaded: each must be in $EVOLVE_LLM_MODELS (default ~/.cache/evolve-llm/models) and match
its sha256 in web/models.js.

Each task runs with a TMPDIR of its own. When it ends, or times out, or the runner is stopped,
its process group gets SIGTERM (Playwright then closes Chrome and deletes its profile), SIGKILL
after a grace period, and anything still started from that TMPDIR (Chrome runs in a group of its
own) is killed before the folder is removed, so the GPU is free for the next task.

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
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_results  # noqa: E402
import trace_otlp  # noqa: E402
from build_web import source_commit  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
BENCH = ROOT / "tests/agent_bench.py"
FIXTURE = ROOT / "tests/fixtures/trace-qwen3-4b.jsonl"
CHROME = "/usr/bin/google-chrome"  # the browser tests/agent_bench.py launches
MODELS_DIR = Path(os.environ.get("EVOLVE_LLM_MODELS", Path.home() / ".cache/evolve-llm/models"))
SETTINGS = ("machine", "gpu", "ctx", "minutes_per_task", "harness_seed")  # from the config; fixed for a run


def bench_tasks():
    """agent_bench.py's task names, kinds and needs, and its colours, read from its source:
    importing it needs Playwright and Chrome."""
    found = {}
    for node in ast.parse(BENCH.read_text()).body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id in ("TASKS", "KIND", "NEEDS", "COLOURS"):
            name = node.targets[0].id
            found[name] = [k.value for k in node.value.keys] if name == "TASKS" else ast.literal_eval(node.value)
    return found["TASKS"], found["KIND"], found["NEEDS"], found["COLOURS"]


def catalog(model_id):
    """A model's entry in web/models.js: name, repo, file, sha256, quantization, image encoder."""
    m = re.search(r"\{ id: '" + re.escape(model_id) + r"',.*?(?=\n  \{ id: |\n\];)", (ROOT / "web/models.js").read_text(), re.S)
    if not m:
        return None
    get = lambda key: (re.search(rf"\b{key}: '([^']*)'", m[0]) or [None, None])[1]  # noqa: E731
    vision = re.search(r"vision: \{ file: '([^']*)'", m[0])
    return {"id": model_id, "name": get("name"), "repo": get("repo"), "file": get("file"), "sha256": get("sha256"),
            "quantization": get("quant"), "vision": vision[1] if vision else None, "vision_sha256": None}


def agent_sampler(runtime):
    """How the app samples on agent turns, read from the built app (web/app.js without one)."""
    app = runtime / "app.js" if (runtime / "app.js").exists() else ROOT / "web/app.js"
    m = re.search(r"type:'agent_turn'.*?sampler:\{([^}]*)\}", app.read_text())
    pairs = dict(kv.split(":") for kv in m[1].split(","))
    return {k: int(v) if re.fullmatch(r"-?\d+", v) else float(v) for k, v in pairs.items()}


def build_info(runtime):
    built = runtime / "pkg/BUILD.json"
    b = json.loads(built.read_text()) if built.exists() else {}
    return {"commit": source_commit(ROOT), "app_commit": b.get("commit"), "wasm_sha256": b.get("wasm_sha256")}


def build_problems(build):
    """Why a real run must not start on this build: results must name the code that made them."""
    if not build["commit"]:
        return ["not in a git checkout"]
    if build["commit"].endswith("-dirty"):
        return ["uncommitted changes: commit them first, so the results name the code that made them"]
    if build["app_commit"] != build["commit"]:
        return [f"the built app is from {build['app_commit'] or 'an unknown commit'}, not {build['commit'][:12]}: python3 tools/build_web.py"]
    return []


def chrome_version():
    try:
        return subprocess.run([CHROME, "--version"], capture_output=True, text=True, timeout=60).stdout.strip() or None
    except OSError:
        return None


def task_seed(base, model_id, wording):
    """The harness's seed for one model and wording (the look task's colour): it differs between
    them, and a rerun repeats it."""
    return None if base is None else int(hashlib.sha256(f"{base}|{model_id}|{wording}".encode()).hexdigest(), 16) % 2**32


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    return h.hexdigest()


def verify(model):
    """Problems with a model's files; records the hashes of the files that will run. The image
    encoder has no hash in web/models.js, so its hash is recorded, not checked."""
    if not model["sha256"]:
        return [f"{model['id']}: web/models.js has no sha256 for {model['file']}, so the file cannot be checked"]
    if sha256(MODELS_DIR / model["file"]) != model["sha256"]:
        return [f"{model['id']}: {MODELS_DIR / model['file']} does not match web/models.js's sha256"]
    if model["vision"]:
        model["vision_sha256"] = sha256(MODELS_DIR / model["vision"])
    return []


def open_run(out, conditions):
    """The run's record in raw/run.json: made on the first call, and the same conditions required
    on every resume, so one results file never mixes builds, settings or dry runs."""
    run_file = out / "raw" / "run.json"
    if run_file.exists():
        run = json.loads(run_file.read_text())
        changed = [k for k in conditions if run.get(k) != conditions[k]]
        if changed:
            raise SystemExit(f"{out} was started with other {', '.join(changed)}: " + "; ".join(f"{k} {run.get(k)} then, {conditions[k]} now" for k in changed)
                             + ". Finish it as it was, or use a new --out.")
        return run
    date = out.name if re.fullmatch(r"\d{4}-\d{2}-\d{2}", out.name) else datetime.datetime.now(datetime.timezone.utc).date().isoformat()
    run = {"date": date, **conditions}
    run_file.write_text(json.dumps(run, indent=1) + "\n")
    return run


def replay(model, wording, task, raw_json, raw_trace, cfg, seed):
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
    raw_json.write_text(json.dumps({"model": model["file"], "gpu": cfg["gpu"], "wording": wording, "seed": seed, "settings": settings, "rows": [row]}))
    return True


def using(tmp):
    """This user's processes whose command line or TMPDIR mentions `tmp`. Without /proc (macOS) ps shows command
    lines but no environments, so there only the command line counts (Chrome's names its profile in TMPDIR)."""
    mark, env = str(tmp).encode(), b"TMPDIR=" + str(tmp).encode() + b"\0"
    if not Path("/proc").is_dir():
        listed = subprocess.run(["ps", "-x", "-ww", "-U", str(os.getuid()), "-o", "pid=,command="], capture_output=True)
        for line in listed.stdout.splitlines():
            pid, _, command = line.strip().partition(b" ")
            if pid.isdigit() and mark in command:
                yield int(pid)
        return
    for p in Path("/proc").iterdir():
        if p.name.isdigit():
            try:
                if mark in (p / "cmdline").read_bytes() or env in (p / "environ").read_bytes():
                    yield int(p.name)
            except OSError:
                pass


def stop(proc, tmp, grace=35):
    """End a task's processes and remove its TMPDIR: SIGTERM to its group, so Playwright closes
    Chrome and deletes its profile; SIGKILL after `grace` seconds; then whatever still runs from
    the TMPDIR (Chrome leads a process group of its own), with its group."""
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        end = time.monotonic() + grace
        while time.monotonic() < end:
            proc.poll()  # reap the leader, so an empty group reads as gone
            os.killpg(proc.pid, 0)
            time.sleep(0.2)
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    proc.wait()
    for pid in using(tmp):
        try:
            group = os.getpgid(pid)
            os.killpg(group, signal.SIGKILL) if group != os.getpgrp() else os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    shutil.rmtree(tmp, ignore_errors=True)


def bench(model, wording, task, raw_json, raw_trace, cfg, runtime, seed, grace=35):
    """One task in its own browser process; the raw files appear only when it finished."""
    tmp_json, tmp_trace = raw_json.with_suffix(".json.tmp"), raw_trace.with_suffix(".jsonl.tmp")
    cmd = [sys.executable, "-B", str(BENCH), "--runtime", str(runtime), str(MODELS_DIR / model["file"]), "--tasks", task, "--wording", str(wording),
           "--gpu", cfg["gpu"], "--ctx", str(cfg["ctx"]), "--minutes", str(cfg["minutes_per_task"]), "--out", str(tmp_json), "--trace", str(tmp_trace)]
    cmd += ["--seed", str(seed)] if seed is not None else []
    cmd += ["--vision", str(MODELS_DIR / model["vision"])] if model.get("vision") else []
    tmp_json.unlink(missing_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="evolve-bench-task-"))
    proc = subprocess.Popen(cmd, start_new_session=True, env={**os.environ, "TMPDIR": str(tmp)})
    try:
        code = proc.wait(timeout=(cfg["minutes_per_task"] + cfg.get("load_minutes", 20)) * 60)
    except subprocess.TimeoutExpired:
        code = "timeout"
    finally:
        stop(proc, tmp, grace)
    rows = json.loads(tmp_json.read_text())["rows"] if tmp_json.exists() else []
    if code != 0 or not rows:
        print(f"  {task}: no result ({'exit ' + str(code) if code != 0 else 'skipped by agent_bench, see above'}); it runs again next time", flush=True)
        tmp_json.unlink(missing_ok=True)
        tmp_trace.unlink(missing_ok=True)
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


def assemble(model, wording, names, kinds, out, run, partial):
    """The results file for one model and wording, and each task's OTLP file."""
    rows, first = [], None
    for name in names:
        stem = f"{model['id']}-w{wording}-{name}"
        raw = json.loads((out / "raw" / f"{stem}.json").read_text())
        first = first or raw
        if (raw["settings"], raw["gpu"]) != (first["settings"], first["gpu"]):
            raise SystemExit(f"{stem} ran with other settings than {names[0]}: {raw['settings']} against {first['settings']}")
        events = trace_otlp.read(out / "raw" / f"{stem}.jsonl")
        row = raw["rows"][0]
        meta = {"task": name, "kind": kinds.get(name, "other"), "wording": wording, "ok": bool(row["ok"]), "detail": row["detail"]}
        (out / "otlp").mkdir(exist_ok=True)
        trace_otlp.write(out / "otlp" / f"{stem}.json", trace_otlp.to_otlp(events, meta, {"evolve.model.file": model["file"], "evolve.build.commit": run["build"]["commit"]}))
        rows.append(task_row(row, events, meta["kind"], f"otlp/{stem}.json"))
    s, c = first["settings"], run["settings"]
    doc = {"schema": "evolve-llm-bench/1", "date": run["date"], **({"dry_run": True} if run["dry_run"] else {}), **({"partial": True} if partial else {}),
           "build": run["build"], "machine": c["machine"], "chrome": run["chrome"],
           "model": {k: model.get(k) for k in ("id", "name", "repo", "file", "quantization", "sha256", "vision", "vision_sha256")}, "sampler": run["sampler"],
           "settings": {"ctx": s["ctx"], "max_tokens": s["maxTokens"], "thinking": s["thinking"], "gpu": first["gpu"],
                        "minutes_per_task": c["minutes_per_task"], "harness_seed": c["harness_seed"]},
           "wording": wording, "tasks": rows}
    (out / f"{model['id']}-w{wording}.json").write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=RESULTS / "models.json")
    ap.add_argument("--models", help="model ids, comma-separated (default: all in the config)")
    ap.add_argument("--tasks", help="default: every task (the vision task for models with an image encoder); fewer make a partial run, left out of the tables")
    ap.add_argument("--wordings", help="default: the config's")
    ap.add_argument("--runtime", type=Path, default=ROOT / "dist", help="the built app (python3 tools/build_web.py)")
    ap.add_argument("--out", type=Path, help="default: results/DATE, or a temporary folder with --dry-run")
    ap.add_argument("--dry-run", action="store_true", help="a recorded trace instead of Chrome and a model; nothing scored")
    a = ap.parse_args(argv)
    cfg = json.loads(a.config.read_text())
    all_names, kinds, needs, _ = bench_tasks()
    names = all_names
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
        missing = [MODELS_DIR / f for f in filter(None, (entry["file"], entry["vision"])) if not (MODELS_DIR / f).exists()]
        problems += [f"{mid}: {p} is missing (from https://huggingface.co/{entry['repo']})" for p in missing]
        if not missing:
            problems += verify(entry)
    build = build_info(a.runtime)
    if not a.dry_run:
        problems += build_problems(build)
        if not (a.runtime / "index.html").exists():
            problems.append(f"no built app in {a.runtime}: python3 tools/build_web.py")
        if not Path(CHROME).exists():
            problems.append(f"no Chrome at {CHROME}")
        relay = (ROOT / "browser/relay/target/release/evolve-relay").exists() or shutil.which("evolve-relay")
        if any(needs.get(n, {}).get("browser") for n in names) and not ((a.runtime / "browser-pkg/browser.js").exists() and relay):
            problems.append("browser tasks need the browser engine (python3 tools/build_web.py builds it) and the relay: cargo build --release --manifest-path browser/relay/Cargo.toml")
    if problems:
        raise SystemExit("Cannot start:\n  " + "\n  ".join(problems))

    out = a.out or (Path(tempfile.mkdtemp(prefix="evolve-bench-dry-")) if a.dry_run else RESULTS / datetime.datetime.now(datetime.timezone.utc).date().isoformat())
    (out / "raw").mkdir(parents=True, exist_ok=True)
    run = open_run(out, {"dry_run": a.dry_run, "build": build, "sampler": agent_sampler(a.runtime),
                         "chrome": None if a.dry_run else chrome_version(), "settings": {k: cfg.get(k) for k in SETTINGS}})

    counts = {"ran": 0, "skipped": 0, "failed": 0, "results": 0, "incomplete": 0}
    for model in models:
        full = [n for n in all_names if model["vision"] or not needs.get(n, {}).get("vision")]
        tasks = [n for n in names if n in full]
        for wording in wordings if tasks else []:
            seed = task_seed(cfg.get("harness_seed"), model["id"], wording)
            done = 0
            for name in tasks:
                stem = f"{model['id']}-w{wording}-{name}"
                raw_json, raw_trace = out / "raw" / f"{stem}.json", out / "raw" / f"{stem}.jsonl"
                if raw_json.exists():
                    counts["skipped"] += 1
                    done += 1
                    continue
                print(f"{model['name']}, wording {wording}: {name}", flush=True)
                ok = (replay(model, wording, name, raw_json, raw_trace, cfg, seed) if a.dry_run
                      else bench(model, wording, name, raw_json, raw_trace, cfg, a.runtime, seed))
                counts["ran" if ok else "failed"] += 1
                done += ok
            if done == len(tasks):
                assemble(model, wording, tasks, kinds, out, run, partial=len(tasks) < len(full))
                counts["results"] += 1
            else:
                counts["incomplete"] += 1
    if not a.dry_run:
        bench_results.update(ROOT / "docs/benchmark.md", bench_results.load())
    print(f"\n{out}: {counts['ran']} tasks run, {counts['skipped']} already done, {counts['failed']} without a result; "
          f"{counts['results']} results files, {counts['incomplete']} incomplete" + (" (dry run: nothing scored)" if a.dry_run else ""))
    return {**counts, "out": out}


if __name__ == "__main__":
    # SIGTERM and SIGHUP end the run the way Ctrl-C does, through the task's cleanup.
    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, lambda n, _: sys.exit(128 + n))
    main()
