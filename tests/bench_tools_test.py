"""The benchmark's tools without a browser, GPU or model: the OpenTelemetry export of a recorded
trace (tests/fixtures/trace-qwen3-4b.jsonl: two real Qwen3 4B runs of 2026-11-22, one with a
failed call, empty-reply repairs and an error, one with two approvals), the results format and
tables, and the runner: its call to agent_bench, process cleanup, build and resume checks, seeds,
model hashes, and a dry run with resume.

    python3 tests/bench_tools_test.py
"""
import contextlib
import hashlib
import io
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import bench_results  # noqa: E402
import bench_run  # noqa: E402
import trace_otlp  # noqa: E402
from build_web import source_commit  # noqa: E402

FIXTURE = ROOT / "tests/fixtures/trace-qwen3-4b.jsonl"
SCHEMA = json.loads((ROOT / "results/schema.json").read_text())


def spans_of(request):
    (rs,) = request["resourceSpans"]
    (ss,) = rs["scopeSpans"]
    return ss["spans"]


def attrs(span):
    out = {}
    for a in span["attributes"]:
        (kind, v), = a["value"].items()
        out[a["key"]] = int(v) if kind == "intValue" else [list(x.values())[0] for x in v["values"]] if kind == "arrayValue" else v
    return out


def quietly(fn, *args, **kw):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*args, **kw)


def gone(pid, seconds=10):
    """Whether a process has ended (or is a zombie) within `seconds`."""
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if not Path("/proc").is_dir():  # macOS: ps gives the state; nothing at all once the process has gone
            state = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
            if not state or state.startswith("Z"):
                return True
            time.sleep(0.1)
            continue
        try:
            if (Path(f"/proc/{pid}/stat").read_text().split(") ", 1)[1][0]) == "Z":
                return True
        except (FileNotFoundError, ProcessLookupError):
            return True
        time.sleep(0.1)
    return False


class TraceToOtlp(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.events = trace_otlp.read(FIXTURE)
        cls.request = trace_otlp.to_otlp(cls.events, {"task": "docs-line", "kind": "coding", "ok": True, "wording": 1})
        cls.spans = spans_of(cls.request)
        cls.by_trace = {}
        for s in cls.spans:
            cls.by_trace.setdefault(s["traceId"], []).append(s)

    def test_otlp_json_shape(self):
        # OTLP/JSON: hex ids (32 and 16), int64 as strings, enums as numbers, one line.
        for s in self.spans:
            self.assertRegex(s["traceId"], r"^[0-9a-f]{32}$")
            self.assertRegex(s["spanId"], r"^[0-9a-f]{16}$")
            self.assertRegex(s["startTimeUnixNano"], r"^\d{19}$")
            self.assertGreaterEqual(int(s["endTimeUnixNano"]), int(s["startTimeUnixNano"]))
            self.assertEqual(s["kind"], 3 if s["name"].startswith("chat ") else 1)  # model calls are CLIENT spans
            self.assertIn(s["status"].get("code", 0), (0, 2))
            for a in s["attributes"]:
                (kind, v), = a["value"].items()
                self.assertIn(kind, ("stringValue", "intValue", "boolValue", "doubleValue", "arrayValue"))
                if kind == "intValue":
                    self.assertIsInstance(v, str)
            if s["status"]:
                self.assertIn(attrs(s)["error.type"], ("tool_error", "model_error", "run_error"))
            if s["name"].startswith(("chat ", "invoke_agent")):
                self.assertEqual(attrs(s)["gen_ai.provider.name"], "evolve-llm")
        res = {a["key"]: a["value"]["stringValue"] for a in self.request["resourceSpans"][0]["resource"]["attributes"]}
        self.assertEqual(res["service.name"], "evolve-llm")
        with tempfile.TemporaryDirectory() as d:
            trace_otlp.write(Path(d) / "x.json", self.request)
            text = (Path(d) / "x.json").read_text()
        self.assertEqual(text.count("\n"), 1)
        self.assertEqual(json.loads(text), self.request)

    def test_tree_task_step_tool(self):
        self.assertEqual(len(self.by_trace), 2, "one trace per run")
        for spans in self.by_trace.values():
            ids = {s["spanId"] for s in spans}
            self.assertEqual(len(ids), len(spans))
            roots = [s for s in spans if "parentSpanId" not in s]
            self.assertEqual([r["name"] for r in roots], ["invoke_agent evolve-llm"])
            self.assertEqual(attrs(roots[0])["evolve.task"], "docs-line")
            for s in spans:
                if s is not roots[0]:
                    self.assertIn(s["parentSpanId"], ids)
                parent = next((p for p in spans if p["spanId"] == s.get("parentSpanId")), None)
                if s["name"].startswith("step "):
                    self.assertIs(parent, roots[0])
                elif s["name"].startswith(("chat ", "execute_tool ")):
                    self.assertTrue(parent["name"].startswith("step "))
                    self.assertGreaterEqual(int(s["startTimeUnixNano"]), int(parent["startTimeUnixNano"]))
                    self.assertLessEqual(int(s["endTimeUnixNano"]), int(parent["endTimeUnixNano"]))

    def test_run_with_approvals(self):
        spans = next(v for v in self.by_trace.values() if any(s["name"] == "execute_tool bash" and attrs(s)["evolve.approvals.requested"] for s in v))
        root = attrs(spans[0])
        self.assertEqual(spans[0]["startTimeUnixNano"], str(trace_otlp.ns("2026-11-22T15:59:38.480Z")))
        self.assertEqual(spans[0]["endTimeUnixNano"], str(trace_otlp.ns("2026-11-22T16:02:35.633Z")))
        self.assertEqual(spans[0]["status"], {})
        self.assertEqual((root["gen_ai.usage.input_tokens"], root["gen_ai.usage.output_tokens"], root["evolve.prompt.computed_tokens"]), (2260 + 2846, 151 + 126, 2260 + 590))
        self.assertEqual(root["gen_ai.usage.cache_read.input_tokens"], 2846 - 590)
        self.assertEqual((root["evolve.approvals.requested"], root["evolve.approvals.declined"], root["evolve.interventions"]), (2, 0, 0))
        self.assertEqual((root["evolve.task"], root["evolve.task.ok"], root["gen_ai.request.model"]), ("docs-line", True, "Qwen3 4B"))
        self.assertEqual([e["name"] for e in spans[0]["events"]], ["split"])  # the model load before the run
        self.assertEqual(sorted(s["name"] for s in spans if s["name"].startswith("step")), ["step 1", "step 2"])
        (tool,) = [s for s in spans if s["name"].startswith("execute_tool")]
        t = attrs(tool)
        self.assertEqual((t["gen_ai.tool.name"], t["gen_ai.operation.name"]), ("bash", "execute_tool"))
        self.assertTrue(t["gen_ai.tool.call.arguments"].startswith('{"command":"git clone'))
        self.assertEqual([(e["name"], attrs(e)["evolve.approval.allowed"]) for e in tool["events"]], [("approval", True), ("approval", True)])
        self.assertTrue(attrs(tool["events"][0])["evolve.approval.question"].startswith("Push 1 commit"))
        chat = attrs(next(s for s in spans if s["name"] == "chat Qwen3 4B" and attrs(s)["gen_ai.usage.input_tokens"] == 2260))
        self.assertEqual((chat["gen_ai.usage.output_tokens"], chat["gen_ai.response.finish_reasons"], chat["evolve.prefill_ms"]), (151, ["end"], 68737))
        self.assertEqual(chat["gen_ai.usage.cache_read.input_tokens"], 0)
        self.assertEqual(json.loads(chat["gen_ai.output.messages"]), [{"role": "assistant", "parts": [{"type": "text", "content": json.loads(FIXTURE.read_text().splitlines()[-7])["text"]}], "finish_reason": "end"}])

    def test_run_with_failures_and_repairs(self):
        spans = next(v for v in self.by_trace.values() if v[0]["status"])
        self.assertEqual(spans[0]["status"], {"code": 2, "message": "The model kept replying with nothing after its tool results."})
        root = attrs(spans[0])
        self.assertEqual((root["evolve.turns"], root["evolve.tool_calls"], root["evolve.failed_calls"], root["evolve.repairs"]), (8, 4, 1, 3))
        self.assertEqual(root["error.type"], "run_error")
        self.assertNotIn("gen_ai.usage.cache_read.input_tokens", root)  # this older trace has no cache counts
        failed = [s for s in spans if s["status"].get("code") == 2 and s["name"].startswith("execute_tool")]
        self.assertEqual(len(failed), 1)
        self.assertIn("edit: command not found", attrs(failed[0])["gen_ai.tool.call.result"])
        self.assertEqual(attrs(failed[0])["error.type"], "tool_error")
        repairs = [e for s in spans for e in s.get("events", []) if e["name"] == "format_repair"]
        self.assertEqual(len(repairs), 3)
        read = attrs(next(s for s in spans if s["name"] == "execute_tool read"))
        self.assertLessEqual(len(read["gen_ai.tool.call.result"]), trace_otlp.CLIP + 40)  # an 8,000-character README, cut

    def test_same_trace_same_file(self):
        again = trace_otlp.to_otlp(trace_otlp.read(FIXTURE), {"task": "docs-line", "kind": "coding", "ok": True, "wording": 1})
        self.assertEqual(json.dumps(again), json.dumps(self.request))
        other = trace_otlp.to_otlp(self.events)
        self.assertNotEqual(spans_of(other)[0]["traceId"], self.spans[0]["traceId"])
        self.assertEqual(spans_of(other)[0]["name"], "invoke_agent evolve-llm")

    def test_cut_off_trace(self):
        # A trace that ends mid-run (the tab closed): spans still close, marked incomplete.
        lines = FIXTURE.read_text().splitlines()
        cut = [json.loads(line) for line in lines[-9:-3]]  # split, run, turn, tool, two asks: no result, no done
        spans = spans_of(trace_otlp.to_otlp(cut))
        self.assertEqual(attrs(spans[0])["evolve.incomplete"], True)
        tool = next(s for s in spans if s["name"].startswith("execute_tool"))
        self.assertEqual(attrs(tool)["evolve.incomplete"], True)
        self.assertEqual(len(tool["events"]), 2)

    def test_browser_approvals_traced(self):
        # The app traces a browser action's approval like a GitHub one, so it becomes a span event.
        app = (ROOT / "web/app.js").read_text()
        (line,) = [x for x in app.splitlines() if "confirmBrowserAction:" in x]
        self.assertRegex(line, r"trace\(\{type:'ask',.*question:t,allowed,browser:true\}\)")
        ev = [json.loads(x) for x in FIXTURE.read_text().splitlines()[-8:-5]]  # run, turn, tool
        ev.append({"seq": 9, "time": ev[-1]["time"], "type": "ask", "question": "Pi wants to click [3] Add Blue Kettle to cart", "allowed": False, "browser": True})
        (tool,) = [s for s in spans_of(trace_otlp.to_otlp(ev)) if s["name"].startswith("execute_tool")]
        self.assertEqual((attrs(tool)["evolve.approvals.declined"], attrs(tool["events"][0])["evolve.approval.question"]), (1, "Pi wants to click [3] Add Blue Kettle to cart"))


class Results(unittest.TestCase):
    def test_page_matches_results(self):
        # docs/benchmark.md's tables are what tools/bench_results.py makes from results/.
        page = (ROOT / "docs/benchmark.md").read_text()
        block = page.split(bench_results.BEGIN, 1)[1].split(bench_results.END, 1)[0].strip()
        self.assertEqual(block, bench_results.render(bench_results.load()).strip())

    def test_pending_when_empty(self):
        self.assertIn("Runs pending", bench_results.render([]))
        self.assertIn("## What earlier rounds found", (ROOT / "docs/benchmark.md").read_text())  # the link in that text

    def test_missing_fields_named(self):
        self.assertEqual(bench_results.missing({"schema": "evolve-llm-bench/1", "tasks": [{"task": "x"}]}, SCHEMA)[:1], ["date missing"])
        self.assertIn("tasks.0.ok missing", bench_results.missing({"tasks": [{"task": "x"}]}, SCHEMA))


class Runner(unittest.TestCase):
    def test_reads_sources(self):
        names, kinds, needs, colours = bench_run.bench_tasks()
        self.assertEqual(len(names), 11)
        self.assertEqual(set(kinds), set(names))
        self.assertTrue(needs["look"]["vision"])
        self.assertEqual(len(colours), 6)
        s = bench_run.agent_sampler(ROOT / "no-build")  # no built app: web/app.js
        self.assertEqual((s["temperature"], s["seed"]), (0, 1))
        with tempfile.TemporaryDirectory() as d:  # a built app: its own app.js
            (Path(d) / "app.js").write_text("x({type:'agent_turn',a:1,sampler:{temperature:0.5,seed:7}});\n")
            self.assertEqual(bench_run.agent_sampler(Path(d)), {"temperature": 0.5, "seed": 7})
        cfg = json.loads((ROOT / "results/models.json").read_text())
        for m in cfg["models"]:
            entry = bench_run.catalog(m["id"])
            self.assertTrue(entry and re.fullmatch(r"[0-9a-f]{64}", entry["sha256"]) and entry["file"].endswith(".gguf") and entry["quantization"], m["id"])
        self.assertEqual(bench_run.catalog("qwen3-vl-2b")["vision"], "mmproj-Qwen3VL-2B-Instruct-F16.gguf")
        self.assertIsNone(bench_run.catalog("qwen3.5-4b")["vision"])

    def test_seed_per_model_and_wording(self):
        # agent_bench seeds Python's random, then picks the look task's colour first.
        _, _, _, colours = bench_run.bench_tasks()
        cfg = json.loads((ROOT / "results/models.json").read_text())
        seeds = {(m["id"], w): bench_run.task_seed(cfg["harness_seed"], m["id"], w) for m in cfg["models"] for w in cfg["wordings"]}
        self.assertEqual(len(set(seeds.values())), len(seeds))
        self.assertGreater(len({random.Random(s).choice(sorted(colours)) for s in seeds.values()}), 1)
        self.assertEqual(seeds[("qwen3-vl-2b", 1)], bench_run.task_seed(cfg["harness_seed"], "qwen3-vl-2b", 1))
        self.assertIsNone(bench_run.task_seed(None, "qwen3-vl-2b", 1))

    def test_source_commit_ignores_the_runners_outputs(self):
        with tempfile.TemporaryDirectory() as d:
            git = lambda *a: subprocess.run(["git", "-C", d, *a], check=True, capture_output=True)  # noqa: E731
            git("init", "-q")
            for f in ("docs/benchmark.md", "results/README.md", "tools/x.py"):
                (Path(d) / f).parent.mkdir(parents=True, exist_ok=True)
                (Path(d) / f).write_text("a\n")
            git("add", "-A")
            git("-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-qm", "x")
            head = subprocess.run(["git", "-C", d, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
            (Path(d) / "docs/benchmark.md").write_text("tables\n")
            (Path(d) / "results/README.md").write_text("b\n")
            self.assertEqual(source_commit(Path(d)), head)
            (Path(d) / "tools/x.py").write_text("b\n")
            self.assertEqual(source_commit(Path(d)), head + "-dirty")

    def test_real_runs_name_their_code(self):
        c = "a" * 40
        self.assertEqual(bench_run.build_problems({"commit": c, "app_commit": c, "wasm_sha256": None}), [])
        self.assertIn("uncommitted", bench_run.build_problems({"commit": c + "-dirty", "app_commit": c + "-dirty"})[0])
        self.assertIn("tools/build_web.py", bench_run.build_problems({"commit": c, "app_commit": "b" * 40})[0])
        self.assertIn("tools/build_web.py", bench_run.build_problems({"commit": c, "app_commit": None})[0])

    def test_resume_requires_the_same_conditions(self):
        base = {"dry_run": True, "build": {"commit": "a"}, "sampler": {"temperature": 0}, "chrome": None,
                "settings": {"machine": "m", "gpu": "pooled", "ctx": 8192, "minutes_per_task": 20, "harness_seed": 1}}
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "2026-12-06"
            (out / "raw").mkdir(parents=True)
            self.assertEqual(bench_run.open_run(out, base)["date"], "2026-12-06")
            self.assertEqual(bench_run.open_run(out, base)["date"], "2026-12-06")
            for change in ({"dry_run": False}, {"settings": {**base["settings"], "ctx": 4096}}, {"build": {"commit": "b"}},
                           {"chrome": "Google Chrome 999"}, {"sampler": {"temperature": 1}}):
                with self.assertRaises(SystemExit) as e:
                    bench_run.open_run(out, {**base, **change})
                self.assertIn(next(iter(change)), str(e.exception))

    def test_model_hashes(self):
        saved = bench_run.MODELS_DIR
        try:
            with tempfile.TemporaryDirectory() as d:
                bench_run.MODELS_DIR = Path(d)
                (Path(d) / "m.gguf").write_bytes(b"model")
                (Path(d) / "mmproj.gguf").write_bytes(b"encoder")
                good = hashlib.sha256(b"model").hexdigest()
                entry = {"id": "m", "file": "m.gguf", "sha256": good, "vision": "mmproj.gguf", "vision_sha256": None}
                self.assertEqual(bench_run.verify(entry), [])
                self.assertEqual(entry["vision_sha256"], hashlib.sha256(b"encoder").hexdigest())
                self.assertIn("does not match", bench_run.verify({**entry, "sha256": "0" * 64})[0])
                self.assertIn("no sha256", bench_run.verify({**entry, "sha256": None})[0])
        finally:
            bench_run.MODELS_DIR = saved

    def stub(self, d, body):
        """A stand-in for tests/agent_bench.py: records its argv and TMPDIR, then runs `body`."""
        stub = d / "stub.py"
        stub.write_text(f"""import json, os, subprocess, sys, time
sys.path.insert(0, {str(ROOT / 'tools')!r})
from pathlib import Path
import bench_run
argv = sys.argv[1:]
assert sys.flags.dont_write_bytecode
get = lambda k: argv[argv.index(k) + 1]
Path({str(d / 'argv.json')!r}).write_text(json.dumps(argv))
Path({str(d / 'tmpdir')!r}).write_text(os.environ["TMPDIR"])
""" + body)
        return stub

    def test_real_mode_calls_agent_bench(self):
        # bench() with a stand-in for tests/agent_bench.py: every flag it passes is one agent_bench
        # declares, the raw files appear only on success, and a failed task leaves nothing behind.
        declared = set(re.findall(r'add_argument\("(--[a-z-]+)"', (ROOT / "tests/agent_bench.py").read_text()))
        cfg = {"gpu": "pooled", "ctx": 8192, "minutes_per_task": 1, "harness_seed": 1}
        model = bench_run.catalog("qwen3-vl-2b")
        seed = bench_run.task_seed(1, "qwen3-vl-2b", 2)
        saved = bench_run.BENCH
        try:
            with tempfile.TemporaryDirectory() as d:
                d = Path(d)
                bench_run.BENCH = self.stub(d, """if get("--tasks") == "merge":
    sys.exit(1)
bench_run.replay({"file": Path(argv[2]).name}, int(get("--wording")), get("--tasks"), Path(get("--out")), Path(get("--trace")), {"ctx": int(get("--ctx")), "gpu": get("--gpu")}, int(get("--seed")))
""")
                raw_json, raw_trace = d / "t.json", d / "t.jsonl"
                self.assertTrue(quietly(bench_run.bench, model, 2, "look", raw_json, raw_trace, cfg, d, seed))
                argv = json.loads((d / "argv.json").read_text())
                self.assertEqual({a for a in argv if a.startswith("--")} - declared, set())
                self.assertEqual(argv[argv.index("--vision") + 1], str(bench_run.MODELS_DIR / model["vision"]))
                self.assertEqual(int(argv[argv.index("--seed") + 1]), seed)
                self.assertTrue(raw_json.exists() and raw_trace.exists())
                self.assertFalse(Path((d / "tmpdir").read_text()).exists(), "the task's TMPDIR is removed")
                self.assertEqual(sorted(p.name for p in d.glob("*.tmp")), [])
                self.assertFalse(quietly(bench_run.bench, model, 1, "merge", d / "m.json", d / "m.jsonl", cfg, d, seed))
                self.assertFalse((d / "m.json").exists())
                self.assertEqual(sorted(p.name for p in d.glob("*.tmp")), [])
        finally:
            bench_run.BENCH = saved

    def test_timeout_ends_every_process(self):
        # A task that hangs, with a process in a session of its own (as Playwright starts Chrome):
        # after the timeout both are gone and the task's TMPDIR is removed.
        cfg = {"gpu": "pooled", "ctx": 8192, "minutes_per_task": 0.05, "load_minutes": 0, "harness_seed": 1}
        saved = bench_run.BENCH
        try:
            with tempfile.TemporaryDirectory() as d:
                d = Path(d)
                bench_run.BENCH = self.stub(d, f"""child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)", os.environ["TMPDIR"] + "/profile"], start_new_session=True)
Path({str(d / 'pids')!r}).write_text(f"{{os.getpid()}} {{child.pid}}")
time.sleep(120)
""")
                t0 = time.monotonic()
                self.assertFalse(quietly(bench_run.bench, bench_run.catalog("qwen3.5-4b"), 1, "bugfix", d / "t.json", d / "t.jsonl", cfg, d, 1, grace=5))
                self.assertLess(time.monotonic() - t0, 30)
                for pid in map(int, (d / "pids").read_text().split()):
                    self.assertTrue(gone(pid), f"process {pid} still runs")
                self.assertFalse(Path((d / "tmpdir").read_text()).exists())
        finally:
            bench_run.BENCH = saved

    def test_dry_run_and_resume(self):
        page = (ROOT / "docs/benchmark.md").read_text()
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "run"
            args = ["--dry-run", "--out", str(out), "--models", "qwen3.5-4b,qwen3-vl-2b", "--tasks", "docs-line,look", "--wordings", "1,2"]
            first = quietly(bench_run.main, args)
            # Qwen3.5 4B has no image encoder, so it skips look: 2 wordings x (1 + 2) tasks.
            self.assertEqual((first["ran"], first["skipped"], first["results"], first["incomplete"]), (6, 0, 4, 0))
            docs = sorted(out.glob("*.json"))
            self.assertEqual([p.name for p in docs], ["qwen3-vl-2b-w1.json", "qwen3-vl-2b-w2.json", "qwen3.5-4b-w1.json", "qwen3.5-4b-w2.json"])
            self.assertEqual(len(list((out / "otlp").glob("*.json"))), 6)
            for p in docs:
                doc = json.loads(p.read_text())
                self.assertEqual(bench_results.missing(doc, SCHEMA), [])
                self.assertTrue(doc["dry_run"] and doc["partial"])
                self.assertIsNone(doc["model"]["sha256"])
                self.assertEqual(doc["sampler"]["temperature"], 0)
                for t in doc["tasks"]:
                    self.assertFalse(t["ok"])
                    self.assertEqual((t["approvals"], t["interventions"], t["tokens"]["output"]), ({"requested": 2, "declined": 0}, 0, 277))
                    self.assertTrue((out / t["otlp"]).exists())
            self.assertEqual(bench_results.load(docs), [], "dry runs never reach the tables")
            self.assertEqual(len(bench_results.load(docs, hidden=True)), 4)
            # Resume: nothing runs again; a missing task runs alone.
            again = quietly(bench_run.main, args)
            self.assertEqual((again["ran"], again["skipped"]), (0, 6))
            (out / "raw/qwen3-vl-2b-w2-look.json").unlink()
            third = quietly(bench_run.main, args)
            self.assertEqual((third["ran"], third["skipped"], third["results"]), (1, 5, 4))
            # Every task of a model: not partial.
            full = quietly(bench_run.main, ["--dry-run", "--out", str(Path(d) / "full"), "--models", "qwen3.5-4b", "--wordings", "1"])
            self.assertEqual((full["ran"], full["results"]), (10, 1))
            self.assertNotIn("partial", json.loads((Path(d) / "full/qwen3.5-4b-w1.json").read_text()))
            # One results file never mixes settings: a task run with another context is refused.
            raw = out / "raw/qwen3-vl-2b-w1-look.json"
            changed = json.loads(raw.read_text())
            changed["settings"]["ctx"] = 4096
            raw.write_text(json.dumps(changed))
            with self.assertRaises(SystemExit):
                quietly(bench_run.main, args)
        self.assertEqual((ROOT / "docs/benchmark.md").read_text(), page, "a dry run leaves the page alone")

    def test_schema_validation(self):
        try:
            import jsonschema
        except ImportError:
            self.skipTest("jsonschema is not installed: the full schema is not checked (required fields are, above)")
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "run"
            quietly(bench_run.main, ["--dry-run", "--out", str(out), "--models", "qwen3-vl-2b", "--wordings", "1"])
            doc = json.loads((out / "qwen3-vl-2b-w1.json").read_text())
        jsonschema.validate(doc, SCHEMA)
        real = {k: v for k, v in doc.items() if k != "dry_run"}
        with self.assertRaises(jsonschema.ValidationError):  # a real result must name the file's hash
            jsonschema.validate(real, SCHEMA)
        jsonschema.validate({**real, "model": {**real["model"], "sha256": "a" * 64}}, SCHEMA)
        with self.assertRaises(jsonschema.ValidationError):
            jsonschema.validate({**doc, "tasks": []}, SCHEMA)


if __name__ == "__main__":
    unittest.main()
