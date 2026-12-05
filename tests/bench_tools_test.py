"""The benchmark's tools without a browser, GPU or model: the OpenTelemetry export of a recorded
trace (tests/fixtures/trace-qwen3-4b.jsonl: two real Qwen3 4B runs of 2026-11-22, one with a
failed call, empty-reply repairs and an error, one with two approvals), the results format and
tables, and the runner's dry run and resume.

    python3 tests/bench_tools_test.py
"""
import contextlib
import io
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import bench_results  # noqa: E402
import bench_run  # noqa: E402
import trace_otlp  # noqa: E402

FIXTURE = ROOT / "tests/fixtures/trace-qwen3-4b.jsonl"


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
            self.assertEqual(s["kind"], 1)
            self.assertIn(s["status"].get("code", 0), (0, 2))
            for a in s["attributes"]:
                (kind, v), = a["value"].items()
                self.assertIn(kind, ("stringValue", "intValue", "boolValue", "doubleValue", "arrayValue"))
                if kind == "intValue":
                    self.assertIsInstance(v, str)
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
            self.assertEqual([r["name"] for r in roots], ["task docs-line"])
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
        self.assertEqual(json.loads(chat["gen_ai.output.messages"])[0]["role"], "assistant")

    def test_run_with_failures_and_repairs(self):
        spans = next(v for v in self.by_trace.values() if v[0]["status"])
        self.assertEqual(spans[0]["status"], {"code": 2, "message": "The model kept replying with nothing after its tool results."})
        root = attrs(spans[0])
        self.assertEqual((root["evolve.turns"], root["evolve.tool_calls"], root["evolve.failed_calls"], root["evolve.repairs"]), (8, 4, 1, 3))
        failed = [s for s in spans if s["status"].get("code") == 2 and s["name"].startswith("execute_tool")]
        self.assertEqual(len(failed), 1)
        self.assertIn("edit: command not found", attrs(failed[0])["gen_ai.tool.call.result"])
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
        schema = json.loads((ROOT / "results/schema.json").read_text())
        self.assertEqual(bench_results.missing({"schema": "evolve-llm-bench/1", "tasks": [{"task": "x"}]}, schema)[:1], ["date missing"])
        self.assertIn("tasks.0.ok missing", bench_results.missing({"tasks": [{"task": "x"}]}, schema))


class Runner(unittest.TestCase):
    def test_reads_sources(self):
        names, kinds, needs = bench_run.bench_tasks()
        self.assertEqual(len(names), 11)
        self.assertEqual(set(kinds), set(names))
        self.assertTrue(needs["look"]["vision"])
        s = bench_run.agent_sampler()
        self.assertEqual((s["temperature"], s["seed"]), (0, 1))
        cfg = json.loads((ROOT / "results/models.json").read_text())
        for m in cfg["models"]:
            entry = bench_run.catalog(m["id"])
            self.assertTrue(entry and re.fullmatch(r"[0-9a-f]{64}", entry["sha256"]) and entry["file"].endswith(".gguf") and entry["quantization"], m["id"])
        self.assertEqual(bench_run.catalog("qwen3-vl-2b")["vision"], "mmproj-Qwen3VL-2B-Instruct-F16.gguf")
        self.assertIsNone(bench_run.catalog("qwen3.5-4b")["vision"])

    def test_real_mode_calls_agent_bench(self):
        # bench() with a stand-in for tests/agent_bench.py: every flag it passes is one agent_bench
        # declares, the raw files appear only on success, and a failed task leaves nothing behind.
        declared = set(re.findall(r'add_argument\("(--[a-z-]+)"', (ROOT / "tests/agent_bench.py").read_text()))
        cfg = {"gpu": "pooled", "ctx": 8192, "minutes_per_task": 1, "harness_seed": 1}
        model = bench_run.catalog("qwen3-vl-2b")
        saved = bench_run.BENCH
        try:
            with tempfile.TemporaryDirectory() as d:
                d = Path(d)
                stub = d / "stub.py"
                stub.write_text(f"""import json, sys
sys.path.insert(0, {str(ROOT / 'tools')!r})
from pathlib import Path
import bench_run
argv = sys.argv[1:]
assert sys.flags.dont_write_bytecode
get = lambda k: argv[argv.index(k) + 1]
Path({str(d / 'argv.json')!r}).write_text(json.dumps(argv))
if get("--tasks") == "merge":
    sys.exit(1)
bench_run.replay({{"file": Path(argv[2]).name}}, int(get("--wording")), get("--tasks"), Path(get("--out")), Path(get("--trace")), {{"ctx": int(get("--ctx")), "gpu": get("--gpu"), "harness_seed": int(get("--seed"))}})
""")
                bench_run.BENCH = stub
                raw_json, raw_trace = d / "t.json", d / "t.jsonl"
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertTrue(bench_run.bench(model, 2, "look", raw_json, raw_trace, cfg, d))
                argv = json.loads((d / "argv.json").read_text())
                self.assertEqual({a for a in argv if a.startswith("--")} - declared, set())
                self.assertEqual(argv[argv.index("--vision") + 1], str(bench_run.MODELS_DIR / model["vision"]))
                self.assertTrue(raw_json.exists() and raw_trace.exists())
                self.assertEqual(sorted(p.name for p in d.glob("*.tmp")), [])
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertFalse(bench_run.bench(model, 1, "merge", d / "m.json", d / "m.jsonl", cfg, d))
                self.assertFalse((d / "m.json").exists())
        finally:
            bench_run.BENCH = saved

    def test_dry_run_and_resume(self):
        page = (ROOT / "docs/benchmark.md").read_text()
        schema = json.loads((ROOT / "results/schema.json").read_text())
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "run"
            args = ["--dry-run", "--out", str(out), "--models", "qwen3.5-4b,qwen3-vl-2b", "--tasks", "docs-line,look", "--wordings", "1,2"]
            with contextlib.redirect_stdout(io.StringIO()):
                first = bench_run.main(args)
            # Qwen3.5 4B has no image encoder, so it skips look: 2 wordings x (1 + 2) tasks.
            self.assertEqual((first["ran"], first["skipped"], first["results"], first["incomplete"]), (6, 0, 4, 0))
            docs = sorted(out.glob("*.json"))
            self.assertEqual([p.name for p in docs], ["qwen3-vl-2b-w1.json", "qwen3-vl-2b-w2.json", "qwen3.5-4b-w1.json", "qwen3.5-4b-w2.json"])
            self.assertEqual(len(list((out / "otlp").glob("*.json"))), 6)
            for p in docs:
                doc = json.loads(p.read_text())
                self.assertEqual(bench_results.missing(doc, schema), [])
                self.assertTrue(doc["dry_run"])
                self.assertIsNone(doc["model"]["sha256"])
                self.assertEqual(doc["sampler"]["temperature"], 0)
                for t in doc["tasks"]:
                    self.assertFalse(t["ok"])
                    self.assertEqual((t["approvals"], t["interventions"], t["tokens"]["output"]), ({"requested": 2, "declined": 0}, 0, 277))
                    self.assertTrue((out / t["otlp"]).exists())
                try:
                    import jsonschema
                except ImportError:
                    continue
                jsonschema.validate(doc, schema)
            self.assertEqual(bench_results.load(docs), [], "dry runs never reach the tables")
            self.assertEqual(len(bench_results.load(docs, dry=True)), 4)
            # Resume: nothing runs again; a missing task runs alone.
            with contextlib.redirect_stdout(io.StringIO()):
                again = bench_run.main(args)
            self.assertEqual((again["ran"], again["skipped"]), (0, 6))
            (out / "raw/qwen3-vl-2b-w2-look.json").unlink()
            with contextlib.redirect_stdout(io.StringIO()):
                third = bench_run.main(args)
            self.assertEqual((third["ran"], third["skipped"], third["results"]), (1, 5, 4))
        self.assertEqual((ROOT / "docs/benchmark.md").read_text(), page, "a dry run leaves the page alone")


if __name__ == "__main__":
    unittest.main()
