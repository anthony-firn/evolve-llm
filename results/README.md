# Benchmark results

Results of the agent benchmark ([docs/benchmark.md](../docs/benchmark.md)), written by
`python3 tools/bench_run.py`. Nothing in this folder is entered by hand.

```
models.json                      what the runner runs: models (ids in web/models.js), wordings, settings
schema.json                      the format of a results file (JSON Schema)
DATE/MODEL-wN.json               one model, one wording, one run: per-task pass/fail and counts
DATE/otlp/MODEL-wN-TASK.json     each task's trace as OpenTelemetry (OTLP/JSON, tools/trace_otlp.py)
DATE/raw/                        what tests/agent_bench.py wrote for each task, and its trace;
                                 the runner resumes from here
```

A results file records:

- **what ran**: the model's file, quantization and sha256 (checked against `web/models.js`; the
  image encoder's is recorded), the commit (a real run refuses uncommitted changes and a `dist/`
  built from another commit), the engine build, Chrome's version, the machine, and the sampling
  (temperature and seed, read from the built app's agent turns).
- **for each task**: pass or fail and what the check found, time, model turns, tool calls,
  failed calls, repairs, approvals asked and declined, interventions, and input and output tokens.

Turn the files into the tables on the benchmark page with
`python3 tools/bench_results.py --update docs/benchmark.md`. The runner does this after each run.
Dry runs (`--dry-run`) write to a temporary folder and are marked `"dry_run": true`; runs of
some tasks only (`--tasks`) are marked `"partial": true`. Neither appears in the tables.
`raw/run.json` holds a run's conditions, and resuming under other conditions is refused.

No runs have been recorded yet.
