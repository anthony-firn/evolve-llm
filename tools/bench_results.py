#!/usr/bin/env python3
"""The agent benchmark's results (results/DATE/*.json, results/schema.json) as Markdown tables.

    python3 tools/bench_results.py                              # print the tables
    python3 tools/bench_results.py --update docs/benchmark.md   # rewrite the page's results block

Dry runs (tools/bench_run.py --dry-run) and partial runs (--tasks) are never shown. With no results files the block says
the runs are pending; nothing is filled in.
"""
import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_stats  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
BEGIN = "<!-- results:begin (written by tools/bench_results.py --update; do not edit by hand) -->"
END = "<!-- results:end -->"


def missing(value, schema, where=""):
    """Required fields (from results/schema.json) that `value` lacks."""
    out = []
    if isinstance(value, dict) and "properties" in schema:
        out += [f"{where}{k} missing" for k in schema.get("required", []) if k not in value]
        out += [p for k, sub in schema["properties"].items() if k in value for p in missing(value[k], sub, f"{where}{k}.")]
    elif isinstance(value, list) and "items" in schema:
        out += [p for i, v in enumerate(value) for p in missing(v, schema["items"], f"{where}{i}.")]
    return out


def load(paths=None, hidden=False):
    """Results files, in date order. Dry runs and partial runs only with hidden=True."""
    schema = json.loads((RESULTS / "schema.json").read_text())
    docs = []
    for p in sorted(paths if paths is not None else RESULTS.glob("*/*.json")):
        d = json.loads(Path(p).read_text())
        problems = missing(d, schema) + ([] if d.get("schema") == schema["properties"]["schema"]["const"] else ["not a results file"])
        if problems:
            raise SystemExit(f"{p}: {'; '.join(problems)}")
        if hidden or not (d.get("dry_run") or d.get("partial")):
            docs.append(d)
    return sorted(docs, key=lambda d: (d["date"], d["model"]["id"], d["wording"]))


def cell(text):
    return str(text).replace("|", "\\|").replace("\n", " ")


def table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(cell(c) for c in r) + " |" for r in rows])


def pct(x):
    return f"{100 * x:.0f}%"


def pass_cell(ts):
    ok = [int(t["ok"]) for t in ts]
    m, lo, hi = bench_stats.rate_interval(ok)
    return f"{sum(ok)}/{len(ok)} ({pct(m)}; 95% interval {pct(lo)} to {pct(hi)}; {len(ok)} tasks)"


def time_cell(ts):
    m, lo, hi = bench_stats.median_interval([t["seconds"] for t in ts])
    return f"{m:.0f} s (95% interval {lo:.0f} to {hi:.0f} s; {len(ts)} tasks; single run)"


def pooled(docs):
    """Per model, both wordings together. The item is the task (its pass rate over the wordings run), so a task's two wordings
    are resampled together, not as independent items."""
    latest = {(d["model"]["id"], d["wording"]): d for d in docs}
    rows = []
    for mid in dict.fromkeys(k[0] for k in latest):
        ds = [d for (m, _), d in latest.items() if m == mid]
        by_task = {}
        for d in ds:
            for t in d["tasks"]:
                by_task.setdefault(t["task"], []).append(int(t["ok"]))
        scores = [sum(v) / len(v) for v in by_task.values()]
        m, lo, hi = bench_stats.rate_interval(scores)
        runs = [x for v in by_task.values() for x in v]
        rows.append([ds[0]["model"]["name"], f"{sum(runs)} of {len(runs)} ({pct(m)}; 95% interval {pct(lo)} to {pct(hi)}; "
                     f"{len(by_task)} tasks, {len(ds)} wordings each)"])
    return rows


def comparisons(docs):
    """Paired comparisons over the tasks both runs have: each model against the best-scoring model, and wording 1 against wording 2."""
    latest = {(d["model"]["id"], d["wording"]): d for d in docs}

    def passes(d, names):
        by = {t["task"]: int(t["ok"]) for t in d["tasks"]}
        return [by[n] for n in names]

    def common(*ds):
        sets = [{t["task"] for t in d["tasks"]} for d in ds]
        return sorted(set.intersection(*sets))

    def row(label, a, b):
        names = common(a, b)
        m, lo, hi = bench_stats.paired_difference(passes(a, names), passes(b, names))
        return [label, f"{100 * m:+.0f} points (95% interval {100 * lo:+.0f} to {100 * hi:+.0f}; {len(names)} paired tasks)"]

    rows = []
    for w in sorted({k[1] for k in latest}):
        ds = [d for (mid, wd), d in latest.items() if wd == w]
        ref = max(ds, key=lambda d: (sum(t["ok"] for t in d["tasks"]) / len(d["tasks"]), d["model"]["id"]))
        rows += [row(f"{d['model']['name']} minus {ref['model']['name']}, wording {w}", d, ref) for d in ds if d is not ref]
    for mid in dict.fromkeys(k[0] for k in latest):
        if (mid, 1) in latest and (mid, 2) in latest:
            rows.append(row(f"{latest[(mid, 1)]['model']['name']}, wording 1 minus wording 2", latest[(mid, 1)], latest[(mid, 2)]))
    return rows


def render(docs):
    if not docs:
        return ("**Runs pending.** No run has been recorded in this format yet: the table fills in from "
                "`results/` after `python3 tools/bench_run.py`. Earlier development rounds are described "
                "[below](#what-earlier-rounds-found), from the commit history.")
    kinds = list(dict.fromkeys(t["kind"] for d in docs for t in d["tasks"]))
    summary = []
    for d in docs:
        ts = d["tasks"]
        by_kind = ", ".join(f"{k} {sum(t['ok'] for t in ts if t['kind'] == k)}/{n}" for k in kinds if (n := sum(t["kind"] == k for t in ts)))
        summary.append([d["model"]["name"], d["model"]["quantization"], d["wording"], pass_cell(ts), by_kind,
                        time_cell(ts), f"{sum(t['tokens']['input'] for t in ts):,} / {sum(t['tokens']['output'] for t in ts):,}",
                        f"{sum(t['approvals']['requested'] for t in ts)} / {sum(t['approvals']['declined'] for t in ts)}",
                        sum(t["interventions"] for t in ts), f"{d['date']}, {(d['build']['commit'] or '?')[:7]}"])
    out = [table(["Model", "Quantization", "Wording", "Passed", "By kind", "Median time per task", "Tokens in / out",
                  "Approvals asked / declined", "Interventions", "Date, build"], summary)]
    # Per task: the latest run of each model and wording.
    latest = list({(d["model"]["id"], d["wording"]): d for d in docs}.values())
    names = list(dict.fromkeys(t["task"] for d in latest for t in d["tasks"]))
    rows = []
    for name in names:
        row = [name]
        for d in latest:
            t = next((t for t in d["tasks"] if t["task"] == name), None)
            row.append(f"{'pass' if t['ok'] else 'FAIL'}, {t['seconds']:.0f} s, {t['tool_calls']} call{'' if t['tool_calls'] == 1 else 's'}" if t else "")
        rows.append(row)
    all_pass = [d for d in docs if all(t["ok"] for t in d["tasks"])]
    notes = ["How to read the intervals: each is a 95% bootstrap interval over the tasks (10,000 resamples, seed "
             f"{bench_stats.SEED}). It shows how much the score could move if a different set of similar tasks had been "
             "drawn. It does not include run-to-run noise: each task ran once per wording at temperature 0, so there are no repeats "
             "and times are from a single run. Wording 2 is a different phrasing, not a repeat."]
    if all_pass:
        n = min(len(d["tasks"]) for d in all_pass)
        notes.append(f"When every task passes the interval collapses to a point, which does not mean the model never fails: "
                     f"with {n} tasks, a true pass rate as low as {pct(bench_stats.zero_failure_bound(n))} would still give {n} out of {n} "
                     f"one time in twenty.")
    out.append("\n\n".join(notes))
    out.append("Both wordings together (a task's wordings are resampled as one item):\n\n" + table(["Model", "Passed"], pooled(docs)))
    out.append("Paired comparisons (the same tasks for both runs; difference in pass rate, in percentage points):\n\n"
               + table(["Comparison", "Difference"], comparisons(docs)))
    out.append(table(["Task"] + [f"{d['model']['name']}, wording {d['wording']}" for d in latest], rows))
    fails = [f"- {d['model']['name']}, wording {d['wording']}, {t['task']}: {t['detail']}" for d in latest for t in d["tasks"] if not t["ok"]]
    if fails:
        out.append("What the checks found in failed tasks:\n\n" + "\n".join(fails))
    return "\n\n".join(out)


def update(path, docs):
    text = Path(path).read_text()
    if BEGIN not in text or END not in text:
        raise SystemExit(f"{path} has no results block ({BEGIN} … {END})")
    head, rest = text.split(BEGIN, 1)
    new = head + BEGIN + "\n" + render(docs) + "\n" + END + rest.split(END, 1)[1]
    if new != text:
        Path(path).write_text(new)
    return new != text


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="*", type=Path, help="default: results/*/*.json")
    ap.add_argument("--update", type=Path, help="rewrite this page's results block")
    a = ap.parse_args()
    docs = load(a.files or None)
    if a.update:
        print(f"{a.update}: {'updated' if update(a.update, docs) else 'already up to date'} ({len(docs)} results files)")
    else:
        print(render(docs))


if __name__ == "__main__":
    main()
