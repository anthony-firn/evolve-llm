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
from pathlib import Path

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
        summary.append([d["model"]["name"], d["model"]["quantization"], d["wording"], f"{sum(t['ok'] for t in ts)}/{len(ts)}", by_kind,
                        f"{statistics.median(t['seconds'] for t in ts):.0f} s", f"{sum(t['tokens']['input'] for t in ts):,} / {sum(t['tokens']['output'] for t in ts):,}",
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
