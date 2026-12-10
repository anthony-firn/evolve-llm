#!/usr/bin/env python3
"""Usage: ci_stats.py REPO OUTDIR [N]. Last N completed runs per (workflow, main|pr): wall clock per run and per job, as CSV, raw JSON and a median/p90 table. Needs gh logged in."""
import json, subprocess, sys, statistics as st, csv
from datetime import datetime
repo, out = sys.argv[1], sys.argv[2]; N = int(sys.argv[3]) if len(sys.argv) > 3 else 40
def gh(*a): return json.loads(subprocess.check_output(["gh", *a]))
def t(s): return datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ")
def pct(v, p):
    v = sorted(v); k = (len(v)-1)*p; f = int(k); c = min(f+1, len(v)-1); return v[f]+(v[c]-v[f])*(k-f)
runs = []
for pg in range(1, 8):
    runs += gh("api", f"repos/{repo}/actions/runs?per_page=100&status=completed&page={pg}")["workflow_runs"]
runs = [r for r in runs if r["conclusion"] in ("success","failure")]
groups = {}
for r in runs:
    side = "main" if (r["event"] == "push" and r["head_branch"] == "main") else ("pr" if r["event"] == "pull_request" else "branch-push")
    groups.setdefault((r["name"], side), []).append(r)
rows, raw = [], []
for (wf, side), rs in sorted(groups.items()):
    if side == "branch-push": continue
    rs = sorted(rs, key=lambda r: r["created_at"], reverse=True)[:N]
    for r in rs:
        jobs = gh("api", f"repos/{repo}/actions/runs/{r['id']}/jobs?per_page=100")["jobs"]
        raw.append({"run": r, "jobs": jobs})
        rows.append(dict(wf=wf, side=side, run=r["id"], created=r["created_at"], conclusion=r["conclusion"],
            wall_s=(t(r["updated_at"])-t(r["run_started_at"])).total_seconds(), job="__run__"))
        for j in jobs:
            if j.get("started_at") and j.get("completed_at"):
                rows.append(dict(wf=wf, side=side, run=r["id"], created=r["created_at"], conclusion=j["conclusion"],
                    wall_s=(t(j["completed_at"])-t(j["started_at"])).total_seconds(), job=j["name"]))
json.dump(raw, open(f"{out}/baseline_raw.json","w"))
w = csv.DictWriter(open(f"{out}/baseline.csv","w",newline=""), fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
agg = {}
for r in rows: agg.setdefault((r["wf"], r["side"], r["job"]), []).append(r["wall_s"])
print("workflow | side | job | n | median_min | p90_min")
for k, v in sorted(agg.items()): print(" | ".join(k), len(v), f"{st.median(v)/60:.1f}", f"{pct(v,.9)/60:.1f}", sep=" | ")
print("date range", min(r["created"] for r in rows), max(r["created"] for r in rows))
