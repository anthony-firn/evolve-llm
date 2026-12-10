#!/usr/bin/env python3
"""Usage: after.py REPO BRANCH OUTDIR. Dispatch runs on BRANCH: cache_bust set => cold, empty => warm
(the first empty-key run is cold: it populates the cache and is labelled cold-seed)."""
import json, subprocess, sys, statistics as st
from datetime import datetime
repo, br, out = sys.argv[1:4]
def gh(*a): return json.loads(subprocess.check_output(["gh", *a]))
t = lambda s: datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ")
runs = []
for pg in (1, 2, 3):
    runs += gh("api", f"repos/{repo}/actions/runs?branch={br}&event=workflow_dispatch&per_page=100&page={pg}")["workflow_runs"]
rows = []
for r in sorted(runs, key=lambda r: r["created_at"]):
    if r["conclusion"] != "success": print("skip", r["id"], r["name"], r["conclusion"]); continue
    jobs = gh("api", f"repos/{repo}/actions/runs/{r['id']}/jobs?per_page=100")["jobs"]
    steps = {s["name"]: (t(s["completed_at"])-t(s["started_at"])).total_seconds() for j in jobs for s in j["steps"] if s.get("started_at") and s.get("completed_at")}
    j = jobs[0]; cache = [s["conclusion"] for s in j["steps"] if "rust-cache" in s["name"]]
    rows.append(dict(wf=r["name"], run=r["id"], sha=r["head_sha"][:7], created=r["created_at"], title=r.get("display_title"),
        wall_s=(t(r["updated_at"])-t(r["run_started_at"])).total_seconds(), job_s=(t(j["completed_at"])-t(j["started_at"])).total_seconds(), steps=steps))
json.dump(rows, open(f"{out}/after_runs.json", "w"), indent=1)
print(len(rows), "runs")
