# CI

Two workflows run on every pull request and on every push to main: `Check` (Rust and
browser tests, web build) and `Browser SDK contract` (browser tests in Chromium and Firefox,
VM build). Both can also be started by hand (workflow_dispatch).

## What makes it fast

- One run per change. Before, a PR commit ran each workflow twice (push and pull_request).
  Now push runs only on main, and a new push to a PR cancels the older run of that PR.
- Rust build cache (Swatinem/rust-cache) for the root crate, sandbox, vm, vm/programs and browser.
- wasm-bindgen comes from the official release tarball, not `cargo install`.
  `tools/install_wasm_bindgen.sh` reads the version from Cargo.lock and checks the tarball
  against a pinned SHA-256. When Cargo.lock moves to a new wasm-bindgen, add its hash to that
  script (the release page lists it), or CI stops with a clear message.
- The RustPython build (3.5 minutes of `cargo install`) is cached in both workflows,
  with a stamp file checked by `tools/build_vm.py`.

Every check that ran before still runs. Third-party actions are pinned to full commit SHAs
(version in a comment), `permissions` is `contents: read`, there are no new secrets, and no
`pull_request_target`.

One change in coverage: a push to a branch with no open PR no longer runs CI. Open a PR, or
run the workflow by hand from the Actions tab.

## Timings (wall clock per run, minutes)

Before: last 40 completed runs per workflow, 2026-11-18 to 2026-12-10, from
`tools/ci_stats.py`. After: workflow_dispatch runs on the PR branch on 2026-12-10.
Each workflow has one job, so run time and critical job time are the same job (run time can include queueing; one cold batch queued up to 3.2 minutes).
Cold means the Rust and RustPython caches were absent (a unique cache_bust input).
Warm means a cache saved by an earlier run of the same branch was used.

| Workflow | Case | n | Median | p90 |
|---|---|---|---|---|
| Check | before, PR | 40 | 13.5 | 17.0 |
| Check | after, cold | 6 | 12.7 | 15.7 |
| Check | after, warm | 4 | 4.9 | 4.9 |
| Browser SDK contract | before, PR | 40 | 10.8 | 13.5 |
| Browser SDK contract | after, cold | 5 | 10.4 | 11.9 |
| Browser SDK contract | after, warm | 6 | 3.2 | 3.7 |

Notes:
- Cold runs are not faster for Check: the cold build is dominated by compiling, which a
  cache cannot help. Cold gains are only the wasm-bindgen install (about 1.3 minutes).
- Check warm was 7.2 (n=6, p90 8.6) before RustPython was cached in Check; 4.9 (n=4, runs of 3.8, 4.9, 4.9, 4.9) after. The seeding run took 11.5.
- Check and the SDK workflow are now both limited by compile time.
- Raw after data: `docs/ci-data/after_runs.json` (older runs in it include earlier commits of this branch). Before runs were measured over three weeks with changing commits; after runs are the same
  commit repeated. p90 on n=5 or 6 is close to the max.
- Real PRs will be warm only when main has saved a cache: caches made on a PR branch are not
  visible to other PRs. The first run on main after merging seeds it.
- `tools/ci_stats.py REPO OUTDIR 40` uses the last 40 runs at the time you run it, so its numbers drift. The before data as measured is in `docs/ci-data/`. The "before, main" row is left out: 15 of its 40 runs predate the VM build steps.
