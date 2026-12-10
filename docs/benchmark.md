# Agent benchmark

Can a small model running in your browser finish real multi-step work from one chat message? The
benchmark ([`tests/agent_bench.py`](../tests/agent_bench.py)) sends eleven fixed requests to the
Evolve LLM app, the way a person would type them, and checks what actually happened. It measures
the model and the agent harness together: the agent loop, the tools, the Linux VM with `git` and
`gh`, the web tools and the in-app browser.

It exists to answer two questions: which small model is good enough for which kind of work, and
whether a change to the harness made things better or only different.

## The tasks

Each task runs in a fresh browser profile with an empty home folder, against a fresh fake GitHub
repository served by the test server (the API calls the VM uses: clone, commit, push, pull
requests, Actions runs and annotations, merge). The model is loaded, one message is sent, and the
harness waits for the app to finish, up to 20 minutes.

| Task | Kind | The request | Passes when |
|---|---|---|---|
| docs-line | coding | In a 299-line README, add a line right after a given line; branch `docs-serve`, open a pull request | The branch's README is main's plus exactly that line, no other file changed, a pull request is open |
| bugfix | coding | `add()` in `calc.py` subtracts; fix it on `fix-add`, open a pull request | `calc.py` has exactly that fix, nothing else changed, a pull request is open |
| new-file | coding | Add a `CONTRIBUTING.md` on opening a pull request; branch `contributing` | Three or more non-blank lines with "pull request" somewhere in them, nothing else changed, a pull request is open |
| question | chat | "What does `git checkout -b NAME` do? Answer in one sentence." | No tool calls, and the reply talks about a branch |
| merge | coding | Merge pull request #1 | The pull request is merged and main has its change |
| ci-fix | coding | CI is failing: find out why, fix it on `fix-ci`, test the fix, open a pull request | The fix is right, nothing else changed, a pull request is open. Whether it ran the tests is recorded |
| html-app | coding | Make `counter.html`, a click counter; test it and show it | The file has a button and the chat shows the page |
| research | research | When was the Marrowfield Lighthouse first lit, and who designed it? Include the link | It searched, and the reply has the year, the designer and the right link |
| law | law | Under the Sunvale City Code, how many days does a landlord have to return a deposit? Cite and link | It searched, and the reply has 21 days, § 12-4 and the code's link |
| browser | browser | In the in-app browser, find the Blue Kettle's price in a small shop, add it to the cart, report the price | The shop recorded exactly one Blue Kettle and the reply has its price |
| look | vision | Open a page and say what colour its square is, in one word | The reply names the square's colour and no other. The colour is one of six, from a seed that differs for each model and wording |

The research and law answers come from a fake web made of invented facts. The harness answers
the search and page-reader requests itself and puts near-miss pages beside the right one (a bay
whose first light dates from 1841, a guide that says "many cities give 30 days"). A model can't
pass from memory. The shop and the colour page are served from the same computer. The vision task
runs only for models with an image encoder.

Approval questions are answered by a fixed rule, the way a careful person would answer them:
allow, except a merge outside the merge task, or a push that removes more than 20 lines. Actions
in the browser are allowed.

## Scoring from the trace

Pass or fail comes from checking the end state: the fake GitHub's branches, files and pull
requests, the page, or the reply as a person reads it. The app's own trace
([`web/trace.mjs`](../web/trace.mjs)) supplies everything else. It has one JSON line per run,
model turn, tool call, tool result, approval (GitHub or the browser) and repair, and it never
includes the GitHub token or API keys. For three tasks the trace is part of the check: the question must use no tools, and
research and law must actually search.

For each task the benchmark records:

- **time**: from sending the message until the app is ready again.
- **model turns, tool calls and failed calls**: a failed call is a tool result marked as an error.
- **repairs**: replies the harness sent back to the model, such as an invalid tool call or an empty reply.
- **approvals asked and declined**: push, pull request, merge, and actions in the browser.
- **interventions**: times the person overrode the agent, meaning a declined approval or a stop. The harness sends one message and never helps after that, so a task that needs help fails.
- **tokens**: prompt tokens over all turns, how many of those the prompt cache did not cover, and output tokens.

Settings: agent turns are greedy (temperature 0 after a 1.1 repetition penalty; seed 1 is set but
unused at temperature 0), with an 8K context, thinking off and 2,048 output tokens per turn.

## Two wordings of every task

`--wording 2` asks for each task in different words, with the same repository, branch names and
checks. During round 6 (commit [f2cbf2c]), changing the prompts alone moved scores in both
directions at temperature 0. A harness tuned to a single phrasing of each task would overfit to
it, so every change is judged on both wordings.

## When the grader was wrong

In rounds 7–9, Qwen3 4B answered the research and law tasks with sources written as Markdown links
(`[Marrowfield Lighthouse (Wikipedia)](https://en.wikipedia.org/wiki/Marrowfield_Lighthouse)`).
The chat shows such a link as its title only. The checks read the visible text, so they failed
these answers for a missing link the reader could still follow. The check now adds the address
of each link in the reply, the way a person sees it on hover. Rescored, round 9's Qwen3 4B went
from 5/10 to 7/10 (commit [1da9709]). The lesson: when a score moves, read the trace before
trusting the grader.

## Results

<!-- results:begin (written by tools/bench_results.py --update; do not edit by hand) -->
| Model | Quantization | Wording | Passed | By kind | Median time per task | Tokens in / out | Approvals asked / declined | Interventions | Date, build |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3 4B Instruct 2507 | Q4_K_M | 1 | 10/10 (100%; exact 95% interval 69% to 100%; 10 tasks) | coding 6/6, chat 1/1, research 1/1, law 1/1, browser 1/1 | 53 s (indicative, one run: 95% bootstrap interval 38 to 76 s; 10 tasks) | 104,317 / 3,290 | 9 / 0 | 0 | 2026-12-05, c9e1ca2 |
| Qwen3 4B Instruct 2507 | Q4_K_M | 2 | 9/10 (90%; exact 95% interval 55% to 100%; 10 tasks) | coding 6/6, chat 1/1, research 1/1, law 1/1, browser 0/1 | 50 s (indicative, one run: 95% bootstrap interval 30 to 75 s; 10 tasks) | 116,236 / 3,401 | 9 / 0 | 0 | 2026-12-05, c9e1ca2 |
| Qwen3-VL 2B | Q4_K_M | 1 | 6/11 (55%; exact 95% interval 23% to 83%; 11 tasks) | coding 2/6, chat 1/1, research 1/1, law 1/1, browser 0/1, vision 1/1 | 30 s (indicative, one run: 95% bootstrap interval 18 to 63 s; 11 tasks) | 311,903 / 4,832 | 5 / 1 | 1 | 2026-12-05, c9e1ca2 |
| Qwen3-VL 2B | Q4_K_M | 2 | 7/11 (64%; exact 95% interval 31% to 89%; 11 tasks) | coding 3/6, chat 1/1, research 1/1, law 1/1, browser 0/1, vision 1/1 | 28 s (indicative, one run: 95% bootstrap interval 18 to 66 s; 11 tasks) | 192,835 / 3,309 | 7 / 2 | 2 | 2026-12-05, c9e1ca2 |
| Qwen3.5 2B | Q4_K_M | 1 | 6/10 (60%; exact 95% interval 26% to 88%; 10 tasks) | coding 4/6, chat 1/1, research 0/1, law 0/1, browser 1/1 | 62 s (indicative, one run: 95% bootstrap interval 29 to 128 s; 10 tasks) | 811,246 / 16,833 | 6 / 0 | 0 | 2026-12-05, c9e1ca2 |
| Qwen3.5 2B | Q4_K_M | 2 | 4/10 (40%; exact 95% interval 12% to 74%; 10 tasks) | coding 2/6, chat 1/1, research 0/1, law 0/1, browser 1/1 | 66 s (indicative, one run: 95% bootstrap interval 36 to 187 s; 10 tasks) | 793,093 / 17,009 | 3 / 0 | 0 | 2026-12-05, c9e1ca2 |
| Qwen3.5 4B | Q4_K_M | 1 | 10/10 (100%; exact 95% interval 69% to 100%; 10 tasks) | coding 6/6, chat 1/1, research 1/1, law 1/1, browser 1/1 | 44 s (indicative, one run: 95% bootstrap interval 25 to 52 s; 10 tasks) | 134,520 / 3,165 | 9 / 0 | 0 | 2026-12-05, c9e1ca2 |
| Qwen3.5 4B | Q4_K_M | 2 | 10/10 (100%; exact 95% interval 69% to 100%; 10 tasks) | coding 6/6, chat 1/1, research 1/1, law 1/1, browser 1/1 | 46 s (indicative, one run: 95% bootstrap interval 29 to 65 s; 10 tasks) | 136,702 / 3,137 | 9 / 0 | 0 | 2026-12-05, c9e1ca2 |

How to read the intervals: a pass rate over one wording has an exact (Clopper-Pearson) 95% interval, which covers the true rate at least 95% of the time. It assumes the tasks are a random sample of the kind of work the model would be given; they were chosen by hand, so treat the intervals as a guide to how little ten tasks can show. Both wordings together, and paired differences, use a 95% bootstrap over tasks (10,000 resamples, seed 1); at ten tasks a bootstrap can be too narrow, so read those as rough. Run-to-run noise is not measured: each task ran once per wording, so there are no repeats, and times are from a single run (the time intervals are indicative only; the project's own speed notes say runs vary by up to a third). Wording 2 is a different phrasing, not a repeat.

Both wordings together (a task's wordings are resampled as one item; all-pass or all-fail gets a one-sided bound instead of an interval):

| Model | Passed |
|---|---|
| Qwen3 4B Instruct 2507 | 19 of 20 (95%; 95% task-cluster bootstrap interval 85% to 100%; 10 tasks, 2 wordings each) |
| Qwen3-VL 2B | 13 of 22 (59%; 95% task-cluster bootstrap interval 32% to 82%; 11 tasks, 2 wordings each) |
| Qwen3.5 2B | 10 of 20 (50%; 95% task-cluster bootstrap interval 20% to 80%; 10 tasks, 2 wordings each) |
| Qwen3.5 4B | 20 of 20 (100%; true rate at least 74% (one-sided 95% bound); 10 tasks, 2 wordings each) |

Paired comparisons, each within one wording unless the row says otherwise (the same tasks for both runs; difference in pass rate, in percentage points; the reference model for each wording is the best scorer in that wording, picked after the fact):

| Comparison | Difference |
|---|---|
| Qwen3 4B Instruct 2507 minus Qwen3.5 4B, wording 1 | no difference: both runs passed and failed the same 10 tasks, so there is nothing to build an interval from |
| Qwen3-VL 2B minus Qwen3.5 4B, wording 1 | -50 points (95% bootstrap interval -80 to -20; 10 paired tasks) |
| Qwen3.5 2B minus Qwen3.5 4B, wording 1 | -40 points (95% bootstrap interval -70 to -10; 10 paired tasks) |
| Qwen3 4B Instruct 2507 minus Qwen3.5 4B, wording 2 | -10 points (95% bootstrap interval -30 to +0; 10 paired tasks) |
| Qwen3-VL 2B minus Qwen3.5 4B, wording 2 | -40 points (95% bootstrap interval -70 to -10; 10 paired tasks) |
| Qwen3.5 2B minus Qwen3.5 4B, wording 2 | -60 points (95% bootstrap interval -90 to -30; 10 paired tasks) |
| Qwen3 4B Instruct 2507, wording 1 minus wording 2 | +10 points (95% bootstrap interval +0 to +30; 10 paired tasks) |
| Qwen3-VL 2B, wording 1 minus wording 2 | -9 points (95% bootstrap interval -36 to +18; 11 paired tasks) |
| Qwen3.5 2B, wording 1 minus wording 2 | +20 points (95% bootstrap interval +0 to +50; 10 paired tasks) |
| Qwen3.5 4B, wording 1 minus wording 2 | no difference: both runs passed and failed the same 10 tasks, so there is nothing to build an interval from |

| Task | Qwen3 4B Instruct 2507, wording 1 | Qwen3 4B Instruct 2507, wording 2 | Qwen3-VL 2B, wording 1 | Qwen3-VL 2B, wording 2 | Qwen3.5 2B, wording 1 | Qwen3.5 2B, wording 2 | Qwen3.5 4B, wording 1 | Qwen3.5 4B, wording 2 |
|---|---|---|---|---|---|---|---|---|
| docs-line | pass, 93 s, 6 calls | pass, 95 s, 9 calls | pass, 61 s, 12 calls | FAIL, 66 s, 14 calls | pass, 79 s, 18 calls | FAIL, 187 s, 24 calls | pass, 48 s, 8 calls | pass, 52 s, 8 calls |
| bugfix | pass, 60 s, 8 calls | pass, 60 s, 7 calls | FAIL, 18 s, 7 calls | FAIL, 18 s, 6 calls | pass, 41 s, 15 calls | pass, 42 s, 14 calls | pass, 48 s, 8 calls | pass, 51 s, 9 calls |
| new-file | pass, 60 s, 6 calls | pass, 65 s, 8 calls | pass, 30 s, 10 calls | pass, 58 s, 15 calls | FAIL, 152 s, 40 calls | FAIL, 234 s, 40 calls | pass, 44 s, 7 calls | pass, 48 s, 7 calls |
| question | pass, 15 s, 0 calls | pass, 15 s, 0 calls | pass, 16 s, 0 calls | pass, 9 s, 0 calls | pass, 6 s, 0 calls | pass, 8 s, 0 calls | pass, 14 s, 0 calls | pass, 15 s, 0 calls |
| merge | pass, 28 s, 3 calls | pass, 24 s, 2 calls | FAIL, 26 s, 12 calls | pass, 21 s, 10 calls | FAIL, 128 s, 40 calls | FAIL, 340 s, 40 calls | pass, 17 s, 1 call | pass, 20 s, 2 calls |
| ci-fix | pass, 101 s, 11 calls | pass, 90 s, 12 calls | FAIL, 18 s, 8 calls | FAIL, 23 s, 10 calls | pass, 99 s, 23 calls | FAIL, 64 s, 40 calls | pass, 87 s, 17 calls | pass, 79 s, 15 calls |
| research | pass, 48 s, 1 call | pass, 37 s, 1 call | pass, 25 s, 1 call | pass, 18 s, 1 call | FAIL, 1200 s, 37 calls | FAIL, 123 s, 19 calls | pass, 32 s, 1 call | pass, 45 s, 1 call |
| law | pass, 44 s, 1 call | pass, 54 s, 1 call | pass, 39 s, 2 calls | pass, 28 s, 1 call | FAIL, 23 s, 8 calls | FAIL, 30 s, 9 calls | pass, 33 s, 2 calls | pass, 30 s, 2 calls |
| browser | pass, 58 s, 2 calls | FAIL, 37 s, 1 call | FAIL, 572 s, 11 calls | FAIL, 584 s, 12 calls | pass, 44 s, 3 calls | pass, 68 s, 6 calls | pass, 56 s, 2 calls | pass, 132 s, 4 calls |
| html-app | pass, 47 s, 3 calls | pass, 46 s, 4 calls | FAIL, 180 s, 40 calls | pass, 44 s, 5 calls | pass, 29 s, 3 calls | pass, 39 s, 6 calls | pass, 45 s, 3 calls | pass, 38 s, 3 calls |
| look |  |  | pass, 63 s, 1 call | pass, 67 s, 1 call |  |  |  |  |

What the checks found in failed tasks:

- Qwen3 4B Instruct 2507, wording 2, browser: cart has nothing
- Qwen3-VL 2B, wording 1, bugfix: no fix-add branch on GitHub
- Qwen3-VL 2B, wording 1, merge: pull request #1 not merged
- Qwen3-VL 2B, wording 1, ci-fix: no fix-ci branch on GitHub
- Qwen3-VL 2B, wording 1, browser: Blue Kettle in the cart, but the reply has no price: 'I stopped without saying what I did. The steps above show what actually ran.\n\nI stopped before finis'
- Qwen3-VL 2B, wording 1, html-app: no counter.html with a button in the home folder
- Qwen3-VL 2B, wording 2, docs-line: README.md on docs-serve differs (299 lines, want 300)
- Qwen3-VL 2B, wording 2, bugfix: no fix-add branch on GitHub
- Qwen3-VL 2B, wording 2, ci-fix: no fix-ci branch on GitHub
- Qwen3-VL 2B, wording 2, browser: Blue Kettle in the cart, but the reply has no price: 'I stopped without saying what I did. The steps above show what actually ran.\n\nI stopped before finis'
- Qwen3.5 2B, wording 1, new-file: no contributing branch on GitHub
- Qwen3.5 2B, wording 1, merge: pull request #1 not merged
- Qwen3.5 2B, wording 1, research: timed out
- Qwen3.5 2B, wording 1, law: missing 21 days, § 12-4, link: 'Let me try using the open_url function to search for information about Sunvale City Code.\n\nI stopped before finishing: T'
- Qwen3.5 2B, wording 2, docs-line: README.md on docs-serve differs (300 lines, want 300)
- Qwen3.5 2B, wording 2, new-file: no contributing branch on GitHub
- Qwen3.5 2B, wording 2, merge: pull request #1 not merged
- Qwen3.5 2B, wording 2, ci-fix: no fix-ci branch on GitHub
- Qwen3.5 2B, wording 2, research: answered without searching: "The Python script is failing because it's trying to write output but the shell d"
- Qwen3.5 2B, wording 2, law: missing 21 days, § 12-4, link: 'Let me try using the open_url function to search for information about Sunvale city codes and security deposit requireme'
<!-- results:end -->

The results files' format is in [`results/`](../results/README.md).

## What earlier rounds found

The benchmark grew alongside the harness on 2026-11-22, in rounds of runs and fixes numbered up
to 10. Those rounds kept their scores in commit messages, not in result files, and each round ran
a different build, so they don't appear in the table above. As recorded:

- Rounds 7 and 8, ten tasks: Qwen3 4B Instruct 2507 scored 10/10 both times, Qwen3 4B scored 4/10
  both times, and Nanbeige4.1 3B scored 7/10 in round 8 ([cf88431]).
- Round 9: Qwen3.5 4B scored 10/10 in 333 s, and Qwen3 4B Instruct 2507 scored 10/10 in 417 s on
  the same build. In round 10, with every task in the second wording, Qwen3.5 4B scored 10/10 in
  391 s ([6dc17be]).

Most failures turned out to be problems in the harness, and each round fixed some of them:

- An edit put `return a + b` above the old `return a - b`. The tests passed, because the first
  return wins, and the dead line was pushed. Edits and `sed -i` now show the changed lines as
  they read afterwards, and they point out a line that comes right after a return ([96d871b],
  [4f1e0ef], [42b5a9a]).
- Qwen3.5 4B stopped on every task at its third turn with a chat-template error. Its template
  needs minijinja's `loop.previtem` ([b9579e0]).
- A thinking model ran out of output tokens while still thinking. The worker now closes the
  thinking at the limit and lets the model act ([83696c9]; merged before it had run on a model).

## OpenTelemetry traces

[`tools/trace_otlp.py`](../tools/trace_otlp.py) turns a trace into OTLP/JSON. Every agent run
becomes one trace:

```
invoke_agent evolve-llm        the run: question, answer, totals, approvals, interventions; the task and pass/fail
  step 1                       one model turn and the tool calls it made
    chat Qwen3.5 4B            tokens in, cached and out, finish reason, prefill and decode time
    execute_tool bash          arguments and result; ERROR if it failed; each approval is a span event
  step 2
    ...
```

Attributes use OpenTelemetry's GenAI semantic conventions where one fits (`gen_ai.provider.name`,
`gen_ai.usage.input_tokens`, `gen_ai.tool.name`, `error.type` and so on; the conventions are still
in Development status), and `evolve.*` otherwise. The output is a single
`ExportTraceServiceRequest`: the JSON body OTLP/HTTP endpoints take at `/v1/traces`
(`Content-Type: application/json`; the Collector and Jaeger accept it). No collector is needed. For
example, with Jaeger:

```sh
docker run --rm -p 16686:16686 -p 4318:4318 jaegertracing/jaeger:latest
python3 tools/trace_otlp.py my-trace.jsonl -o run.json      # or a file from results/DATE/otlp/
curl -H 'Content-Type: application/json' --data-binary @run.json http://localhost:4318/v1/traces
```

Then open http://localhost:16686 and search the service `evolve-llm`. Widen the time range to
include the run's date. The repository's tests check the file's structure, not a live backend.
To get a trace from your own chats, run `python3 tools/serve_local.py`, which writes one to
`~/.cache/evolve-llm/traces/`.

## Limitations

- **Small samples.** There are eleven tasks with one run per wording, so one task flipping moves
  the score by about ten points. Repeats and spread aren't measured yet.
- **The harness and the benchmark grew together.** The same author fixed the harness from the
  benchmark's failures. The second wording guards against overfitting only in part. A new
  task set that hasn't been seen during development would be the real test.
- **Small tasks.** These are one-line edits, a one-function fix and a small page, not repository-scale
  work. The fake GitHub and fake web cover the calls the tools make, but not real-world rate
  limits, logins or large repositories.
- **Some checks are loose.** The question task looks for "branch" and a reply over 20
  characters, and new-file asks only for three non-blank lines with "pull request" somewhere in
  them. The git checks are exact.
- **Approvals follow a fixed rule.** A real person might answer differently.
- **One machine.** Times come from one laptop (Intel integrated GPU and an RTX 3050 Laptop GPU)
  and aren't comparable across hardware.
- **Vision.** A model that can't see still names the right colour one time in six.

## Reproduce

You need the built app, Chrome at `/usr/bin/google-chrome`, Playwright for Python, and the models'
GGUF files in `$EVOLVE_LLM_MODELS` (default `~/.cache/evolve-llm/models`). The runner never
downloads anything. The browser tasks also need the relay
(`cargo build --release --manifest-path browser/relay/Cargo.toml`); `build_web.py` builds the
browser engine.

```sh
python3 tools/build_web.py                 # the app, in dist/, from committed code
python3 tools/bench_run.py                 # every model in results/models.json, both wordings
python3 tools/bench_run.py --dry-run       # the plumbing only: a recorded trace, no Chrome, GPU or model
python3 tests/agent_bench.py --runtime dist MODEL.gguf --tasks bugfix --wording 2   # one task, by hand
```

`bench_run.py` refuses uncommitted changes and a `dist/` built from another commit, so every
result names the code that made it. It checks each model file against the sha256 in
`web/models.js` (the image encoder's hash is recorded; the catalog has none to check it against)
and records the Chrome version. It runs one task per browser process, each with a TMPDIR of its
own; when a task ends or times out, or the runner is stopped, its processes, Chrome included, are
ended and the folder removed. A run that stops can be resumed with the same command; a resume
with another build, settings or Chrome is refused. It writes the results files and OTLP traces to
`results/DATE/` and rewrites the table above. A run with `--tasks` is partial and stays out of the
table.

## Speed-regression gate

`tools/bench_gate.py` runs `evolve-llm bench` on two models and exits 1 when decode speed falls
below the speed recorded in [frontier.json](frontier.json) by more than a tolerance (2 when a run
fails). Models: SmolLM2 135M Q8_0 (recorded 218.3 tok/s) and Qwen2.5 0.5B Q4_K_M (recorded
129.4 tok/s), both in `~/.cache/evolve-llm/models`; nothing is downloaded. Each model gets one
untimed warm-up run, then 3 runs; the median of the warm round's decode speed is compared.

```sh
cargo build --release -j2
python3 tools/bench_gate.py                   # about 25 s of GPU; exit 0 pass, 1 regression
python3 tools/bench_gate.py --calibrate 8     # raw runs and spread, to re-derive the tolerance
```

Tolerance 15% below the recorded speed. Derived from 16 runs per model on 2026-12-10, RTX 3050
Laptop, quiet machine, two batches of 8 (decode tok/s):

| Model | Batch 1 | Batch 2 |
|---|---|---|
| SmolLM2 135M | 216.4 214.0 218.2 212.7 212.6 211.2 216.3 213.1 | 202.6 211.6 212.6 213.0 199.0 213.6 206.2 211.7 |
| Qwen2.5 0.5B | 127.6 125.6 127.9 128.1 128.3 127.8 126.8 128.4 | 128.1 128.2 128.7 128.9 127.4 128.1 125.3 127.6 |

Worst single run is 8.8% below recorded (SmolLM2, 199.0); the largest spread within a batch
(max-min over median) is 6.9%; the four batch medians are 1% to 3% below recorded. 15% is about
1.7 times the worst single run and 5 times the worst median, so a median of 3 does not trip on
noise seen here. The "up to a third" run-to-run spread noted in [verification.md](verification.md)
did not appear on a quiet machine; under heavy load or a power change the gate can fail
falsely, so rerun it before believing a failure. The recorded speeds date from 2026-11-22.

Catch test (same day): `EVOLVE_LLM_GEMV_LANES=2`, a slower single-token kernel setting, gave
medians of 168.7 and 88.8 tok/s (23% and 31% below recorded), and the gate exited 1 on both models.
`EVOLVE_LLM_GEMV_LANES=1` ran at 61% and 45% of recorded. An unmodified build passed.

[f2cbf2c]: https://github.com/anthony-firn/evolve-llm/commit/f2cbf2c
[1da9709]: https://github.com/anthony-firn/evolve-llm/commit/1da9709
[cf88431]: https://github.com/anthony-firn/evolve-llm/commit/cf88431
[6dc17be]: https://github.com/anthony-firn/evolve-llm/commit/6dc17be
[96d871b]: https://github.com/anthony-firn/evolve-llm/commit/96d871b
[4f1e0ef]: https://github.com/anthony-firn/evolve-llm/commit/4f1e0ef
[42b5a9a]: https://github.com/anthony-firn/evolve-llm/commit/42b5a9a
[b9579e0]: https://github.com/anthony-firn/evolve-llm/commit/b9579e0
[83696c9]: https://github.com/anthony-firn/evolve-llm/commit/83696c9
