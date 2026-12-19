# The main chat, the terminal and Pi

## At a glance

### One chat that can also do things

The page is a chat and a list of conversations, nothing more: the app chooses and downloads the
model each request needs (your first message starts it), and everything else is in Settings.
Ask anything, or ask it to make or change something: an app or game (it plays in the
conversation), files, or work on your GitHub repositories. The model decides when to use tools, and
its work shows as one collapsed line of plain steps under the reply. Behind it is Pi's agent core
with the loaded model, working in the Evolve VM: a Rust kernel in WebAssembly with a POSIX-style
shell, utilities, and `git` and `gh` that work on GitHub through its API (clone, commit, push,
pull requests, CI results and merging). Pushing follows the autonomy you choose in Settings, and
merging always asks you. **Terminal** (Settings, for developers) opens the same files in a Linux terminal, where `pi <task>`
runs the same agent. Browsers without WebAssembly JSPI (Firefox, Safari) use the older browser
sandbox instead, without `git`. Web access is explicit; there is no host shell or server
inference. Commands, limits, permissions and self-hosting are below.

### Web browser

**Browser** (Settings, for developers; the chat opens it by itself when a request needs the web)
opens a web browser engine compiled to WebAssembly: Blitz with Stylo CSS and Taffy
layout, Boa JavaScript, and rustls TLS, all in a worker. It loads real sites, keeps cookies and
logins on this device, and you and Pi can use the same live page at once; Pi never types
passwords. Nothing is installed or hosted for it: the engine contains a Tor client (Arti's
`tor-proto`) and reaches sites through the Tor network over Snowflake, with TLS end to end inside
the engine. For speed you can run `evolve-relay` on your computer, or use a community relay
announced on Nostr. See [browser.md](browser.md).

### What it does

- **Chooses the model for each request.** The app keeps only models on the frontier of coding
  quality (Artificial Analysis's independent Coding Index) against time per answer on this
  device, and runs each request on the rung its difficulty needs: everyday requests on the
  fastest, harder ones higher up. A turn that fails, or "that did not work", moves the
  conversation up a rung, and a failed turn is tried again there (`web/model-manager.mjs`).
- **Downloads a model once.** Pieces come over several connections from Hugging Face and, when
  published chunk hashes can check every piece, from ModelScope too; they land in the browser's
  private storage and a stopped download resumes with what it has. Developers can also paste a
  Hugging Face path or open GGUF files already on the device; those are read in place.
- **Runs it on your GPU.** Weights upload in 16 MB slices, so loading never needs the whole
  file in memory.
- **Runs models that do not fit.** Give the model a GPU memory budget in Settings. What fits
  stays on the GPU; the rest is read from storage while the model runs. Mixture-of-experts
  models keep their attention weights on the GPU and read only the experts each token chooses,
  through an expert cache. The operating system's file cache keeps recently read weights in RAM.
- **Uses both GPUs.** On a computer with two (an integrated and a discrete GPU, with Highest
  performance chosen), a model that does not fit in the faster GPU's free memory runs as many
  layers there as fit and the rest on the other GPU, from a second worker in the same page, and
  each prompt passes through both at once. Free memory is measured when the model loads. With
  1.75 GB free on an RTX 3050 laptop GPU beside its Intel iGPU, Qwen3 4B read a 3,941-token
  prompt 1.8x as fast and wrote 1.35x as fast as on the iGPU alone.
- **Runs models larger than your device.** The largest open models (Kimi K3.1 Pro is 593 GB at
  its smallest) do not fit on most laptops' disks. These run straight from Hugging Face: each
  forward pass fetches the byte ranges it needs, many requests at once, and a capped cache in
  browser storage keeps what it can for the next token and the next visit. Weights that every
  token reads are kept first. Nothing is downloaded up front; it is slow, but it runs. A long
  prompt is read layer by layer, so each weight is read once per 1,024 prompt tokens rather than
  once per 128, and each reply step also checks a continuation drafted from earlier text, so text
  the model copies from the conversation (code, paths) comes several tokens per pass.
- **Works from your phone.** In Settings on a computer, "Use this computer from your phone" shows
  a QR code; scan it and the phone becomes the screen for that computer: chat and Pi on the phone,
  the model on the computer's GPU (the phone needs no GPU of its own). The link stays the same,
  so a bookmark reconnects, to the model still loaded. A phone can also run small models itself
  with WebGPU (Chrome on Android, Safari 26 on iOS), or open a pairing link to lend its GPU to a
  computer; it keeps its screen on while it works, and asks for less memory than a computer.
- **Runs one model across your devices.** Pair your other computers in Settings ("Pair another
  device", then open the link on each): the device you chat on keeps the embedding, the first
  layers and the output; each paired device runs a later run of layers, sized to its GPU memory,
  and reads only its share of the model from Hugging Face. The model's working state goes device
  to device over an encrypted WebRTC connection, found through public Nostr relays with a code
  only your devices know. Replies are the same as on one device.
- **Checks every download.** A downloaded model file must match the SHA-256 published for it (in
  the catalog, or in Hugging Face's file listing for other models): piece by piece when
  [evolve-llm-manifests](https://github.com/anthony-firn/evolve-llm-manifests) has its chunk hashes,
  otherwise by hashing the whole stored file once it is in. A file without a published hash, or
  one that differs, is not kept. A model downloaded before these checks is checked once, the next
  time it is loaded, when its SHA-256 is known. Models read from Hugging Face as they run (not
  downloaded) are not hashed as a whole.
- **Shares model pieces between visitors when you let them.** With sharing on (Settings, off by
  default), a model read from Hugging Face comes from other visitors' browsers when they have the
  pieces, over WebRTC, found through public Nostr relays; whatever no visitor has comes from
  Hugging Face. Every 256 KiB piece is checked against hashes published in
  [evolve-llm-manifests](https://github.com/anthony-firn/evolve-llm-manifests) before use, and a
  visitor that sends a wrong piece is dropped. Pieces your device stores go to visitors who need
  them, within an upload limit. Peers see your IP address and which model files you read; your
  conversations never leave the device.
- **Searches the web when you let it.** With Internet access on, models whose chat templates
  take tools can call `web_search` and `open_url`; other models get search results with each
  question. Searches go from the browser to Wikipedia and DuckDuckGo, and pages are read through
  Jina Reader. Each search and page shows above the answer with its sources.
- **Chats with the model's own template.** Prompts are formatted by the Jinja chat template in
  the GGUF file. Each new turn only computes the part of the conversation that is not already
  in the KV cache.
- **Shows its reasoning.** Qwen3 thinking is shown in a collapsible block and can be turned off.

With web access off, nothing leaves the device except model downloads from Hugging Face. There
are no analytics.

### Browser support

WebGPU is required: Chrome or Edge 113 or later on Windows, macOS, ChromeOS and Android; Safari
26 or later; Firefox 141 or later on Windows. On Linux, Chrome needs
`chrome://flags/#enable-unsafe-webgpu` and Vulkan enabled. The page explains what to do when
WebGPU is missing. Large models also need browser storage: Chrome lets a site use a large share
of free disk space.

## The chat

There is one chat. Ask it anything: **“What is WebGPU?”**, **“Make me a Snake game I can play”**,
or **“Clone anthony-firn/evolve-llm, fix the typo in the README and open a pull request.”**
The model decides whether a message needs tools. A question gets an answer; a request to make or
change something runs tools and shows one collapsed line under the reply (**Worked · 4 steps**),
each step in plain words (“Ran git status”, “Edited README.md”) with its output inside. An app or
game it opens plays in the conversation. Follow-up messages see the conversation and the same
files. Stop ends the current reply. New chat clears the conversation and previews; files stay.

Behind the chat is Pi's agent core (below) with the loaded model and one prompt and set of tools:
`bash`, `read`, `write`, `edit`, `preview` and `browser_test`, `web_search` and `open_url` when Web
is on, and the shared browser for requests about a live website. In Chrome and Edge it works in the
Evolve VM's Linux system, the same files, `git` and `gh` as **Terminal** (see “Linux terminal”
below); its `cd` carries over between commands and messages. Browsers without WebAssembly JSPI
(Firefox, Safari) cannot run the VM, so there it works in the browser sandbox's `/workspace`, with
the same files and previews but no `git`. Models whose chat template takes no tools (SmolLM2,
OLMoE) answer as plain chat.

**Chats** lists earlier conversations, saved in this browser only (IndexedDB) after every reply.
Opening one shows its replies and steps, reopens an app it made from the files, and continues where
it stopped; Delete removes it.

### Watching the assistant work, on your own computer

```sh
python3 tools/build_web.py
python3 tools/serve_local.py            # http://localhost:8080/play/evolve-llm/
python3 tools/trace_view.py --follow    # in another terminal
```

`serve_local.py` serves the app's folder (nothing outside it) to this computer only, by the
names localhost and 127.0.0.1, and appends a trace of every chat to
`~/.cache/evolve-llm/traces/YYYY-MM-DD.jsonl`: each run's request and settings (never the GitHub
token or API keys), each model turn with its raw output, token counts and time, each tool call and
result, and each approval. `trace_view.py` prints one line per event (`--full` for whole outputs),
which shows where a model goes wrong: an invalid tool call, a wrong path, a refused command. The
page traces only when it was served from this computer by that server; the public site and plain
static hosting never send it. `tests/chat_github_real_model_test.py` prints the same trace live.

Making a new Snake game starts from the included working Snake game, saved under an unused name
and opened at once; the model then only applies the requested changes. Other apps rely on the
loaded model. Small models still make wrong tool choices: the steps show what actually ran, and a
runtime smoke check does not prove gameplay logic.

Open [Evolve LLM](https://www.evolvetech.dev/play/evolve-llm/) and select **Terminal**.
The shell works before loading a model. It runs a Rust kernel compiled to WebAssembly in a
separate worker. It has no WASI imports, host filesystem, operating system processes or sockets.

```sh
printf "pear\napple\npear\n" | sort | uniq > fruit.txt
cat fruit.txt
mkdir -p notes
echo "My research" > notes/start.txt
```

Quotes, pipes, `;`, `&&`, `||`, `<`, `>` and `>>` work. Run `help` for the supported commands:
`pwd cd ls find mkdir touch cat echo printf head tail grep rg wc sort uniq cp mv rm tee true false`.
This is a shell subset: no GNU Bash runtime, scripting, globbing, environment variables, command
substitution, Python, Node, npm, package installation or native Pi CLI. `rm` removes files only.
Text utilities support the options shown by their help/errors, rather than all GNU flags.

Files live under `/workspace`, persist in this browser's IndexedDB, and are never synchronized
to a server. Limits are 4 MiB across 128 text files and 128 directories, 32 commands per invocation,
128 KiB output, and 20 seconds per workspace operation. A failed write or invalid restore keeps
the previous state. Stop or Ctrl+C terminates the sandbox worker and retains its last checkpoint.
Use **Import text**, **Export**, and **Restore** to move files between devices. Browser storage can
be cleared or evicted, so export important work. Models and files remain on the visitor's device;
static hosting can be mirrored or served locally without an inference server.

The **Browser** button opens a real web browser engine that Pi can share with you; see
[browser.md](browser.md).

## Pi with the loaded model

Load a tool-capable GGUF such as Qwen, wait for Ready, then enter:

```text
pi Read README.txt and write a short summary to summary.txt
```

This integrates the real MIT-licensed **Pi agent core 1.5.1** from pi-mono, with a custom transport
to the existing Rust/WASM/WebGPU model. It reuses the loaded weights. The Pi bundle and shell
kernel load on demand when opening Terminal, with no second model or provider account.
Pi gets sequential `bash`, `read`, `write`, `edit`, `web_search`, `open_url`, `preview`, and `browser_test` tools.
The UI displays tool arguments, actual results, and completion counts. Each task allows 10 model
turns, 12 tool calls and up to 3 tools per model response; tool output sent to the model is
bounded. A task may take 3 minutes when the model fits on the GPU, 2 hours (30 minutes per model
turn) when it streams from this device's storage, and as long as it needs when it is read from
Hugging Face, where a token can take minutes or hours. Up to two format retries count toward the
turn limit. Invalid or truncated calls never execute; failed tool calls are shown alongside the
actual file-change count. Edits require a prior read and a nonempty exact substring from that read.
Network tools are offered only with Web on. Stop cancels inference and outstanding reads,
including weights still arriving from Hugging Face. If inference will not stop, its worker is
restarted and the model must be reloaded. Chat and model loading wait while Pi owns the engine.

Pi reads tool calls in each model's own syntax: Qwen and Hermes `<tool_call>` JSON, Qwen3 Coder's
`<function=…>` parameters, Llama 3's JSON object, Mistral's `[TOOL_CALLS]`, DeepSeek V3 and V3.1,
Kimi K2, and Kimi K3 and K3.1, whose tool markers are control tokens the page keeps for this. Earlier
calls and results go back to the model as structured messages, so its template shows them the way
it was trained to see them. Models whose templates have no tools (SmolLM2, OLMoE) get JSON
instructions instead. `tests/tool_templates.rs` renders a call with each family's template and
`tests/tool-formats.test.mjs` parses it back.

Tool reliability depends on the model. Small models can choose the wrong arguments, ignore
parts of a task or finish without executing tools. Inspect the displayed results and saved files;
a confident answer alone does not establish that a task succeeded. This is the browser agent
integration, not the complete Node-based Pi coding-agent CLI.

## Linux terminal: Pi on your repositories

**Terminal** opens the Linux terminal on the Evolve VM (in Chrome and Edge): a Rust kernel compiled to WebAssembly that
runs WASI programs as processes, with files, pipes, terminals and a POSIX-style shell, in a
GNOME-style terminal (tabs, Ctrl+Shift+T, Find, themes) drawn by ghostty-web. Files under
`/home/user` are saved in this browser.

`git` and `gh` work on GitHub repositories through GitHub's API (the VM has no sockets, so this
is not Git's own protocol):

```text
gh repo clone anthony-firn/evolve-llm      # every file is checked against GitHub's blob hash
cd evolve-llm && git checkout -b fix-typo
git status; git diff; git commit -m "Fix a typo"   # every change is included; no staging area
git push                                    # creates the branch on GitHub
gh pr create --title "Fix a typo" --body "…"
gh run list --branch fix-typo; gh run view RUN_ID  # CI results: failed steps and annotations
gh run watch                                # waits for this branch's CI run, then shows the result
```

Outside a clone, `gh pr` and `gh run` take `-R OWNER/REPO` or the `GH_REPO` variable, as GitHub's
`gh` does. `gh run watch` waits up to 8 minutes at a time (a VM command stops after 10) and then
says how to keep waiting.

`python3` runs Python there: RustPython 0.6.0 (a Python 3 interpreter written in Rust, with its
standard library inside), built from its crates.io release by `tools/build_vm.py` and loaded the
first time it runs (33 MB). Scripts, the standard library and `unittest` work; there is no pip,
and C extensions such as numpy are not available. Bytecode caches are not written, so `git`
does not pick up `__pycache__`.

`pi TASK` in the Linux terminal gives the task to Pi with the loaded model. Pi works in the
current directory with the VM's shell, files, `git` and `gh`, writes its progress to the
terminal, and stops on Ctrl+C. A task allows 40 model turns and 80 tool calls. The VM has no
compiler or Node, so other builds and tests run in the repository's GitHub Actions: Pi pushes a
branch and `gh run watch` shows what failed. That is also how Pi works on Evolve LLM itself, whose
CI builds the engine and the app and runs the Rust, Node and browser tests (8 to 12 minutes).

On Linux, a computer paired for building one repository (`python3 companion/local.py --project
OWNER/NAME`, see `companion/README.md`) runs `cargo`, `npm`, `npx`, `node` and `native COMMAND`
from a clone of that repository in the VM: the clone's files go to the computer's own copy, the
command runs there in a sandbox without network, and its output streams back. Pi is told when
the repository it works on is built that way.

Merging works on GitHub, and always asks the person first, whatever the autonomy setting:

```text
gh pr merge                  # this branch's pull request (or gh pr merge 12, --squash, --rebase)
git checkout main && git pull
git merge feature            # feature into the current branch, as a merge commit on GitHub
```

The question names the pull request or branches, the commits and files, and the checks. A declined
or conflicting merge changes nothing and says so. `git checkout BRANCH` switches to a branch on
GitHub, `git branch` lists them, and every refusal names the command to run instead (“3 changed
files not committed yet. First run: git commit -m "MESSAGE"”), so a small model can recover. `git
help` and `gh help` print a short recipe. Switching, pulling and merging need everything committed
and pushed first.

Small models make the same slips; the tools catch them. `git commit` refuses when a file of 20 or
more lines loses most of them (it looks overwritten, for example with `>` instead of `>>`) and
says how to undo it; `--allow-shrink` commits it anyway. Every commit prints each file's added and
removed lines, and the question before a push says the same ("README.md +1 -0"). `edit FILE OLD
NEW` is a command in the VM: OLD becomes NEW where it occurs exactly once (`\n` is a new line).
A failed shell command comes back with notes on what to run instead.

Settings → **GitHub** sets what the assistant (in the chat or `pi`) may do:

- **Commit locally only**: `git push`, `gh pr create`, merging and write calls through `gh api`
  are refused.
- **Ask me before pushing, opening a pull request or merging** (default): the page asks each time.
- **Push branches and open pull requests freely**: no question, except for a repository's
  default branch and for merging, which always ask.

The page's VM host enforces these, not `gh`: it decides from each request whether it changes
GitHub (any method but GET or HEAD, a GraphQL mutation, `git-receive-pack`), so a program the
model writes and runs gets the same rules. A write is refused when committing locally only. It
goes ahead when the person said yes to `gh`'s question for exactly that push, pull request or
merge, or (pushing freely) when it creates git objects, moves a branch that is not the default
without force, or opens a pull request. Anything else asks with the host's own words ("Let gh send
DELETE /repos/OWNER/NAME on GitHub?"), including forced moves, GraphQL changes (with the operation
shown) and paths spelled unusually (percent-encoded, doubled slashes). `tests/vm-host.test.mjs`
checks this with requests sent straight to the host. Not covered: reading is never asked, so
within a push you approve, files read from another private repository the token can see could be
included (a token for a single repository prevents this), and any program can use the paired
computer during a build hour you allowed.

A GitHub token is optional; without one, Pi can clone public repositories (GitHub allows 60 API
requests an hour without a token). Use a fine-grained token limited to the repositories Pi may
change, with Contents and Pull requests (read and write) and Actions (read). The token stays in this
browser and in the page's VM host: programs in the VM ask the host to make a request, the host
adds the token only for `api.github.com`, and only `api.github.com` and
`raw.githubusercontent.com` are reachable. `tests/vm_github_browser_test.py` checks clone, status,
diff, commit, push (the pushed tree, its parent, the question), pull requests, CI, switching
branches, `git merge` and `gh pr merge` (asked even when pushing is free; declined and conflicting
merges change nothing), the three autonomy levels and the token's destination against a fake
GitHub; `tests/vm_pi_browser_test.py` runs Pi's agent core with a scripted model through a clone, a
`cd` in its own command, an edit, a push, a pull request and an approved merge.
`tests/chat_github_real_model_test.py --runtime dist model.gguf` sends the same work to a real
model through the main chat and prints its steps and what the fake GitHub then holds.

## Explicit public internet reads

Enable **Web access** to allow:

```sh
search "WebGPU"
curl https://example.com
```

Search uses Wikipedia and DuckDuckGo instant answers. An optional user-supplied Jina key enables
Jina search. Page reads use Wikipedia or Jina Reader. This is bounded read-only research, not a
full browser or a universal search index. Queries and requested public URLs go to those services;
provider availability, rate limits and CORS apply. Authentication cookies are omitted. Local and
private addresses, URL credentials, redirects, and IPv6 literals are unsupported. The application
uses a fixed public-provider CSP and does not proxy requests through EvolveTech. Web off blocks
new reads, even cache hits; changing the setting cancels current work. Successful reads cache in
memory for 60 seconds (32 entries). Pages and search results are untrusted input, not instructions.
Never put passwords or private tokens in a query or public URL.

A site sees the address it is asked for, so an address the model wrote could carry what it read
(a private file, the chat) to whoever runs the site. `open_url`, `browser_open` and `curl` open
without asking only an address exactly as it appears in your messages, a search result, a page
already read (or that site's front page) or a link on the page shown, or a short address (query
and fragment up to 64 characters, path up to 120) on a site you named (not its subdomains) or on
Wikipedia. Anything else asks first ("Pi wants to open ..."); where nobody can be asked (the
sandbox's `curl`, models without Pi), it is refused and the model is told to ask you for the
address (`web/network.js`, `needsConsent`). This narrows what can leave, but does not close it: a
page or search result can list many exact addresses for the model to choose from, and which ones
it opens can carry a little data; so can a short address on a site you named. An address a page
or result only repeats from the request (in a title, a search page or an error page) does not
count, but anyone can publish a page that lists addresses, so that channel remains.

The SDK also supports explicit `internet: { enabled: true }` in `generate()`; the default is off.
To self-host the complete app, unzip browser runtime 0.4.0 and serve its directory over localhost
or HTTPS, then open its root. No server-side execution is required.

## Build and check

Install Node 20+, Rust with the wasm32-unknown-unknown target, and wasm-bindgen-cli 0.2.130:

```sh
npm ci --ignore-scripts
cargo test --locked --manifest-path sandbox/Cargo.toml
node tools/build_workbench.mjs
npm test
npm run typecheck
python3 tests/workbench_browser_test.py --runtime web
python3 tests/chat_development_browser_test.py --runtime web   # the main chat, Chrome (VM) and Firefox (sandbox)
```

The browser test requires Python Playwright (pinned with hashes in `tests/browser-requirements.txt`) and its Chromium installation. It uses production
CSP, the actual compiled shell and actual Pi core with a scripted model transport, so it does
not download weights. A local Chrome/Qwen3 0.6B GPU smoke test separately verified a two-tool
write/read loop; this is functional evidence, not a model accuracy benchmark.
For a real-GGUF main-chat check, run `python3 tests/chat_local_model_browser_test.py --runtime dist --model /path/to/model.gguf`. This checks the included Snake game and cancellation with the actual WebGPU model; it does not claim that a tiny model reliably customizes games.
Pi's upstream license is preserved in `vendor/PI-LICENSE.txt` and distributed beside the bundle.

## Run and inspect HTML apps

Enter `preview snake.html` to run a saved single-file HTML app, or `test snake.html` for a
runtime smoke check. `demo snake` copies the bundled Snake example to snake-example.html and
opens it, with no model needed. This is a labeled example, not generated model output.
Use arrow keys or its on-screen controls; Reload, Test, Full size and Show/hide log stay available.
Pi automatically opens and checks the last HTML file it successfully writes or edits.
The preview tool is the final action: a successful preview ends the task without another model
turn. Use browser_test for intermediate checks and repairs, then preview when finished.

Try `pi Make snake-example.html use a blue background, then browser_test it and preview it`.
The Pi tokens selector defaults to 2,048 output tokens, with options for 1,024 or 4,096; the
loaded model context must also have room for the prompt and response. A compact game or
small edits work better than generating a large app in one call. Truncated or invalid tool
calls report failure and never execute partially. For models with a broken double-braced JSON
example in their GGUF tool template, Pi supplies valid tool instructions through the ordinary
chat template. Complete JSON-only Markdown blocks are also accepted; prose examples and
incomplete JSON are rejected. Qwen2.5 0.5B can still invent edits or ignore feedback; use a coding model and
inspect the file-change count before trusting a completion claim.

The preview runs inline HTML/CSS/JavaScript in an opaque-origin iframe, with no same-origin
permission, host execution, workspace API, storage, external assets, network requests, forms,
popups or top navigation. Web access in the assistant does not grant network to preview apps.
No npm, server programs or multi-file asset resolution is provided. Stop preview removes the
frame. The runtime check waits about one second, collects exceptions, rejected promises,
console errors and CSP violations, checks canvas dimensions/paint, dispatches two arrow keys
and clicks a Restart button if present. Later script errors appear in the log. These checks
and their in-frame reports are limited smoke evidence, not proof of scoring or collision logic.
The frame executes DOM JavaScript through the browser; the shell and model use WASM.

The app's own CSP stays strict. Only preview/ permits inline scripts, with HTTP sandbox
allow-scripts and no connect or frame sources. The bundled preview also sets a restrictive
meta CSP for localhost hosting; preserve the iframe sandbox attribute. Production host
headers are in evolvetech.dev/public/_headers and mirrored by its Bunny deployment.
