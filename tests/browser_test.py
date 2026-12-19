"""End-to-end test of the browser app in Chrome with WebGPU.

Serves dist/ at /play/evolve-llm/ with the production Content-Security-Policy, opens a local
GGUF file through the page, chats, stops a reply and checks prompt-cache reuse. With --download
it also fetches the smallest catalog model from Hugging Face into browser storage and reloads it.

    python3 tests/browser_test.py --model ~/.cache/evolve-llm/models/SmolLM2-135M-Instruct-Q8_0.gguf [--download]

Needs: Python Playwright and Google Chrome. On Linux Chrome needs WebGPU flags, which this passes.
"""
import argparse
import functools
import json
import http.server
import os
import re
import shutil
import tempfile
import subprocess
import sys
import threading
import time
import urllib.parse
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
CSP = ("default-src 'self'; script-src 'self' 'wasm-unsafe-eval'; worker-src 'self'; style-src 'self'; "
       "img-src 'self' data:; font-src 'self'; connect-src 'self' https://huggingface.co https://*.huggingface.co https://*.hf.co https://www.modelscope.cn https://*.modelscope.cn https://*.wikipedia.org https://api.duckduckgo.com https://r.jina.ai https://s.jina.ai https://raw.githubusercontent.com https://api.github.com wss: ws://127.0.0.1:* ws://localhost:*; "
       "frame-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'none'")
PREVIEW_CSP = "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data: blob:; media-src data: blob:; connect-src 'none'; frame-src 'none'; object-src 'none'; base-uri 'none'; form-action 'none'; frame-ancestors 'self'; sandbox allow-scripts"
FLAGS = ["--enable-unsafe-webgpu", "--enable-features=Vulkan", "--use-angle=vulkan", "--ignore-gpu-blocklist"]


class Handler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map, ".wasm": "application/wasm", ".js": "text/javascript"}

    def translate_path(self, path):
        prefix = "/play/evolve-llm/"
        path = urllib.parse.unquote(path.split("?", 1)[0].split("#", 1)[0])
        root = Path(self.directory).resolve()
        if path.startswith(prefix):
            # Only files under the folder: "..", absolute paths and links out of it are missing.
            p = (root / path[len(prefix):].lstrip("/")).resolve()
            if p == root or root in p.parents:
                return str(p)
        return str(root / "__missing__")

    def list_directory(self, path):
        self.send_error(404)

    # Only this computer, by its own names: a site that points its name at 127.0.0.1 (DNS
    # rebinding) sends that name, and is turned away.
    def parse_request(self):
        if not super().parse_request():
            return False
        if re.sub(r":\d+$", "", self.headers.get("Host") or "") not in ("127.0.0.1", "localhost", "[::1]"):
            self.send_error(421, "Unexpected Host")
            return False
        return True

    def end_headers(self):
        self.send_header("Content-Security-Policy", PREVIEW_CSP if "/preview/" in self.path else CSP)
        self.send_header("X-Frame-Options", "SAMEORIGIN" if "/preview/" in self.path else "DENY")
        self.send_header("X-Content-Type-Options", "nosniff")
        super().end_headers()

    def log_message(self, *args):
        pass

    # A trace of the assistant's work (web/trace.mjs): the page posts events to …/__trace when the
    # server has a trace_file (tools/serve_local.py, the real-model tests). Without one, and on any
    # production or plain static host, …/__trace is a 404 and the page sends nothing.
    trace_file = None
    trace_lock = threading.Lock()

    def trace(self):
        if not self.path.split("?", 1)[0].endswith("/__trace"):
            return False
        # From this server's own page only: another site's page cannot write into the trace.
        origin = self.headers.get("Origin")
        if self.command == "POST" and origin and origin != f"http://{self.headers.get('Host')}":
            self.send_error(403)
            return True
        if self.command == "POST" and self.trace_file:
            n = min(int(self.headers.get("Content-Length") or 0), 1 << 20)
            try:
                event = json.loads(self.rfile.read(n) or b"null")
            except ValueError:
                event = None
            if isinstance(event, dict):
                with self.trace_lock, open(self.trace_file, "a", encoding="utf-8") as f:
                    f.write(json.dumps(event, ensure_ascii=False) + "\n")
        self.send_response(204 if self.trace_file else 404)
        self.send_header("Content-Length", "0")
        self.end_headers()
        return True

    def do_GET(self):
        if not self.trace():
            super().do_GET()

    def do_POST(self):
        if not self.trace():
            self.send_error(405)


def open_sandbox(page):
    """Open Terminal and switch it to the browser sandbox: Terminal opens the Linux terminal where
    the VM runs, and the sandbox by itself where it cannot (no JSPI, or a build without the VM)."""
    page.locator("#open-terminal").dispatch_event("click")
    page.wait_for_function("() => { const t = document.querySelector('#linux-terminal-toggle'); return t && (t.hidden || document.querySelector('.vm-console .vt-term')); }", timeout=30000)
    if page.locator("#linux-terminal-toggle").is_visible():
        page.locator("#linux-terminal-toggle").click()


def serve(directory):
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Handler, directory=str(directory)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def native_reply(model, prompt, n, low_power=False):
    """The same greedy reply from the native build of the engine (Vulkan, Metal or D3D12)."""
    cli = ROOT / "target/release/evolve-llm"
    if not cli.exists():
        return None
    env = {**os.environ, "EVOLVE_LLM_POWER": "low" if low_power else "high"}
    out = subprocess.run([str(cli), "run", str(model), "--chat", "--prompt", prompt, "-n", str(n), "--temp", "0"],
                         capture_output=True, text=True, timeout=600, env=env)
    return out.stdout if out.returncode == 0 else None


def letters(text):
    return "".join(c for c in text if c.isalpha())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--download", action="store_true", help="also test a real Hugging Face download")
    ap.add_argument("--headed", action="store_true")
    ap.add_argument("--low-power", action="store_true", help="ask the browser for its power-saving GPU")
    ap.add_argument("--screens", type=Path, help="save screenshots here")
    ap.add_argument("--gpu-mem", help="GPU memory setting in GB (streams the rest of larger models)")
    ap.add_argument("--max-tokens", type=int, default=40)
    a = ap.parse_args()
    dist = ROOT / "dist"
    server = serve(dist)
    url = f"http://127.0.0.1:{server.server_address[1]}/play/evolve-llm/"
    problems = []
    prompt = "Name three planets in our solar system."
    max_tokens = a.max_tokens
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path="/usr/bin/google-chrome", headless=not a.headed, args=FLAGS)
        ctx = browser.new_context(viewport={"width": 1360, "height": 900})
        ctx.add_init_script(f"localStorage.setItem('evolve-llm-settings', JSON.stringify({{temperature: 0, maxTokens: {max_tokens}, ctx: 2048, thinking: false, gpu: '{'low-power' if a.low_power else 'high-performance'}', gpuMemory: '{a.gpu_mem or 'auto'}'}}))")
        page = ctx.new_page()
        # Fonts come from the evolvetech.dev site and are absent from a standalone build.
        page.on("console", lambda m: m.type in ("error", "warning") and "Failed to load resource" not in m.text and problems.append(f"console {m.type}: {m.text}"))
        # Fonts are the site's, and …/__trace answers only on the local trace server (a 404 elsewhere
        # is how the page learns to send nothing).
        page.on("response", lambda r: r.status >= 400 and "/assets/fonts/" not in r.url and not r.url.split("?")[0].endswith("/__trace")
                and problems.append(f"HTTP {r.status} {r.url}"))
        page.on("pageerror", lambda e: problems.append(f"page error: {e}"))
        page.goto(url)
        page.wait_for_selector("#gpu-chip[data-state=ok]", timeout=30000)
        print("adapter:", page.inner_text("#gpu-name"))
        if a.screens:
            a.screens.mkdir(parents=True, exist_ok=True)
            page.screenshot(path=str(a.screens / "welcome.png"))

        # Open the file under a neutral name: a catalog file name would mark that catalog
        # entry as running, and the download check below needs it free.
        local = Path(tempfile.mkdtemp()) / "local-model.gguf"
        try:
            os.link(a.model, local)
        except OSError:
            shutil.copyfile(a.model, local)
        t0 = time.time()
        page.set_input_files("#file-input", str(local))
        page.wait_for_selector("#ready:not([hidden])", timeout=180000)
        print(f"loaded local file in {time.time() - t0:.1f}s:", page.inner_text("#ready-meta"))

        page.fill("#prompt", prompt)
        page.press("#prompt", "Enter")
        page.wait_for_selector(".msg.assistant .msg-stats", timeout=120000)
        reply = page.inner_text(".msg.assistant .bubble")
        stats = page.inner_text(".msg.assistant .msg-stats")
        print("reply:", reply.replace("\n", " ")[:200])
        print("stats:", stats)
        assert reply.strip(), "empty reply"

        # Greedy decoding must reproduce the native Vulkan run of the same engine.
        native = native_reply(a.model, prompt, max_tokens, a.low_power)
        if native is not None:
            same = letters(native) == letters(reply)
            print("matches the native greedy reply:", same)
            if not same:
                problems.append(f"browser and native replies differ:\n  browser {reply!r}\n  native  {native!r}")

        # Second turn reuses the cached prompt prefix.
        page.fill("#prompt", "Which of those is largest?")
        page.press("#prompt", "Enter")
        page.locator(".msg.assistant .msg-stats").nth(1).wait_for(timeout=120000)
        stats2 = page.locator(".msg.assistant .msg-stats").nth(1).inner_text()
        print("turn 2:", stats2)
        assert "reused" in stats2, "the second turn did not reuse the cache"

        # Stop a long reply.
        page.evaluate("() => { const s = JSON.parse(localStorage.getItem('evolve-llm-settings')); s.maxTokens = 2048; localStorage.setItem('evolve-llm-settings', JSON.stringify(s)); }")
        page.click("#new-chat")
        page.fill("#prompt", "Count from 1 to 1000, one number per line, with no other text.")
        page.press("#prompt", "Enter")
        page.wait_for_selector(".msg.assistant .bubble .answer", timeout=120000)
        if page.is_visible("#stop"):
            page.click("#stop", timeout=5000)
            page.wait_for_selector(".msg.assistant .msg-stats", timeout=120000)
            stop_stats = page.inner_text(".msg.assistant .msg-stats")
            print("stopped:", stop_stats)
            assert "stopped" in stop_stats, "Stop did not end the reply"
        else:
            # Some models answer this in a token or two; the reply ended before Stop could be pressed.
            print("the reply finished before Stop could be pressed:", page.inner_text(".msg.assistant .msg-stats"))
        if a.screens:
            page.screenshot(path=str(a.screens / "chat.png"))
            page.set_viewport_size({"width": 390, "height": 844})
            time.sleep(0.6)
            page.screenshot(path=str(a.screens / "phone.png"))
            page.click("#open-chats")
            time.sleep(0.6)
            page.screenshot(path=str(a.screens / "phone-chats.png"))
            # The drawer covers the left of the screen: close it from the dimmed strip beside it.
            page.locator("#scrim").click(position={"x": 370, "y": 400})
            page.set_viewport_size({"width": 1360, "height": 900})

        def developer_models():
            # Models, links and files live in Settings, for developers only.
            page.click("#open-settings")
            if page.locator("#dev-models").get_attribute("open") is None:
                page.locator("#dev-models > summary").click()

        if a.download:
            page.click("#new-chat")
            # Which hosts served the model's pieces (Hugging Face's CDN, and ModelScope's when
            # published hashes check them).
            pieces = {}
            def piece(r):
                if r.status == 206 and (r.url.split("?")[0].endswith(".gguf") or "lfs" in r.url or "xet" in r.url):
                    host = r.url.split("/")[2]
                    pieces[host] = pieces.get(host, 0) + 1
            page.on("response", piece)
            # The catalog holds only frontier models, which the app picks itself; SmolLM2 135M (145 MB)
            # comes through the developers' Hugging Face link instead, the same download path.
            developer_models()
            page.locator("#other-sources summary").click()
            page.fill("#hf-input", "bartowski/SmolLM2-135M-Instruct-GGUF/SmolLM2-135M-Instruct-Q8_0.gguf")
            page.locator("#hf-form button[type=submit]").click()
            page.wait_for_selector("#ready:not([hidden])", timeout=600000)
            print("pieces by host:", dict(pieces))
            print("downloaded and loaded:", page.inner_text("#ready-meta"))
            developer_models()
            saved = page.locator(".model", has_text="SmolLM2-135M").inner_text()
            page.keyboard.press("Escape")
            assert "Running" in saved
            page.reload()
            page.wait_for_selector("#gpu-chip[data-state=ok]", timeout=30000)
            developer_models()
            page.wait_for_selector(".model:has-text('SmolLM2-135M') .tag.ok", timeout=30000)
            t0 = time.time()
            button = page.locator(".model", has_text="SmolLM2-135M")
            button.click()
            page.wait_for_selector("#ready:not([hidden])", timeout=120000)
            print(f"reloaded from browser storage in {time.time() - t0:.1f}s")
            steps = page.eval_on_selector_all("#loading-steps li", "els => els.map(e => e.dataset.step + ':' + e.dataset.state)")
            print("steps:", steps)
        browser.close()
    server.shutdown()
    real = [x for x in problems if "Download the React DevTools" not in x]
    if real:
        print("\n".join(real))
        sys.exit(1)
    print("browser test passed")


if __name__ == "__main__":
    main()
