"""Tests for the local server (tools/serve_local.py, tests/browser_test.py Handler): it serves only
files under its folder, to this computer's own names, and takes trace events only from its page.

    python3 tests/serve_local_test.py
"""
import http.client
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from browser_test import Handler, serve  # noqa: E402


class LocalServer(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.dist = root / "dist"
        (self.dist / "sub").mkdir(parents=True)
        (self.dist / "index.html").write_text("app")
        (self.dist / "sub" / "a.txt").write_text("a")
        self.secret = root / "secret.txt"
        self.secret.write_text("SECRET")
        self.trace = root / "trace.jsonl"
        Handler.trace_file = str(self.trace)
        self.server = serve(self.dist)
        self.port = self.server.server_address[1]

    def tearDown(self):
        Handler.trace_file = None
        self.server.shutdown()
        self.server.server_close()
        self.tmp.cleanup()

    def get(self, path, method="GET", body=None, headers=None):
        # http.client sends the path as written: no "..", "//" or %2e clean-up on the way.
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        h = {"Host": f"127.0.0.1:{self.port}", **(headers or {})}
        c.putrequest(method, path, skip_host=True)
        for k, v in h.items():
            c.putheader(k, v)
        if body is not None:
            c.putheader("Content-Length", str(len(body)))
        c.endheaders(body)
        r = c.getresponse()
        data = r.read()
        c.close()
        return r.status, data

    def test_serves_its_own_files(self):
        self.assertEqual(self.get("/play/evolve-llm/index.html"), (200, b"app"))
        self.assertEqual(self.get("/play/evolve-llm/sub/a.txt")[0], 200)
        self.assertEqual(self.get("/play/evolve-llm/", headers={"Host": "localhost"})[0], 200)

    def test_no_file_outside_its_folder(self):
        for path in ("/play/evolve-llm/../secret.txt", f"/play/evolve-llm//{self.secret}", f"/play/evolve-llm/{self.secret}",
                     "/play/evolve-llm/%2e%2e/secret.txt", "/play/evolve-llm/sub/../../secret.txt", f"/play/evolve-llm/%2F{str(self.secret)[1:]}"):
            status, data = self.get(path)
            self.assertNotIn(b"SECRET", data, path)
            self.assertEqual(status, 404, path)

    def test_no_directory_listing(self):
        status, data = self.get("/play/evolve-llm/sub/")
        self.assertEqual(status, 404)
        self.assertNotIn(b"a.txt", data)

    def test_other_host_names_are_turned_away(self):
        # A site that points its own name at 127.0.0.1 (DNS rebinding) sends its name as Host.
        for host in ("evil.example", f"evil.example:{self.port}", ""):
            status, data = self.get("/play/evolve-llm/index.html", headers={"Host": host})
            self.assertNotEqual(status, 200, host)
            self.assertNotIn(b"app", data, host)

    def test_trace_events_only_from_its_own_page(self):
        event = json.dumps({"type": "run"}).encode()
        status, _ = self.get("/play/evolve-llm/__trace", "POST", event, {"Origin": "https://evil.example", "Content-Type": "application/json"})
        self.assertEqual(status, 403)
        self.assertFalse(self.trace.exists() and self.trace.read_text())
        status, _ = self.get("/play/evolve-llm/__trace", "POST", event, {"Origin": f"http://127.0.0.1:{self.port}", "Content-Type": "application/json"})
        self.assertEqual(status, 204)
        self.assertEqual(self.trace.read_text().count('"run"'), 1)

    def test_trace_file_is_private(self):
        # Traces hold whole prompts and tool results: readable by this user only.
        trace = Path(self.tmp.name) / "traces" / "t.jsonl"
        p = subprocess.Popen([sys.executable, "-B", str(Path(__file__).resolve().parent.parent / "tools" / "serve_local.py"), "--port", "0",
                              "--dir", str(self.dist), "--trace", str(trace)], stdout=subprocess.PIPE, text=True)
        try:
            self.assertIn("trace:", p.stdout.readline() + p.stdout.readline())
            self.assertEqual(trace.stat().st_mode & 0o777, 0o600)
        finally:
            p.terminate()
            p.wait(10)
            p.stdout.close()


if __name__ == "__main__":
    unittest.main()
