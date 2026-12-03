"""Local server: serves the app and (optionally) proxies answer generation to the Anthropic API.
Needs only Python 3.8+. Set ANTHROPIC_API_KEY to enable Kannada/Hindi and generated answers."""
import json, os, urllib.request
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

KEY = os.environ.get("ANTHROPIC_API_KEY", "")
MODEL = os.environ.get("CLAUDE_MODEL", "claude-sonnet-4-6")
PORT = int(os.environ.get("PORT", "8000"))
ROOT = os.path.dirname(os.path.abspath(__file__))

class H(SimpleHTTPRequestHandler):
    def __init__(self, *a, **k):
        super().__init__(*a, directory=ROOT, **k)

    def _json(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path == "/api/health":
            return self._json(200, {"llm": bool(KEY)})
        return super().do_GET()

    def do_POST(self):
        if self.path != "/api/sample" or not KEY:
            return self._json(404, {"error": "not available"})
        n = int(self.headers.get("Content-Length", 0))
        prompt = json.loads(self.rfile.read(n))["prompt"]
        req = urllib.request.Request(
            "https://api.anthropic.com/v1/messages",
            data=json.dumps({"model": MODEL, "max_tokens": 1000,
                             "messages": [{"role": "user", "content": prompt}]}).encode(),
            headers={"x-api-key": KEY, "anthropic-version": "2023-06-01",
                     "content-type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                out = json.load(r)
            text = "".join(b.get("text", "") for b in out.get("content", []))
            self._json(200, {"text": text})
        except Exception as e:
            self._json(502, {"error": str(e)})

if __name__ == "__main__":
    print("Open http://localhost:%d  (LLM answers: %s)" % (PORT, "on" if KEY else "off, English extractive mode"))
    ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
