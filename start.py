"""Run the browser test console with Python 3.10+."""

import argparse
import json
import os
import re
import sys
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "backend" / "src"))
from api.integrations.local.engine import AGENTS, SCENARIOS, config, suggestions
from api.integrations.local.store import Journal, Conflict
from api.integrations.local.records import compare_recovery

FILES = {
    "/": ("index.html", "text/html"),
    "/style.css": ("style.css", "text/css"),
    "/samples.js": ("samples.js", "application/javascript"),
    "/console.js": ("console.js", "application/javascript"),
}


class Console(BaseHTTPRequestHandler):
    def respond(self, status, obj, mime="application/json"):
        payload = obj if isinstance(obj, bytes) else json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; frame-ancestors 'none'; object-src 'none'; base-uri 'none'",
        )
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(payload)

    def handle_request(self, post):
        port = self.server.server_port
        host = self.headers.get("Host", "")
        if (
            host not in {f"127.0.0.1:{port}", f"localhost:{port}"}
            or self.headers.get("Origin", "http://" + host) != "http://" + host
        ):
            return self.respond(403, {"error": "Use the local console"})
        db = self.server.journal
        path = self.path.split("?")[0]
        try:
            if post:
                length = int(self.headers.get("Content-Length", "0"))
                if not 1 <= length <= 8192 or self.headers.get_content_type() != "application/json":
                    return self.respond(400, {"error": "Expected a small JSON request"})
                body = json.loads(self.rfile.read(length))
                if not isinstance(body, dict):
                    raise ValueError("Expected an object")
                if path == "/rates":
                    return self.respond(200, db.rates(body))
                if path == "/calls":
                    return self.respond(
                        201,
                        db.create(
                            body["agent_id"],
                            body["scenario"],
                            body["id"],
                            body.get("build", "v1"),
                            body.get("impact", "auto"),
                            body.get("retry_once", False),
                        ),
                    )
                match = re.fullmatch(r"/calls/([a-f0-9-]{36})/(turn|end)", path)
                if match:
                    return self.respond(
                        200,
                        db.update(*match.groups(), body["nonce"], body["version"], body.get("message", "")),
                    )
            elif path == "/rates":
                return self.respond(200, db.rates())
            elif re.fullmatch(r"/recovery/[0-2]", path):
                return self.respond(200, compare_recovery(int(path[-1]), db.rates()))
            elif path in FILES:
                name, mime = FILES[path]
                return self.respond(200, (ROOT / "demo" / name).read_bytes(), mime)
            elif path == "/agents/provider":
                agents = [
                    dict(
                        id=k,
                        name=a.name,
                        voice_enabled=True,
                        call_direction="inbound",
                        runtime="local",
                        reference=a.reference,
                        slot=a.alternative,
                        opening=a.opening,
                        scripts={s: suggestions(k, s) for s in SCENARIOS},
                    )
                    for k, a in AGENTS.items()
                ]
                return self.respond(200, dict(agents=agents, scenarios=SCENARIOS))
            elif path.startswith("/agents/provider/") and path.split("/")[-1] in AGENTS:
                return self.respond(200, config(path.split("/")[-1]))
            elif path == "/calls":
                return self.respond(200, db.list())
            elif re.fullmatch(r"/calls/[a-f0-9-]{36}", path):
                return self.respond(200, db.get(path.split("/")[-1]))
            return self.respond(404, {"error": "Not found"})
        except Conflict as exc:
            self.respond(409, {"error": str(exc)})
        except (ValueError, KeyError, TypeError, AttributeError):
            self.respond(400, {"error": "Invalid or missing input"})
        except LookupError:
            self.respond(404, {"error": "Unknown call"})
        except Exception:
            self.respond(500, {"error": "Unable to process the call. Check local storage."})

    def do_GET(self):
        self.handle_request(False)

    def do_POST(self):
        self.handle_request(True)

    def log_message(self, *args):
        pass


def server(port, data):
    httpd = ThreadingHTTPServer(("127.0.0.1", port), Console)
    httpd.journal = Journal(data)
    return httpd


def main():
    args = argparse.ArgumentParser()
    args.add_argument("--port", type=int, default=0)
    args.add_argument("--no-browser", action="store_true")
    args.add_argument("--data", type=Path, default=ROOT / ".local" / "calls.sqlite3")
    options = args.parse_args()
    os.umask(0o077)
    options.data.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with server(options.port, options.data) as httpd:
        url = f"http://127.0.0.1:{httpd.server_port}/"
        print(f"Voice QA   {url}\nPress Control+C to stop.", flush=True)
        if not options.no_browser:
            webbrowser.open(url)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
