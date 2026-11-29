"""3D web viewer for a follow-me trace, live or replayed.

    .venv/bin/python -m sim.follow_demo --trace /tmp/fyl-trace.jsonl   # terminal 1
    .venv/bin/python -m sim.viewer /tmp/fyl-trace.jsonl                # terminal 2

then open http://127.0.0.1:8765. The page polls for new lines, so it follows
a demo that is still running; once the demo ends it can be replayed.

Listens on 127.0.0.1 only. The page loads three.js from a CDN.
"""

from __future__ import annotations

import argparse
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

PAGE = Path(__file__).with_name("viewer.html")
MAX_ROWS_PER_REPLY = 2000


def read_rows(path: Path, since: int) -> list[dict]:
    """Complete lines from index `since` on. A half-written last line is skipped
    (the demo may be writing it right now) and returned on the next poll."""
    rows = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i < since:
                continue
            if not line.endswith("\n"):
                break
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                break
            if len(rows) >= MAX_ROWS_PER_REPLY:
                break
    return rows


def make_handler(trace: Path):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            url = urlparse(self.path)
            if url.path == "/":
                self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            elif url.path == "/rows":
                try:
                    since = max(0, int(parse_qs(url.query).get("since", ["0"])[0]))
                except ValueError:
                    self._send(400, b'{"error":"since must be an integer"}', "application/json")
                    return
                body = json.dumps({"since": since, "rows": read_rows(trace, since)}).encode()
                self._send(200, body, "application/json")
            else:
                self._send(404, b"not found", "text/plain")

        def log_message(self, *args) -> None:  # keep the terminal quiet
            pass

    return Handler


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("trace", type=Path, help="JSONL written by sim.follow_demo --trace")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(args.trace))
    print(f"Viewer: http://127.0.0.1:{args.port}  (trace {args.trace}). Ctrl-C to stop.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
