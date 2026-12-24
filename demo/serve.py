"""The same page on a live ledger, on this machine only.

.venv/bin/python -m demo.serve [--model NAME] [--ledger FILE] [--port 8017] [--hybrid | --network FILE]
"""

from __future__ import annotations

import argparse
import json
import traceback
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from demo.hybrid import Hybrid
from demo.record import to_js
from demo.session import Session, open_ledger

HERE = Path(__file__).parent
MAX_BODY = 8192


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, session: Session, page: bytes, **kwargs):
        self.session, self.page = session, page
        super().__init__(*args, directory=str(HERE), **kwargs)

    def _local(self) -> bool:
        """Refuse other sites, including names rebound to 127.0.0.1."""
        port = self.server.server_address[1]
        hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
        origin = self.headers.get("Origin")
        return self.headers.get("Host") in hosts and (
            origin is None or origin in {f"http://{h}" for h in hosts}
        )

    def _send(self, status: int, body: bytes, kind: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: int, data: dict) -> None:
        self._send(status, json.dumps(data).encode(), "application/json")

    def do_GET(self):
        if not self._local():
            return self.send_error(403)
        if self.path.split("?")[0] == "/recording.js":
            return self._send(200, self.page, "text/javascript; charset=utf-8")
        return super().do_GET()

    def do_POST(self):
        if not self._local():
            return self._json(403, {"error": "only this machine may use the demo"})
        if self.headers.get_content_type() != "application/json":
            return self._json(415, {"error": "send JSON"})
        try:
            size = int(self.headers.get("Content-Length", ""))
        except ValueError:
            return self._json(411, {"error": "Content-Length is missing"})
        if not 0 <= size <= MAX_BODY:
            return self._json(413, {"error": "the request is too large"})
        try:
            args = json.loads(self.rfile.read(size))
            if not isinstance(args, dict):
                raise ValueError("the body is not a JSON object")
            reply = self.session.handle(self.path.removeprefix("/api/"), args)
        except ValueError as e:
            return self._json(400, {"error": str(e)})
        except Exception:
            traceback.print_exc()
            return self._json(500, {"error": "the model failed; see the terminal"})
        return self._json(200, reply)


def make_server(session: Session, page: dict, port: int) -> ThreadingHTTPServer:
    handler = partial(Handler, session=session, page=to_js(page).encode())
    return ThreadingHTTPServer(("127.0.0.1", port), handler)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--ledger", help="start from a saved ledger; the file is only read")
    p.add_argument("--scenario", type=Path, default=HERE / "scenario.json")
    p.add_argument("--port", type=int, default=8017)
    way = p.add_mutually_exclusive_group()  # the network's keys replace every router
    way.add_argument(
        "--hybrid", action="store_true", help="offer the experimental router as well"
    )
    way.add_argument("--network", help="write facts in one pass with this hypernetwork")
    a = p.parse_args()
    facts = json.loads(a.scenario.read_text())
    ledger = open_ledger(a.model, a.ledger, a.network)
    session = Session(ledger, Hybrid.load(ledger) if a.hybrid else None)
    tau = ledger.tau if a.network is None else 0.0  # a key opens above 0
    page = {"live": True, "model": a.model, "tau": tau, "facts": facts}
    page["hybrid"] = a.hybrid
    server = make_server(session, page, a.port)
    print(f"open http://127.0.0.1:{server.server_address[1]}  (Ctrl+C stops it)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
