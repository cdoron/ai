#!/usr/bin/env python3
"""Plain-HTTP-in, logged, HTTPS-out forwarding proxy for one upstream host.

Sits between Praxis (plain HTTP, local) and a real backend (HTTPS). Logs
the full request and response (headers + body) as one JSON object per
line, redacting credential header values, then forwards for real and
relays the real response back unchanged.

Not provider-specific: point it at any HTTPS JSON API. `run.sh` uses two
instances of this, one per leg of the ConsultAdvisor round trip, so the
trace file ends up with both the executor's and the advisor's real wire
traffic.

Usage: logging_proxy.py <listen_port> <upstream_host> <upstream_port> <trace_file> <label>
"""

import http.client
import json
import ssl
import sys
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

LISTEN_PORT, UPSTREAM_HOST, UPSTREAM_PORT, TRACE_FILE, LABEL = (
    int(sys.argv[1]), sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5]
)
REDACT_HEADERS = {"authorization", "x-api-key", "rits_api_key", "api-key"}


def redact(headers):
    return {k: ("<redacted>" if k.lower() in REDACT_HEADERS else v) for k, v in headers.items()}


def log_entry(entry):
    with open(TRACE_FILE, "a") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def as_json_or_text(raw):
    """Best-effort JSON decode; never raise, since a malformed or non-JSON
    body (an upstream error page, for example) must still be logged rather
    than crash the proxy mid-request."""
    if not raw:
        return None
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError:
            return f"<{len(raw)} non-UTF-8 bytes>"


def read_chunked_body(rfile):
    body = b""
    while True:
        size = int(rfile.readline().strip().split(b";")[0], 16)
        if size == 0:
            while rfile.readline().strip():
                pass
            break
        body += rfile.read(size)
        rfile.read(2)  # trailing CRLF after each chunk
    return body


class Proxy(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def _handle(self):
        if self.headers.get("Transfer-Encoding", "").lower() == "chunked":
            body = read_chunked_body(self.rfile)
        else:
            length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(length) if length else b""
        # The body above is already fully buffered, so recompute framing
        # for the upstream request rather than forwarding whatever framing
        # (possibly chunked, with no Content-Length at all) Praxis used.
        req_headers = {
            k: v for k, v in self.headers.items() if k.lower() not in ("host", "transfer-encoding", "content-length")
        }

        conn = http.client.HTTPSConnection(UPSTREAM_HOST, UPSTREAM_PORT, context=ssl.create_default_context())
        conn.request(self.command, self.path, body=body, headers={**req_headers, "Host": UPSTREAM_HOST})
        resp = conn.getresponse()
        resp_body = resp.read()
        resp_headers = dict(resp.getheaders())
        conn.close()

        log_entry({
            "label": LABEL,
            "time": datetime.now(timezone.utc).isoformat(),
            "request": {
                "method": self.command,
                "path": self.path,
                "headers": redact(req_headers),
                "body": as_json_or_text(body),
            },
            "response": {
                "status": resp.status,
                "headers": resp_headers,
                "body": as_json_or_text(resp_body),
            },
        })

        self.send_response(resp.status)
        for k, v in resp_headers.items():
            if k.lower() not in ("transfer-encoding", "connection", "content-length"):
                self.send_header(k, v)
        self.send_header("Content-Length", str(len(resp_body)))
        self.end_headers()
        self.wfile.write(resp_body)

    def do_POST(self):
        self._handle()

    def do_GET(self):
        self._handle()

    def log_message(self, fmt, *args):
        pass


if __name__ == "__main__":
    server = ThreadingHTTPServer(("127.0.0.1", LISTEN_PORT), Proxy)
    server.serve_forever()
