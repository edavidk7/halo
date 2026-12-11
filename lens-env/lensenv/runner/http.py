"""Stdlib HTTP runner: serves lensenv jobs from a JAX process and calls them from a JAX-free Halo container.

Server (on the JAX/GPU host or sidecar container):
    python -m lensenv.runner.http --host 0.0.0.0 --port 8765 --warm

Client (from Halo's PyTorch container or any laptop, no JAX needed):
    runner = HTTPRunner("http://127.0.0.1:8765")
    obs = runner.call("session_start", {"level": 1, "seed": 0, "split": "train", "visual": True})
"""

from __future__ import annotations

import argparse
import json
import os
import threading
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

DIRECT_JOB_ROUTES = frozenset({"session_start", "session_step", "session_close", "baseline_demo", "episode", "warm"})


class HTTPRunnerError(RuntimeError):
    """Raised when the remote lensenv HTTP server returns an error status or unreachable response."""


class HTTPRunner:
    """Runner implementation that sends JSON jobs to a remote lensenv HTTP server."""

    def __init__(self, base_url: str, timeout: float = 600.0, token: str | None = None):
        self.base_url = base_url.rstrip("/")
        self.timeout = float(timeout)
        self._token = token if token is not None else os.environ.get("LENSENV_SERVER_TOKEN")

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self._token:
            headers["Authorization"] = f"Bearer {self._token}"
        return headers

    def _opener(self) -> urllib.request.OpenerDirector:
        host = (urllib.parse.urlparse(self.base_url).hostname or "").lower()
        if host in ("127.0.0.1", "localhost", "::1"):
            return urllib.request.build_opener(urllib.request.ProxyHandler({}))
        return urllib.request.build_opener()

    def _request(self, method: str, path: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
        data = None if body is None else json.dumps(body).encode("utf-8")
        req = urllib.request.Request(f"{self.base_url}{path}", data=data, headers=self._headers(), method=method)
        try:
            with self._opener().open(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            raw = err.read().decode("utf-8", errors="replace")
            try:
                detail = json.loads(raw).get("error", raw)
            except json.JSONDecodeError:
                detail = raw
            raise HTTPRunnerError(f"lensenv server {method} {path} failed ({err.code}): {detail}") from err
        except urllib.error.URLError as err:
            raise HTTPRunnerError(f"lensenv server unreachable at {self.base_url}{path}: {err.reason}") from err

    def health(self) -> dict[str, Any]:
        return self._request("GET", "/health")

    def call(self, job: str, payload: dict[str, Any]) -> dict[str, Any]:
        resp = self._request("POST", "/call", {"job": job, "payload": payload})
        if not resp.get("ok"):
            raise HTTPRunnerError(f"lensenv job {job!r} failed: {resp.get('error', 'unknown error')}")
        return resp["result"]

    def close_session(self, session_id: str, *, forfeit: bool = False) -> dict[str, Any]:
        return self.call("session_close", {"session_id": session_id, "forfeit": forfeit})


JobDispatcher = Callable[[str, dict[str, Any]], dict[str, Any]]


def _default_dispatcher() -> JobDispatcher:
    from lensenv.jobs import run_job  # noqa: PLC0415 - runner-side JAX import only when starting the server

    return run_job


def build_http_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    *,
    dispatcher: JobDispatcher | None = None,
    token: str | None = None,
) -> ThreadingHTTPServer:
    """Create a ThreadingHTTPServer backed by `dispatcher` (defaults to `lensenv.jobs.run_job`).

    A single lock serializes JAX job execution so concurrent HTTP callers never OOM a single GPU.
    """
    run_fn = dispatcher if dispatcher is not None else _default_dispatcher()
    expected_token = token if token is not None else os.environ.get("LENSENV_SERVER_TOKEN")
    exec_lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 - BaseHTTPRequestHandler signature
            return

        def _send_json(self, status: HTTPStatus, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload, default=float).encode("utf-8")
            self.send_response(int(status))
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _check_auth(self) -> bool:
            if not expected_token:
                return True
            if self.headers.get("Authorization") == f"Bearer {expected_token}":
                return True
            self._send_json(HTTPStatus.UNAUTHORIZED, {"ok": False, "error": "invalid or missing bearer token"})
            return False

        def _read_json_body(self) -> dict[str, Any] | None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                parsed = json.loads(raw.decode("utf-8"))
            except json.JSONDecodeError as err:
                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": f"invalid JSON body: {err}"})
                return None
            if not isinstance(parsed, dict):
                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "JSON body must be an object"})
                return None
            return parsed

        def _dispatch(self, job: str, payload: dict[str, Any]) -> None:
            try:
                with exec_lock:
                    out = run_fn(job, payload)
            except KeyError as err:
                self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": str(err)})
            except ValueError as err:
                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(err)})
            except Exception as err:  # noqa: BLE001 - surface runner failure cleanly to HTTP caller
                self._send_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR, {"ok": False, "error": f"{type(err).__name__}: {err}"}
                )
            else:
                self._send_json(HTTPStatus.OK, {"ok": True, **out})

        def do_GET(self) -> None:
            if not self._check_auth():
                return
            if self.path.rstrip("/") == "/health":
                try:
                    with exec_lock:
                        out = run_fn("health", {})
                except Exception as err:  # noqa: BLE001
                    self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"ok": False, "error": str(err)})
                else:
                    self._send_json(HTTPStatus.OK, out["result"])
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": f"unknown route GET {self.path}"})

        def do_POST(self) -> None:
            if not self._check_auth():
                return
            route = self.path.strip("/")
            body = self._read_json_body()
            if body is None:
                return
            if route == "call":
                job = body.get("job")
                payload = body.get("payload", {})
                if not isinstance(job, str) or not isinstance(payload, dict):
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"ok": False, "error": "POST /call requires string 'job' and object 'payload'"},
                    )
                    return
                self._dispatch(job, payload)
                return
            if route in DIRECT_JOB_ROUTES:
                self._dispatch(route, body)
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": f"unknown route POST {self.path}"})

    return ThreadingHTTPServer((host, port), Handler)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Serve lensenv jobs over HTTP for JAX-free Halo clients.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--warm", action="store_true", help="Precompile level-1 structures before accepting traffic")
    args = parser.parse_args(argv)

    dispatcher = _default_dispatcher()
    if args.warm:
        print("Warming level-1 JAX structures...", flush=True)
        warm_res = dispatcher("warm", {})
        print(f"Warm complete in {warm_res['seconds']}s", flush=True)

    server = build_http_server(args.host, args.port, dispatcher=dispatcher)
    bound_host, bound_port = server.server_address[:2]
    print(f"lensenv HTTP runner listening on http://{bound_host}:{bound_port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
