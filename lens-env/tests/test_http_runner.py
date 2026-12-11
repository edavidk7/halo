"""Local tests for the stdlib HTTP runner server and client (no JAX required)."""

from __future__ import annotations

import threading
import urllib.error
import urllib.request
from typing import Any

import pytest

from lensenv.env import LensEnv
from lensenv.runner.http import HTTPRunner, HTTPRunnerError, build_http_server


def _make_fake_dispatcher():
    state: dict[str, dict[str, Any]] = {}
    closed: list[str] = []

    def dispatch(job: str, payload: dict[str, Any]) -> dict[str, Any]:
        if job == "health":
            return {"job": job, "seconds": 0.0, "result": {"ok": True, "open_sessions": len(state)}}
        if job == "session_start":
            sid = f"s{len(state) + 1}"
            state[sid] = {"seed": payload["seed"], "turns": 0}
            return {
                "job": job,
                "seconds": 0.01,
                "result": {"session_id": sid, "observation": {"level": payload["level"], "seed": payload["seed"]}},
            }
        if job == "session_step":
            sid = payload["session_id"]
            if sid not in state:
                raise KeyError(f"no session {sid!r}")
            state[sid]["turns"] += 1
            if payload.get("invalid_reply_error"):
                return {
                    "job": job,
                    "seconds": 0.01,
                    "result": {
                        "result": {"ok": False, "error": payload["invalid_reply_error"]},
                        "done": False,
                        "reward": 0.0,
                        "info": {},
                    },
                }
            done = payload["action"].get("tool") == "submit"
            if done:
                state.pop(sid, None)
            return {
                "job": job,
                "seconds": 0.01,
                "result": {"result": {"ok": True}, "done": done, "reward": 0.9 if done else 0.0, "info": {}},
            }
        if job == "session_close":
            sid = payload["session_id"]
            existed = state.pop(sid, None) is not None
            closed.append(sid)
            return {"job": job, "seconds": 0.0, "result": {"closed": existed, "session_id": sid}}
        raise KeyError(f"unknown job {job!r}")

    return dispatch, state, closed


@pytest.fixture()
def http_env_server():
    dispatch, state, closed = _make_fake_dispatcher()
    server = build_http_server("127.0.0.1", 0, dispatcher=dispatch)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}", state, closed
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_http_runner_lifecycle_and_context_manager_cleanup(http_env_server):
    url, state, closed = http_env_server
    runner = HTTPRunner(url)

    assert runner.health() == {"ok": True, "open_sessions": 0}

    # Normal episode ending in submit closes on the server automatically.
    with LensEnv(runner, level=1) as env:
        obs = env.reset(seed=7)
        assert obs["seed"] == 7
        assert len(state) == 1
        res, reward, done, _ = env.step(None, invalid_reply_error="bad json")
        assert not done and res["ok"] is False and reward == 0.0
        res, reward, done, _ = env.step({"tool": "submit", "fit": "fit_1", "claims": {}})
        assert done and reward == pytest.approx(0.9)
    assert len(state) == 0
    assert closed == []

    # Aborted episode triggers session_close on context exit so the runner does not leak memory.
    with LensEnv(runner, level=1) as env:
        env.reset(seed=9)
        assert len(state) == 1
    assert len(state) == 0
    assert len(closed) == 1


def test_http_runner_auth_and_error_codes():
    dispatch, _, _ = _make_fake_dispatcher()
    server = build_http_server("127.0.0.1", 0, dispatcher=dispatch, token="secret-test-tok")
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{port}"
        unauthed = HTTPRunner(url, token="")
        with pytest.raises(HTTPRunnerError, match="401"):
            unauthed.health()

        authed = HTTPRunner(url, token="secret-test-tok")
        assert authed.health()["ok"] is True
        with pytest.raises(HTTPRunnerError, match="404"):
            authed.call("nonexistent_job", {})

        # Malformed JSON body must fail with HTTP 400.
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        req = urllib.request.Request(
            f"{url}/call",
            data=b"not-json",
            headers={"Content-Type": "application/json", "Authorization": "Bearer secret-test-tok"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            opener.open(req)
        assert exc_info.value.code == 400
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
