"""Modal deployment of lensenv jobs, for parallel rollouts.

Deploy:
    modal deploy lensenv/runner/modal_app.py

Stateless fan-out (whole episodes, baselines, baseline demos):
    ModalRunner().map("episode", payloads)
    ModalRunner().map("baseline_demo", payloads)

Stateful multi-turn episodes (one pinned container per worker):
    runner = StatefulModalRunner()
    obs = runner.call("session_start", {"level": 1, "seed": 0, "split": "train", "visual": True})
    step = runner.call("session_step", {"session_id": obs["session_id"], "action": {...}})
    runner.call("session_close", {"session_id": obs["session_id"]})
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import modal

APP_NAME = "lensenv"
STATEFUL_JOBS = {"session_start", "session_step", "session_close"}
_ROOT = Path(__file__).resolve().parents[2]

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "jax[cuda12]",
        "herculens==0.4.0",
        "optax>=0.2.2",
        "tqdm",
        "matplotlib",
        "numpy",
        "jsonschema",
        "pyyaml",
        "openai",
    )
    .add_local_dir(str(_ROOT / "lensenv"), remote_path="/root/lensenv")
)
app = modal.App(APP_NAME, image=image)


@app.function(gpu="T4", timeout=3600)
def run_remote(job: str, payload: dict[str, Any]) -> dict[str, Any]:
    from lensenv.jobs import run_job  # noqa: PLC0415 - resolved inside the Modal container, not locally

    return run_job(job, payload)["result"]


@app.cls(gpu="T4", timeout=3600, max_containers=16)
class LensSessionWorker:
    """Stateful Modal container for multi-turn session_start / session_step / session_close calls."""

    @modal.enter()
    def _enter(self) -> None:
        from lensenv.jobs import run_job  # noqa: PLC0415 - resolved inside the Modal container, not locally

        self._run_job = run_job

    @modal.method()
    def call(self, job: str, payload: dict[str, Any]) -> dict[str, Any]:
        return self._run_job(job, payload)["result"]


class ModalRunner:
    """Stateless Modal runner for whole-episode jobs ('episode', 'baseline_demo', 'eval_policy', ...)."""

    def __init__(self, app_name: str = APP_NAME):
        self._fn = modal.Function.from_name(app_name, "run_remote")

    def call(self, job: str, payload: dict[str, Any]) -> dict[str, Any]:
        if job in STATEFUL_JOBS:
            raise ValueError(f"{job} keeps state in one process; use StatefulModalRunner or run whole episodes "
                             "('episode', 'baseline_demo', 'eval_policy') instead")
        return self._fn.remote(job, payload)

    def map(self, job: str, payloads: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return list(self._fn.map([job] * len(payloads), payloads))


class StatefulModalRunner:
    """Runner backed by a pinned LensSessionWorker instance so session_id persists across turns."""

    def __init__(self, app_name: str = APP_NAME):
        cls = modal.Cls.from_name(app_name, "LensSessionWorker")
        self._worker = cls()

    def call(self, job: str, payload: dict[str, Any]) -> dict[str, Any]:
        return self._worker.call.remote(job, payload)
