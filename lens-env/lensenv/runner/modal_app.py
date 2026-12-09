"""Modal deployment of the same jobs, for parallel rollouts. Written, not yet run.

Deploy: `modal deploy lensenv/runner/modal_app.py`. Call from Python with `ModalRunner().call(job, payload)`, or
fan out scripted episodes with `ModalRunner().map("episode", payloads)`. Stateful episode sessions
(`session_start` / `session_step`) need one container per episode and are refused here: run whole episodes
(`episode`, `eval_policy`) instead, or pin a session to a container with a modal.Cls before using them.
LLM keys for `eval_policy` would come from a Modal secret attached to `run_remote`; none is attached yet.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import modal

APP_NAME = "lensenv"
STATEFUL_JOBS = {"session_start", "session_step"}
_ROOT = Path(__file__).resolve().parents[2]

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("jax[cuda12]", "herculens==0.4.0", "matplotlib", "numpy", "jsonschema", "pyyaml", "openai")
    .add_local_dir(str(_ROOT / "lensenv"), remote_path="/root/lensenv")
)
app = modal.App(APP_NAME, image=image)


@app.function(gpu="T4", timeout=3600)
def run_remote(job: str, payload: dict[str, Any]) -> dict[str, Any]:
    from lensenv.jobs import run_job  # noqa: PLC0415 - resolved inside the Modal container, not locally

    return run_job(job, payload)["result"]


class ModalRunner:
    def __init__(self, app_name: str = APP_NAME):
        self._fn = modal.Function.from_name(app_name, "run_remote")

    def call(self, job: str, payload: dict[str, Any]) -> dict[str, Any]:
        if job in STATEFUL_JOBS:
            raise ValueError(f"{job} keeps state in one process; on Modal run whole episodes ('episode', "
                             "'eval_policy') instead")
        return self._fn.remote(job, payload)

    def map(self, job: str, payloads: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return list(self._fn.map([job] * len(payloads), payloads))
