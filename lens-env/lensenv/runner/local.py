"""Runs jobs in this process. On Colab this is the runner; sessions persist for the life of the process."""

from __future__ import annotations

from typing import Any

from lensenv.jobs import run_job


class LocalRunner:
    def call(self, job: str, payload: dict[str, Any]) -> dict[str, Any]:
        return run_job(job, payload)["result"]
