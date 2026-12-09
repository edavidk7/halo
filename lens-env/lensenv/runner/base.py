"""The runner interface. Pure Python, so agent-side code can hold a runner without importing JAX."""

from __future__ import annotations

from typing import Any, Protocol


class Runner(Protocol):
    def call(self, job: str, payload: dict[str, Any]) -> dict[str, Any]:
        """Run the named job (see lensenv.jobs.JOBS) and return its JSON-able result."""
        ...
