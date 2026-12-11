"""Gym-style wrapper: reset() -> observation, step(action) -> (observation, reward, done, info).

The environment holds only a runner and a session id; the truth stays in the runner process. An action is one
tool call: {"tool": "fit", "spec": {...}, "method": "MAP", "init": null}, {"tool": "compare", "fit_a": ...,
"fit_b": ...} or {"tool": "submit", "fit": ..., "claims": {...}}. Reward is 0 until the episode ends.
"""

from __future__ import annotations

from typing import Any

from lensenv.runner.base import Runner


class LensEnv:
    def __init__(self, runner: Runner, level: int, categories: list[str] | None = None, split: str = "train",
                 visual: bool | None = None):
        """`visual` None keeps the config's observation.visual; True/False forces images on or off."""
        self.runner = runner
        self.visual = visual
        self.level = level
        self.categories = categories
        self.split = split
        self.session_id: str | None = None
        self.done = True

    def reset(self, seed: int) -> dict[str, Any]:
        out = self.runner.call("session_start", {"level": self.level, "categories": self.categories, "seed": seed,
                                                 "split": self.split, "visual": self.visual})
        self.session_id = out["session_id"]
        self.done = False
        return out["observation"]

    def step(self, action: dict[str, Any] | None, *,
             invalid_reply_error: str | None = None) -> tuple[dict[str, Any], float, bool, dict[str, Any]]:
        if self.session_id is None or self.done:
            raise RuntimeError("call reset() before step(); the last episode is over")
        payload: dict[str, Any] = {"session_id": self.session_id, "action": action}
        if invalid_reply_error is not None:
            payload["invalid_reply_error"] = invalid_reply_error
        out = self.runner.call("session_step", payload)
        self.done = out["done"]
        return out["result"], float(out["reward"]), out["done"], out["info"]

    def close(self, *, forfeit: bool = False) -> None:
        if self.session_id is not None and not self.done:
            self.runner.call("session_close", {"session_id": self.session_id, "forfeit": forfeit})
        self.session_id = None
        self.done = True

    def __enter__(self) -> LensEnv:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()
