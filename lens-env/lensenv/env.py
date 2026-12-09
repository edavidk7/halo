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

    def step(self, action: dict[str, Any]) -> tuple[dict[str, Any], float, bool, dict[str, Any]]:
        if self.session_id is None or self.done:
            raise RuntimeError("call reset() before step(); the last episode is over")
        out = self.runner.call("session_step", {"session_id": self.session_id, "action": action})
        self.done = out["done"]
        return out["result"], float(out["reward"]), out["done"], out["info"]
