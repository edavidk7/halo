"""Deterministic compute budget: gradient evaluations weighted by model size. Wall-clock and JIT are never charged."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from lensenv.levels import EnvConfig, get_config


class BudgetExceeded(RuntimeError):
    """A fit whose cost exceeds the remaining budget; nothing was run or charged."""


def size_weight(n_free: int, config: EnvConfig | None = None) -> float:
    cfg = config or get_config()
    return 1.0 + n_free / cfg.budget["params_per_unit"]


def fit_cost(n_free: int, method: str, inference: dict[str, Any], config: EnvConfig | None = None) -> int:
    """Units a fit costs: steps x evals per step x size weight; MAP pays its steps once per start, plus the
    Laplace Hessian."""
    cfg = config or get_config()
    w = size_weight(n_free, cfg)
    steps = int(inference["steps"])
    if method == "MAP":
        evals = steps * int(inference.get("restarts", 1)) + n_free
    elif method == "VI":
        evals = steps * int(inference["vi_samples"])
        if inference.get("vi_family") == "full_rank":
            evals *= cfg.budget["full_rank_factor"]
    else:
        raise ValueError(f"unknown method {method!r}")
    return int(math.ceil(evals * w))


@dataclass
class Budget:
    total: int
    spent: int = 0
    history: list[dict[str, Any]] = field(default_factory=list)

    @property
    def remaining(self) -> int:
        return self.total - self.spent

    @property
    def unused_fraction(self) -> float:
        return self.remaining / self.total if self.total else 0.0

    def charge(self, cost: int, label: str) -> None:
        if cost > self.remaining:
            raise BudgetExceeded(
                f"{label} costs {cost} units but only {self.remaining} of {self.total} remain. Use fewer steps, "
                "MAP instead of VI, fewer VI samples, mean_field instead of full_rank, or a smaller model."
            )
        self.spent += cost
        self.history.append({"label": label, "cost": cost, "remaining": self.remaining})
