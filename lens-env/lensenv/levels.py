"""Level configuration: what each difficulty level allows, its budget and its score weights.

Reads `configs/levels.yaml`; `LENSENV_CONFIG` points at another file with the same layout.
"""

from __future__ import annotations

import functools
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from lensenv.geometry import Geometry

DEFAULT_CONFIG_PATH = Path(__file__).parent / "configs" / "levels.yaml"
CATEGORY_NAMES = {
    "A": "mass family (SIS vs SIE)",
    "B": "external shear",
    "C": "noise model",
    "D": "substructure",
    "E": "free slope (EPL)",
    "F": "lens light",
    "G": "source complexity",
    "H": "misspecification",
}


@dataclass(frozen=True)
class LevelConfig:
    level: int
    categories: tuple[str, ...]
    confounders: tuple[str, ...]
    components: dict[str, tuple[str, ...]]
    noise_models: tuple[str, ...]
    methods: tuple[str, ...]
    vi_families: tuple[str, ...]
    compare_tool: bool
    masks: bool
    fixed_and_tied: bool
    max_shapelet_order: int
    budget: int
    max_turns: int
    truth: dict[str, Any]
    claims: tuple[str, ...]
    score_weights: dict[str, float]
    geometry: Geometry


@dataclass(frozen=True)
class EnvConfig:
    image: dict[str, Any]
    observation: dict[str, Any]
    real_eval: dict[str, Any]
    splits: dict[str, tuple[int, int]]
    inference: dict[str, Any]
    budget: dict[str, Any]
    scoring: dict[str, Any]
    readiness: dict[str, float]
    staged: dict[str, float]
    category_tests: dict[str, int]
    detectability: dict[str, Any]
    levels: dict[int, LevelConfig] = field(default_factory=dict)

    def level(self, level: int) -> LevelConfig:
        if level not in self.levels:
            raise ValueError(f"level {level} does not exist; choose one of {sorted(self.levels)}")
        return self.levels[level]


def _build_level(level: int, raw: dict[str, Any], image: dict[str, Any]) -> LevelConfig:
    """`image` is the file's default grid; a level's own `image` block overrides any of its keys."""
    grid = {**image, **raw.get("image", {})}
    weights = raw["score_weights"]
    total = sum(weights.values())
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"level {level}: score_weights must sum to 1, got {total}")
    return LevelConfig(
        level=level,
        categories=tuple(raw["categories"]),
        confounders=tuple(raw.get("confounders", ())),
        components={k: tuple(v) for k, v in raw["components"].items()},
        noise_models=tuple(raw["noise_models"]),
        methods=tuple(raw["methods"]),
        vi_families=tuple(raw["vi_families"]),
        compare_tool=bool(raw["compare_tool"]),
        masks=bool(raw["masks"]),
        fixed_and_tied=bool(raw["fixed_and_tied"]),
        max_shapelet_order=int(raw.get("max_shapelet_order", 0)),
        budget=int(raw["budget"]),
        max_turns=int(raw["max_turns"]),
        truth=dict(raw["truth"]),
        claims=tuple(raw["claims"]),
        score_weights={k: float(v) for k, v in weights.items()},
        geometry=Geometry(int(grid["npix"]), float(grid["pixel_scale"]), int(grid["supersampling"])),
    )


def load_config(path: str | os.PathLike | None = None) -> EnvConfig:
    path = Path(path or os.environ.get("LENSENV_CONFIG") or DEFAULT_CONFIG_PATH)
    raw = yaml.safe_load(path.read_text())
    return EnvConfig(
        image=raw["image"],
        observation=raw["observation"],
        real_eval=raw["real_eval"],
        splits={k: (int(v[0]), int(v[1])) for k, v in raw["splits"].items()},
        inference=raw["inference"],
        budget=raw["budget"],
        scoring=raw["scoring"],
        readiness=raw["readiness"],
        staged=raw["staged"],
        category_tests=raw["category_tests"],
        detectability=raw["detectability"],
        levels={int(k): _build_level(int(k), v, raw["image"]) for k, v in raw["levels"].items()},
    )


@functools.lru_cache(maxsize=1)
def get_config() -> EnvConfig:
    return load_config()


def levels_with_category(category: str) -> list[int]:
    cfg = get_config()
    return [lv for lv, lc in sorted(cfg.levels.items()) if category in lc.categories]
