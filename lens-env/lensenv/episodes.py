"""Episode draws for training, evaluation and the readiness test. A system labelled with a detectability-gated
feature is redrawn until the feature is detectable, so the correct and the incorrect model of every episode can be
told apart from its data."""

from __future__ import annotations

from dataclasses import replace

from lensenv.dsl import fill_defaults
from lensenv.feature_specs import counterfactual_shapelet_order, counterfactual_specs
from lensenv.levels import get_config
from lensenv.session import EpisodeSession
from lensenv.tasks import Task, build_task
from lensenv.truth import TruthModel, draw_truth, sample_pair

verdicts: dict[str, bool] = {}  # task_id -> is_detectable, so redrawn episode sets refit nothing


def expected_delta_bic(truth: TruthModel, category: str) -> float:
    """BIC of the model without `category`'s feature minus the model with it, both fitted from the true values to
    the truth's noiseless image under its stated noise: the evidence the feature leaves before noise."""
    cfg = get_config()
    task = build_task(truth)
    session = EpisodeSession(replace(task, data=task.noiseless), visual=False)
    steps = cfg.detectability["fit_steps"]
    specs = counterfactual_specs(category, truth, counterfactual_shapelet_order(cfg.level(truth.level)))
    with_bic, without_bic = (session.run_normalized(fill_defaults({**spec, "inference": {"steps": steps}}),
                                                    "MAP").summary["bic"] for spec in specs)
    return without_bic - with_bic


def is_detectable(truth: TruthModel) -> bool:
    """Whether every gated feature the truth carries reaches the configured expected BIC."""
    cfg = get_config().detectability
    gated = [c for c in cfg["categories"] if truth.flags[c]]
    if gated and truth.task_id not in verdicts:
        verdicts[truth.task_id] = all(expected_delta_bic(truth, c) >= cfg["min_delta_bic"] for c in gated)
    return verdicts.get(truth.task_id, True)


def make_task(level: int, categories: list[str] | None = None, seed: int = 0, split: str = "train") -> Task:
    """One task at `level` with feature flags sampled for `categories` (default: all of the level's)."""
    cats = categories or list(get_config().level(level).categories)
    return build_task(draw_truth(level, cats, seed, split, is_detectable))


def make_counterfactual_pair(level: int, category: str, seed: int, categories: list[str] | None = None,
                             split: str = "train") -> tuple[Task, Task]:
    """Two tasks sharing the seed and every other draw: `category`'s feature on, then off."""
    on, off = sample_pair(level, category, seed, categories, split, accept=is_detectable)
    return build_task(on), build_task(off)
