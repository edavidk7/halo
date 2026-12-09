"""Runner-side (needs JAX): every task's true model is reachable by the DSL it is modeled in."""

import pytest

pytest.importorskip("jax")

from lensenv.baselines import ORACLE_STEPS  # noqa: E402
from lensenv.dsl import validate_spec  # noqa: E402
from lensenv.feature_specs import spec_from_truth  # noqa: E402
from lensenv.levels import get_config  # noqa: E402
from lensenv.tasks import build_task  # noqa: E402
from lensenv.truth import accept_all, episode_truths  # noqa: E402


@pytest.mark.parametrize("level", [1, 2, 3])
def test_true_parameters_lie_inside_the_dsl_bounds(level):
    lc = get_config().level(level)
    for split in ("train", "eval"):
        for truth in episode_truths(level, 30, split, accept=accept_all):
            task = build_task(truth)
            spec = spec_from_truth(task.truth, shapelet_order=min(6, lc.max_shapelet_order or 1))
            spec["inference"] = {"steps": ORACLE_STEPS}
            validate_spec(spec, level, "MAP", grid=task.geometry)  # raises naming any parameter out of bounds
