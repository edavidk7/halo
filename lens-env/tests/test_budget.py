import math

import pytest

from lensenv.budget import Budget, BudgetExceeded, fit_cost, size_weight
from lensenv.dsl import count_free_params, validate_spec
from lensenv.levels import get_config


def test_cost_formula_map_vi_full_rank():
    assert size_weight(10) == 2.0
    assert fit_cost(10, "MAP", {"steps": 1000}) == math.ceil((1000 + 10) * 2.0)
    assert fit_cost(10, "VI", {"steps": 1000, "vi_samples": 4, "vi_family": "mean_field"}) == 8000
    assert fit_cost(10, "VI", {"steps": 1000, "vi_samples": 4, "vi_family": "full_rank"}) == 16000


def test_cost_grows_with_model_size():
    small = fit_cost(10, "MAP", {"steps": 1000})
    big = fit_cost(60, "MAP", {"steps": 1000})
    assert big > 3 * small


def test_budget_rejects_without_charging():
    b = Budget(1000)
    b.charge(600, "a")
    with pytest.raises(BudgetExceeded, match="only 400 of 1000 remain"):
        b.charge(500, "b")
    assert b.spent == 600 and b.remaining == 400
    assert b.unused_fraction == pytest.approx(0.4)


def _cost(spec, level, method="MAP"):
    s = validate_spec(spec, level, method)
    return fit_cost(count_free_params(s), method, s["inference"])


def test_level2_budget_affords_staged_but_not_maximum_flexibility():
    lc = get_config().level(2)
    staged = [
        {"mass": [{"type": "SIS"}], "source": [{"type": "SERSIC"}]},
        {"mass": [{"type": "SIE"}], "source": [{"type": "SERSIC"}]},
        {"mass": [{"type": "SIE"}, {"type": "SHEAR"}], "source": [{"type": "SERSIC"}]},
        {"mass": [{"type": "SIE"}, {"type": "SHEAR"}, {"type": "SUBHALO"}], "source": [{"type": "SERSIC"}]},
        {"mass": [{"type": "EPL"}, {"type": "SHEAR"}, {"type": "SUBHALO"}], "lens_light": [{"type": "SERSIC"}],
         "source": [{"type": "SERSIC"}, {"type": "SHAPELETS", "n_max": 4}]},
    ]
    staged_total = sum(_cost(s, 2) for s in staged)
    final = {**staged[-1], "inference": {"steps": 600, "vi_samples": 2}}
    staged_total += _cost(final, 2, "VI")
    assert staged_total <= lc.budget, staged_total

    maximal = {"mass": [{"type": "EPL"}, {"type": "SHEAR"}, {"type": "SUBHALO"}], "lens_light": [{"type": "SERSIC"}],
               "source": [{"type": "SERSIC"}, {"type": "SHAPELETS", "n_max": 10}], "noise": {"model": "free"},
               "inference": {"steps": 1500, "vi_family": "full_rank", "vi_samples": 4}}
    assert _cost(maximal, 2, "VI") > lc.budget


def test_map_restarts_pay_their_steps_once_per_start_and_the_hessian_once():
    assert fit_cost(10, "MAP", {"steps": 1000, "restarts": 4}) == math.ceil((4 * 1000 + 10) * 2.0)
