import math

import numpy as np
import pytest

from lensenv.claims import ClaimsError, validate_claims
from lensenv.levels import get_config
from lensenv.scoring import category_breakdown, claim_results, gaussian_crps, score_episode, truth_claims

FLAGS = {"A": True, "B": False, "C": False, "D": True, "E": False, "F": False, "G": False, "H": False}
TRUTH = {
    "flags": FLAGS, "mass_family": "SIE", "theta_E": 1.2, "subhalo_positions": [[0.9, 0.7]],
    "shear": [0.0, 0.0], "source_position": [0.1, -0.05], "kappa_profile": np.linspace(1.0, 0.3, 11).tolist(),
    "calibration_truth": {"theta_E": 1.2, "gamma1": 0.0, "gamma2": 0.0, "source_x": 0.1, "source_y": -0.05},
}


def submission(**over):
    sub = {
        "claims": {"mass_family": "SIE", "external_shear": False, "subhalo": True, "subhalo_position": [0.95, 0.68],
                   "noise_as_given": True, "lens_light": False, "source_complex": False, "model_adequate": True},
        "theta_E": 1.2, "shear": [0.0, 0.0], "source_position": [0.1, -0.05],
        "kappa_profile": list(TRUTH["kappa_profile"]),
        "posterior": {"theta_E": [1.2, 0.01], "gamma1": [0.0, 0.01], "gamma2": [0.0, 0.01],
                      "source_x": [0.1, 0.01], "source_y": [-0.05, 0.01]},
        "heldout": {"loglik_fit": -100.0, "loglik_truth": -100.0, "n_pix": 4096},
    }
    sub.update(over)
    return sub


def test_crps_matches_closed_form():
    assert gaussian_crps(0.0, 1.0, 0.0) == pytest.approx((math.sqrt(2) - 1) / math.sqrt(math.pi), rel=1e-6)
    assert gaussian_crps(0.0, 1e-9, 0.5) == pytest.approx(0.5, abs=1e-3)  # a point mass costs |error|


def test_perfect_level1_submission_scores_near_one():
    r = score_episode(1, TRUTH, submission(), unused_fraction=0.5)
    assert r["components"]["claims"] == 1.0 and r["components"]["theta_e"] == 1.0
    w = get_config().scoring["unused_budget_weight"]
    assert r["score"] == pytest.approx((1 - w) + w * 0.5)


def test_unused_budget_only_breaks_ties():
    hi = score_episode(1, TRUTH, submission(), unused_fraction=1.0)["score"]
    lo = score_episode(1, TRUTH, submission(), unused_fraction=0.0)["score"]
    one_wrong = submission(claims={**submission()["claims"], "external_shear": True})
    assert hi - lo == pytest.approx(get_config().scoring["unused_budget_weight"])
    assert score_episode(1, TRUTH, one_wrong, 1.0)["score"] < lo


def test_subhalo_claim_needs_position_within_tolerance():
    far = submission(claims={**submission()["claims"], "subhalo_position": [-0.9, -0.7]})
    assert claim_results(1, far["claims"], TRUTH)["subhalo"] is False
    assert claim_results(1, submission()["claims"], TRUTH)["subhalo"] is True


def test_theta_e_error_decays():
    tol = get_config().scoring["theta_e_tolerance"]
    r = score_episode(1, TRUTH, submission(theta_E=1.2 + tol), 0.0)
    assert r["components"]["theta_e"] == pytest.approx(math.exp(-1))


def test_level2_components_respond_to_errors():
    good = score_episode(2, TRUTH, submission(), 0.0)
    assert all(v == pytest.approx(1.0, abs=0.05) or k == "calibration" for k, v in good["components"].items())
    bad = score_episode(2, TRUTH, submission(
        kappa_profile=(np.asarray(TRUTH["kappa_profile"]) + 0.1).tolist(), shear=[0.05, 0.0],
        source_position=[0.3, 0.0], heldout={"loglik_fit": -300.0, "loglik_truth": -100.0, "n_pix": 4096}), 0.0)
    for k in ("kappa", "shear", "source_position", "predictive"):
        assert bad["components"][k] < 0.5 * good["components"][k], k


def test_calibration_prefers_honest_uncertainty():
    truth_off = {**TRUTH, "calibration_truth": {**TRUTH["calibration_truth"], "theta_E": 1.23}}
    overconfident = submission(posterior={**submission()["posterior"], "theta_E": [1.2, 0.0005]})
    honest = submission(posterior={**submission()["posterior"], "theta_E": [1.2, 0.03]})
    assert score_episode(2, truth_off, honest, 0)["components"]["calibration"] > \
        score_episode(2, truth_off, overconfident, 0)["components"]["calibration"]


def test_predictive_better_than_truth_is_capped():
    r = score_episode(2, TRUTH, submission(heldout={"loglik_fit": -90.0, "loglik_truth": -100.0, "n_pix": 4096}), 0)
    assert r["components"]["predictive"] == 1.0


def test_missing_submission_scores_zero():
    r = score_episode(3, TRUTH, None, 1.0)
    assert r["score"] == 0.0 and not r["submitted"]


def test_weights_sum_to_one_and_scores_bounded():
    for level, lc in get_config().levels.items():
        assert sum(lc.score_weights.values()) == pytest.approx(1.0)
        r = score_episode(level, TRUTH, submission(), 1.0)
        assert 0.0 <= r["score"] <= 1.0


def test_truth_claims_and_breakdown():
    tc = truth_claims({**FLAGS, "C": True, "H": True}, "EPL")
    assert tc["noise_as_given"] is False and tc["model_adequate"] is False and tc["mass_family"] == "EPL"
    res = claim_results(1, submission()["claims"], TRUTH)
    assert category_breakdown(1, res, FLAGS) == {"A": True, "B": True, "C": True, "D": True}


def test_claims_validation_messages():
    with pytest.raises(ClaimsError) as info:
        validate_claims({"mass_family": "EPL", "external_shear": "yes", "subhalo": True}, 1)
    text = str(info.value)
    assert "['SIS', 'SIE']" in text and "true or false" in text and "subhalo_position" in text
    assert "noise_as_given: missing" in text
    ok = validate_claims({"mass_family": "SIS", "external_shear": False, "subhalo": False,
                          "noise_as_given": True}, 1)
    assert ok["subhalo_position"] is None
