"""Runner-side (needs JAX): the detectability check separates a slope the data show from one they hide, readiness
pairs carry only detectable features, and a system without a gated feature is accepted without a fit."""

import pytest

pytest.importorskip("jax")

from lensenv.category_tests import _pair_truths  # noqa: E402
from lensenv.episodes import expected_delta_bic, is_detectable, verdicts  # noqa: E402
from lensenv.levels import get_config  # noqa: E402
from lensenv.truth import accept_all, sample_pair  # noqa: E402

HIDDEN, SHOWN = 900_300, 900_314  # level-3 slope pairs whose noisy readiness fits gave delta BIC -9 and +406


def test_expected_delta_bic_separates_a_shown_slope_from_a_hidden_one():
    hidden, _ = sample_pair(3, "E", HIDDEN, split="train", accept=accept_all)
    shown, _ = sample_pair(3, "E", SHOWN, split="train", accept=accept_all)
    bar = get_config().detectability["min_delta_bic"]
    assert expected_delta_bic(hidden, "E") < bar < expected_delta_bic(shown, "E")


def test_readiness_pairs_carry_only_detectable_features():
    on, off = _pair_truths(3, "E", HIDDEN)
    assert on.attempt >= 1 and on.attempt == off.attempt  # redrawn together: still a counterfactual pair
    assert on.flags["E"] and not off.flags["E"] and is_detectable(on)


def test_a_system_without_a_gated_feature_is_accepted_without_a_fit():
    _, off = sample_pair(3, "E", HIDDEN, split="train", accept=accept_all)
    before = dict(verdicts)
    assert is_detectable(off)
    assert verdicts == before
