import numpy as np
import pytest

from lensenv.components import build_layout
from lensenv.levels import get_config
from lensenv.truth import accept_all, episode_truths, moffat_psf, sample_flags, sample_pair, sample_truth

FEATURE_PATH_HINTS = {
    "A": ("mass.0.e1", "mass.0.e2"),
    "E": ("mass.0.gamma",),
}


def _shared_params(t):
    return {k: v for k, v in t.params.items()}


@pytest.mark.parametrize("level,category", [(lv, c) for lv, lc in get_config().levels.items() for c in lc.categories])
def test_pairs_differ_only_in_their_feature(level, category):
    on, off = sample_pair(level, category, seed=11, accept=accept_all)
    assert on.flags[category] and not off.flags[category]
    assert {k: v for k, v in on.flags.items() if k != category} == {k: v for k, v in off.flags.items() if k != category}
    assert on.noise_seeds == off.noise_seeds
    assert on.noise_true == off.noise_true
    assert np.array_equal(on.psf, off.psf)
    common = set(on.params) & set(off.params)
    for path in common:
        if category in ("A", "E") and path.startswith("mass.0."):
            continue  # the main profile itself is the feature
        assert on.params[path] == off.params[path], path
    if category == "C":
        assert on.noise_stated != off.noise_stated and off.noise_stated == off.noise_true
    else:
        assert on.noise_stated == off.noise_stated
    assert on.params["mass.0.theta_E"] == off.params["mass.0.theta_E"]


def test_feature_structures():
    on, off = sample_pair(1, "D", seed=3, accept=accept_all)
    assert [c["type"] for c in on.spec["mass"]] == ["SIS", "SUBHALO"] and off.spec["mass"] == [{"type": "SIS"}]
    on, off = sample_pair(3, "H", seed=3, accept=accept_all)
    assert sum(c["type"] == "MULTIPOLE" for c in on.spec["mass"]) == 2
    on, off = sample_pair(2, "G", seed=3, accept=accept_all)
    assert [c["type"] for c in on.spec["source"]] == ["SERSIC", "GAUSSIAN", "GAUSSIAN", "GAUSSIAN"]


def test_truth_params_cover_layout_and_subhalo_sits_on_the_arc():
    t = sample_truth(1, ["A", "B", "C", "D"], seed=5, flags={"A": True, "B": True, "C": False, "D": True})
    assert set(build_layout(t.spec).paths()) <= set(t.params)
    (sx, sy), = t.subhalo_positions()
    r = np.hypot(sx - t.params["mass.0.center_x"], sy - t.params["mass.0.center_y"])
    assert 0.9 * t.theta_E < r < 1.35 * t.theta_E


def test_seed_splits_are_disjoint_and_enforced():
    lo_eval = get_config().splits["eval"][0]
    with pytest.raises(ValueError, match="eval range"):
        sample_truth(1, ["A"], seed=5, split="eval")
    with pytest.raises(ValueError, match="train range"):
        sample_truth(1, ["A"], seed=lo_eval, split="train")
    sample_truth(1, ["A"], seed=lo_eval, split="eval")


def test_salt_hides_truth_from_seed(monkeypatch):
    a = sample_truth(1, ["A"], seed=9).params["mass.0.theta_E"]
    monkeypatch.setenv("LENSENV_TRUTH_SALT", "another-secret")
    b = sample_truth(1, ["A"], seed=9).params["mass.0.theta_E"]
    assert a != b


def test_categories_outside_level_rejected():
    with pytest.raises(ValueError, match="not part of level 1"):
        sample_flags(1, ["E"], 0)


def test_flags_roughly_balanced():
    on = sum(sample_flags(1, ["A", "B", "C", "D"], s)[0]["D"] for s in range(400))
    assert 150 < on < 250


def test_episode_set_is_balanced_per_category_and_has_confounders():
    level = 2
    truths = episode_truths(level, 32, accept=accept_all)
    lc = get_config().level(level)
    for c in lc.categories:
        vals = [t.flags[c] for t in truths]
        assert any(vals) and not all(vals), c
    assert any(t.confounder == "clumpy_source_no_subhalo" for t in truths)
    assert any(t.confounder == "wrong_noise_simple" for t in truths)
    conf = next(t for t in truths if t.confounder == "clumpy_source_no_subhalo")
    assert conf.flags["G"] and not conf.flags["D"]
    assert len({t.task_id for t in truths}) == len(truths)


def test_no_two_eval_episodes_share_draws():
    truths = episode_truths(2, 32, accept=accept_all)
    assert len({t.seed for t in truths}) == len(truths)
    assert len({t.noise_seeds["data"] for t in truths}) == len(truths)
    assert len({round(t.theta_E, 9) for t in truths}) == len(truths)


def test_level3_truth_has_realistic_psf_and_correlated_noise():
    t = sample_truth(3, ["A"], seed=1)
    assert t.psf.shape == (25, 25) and t.noise_kernel is not None  # 1.2" Moffat stamp at 0.05"/px
    assert abs(t.psf.sum() - 1) < 1e-9 and not np.allclose(t.psf, t.psf.T)


def test_pairs_never_carry_an_unlabeled_confounder_pattern():
    lc = get_config().level(2)
    hit = 0
    for seed in range(200):
        _, confounder = sample_flags(2, lc.categories, seed)
        if confounder is None:
            continue
        hit += 1
        plain, _ = sample_flags(2, lc.categories, seed, with_confounder=False)
        on, off = sample_pair(2, "D", seed, categories=lc.categories, accept=accept_all)
        assert on.confounder is None and off.confounder is None
        assert all(off.flags[c] == v for c, v in plain.items() if c != "D")
    assert hit > 20


@pytest.mark.parametrize("level", [1, 2, 3])
def test_noise_mismatch_kinds_follow_the_level(level):
    kinds = {sample_pair(level, "C", seed, accept=accept_all)[0].noise_kind for seed in range(60)}
    allowed = set(get_config().level(level).truth["noise_mismatch"])
    assert kinds == allowed, (kinds, allowed)
    if level == 1:
        assert kinds == {"rms"}


def test_exposure_puts_the_configured_poisson_share_at_the_arc_peak():
    t = sample_truth(2, ["C"], seed=4)
    rms, exposure = t.noise_true["bkg_rms"], t.noise_true["exposure"]
    peak = t.arc_peak_snr * rms * np.sqrt(1 + t.poisson_share)
    assert (peak / exposure) / rms**2 == pytest.approx(t.poisson_share)
    assert peak / np.sqrt(rms**2 + peak / exposure) == pytest.approx(t.arc_peak_snr)
    lo, hi = get_config().level(2).truth["poisson_share"]
    assert lo <= t.poisson_share <= hi


def test_moffat_wing_offset_is_in_arcsec():
    def centroid_arcsec(scale, size):
        k = moffat_psf(0.15, 3.0, 0.0, 0.0, 0.3, (0.12, 0.0), pixel_scale=scale, size=size)
        x = np.arange(size) - (size - 1) / 2
        return float(np.sum(k.sum(axis=0) * x)) * scale
    assert centroid_arcsec(0.05, 41) == pytest.approx(centroid_arcsec(0.08, 25), rel=0.03)


def test_a_redraw_keeps_the_flags_and_changes_the_system():
    first = sample_truth(3, ["E"], seed=5, flags={"E": True})
    again = sample_truth(3, ["E"], seed=5, flags={"E": True}, attempt=2)
    assert again.flags == first.flags and again.attempt == 2
    assert again.params["mass.0.gamma"] != first.params["mass.0.gamma"]
    assert again.task_id != first.task_id
    assert sample_truth(3, ["E"], seed=5, flags={"E": True}, attempt=0).task_id == first.task_id


def test_pairs_and_episode_sets_are_redrawn_until_accepted():
    def late(truth):  # stands in for detectability: reject a labelled slope's first two draws
        return not truth.flags["E"] or truth.attempt >= 2

    on, off = sample_pair(3, "E", seed=7, accept=late)
    assert on.attempt == off.attempt == 2  # the pair is redrawn together, so it still differs only in E
    assert on.params["mass.0.theta_E"] == off.params["mass.0.theta_E"]
    for t in episode_truths(3, 16, accept=late):
        assert t.attempt == (2 if t.flags["E"] else 0)


def test_a_draw_never_accepted_raises():
    with pytest.raises(RuntimeError, match="was accepted"):
        sample_pair(3, "E", seed=7, accept=lambda t: not t.flags["E"])
