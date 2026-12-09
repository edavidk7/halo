import numpy as np
import pytest

from lensenv.components import AMP_HIGH, AMP_LOW, REFERENCE_PIXEL_AREA, build_layout
from lensenv.diagnostics import compute_diagnostics
from lensenv.dsl import validate_spec
from lensenv.geometry import pixel_coordinates
from lensenv.inits import INIT_AMP_RANGE
from lensenv.levels import get_config
from lensenv.problem import bound_side, build_problem, resolve_init

NPIX, SCALE = 64, 0.08


def numpy_to_theta(z, p):
    """Reference implementation of inference.to_theta, to check the arrays build_problem makes."""
    s = 1 / (1 + np.exp(-z))
    lin = p["low"] + (p["high"] - p["low"]) * s
    logv = np.exp(p["log_low"] + (p["log_high"] - p["log_low"]) * s)
    raw = np.where(p["is_real"] > 0, z, np.where(p["is_log"] > 0, logv, lin))
    theta = np.where(p["free"] > 0, raw, p["fixed_value"])
    return theta[p["tie_index"]]


def problem_for(spec, init_over=None):
    spec = validate_spec(spec, 3)
    init = resolve_init(spec, init_over or {})
    p = build_problem(spec, init, np.zeros((NPIX, NPIX)), np.ones((3, 3)) / 9, np.ones((NPIX, NPIX)),
                      {"bkg_rms": 1.0, "exposure": 10.0}, SCALE, 50.0)
    return spec, init, p


def test_init_roundtrips_through_the_transform():
    spec, init, p = problem_for({"mass": [{"type": "SIE"}, {"type": "SUBHALO"}], "source": [{"type": "SERSIC"},
                                 {"type": "SHAPELETS", "n_max": 2}], "init": {"mass.1.center_x": 1.1}})
    theta = numpy_to_theta(p["z_init"], p)
    layout = build_layout(spec)
    assert theta[layout.entry("mass.1.center_x").offset] == pytest.approx(1.1, rel=1e-6)
    assert theta[layout.entry("source.0.amp").offset] == pytest.approx(10.0 * REFERENCE_PIXEL_AREA, rel=1e-6)
    e = layout.entry("source.1.amps")
    assert e.size == 6 and np.all(p["is_real"][e.offset:e.offset + 6] == 1)
    assert np.all(p["prior_sigma"][e.offset:e.offset + 6] == 50.0)


def test_fixed_tied_noise_and_uniform_prior_arrays():
    spec, _, p = problem_for({
        "mass": [{"type": "SIE"}], "lens_light": [{"type": "SERSIC"}], "source": [{"type": "SERSIC"}],
        "fixed": {"mass.0.center_y": 0.05}, "tied": {"lens_light.0.center_x": "mass.0.center_x"},
        "priors": {"mass.0.theta_E": {"dist": "uniform", "low": 1.0, "high": 1.4},
                   "mass.0.e1": {"dist": "normal", "mu": 0.1, "sigma": 0.05}},
        "init": {"mass.0.center_x": 0.2}})
    layout = build_layout(spec)
    off = {path: layout.entry(path).offset for path in layout.paths()}
    assert p["free"][off["mass.0.center_y"]] == 0 and p["fixed_value"][off["mass.0.center_y"]] == 0.05
    assert p["free"][off["lens_light.0.center_x"]] == 0
    assert p["tie_index"][off["lens_light.0.center_x"]] == off["mass.0.center_x"]
    assert p["free"][off["noise.log_bkg_scale"]] == 0  # stated noise: scales fixed at 0
    assert (p["low"][off["mass.0.theta_E"]], p["high"][off["mass.0.theta_E"]]) == (1.0, 1.4)
    assert p["prior_kind"][off["mass.0.e1"]] == 1 and p["prior_mu"][off["mass.0.e1"]] == 0.1
    theta = numpy_to_theta(p["z_init"], p)
    assert theta[off["lens_light.0.center_x"]] == pytest.approx(0.2, rel=1e-6)
    assert theta[off["mass.0.center_y"]] == 0.05
    assert 1.0 < theta[off["mass.0.theta_E"]] < 1.4  # default init 1.2 inside the narrowed prior


def _diag(data, model, var=None, theta_e=1.2):
    var = np.ones_like(data) if var is None else var
    return compute_diagnostics(data, model, var, var, np.ones_like(data), np.ones_like(data), SCALE, theta_e,
                               (0.0, 0.0), 10, -0.5 * np.sum((data - model) ** 2), 1.0)


def test_pure_noise_residuals_look_clean():
    rng = np.random.default_rng(0)
    model = np.zeros((NPIX, NPIX))
    d, _ = _diag(rng.normal(size=model.shape), model)
    assert 0.9 < d["chi2_reduced"]["overall"] < 1.1
    assert all(abs(p["significance"]) < 4.5 for p in d["residual_peaks"])
    assert all(h["significance"] < 4 for h in d["ring_harmonics"].values())


def test_quadrupole_on_ring_is_detected_with_its_angle():
    rng = np.random.default_rng(1)
    x, y = pixel_coordinates(NPIX, SCALE)
    r, phi = np.hypot(x, y), np.arctan2(y, x)
    pattern = 1.5 * np.cos(2 * (phi - np.radians(30))) * np.exp(-0.5 * ((r - 1.2) / 0.2) ** 2)
    d, _ = _diag(rng.normal(size=x.shape) + pattern, np.zeros_like(x))
    m2 = d["ring_harmonics"]["m2"]
    assert m2["significance"] > 8 and abs(m2["angle_deg"] - 30) < 5
    assert d["ring_harmonics"]["m3"]["significance"] < 4


def test_localized_blob_is_the_top_peak():
    rng = np.random.default_rng(2)
    x, y = pixel_coordinates(NPIX, SCALE)
    blob = 4.0 * np.exp(-0.5 * ((x - 0.9) ** 2 + (y + 0.7) ** 2) / 0.12**2)
    d, _ = _diag(rng.normal(size=x.shape) + blob, np.zeros_like(x))
    top = d["residual_peaks"][0]
    assert abs(top["x"] - 0.9) < 0.1 and abs(top["y"] + 0.7) < 0.1 and top["region"] == "ring_lower_right"


def test_wrong_rms_scales_chi2_and_coherent_residuals_are_flagged():
    rng = np.random.default_rng(3)
    noise = 1.6 * rng.normal(size=(NPIX, NPIX))
    model = np.zeros((NPIX, NPIX))
    d, _ = _diag(noise, model)
    assert d["chi2_reduced"]["under_stated_noise"] == pytest.approx(2.56, rel=0.1)
    x, y = pixel_coordinates(NPIX, SCALE)
    arc_model = 10 * np.exp(-0.5 * ((np.hypot(x, y) - 1.2) / 0.15) ** 2)
    smooth = 2 * np.cos(3 * x) * np.cos(3 * y)
    clean, _ = _diag(arc_model + rng.normal(size=x.shape), arc_model)
    coherent, _ = _diag(arc_model + rng.normal(size=x.shape) + smooth, arc_model)
    assert abs(clean["arc_residual_coherence"]) < 0.1 and coherent["arc_residual_coherence"] > 0.3


def test_amplitude_bounds_match_the_old_per_arcsec2_range_at_level_1():
    area = get_config().level(1).geometry.pixel_scale ** 2
    assert (AMP_LOW / area, AMP_HIGH / area) == pytest.approx((0.01, 1e4))
    assert (INIT_AMP_RANGE[0] / area, INIT_AMP_RANGE[1] / area) == pytest.approx((0.02, 5e3))


def test_restarts_begin_from_the_default_init_not_the_agents():
    spec = validate_spec({"mass": [{"type": "SIE"}], "source": [{"type": "SERSIC"}],
                          "init": {"mass.0.center_x": -0.4}}, 3)
    init = resolve_init(spec, {})
    default = resolve_init({**spec, "init": {}}, {})
    p = build_problem(spec, init, np.zeros((NPIX, NPIX)), np.ones((3, 3)) / 9, np.ones((NPIX, NPIX)),
                      {"bkg_rms": 1.0, "exposure": 10.0}, SCALE, 50.0, default_init=default)
    i = build_layout(spec).entry("mass.0.center_x").offset
    assert numpy_to_theta(p["z_init"], p)[i] == pytest.approx(-0.4)
    assert numpy_to_theta(p["z_default"], p)[i] == pytest.approx(0.0, abs=1e-9)
    _, _, plain = problem_for({"mass": [{"type": "SIE"}], "source": [{"type": "SERSIC"}]})
    assert np.array_equal(plain["z_default"], plain["z_init"])


def test_bound_side_flags_a_parameter_pinned_at_its_range_edge():
    spec, _, p = problem_for({"mass": [{"type": "SIS"}], "source": [{"type": "SERSIC"}], "noise": {"model": "free"}})
    i = build_layout(spec).entry("noise.log_exposure_scale").offset
    assert bound_side(-2.49, p, i) == "low" and bound_side(2.49, p, i) == "high" and bound_side(-1.6, p, i) is None
    amp = build_layout(spec).entry("source.0.amp").offset
    assert bound_side(float(p["low"][amp]) * 1.01, p, amp) == "low"


def test_free_light_amplitudes_are_solved_unless_fixed_or_tied():
    spec = validate_spec({"mass": [{"type": "SIS"}], "lens_light": [{"type": "SERSIC"}, {"type": "SERSIC"}],
                          "source": [{"type": "SERSIC"}, {"type": "SHAPELETS", "n_max": 2}],
                          "fixed": {"source.0.amp": 0.5}, "tied": {"lens_light.1.amp": "lens_light.0.amp"}}, 3)
    layout = build_layout(spec)
    p = build_problem(spec, resolve_init(spec, {}), np.zeros((NPIX, NPIX)), np.ones((3, 3)) / 9,
                      np.ones((NPIX, NPIX)), {"bkg_rms": 1.0, "exposure": 10.0}, SCALE, 50.0)
    solved = {e.path for e in layout.entries if p["linear"][e.offset] > 0}
    assert solved == {"source.1.amps"}  # fixed, tied and tie-target amplitudes stay with the optimizer
    shapelets = layout.entry("source.1.amps")
    assert p["linear"][shapelets.offset:shapelets.offset + shapelets.size].sum() == shapelets.size
    assert set(layout.amplitude_slots) == {i for e in layout.entries if e.pdef.name in ("amp", "amps")
                                           for i in range(e.offset, e.offset + e.size)}
    off = build_problem(spec, resolve_init(spec, {}), np.zeros((NPIX, NPIX)), np.ones((3, 3)) / 9,
                        np.ones((NPIX, NPIX)), {"bkg_rms": 1.0, "exposure": 10.0}, SCALE, 50.0, solve_linear=False)
    assert not off["linear"].any()
