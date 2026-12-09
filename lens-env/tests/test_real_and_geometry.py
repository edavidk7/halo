import json

import numpy as np
import pytest

from lensenv.dsl import SpecError, validate_spec
from lensenv.geometry import Geometry
from lensenv.levels import get_config
from lensenv.problem import build_problem, noise_map, resolve_init
from lensenv.real_systems import anonymous_id, find_system, load_system
from lensenv.scoring import score_real
from lensenv.truth import sample_truth

SPEC = {"mass": [{"type": "SIE"}], "source": [{"type": "SERSIC"}]}


def test_levels_carry_their_own_grid():
    cfg = get_config()
    assert cfg.level(1).geometry == Geometry(64, 0.08, 2)
    assert cfg.level(2).geometry == Geometry(128, 0.05, 2) == cfg.level(3).geometry


def test_psf_stamps_keep_their_angular_size():
    assert sample_truth(1, ["A"], seed=1).psf.shape == (11, 11)  # level 1 data unchanged by the grid refactor
    assert sample_truth(2, ["A"], seed=1).psf.shape == (19, 19)
    assert sample_truth(3, ["A"], seed=1).psf.shape == (25, 25)


def test_noise_maps_and_data_mask_reach_the_problem():
    spec = validate_spec(SPEC, 1)
    data = np.zeros((64, 64))
    rms = np.full((64, 64), 2.0)
    data_mask = np.ones((64, 64))
    data_mask[:5, :5] = 0
    p = build_problem(spec, resolve_init(spec, {}), data, np.ones((3, 3)) / 9, np.ones((64, 64)),
                      {"bkg_rms": rms, "exposure": 10.0}, 0.08, 50.0, data_mask)
    assert p["bkg_rms"].shape == p["exposure"].shape == (64, 64)
    assert np.all(p["exposure"] == 10.0) and np.all(p["bkg_rms"] == 2.0)
    assert p["mask"][:5, :5].sum() == 0 and p["mask"].sum() == 64 * 64 - 25
    with pytest.raises(ValueError, match="does not match"):
        noise_map(np.ones((10, 10)), (64, 64))


def test_mask_is_checked_against_the_task_grid():
    spec = {"mass": [{"type": "SIE"}], "source": [{"type": "SERSIC"}],
            "mask": {"exclude_circles": [{"x": 0.0, "y": 0.0, "r": 1.9}]}}
    validate_spec(spec, 3)  # 6.4" field: the circle leaves enough
    with pytest.raises(SpecError, match="at least 50%"):
        validate_spec(spec, 3, grid=Geometry(64, 0.05, 2))  # 3.2" field: it does not


def _write_system(tmp_path, **over):
    np.save(tmp_path / "img.npy", np.random.default_rng(0).normal(size=(40, 40)))
    np.save(tmp_path / "psf.npy", np.ones((5, 5)))
    np.save(tmp_path / "rms.npy", np.full((40, 40), 0.5))
    m = {"name": "SDSS J0000+0000", "image": "img.npy", "pixel_scale": 0.05, "psf": "psf.npy",
         "noise": {"background_rms": "rms.npy", "exposure_time": 1200.0},
         "reference": {"theta_E": 1.1, "theta_E_err": 0.01, "claims": {"external_shear": True}}, **over}
    path = tmp_path / "sys.json"
    path.write_text(json.dumps(m))
    return path


def test_real_system_loads_anonymized_with_maps(tmp_path):
    s = load_system(_write_system(tmp_path))
    assert s.anon_id == anonymous_id("SDSS J0000+0000") and "J0000" not in s.anon_id
    assert s.geometry == Geometry(40, 0.05, 2) and s.noise["bkg_rms"].shape == (40, 40)
    assert s.image.max() == pytest.approx(100.0) and s.psf.sum() == pytest.approx(1.0)
    raw = np.load(tmp_path / "img.npy")
    k = s.flux_scale
    assert np.allclose(s.image, raw * k) and np.allclose(s.noise["bkg_rms"], 0.5 * k)
    assert s.noise["exposure"] == pytest.approx(1200.0 / k)
    # the variance of the rescaled data is k^2 times the original for any model brightness
    model = 3.0
    assert (0.5 * k) ** 2 + model * k / (1200.0 / k) == pytest.approx(k**2 * (0.5**2 + model / 1200.0))


def test_real_system_rejects_non_finite_noise(tmp_path):
    rms = np.full((40, 40), 0.5)
    rms[0, 0] = np.nan
    np.save(tmp_path / "rms_nan.npy", rms)
    with pytest.raises(ValueError, match="finite and positive"):
        load_system(_write_system(tmp_path, noise={"background_rms": "rms_nan.npy", "exposure_time": 1.0}))


def test_real_system_rejects_bad_inputs(tmp_path):
    np.save(tmp_path / "psf_even.npy", np.ones((4, 4)))
    with pytest.raises(ValueError, match="odd side"):
        load_system(_write_system(tmp_path, psf="psf_even.npy"))
    np.save(tmp_path / "rms_bad.npy", np.full((30, 30), 0.5))
    with pytest.raises(ValueError, match="noise map bkg_rms"):
        load_system(_write_system(tmp_path, noise={"background_rms": "rms_bad.npy", "exposure_time": 1.0}))


def _real_sub(theta_e=1.1, shear=True, chi2=1.05, peak=2.0):
    return {"claims": {"external_shear": shear, "lens_light": False, "subhalo": False}, "theta_E": theta_e,
            "residuals": {"chi2_stated": chi2, "max_peak_significance": peak, "max_harmonic_significance": 1.0}}


def test_score_real_requires_every_check_and_only_reports_residuals():
    ref = {"theta_E": 1.1, "theta_E_err": 0.01, "claims": {"external_shear": True}}
    good = score_real(ref, _real_sub())
    assert good["modeled"] and good["score"] == 1.0
    assert set(good["checks"]) == {"theta_E", "claim_external_shear"}
    tol = good["components"]["theta_e_tolerance"]
    assert tol == pytest.approx(max(2 * 0.01, 0.02 * 1.1))
    for bad in (_real_sub(theta_e=1.1 + 1.5 * tol), _real_sub(shear=False)):
        r = score_real(ref, bad)
        assert not r["modeled"] and r["score"] == pytest.approx(0.5)
    noisy = score_real(ref, _real_sub(chi2=1.5, peak=12))
    assert noisy["modeled"] and noisy["residuals"]["max_peak_significance"] == 12
    numpy_sub = _real_sub(theta_e=np.float64(1.1), chi2=np.float64(1.0), peak=np.float64(0.0))
    json.dumps(score_real(ref, numpy_sub))  # numpy scalars from the diagnostics must not leak into the record
    assert score_real({**ref, "theta_E_err": None}, _real_sub())["modeled"]
    assert score_real(ref, None) == {"score": 0.0, "modeled": False, "checks": {}, "components": {}, "claims": {},
                                     "residuals": {}, "submitted": False}


def test_real_system_is_found_by_its_anonymous_id_only(tmp_path):
    path = _write_system(tmp_path)
    s = find_system(anonymous_id("SDSS J0000+0000"), tmp_path)
    assert s.name == "SDSS J0000+0000" and path.exists()
    with pytest.raises(KeyError, match="no real system"):
        find_system("SDSS J0000+0000", tmp_path)  # the catalog name is not an id
