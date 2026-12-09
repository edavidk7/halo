import json

import jsonschema
import pytest

from lensenv.dsl import EXAMPLE_SPEC, SpecError, count_free_params, spec_schema, validate_spec

L1_SPEC = {"mass": [{"type": "SIE"}, {"type": "SHEAR"}], "source": [{"type": "SERSIC"}]}


def errors_of(spec, level, method="MAP"):
    with pytest.raises(SpecError) as info:
        validate_spec(spec, level, method)
    return info.value.errors


@pytest.mark.parametrize("level", [None, 1, 2, 3])
def test_published_schema_is_a_valid_json_schema(level):
    schema = spec_schema(level)
    jsonschema.Draft202012Validator.check_schema(schema)
    json.dumps(schema)


def test_example_spec_validates_and_is_normalized():
    spec = validate_spec(EXAMPLE_SPEC, 1)
    assert spec["noise"] == {"model": "given"}
    assert spec["inference"]["steps"] == 1000 and spec["inference"]["vi_family"] == "mean_field"
    assert spec["fixed"] == {} and spec["tied"] == {}


def test_component_not_in_level_names_the_allowed_ones():
    errs = errors_of({"mass": [{"type": "EPL"}], "source": [{"type": "SERSIC"}]}, 1)
    assert any("EPL" in e and "SIS" in e and "SIE" in e and "level 1" in e for e in errs), errs


def test_unknown_param_path_suggests_the_right_one():
    spec = {**L1_SPEC, "init": {"mass.0.thetaE": 1.2}}
    errs = errors_of(spec, 1)
    assert any("'mass.0.theta_E'" in e for e in errs), errs


def test_init_outside_bounds_reports_interval():
    errs = errors_of({**L1_SPEC, "init": {"mass.0.theta_E": 9.0}}, 1)
    assert any("(0.3, 2.5)" in e for e in errs), errs


def test_two_main_mass_components_rejected_with_example():
    errs = errors_of({"mass": [{"type": "SIS"}, {"type": "SIE"}], "source": [{"type": "SERSIC"}]}, 1)
    assert any("exactly one main mass" in e and "Example" in e for e in errs), errs


def test_source_needs_sersic():
    errs = errors_of({"mass": [{"type": "SIE"}], "source": [{"type": "SHAPELETS", "n_max": 3}]}, 2)
    assert any("needs a SERSIC" in e for e in errs), errs


def test_shapelets_need_n_max_within_level_limit():
    errs = errors_of({"mass": [{"type": "SIE"}], "source": [{"type": "SERSIC"}, {"type": "SHAPELETS"}]}, 2)
    assert any("needs 'n_max'" in e for e in errs), errs
    errs = errors_of({"mass": [{"type": "SIE"}], "source": [{"type": "SERSIC"}, {"type": "SHAPELETS", "n_max": 30}]}, 2)
    assert any("exceeds the level-2 limit" in e for e in errs), errs


def test_fixed_and_masks_only_from_level_3():
    errs = errors_of({**L1_SPEC, "fixed": {"mass.0.center_x": 0.0}}, 1)
    assert any("level 3" in e for e in errs), errs
    errs = errors_of({**L1_SPEC, "mask": {"exclude_circles": [{"x": 0, "y": 0, "r": 0.2}]}}, 2)
    assert any("level 3" in e for e in errs), errs


def test_steps_must_be_multiple_of_chunk():
    errs = errors_of({**L1_SPEC, "inference": {"steps": 1234}}, 1)
    assert any("multiple of 50" in e for e in errs), errs


def test_uniform_prior_must_sit_inside_bounds():
    errs = errors_of({**L1_SPEC, "priors": {"mass.0.theta_E": {"dist": "uniform", "low": 0.1, "high": 1.0}}}, 1)
    assert any("inside the parameter bounds" in e for e in errs), errs
    errs = errors_of({**L1_SPEC, "priors": {"mass.0.theta_E": {"dist": "normal", "mu": 1.0}}}, 1)
    assert any("'dist': 'normal'" in e for e in errs), errs


def test_noise_params_need_free_noise():
    errs = errors_of({**L1_SPEC, "init": {"noise.log_bkg_scale": 0.1}}, 1)
    assert any("\"model\": \"free\"" in e for e in errs), errs
    validate_spec({**L1_SPEC, "noise": {"model": "free"}, "init": {"noise.log_bkg_scale": 0.1}}, 1)


def test_full_rank_needs_vi_and_level():
    errs = errors_of({**L1_SPEC, "inference": {"vi_family": "full_rank"}}, 1, "VI")
    assert any("full_rank" in e for e in errs), errs
    errs = errors_of({**L1_SPEC, "inference": {"vi_family": "full_rank"}}, 2, "MAP")
    assert any("only applies with method 'VI'" in e for e in errs), errs
    validate_spec({**L1_SPEC, "inference": {"vi_family": "full_rank"}}, 2, "VI")


def test_ties_and_fixed_at_level_3():
    base = {"mass": [{"type": "SIE"}], "lens_light": [{"type": "SERSIC"}], "source": [{"type": "SERSIC"}]}
    ok = validate_spec({**base, "tied": {"lens_light.0.center_x": "mass.0.center_x"},
                        "fixed": {"mass.0.center_y": 0.0}}, 3)
    assert count_free_params(ok) == 5 + 7 + 7 - 2
    errs = errors_of({**base, "tied": {"lens_light.0.R_sersic": "mass.0.theta_E"}}, 3)
    assert any("bounds differ" in e for e in errs), errs
    errs = errors_of({**base, "tied": {"mass.0.center_x": "mass.0.center_x"}}, 3)
    assert any("tied to itself" in e for e in errs), errs


def test_mask_must_keep_half_the_pixels():
    base = {"mass": [{"type": "SIE"}], "source": [{"type": "SERSIC"}]}
    errs = errors_of({**base, "mask": {"annulus": {"r_min": 0.0, "r_max": 0.5}}}, 3)
    assert any("at least 50%" in e for e in errs), errs
    validate_spec({**base, "mask": {"exclude_circles": [{"x": 0.0, "y": 0.0, "r": 0.3}]}}, 3)


def test_count_free_params():
    assert count_free_params(validate_spec(L1_SPEC, 1)) == 5 + 2 + 7
    assert count_free_params(validate_spec({**L1_SPEC, "noise": {"model": "free"}}, 1)) == 16
    s = validate_spec({"mass": [{"type": "SIE"}], "source": [{"type": "SERSIC"}, {"type": "SHAPELETS", "n_max": 3}]}, 2)
    assert count_free_params(s) == 5 + 7 + 3 + 10


def test_every_error_reported_at_once():
    errs = errors_of({"mass": [{"type": "SIS"}], "source": [{"type": "SERSIC"}],
                      "inference": {"steps": 7, "seed": -1}}, 1)
    assert len(errs) >= 2


def test_priors_that_would_be_ignored_are_rejected():
    base = {"mass": [{"type": "SIE"}], "lens_light": [{"type": "SERSIC"}], "source": [{"type": "SERSIC"}]}
    errs = errors_of({**base, "tied": {"lens_light.0.center_x": "mass.0.center_x"},
                      "priors": {"lens_light.0.center_x": {"dist": "normal", "mu": 0.0, "sigma": 0.1}}}, 3)
    assert any("fixed or tied" in e for e in errs), errs
    shp = {"mass": [{"type": "SIE"}], "source": [{"type": "SERSIC"}, {"type": "SHAPELETS", "n_max": 2}]}
    errs = errors_of({**shp, "priors": {"source.1.amps": {"dist": "uniform", "low": -5, "high": 5}}}, 2)
    assert any("only a normal prior" in e for e in errs), errs


def test_restarts_only_with_map_and_within_the_limit():
    spec = {**EXAMPLE_SPEC, "inference": {"restarts": 4}}
    assert validate_spec(spec, 1, "MAP")["inference"]["restarts"] == 4
    with pytest.raises(SpecError, match="restarts only apply with method 'MAP'"):
        validate_spec(spec, 1, "VI")
    with pytest.raises(SpecError):
        validate_spec({**EXAMPLE_SPEC, "inference": {"restarts": 9}}, 1, "MAP")
