"""Runner-side (needs JAX): the readiness test's free-slope model contains its isothermal one, so at slope 2 it
renders the same image; any offset would charge E for a parameter the truth does not have."""

import numpy as np
import pytest

pytest.importorskip("jax")

from lensenv.category_tests import _pair_truths  # noqa: E402
from lensenv.components import build_layout  # noqa: E402
from lensenv.dsl import fill_defaults  # noqa: E402
from lensenv.feature_specs import spec_from_truth, spec_with_feature, spec_without_feature  # noqa: E402
from lensenv.inference import render_truth  # noqa: E402
from lensenv.physics.render import theta_vector  # noqa: E402
from lensenv.tasks import build_task  # noqa: E402


def test_round_lens_free_slope_model_at_slope_two_is_the_isothermal_model():
    on, off = _pair_truths(3, "E", 900_300)
    assert not on.flags["A"]
    task = build_task(off)
    base = spec_from_truth(on, False, 6)
    with_spec = fill_defaults(spec_with_feature("E", base, on))
    without_spec = fill_defaults(spec_without_feature("E", base, on))
    params = {**off.params, "mass.0.gamma": 2.0, **with_spec["fixed"]}
    images = []
    for spec in (with_spec, without_spec):
        layout = build_layout(spec)
        theta = theta_vector(layout, {k: v for k, v in params.items() if layout.has(k)})
        images.append(render_truth(spec, theta, task.psf, task.geometry))
    chi2 = float(np.sum(((images[0] - images[1]) / off.noise_stated["bkg_rms"]) ** 2))
    assert chi2 < 0.01
