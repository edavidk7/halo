"""Runner-side (needs JAX): the level-3 likelihood whitens the noise the simulator makes, in faint and bright
pixels alike, so a misstated exposure shows where the Poisson term dominates."""

import numpy as np
import pytest

pytest.importorskip("jax")

from lensenv.physics.noise import inverse_transfer, realize_noise, whiten_numpy  # noqa: E402

NPIX = 128
KERNEL = np.array([[0.04, 0.2, 0.04], [0.2, 1.0, 0.2], [0.04, 0.2, 0.04]])


def test_whitened_correlated_noise_has_unit_variance_in_faint_and_bright_pixels():
    model = np.zeros((NPIX, NPIX))
    model[:, NPIX // 2:] = 400.0  # a bright half where the Poisson term is 10x the background variance
    bkg_rms, exposure = 2.0, 10.0
    var = bkg_rms**2 + model / exposure
    inv = inverse_transfer(KERNEL, NPIX)
    z = np.concatenate([whiten_numpy(realize_noise(s, model, bkg_rms, exposure, KERNEL), inv) / np.sqrt(var)
                        for s in range(8)], axis=0)
    faint, bright = z[:, 4:NPIX // 2 - 4], z[:, NPIX // 2 + 4:-4]  # away from the step, where variance is flat
    assert np.var(faint) == pytest.approx(1.0, abs=0.03)
    assert np.var(bright) == pytest.approx(1.0, abs=0.03)
