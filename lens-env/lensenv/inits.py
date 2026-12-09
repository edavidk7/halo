"""Data-driven default initial values, used where neither the spec nor a reused fit gives one."""

from __future__ import annotations

from typing import Any

import numpy as np

from lensenv.components import AMP_HIGH, AMP_LOW, build_layout
from lensenv.geometry import pixel_coordinates

ARC_SIGMA = 5.0
CENTRAL_RADIUS = 0.6  # arcsec; inside it lens light dominates (true theta_E is 1.0-1.5")
SERSIC_SOURCE_PEAK_FACTOR = 10.0   # data peak ~ amp * e^{b_n}, diluted by the PSF
SERSIC_LENS_PEAK_FACTOR = 150.0
INIT_AMP_RANGE = (2 * AMP_LOW, AMP_HIGH / 2)  # keep a starting amplitude off the bounds


def ring_estimate(data: np.ndarray, bkg_rms: float, pixel_scale: float) -> dict[str, float]:
    """Flux-weighted radius of the bright pixels outside the centre, and where the brightest one sits."""
    npix = data.shape[0]
    x, y = pixel_coordinates(npix, pixel_scale)
    r = np.hypot(x, y)
    bright = (data > ARC_SIGMA * bkg_rms) & (r > CENTRAL_RADIUS)
    if bright.sum() < 5:
        return {"theta_E": 1.2, "peak_x": 1.2, "peak_y": 0.0, "peak_value": float(data.max())}
    w = data[bright]
    theta_e = float(np.clip(np.sum(w * r[bright]) / np.sum(w), 0.5, 2.2))
    masked = np.where(r > CENTRAL_RADIUS, data, -np.inf)
    j, i = np.unravel_index(np.argmax(masked), data.shape)
    return {"theta_E": theta_e, "peak_x": float(x[j, i]), "peak_y": float(y[j, i]), "peak_value": float(data[j, i])}


def default_init(spec: dict[str, Any], data: np.ndarray, bkg_rms: float, pixel_scale: float) -> dict[str, Any]:
    ring = ring_estimate(data, bkg_rms, pixel_scale)
    npix = data.shape[0]
    c = npix // 2
    central = float(np.mean(data[c - 1:c + 1, c - 1:c + 1]))
    out: dict[str, Any] = {}
    for e in build_layout(spec).entries:
        if e.section == "mass" and e.ctype in ("SIS", "SIE", "EPL") and e.pdef.name == "theta_E":
            out[e.path] = ring["theta_E"]
        elif e.ctype == "SUBHALO" and e.pdef.name == "center_x":
            out[e.path] = ring["peak_x"]
        elif e.ctype == "SUBHALO" and e.pdef.name == "center_y":
            out[e.path] = ring["peak_y"]
        elif e.section == "source" and e.ctype == "SERSIC" and e.pdef.name == "amp":
            out[e.path] = float(np.clip(ring["peak_value"] / SERSIC_SOURCE_PEAK_FACTOR, *INIT_AMP_RANGE))
        elif e.section == "lens_light" and e.pdef.name == "amp":
            out[e.path] = float(np.clip(max(central, bkg_rms) / SERSIC_LENS_PEAK_FACTOR, *INIT_AMP_RANGE))
    return out


def shapelet_prior_sigma(data: np.ndarray) -> float:
    """Scale of per-pixel shapelet coefficients that can reproduce the brightest arc pixel (basis peak
    ~ 1/(beta sqrt(pi)))."""
    return float(3.0 * max(float(np.max(data)), 1.0) * 0.15)
