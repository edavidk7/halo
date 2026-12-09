"""What a fit tells the agent about its residuals: reduced chi2 overall and per region, BIC, residual peaks,
ring harmonics, the radial residual pattern across the arcs, residual coherence and chi2 split by flux.

Pure numpy over the images a fit produces; no JAX.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from lensenv.geometry import pixel_coordinates

PEAK_THRESHOLD = 3.0
MAX_PEAKS = 5
RING_INNER, RING_OUTER = 0.6, 1.4  # in units of the fitted theta_E
CENTER_RADIUS = 0.4
HARMONICS = (1, 2, 3, 4)
SMOOTH_SIGMA = 0.08  # arcsec
RADIAL_EDGES = (0.6, 0.8, 0.95, 1.05, 1.2, 1.4)
ARC_MODEL_SIGMA = 3.0


def _whiten(residual: np.ndarray, inv_transfer: np.ndarray) -> np.ndarray:
    return np.real(np.fft.ifft2(np.fft.fft2(residual) * inv_transfer))


def _smooth_normalized(r: np.ndarray, pixel_scale: float) -> np.ndarray:
    """Gaussian-smoothed map rescaled so smoothed white unit noise has unit std (circular FFT)."""
    n = r.shape[0]
    k = np.fft.fftfreq(n)
    kx, ky = np.meshgrid(k, k)
    transfer = np.exp(-2 * (np.pi * SMOOTH_SIGMA / pixel_scale) ** 2 * (kx**2 + ky**2))
    sm = np.real(np.fft.ifft2(np.fft.fft2(r) * transfer))
    return sm / np.sqrt(np.mean(transfer**2))


def region_maps(npix: int, pixel_scale: float, theta_e: float, center: tuple[float, float]) -> dict[str, np.ndarray]:
    x, y = pixel_coordinates(npix, pixel_scale)
    dx, dy = x - center[0], y - center[1]
    r = np.hypot(dx, dy)
    ring = (r >= RING_INNER * theta_e) & (r <= RING_OUTER * theta_e)
    return {
        "center": r < CENTER_RADIUS * theta_e,
        "ring_upper_right": ring & (dx >= 0) & (dy >= 0),
        "ring_upper_left": ring & (dx < 0) & (dy >= 0),
        "ring_lower_left": ring & (dx < 0) & (dy < 0),
        "ring_lower_right": ring & (dx >= 0) & (dy < 0),
        "outskirts": r > RING_OUTER * theta_e,
    }


def _region_of(x: float, y: float, regions: dict[str, np.ndarray], xs: np.ndarray, ys: np.ndarray) -> str:
    j = int(np.argmin(np.abs(ys[:, 0] - y)))
    i = int(np.argmin(np.abs(xs[0, :] - x)))
    for name, m in regions.items():
        if m[j, i]:
            return name
    return "between_regions"


def _peaks(r: np.ndarray, mask: np.ndarray, xs, ys, regions, pixel_scale: float) -> list[dict[str, Any]]:
    sm = _smooth_normalized(r * mask, pixel_scale) * mask
    a = np.abs(sm)
    padded = np.pad(a, 1, constant_values=0)
    neighbours = np.max(np.stack([padded[1 + dj:1 + dj + a.shape[0], 1 + di:1 + di + a.shape[1]]
                                  for dj in (-1, 0, 1) for di in (-1, 0, 1) if (dj, di) != (0, 0)]), axis=0)
    is_peak = (a >= neighbours) & (a > PEAK_THRESHOLD)
    js, is_ = np.nonzero(is_peak)
    order = np.argsort(-a[js, is_])[:MAX_PEAKS]
    out = []
    for k in order:
        j, i = js[k], is_[k]
        out.append({"x": round(float(xs[j, i]), 3), "y": round(float(ys[j, i]), 3),
                    "significance": round(float(sm[j, i]), 2),
                    "region": _region_of(xs[j, i], ys[j, i], regions, xs, ys)})
    return out


def _harmonics(r: np.ndarray, sel: np.ndarray, phi: np.ndarray) -> dict[str, Any]:
    if sel.sum() < 4 * len(HARMONICS):
        return {}
    cols = [np.ones(sel.sum())]
    for m in HARMONICS:
        cols += [np.cos(m * phi[sel]), np.sin(m * phi[sel])]
    X = np.stack(cols, axis=1)
    coef, *_ = np.linalg.lstsq(X, r[sel], rcond=None)
    cov = np.linalg.pinv(X.T @ X)
    out = {}
    for k, m in enumerate(HARMONICS):
        a, b = coef[1 + 2 * k], coef[2 + 2 * k]
        se = np.sqrt(0.5 * (cov[1 + 2 * k, 1 + 2 * k] + cov[2 + 2 * k, 2 + 2 * k]))
        amp = float(np.hypot(a, b))
        out[f"m{m}"] = {"amplitude": round(amp, 3), "significance": round(amp / se, 2),
                        "angle_deg": round(float(np.degrees(np.arctan2(b, a) / m)) % (360 / m), 1)}
    return out


def _coherence(r: np.ndarray, sel: np.ndarray) -> float:
    """Lag-1 autocorrelation of the residual over neighbouring pixel pairs inside `sel` (about 0 for noise)."""
    if sel.sum() == 0:
        return 0.0
    horizontal = sel[:, :-1] & sel[:, 1:]
    vertical = sel[:-1, :] & sel[1:, :]
    pairs = int(horizontal.sum() + vertical.sum())
    if pairs == 0:
        return 0.0
    num = float(np.sum((r[:, :-1] * r[:, 1:])[horizontal]) + np.sum((r[:-1, :] * r[1:, :])[vertical]))
    return num / pairs / float(np.mean(r[sel] ** 2))


def compute_diagnostics(data: np.ndarray, model: np.ndarray, var_fit: np.ndarray, var_stated: np.ndarray,
                        mask: np.ndarray, inv_transfer: np.ndarray, pixel_scale: float, theta_e: float,
                        center: tuple[float, float], n_free: int, log_likelihood: float,
                        bkg_rms_stated: float) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Diagnostics dict and the normalized residual maps (under the fitted and under the stated noise)."""
    npix = data.shape[0]
    xs, ys = pixel_coordinates(npix, pixel_scale)
    white = _whiten(data - model, inv_transfer)
    r_fit = white / np.sqrt(var_fit)
    r_stated = white / np.sqrt(var_stated)
    m = mask > 0
    n_pix = int(m.sum())
    regions = region_maps(npix, pixel_scale, theta_e, center)

    def chi2(r, sel):
        s = sel & m
        return round(float(np.sum(r[s] ** 2) / max(s.sum(), 1)), 3) if s.sum() else None

    dx, dy = xs - center[0], ys - center[1]
    rad, phi = np.hypot(dx, dy) / theta_e, np.arctan2(dy, dx)
    ring = (rad >= RING_INNER) & (rad <= RING_OUTER) & m
    arc = (model > ARC_MODEL_SIGMA * bkg_rms_stated) & (rad > CENTER_RADIUS) & m

    radial = []
    for lo, hi in zip(RADIAL_EDGES[:-1], RADIAL_EDGES[1:], strict=False):
        s = arc & (rad >= lo) & (rad < hi)
        mean = float(np.mean(r_fit[s])) if s.sum() else 0.0
        radial.append({"r_over_theta_E": [lo, hi], "mean_residual": round(mean, 3),
                       "significance": round(mean * np.sqrt(max(s.sum(), 1)), 2), "n_pixels": int(s.sum())})
    inner = arc & (rad < 1.0)
    outer = arc & (rad >= 1.0)
    contrast = 0.0
    if inner.sum() and outer.sum():
        diff = np.mean(r_fit[inner]) - np.mean(r_fit[outer])
        contrast = float(diff / np.sqrt(1 / inner.sum() + 1 / outer.sum()))

    faint = m & (model < bkg_rms_stated)
    bright = m & (model > 5 * bkg_rms_stated)
    diag = {
        "chi2_reduced": {
            "overall": round(float(np.sum(r_fit[m] ** 2) / max(n_pix - n_free, 1)), 3),
            "under_stated_noise": round(float(np.sum(r_stated[m] ** 2) / max(n_pix - n_free, 1)), 3),
            "regions": {name: chi2(r_fit, sel) for name, sel in regions.items()},
            "by_model_flux_under_stated_noise": {"faint_pixels": chi2(r_stated, faint),
                                                 "bright_pixels": chi2(r_stated, bright)},
        },
        "log_likelihood": round(float(log_likelihood), 2),
        "bic": round(float(n_free * np.log(n_pix) - 2 * log_likelihood), 2),
        "n_free_params": int(n_free),
        "n_pixels": n_pix,
        "residual_peaks": _peaks(r_fit, mask, xs, ys, regions, pixel_scale),
        "ring_harmonics": _harmonics(r_fit, ring, phi),
        "radial_residual_profile": radial,
        "radial_contrast_significance": round(contrast, 2),
        "arc_residual_coherence": round(_coherence(r_fit, arc), 3),
        "center_mean_residual": round(float(np.mean(r_fit[regions["center"] & m])) if (regions["center"] & m).any()
                                      else 0.0, 3),
    }
    return diag, {"residual_fit": r_fit, "residual_stated": r_stated}
