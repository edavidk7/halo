"""Turns a normalized spec, its init and the observation into the flat runtime arrays the compiled fit reads.

Everything a spec may vary without changing its structure (bounds, priors, fixed and tied values, inits,
mask, PSF, noise) is a runtime array here, so one compile per structure serves every fit of it.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from lensenv.components import ParamLayout, build_layout
from lensenv.geometry import build_mask

S_CLIP = 1e-4
BOUND_FRACTION = 0.01  # of a parameter's range (in log for log-scaled ones): closer to an edge is "at_bound"
NORMAL = 1.0


def _inverse_transform(theta: float, low: float, high: float, scale: str) -> float:
    if scale == "real":
        return float(theta)
    if scale == "log":
        s = (np.log(theta) - np.log(low)) / (np.log(high) - np.log(low))
    else:
        s = (theta - low) / (high - low)
    s = float(np.clip(s, S_CLIP, 1 - S_CLIP))
    return float(np.log(s) - np.log1p(-s))


def noise_map(value: Any, shape: tuple[int, ...]) -> np.ndarray:
    """A stated noise quantity as a per-pixel map: a scalar is broadcast, a map must match the image."""
    arr = np.asarray(value, dtype=float)
    if arr.ndim and arr.shape != tuple(shape):
        raise ValueError(f"noise map of shape {arr.shape} does not match the image {tuple(shape)}")
    return np.broadcast_to(arr, shape).copy()


def resolve_init(spec: dict[str, Any], defaults: dict[str, Any],
                 reused: dict[str, Any] | None = None) -> dict[str, Any]:
    """Init values by priority: the spec's `init`, then a reused fit's values, then data-driven defaults."""
    layout = build_layout(spec)
    out = {}
    for e in layout.entries:
        if e.path in spec.get("init", {}):
            out[e.path] = spec["init"][e.path]
        elif reused and e.path in reused:
            out[e.path] = reused[e.path]
        elif e.path in defaults:
            out[e.path] = defaults[e.path]
        else:
            out[e.path] = [e.pdef.init] * e.size if e.size > 1 else e.pdef.init
    return out


def build_problem(spec: dict[str, Any], init: dict[str, Any], data: np.ndarray, psf: np.ndarray,
                  inv_transfer: np.ndarray, noise_stated: dict[str, Any], pixel_scale: float,
                  real_prior_sigma: float, data_mask: np.ndarray | None = None,
                  default_init: dict[str, Any] | None = None, solve_linear: bool = True) -> dict[str, np.ndarray]:
    """Runtime arrays of one fit. Shapelet coefficients get a N(0, real_prior_sigma) prior unless the spec sets one.
    `default_init` (values for every path, default: `init`) is where MAP restarts begin, as `z_default`.
    `linear` marks the light amplitudes the fit solves by weighted least squares (with `solve_linear`): every free
    one that is neither tied nor the target of a tie, whose value the optimizer would otherwise have to find.
    The stated background rms and exposure may be scalars or per-pixel maps; both become maps, so a scalar and a
    map share one compiled program. `data_mask` (1 = usable pixel) comes with the data and multiplies the spec's."""
    layout: ParamLayout = build_layout(spec)
    n = layout.size
    arr = {k: np.zeros(n) for k in ("low", "high", "log_low", "log_high", "is_log", "is_real", "prior_kind",
                                    "prior_mu", "fixed_value", "free", "z_init", "z_default")}
    arr["prior_sigma"] = np.ones(n)
    arr["tie_index"] = np.arange(n, dtype=np.int32)
    noise_free = spec["noise"]["model"] == "free"
    priors, fixed, tied = spec.get("priors", {}), spec.get("fixed", {}), spec.get("tied", {})

    for e in layout.entries:
        sl = slice(e.offset, e.offset + e.size)
        p = e.pdef
        low, high = p.low, p.high
        prior = priors.get(e.path)
        if prior and prior["dist"] == "uniform":
            low, high = prior["low"], prior["high"]
        if p.scale == "real":
            low, high = -1.0, 1.0
            arr["is_real"][sl] = 1
            arr["prior_kind"][sl] = NORMAL
            arr["prior_sigma"][sl] = real_prior_sigma
        arr["low"][sl], arr["high"][sl] = low, high
        if p.scale == "log":
            arr["is_log"][sl] = 1
            arr["log_low"][sl], arr["log_high"][sl] = np.log(low), np.log(high)
        else:
            arr["log_low"][sl], arr["log_high"][sl] = 0.0, 1.0
        if prior and prior["dist"] == "normal":
            arr["prior_kind"][sl] = NORMAL
            arr["prior_mu"][sl], arr["prior_sigma"][sl] = prior["mu"], prior["sigma"]

        is_free = not (e.section == "noise" and not noise_free) and e.path not in fixed and e.path not in tied
        arr["free"][sl] = 1.0 if is_free else 0.0
        if e.path in fixed:
            arr["fixed_value"][sl] = fixed[e.path]
        elif e.section == "noise":
            arr["fixed_value"][sl] = 0.0
        for key, source in (("z_init", init), ("z_default", default_init or init)):
            values = np.asarray(source[e.path], dtype=float).reshape(e.size)
            if p.scale != "real":
                span = (high - low) * S_CLIP if p.scale == "linear" else 0.0
                values = np.clip(values, low + span, high - span) if p.scale == "linear" else np.clip(values, low, high)
            arr[key][sl] = [_inverse_transform(v, low, high, p.scale) for v in values]
    for path, target in tied.items():
        arr["tie_index"][layout.entry(path).offset] = layout.entry(target).offset
    arr["linear"] = np.zeros(n)
    if solve_linear:
        slots = list(layout.amplitude_slots)
        arr["linear"][slots] = arr["free"][slots]
        arr["linear"][[layout.entry(t).offset for t in tied.values()]] = 0.0

    npix = data.shape[0]
    mask = build_mask(spec.get("mask"), npix, pixel_scale)
    if data_mask is not None:
        mask = mask * np.asarray(data_mask, dtype=float)
    arr.update(
        data=np.asarray(data, dtype=float),
        mask=mask,
        psf=np.asarray(psf, dtype=float),
        inv_transfer=np.asarray(inv_transfer, dtype=float),
        bkg_rms=noise_map(noise_stated["bkg_rms"], data.shape),
        exposure=noise_map(noise_stated["exposure"], data.shape),
    )
    return arr


def theta_to_params(layout: ParamLayout, theta: np.ndarray) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for e in layout.entries:
        v = theta[e.offset:e.offset + e.size]
        out[e.path] = float(v[0]) if e.size == 1 else [float(x) for x in v]
    return out


def bound_side(value: float, problem: dict[str, np.ndarray], i: int) -> str | None:
    """'low' or 'high' when a free bounded parameter ends within BOUND_FRACTION of its range's edge: the bound,
    not the data, set it."""
    if not problem["free"][i] or problem["is_real"][i]:
        return None
    lo, hi, v = problem["low"][i], problem["high"][i], value
    if problem["is_log"][i]:
        lo, hi, v = np.log(lo), np.log(hi), np.log(max(v, 1e-300))
    f = (v - lo) / (hi - lo)
    return "low" if f < BOUND_FRACTION else "high" if f > 1 - BOUND_FRACTION else None
