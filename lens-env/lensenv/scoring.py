"""Episode score: one scalar in [0, 1] plus its components, from plain numbers and arrays.

The runner reduces a submission and its truth to the summaries this module reads; nothing here touches JAX,
the training image or its chi2, the ELBO or the BIC.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from lensenv.claims import CATEGORY_CLAIM
from lensenv.levels import EnvConfig, get_config

STD_FLOOR = 1e-4


def truth_claims(flags: dict[str, bool], mass_family: str) -> dict[str, Any]:
    return {
        "mass_family": mass_family,
        "external_shear": bool(flags.get("B", False)),
        "subhalo": bool(flags.get("D", False)),
        "noise_as_given": not flags.get("C", False),
        "lens_light": bool(flags.get("F", False)),
        "source_complex": bool(flags.get("G", False)),
        "model_adequate": not flags.get("H", False),
    }


def gaussian_crps(mean: float, std: float, truth: float) -> float:
    """Continuous ranked probability score of N(mean, std) at the truth (lower is better, proper)."""
    std = max(float(std), STD_FLOOR)
    z = (truth - mean) / std
    cdf = 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))
    pdf = math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
    return std * (z * (2.0 * cdf - 1.0) + 2.0 * pdf - 1.0 / math.sqrt(math.pi))


def claim_results(level: int, claims: dict[str, Any], truth: dict[str, Any],
                  config: EnvConfig | None = None) -> dict[str, bool]:
    """Per-claim correctness. A subhalo claim needs a position within tolerance of a true subhalo."""
    cfg = config or get_config()
    lc = cfg.level(level)
    expected = truth_claims(truth["flags"], truth["mass_family"])
    tol = cfg.scoring["subhalo_position_tolerance"]
    out = {}
    for key in lc.claims:
        ok = claims[key] == expected[key]
        if key == "subhalo" and ok and expected["subhalo"]:
            pos = np.asarray(claims["subhalo_position"], dtype=float)
            dists = [float(np.hypot(*(pos - np.asarray(t, dtype=float)))) for t in truth["subhalo_positions"]]
            ok = bool(dists) and min(dists) <= tol
        out[key] = bool(ok)
    return out


def score_episode(level: int, truth: dict[str, Any], submission: dict[str, Any] | None, unused_fraction: float,
                  config: EnvConfig | None = None) -> dict[str, Any]:
    """Score one episode.

    `truth` holds flags, mass_family, theta_E, subhalo_positions, shear [g1, g2], source_position [x, y],
    kappa_profile and (for calibration) the true values of the calibration parameters. `submission` holds
    claims, theta_E, shear, source_position, kappa_profile, posterior {name: [mean, std]}, and heldout
    {loglik_fit, loglik_truth, n_pix}. A missing submission scores 0.
    """
    cfg = config or get_config()
    lc = cfg.level(level)
    sc = cfg.scoring
    if submission is None:
        return {"score": 0.0, "components": {k: 0.0 for k in lc.score_weights}, "claims": {}, "submitted": False}

    claims = claim_results(level, submission["claims"], truth, cfg)
    comps: dict[str, float] = {"claims": float(np.mean(list(claims.values())))}
    comps["theta_e"] = math.exp(-abs(submission["theta_E"] - truth["theta_E"]) / sc["theta_e_tolerance"])
    if "kappa" in lc.score_weights:
        dk = np.abs(np.asarray(submission["kappa_profile"]) - np.asarray(truth["kappa_profile"]))
        comps["kappa"] = math.exp(-float(np.mean(dk)) / sc["kappa_tolerance"])
    if "shear" in lc.score_weights:
        dg = np.asarray(submission["shear"], dtype=float) - np.asarray(truth["shear"], dtype=float)
        comps["shear"] = math.exp(-float(np.hypot(*dg)) / sc["shear_tolerance"])
    if "source_position" in lc.score_weights:
        ds = np.asarray(submission["source_position"], dtype=float) - np.asarray(truth["source_position"], dtype=float)
        comps["source_position"] = math.exp(-float(np.hypot(*ds)) / sc["source_position_tolerance"])
    if "calibration" in lc.score_weights:
        per = []
        for name in sc["calibration_params"]:
            mean, std = submission["posterior"][name]
            crps = gaussian_crps(mean, std, truth["calibration_truth"][name])
            per.append(math.exp(-crps / sc["calibration_scales"][name]))
        comps["calibration"] = float(np.mean(per))
    if "predictive" in lc.score_weights:
        h = submission["heldout"]
        gap = (h["loglik_truth"] - h["loglik_fit"]) / h["n_pix"]
        comps["predictive"] = math.exp(-max(gap, 0.0) / sc["predictive_tolerance"])

    weighted = sum(lc.score_weights[k] * comps[k] for k in lc.score_weights)
    w_u = sc["unused_budget_weight"]
    total = (1.0 - w_u) * weighted + w_u * min(max(unused_fraction, 0.0), 1.0)
    return {"score": float(total), "weighted": float(weighted), "components": comps, "claims": claims,
            "submitted": True, "unused_fraction": float(unused_fraction)}


def score_real(reference: dict[str, Any], submission: dict[str, Any] | None,
               config: EnvConfig | None = None) -> dict[str, Any]:
    """Score a real-system submission against its expert reference with the pre-registered `real_eval` checks.

    `reference` holds theta_E, theta_E_err and optional `claims`; `submission` holds claims, theta_E and `residuals`
    {chi2_stated, max_peak_significance, max_harmonic_significance}, measured inside a fixed aperture under the
    data's own mask. The checks are theta_E and the claims the reference states; the system counts as `modeled`
    only if every check passes, and `score` is the fraction that pass. The residuals are reported, not scored: no
    threshold on them has been shown to pass a correct model and fail a wrong one on real data (cosmic rays,
    neighbours and source knots leave 5-16 sigma peaks on every fit, and the stated noise maps disagree with the
    sky). A missing submission scores 0.
    """
    crit = (config or get_config()).real_eval
    if submission is None:
        return {"score": 0.0, "modeled": False, "checks": {}, "components": {}, "claims": {}, "residuals": {},
                "submitted": False}
    tol = max(crit["theta_e_sigmas"] * float(reference.get("theta_E_err") or 0.0),
              crit["theta_e_fraction"] * float(reference["theta_E"]))
    d_theta = abs(float(submission["theta_E"]) - float(reference["theta_E"]))
    checks = {"theta_E": bool(d_theta <= tol)}
    ref_claims = reference.get("claims") or {}
    claims = {c: bool(submission["claims"].get(c) == ref_claims[c]) for c in crit["claims"] if c in ref_claims}
    checks.update({f"claim_{c}": ok for c, ok in claims.items()})
    residuals = {k: float(v) for k, v in submission["residuals"].items()}
    return {"score": float(np.mean(list(checks.values()))), "modeled": all(checks.values()), "checks": checks,
            "components": {"theta_e_error": float(d_theta), "theta_e_tolerance": float(tol)}, "claims": claims,
            "residuals": residuals, "submitted": True}


def category_breakdown(level: int, claims: dict[str, bool], flags: dict[str, bool],
                       config: EnvConfig | None = None) -> dict[str, bool]:
    """Correctness of the claim each of the level's categories tests (A and E share mass_family)."""
    lc = (config or get_config()).level(level)
    return {cat: claims[CATEGORY_CLAIM[cat]] for cat in lc.categories if CATEGORY_CLAIM[cat] in claims}
