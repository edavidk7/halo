"""Scripted baselines that play episodes through the same tool calls an agent makes.

oracle   fits the true structure (as far as the DSL can express it) from the true values and claims the truth.
staged   starts with SIS, reads the diagnostics, escalates one decision at a time on thresholds fixed in
         levels.yaml (`staged`), keeps a change only if the BIC improves, and reuses the previous fit as init.
oneshot  fits the most flexible model the level allows in one go and reads its claims off the posterior.

A level is trainable when oracle beats staged and staged beats oneshot at the same budget.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Callable
from typing import Any

import numpy as np

from lensenv.budget import fit_cost
from lensenv.components import REFERENCE_PIXEL_AREA
from lensenv.dsl import SpecError, count_free_params, validate_spec
from lensenv.episodes import is_detectable
from lensenv.feature_specs import ORACLE_SHAPELET_ORDER, spec_from_truth
from lensenv.levels import get_config
from lensenv.scoring import category_breakdown, truth_claims
from lensenv.session import EpisodeSession
from lensenv.tasks import build_task
from lensenv.truth import episode_truths

ORACLE_STEPS = 1500
STAGED_STEPS = 1000
ONESHOT_SHAPELET_ORDER_CAP = 10
STAGED_SHAPELET_ORDER = 4
CALIBRATION_VI_STEPS = 600
SHEAR_CLAIM_MIN = 0.02
SIGNIFICANT = 3.0


def _call(session: EpisodeSession, action: dict[str, Any]) -> dict[str, Any]:
    if session.done:
        return {"ok": False, "error": "episode over"}
    return session.call(action)


def _affordable(session: EpisodeSession, spec: dict[str, Any], method: str) -> bool:
    try:
        norm = validate_spec(spec, session.lc.level, method, session.cfg, session.task.geometry)
    except SpecError:
        return False
    return fit_cost(count_free_params(norm), method, norm["inference"], session.cfg) <= session.budget.remaining


def _fit(session, spec, method="MAP", init=None) -> dict[str, Any] | None:
    if not _affordable(session, spec, method) or session.turns >= session.lc.max_turns - 1:
        return None
    r = _call(session, {"tool": "fit", "spec": spec, "method": method, "init": init})
    return r if r.get("ok") else None


def _subhalo_position(fit: dict[str, Any], spec: dict[str, Any]) -> list[float] | None:
    for i, comp in enumerate(spec["mass"]):
        if comp["type"] == "SUBHALO":
            p = fit["posterior"]
            return [p[f"mass.{i}.center_x"]["mean"], p[f"mass.{i}.center_y"]["mean"]]
    return None


def _claims_for_level(session: EpisodeSession, claims: dict[str, Any]) -> dict[str, Any]:
    out = {k: claims[k] for k in session.lc.claims}
    out["subhalo_position"] = claims.get("subhalo_position") if claims.get("subhalo") else None
    return out


def _calibrate(session: EpisodeSession, spec: dict[str, Any], fit: dict[str, Any]) -> dict[str, Any]:
    """At levels that score calibration, refit with mean-field VI from the MAP point when the budget allows."""
    if "calibration" not in session.lc.score_weights:
        return fit
    vi_spec = {**spec, "init": {}, "inference": {"steps": CALIBRATION_VI_STEPS, "vi_samples": 2}}
    vi = _fit(session, vi_spec, "VI", init=fit["fit_id"])
    return vi if vi and vi["status"] == "ok" else fit


def _submit(session: EpisodeSession, fit: dict[str, Any] | None, claims: dict[str, Any]) -> dict[str, Any]:
    if fit is not None and not session.done:
        _call(session, {"tool": "submit", "fit": fit["fit_id"], "claims": _claims_for_level(session, claims)})
    return session.forfeit()


# --- oracle --------------------------------------------------------------------------------------------------------
def oracle_policy(session: EpisodeSession) -> dict[str, Any]:
    if session.task.is_real:
        raise ValueError("the oracle reads the simulated truth; a real system has none")
    truth = session.task.truth
    spec = spec_from_truth(truth, shapelet_order=min(ORACLE_SHAPELET_ORDER, session.lc.max_shapelet_order or 1))
    spec["inference"] = {"steps": ORACLE_STEPS}
    fit = _fit(session, spec)
    if fit is not None:
        fit = _calibrate(session, spec, fit)
    claims = truth_claims(truth.flags, truth.mass_family)
    claims["subhalo_position"] = _subhalo_position(fit, spec) if fit else None
    return _submit(session, fit, claims)


# --- staged --------------------------------------------------------------------------------------------------------
def _ring_peak(fit: dict[str, Any]) -> dict[str, Any] | None:
    peaks = [p for p in fit["residual_peaks"] if p["region"].startswith("ring")]
    return max(peaks, key=lambda p: abs(p["significance"])) if peaks else None


def _m2(fit: dict[str, Any]) -> dict[str, Any]:
    return fit["ring_harmonics"].get("m2", {"significance": 0.0, "angle_deg": 0.0})


def _staged_candidates(session: EpisodeSession, spec: dict[str, Any], fit: dict[str, Any], tried: set[str]):
    """Escalations the current fit's diagnostics ask for, most basic first: (name, new spec)."""
    th = session.cfg.staged
    lc = session.lc
    types = [c["type"] for c in spec["mass"]]
    chi2 = fit["chi2_reduced"]
    out = []

    def add(name, new):
        if name not in tried:
            out.append((name, new))

    noise_off = not (th["chi2_noise_low"] <= chi2["under_stated_noise"] <= th["chi2_noise_high"])
    flux = chi2["by_model_flux_under_stated_noise"]
    flux_off = any(v is not None and not (th["chi2_noise_low"] <= v <= th["chi2_noise_high"])
                   for v in (flux["faint_pixels"], flux["bright_pixels"]))
    if spec["noise"]["model"] == "given" and (noise_off or flux_off) \
            and fit["arc_residual_coherence"] < th["coherence_max_for_noise"]:
        add("noise", {**spec, "noise": {"model": "free"}})
    if "SERSIC" in lc.components.get("lens_light", ()) and not spec["lens_light"] \
            and (chi2["regions"]["center"] or 0) > th["center_chi2"]:
        add("lens_light", {**spec, "lens_light": [{"type": "SERSIC"}]})
    m2 = _m2(fit)
    if types[0] == "SIS" and m2["significance"] > th["quadrupole_significance"]:
        add("sie", {**spec, "mass": [{"type": "SIE"}] + spec["mass"][1:]})
    if "SHEAR" not in types and m2["significance"] > th["quadrupole_significance"]:
        add("shear", {**spec, "mass": spec["mass"][:1] + [{"type": "SHEAR"}] + spec["mass"][1:]})
    if "EPL" in lc.components["mass"] and types[0] in ("SIS", "SIE") \
            and abs(fit["radial_contrast_significance"]) > th["radial_pattern_significance"]:
        add("epl", {**spec, "mass": [{"type": "EPL"}] + spec["mass"][1:]})
    peak = _ring_peak(fit)
    if "SUBHALO" not in types and peak and abs(peak["significance"]) > th["peak_significance"]:
        new = copy.deepcopy(spec)
        k = len(new["mass"])
        new["mass"].append({"type": "SUBHALO"})
        new["init"] = {f"mass.{k}.center_x": peak["x"], f"mass.{k}.center_y": peak["y"]}
        add("subhalo", new)
    if "SHAPELETS" in lc.components.get("source", ()) and len(spec["source"]) == 1 \
            and fit["arc_residual_coherence"] > th["coherence_source"]:
        add("shapelets", {**spec, "source": spec["source"] + [{"type": "SHAPELETS", "n_max": STAGED_SHAPELET_ORDER}]})
    if types[0] == "SIE" and "SHEAR" in types:
        # Shear alone may explain the quadrupole an SIE was added for; the BIC decides.
        add("round", {**spec, "mass": [{"type": "SIS"}] + spec["mass"][1:]})
    return out


def _adequate(fit: dict[str, Any], th: dict[str, Any]) -> bool:
    """chi2 near 1 and no m=3/m=4 ring structure, which no DSL mass profile can absorb."""
    harmonics = fit["ring_harmonics"]
    return fit["chi2_reduced"]["overall"] < th["adequate_chi2"] and all(
        harmonics[m]["significance"] < th["quadrupole_significance"] for m in ("m3", "m4"))


def staged_policy(session: EpisodeSession) -> dict[str, Any]:
    th = session.cfg.staged
    obs = session.observation()
    sky, stated = obs["sky_statistics"], obs["noise"]
    noise = "free" if abs(sky["mad_std"] / stated["background_rms"] - 1) > th["sky_rms_mismatch"] else "given"
    spec: dict[str, Any] = {"mass": [{"type": "SIS"}], "lens_light": [], "source": [{"type": "SERSIC"}],
                            "noise": {"model": noise}, "inference": {"steps": STAGED_STEPS}}
    fit = _fit(session, spec)
    if fit is None:
        return _submit(session, None, {})
    tried: set[str] = set()
    while True:
        candidates = _staged_candidates(session, spec, fit, tried)
        if not candidates:
            break
        name, new_spec = candidates[0]
        tried.add(name)
        new_spec = {**new_spec, "inference": {"steps": STAGED_STEPS}}
        new_fit = _fit(session, new_spec, init=fit["fit_id"])
        if new_fit is None:
            continue  # unaffordable or out of turns; a cheaper candidate may still fit
        if fit["bic"] - new_fit["bic"] > th["bic_improvement"]:
            spec = {k: v for k, v in new_spec.items() if k != "init"}
            fit = new_fit
            tried = set()  # a new structure can make an earlier rejection worth retrying
    fit = _calibrate(session, spec, fit)
    types = [c["type"] for c in spec["mass"]]
    claims = {
        "mass_family": types[0],
        "external_shear": "SHEAR" in types,
        "subhalo": "SUBHALO" in types,
        "subhalo_position": _subhalo_position(fit, spec),
        "noise_as_given": spec["noise"]["model"] == "given",
        "lens_light": bool(spec["lens_light"]),
        "source_complex": len(spec["source"]) > 1,
        "model_adequate": _adequate(fit, th),
    }
    return _submit(session, fit, claims)


# --- one-shot ------------------------------------------------------------------------------------------------------
def _max_spec(session: EpisodeSession) -> dict[str, Any]:
    lc = session.lc
    mass_types = lc.components["mass"]
    spec: dict[str, Any] = {
        "mass": [{"type": "EPL" if "EPL" in mass_types else "SIE"}, {"type": "SHEAR"}, {"type": "SUBHALO"}],
        "lens_light": [{"type": "SERSIC"}] if lc.components.get("lens_light") else [],
        "source": [{"type": "SERSIC"}],
        "noise": {"model": "free"},
    }
    if "SHAPELETS" in lc.components.get("source", ()):
        spec["source"].append({"type": "SHAPELETS", "n_max": min(lc.max_shapelet_order, ONESHOT_SHAPELET_ORDER_CAP)})
    return spec


def oneshot_policy(session: EpisodeSession) -> dict[str, Any]:
    """Most flexible model at the richest inference the budget allows: full-rank VI, else mean-field, else MAP."""
    spec = _max_spec(session)
    infer_cfg = session.cfg.inference
    fit = None
    choices = []
    if "full_rank" in session.lc.vi_families:
        choices.append(("VI", {"vi_family": "full_rank", "vi_samples": 2}))
    choices.append(("VI", {"vi_family": "mean_field", "vi_samples": 2}))
    choices.append(("MAP", {}))
    for method, extra in choices:
        for steps in (2000, 1500, 1000, 500):
            candidate = {**spec, "inference": {"steps": steps, **extra}}
            if steps <= infer_cfg["max_steps"] and _affordable(session, candidate, method):
                fit = _fit(session, candidate, method)
                break
        if fit is not None:
            break
    if fit is None:
        return _submit(session, None, {})
    th = session.cfg.staged
    p = fit["posterior"]

    def sig(path, ref=0.0):
        e = p[path]
        return abs(e["mean"] - ref) / max(e["std"], 1e-9)

    main = spec["mass"][0]["type"]
    if main == "EPL" and sig("mass.0.gamma", 2.0) > SIGNIFICANT and abs(p["mass.0.gamma"]["mean"] - 2) > 0.05:
        family = "EPL"
    else:
        q = fit["derived"].get("mass.0", {}).get("q", 1.0)
        family = "SIE" if q < 0.9 else "SIS"
    g = fit["derived"]["mass.1"]["gamma_ext"]
    gstd = math.hypot(p["mass.1.gamma1"]["std"], p["mass.1.gamma2"]["std"])
    claims = {
        "mass_family": family,
        "external_shear": g > SHEAR_CLAIM_MIN and g / max(gstd, 1e-9) > SIGNIFICANT,
        "subhalo": fit["derived"]["mass.2"]["theta_E_over_std"] > SIGNIFICANT
        and p["mass.2.theta_E"]["mean"] > 0.03,
        "subhalo_position": _subhalo_position(fit, spec),
        "noise_as_given": all(abs(p[f"noise.{n}"]["mean"]) < 0.1 for n in ("log_bkg_scale", "log_exposure_scale")),
        "lens_light": bool(spec["lens_light"]) and sig("lens_light.0.amp") > SIGNIFICANT
        and p["lens_light.0.amp"]["mean"] > 0.1 * REFERENCE_PIXEL_AREA,
        "source_complex": len(spec["source"]) > 1 and p["source.1.amps"]["max_abs_over_std"] > 5.0,
        "model_adequate": _adequate(fit, th),
    }
    return _submit(session, fit, claims)


POLICIES: dict[str, Callable[[EpisodeSession], dict[str, Any]]] = {
    "oracle": oracle_policy,
    "staged": staged_policy,
    "oneshot": oneshot_policy,
}


def episode_record(session: EpisodeSession, result: dict[str, Any], policy: str) -> dict[str, Any]:
    """One finished episode as a log row: scores, claims, cost and fits. Real systems add whether they count as
    modeled and which checks passed; simulated ones add their flags and the per-category claim results."""
    task, t = session.task, session.task.truth
    sub = result.get("submission") or {}
    ref_theta_e = task.reference["theta_E"] if task.is_real else t.theta_E
    flags = {} if task.is_real else t.flags
    record = {
        "policy": policy, "task_id": task.task_id, "level": task.level, "real": task.is_real,
        "seed": None if task.is_real else t.seed, "flags": flags,
        "confounder": None if task.is_real else t.confounder, "score": result["score"],
        "components": result["components"], "claims": result.get("claims", {}),
        "by_category": category_breakdown(task.level, result["claims"], flags) if result.get("claims") and flags
        else {},
        "theta_E_error": abs(sub["theta_E"] - ref_theta_e) if sub else None,
        "budget_spent": session.budget.spent, "n_turns": session.turns,
        "fits": [{"fit_id": f.fit_id, "structure": f.summary["structure"], "method": f.method, "cost": f.cost,
                  "converged": f.outcome.converged} for f in session.fits.values()],
    }
    if task.is_real:
        record.update(modeled=result["modeled"], checks=result["checks"])
    return record


def summarize(records: list[dict[str, Any]], level: int) -> dict[str, Any]:
    lc = get_config().level(level)
    out: dict[str, Any] = {}
    for policy in sorted({r["policy"] for r in records}):
        rs = [r for r in records if r["policy"] == policy]
        scores = np.array([r["score"] for r in rs])
        cats = {}
        for c in lc.categories:
            vals = [r["by_category"][c] for r in rs if c in r["by_category"]]
            cats[c] = round(float(np.mean(vals)), 3) if vals else None
        errs = [r["theta_E_error"] for r in rs if r["theta_E_error"] is not None]
        out[policy] = {
            "n": len(rs), "mean_score": round(float(scores.mean()), 4),
            "stderr": round(float(scores.std(ddof=1) / np.sqrt(len(rs))) if len(rs) > 1 else 0.0, 4),
            "claim_accuracy": round(float(np.mean([r["components"].get("claims", 0.0) for r in rs])), 3),
            "theta_E_abs_error": round(float(np.mean(errs)), 4) if errs else None,
            "mean_budget_spent": round(float(np.mean([r["budget_spent"] for r in rs])), 1),
            "by_category": cats,
        }
    if {"oracle", "staged", "oneshot"} <= set(out):
        o, s, one = out["oracle"], out["staged"], out["oneshot"]
        out["trainable"] = {
            "oracle_beats_staged": o["mean_score"] > s["mean_score"],
            "staged_beats_oneshot": s["mean_score"] > one["mean_score"],
            "gaps_exceed_2_stderr": (o["mean_score"] - s["mean_score"] > 2 * math.hypot(o["stderr"], s["stderr"]))
            and (s["mean_score"] - one["mean_score"] > 2 * math.hypot(s["stderr"], one["stderr"])),
            "budget": lc.budget,
        }
        tr = out["trainable"]
        tr["verdict"] = tr["oracle_beats_staged"] and tr["staged_beats_oneshot"]
    return out


def run_baselines(level: int, n_episodes: int, split: str = "eval",
                  policies: tuple[str, ...] = ("oracle", "staged", "oneshot")) -> dict[str, Any]:
    records = []
    for truth in episode_truths(level, n_episodes, split, accept=is_detectable):
        task = build_task(truth)
        for name in policies:
            session = EpisodeSession(task, visual=False)  # scripted policies read numbers only
            result = POLICIES[name](session)
            records.append(episode_record(session, result, name))
    return {"level": level, "summary": summarize(records, level), "episodes": records}
