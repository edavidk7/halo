"""Per-category readiness test: can the correct and the incorrect model be told apart on counterfactual pairs?

For one category, each pair shares a seed and differs only in that feature. Both members are fitted with the
model that has the feature and the one that lacks it, from the true values. Reported: how often the BIC picks
the correct model on both members, how often chi2 and the category's own diagnostic (read off the simpler fit,
as an agent would) order the pair correctly, recovery of the true parameters under the correct model, fit time
after compile, and the oracle score's spread across inference seeds. Readiness thresholds are fixed in
levels.yaml and are not tuned on these results.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from lensenv.dsl import fill_defaults
from lensenv.episodes import is_detectable
from lensenv.feature_specs import counterfactual_shapelet_order, counterfactual_specs, spec_from_truth
from lensenv.levels import CATEGORY_NAMES, get_config, levels_with_category
from lensenv.plots import image_png, save_png
from lensenv.scoring import truth_claims
from lensenv.session import EpisodeSession
from lensenv.tasks import build_task
from lensenv.truth import sample_pair

TEST_SEED_OFFSET = 900_000
TEST_STEPS = 1500
# B's and H's signals are defined against an elliptical lens: both members keep the SIE on.
CONTEXT_FLAGS = {"B": {"A": True}, "H": {"A": True}}


def _peak_stat(fit: dict[str, Any]) -> float:
    ring = [abs(p["significance"]) for p in fit["residual_peaks"] if p["region"].startswith("ring")]
    return max(ring, default=0.0)


def _noise_stat(fit: dict[str, Any]) -> float:
    chi2 = fit["chi2_reduced"]
    vals = [chi2["under_stated_noise"], *chi2["by_model_flux_under_stated_noise"].values()]
    return max(abs(math.log(v)) for v in vals if v)


def _harm(fit: dict[str, Any], m: str) -> float:
    return fit["ring_harmonics"].get(m, {}).get("significance", 0.0)


STATISTICS: dict[str, tuple[str, Callable[[dict[str, Any]], float], str]] = {
    # category: (diagnostic name, statistic of the simpler fit, staged threshold it is compared with)
    "A": ("ring m=2 residual significance", lambda f: _harm(f, "m2"), "quadrupole_significance"),
    "B": ("ring m=2 residual significance under SIE", lambda f: _harm(f, "m2"), "quadrupole_significance"),
    "C": ("max |ln chi2| under stated noise (all, faint, bright)", _noise_stat, "chi2_noise_high"),
    "D": ("max ring residual-peak significance", _peak_stat, "peak_significance"),
    "E": ("|radial residual contrast| significance", lambda f: abs(f["radial_contrast_significance"]),
          "radial_pattern_significance"),
    "F": ("central region chi2", lambda f: f["chi2_reduced"]["regions"]["center"] or 0.0, "center_chi2"),
    "G": ("arc residual coherence", lambda f: f["arc_residual_coherence"], "coherence_source"),
    "H": ("max ring m=3/m=4 residual significance", lambda f: max(_harm(f, "m3"), _harm(f, "m4")),
          "quadrupole_significance"),
}


def _threshold(category: str) -> float:
    value = get_config().staged[STATISTICS[category][2]]
    return math.log(value) if category == "C" else value


def _recovery(category: str, fit: dict[str, Any], truth) -> dict[str, float]:
    p = fit["posterior"]
    out = {"theta_E_abs_error": abs(p["mass.0.theta_E"]["mean"] - truth.theta_E)}
    tp = truth.params
    if category in ("A", "E") and "mass.0.e1" in p:
        q_true = (1 - math.hypot(tp.get("mass.0.e1", 0), tp.get("mass.0.e2", 0))) / \
                 (1 + math.hypot(tp.get("mass.0.e1", 0), tp.get("mass.0.e2", 0)))
        out["q_abs_error"] = abs(fit["derived"]["mass.0"]["q"] - q_true)
    if category == "E":
        out["slope_abs_error"] = abs(p["mass.0.gamma"]["mean"] - tp["mass.0.gamma"])
    if category == "B":
        # spec_from_truth keeps the truth's component order, so the fit and the truth share indices.
        i = next(i for i, c in enumerate(truth.spec["mass"]) if c["type"] == "SHEAR")
        out["shear_abs_error"] = math.hypot(p[f"mass.{i}.gamma1"]["mean"] - tp[f"mass.{i}.gamma1"],
                                            p[f"mass.{i}.gamma2"]["mean"] - tp[f"mass.{i}.gamma2"])
    if category == "C":
        t = truth
        out["log_bkg_scale_error"] = abs(p["noise.log_bkg_scale"]["mean"]
                                         - math.log(t.noise_true["bkg_rms"] / t.noise_stated["bkg_rms"]))
        out["log_exposure_scale_error"] = abs(p["noise.log_exposure_scale"]["mean"]
                                              - math.log(t.noise_true["exposure"] / t.noise_stated["exposure"]))
    if category == "D":
        i = next(i for i, c in enumerate(truth.spec["mass"]) if c["type"] == "SUBHALO")
        out["subhalo_position_error"] = math.hypot(p[f"mass.{i}.center_x"]["mean"] - tp[f"mass.{i}.center_x"],
                                                   p[f"mass.{i}.center_y"]["mean"] - tp[f"mass.{i}.center_y"])
        out["subhalo_theta_E_ratio"] = p[f"mass.{i}.theta_E"]["mean"] / tp[f"mass.{i}.theta_E"]
    if category == "F":
        out["lens_light_center_error"] = math.hypot(p["lens_light.0.center_x"]["mean"] - tp["lens_light.0.center_x"],
                                                    p["lens_light.0.center_y"]["mean"] - tp["lens_light.0.center_y"])
    if category == "G":
        out["source_position_error"] = math.hypot(p["source.0.center_x"]["mean"] - truth.source_position()[0],
                                                  p["source.0.center_y"]["mean"] - truth.source_position()[1])
    return {k: round(float(v), 4) for k, v in out.items()}


def _pair_truths(level: int, category: str, seed: int):
    return sample_pair(level, category, seed, split="train", accept=is_detectable,
                       context=CONTEXT_FLAGS.get(category, {}))


def _chi2_excess(category: str, chi2: float) -> float:
    """How far chi2 sits on the side the feature pushes it; a wrong noise statement (C) pushes either way."""
    return abs(float(np.log(chi2))) if category == "C" else chi2


def test_category(category: str, level: int, n_pairs: int | None = None, out_dir: str | Path | None = None,
                  n_seeds: int | None = None) -> dict[str, Any]:
    """Run the readiness test for one category at one level; save example PNGs under out_dir."""
    cfg = get_config()
    lc = cfg.level(level)
    if category not in lc.categories:
        raise ValueError(f"category {category} is not part of level {level}")
    n_pairs = n_pairs or cfg.category_tests["default_pairs"]
    n_seeds = n_seeds or cfg.category_tests["seeds_for_variance"]
    name, stat_fn, _ = STATISTICS[category]
    threshold = _threshold(category)
    order = counterfactual_shapelet_order(lc)
    pairs, fit_seconds, compile_seconds, recoveries, seed_scores = [], [], 0.0, [], []

    for k in range(n_pairs):
        seed = cfg.splits["train"][0] + TEST_SEED_OFFSET + 100 * level + k
        tasks = dict(zip(("on", "off"), (build_task(t) for t in _pair_truths(level, category, seed)), strict=True))
        on_truth = tasks["on"].truth  # amplitudes calibrated; both members share them
        with_spec, without_spec = counterfactual_specs(category, on_truth, order)
        with_spec["inference"], without_spec["inference"] = {"steps": TEST_STEPS}, {"steps": TEST_STEPS}
        row = {"seed": seed}
        for label, task in tasks.items():
            truth = task.truth
            session = EpisodeSession(task, visual=True)  # the example PNGs need it
            fits = {}
            for model, spec in (("with", with_spec), ("without", without_spec)):
                record = session.run_normalized(fill_defaults(spec), "MAP")
                fits[model] = record
                fit_seconds.append(record.outcome.fit_seconds)
                compile_seconds += record.outcome.compile_seconds
            row[label] = {m: {"bic": f.summary["bic"], "chi2": f.summary["chi2_reduced"]["overall"],
                              "chi2_stated": f.summary["chi2_reduced"]["under_stated_noise"],
                              "statistic": round(float(stat_fn(f.summary)), 3), "converged": f.outcome.converged}
                          for m, f in fits.items()}
            if label == "on":
                recoveries.append(_recovery(category, fits["with"].summary, truth))
            if out_dir is not None and k == 0:
                d = Path(out_dir) / f"level{level}" / category
                save_png(image_png(task.data, task.geometry.pixel_scale, f"{category} {label}: data",
                                   truth.noise_stated["bkg_rms"]), d / f"{label}_data.png")
                for m, f in fits.items():
                    save_png(f.summary["images"]["model_png"], d / f"{label}_{m}_model.png")
                    save_png(f.summary["images"]["residual_png"], d / f"{label}_{m}_residual.png")
            if label == "on":
                claims = truth_claims(truth.flags, truth.mass_family)
                claims["subhalo_position"] = truth.subhalo_positions()[0] if truth.flags["D"] else None
                dsl_spec = spec_from_truth(truth, False, order)
                scores = []
                for s in range(n_seeds):
                    spec_s = {**dsl_spec, "inference": {"steps": TEST_STEPS, "seed": s}}
                    rec = session.run_normalized(fill_defaults(spec_s), "MAP")
                    scores.append(session.evaluate(rec.fit_id, {k2: claims[k2] for k2 in lc.claims}
                                                   | {"subhalo_position": claims["subhalo_position"]})["score"])
                seed_scores.append(float(np.std(scores)))
        pairs.append(row)

    bic_ok = [p["on"]["with"]["bic"] < p["on"]["without"]["bic"]
              and p["off"]["without"]["bic"] <= p["off"]["with"]["bic"] for p in pairs]
    chi2_ok = [_chi2_excess(category, p["on"]["without"]["chi2_stated"])
               > _chi2_excess(category, p["off"]["without"]["chi2_stated"]) for p in pairs]
    diag_ok = [p["on"]["without"]["statistic"] > p["off"]["without"]["statistic"] for p in pairs]
    thr_ok = [p["on"]["without"]["statistic"] > threshold for p in pairs] + \
             [p["off"]["without"]["statistic"] <= threshold for p in pairs]
    readiness = cfg.readiness
    result = {
        "category": category, "name": CATEGORY_NAMES[category], "level": level, "n_pairs": n_pairs,
        "bic_separation": round(float(np.mean(bic_ok)), 3),
        "chi2_separation": round(float(np.mean(chi2_ok)), 3),
        "diagnostic": name,
        "diagnostic_separation": round(float(np.mean(diag_ok)), 3),
        "diagnostic_on_mean": round(float(np.mean([p["on"]["without"]["statistic"] for p in pairs])), 3),
        "diagnostic_off_mean": round(float(np.mean([p["off"]["without"]["statistic"] for p in pairs])), 3),
        "threshold": round(threshold, 3),
        "threshold_accuracy": round(float(np.mean(thr_ok)), 3),
        "delta_bic_on_mean": round(float(np.mean([p["on"]["without"]["bic"] - p["on"]["with"]["bic"]
                                                  for p in pairs])), 1),
        "recovery": {k: round(float(np.mean([r[k] for r in recoveries])), 4) for k in recoveries[0]},
        "fit_seconds_mean": round(float(np.mean(fit_seconds)), 2),
        "compile_seconds_total": round(compile_seconds, 1),
        "score_std_across_seeds": round(float(np.mean(seed_scores)), 4) if seed_scores else None,
        "all_converged": all(m["converged"] for p in pairs for side in ("on", "off") for m in p[side].values()),
        "pairs": pairs,
    }
    result["ready"] = (result["bic_separation"] >= readiness["min_bic_separation"]
                       and result["diagnostic_separation"] >= readiness["min_diagnostic_separation"])
    return result


test_category.__test__ = False  # a library entry point named by the spec, not a pytest test

TABLE_COLUMNS = ("level", "category", "bic_separation", "chi2_separation", "diagnostic_separation",
                 "threshold_accuracy", "delta_bic_on_mean", "theta_E_err", "feature_recovery", "fit_s",
                 "score_std", "converged", "ready")


def table_row(r: dict[str, Any]) -> dict[str, Any]:
    rec = dict(r["recovery"])
    theta_err = rec.pop("theta_E_abs_error", None)
    return {
        "level": r["level"], "category": f"{r['category']} ({r['name']})",
        "bic_separation": r["bic_separation"], "chi2_separation": r["chi2_separation"],
        "diagnostic_separation": r["diagnostic_separation"], "threshold_accuracy": r["threshold_accuracy"],
        "delta_bic_on_mean": r["delta_bic_on_mean"], "theta_E_err": theta_err,
        "feature_recovery": ", ".join(f"{k}={v}" for k, v in rec.items()) or "-",
        "fit_s": r["fit_seconds_mean"], "score_std": r["score_std_across_seeds"],
        "converged": r["all_converged"], "ready": "yes" if r["ready"] else "NO",
    }


def markdown_table(rows: list[dict[str, Any]], columns: tuple[str, ...]) -> str:
    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    for row in rows:
        lines.append("| " + " | ".join(str(row.get(c, "")) for c in columns) + " |")
    return "\n".join(lines)


def run_category_suite(n_pairs: int | None = None, out_dir: str | Path = "category_tests",
                       categories: list[str] | None = None, levels: list[int] | None = None) -> dict[str, Any]:
    """Every category at every level it appears in (or the given subset); writes results.json and table.md."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    results = []
    for category in categories or sorted(CATEGORY_NAMES):
        for level in levels_with_category(category):
            if levels and level not in levels:
                continue
            results.append(test_category(category, level, n_pairs, out))
            (out / "results.json").write_text(json.dumps(results, indent=1))
    table = markdown_table([table_row(r) for r in results], TABLE_COLUMNS)
    (out / "table.md").write_text(table + "\n")
    return {"results": results, "table": table}
