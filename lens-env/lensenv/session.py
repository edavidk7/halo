"""One episode on the runner side: the observation, the fit/compare/submit tools (JSON in, JSON out), the budget
and the turn limit. The truth stays in this object; the agent only ever sees what the tools return.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from lensenv.budget import Budget, BudgetExceeded, fit_cost
from lensenv.claims import ClaimsError, validate_claims
from lensenv.components import MAIN_MASS_TYPES, build_layout, find_component, main_mass_index
from lensenv.diagnostics import compute_diagnostics
from lensenv.dsl import SpecError, count_free_params, describe_dsl, validate_spec
from lensenv.geometry import corner_patches, pixel_coordinates, psf_summary
from lensenv.inference import FitOutcome, convergence_profile, run_fit
from lensenv.inits import default_init, shapelet_prior_sigma
from lensenv.levels import get_config
from lensenv.physics.noise import log_likelihood_numpy
from lensenv.plots import image_png, psf_png, residual_png
from lensenv.problem import bound_side, build_problem, noise_map, resolve_init, theta_to_params
from lensenv.scoring import score_episode, score_real
from lensenv.tasks import Task, truth_summary

SKY_PATCH_FRACTION = 0.16  # corner patch side as a fraction of the image (10 pixels of 64)
TOOLS_HELP = {
    "fit": "{\"tool\": \"fit\", \"spec\": {...}, \"method\": \"MAP\" | \"VI\", \"init\": null | \"<fit_id>\"}",
    "compare": "{\"tool\": \"compare\", \"fit_a\": \"<fit_id>\", \"fit_b\": \"<fit_id>\"}",
    "submit": "{\"tool\": \"submit\", \"fit\": \"<fit_id>\", \"claims\": {...}}",
}


class ToolError(ValueError):
    """A tool call that refers to something that does not exist or is not available at this level."""


@dataclass
class FitRecord:
    fit_id: str
    spec: dict[str, Any]
    method: str
    outcome: FitOutcome
    diagnostics: dict[str, Any]
    cost: int
    summary: dict[str, Any]


def _sky_stats(data: np.ndarray, usable: np.ndarray) -> dict[str, Any]:
    """Statistics of the four corner patches, over usable pixels only; lag 1 over horizontally adjacent usable
    pairs."""
    vals, lag = [], []
    size = max(4, round(SKY_PATCH_FRACTION * data.shape[0]))
    for sj, si in corner_patches(data.shape[0], size):
        patch, ok = data[sj, si], usable[sj, si]
        if not ok.any():
            continue
        vals.append(patch[ok])
        c = np.where(ok, patch - patch[ok].mean(), 0.0)
        pairs = ok[:, :-1] & ok[:, 1:]
        if pairs.any() and np.any(c[ok]):
            lag.append(float(np.mean((c[:, :-1] * c[:, 1:])[pairs]) / np.mean(c[ok] ** 2)))
    if not vals:
        return {"regions": f"four {size}x{size}-pixel corners", "n_pixels": 0, "note": "every corner pixel is masked"}
    v = np.concatenate(vals)
    mad = float(np.median(np.abs(v - np.median(v))) * 1.4826)
    return {"regions": f"four {size}x{size}-pixel corners", "n_pixels": int(v.size),
            "mean": round(float(v.mean()), 4), "std": round(float(v.std()), 4), "mad_std": round(mad, 4),
            "lag1_autocorrelation": round(float(np.mean(lag)), 3) if lag else None}


def _canonical(ctype: str) -> str:
    return "MAIN" if ctype in MAIN_MASS_TYPES else ctype


def _reuse_params(old_spec: dict[str, Any], old_params: dict[str, Any], new_spec: dict[str, Any]) -> dict[str, Any]:
    """Values of an earlier fit for the new spec's paths, matched by section, component type (SIS/SIE/EPL count as
    one), occurrence and parameter name, so adding a component keeps everything else where it was."""
    def keyed(spec):
        out = {}
        for e in build_layout(spec).entries:
            if e.section == "noise":
                out[("noise", e.pdef.name)] = e.path
                continue
            occ = sum(1 for c in spec[e.section][:e.index] if _canonical(c["type"]) == _canonical(e.ctype))
            out[(e.section, _canonical(e.ctype), occ, e.pdef.name)] = e.path
        return out

    old, new = keyed(old_spec), keyed(new_spec)
    reused = {}
    for key, path in new.items():
        if key in old and old[key] in old_params:
            value = old_params[old[key]]
            new_size = build_layout(new_spec).entry(path).size
            if (isinstance(value, list) and len(value) == new_size) or (not isinstance(value, list) and new_size == 1):
                reused[path] = value
    return reused


class EpisodeSession:
    def __init__(self, task: Task, visual: bool | None = None):
        """`visual` None takes the config's observation.visual; False renders and returns no images at all."""
        self.task = task
        self.cfg = get_config()
        self.visual = self.cfg.observation["visual"] if visual is None else bool(visual)
        self.lc = self.cfg.level(task.level)
        self.budget = Budget(self.lc.budget)
        self.fits: dict[str, FitRecord] = {}
        self.turns = 0
        self.done = False
        self.result: dict[str, Any] | None = None
        self.transcript: list[dict[str, Any]] = []
        self._truth_summary: dict[str, Any] | None = None
        self._usable = np.ones(task.data.shape, bool) if task.data_mask is None else task.data_mask > 0

    # --- observation -------------------------------------------------------------------------------------------
    def observation(self) -> dict[str, Any]:
        task = self.task
        grid = task.geometry
        stated = task.noise_stated
        kernel = task.noise_kernel
        rms = _typical(stated["bkg_rms"])
        obs = {
            "task_id": task.task_id,
            "real_data": task.is_real,
            "level": self.lc.level,
            "visual": self.visual,
            "description": (
                f"A {grid.npix}x{grid.npix} image of a galaxy-scale strong lens candidate at "
                f"{grid.pixel_scale}\"/pixel. Model it with the fit tool, then submit one fit with your claims. "
                "Fits cost budget; a fit that would exceed it is rejected."),
            "image": {"npix": grid.npix, "pixel_scale": grid.pixel_scale,
                      "coordinates": "arcsec from the image centre; x along columns, y along rows (origin lower)"},
            "psf": psf_summary(task.psf, grid.pixel_scale),
            "noise": {"background_rms": round(rms, 4), "exposure_time": round(_typical(stated["exposure"]), 4),
                      "per_pixel_maps": _is_map(stated["bkg_rms"]) or _is_map(stated["exposure"]),
                      "variance_model": "background_rms^2 + max(model, 0) / exposure_time"
                                        + (" (per-pixel maps; the values above are medians)"
                                           if _is_map(stated["bkg_rms"]) or _is_map(stated["exposure"]) else ""),
                      "correlation_kernel": None if kernel is None else np.round(kernel, 4).tolist(),
                      "correlation_note": None if kernel is None else
                      "background noise is this kernel convolved with white noise; the likelihood whitens it"},
            "masked_pixels": 0 if task.data_mask is None else int(np.sum(task.data_mask == 0)),
            "sky_statistics": _sky_stats(task.data, self._usable),
            "budget": {"total": self.budget.total, "remaining": self.budget.remaining,
                       "unit": "gradient evaluations x (1 + n_free_params / 10)"},
            "max_turns": self.lc.max_turns,
            "dsl": describe_dsl(self.lc.level, self.cfg),
            "tools": {k: v for k, v in TOOLS_HELP.items() if k != "compare" or self.lc.compare_tool},
            "claims_required": list(self.lc.claims),
        }
        if self.visual:
            obs["image"]["data_png"] = image_png(task.data, grid.pixel_scale, "data", rms)
            obs["psf"]["png"] = psf_png(task.psf, grid.pixel_scale)
        return obs

    # --- tool dispatch -----------------------------------------------------------------------------------------
    def call(self, action: dict[str, Any]) -> dict[str, Any]:
        """Run one tool call; every call is one turn. Errors come back as {"ok": false, "error": ...}."""
        if self.done:
            return {"ok": False, "error": "episode is over"}
        self.turns += 1
        tool = action.get("tool") if isinstance(action, dict) else None
        try:
            if tool == "fit":
                result = self.fit(action.get("spec"), action.get("method", "MAP"), action.get("init"))
            elif tool == "compare":
                result = self.compare(action.get("fit_a"), action.get("fit_b"))
            elif tool == "submit":
                result = self.submit(action.get("fit"), action.get("claims"))
            else:
                result = {"ok": False, "error": f"unknown tool {tool!r}; use one of {list(TOOLS_HELP)}: "
                                                + " | ".join(TOOLS_HELP.values())}
        except (SpecError, ClaimsError) as err:
            result = {"ok": False, "error": str(err), "errors": err.errors}
        except BudgetExceeded as err:
            result = {"ok": False, "error": str(err)}
        except ToolError as err:
            result = {"ok": False, "error": str(err)}
        if not self.done and self.turns >= self.lc.max_turns:
            self.forfeit()
            result["episode_over"] = f"turn limit {self.lc.max_turns} reached without a submission; score 0"
        result["turns_remaining"] = max(self.lc.max_turns - self.turns, 0)
        result["budget_remaining"] = self.budget.remaining
        self.transcript.append({"turn": self.turns, "action": action, "result": _strip_images(result)})
        return result

    def count_invalid_reply(self, error: str) -> dict[str, Any]:
        """A reply that held no parseable action still uses a turn, so a model cannot stall forever."""
        self.turns += 1
        result: dict[str, Any] = {"ok": False, "error": error}
        if self.turns >= self.lc.max_turns:
            self.forfeit()
            result["episode_over"] = f"turn limit {self.lc.max_turns} reached without a submission; score 0"
        result["turns_remaining"] = max(self.lc.max_turns - self.turns, 0)
        result["budget_remaining"] = self.budget.remaining
        self.transcript.append({"turn": self.turns, "action": None, "result": result})
        return result

    # --- fit ---------------------------------------------------------------------------------------------------
    def fit(self, spec: Any, method: str = "MAP", init: str | None = None) -> dict[str, Any]:
        spec = validate_spec(spec, self.lc.level, method, self.cfg, self.task.geometry)
        if init is not None:
            self._require_fit("init", init)
        n_free = count_free_params(spec)
        cost = fit_cost(n_free, method, spec["inference"], self.cfg)
        if cost > self.budget.remaining:
            raise BudgetExceeded(
                f"this fit costs {cost} units ({n_free} free params, {spec['inference']['steps']} steps, {method}) "
                f"but only {self.budget.remaining} remain. Use fewer steps, MAP, fewer VI samples, mean_field, "
                "or a smaller model.")
        record = self.run_normalized(spec, method, init)
        self.budget.charge(cost, record.fit_id)
        record.cost = cost
        record.summary["cost"] = cost
        return {"ok": True, **_public(record)}

    def run_normalized(self, spec: dict[str, Any], method: str, init: str | None = None) -> FitRecord:
        """Fit an already-normalized spec and store it, without validation or charge. Category tests call this
        directly to fit truth-only structures (multipoles) the DSL refuses."""
        task = self.task
        scale = task.geometry.pixel_scale
        reused = None
        if init is not None:
            old = self.fits[init]
            reused = _reuse_params(old.spec, old.summary["_point_params"], spec)
        clean = np.where(self._usable, task.data, 0.0)  # masked interlopers must not drive the inits
        defaults = default_init(spec, clean, _typical(task.noise_stated["bkg_rms"]), scale)
        init_values = resolve_init(spec, defaults, reused)
        problem = build_problem(spec, init_values, task.data, task.psf, task.inv_transfer, task.noise_stated, scale,
                                shapelet_prior_sigma(clean), task.data_mask,
                                default_init=resolve_init({**spec, "init": {}}, defaults),
                                solve_linear=self.cfg.inference["linear_amplitudes"])
        outcome = run_fit(spec, method, problem, task.geometry)
        fit_id = f"fit_{len(self.fits) + 1}"
        record = self._record(fit_id, spec, method, outcome, problem, count_free_params(spec), 0)
        self.fits[fit_id] = record
        return record

    def _record(self, fit_id, spec, method, outcome: FitOutcome, problem, n_free, cost) -> FitRecord:
        layout = build_layout(spec)
        point = theta_to_params(layout, outcome.theta_point)
        main = main_mass_index(spec)
        theta_e = point[f"mass.{main}.theta_E"]
        center = (point[f"mass.{main}.center_x"], point[f"mass.{main}.center_y"])
        diag, maps = compute_diagnostics(
            self.task.data, outcome.model_image, outcome.variance_fit, outcome.variance_stated, problem["mask"],
            self.task.inv_transfer, self.task.geometry.pixel_scale, theta_e, center, n_free, outcome.log_likelihood,
            problem["bkg_rms"])
        posterior = {}
        for e in layout.entries:
            if e.section == "noise" and spec["noise"]["model"] != "free":
                continue
            sl = slice(e.offset, e.offset + e.size)
            mean, std, pt = outcome.theta_mean[sl], outcome.theta_std[sl], outcome.theta_point[sl]
            if e.size == 1:
                entry = {"mean": _r(mean[0]), "std": _r(std[0]), "point": _r(pt[0])}
                if e.path in spec.get("fixed", {}):
                    entry["fixed"] = True
                if e.path in spec.get("tied", {}):
                    entry["tied_to"] = spec["tied"][e.path]
                side = bound_side(pt[0], problem, e.offset)
                if side:
                    entry["at_bound"] = side
                posterior[e.path] = entry
            else:
                posterior[e.path] = {"n": e.size, "norm": _r(float(np.linalg.norm(mean))),
                                     "max_abs_over_std": _r(float(np.max(np.abs(mean) / np.maximum(std, 1e-9))))}
        pix = self.task.geometry.pixel_scale
        summary = {
            "fit_id": fit_id,
            "method": method,
            "structure": layout.structure_key,
            "status": outcome.status,
            "converged": outcome.converged,
            "cost": cost,
            "posterior": posterior,
            "derived": _derived(spec, point, outcome, layout),
            **{k: diag[k] for k in ("chi2_reduced", "bic", "log_likelihood", "n_free_params", "residual_peaks",
                                    "ring_harmonics", "radial_residual_profile", "radial_contrast_significance",
                                    "arc_residual_coherence", "center_mean_residual")},
            "elbo": None if outcome.elbo is None else round(outcome.elbo, 2),
            "laplace_ok": outcome.laplace_ok,
            **({"start_log_posteriors": outcome.start_log_posteriors} if outcome.start_log_posteriors else {}),
            "images": {
                "model_png": image_png(outcome.model_image, pix, f"{fit_id} model",
                                       _typical(self.task.noise_stated["bkg_rms"])),
                "residual_png": residual_png(maps["residual_fit"], pix, f"{fit_id} normalized residuals", theta_e,
                                             center, diag["residual_peaks"]),
            } if self.visual else {},
            "_point_params": point,
            "_timing": {"compile_seconds": outcome.compile_seconds, "fit_seconds": outcome.fit_seconds},
        }
        return FitRecord(fit_id, spec, method, outcome, diag, cost, summary)

    # --- compare -----------------------------------------------------------------------------------------------
    def compare(self, fit_a: str, fit_b: str) -> dict[str, Any]:
        if not self.lc.compare_tool:
            raise ToolError(f"compare is not available at level {self.lc.level}; compare the fits' bic and "
                            "chi2_reduced yourself")
        self._require_fit("fit_a", fit_a)
        self._require_fit("fit_b", fit_b)
        a, b = self.fits[fit_a].summary, self.fits[fit_b].summary
        regions = {k: (None if a["chi2_reduced"]["regions"][k] is None or b["chi2_reduced"]["regions"][k] is None
                       else round(b["chi2_reduced"]["regions"][k] - a["chi2_reduced"]["regions"][k], 3))
                   for k in a["chi2_reduced"]["regions"]}
        both_vi = a["elbo"] is not None and b["elbo"] is not None
        return {
            "ok": True, "fit_a": fit_a, "fit_b": fit_b,
            "delta_bic": round(b["bic"] - a["bic"], 2),
            "delta_elbo": round(b["elbo"] - a["elbo"], 2) if both_vi else None,
            "delta_log_likelihood": round(b["log_likelihood"] - a["log_likelihood"], 2),
            "delta_n_free_params": b["n_free_params"] - a["n_free_params"],
            "delta_chi2_reduced": round(b["chi2_reduced"]["overall"] - a["chi2_reduced"]["overall"], 3),
            "delta_chi2_regions": regions,
            "note": "deltas are fit_b minus fit_a; negative delta_bic and positive delta_elbo favour fit_b"
                    + ("" if both_vi else "; delta_elbo needs two VI fits"),
        }

    # --- submit ------------------------------------------------------------------------------------------------
    def submit(self, fit: str, claims: Any) -> dict[str, Any]:
        self._require_fit("fit", fit)
        claims = validate_claims(claims, self.lc.level, self.cfg)
        self.result = self._finish(self.fits[fit], claims)
        self.done = True
        return {"ok": True, "episode_over": True, **self.agent_feedback()}

    def evaluate(self, fit_id: str, claims: dict[str, Any]) -> dict[str, Any]:
        """Score a stored fit with these claims without ending the episode (runner-side tests only)."""
        submission = self.submission_summary(self.fits[fit_id], claims)
        return score_episode(self.lc.level, self.truth(), submission, self.budget.unused_fraction, self.cfg)

    def forfeit(self) -> dict[str, Any]:
        """End the episode without a submission (score 0) if it is still running; return its result."""
        if not self.done:
            self.result = self._finish(None, None)
            self.done = True
        return self.result

    def _require_fit(self, field: str, fit_id: Any) -> str:
        if not isinstance(fit_id, str) or fit_id not in self.fits:
            raise ToolError(f"{field}: no fit {fit_id!r}; give one of the fit ids {sorted(self.fits)}")
        return fit_id

    def truth(self) -> dict[str, Any]:
        if self.task.is_real:
            raise ValueError("a real system has no truth; it is scored against its expert reference")
        if self._truth_summary is None:
            self._truth_summary = truth_summary(self.task)
        return self._truth_summary

    def submission_summary(self, record: FitRecord, claims: dict[str, Any]) -> dict[str, Any]:
        """What the scorer reads of a submitted fit: its claims and point values, plus the residual checks for a real
        system or the convergence profile and held-out likelihood for a simulated one."""
        spec, out = record.spec, record.outcome
        layout = build_layout(spec)
        mean = theta_to_params(layout, out.theta_mean)
        std = theta_to_params(layout, out.theta_std)
        main = main_mass_index(spec)
        post = {"theta_E": [mean[f"mass.{main}.theta_E"], std[f"mass.{main}.theta_E"]]}
        shear_i = find_component(spec, "mass", "SHEAR")
        for name in ("gamma1", "gamma2"):
            post[name] = [mean[f"mass.{shear_i}.{name}"], std[f"mass.{shear_i}.{name}"]] if shear_i is not None \
                else [0.0, 0.0]
        src = find_component(spec, "source", "SERSIC")
        post["source_x"] = [mean[f"source.{src}.center_x"], std[f"source.{src}.center_x"]]
        post["source_y"] = [mean[f"source.{src}.center_y"], std[f"source.{src}.center_y"]]
        base = {"claims": claims, "theta_E": post["theta_E"][0], "shear": [post["gamma1"][0], post["gamma2"][0]],
                "source_position": [post["source_x"][0], post["source_y"][0]], "posterior": post}
        if self.task.is_real:
            return {**base, "residuals": self._real_residuals(record)}
        truth = self.truth()
        kappa = convergence_profile(spec, out.theta_point, tuple(truth["center"]), np.asarray(truth["kappa_radii"]),
                                    self.task.geometry, self.task.psf.shape)
        t = self.task.truth
        ones = np.ones_like(self.task.data)
        ll_fit = log_likelihood_numpy(self.task.heldout, out.model_image, ones, self.task.inv_transfer,
                                      t.noise_true["bkg_rms"], t.noise_true["exposure"])
        ll_truth = log_likelihood_numpy(self.task.heldout, self.task.noiseless, ones, self.task.inv_transfer,
                                        t.noise_true["bkg_rms"], t.noise_true["exposure"])
        return {**base, "kappa_profile": kappa.tolist(),
                "heldout": {"loglik_fit": ll_fit, "loglik_truth": ll_truth, "n_pix": ones.size}}

    def _real_residuals(self, record: FitRecord) -> dict[str, float]:
        """Residual checks for real-system scoring: inside `aperture_theta_e` expert Einstein radii of the fitted
        centre and under the data's own mask, so neither the agent's mask nor the cutout size moves them."""
        task, out, spec = self.task, record.outcome, record.spec
        grid = task.geometry
        point = theta_to_params(build_layout(spec), out.theta_point)
        main = main_mass_index(spec)
        center = (point[f"mass.{main}.center_x"], point[f"mass.{main}.center_y"])
        x, y = pixel_coordinates(grid.npix, grid.pixel_scale)
        radius = self.cfg.real_eval["aperture_theta_e"] * float(task.reference["theta_E"])
        mask = ((np.hypot(x - center[0], y - center[1]) <= radius) & self._usable).astype(float)
        diag, _ = compute_diagnostics(
            task.data, out.model_image, out.variance_fit, out.variance_stated, mask, task.inv_transfer,
            grid.pixel_scale, point[f"mass.{main}.theta_E"], center, count_free_params(spec), out.log_likelihood,
            noise_map(task.noise_stated["bkg_rms"], task.data.shape))
        return {"chi2_stated": float(diag["chi2_reduced"]["under_stated_noise"]),
                "max_peak_significance": max((abs(float(p["significance"])) for p in diag["residual_peaks"]),
                                             default=0.0),
                "max_harmonic_significance": max((float(h["significance"]) for h in diag["ring_harmonics"].values()),
                                                 default=0.0)}

    def agent_feedback(self) -> dict[str, Any]:
        """What the agent and the training loop may see of a finished episode. A real system shows only its score
        and verdict: the components and per-claim results would reveal the expert model across repeated episodes."""
        keys = ("score", "modeled") if self.task.is_real else ("score", "components", "claims")
        return {k: self.result[k] for k in keys}

    def _finish(self, record: FitRecord | None, claims: dict[str, Any] | None) -> dict[str, Any]:
        submission = None if record is None else self.submission_summary(record, claims)
        common = {"fit": None if record is None else record.fit_id, "turns": self.turns,
                  "budget_spent": self.budget.spent, "submission": submission}
        if self.task.is_real:
            return {**score_real(self.task.reference, submission, self.cfg), **common, "truth_flags": None,
                    "confounder": None}
        truth = self.truth()
        scored = score_episode(self.lc.level, truth, submission, self.budget.unused_fraction, self.cfg)
        return {**scored, **common, "truth_flags": truth["flags"], "confounder": self.task.truth.confounder}


def _typical(value: Any) -> float:
    """A stated noise quantity as one number: itself, or a map's median."""
    return float(np.median(value))


def _is_map(value: Any) -> bool:
    return np.ndim(value) > 0


def _r(x: float) -> float:
    return round(float(x), 5)


def _public(record: FitRecord) -> dict[str, Any]:
    return {k: v for k, v in record.summary.items() if not k.startswith("_")}


def _strip_images(result: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in result.items() if k != "images"}


def _derived(spec, point, outcome, layout) -> dict[str, Any]:
    out = {}
    main = main_mass_index(spec)
    mass_phi = None
    for i, comp in enumerate(spec["mass"]):
        if comp["type"] in ("SIE", "EPL"):
            e1, e2 = point[f"mass.{i}.e1"], point[f"mass.{i}.e2"]
            c = math.hypot(e1, e2)
            mass_phi = math.degrees(math.atan2(e2, e1) / 2) % 180
            out[f"mass.{i}"] = {"q": _r((1 - c) / (1 + c)), "position_angle_deg": round(mass_phi, 1)}
        if comp["type"] == "SHEAR":
            g1, g2 = point[f"mass.{i}.gamma1"], point[f"mass.{i}.gamma2"]
            phi = math.degrees(math.atan2(g2, g1) / 2) % 180
            d = {"gamma_ext": _r(math.hypot(g1, g2)), "angle_deg": round(phi, 1)}
            if mass_phi is not None:
                mis = abs(phi - mass_phi) % 180
                d["misalignment_with_mass_deg"] = round(min(mis, 180 - mis), 1)
            out[f"mass.{i}"] = d
        if comp["type"] == "SUBHALO":
            e = layout.entry(f"mass.{i}.theta_E")
            m, s = outcome.theta_mean[e.offset], outcome.theta_std[e.offset]
            out[f"mass.{i}"] = {"theta_E_over_std": _r(m / max(s, 1e-9))}
    for i in range(len(spec.get("lens_light", []))):
        out[f"lens_light.{i}"] = {
            "offset_from_mass_center_arcsec": _r(math.hypot(
                point[f"lens_light.{i}.center_x"] - point[f"mass.{main}.center_x"],
                point[f"lens_light.{i}.center_y"] - point[f"mass.{main}.center_y"]))}
    return out
