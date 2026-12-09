"""Tasks: what a session observes (data, PSF, stated noise, grid, data mask) and what scores it, either a sampled
truth with a held-out second noise realization or a real system's expert reference.

Brightness is calibrated on a flags-off reference (an SIS lensing the Sersic source alone), so two members of
a counterfactual pair share every amplitude and noise realization and differ only in their feature.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

import numpy as np

from lensenv.components import build_layout
from lensenv.geometry import Geometry
from lensenv.inference import convergence_profile, render_truth
from lensenv.levels import get_config
from lensenv.physics.noise import inverse_transfer, realize_noise
from lensenv.physics.render import theta_vector
from lensenv.real_systems import RealSystem
from lensenv.truth import DEV_SALT, TruthModel, truth_salt


@dataclass
class Task:
    task_id: str
    level: int  # the DSL, budget and claims the episode runs under
    geometry: Geometry
    data: np.ndarray
    psf: np.ndarray
    noise_stated: dict[str, Any]  # bkg_rms and exposure, each a scalar or a per-pixel map
    noise_kernel: np.ndarray | None
    inv_transfer: np.ndarray
    data_mask: np.ndarray | None = None  # 1 = usable pixel; real cutouts mask interlopers and bad pixels
    truth: TruthModel | None = None  # simulated tasks
    heldout: np.ndarray | None = None
    noiseless: np.ndarray | None = None
    reference: dict[str, Any] | None = None  # real tasks: the expert model the submission is scored against

    @property
    def is_real(self) -> bool:
        return self.truth is None


def _reference_spec_params(truth: TruthModel) -> tuple[dict[str, Any], dict[str, Any]]:
    spec = {"mass": [{"type": "SIS"}], "lens_light": [], "source": [{"type": "SERSIC"}],
            "noise": {"model": "given"}}
    params = {k: v for k, v in truth.params.items() if k.startswith("source.0.") or k.startswith("noise.")}
    params.update({k: truth.params[k] for k in ("mass.0.theta_E", "mass.0.center_x", "mass.0.center_y")})
    return spec, params


def build_task(truth: TruthModel) -> Task:
    truth = copy.deepcopy(truth)
    grid = get_config().level(truth.level).geometry
    rms = truth.noise_true["bkg_rms"]
    ref_spec, ref_params = _reference_spec_params(truth)
    ref = render_truth(ref_spec, theta_vector(build_layout(ref_spec), ref_params), truth.psf, grid, lens_light=False)
    src_scale = truth.arc_peak_snr * rms * np.sqrt(1 + truth.poisson_share) / float(ref.max())
    for k in truth.params:
        if k.startswith("source.") and k.endswith(".amp"):
            truth.params[k] *= src_scale
    layout = build_layout(truth.spec)
    if truth.spec["lens_light"]:
        ll = render_truth(truth.spec, theta_vector(layout, truth.params), truth.psf, grid, source=False)
        truth.params["lens_light.0.amp"] *= truth.lens_light_peak_snr * rms / float(ll.max())
    theta = theta_vector(layout, truth.params)
    noiseless = render_truth(truth.spec, theta, truth.psf, grid)
    noise_args = (noiseless, rms, truth.noise_true["exposure"], truth.noise_kernel)
    data = noiseless + realize_noise(truth.noise_seeds["data"], *noise_args)
    heldout = noiseless + realize_noise(truth.noise_seeds["heldout"], *noise_args)
    return Task(task_id=truth.task_id, level=truth.level, geometry=grid, data=data, psf=truth.psf,
                noise_stated=dict(truth.noise_stated), noise_kernel=truth.noise_kernel,
                inv_transfer=inverse_transfer(truth.noise_kernel, data.shape[0]), truth=truth, heldout=heldout,
                noiseless=noiseless)


def real_task(system: RealSystem) -> Task:
    """A real system as a task: its own grid, PSF, noise and mask, scored against its expert reference. The agent
    sees only the anonymous id."""
    cfg = get_config()
    level = int(system.level or cfg.real_eval["level"])
    if not system.is_fake and truth_salt() == DEV_SALT:
        raise ValueError("a real system's anonymous id under the public dev salt can be reversed from catalog names: "
                         "set LENSENV_TRUTH_SALT on the runner")
    unscorable = [c for c in cfg.real_eval["claims"] if c in system.reference.get("claims", {})
                  and c not in cfg.level(level).claims]
    if unscorable:
        raise ValueError(f"{system.anon_id}: level {level} has no claim {unscorable}, which the reference states and "
                         "real_eval scores; run it at a level that has them")
    return Task(task_id=system.anon_id, level=level, geometry=system.geometry, data=system.image, psf=system.psf,
                noise_stated=dict(system.noise), noise_kernel=system.noise_kernel,
                inv_transfer=inverse_transfer(system.noise_kernel, system.geometry.npix), data_mask=system.mask,
                reference=dict(system.reference))


def truth_summary(task: Task) -> dict[str, Any]:
    """Everything the scorer compares a submission with; runner-side only."""
    t = task.truth
    cfg = get_config()
    center = (t.params["mass.0.center_x"], t.params["mass.0.center_y"])
    radii = np.asarray(cfg.scoring["kappa_radii"]) * t.theta_E
    theta = theta_vector(build_layout(t.spec), t.params)
    kappa = convergence_profile(t.spec, theta, center, radii, task.geometry, t.psf.shape)
    g1, g2 = t.shear()
    sx, sy = t.source_position()
    return {
        "flags": dict(t.flags),
        "mass_family": t.mass_family,
        "theta_E": t.theta_E,
        "center": list(center),
        "subhalo_positions": t.subhalo_positions(),
        "shear": [g1, g2],
        "source_position": [sx, sy],
        "kappa_radii": radii.tolist(),
        "kappa_profile": kappa.tolist(),
        "calibration_truth": {"theta_E": t.theta_E, "gamma1": g1, "gamma2": g2, "source_x": sx, "source_y": sy},
    }
