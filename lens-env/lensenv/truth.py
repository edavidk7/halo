"""Ground-truth sampling: lens systems as DSL-shaped specs plus parameter values, in pure numpy.

Every random draw happens in a fixed order whatever the feature flags are, so two tasks that share a seed and
differ in one flag differ only in that feature: that is how counterfactual pairs are built. Parameter draws are
salted with `LENSENV_TRUTH_SALT`, which only the runner holds, so the seed alone does not reveal the truth.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from lensenv.components import build_layout
from lensenv.levels import EnvConfig, get_config

DEV_SALT = "lensenv-dev-salt"
SALT_FILE = Path.home() / ".lensenv_salt"  # exists only on the runner; see colab/make_salt.py
CONFOUNDER_PROBABILITY = 0.25
GAUSSIAN_STAMP = 0.88  # arcsec across the PSF kernel; 11 pixels at 0.08"
MOFFAT_STAMP = 1.2  # wider for the wings; 15 pixels at 0.08"
CONFOUNDER_FLAGS = {
    # A clumpy source with no subhalo: localized arc residuals that a subhalo must not explain.
    "clumpy_source_no_subhalo": {"G": True, "D": False},
    # Wrong stated noise on an otherwise simple system: chi2 off with no structure to model.
    "wrong_noise_simple": {"A": False, "B": False, "C": True, "D": False, "E": False, "F": False, "G": False,
                           "H": False},
}


# Each confounder is evaluated beside the task that differs from it in the decision it tempts the agent to get
# wrong: the clumpy source beside the same system with a real subhalo, the wrong noise beside the right noise.
CONFOUNDER_COUNTERPART = {"clumpy_source_no_subhalo": {"D": True}, "wrong_noise_simple": {"C": False}}
CONFOUNDER_EVERY = 4  # every 4th pair of an evaluation set is a confounder pair, at levels that have them


def truth_salt() -> str:
    """The secret that salts every truth draw and anonymous id: LENSENV_TRUTH_SALT, else the runner's salt file,
    else the public dev salt. Only the runner holds a real one, so an agent with this code cannot recompute a
    truth."""
    if "LENSENV_TRUTH_SALT" in os.environ:
        return os.environ["LENSENV_TRUTH_SALT"]
    return SALT_FILE.read_text().strip() if SALT_FILE.exists() else DEV_SALT


def _rng(*parts: Any) -> np.random.Generator:
    digest = hashlib.sha256(json.dumps([*parts, truth_salt()], sort_keys=True).encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


def check_seed(seed: int, split: str, config: EnvConfig | None = None) -> None:
    cfg = config or get_config()
    if split not in cfg.splits:
        raise ValueError(f"split {split!r} is not one of {sorted(cfg.splits)}")
    lo, hi = cfg.splits[split]
    if not lo <= seed < hi:
        raise ValueError(f"seed {seed} is outside the {split} range [{lo}, {hi}); train and eval are disjoint by seed")


def _ellipticity(q: float, phi: float) -> tuple[float, float]:
    e = (1.0 - q) / (1.0 + q)
    return e * float(np.cos(2 * phi)), e * float(np.sin(2 * phi))


def gaussian_psf(fwhm: float, pixel_scale: float, size: int) -> np.ndarray:
    sigma = fwhm / 2.3548 / pixel_scale
    c = (size - 1) / 2
    y, x = np.mgrid[:size, :size] - c
    k = np.exp(-0.5 * (x**2 + y**2) / sigma**2)
    return k / k.sum()


def moffat_psf(fwhm: float, beta: float, e: float, angle: float, wing_frac: float, wing_offset: tuple[float, float],
               pixel_scale: float, size: int) -> np.ndarray:
    """Elliptical Moffat core plus a faint copy offset by `wing_offset` arcsec, an asymmetric PSF like a real
    space-telescope one."""
    alpha = fwhm / (2 * np.sqrt(2 ** (1 / beta) - 1)) / pixel_scale
    c = (size - 1) / 2
    y, x = np.mgrid[:size, :size] - c

    def core(dx: float, dy: float) -> np.ndarray:
        xr = (x - dx) * np.cos(angle) + (y - dy) * np.sin(angle)
        yr = -(x - dx) * np.sin(angle) + (y - dy) * np.cos(angle)
        r2 = xr**2 / (1 - e) + yr**2 * (1 - e)
        return (1 + r2 / alpha**2) ** (-beta)

    k = core(0.0, 0.0)
    wing = core(wing_offset[0] / pixel_scale, wing_offset[1] / pixel_scale)
    k = k / k.sum() + wing_frac * wing / wing.sum()
    return k / k.sum()


def correlated_noise_kernel(c1: float) -> np.ndarray:
    """3x3 kernel with a positive transfer function (min 1 - 2 c1), so whitening is well defined."""
    c2 = c1 / 2
    return np.array([[c2, c1, c2], [c1, 1.0, c1], [c2, c1, c2]])


@dataclass
class TruthModel:
    level: int
    categories: tuple[str, ...]
    seed: int
    split: str
    flags: dict[str, bool]
    confounder: str | None
    spec: dict[str, Any]
    params: dict[str, Any]
    noise_true: dict[str, float]
    noise_stated: dict[str, float]
    noise_kind: str | None  # which stated value is wrong under category C
    psf: np.ndarray
    noise_kernel: np.ndarray | None
    arc_peak_snr: float  # over the total noise at the arc peak
    poisson_share: float  # Poisson over background variance at the arc peak
    lens_light_peak_snr: float
    noise_seeds: dict[str, int]
    attempt: int = 0  # the redraw that made this system: a labelled feature must be detectable
    task_id: str = ""
    extras: dict[str, Any] = field(default_factory=dict)

    @property
    def mass_family(self) -> str:
        return self.spec["mass"][0]["type"]

    @property
    def theta_E(self) -> float:
        return float(self.params["mass.0.theta_E"])

    def subhalo_positions(self) -> list[list[float]]:
        out = []
        for i, comp in enumerate(self.spec["mass"]):
            if comp["type"] == "SUBHALO":
                out.append([float(self.params[f"mass.{i}.center_x"]), float(self.params[f"mass.{i}.center_y"])])
        return out

    def shear(self) -> list[float]:
        for i, comp in enumerate(self.spec["mass"]):
            if comp["type"] == "SHEAR":
                return [float(self.params[f"mass.{i}.gamma1"]), float(self.params[f"mass.{i}.gamma2"])]
        return [0.0, 0.0]

    def source_position(self) -> list[float]:
        i = next(i for i, c in enumerate(self.spec["source"]) if c["type"] == "SERSIC")
        return [float(self.params[f"source.{i}.center_x"]), float(self.params[f"source.{i}.center_y"])]


def sample_flags(level: int, categories: list[str] | tuple[str, ...], seed: int,
                 config: EnvConfig | None = None, with_confounder: bool = True) -> tuple[dict[str, bool], str | None]:
    """Feature flags for the active categories (Bernoulli 1/2 each), and at level 2+ (with_confounder) sometimes a
    confounder, whose flag pattern then overrides them."""
    cfg = config or get_config()
    lc = cfg.level(level)
    bad = [c for c in categories if c not in lc.categories]
    if bad:
        raise ValueError(f"categories {bad} are not part of level {level} (it has {list(lc.categories)})")
    rng = _rng("flags", level, sorted(categories), seed)
    flags = {c: bool(rng.random() < 0.5) for c in sorted(categories)}
    confounder = None
    eligible = [name for name in lc.confounders if set(CONFOUNDER_FLAGS[name]) & set(categories)]
    if with_confounder and eligible and rng.random() < CONFOUNDER_PROBABILITY:
        confounder = eligible[int(rng.integers(len(eligible)))]
        flags.update({c: v for c, v in CONFOUNDER_FLAGS[confounder].items() if c in categories})
    return flags, confounder


def sample_truth(level: int, categories: list[str] | tuple[str, ...], seed: int, split: str = "train",
                 flags: dict[str, bool] | None = None, confounder: str | None = None,
                 config: EnvConfig | None = None, attempt: int = 0) -> TruthModel:
    """Sample one lens system. `flags` overrides the sampled feature flags (used for counterfactual pairs);
    `attempt` > 0 redraws every parameter under the same flags."""
    cfg = config or get_config()
    lc = cfg.level(level)
    check_seed(seed, split, cfg)
    categories = tuple(sorted(categories))
    sampled, sampled_conf = sample_flags(level, categories, seed, cfg)
    if flags is None:
        flags, confounder = sampled, sampled_conf
    elif confounder is not None:
        flags = {**flags, **{c: v for c, v in CONFOUNDER_FLAGS[confounder].items() if c in categories}}
    flags = {c: bool(flags.get(c, False)) for c in "ABCDEFGH"}
    for c in "ABCDEFGH":
        if c not in categories:
            flags[c] = False

    # Fixed-order draws: independent of the flags.
    r = _rng("params", level, seed) if attempt == 0 else _rng("params", level, seed, attempt)
    t = lc.truth
    grid = lc.geometry
    scale = grid.pixel_scale
    theta_E = r.uniform(1.0, 1.5)
    lens_c = r.uniform(-0.05, 0.05, 2)
    q_mass, phi_mass = r.uniform(0.6, 0.85), r.uniform(0, np.pi)
    slope = 2.0 + r.choice([-1, 1]) * r.uniform(0.15, 0.3)
    g_ext = r.uniform(0.04, 0.09)
    phi_shear = phi_mass + r.choice([-1, 1]) * np.deg2rad(r.uniform(30, 60))
    beta_r, beta_phi = r.uniform(0.08, 0.3), r.uniform(0, 2 * np.pi)
    src_R, src_n, src_q, src_phi = r.uniform(0.12, 0.3), r.uniform(0.8, 2.5), r.uniform(0.6, 0.95), r.uniform(0, np.pi)
    arc_snr = r.uniform(*t["arc_peak_snr"])
    sub_theta = r.uniform(*t["subhalo_theta_e"])
    sub_dphi, sub_dr = np.deg2rad(r.uniform(-25, 25)), r.uniform(-0.05, 0.05)
    ll_R, ll_n = r.uniform(0.5, 1.0), r.uniform(2.5, 4.0)
    ll_q = float(np.clip(q_mass * r.uniform(0.9, 1.1), 0.5, 0.95))
    ll_phi, ll_dc = phi_mass + np.deg2rad(r.normal(0, 5)), r.normal(0, 0.01, 2)
    ll_snr = r.uniform(20, 60)
    clumps = [(r.uniform(0.05, 0.25), r.uniform(0, 2 * np.pi), r.uniform(0.03, 0.06), r.uniform(0.4, 1.0))
              for _ in range(3)]
    a3, phi3 = r.uniform(0.01, 0.025) * theta_E, r.uniform(-np.pi, np.pi)
    a4, phi4 = r.uniform(0.015, 0.035) * theta_E, r.uniform(-np.pi, np.pi)
    bkg_rms = r.uniform(0.8, 1.2)
    poisson_share = r.uniform(*t["poisson_share"])
    kind_draw = r.random()
    noise_kind = "rms" if kind_draw < 0.5 or "exposure" not in t["noise_mismatch"] else "exposure"
    rms_factor = r.uniform(0.55, 0.75) if r.random() < 0.5 else r.uniform(1.4, 1.8)
    exp_factor = r.uniform(0.2, 0.35) if r.random() < 0.5 else r.uniform(3.0, 5.0)
    psf_fwhm = r.uniform(0.10, 0.16)
    moffat = (r.uniform(0.12, 0.18), r.uniform(2.5, 4.0), r.uniform(0.0, 0.1), r.uniform(0, np.pi),
              r.uniform(0.02, 0.05), (r.uniform(-0.12, 0.12), r.uniform(-0.12, 0.12)))  # wing offset, arcsec
    corr_c1 = r.uniform(0.15, 0.25)
    noise_seeds = {"data": int(r.integers(2**31)), "heldout": int(r.integers(2**31))}

    main = "EPL" if flags["E"] else ("SIE" if flags["A"] else "SIS")
    mass: list[dict[str, Any]] = [{"type": main}]
    params: dict[str, Any] = {"mass.0.theta_E": theta_E, "mass.0.center_x": lens_c[0], "mass.0.center_y": lens_c[1]}
    if main in ("SIE", "EPL"):
        q = q_mass if flags["A"] else 1.0
        params["mass.0.e1"], params["mass.0.e2"] = _ellipticity(q, phi_mass)
    if main == "EPL":
        params["mass.0.gamma"] = slope
    if flags["B"]:
        i = len(mass)
        mass.append({"type": "SHEAR"})
        params[f"mass.{i}.gamma1"] = g_ext * np.cos(2 * phi_shear)
        params[f"mass.{i}.gamma2"] = g_ext * np.sin(2 * phi_shear)
    if flags["D"]:
        i = len(mass)
        mass.append({"type": "SUBHALO"})
        # The source's major image lies on the source's side at about theta_E + beta: put the subhalo on that arc.
        r_sub = theta_E + 0.6 * beta_r + sub_dr
        params[f"mass.{i}.theta_E"] = sub_theta
        params[f"mass.{i}.center_x"] = lens_c[0] + r_sub * np.cos(beta_phi + sub_dphi)
        params[f"mass.{i}.center_y"] = lens_c[1] + r_sub * np.sin(beta_phi + sub_dphi)
    if flags["H"]:
        for m, a, phi in ((3, a3, phi3), (4, a4, phi4)):
            i = len(mass)
            mass.append({"type": "MULTIPOLE", "m": m})
            params.update({f"mass.{i}.a_m": a, f"mass.{i}.phi_m": phi,
                           f"mass.{i}.center_x": lens_c[0], f"mass.{i}.center_y": lens_c[1]})

    lens_light: list[dict[str, Any]] = []
    if flags["F"]:
        lens_light.append({"type": "SERSIC"})
        e1, e2 = _ellipticity(ll_q, ll_phi)
        params.update({"lens_light.0.amp": 1.0, "lens_light.0.R_sersic": ll_R, "lens_light.0.n_sersic": ll_n,
                       "lens_light.0.e1": e1, "lens_light.0.e2": e2,
                       "lens_light.0.center_x": lens_c[0] + ll_dc[0], "lens_light.0.center_y": lens_c[1] + ll_dc[1]})

    src_x, src_y = lens_c[0] + beta_r * np.cos(beta_phi), lens_c[1] + beta_r * np.sin(beta_phi)
    source: list[dict[str, Any]] = [{"type": "SERSIC"}]
    e1, e2 = _ellipticity(src_q, src_phi)
    params.update({"source.0.amp": 1.0, "source.0.R_sersic": src_R, "source.0.n_sersic": src_n,
                   "source.0.e1": e1, "source.0.e2": e2, "source.0.center_x": src_x, "source.0.center_y": src_y})
    if flags["G"]:
        # Clump peak brightness = cflux/2 of the Sersic's central surface brightness (amp 1 at R_sersic).
        center_sb = np.exp(2 * src_n - 1 / 3 + 4 / (405 * src_n))
        for k, (cr, cphi, csig, cflux) in enumerate(clumps, start=1):
            source.append({"type": "GAUSSIAN"})
            params.update({f"source.{k}.amp": 0.5 * cflux * center_sb * 2 * np.pi * csig**2,
                           f"source.{k}.sigma": csig,
                           f"source.{k}.center_x": src_x + cr * np.cos(cphi),
                           f"source.{k}.center_y": src_y + cr * np.sin(cphi)})

    spec = {"mass": mass, "lens_light": lens_light, "source": source, "noise": {"model": "given"},
            "init": {}, "priors": {}, "fixed": {}, "tied": {}}
    params["noise.log_bkg_scale"] = 0.0
    params["noise.log_exposure_scale"] = 0.0
    layout = build_layout(spec)
    missing = [p for p in layout.paths() if p not in params]
    if missing:
        raise AssertionError(f"truth sampler left parameters unset: {missing}")
    params = {k: float(v) for k, v in params.items()}

    # Peak counts arc_snr * rms * sqrt(1 + share) (tasks.build_task) carry Poisson variance share * rms^2.
    exposure = arc_snr * np.sqrt(1 + poisson_share) / (poisson_share * bkg_rms)
    noise_true = {"bkg_rms": float(bkg_rms), "exposure": float(exposure)}
    noise_stated = dict(noise_true)
    if flags["C"]:
        if noise_kind == "rms":
            noise_stated["bkg_rms"] = float(bkg_rms * rms_factor)
        else:
            noise_stated["exposure"] = float(exposure * exp_factor)

    if t["psf"] == "moffat":
        psf = moffat_psf(*moffat, pixel_scale=scale, size=grid.stamp_size(MOFFAT_STAMP))
    else:
        psf = gaussian_psf(psf_fwhm, scale, size=grid.stamp_size(GAUSSIAN_STAMP))
    noise_kernel = correlated_noise_kernel(corr_c1) if t["correlated_noise"] else None

    truth = TruthModel(level=level, categories=categories, seed=seed, split=split, flags=flags,
                       confounder=confounder, spec=spec, params=params, noise_true=noise_true,
                       noise_stated=noise_stated, noise_kind=noise_kind if flags["C"] else None, psf=psf,
                       noise_kernel=noise_kernel, arc_peak_snr=float(arc_snr),
                       poisson_share=float(poisson_share), lens_light_peak_snr=float(ll_snr),
                       noise_seeds=noise_seeds, attempt=attempt)
    ident = json.dumps([level, list(categories), seed, split, flags, confounder, truth_salt()]
                       + ([attempt] if attempt else []), sort_keys=True)
    truth.task_id = hashlib.sha256(ident.encode()).hexdigest()[:16]
    return truth


def accept_all(truth: TruthModel) -> bool:
    """An `accept` that keeps every draw: for checks of the sampler itself, never for episodes."""
    return True


def draw_truth(level: int, categories: list[str] | tuple[str, ...], seed: int, split: str,
               accept: Callable[[TruthModel], bool], flags: dict[str, bool] | None = None,
               confounder: str | None = None, config: EnvConfig | None = None) -> TruthModel:
    """sample_truth's first attempt that `accept` keeps."""
    return _first_accepted(lambda a: (sample_truth(level, categories, seed, split, flags, confounder, config, a),),
                           accept, config)[0]


def sample_pair(level: int, category: str, seed: int, categories: list[str] | tuple[str, ...] | None = None,
                split: str = "train", config: EnvConfig | None = None, *, accept: Callable[[TruthModel], bool],
                context: dict[str, bool] | None = None) -> tuple[TruthModel, TruthModel]:
    """Counterfactual pair: same seed and other flags, `category` on in the first and off in the second, from the
    first attempt whose two members `accept` keeps. `context` pins other flags.

    With `categories` None only `category` (and `context`) is active, which isolates it; otherwise the other flags
    are sampled.
    """
    cats = tuple(sorted(set(categories or ()) | {category} | set(context or {})))
    base, _ = sample_flags(level, cats, seed, config, with_confounder=False)
    base.update(context or {})
    return _first_accepted(lambda a: tuple(sample_truth(level, cats, seed, split, flags={**base, category: on},
                                                        config=config, attempt=a) for on in (True, False)),
                           accept, config)


def _first_accepted(draw: Callable[[int], tuple[TruthModel, ...]], accept: Callable[[TruthModel], bool],
                    config: EnvConfig | None) -> tuple[TruthModel, ...]:
    limit = (config or get_config()).detectability["max_draws"]
    for attempt in range(limit):
        truths = draw(attempt)
        if all(accept(t) for t in truths):
            return truths
    raise RuntimeError(f"no draw of {[t.task_id for t in truths]} was accepted in {limit} attempts: a labelled "
                       "feature that is rarely detectable at this level needs a stronger draw, or its category "
                       "should leave the level")


def episode_truths(level: int, n_episodes: int, split: str = "eval", offset: int = 0,
                   config: EnvConfig | None = None, *, accept: Callable[[TruthModel], bool]) -> list[TruthModel]:
    """A balanced episode set: slots of two episodes cycling through the level's categories, the slot's
    category on in one and off in the other (other flags sampled), with every CONFOUNDER_EVERY-th slot a
    confounder beside its counterpart. Every episode has its own seed, so no two share a lens, source or noise
    realization, and the salted order within a slot hides which member carries the feature: an agent that plays
    several episodes cannot read a feature off the difference of two images. Each episode is the first draw of
    its seed that `accept` keeps. Deterministic in (level, split) and `accept`."""
    cfg = config or get_config()
    lc = cfg.level(level)
    cats = list(lc.categories)
    start = cfg.splits[split][0] + offset
    out: list[TruthModel] = []
    k = 0
    while len(out) < n_episodes:
        seed_a, seed_b = start + 2 * k, start + 2 * k + 1
        if lc.confounders and k % CONFOUNDER_EVERY == CONFOUNDER_EVERY - 1:
            name = lc.confounders[(k // CONFOUNDER_EVERY) % len(lc.confounders)]
            base_a, _ = sample_flags(level, cats, seed_a, cfg, with_confounder=False)
            base_b, _ = sample_flags(level, cats, seed_b, cfg, with_confounder=False)
            conf = draw_truth(level, cats, seed_a, split, accept, flags=base_a, confounder=name, config=cfg)
            pattern = {c: v for c, v in CONFOUNDER_FLAGS[name].items() if c in cats}
            counter_flags = {**base_b, **pattern, **CONFOUNDER_COUNTERPART[name]}
            slot = [conf, draw_truth(level, cats, seed_b, split, accept, flags=counter_flags, config=cfg)]
        else:
            category = cats[k % len(cats)]
            slot = [draw_truth(level, cats, seed, split, accept, config=cfg,
                               flags={**sample_flags(level, cats, seed, cfg, with_confounder=False)[0], category: on})
                    for seed, on in ((seed_a, True), (seed_b, False))]
        if _rng("episode_order", level, split, offset, k).random() < 0.5:
            slot.reverse()
        out += slot
        k += 1
    return out[:n_episodes]
