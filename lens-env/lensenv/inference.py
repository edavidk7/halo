"""MAP and variational fits, compiled once per model structure and cached.

Parameters live in an unconstrained space z (sigmoid-bounded or log-sigmoid-bounded; shapelet coefficients
unbounded). The image is linear in the light amplitudes, so at every evaluation the free ones are solved by
weighted least squares (ridge where they have a Gaussian prior) and only the nonlinear parameters move in z.
MAP runs Adam on that profiled log posterior and adds a Laplace approximation over the nonlinear parameters;
VI fits a Gaussian over them. Fixed, tied and solved parameters are masks over one vector, so they never change
the compiled function. Compilation is ahead of time and timed apart from the fit.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from lensenv.components import structure_key
from lensenv.geometry import Geometry
from lensenv.levels import get_config
from lensenv.physics.noise import log_likelihood, variance, whiten
from lensenv.physics.render import Renderer

N_POSTERIOR_SAMPLES = 256
ADAM_B1, ADAM_B2, ADAM_EPS = 0.9, 0.999, 1e-8
FINAL_LR_FRACTION = 0.05  # learning rate decays exponentially to this fraction over the run
CONVERGED_TAIL = 0.25  # fraction of the run whose improvement decides convergence
CONVERGED_NATS = 0.5
INIT_LOG_SIGMA = float(np.log(0.02))
HALF_LOG_2PI = 0.5 * float(np.log(2 * np.pi))
POLISH_STEPS = 20  # Newton steps from the optimizer's point to the joint maximum, at most
POLISH_NATS = 0.01  # a step gaining less ends the polish
POLISH_DAMPING = 1e-3  # added to the Jacobi-scaled curvature
POLISH_MAX_DAMPING = 1e6
NOISE_FACTOR = 10.0  # curvature within this many times the Hessian's asymmetry is numerical noise
EIG_FLOOR = 1e-9  # scaled curvature floor when the Hessian is exactly symmetric
SOLVE_RIDGE = 1e-9  # relative to the Jacobi-scaled normal matrix; keeps an amplitude the data cannot see finite
ACTIVE_SET_ITERS = 8  # primal-dual active-set passes for box-constrained WLS (at most ~5 bounded amps)
JOINT_S_CLIP = 1e-6  # keeps bounded amplitudes strictly inside (low, high) when mapped into z for polish/Laplace


def to_theta(z: jnp.ndarray, p: dict[str, jnp.ndarray]) -> jnp.ndarray:
    s = jax.nn.sigmoid(z)
    lin = p["low"] + (p["high"] - p["low"]) * s
    logv = jnp.exp(p["log_low"] + (p["log_high"] - p["log_low"]) * s)
    raw = jnp.where(p["is_real"] > 0, z, jnp.where(p["is_log"] > 0, logv, lin))
    theta = jnp.where(p["free"] > 0, raw, p["fixed_value"])
    return theta[p["tie_index"]]


def from_theta(theta: jnp.ndarray, p: dict[str, jnp.ndarray]) -> jnp.ndarray:
    """Inverse of `to_theta` on free parameters: bounded values map through logit(sigmoid^-1), real values pass."""
    lin_s = (theta - p["low"]) / jnp.maximum(p["high"] - p["low"], 1e-30)
    log_s = (jnp.log(jnp.maximum(theta, 1e-300)) - p["log_low"]) / jnp.maximum(p["log_high"] - p["log_low"], 1e-30)
    s = jnp.clip(jnp.where(p["is_log"] > 0, log_s, lin_s), JOINT_S_CLIP, 1.0 - JOINT_S_CLIP)
    return jnp.where(p["is_real"] > 0, theta, jnp.log(s) - jnp.log1p(-s))


def moving(p: dict[str, jnp.ndarray]) -> jnp.ndarray:
    """Mask of the parameters the optimizer moves: free and not solved."""
    return p["free"] * (1.0 - p["linear"])


def log_base_density(z: jnp.ndarray, p: dict[str, jnp.ndarray], mask: jnp.ndarray | None = None) -> jnp.ndarray:
    """Log density in z of the bounds' proper prior: uniform in theta on [low, high] for `linear`, log-uniform for
    `log`. With the sigmoid's Jacobian both reduce to log s + log(1 - s); `real` parameters add nothing here."""
    active = moving(p) if mask is None else mask
    bounded = -jax.nn.softplus(-z) - jax.nn.softplus(z)
    return jnp.sum(active * jnp.where(p["is_real"] > 0, 0.0, bounded))


def _masked_solve(precision, rhs, lin):
    """precision^-1 rhs on the rows lin marks, zero elsewhere, through a Jacobi-scaled system."""
    masked = precision * jnp.outer(lin, lin)
    scale = jnp.sqrt(jnp.diag(masked) + (1.0 - lin))
    scaled = masked / jnp.outer(scale, scale) + jnp.diag(1.0 - lin) + SOLVE_RIDGE * jnp.eye(lin.size)
    return jnp.linalg.solve(scaled, (rhs * lin) / scale) / scale * lin


def _box_masked_solve(precision, rhs, lin, bounded, low, high):
    """Box-constrained WLS: min 1/2 a^T P a - r^T a subject to low <= a <= high on `bounded` slots (unbounded on
    the rest of `lin`, zero outside `lin`). Primal-dual active-set converges in 1-3 steps; returns (a, active_free)."""
    def body(state, _):
        active_low, active_high = state
        pinned = active_low * low + active_high * high
        free = lin * (1.0 - active_low) * (1.0 - active_high)
        a_free = _masked_solve(precision, rhs - precision @ pinned, free)
        a = pinned + a_free
        grad = precision @ a - rhs
        viol_low = bounded * free * (a < low)
        viol_high = bounded * free * (a > high)
        next_low = jnp.where(bounded > 0, ((active_low * (grad >= 0.0)) + viol_low) > 0, False).astype(a.dtype)
        next_high = jnp.where(bounded > 0, ((active_high * (grad <= 0.0)) + viol_high) > 0, False).astype(a.dtype)
        next_high = next_high * (1.0 - next_low)
        return (jax.lax.stop_gradient(next_low), jax.lax.stop_gradient(next_high)), None

    zeros = jnp.zeros_like(lin)
    (active_low, active_high), _ = jax.lax.scan(body, (zeros, zeros), None, length=ACTIVE_SET_ITERS)
    pinned = active_low * low + active_high * high
    active_free = lin * (1.0 - active_low) * (1.0 - active_high)
    a = pinned + _masked_solve(precision, rhs - precision @ pinned, active_free)
    a = jnp.where(bounded > 0, jnp.clip(a, low, high), a) * lin
    return a, active_free


def _adam(params, grads, m, v, t, lr):
    """One Adam descent step on matching pytrees; `grads` is the gradient of the quantity to minimize."""
    m = jax.tree.map(lambda a, g: ADAM_B1 * a + (1 - ADAM_B1) * g, m, grads)
    v = jax.tree.map(lambda a, g: ADAM_B2 * a + (1 - ADAM_B2) * g**2, v, grads)
    params = jax.tree.map(
        lambda x, a, b: x - lr * (a / (1 - ADAM_B1**t)) / (jnp.sqrt(b / (1 - ADAM_B2**t)) + ADAM_EPS),
        params, m, v)
    return params, m, v


@dataclass
class FitOutcome:
    method: str
    structure: str
    converged: bool
    status: str
    steps: int
    loss_history: np.ndarray
    theta_point: np.ndarray
    theta_mean: np.ndarray
    theta_std: np.ndarray
    theta_samples: np.ndarray
    log_likelihood: float
    log_posterior: float
    elbo: float | None
    model_image: np.ndarray
    variance_fit: np.ndarray
    variance_stated: np.ndarray
    compile_seconds: float
    fit_seconds: float
    laplace_ok: bool | None = None
    start_log_posteriors: list[float] = field(default_factory=list)  # MAP: every start's final log posterior
    extras: dict[str, Any] = field(default_factory=dict)


class CompiledStructure:
    """Every compiled function of one model structure, compiled on first use and reused after."""

    def __init__(self, spec: dict[str, Any], npix: int, pixel_scale: float, supersampling: int, chunk: int):
        self.renderer = Renderer(spec, npix, pixel_scale, supersampling)
        self.layout = self.renderer.layout
        self.n = self.layout.size
        self.amp_slots = np.asarray(self.layout.amplitude_slots, dtype=int)
        self.chunk = chunk
        self._compiled: dict[tuple, Any] = {}
        self.compile_seconds: dict[tuple, float] = {}

    # --- model terms -------------------------------------------------------------------------------------------
    def _solve(self, theta, p):
        """The solved amplitudes' weighted least-squares values given the rest of theta (zero where an amplitude is
        not solved) and their precision. The weights are the variance at the data, whitened like the likelihood's
        residual."""
        idx = self.amp_slots
        lin = p["linear"][idx]
        kept = theta[idx] * (1.0 - lin)  # fixed, tied or unsolved amplitudes keep their value
        basis = jax.jacfwd(lambda a: self.renderer.image(theta.at[idx].set(a), p["psf"]))(kept)  # exact: linear
        cols = jax.vmap(lambda b: whiten(b, p["inv_transfer"]), in_axes=2, out_axes=2)(basis).reshape(-1, idx.size)
        target = whiten(p["data"] - jnp.tensordot(basis, kept, 1), p["inv_transfer"]).reshape(-1)
        weighted = cols * self._solve_weight(theta, p).reshape(-1, 1)
        prior_prec = lin * p["prior_kind"][idx] / p["prior_sigma"][idx] ** 2
        precision = (weighted.T @ cols + jnp.diag(prior_prec)) * jnp.outer(lin, lin)
        rhs = (weighted.T @ target + prior_prec * p["prior_mu"][idx]) * lin
        bounded = lin * (1.0 - p["is_real"][idx])
        a, active_free = _box_masked_solve(precision, rhs, lin, bounded, p["low"][idx], p["high"][idx])
        return a, precision, active_free

    def _solve_weight(self, theta, p):
        return p["mask"] / variance(p["data"], p["bkg_rms"], p["exposure"], theta[-2], theta[-1])

    def _solved_amplitudes(self, theta, p):
        """_solve's values, differentiable at the cost of two renders per backward pass rather than one per
        amplitude: on the inactive (unclamped) active-set rows F(a, theta) = P a - r = 0, the implicit function
        theorem gives cotangent -grad_theta(lam . F) with lam = P_FF^-1 a_bar_F (zero on pinned bounds)."""
        @jax.custom_vjp
        def solved(th):
            return self._solve(th, p)[0]

        def forward(th):
            a, precision, active_free = self._solve(th, p)
            return a, (th, a, precision, active_free)

        def backward(res, a_bar):
            th, a, precision, active_free = res
            lam = _masked_solve(precision, a_bar * active_free, active_free)
            return (-jax.grad(self._probe_residual)(th, a, lam, p),)

        solved.defvjp(forward, backward)
        return solved(theta)

    def _probe_residual(self, theta, a, lam, p):
        """lam . F(a, theta) up to terms constant in theta: the whitened, weighted product of the probe image
        (amplitudes lam) with the residual at amplitudes a."""
        idx = self.amp_slots
        kept = theta[idx] * (1.0 - p["linear"][idx])
        residual = self.renderer.image(theta.at[idx].set(kept + a), p["psf"]) - p["data"]
        probe = self.renderer.image(theta.at[idx].set(lam), p["psf"])
        return jnp.sum(self._solve_weight(theta, p) * whiten(probe, p["inv_transfer"])
                       * whiten(residual, p["inv_transfer"]))

    def _with_solved(self, theta, p):
        if not self.amp_slots.size:
            return theta
        idx = self.amp_slots
        return theta.at[idx].set(theta[idx] * (1.0 - p["linear"][idx]) + self._solved_amplitudes(theta, p))

    def _terms(self, theta, p):
        model = self.renderer.image(theta, p["psf"])
        ll = log_likelihood(p["data"], model, p["mask"], p["inv_transfer"], p["bkg_rms"], p["exposure"],
                            theta[-2], theta[-1])
        return model, ll

    def _log_post_at(self, theta, z, p, base_mask: jnp.ndarray | None = None):
        _, ll = self._terms(theta, p)
        normal = -0.5 * ((theta - p["prior_mu"]) / p["prior_sigma"]) ** 2 - jnp.log(p["prior_sigma"]) - HALF_LOG_2PI
        return ll + jnp.sum(p["free"] * p["prior_kind"] * normal) + log_base_density(z, p, base_mask)

    def _log_post(self, z, p):
        """Log posterior profiled over the solved amplitudes: what the optimizer and VI move along."""
        return self._log_post_at(self._with_solved(to_theta(z, p), p), z, p)

    def _theta_joint(self, u, p):
        """theta of the joint vector u: bounded solved amplitudes live in z space like every other bounded parameter,
        so Newton polish and Laplace sampling never step outside their positive bounds; unbounded shapelets pass."""
        return to_theta(u, p)

    def _joint_log_post(self, u, p):
        return self._log_post_at(self._theta_joint(u, p), u, p, base_mask=p["free"])

    def _joint_from_z(self, z, p):
        """The joint vector at z: bounded solved amplitudes mapped into z, unbounded shapelets as values."""
        solved_theta = self._with_solved(to_theta(z, p), p)
        return jnp.where(p["linear"] > 0, from_theta(solved_theta, p), z)

    def _point(self, u, p):
        """The joint point's theta, model, log-likelihood, log posterior, variances and the solved amplitudes'
        precision."""
        theta = self._theta_joint(u, p)
        model, ll = self._terms(theta, p)
        precision = self._solve(theta, p)[1] if self.amp_slots.size else jnp.zeros((0, 0))
        var_fit = variance(model, p["bkg_rms"], p["exposure"], theta[-2], theta[-1])
        var_stated = variance(model, p["bkg_rms"], p["exposure"], 0.0, 0.0)
        return theta, model, ll, self._joint_log_post(u, p), var_fit, var_stated, precision

    # --- MAP ---------------------------------------------------------------------------------------------------
    def _map_chunk(self, state, p):
        def step(carry, _):
            z, m, v, t, lr0, total = carry
            val, g = jax.value_and_grad(self._log_post)(z, p)
            t = t + 1.0
            lr = lr0 * FINAL_LR_FRACTION ** (t / total)
            z, m, v = _adam(z, -g * moving(p), m, v, t, lr)
            return (z, m, v, t, lr0, total), -val

        carry, losses = jax.lax.scan(step, state, None, length=self.chunk)
        return carry, losses

    def _neg_hessian(self, u, p):
        """Of the joint log posterior over the moving parameters and the solved amplitudes (rows of the others are
        dropped by the caller), one row at a time so memory stays at one gradient's worth."""
        grad = jax.grad(lambda v: self._joint_log_post(v, p))
        return -jax.lax.map(lambda e: jax.jvp(grad, (u,), (e,))[1], jnp.eye(self.n))

    # --- VI ----------------------------------------------------------------------------------------------------
    def _vi_sample(self, q, eps, p, full_rank: bool):
        free = moving(p)
        eps = eps * free
        if full_rank:
            scale = jnp.tril(q["L"], -1) * jnp.outer(free, free) + jnp.diag(jnp.exp(q["log_sigma"]) * free)
            return q["mu"] + eps @ scale.T
        return q["mu"] + jnp.exp(q["log_sigma"]) * eps

    def _vi_chunk(self, state, p, n_samples: int, full_rank: bool):
        def elbo(q, key):
            eps = jax.random.normal(key, (n_samples, self.n))
            zs = jax.vmap(lambda e: self._vi_sample(q, e, p, full_rank))(eps)
            lps = jax.vmap(lambda z: self._log_post(z, p))(zs)
            entropy = jnp.sum(moving(p) * (q["log_sigma"] + 0.5 + HALF_LOG_2PI))
            return jnp.mean(lps) + entropy

        def step(carry, _):
            q, m, v, t, lr0, total, key = carry
            key, sub = jax.random.split(key)
            val, g = jax.value_and_grad(elbo)(q, sub)
            g = jax.tree.map(lambda x: -x, g)
            t = t + 1.0
            lr = lr0 * FINAL_LR_FRACTION ** (t / total)
            q, m, v = _adam(q, g, m, v, t, lr)
            return (q, m, v, t, lr0, total, key), -val

        carry, losses = jax.lax.scan(step, state, None, length=self.chunk)
        return carry, losses

    # --- compile cache -----------------------------------------------------------------------------------------
    def compiled(self, name: str, fn, *example_args):
        """Ahead-of-time compile `fn` for these argument shapes once; returns it and the seconds this call spent
        compiling (0 when it was cached)."""
        if name in self._compiled:
            return self._compiled[name], 0.0
        t0 = time.perf_counter()
        self._compiled[name] = jax.jit(fn).lower(*example_args).compile()
        self.compile_seconds[name] = time.perf_counter() - t0
        return self._compiled[name], self.compile_seconds[name]


_CACHE: dict[tuple, CompiledStructure] = {}


def get_compiled(spec: dict[str, Any], grid: Geometry, psf_shape: tuple[int, int]) -> CompiledStructure:
    key = (structure_key(spec), grid, tuple(psf_shape))
    if key not in _CACHE:
        _CACHE[key] = CompiledStructure(spec, grid.npix, grid.pixel_scale, grid.supersampling,
                                        get_config().inference["chunk_steps"])
    return _CACHE[key]


def cached_structures() -> list[str]:
    return sorted({k[0] for k in _CACHE})


def _converged(losses: np.ndarray) -> bool:
    if not np.all(np.isfinite(losses)):
        return False
    tail = max(2, int(len(losses) * CONVERGED_TAIL))
    head = losses[-2 * tail:-tail] if len(losses) >= 2 * tail else losses[:tail]
    improvement = float(np.mean(head) - np.mean(losses[-tail:]))
    return improvement < max(CONVERGED_NATS, 1e-5 * abs(float(losses[-1])))


def run_fit(spec: dict[str, Any], method: str, problem: dict[str, np.ndarray], grid: Geometry) -> FitOutcome:
    """Fit a normalized spec to the problem arrays on `grid`. Deterministic given the spec's inference seed."""
    infer = spec["inference"]
    cs = get_compiled(spec, grid, problem["psf"].shape)
    p = {k: jnp.asarray(v) for k, v in problem.items()}
    steps = int(infer["steps"])
    n_chunks = steps // cs.chunk
    key = jax.random.PRNGKey(int(infer["seed"]))
    key, k_jit = jax.random.split(key)
    jitter = get_config().inference["init_jitter"]
    z0 = p["z_init"] + jitter * jax.random.normal(k_jit, (cs.n,)) * p["free"]
    lr = jnp.asarray(float(infer["learning_rate"]))
    total = jnp.asarray(float(steps))
    zeros = jnp.zeros(cs.n)
    compile_s = 0.0

    if method == "MAP":
        state = (z0, zeros, zeros, jnp.asarray(0.0), lr, total)
        chunk_fn, c = cs.compiled("map_chunk", cs._map_chunk, state, p)
        compile_s += c
        hess_fn, c = cs.compiled("neg_hessian", cs._neg_hessian, z0, p)
        compile_s += c
        joint_fn, c = cs.compiled("joint_log_post", cs._joint_log_post, z0, p)
        compile_s += c
        joint_grad_fn, c = cs.compiled("joint_grad", jax.grad(cs._joint_log_post), z0, p)
        compile_s += c
    else:
        full_rank = infer["vi_family"] == "full_rank"
        n_samples = int(infer["vi_samples"])
        q = {"mu": z0, "log_sigma": jnp.full(cs.n, INIT_LOG_SIGMA)}
        if full_rank:
            q["L"] = jnp.zeros((cs.n, cs.n))
        zq = jax.tree.map(jnp.zeros_like, q)
        state = (q, zq, zq, jnp.asarray(0.0), lr, total, key)
        chunk_fn, c = cs.compiled(f"vi_chunk_{'fr' if full_rank else 'mf'}_{n_samples}",
                                  lambda s, pp: cs._vi_chunk(s, pp, n_samples, full_rank), state, p)
        compile_s += c
    point_fn, c = cs.compiled("point", cs._point, z0, p)
    compile_s += c
    joint_from_z_fn, c = cs.compiled("joint_from_z", cs._joint_from_z, z0, p)
    compile_s += c
    log_post_fn, c = cs.compiled("log_post", cs._log_post, z0, p)
    compile_s += c
    batch = jnp.zeros((N_POSTERIOR_SAMPLES, cs.n))
    if method == "MAP":
        theta_fn, c = cs.compiled("theta_joint_batch", jax.vmap(cs._theta_joint, in_axes=(0, None)), batch, p)
    else:
        theta_fn, c = cs.compiled("theta_batch", jax.vmap(to_theta, in_axes=(0, None)), batch, p)
    compile_s += c

    t0 = time.perf_counter()
    n_starts = int(infer.get("restarts", 1)) if method == "MAP" else 1
    best, start_log_posts = None, []
    for start in range(n_starts):
        if start > 0:
            # Every restart begins at the data-driven default with fresh jitter: which basin a fit falls into
            # turns on small differences in where it starts, so independent draws there beat wide kicks.
            key, k_start = jax.random.split(key)
            z_start = p["z_default"] + jitter * jax.random.normal(k_start, (cs.n,)) * p["free"]
            state = (z_start, zeros, zeros, jnp.asarray(0.0), lr, total)
        losses = []
        for _ in range(n_chunks):
            state, chunk_losses = chunk_fn(state, p)
            losses.append(np.asarray(chunk_losses))
        history = np.concatenate(losses)
        if method != "MAP":
            best = (state, history, None)
            break
        final = float(log_post_fn(state[0], p))
        start_log_posts.append(final)
        best_lp = best[2] if best else -np.inf
        if best is None or (np.isfinite(final) and not final <= best_lp):  # a finite start beats a NaN one
            best = (state, history, final)
    state, loss_history = best[0], best[1]
    rng = np.random.default_rng(int(infer["seed"]) + 1)
    laplace_ok = None
    elbo = None
    z_point = state[0] if method == "MAP" else state[0]["mu"]
    u_point = np.asarray(joint_from_z_fn(z_point, p), dtype=float)
    if method == "MAP":
        # Laplace over the moving parameters (in z) and the solved amplitudes (as values) jointly, so the
        # amplitudes' spread carries their covariance with the shape parameters, at the joint maximum.
        sel = np.flatnonzero(problem["free"] > 0)  # the moving parameters and the solved amplitudes
        u_point, H = _polish(u_point, sel, lambda u: float(joint_fn(jnp.asarray(u), p)),
                             lambda u: np.asarray(joint_grad_fn(jnp.asarray(u), p), dtype=float),
                             lambda u: np.asarray(hess_fn(jnp.asarray(u), p), dtype=float))
        root, laplace_ok = _laplace_root(H)
        us = np.tile(u_point, (N_POSTERIOR_SAMPLES, 1))
        us[:, sel] += rng.standard_normal((N_POSTERIOR_SAMPLES, len(sel))) @ root
        samples = np.asarray(theta_fn(jnp.asarray(us), p), dtype=float)
    theta_point, model, ll, log_post, var_fit, var_stated, precision = point_fn(jnp.asarray(u_point), p)
    if method != "MAP":
        q = state[0]
        eps = jnp.asarray(rng.standard_normal((N_POSTERIOR_SAMPLES, cs.n)))
        zs = jax.vmap(lambda e: cs._vi_sample(q, e, p, infer["vi_family"] == "full_rank"))(eps)
        tail = max(1, len(loss_history) // 10)
        elbo = float(-np.mean(loss_history[-tail:]))
        samples = _with_amplitude_draws(np.asarray(theta_fn(zs, p), dtype=float),
                                        np.asarray(theta_point, dtype=float), np.asarray(precision, dtype=float),
                                        cs.amp_slots, problem, rng)
    log_post = float(log_post)
    model = np.asarray(model)
    fit_s = time.perf_counter() - t0

    finite = bool(np.all(np.isfinite(loss_history)) and np.all(np.isfinite(samples)) and np.isfinite(float(ll)))
    converged = finite and _converged(loss_history)
    status = "ok" if finite else "diverged"
    return FitOutcome(
        method=method, structure=cs.layout.structure_key, converged=converged, status=status, steps=steps,
        loss_history=loss_history, theta_point=np.asarray(theta_point, dtype=float),
        theta_mean=samples.mean(axis=0), theta_std=samples.std(axis=0), theta_samples=samples,
        log_likelihood=float(ll), log_posterior=log_post, elbo=elbo, model_image=model,
        variance_fit=np.asarray(var_fit), variance_stated=np.asarray(var_stated),
        compile_seconds=compile_s, fit_seconds=fit_s, laplace_ok=laplace_ok,
        start_log_posteriors=[round(v, 2) for v in start_log_posts] if n_starts > 1 else [],
    )


def _with_amplitude_draws(samples: np.ndarray, theta_point: np.ndarray, precision: np.ndarray, slots: np.ndarray,
                          problem: dict[str, np.ndarray], rng: np.random.Generator) -> np.ndarray:
    """Posterior samples with each solved amplitude drawn from its Gaussian conditional at the point (mean the
    solved value, covariance the inverse precision), clamped to the DSL bounds on bounded amplitudes."""
    linear = problem["linear"]
    solved = np.flatnonzero(linear[slots] > 0)
    out = samples.copy()
    out[:, slots] = theta_point[slots]
    if solved.size:
        root, _ = _laplace_root(precision[np.ix_(solved, solved)])
        idx = slots[solved]
        out[:, idx] += rng.standard_normal((len(samples), solved.size)) @ root
        bounded = problem["is_real"][idx] == 0
        if np.any(bounded):
            b_idx = idx[bounded]
            out[:, b_idx] = np.clip(out[:, b_idx], problem["low"][b_idx], problem["high"][b_idx])
    return out


def _scaled_eig(H: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Eigenvalues and vectors of H's symmetric part under Jacobi scaling d, and the scaled matrix's numerical noise
    (the spectral norm of its antisymmetric part: a float32 Hessian is symmetric only up to its own error)."""
    d = np.sqrt(np.maximum(np.abs(np.diag(H)), 1e-30))
    scaled = H / np.outer(d, d)
    w, V = np.linalg.eigh(0.5 * (scaled + scaled.T))
    noise = NOISE_FACTOR * float(np.linalg.norm(0.5 * (scaled - scaled.T), 2)) + EIG_FLOOR
    return w, V, d, noise


def _polish(u: np.ndarray, sel: np.ndarray, value, grad, neg_hessian) -> tuple[np.ndarray, np.ndarray]:
    """Damped saddle-free Newton ascent of the joint log posterior from u over the rows sel; the point and the
    negative Hessian there (sel rows, as computed). Adam's point carries step noise, and its amplitudes maximize the
    data-weighted fit rather than the joint posterior, so it can sit on a slope; the Laplace approximation needs the
    maximum. Steps divide by |curvature| in the scaled eigenbasis, so a flat or noisy direction cannot throw them."""
    best = value(u)
    H = neg_hessian(u)[np.ix_(sel, sel)]
    damping = POLISH_DAMPING
    for _ in range(POLISH_STEPS):
        w, V, d, noise = _scaled_eig(H)
        along = V.T @ (grad(u)[sel] / d)
        moved = False
        while damping <= POLISH_MAX_DAMPING:
            trial = u.copy()
            trial[sel] += (V @ (along / (np.maximum(np.abs(w), noise) + damping))) / d
            new = value(trial)
            if np.isfinite(new) and new > best:
                gain, u, best, moved = new - best, trial, new, True
                damping = max(damping / 10, POLISH_DAMPING)
                break
            damping *= 10
        if not moved:
            break
        H = neg_hessian(u)[np.ix_(sel, sel)]
        if gain < POLISH_NATS:
            break
    return u, H


def _laplace_root(H: np.ndarray) -> tuple[np.ndarray, bool]:
    """R with R^T R = H^-1 (samples are xi @ R). Curvature within H's numerical noise is floored at the noise: a
    direction the data and the prior barely constrain stays wide instead of failing the fit. False when H is not
    finite or has negative curvature beyond its noise (a saddle: the spread is then a floor, not a posterior)."""
    n = H.shape[0]
    if n == 0:
        return np.zeros((0, 0)), True
    if not np.all(np.isfinite(H)):
        return np.eye(n) * 1e-6, False
    w, V, d, noise = _scaled_eig(H)
    return (V / np.sqrt(np.maximum(w, noise))).T / d, bool(w.min() >= -noise)


def render_truth(spec: dict[str, Any], theta: np.ndarray, psf: np.ndarray, grid: Geometry, source: bool = True,
                 lens_light: bool = True) -> np.ndarray:
    cs = get_compiled(spec, grid, psf.shape)
    return np.asarray(cs.renderer.image(jnp.asarray(theta), jnp.asarray(psf), source, lens_light))


def convergence_profile(spec: dict[str, Any], theta: np.ndarray, center: tuple[float, float],
                        radii: np.ndarray, grid: Geometry, psf_shape: tuple[int, int],
                        n_angles: int = 64) -> np.ndarray:
    """Azimuthally averaged convergence at the given radii around `center`."""
    cs = get_compiled(spec, grid, psf_shape)
    phi = np.linspace(0, 2 * np.pi, n_angles, endpoint=False)
    rr, pp = np.meshgrid(radii, phi, indexing="ij")
    x = jnp.asarray(center[0] + rr * np.cos(pp))
    y = jnp.asarray(center[1] + rr * np.sin(pp))
    kappa = np.asarray(cs.renderer.convergence(jnp.asarray(theta), x, y))
    return kappa.mean(axis=1)
