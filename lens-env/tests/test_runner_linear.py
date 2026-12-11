"""Runner-side (needs JAX): the fit's least-squares solve recovers the true light amplitudes from noiseless data
whatever the amplitudes in theta, leaves fixed ones alone, and the fit's gradient is that of the profiled log
posterior."""

import numpy as np
import pytest

pytest.importorskip("jax")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from lensenv.components import build_layout  # noqa: E402
from lensenv.dsl import fill_defaults  # noqa: E402
from lensenv.feature_specs import spec_from_truth  # noqa: E402
from lensenv.inference import _box_masked_solve, get_compiled, run_fit, to_theta  # noqa: E402
from lensenv.physics.render import theta_vector  # noqa: E402
from lensenv.problem import build_problem  # noqa: E402
from lensenv.tasks import build_task  # noqa: E402
from lensenv.truth import sample_truth  # noqa: E402


def _solved(level, flags, fixed=None):
    truth = sample_truth(level, ["A", "F", "G"] if level > 1 else ["A"], seed=3, flags=flags)
    task = build_task(truth)
    spec = fill_defaults({**spec_from_truth(truth, include_truth_only=True), "fixed": fixed or {}})
    layout = build_layout(spec)
    true = {k: v for k, v in task.truth.params.items() if layout.has(k)}
    wrong = {k: (np.asarray(v) * 3.0 + 0.1 if layout.entry(k).pdef.name in ("amp", "amps") and k not in (fixed or {})
                 else v) for k, v in true.items()}
    p = build_problem(spec, wrong, task.noiseless, task.psf, task.inv_transfer, task.noise_stated,
                      task.geometry.pixel_scale, 50.0)
    cs = get_compiled(spec, task.geometry, task.psf.shape)
    pj = {k: jnp.asarray(v) for k, v in p.items()}
    theta, model, *_ = cs._point(cs._joint_from_z(pj["z_init"], pj), pj)
    return layout, np.asarray(theta), theta_vector(layout, true), np.asarray(model), task, cs, pj


LEVEL3 = (3, {"A": True, "F": True, "G": True})


@pytest.mark.parametrize("level, flags", [(1, {"A": True}), LEVEL3])
def test_solve_recovers_true_amplitudes_from_noiseless_data(level, flags):
    layout, theta, true, model, task, _, _ = _solved(level, flags)
    slots = list(layout.amplitude_slots)
    assert np.allclose(theta[slots], true[slots], rtol=2e-3, atol=1e-4 * np.abs(true[slots]).max())
    assert np.abs(model - task.noiseless).max() < 1e-3 * np.abs(task.noiseless).max()


def test_a_fixed_amplitude_keeps_its_value():
    layout, theta, *_ = _solved(1, {"A": True}, fixed={"source.0.amp": 1.0})
    assert theta[layout.entry("source.0.amp").offset] == pytest.approx(1.0)


@pytest.mark.parametrize("level, flags", [(1, {"A": True}), LEVEL3])
def test_gradient_matches_the_profiled_log_posterior(level, flags):
    layout, _, _, _, _, cs, pj = _solved(level, flags)
    z = pj["z_init"] + 0.05  # off the optimum, where the gradient is not zero
    grad = np.asarray(jax.grad(cs._log_post)(z, pj))
    moving = np.flatnonzero(np.asarray(pj["free"] * (1 - pj["linear"])) > 0)
    h = 1e-2
    numeric = np.array([(float(cs._log_post(z.at[i].add(h), pj)) - float(cs._log_post(z.at[i].add(-h), pj))) / (2 * h)
                        for i in moving])
    cosine = grad[moving] @ numeric / (np.linalg.norm(grad[moving]) * np.linalg.norm(numeric))
    assert cosine > 0.99, (grad[moving], numeric)

    def autodiff_log_post(zz):  # differentiates the solve itself, one render per amplitude
        theta = to_theta(zz, pj)
        idx = cs.amp_slots
        full = theta.at[idx].set(theta[idx] * (1 - pj["linear"][idx]) + cs._solve(theta, pj)[0])
        return cs._log_post_at(full, zz, pj)

    reference = np.asarray(jax.grad(autodiff_log_post)(z))
    assert np.allclose(grad[moving], reference[moving], rtol=1e-2, atol=1e-3 * np.abs(reference[moving]).max())


def test_box_solve_enforces_positive_bounds_while_keeping_shapelets_signed():
    # 2x2 coupled SPD system: index 0 is bounded positive [1e-4, 10.0], index 1 is unbounded (shapelet).
    precision = jnp.array([[2.0, 1.0], [1.0, 2.0]])
    rhs = jnp.array([-3.0, -2.0])  # unconstrained solution is [-4/3, -1/3], so index 0 violates low=1e-4
    lin = jnp.array([1.0, 1.0])
    bounded = jnp.array([1.0, 0.0])
    low = jnp.array([1e-4, -1.0])
    high = jnp.array([10.0, 1.0])

    a, active_free = _box_masked_solve(precision, rhs, lin, bounded, low, high)
    assert float(a[0]) == pytest.approx(1e-4, rel=1e-6)
    # Index 1 solved conditionally at a[0]=1e-4: 2*a1 + 1e-4 = -2 -> a1 = (-2 - 1e-4) / 2
    assert float(a[1]) == pytest.approx((-2.0 - 1e-4) / 2.0, rel=1e-5)
    assert float(active_free[0]) == 0.0
    assert float(active_free[1]) == 1.0


def test_map_and_vi_never_return_negative_bounded_light_amplitudes():
    truth = sample_truth(2, ["A", "F"], seed=5, flags={"A": True, "F": False})
    task = build_task(truth)
    # Fit with an unneeded lens_light SERSIC on negatively-biased data to push unconstrained WLS negative.
    spec = fill_defaults({
        "mass": [{"type": "SIE"}],
        "lens_light": [{"type": "SERSIC"}],
        "source": [{"type": "SERSIC"}],
        "inference": {"steps": 100},
    })
    layout = build_layout(spec)
    init = {e.path: ([e.pdef.init] * e.size if e.size > 1 else e.pdef.init) for e in layout.entries}
    neg_data = -np.abs(task.data) - 1.0
    p = build_problem(spec, init, neg_data, task.psf, task.inv_transfer, task.noise_stated,
                      task.geometry.pixel_scale, 50.0)
    amp_slots = [e.offset for e in layout.entries if e.pdef.name == "amp"]
    for method in ("MAP", "VI"):
        run_spec = {**spec, "inference": {**spec["inference"], **({"vi_samples": 2} if method == "VI" else {})}}
        out = run_fit(run_spec, method, p, task.geometry)
        assert out.status == "ok"
        for slot in amp_slots:
            assert out.theta_point[slot] >= p["low"][slot] * (1.0 - 1e-6)
            assert out.theta_mean[slot] > 0.0
            assert np.all(out.theta_samples[:, slot] > 0.0)
