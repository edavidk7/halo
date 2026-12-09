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
from lensenv.inference import get_compiled, to_theta  # noqa: E402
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
