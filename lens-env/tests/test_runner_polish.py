"""Runner-side (needs JAX to import the fit): the polish climbs from a point on a slope with indefinite curvature
to the maximum, leaves rows outside sel alone, and returns the curvature there; the Laplace root inverts a positive
definite Hessian, keeps a direction flat within the Hessian's noise wide, and flags a real saddle."""

import numpy as np
import pytest

pytest.importorskip("jax")

from lensenv.inference import _laplace_root, _polish  # noqa: E402

PEAK = np.array([0.3, -1.2, 0.0])
DEPTH = 1000.0  # nats per unit of the shape below, so the polish's stopping gain is a small step as in a real fit


def _value(u):  # a curved ridge: indefinite away from the peak, negative definite at it
    x, y = u[0] - PEAK[0], u[1] - PEAK[1]
    return DEPTH * float(-(y - x**2) ** 2 * 10 - 0.5 * x**2)


def _grad(u):
    x, y = u[0] - PEAK[0], u[1] - PEAK[1]
    return DEPTH * np.array([40 * x * (y - x**2) - x, -20 * (y - x**2), 0.0])


def _neg_hessian(u):
    x, y = u[0] - PEAK[0], u[1] - PEAK[1]
    return DEPTH * np.array([[-40 * y + 120 * x**2 + 1, -40 * x, 0], [-40 * x, 20, 0], [0, 0, 1.0]])


def test_polish_reaches_the_maximum_with_positive_curvature():
    start = PEAK + np.array([0.5, 1.0, 7.0])
    assert np.linalg.eigvalsh(_neg_hessian(start)[:2, :2]).min() < 0  # starts where Laplace would fail
    u, H = _polish(start, np.array([0, 1]), _value, _grad, _neg_hessian)
    assert np.allclose(u[:2], PEAK[:2], atol=1e-3)
    assert u[2] == 7.0 + PEAK[2]
    assert np.linalg.eigvalsh(H).min() > 0
    assert np.allclose(H, _neg_hessian(PEAK)[:2, :2], atol=1e-2 * DEPTH)


def test_laplace_root_inverts_a_positive_definite_hessian():
    H = np.array([[4e6, 1e3], [1e3, 2.0]])
    root, ok = _laplace_root(H)
    assert ok
    assert np.allclose(root.T @ root, np.linalg.inv(H), rtol=1e-6)


def test_laplace_root_keeps_a_noise_flat_direction_wide_and_flags_a_saddle():
    noisy = np.array([[4e6, 2e3, 0.0], [2e3 + 4.0, 1.0, 0.0], [0.0, 0.0, 9.0]])  # asymmetry ~ the 2x2 block's det
    root, ok = _laplace_root(noisy)
    assert ok and np.all(np.isfinite(root))
    assert np.sqrt((root.T @ root)[1, 1]) > 5 / np.sqrt(noisy[1, 1])  # the near-singular direction stays wide
    assert (root.T @ root)[2, 2] == pytest.approx(1 / 9)
    _, ok = _laplace_root(np.array([[4.0, 0.0], [0.0, -1.0]]))
    assert not ok
