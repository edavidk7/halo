"""Noise realizations and the Gaussian image likelihood.

Variance per pixel = (s_b * rms)^2 + max(model, 0) / (s_t * exposure), with s_b = s_t = 1 under the stated
noise and fitted scales under the free noise model. Correlated noise (level 3) is the whole per-pixel noise,
background and Poisson, circularly convolved with a kernel normalized to unit L2 norm, as drizzling resamples
both; the likelihood whitens the residual with the inverse transfer function before dividing by the diagonal
variance, which is exact where the variance varies slowly over the kernel's width.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np


def _kernel_on_grid(kernel: np.ndarray, npix: int) -> np.ndarray:
    k = np.asarray(kernel, dtype=float)
    k = k / np.sqrt(np.sum(k**2))
    grid = np.zeros((npix, npix))
    h, w = k.shape
    for a in range(h):
        for b in range(w):
            grid[(a - h // 2) % npix, (b - w // 2) % npix] += k[a, b]
    return grid


def inverse_transfer(noise_kernel: np.ndarray | None, npix: int) -> np.ndarray:
    """1 / FFT of the normalized noise kernel (all ones for white noise). Real for symmetric kernels."""
    if noise_kernel is None:
        return np.ones((npix, npix))
    transfer = np.fft.fft2(_kernel_on_grid(noise_kernel, npix))
    if np.max(np.abs(transfer.imag)) > 1e-8 or np.min(transfer.real) <= 0:
        raise ValueError("noise kernel must be symmetric with a positive transfer function")
    return 1.0 / transfer.real


def whiten(residual: jnp.ndarray, inv_transfer: jnp.ndarray) -> jnp.ndarray:
    return jnp.real(jnp.fft.ifft2(jnp.fft.fft2(residual) * inv_transfer))


def whiten_numpy(residual: np.ndarray, inv_transfer: np.ndarray) -> np.ndarray:
    return np.real(np.fft.ifft2(np.fft.fft2(residual) * inv_transfer))


def realize_noise(seed: int, model: np.ndarray, bkg_rms: float, exposure: float,
                  noise_kernel: np.ndarray | None) -> np.ndarray:
    npix = model.shape[0]
    k_bkg, k_poisson = jax.random.split(jax.random.PRNGKey(seed))
    background = np.asarray(jax.random.normal(k_bkg, model.shape), dtype=float)
    poisson = np.asarray(jax.random.normal(k_poisson, model.shape), dtype=float)
    noise = bkg_rms * background + np.sqrt(np.maximum(model, 0.0) / exposure) * poisson
    if noise_kernel is not None:
        transfer = np.fft.fft2(_kernel_on_grid(noise_kernel, npix))
        noise = np.real(np.fft.ifft2(np.fft.fft2(noise) * transfer))
    return noise


def variance(model: jnp.ndarray, bkg_rms, exposure, log_bkg_scale, log_exposure_scale) -> jnp.ndarray:
    return (jnp.exp(log_bkg_scale) * bkg_rms) ** 2 + jnp.maximum(model, 0.0) / (jnp.exp(log_exposure_scale) * exposure)


def log_likelihood(data, model, mask, inv_transfer, bkg_rms, exposure, log_bkg_scale, log_exposure_scale):
    var = variance(model, bkg_rms, exposure, log_bkg_scale, log_exposure_scale)
    r = whiten(data - model, inv_transfer)
    return -0.5 * jnp.sum(mask * (r**2 / var + jnp.log(2 * jnp.pi * var)))


def log_likelihood_numpy(data, model, mask, inv_transfer, bkg_rms, exposure) -> float:
    var = bkg_rms**2 + np.maximum(model, 0.0) / exposure
    r = whiten_numpy(data - model, inv_transfer)
    return float(-0.5 * np.sum(mask * (r**2 / var + np.log(2 * np.pi * var))))
