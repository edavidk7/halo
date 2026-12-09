"""PNG renderings the agent sees: data, model, normalized residuals, PSF. Returned as base64 strings.

Uses matplotlib's object API (no pyplot state), so it is safe in worker threads and needs no backend switch.
"""

from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Circle

RESIDUAL_CLIP = 5.0
DPI = 90


def _extent(npix: int, pixel_scale: float) -> list[float]:
    h = npix * pixel_scale / 2
    return [-h, h, -h, h]


def _encode(fig: Figure) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=DPI, bbox_inches="tight")
    return base64.b64encode(buf.getvalue()).decode()


def _axes(title: str, size=(4.2, 3.6)):
    fig = Figure(figsize=size)
    ax = fig.subplots()
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("x [arcsec]")
    ax.set_ylabel("y [arcsec]")
    return fig, ax


def image_png(img: np.ndarray, pixel_scale: float, title: str, stretch_scale: float | None = None) -> str:
    """asinh-stretched image with arcsec axes; `stretch_scale` is the linear-to-log transition (e.g. the rms)."""
    scale = stretch_scale or max(float(np.std(img)), 1e-6)
    fig, ax = _axes(title)
    im = ax.imshow(np.arcsinh(img / scale), origin="lower", cmap="inferno", extent=_extent(img.shape[0], pixel_scale))
    fig.colorbar(im, ax=ax, label=f"asinh(flux / {scale:.3g})")
    return _encode(fig)


def residual_png(resid: np.ndarray, pixel_scale: float, title: str, theta_e: float | None = None,
                 center: tuple[float, float] = (0.0, 0.0), peaks: list[dict[str, Any]] | None = None) -> str:
    """Normalized residuals clipped to +-5 sigma; dashed circle at theta_E, numbered circles at the listed peaks."""
    fig, ax = _axes(title)
    im = ax.imshow(np.clip(resid, -RESIDUAL_CLIP, RESIDUAL_CLIP), origin="lower", cmap="RdBu_r",
                   vmin=-RESIDUAL_CLIP, vmax=RESIDUAL_CLIP, extent=_extent(resid.shape[0], pixel_scale))
    if theta_e:
        ax.add_patch(Circle(center, theta_e, fill=False, ls="--", lw=0.8, color="k"))
    for k, pk in enumerate(peaks or []):
        ax.plot(pk["x"], pk["y"], marker="o", mfc="none", mec="lime", ms=9)
        ax.annotate(str(k + 1), (pk["x"], pk["y"]), color="lime", fontsize=8, xytext=(4, 4), textcoords="offset points")
    fig.colorbar(im, ax=ax, label="(data - model) / sigma")
    return _encode(fig)


def psf_png(kernel: np.ndarray, pixel_scale: float) -> str:
    fig, ax = _axes("PSF (log10)", size=(2.6, 2.3))
    im = ax.imshow(np.log10(np.maximum(kernel, 1e-6)), origin="lower", cmap="viridis",
                   extent=_extent(kernel.shape[0], pixel_scale))
    fig.colorbar(im, ax=ax)
    return _encode(fig)


def save_png(b64: str, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(base64.b64decode(b64))
