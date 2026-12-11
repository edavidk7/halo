"""The image grid (size, pixel scale, supersampling), pixel coordinates (arcsec, origin at the image centre, x along
columns, y along rows) and likelihood masks."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Geometry:
    """One task's pixel grid. Simulated tasks take their level's; a real cutout brings its own."""

    npix: int
    pixel_scale: float  # arcsec per pixel
    supersampling: int  # same factor for simulating and fitting

    @property
    def field_of_view(self) -> float:
        return self.npix * self.pixel_scale

    def stamp_size(self, extent: float) -> int:
        """Odd pixel width of a square stamp `extent` arcsec across (PSF kernels keep their angular size)."""
        n = max(3, int(round(extent / self.pixel_scale)))
        return n if n % 2 else n + 1


def pixel_coordinates(npix: int, pixel_scale: float) -> tuple[np.ndarray, np.ndarray]:
    """x[j, i], y[j, i] of pixel centres; row 0 is the bottom of the image (PNGs are drawn origin='lower')."""
    axis = (np.arange(npix) - (npix - 1) / 2) * pixel_scale
    x, y = np.meshgrid(axis, axis)
    return x, y


def grid_origin(npix: int, pixel_scale: float) -> float:
    return -(npix - 1) / 2 * pixel_scale


def build_mask(spec_mask: dict[str, Any] | None, npix: int, pixel_scale: float) -> np.ndarray:
    """1 where a pixel enters the likelihood, 0 where the spec's mask removes it."""
    x, y = pixel_coordinates(npix, pixel_scale)
    keep = np.ones((npix, npix), dtype=bool)
    if spec_mask:
        ann = spec_mask.get("annulus")
        if ann:
            r = np.hypot(x, y)
            keep &= (r >= ann["r_min"]) & (r <= ann["r_max"])
        for c in spec_mask.get("exclude_circles", []):
            keep &= np.hypot(x - c["x"], y - c["y"]) > c["r"]
    return keep.astype(float)


def corner_patches(npix: int, size: int) -> list[tuple[slice, slice]]:
    lo, hi = slice(0, size), slice(npix - size, npix)
    return [(lo, lo), (lo, hi), (hi, lo), (hi, hi)]


def psf_summary(psf: np.ndarray, pixel_scale: float) -> dict[str, Any]:
    """Compact physical summary of the PSF kernel so start observations never dump every pixel."""
    arr = np.asarray(psf, dtype=float)
    total = float(arr.sum())
    weights = np.clip(arr, 0.0, None)
    wsum = float(weights.sum())
    ny, nx = arr.shape
    summary: dict[str, Any] = {
        "shape": [int(ny), int(nx)],
        "pixel_scale": float(pixel_scale),
        "peak_fraction": round(float(arr.max() / total), 4) if total > 0 else None,
        "sum": round(total, 5),
    }
    if wsum > 0 and ny > 1 and nx > 1:
        y, x = np.mgrid[:ny, :nx]
        cx = float(np.sum(weights * x) / wsum)
        cy = float(np.sum(weights * y) / wsum)
        dx, dy = (x - cx) * pixel_scale, (y - cy) * pixel_scale
        qxx = float(np.sum(weights * dx * dx) / wsum)
        qyy = float(np.sum(weights * dy * dy) / wsum)
        qxy = float(np.sum(weights * dx * dy) / wsum)
        trace = qxx + qyy
        summary["fwhm_arcsec"] = round(2.354820045 * math.sqrt(max(0.5 * trace, 0.0)), 4)
        if trace > 0:
            e1 = (qxx - qyy) / trace
            e2 = 2.0 * qxy / trace
            e_mag = min(math.hypot(e1, e2), 0.9999)
            summary["axis_ratio"] = round(math.sqrt((1.0 - e_mag) / (1.0 + e_mag)), 3)
            summary["position_angle_deg"] = round(math.degrees(0.5 * math.atan2(e2, e1)) % 180.0, 1)
    return summary
