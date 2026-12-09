"""The image grid (size, pixel scale, supersampling), pixel coordinates (arcsec, origin at the image centre, x along
columns, y along rows) and likelihood masks."""

from __future__ import annotations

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
