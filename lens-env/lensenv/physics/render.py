"""Model images of one model structure as a pure JAX function of the flat parameter vector, through herculens.

herculens evaluates lensing and light on the supersampled grid and bins it (`unconvolved=True` returns the
binned image times the pixel area); the PSF is convolved here so the kernel stays a runtime array and one
compile serves every PSF of the same shape.
"""

from __future__ import annotations

from typing import Any

import herculens as hcl
import jax.numpy as jnp
import numpy as np
from jax.scipy.signal import fftconvolve

from lensenv.components import LIGHT_AMPLITUDES, ParamLayout, build_layout
from lensenv.geometry import grid_origin

R_FLOOR = 1e-6  # arcsec; keeps the SIS deflection finite at its own centre
ROUND_E = 1e-6  # replaces an exact e1 = e2 = 0, where the ellipticity's angle has no derivative


class SphericalIsothermal:
    """Singular isothermal sphere, alpha = theta_E * r_hat. herculens' SIS goes through its NIE profile with
    e = 1e-8, whose axis-ratio clip rounds to exactly 1 in float32 and returns NaN everywhere."""

    def function(self, x, y, theta_E, center_x=0.0, center_y=0.0):
        return theta_E * jnp.sqrt((x - center_x) ** 2 + (y - center_y) ** 2 + R_FLOOR**2)

    def derivatives(self, x, y, theta_E, center_x=0.0, center_y=0.0):
        dx, dy = x - center_x, y - center_y
        r = jnp.sqrt(dx**2 + dy**2 + R_FLOOR**2)
        return theta_E * dx / r, theta_E * dy / r

    def hessian(self, x, y, theta_E, center_x=0.0, center_y=0.0):
        dx, dy = x - center_x, y - center_y
        r3 = (dx**2 + dy**2 + R_FLOOR**2) ** 1.5
        return theta_E * dy**2 / r3, theta_E * dx**2 / r3, -theta_E * dx * dy / r3


def _mass_profile(comp: dict[str, Any]):
    ctype = comp["type"]
    if ctype in ("SIS", "SUBHALO"):
        return SphericalIsothermal()
    if ctype == "SIE":
        # The EPL backend at slope 2 is exact down to q = 1; the default NIE backend is NaN there in float32.
        return hcl.SIE(backend_profile="EPL")
    if ctype == "EPL":
        return hcl.EPL()
    if ctype == "SHEAR":
        return hcl.Shear()
    if ctype == "MULTIPOLE":
        return hcl.Multipole()
    raise ValueError(f"no herculens mass profile for {ctype}")


def _light_profile(comp: dict[str, Any]):
    ctype = comp["type"]
    if ctype == "SERSIC":
        return hcl.Sersic()
    if ctype == "SHAPELETS":
        return hcl.Shapelets(int(comp["n_max"]))
    if ctype == "GAUSSIAN":
        return hcl.GaussianLight()
    raise ValueError(f"no herculens light profile for {ctype}")


class Renderer:
    """Image, deflection and per-component light of one structure, as functions of the flat vector theta."""

    def __init__(self, spec: dict[str, Any], npix: int, pixel_scale: float, supersampling: int):
        self.spec = spec
        self.layout: ParamLayout = build_layout(spec)
        self.npix = npix
        self.pixel_scale = pixel_scale
        origin = grid_origin(npix, pixel_scale)
        grid = hcl.PixelGrid(nx=npix, ny=npix, transform_pix2angle=pixel_scale * np.eye(2),
                             ra_at_xy_0=origin, dec_at_xy_0=origin)
        self.mass_model = hcl.MassModel([_mass_profile(c) for c in spec["mass"]])
        self.source_model = hcl.LightModel([_light_profile(c) for c in spec["source"]])
        self.has_lens_light = bool(spec.get("lens_light"))
        lens_light = hcl.LightModel([_light_profile(c) for c in spec["lens_light"]]) if self.has_lens_light else None
        self.lens_image = hcl.LensImage(
            grid, hcl.PSF(psf_type="NONE"), noise_class=None,
            lens_mass_model_class=self.mass_model, source_model_class=self.source_model,
            lens_light_model_class=lens_light,
            kwargs_numerics={"supersampling_factor": int(supersampling)},
        )

    def kwargs(self, theta: jnp.ndarray) -> tuple[list[dict], list[dict], list[dict]]:
        out: dict[str, list[dict]] = {s: [{} for _ in self.spec.get(s, [])] for s in ("mass", "lens_light", "source")}
        for e in self.layout.entries:
            if e.section == "noise":
                continue
            value = theta[e.offset] if e.size == 1 else theta[e.offset:e.offset + e.size]
            out[e.section][e.index][e.pdef.name] = value
        light_to_herculens = 1.0 / self.pixel_scale**2  # per pixel -> surface brightness per arcsec^2
        for section in ("lens_light", "source"):
            for d in out[section]:
                for name in LIGHT_AMPLITUDES:
                    if name in d:
                        d[name] = d[name] * light_to_herculens
        for section in ("mass", "lens_light", "source"):
            for d in out[section]:
                if "e1" in d:
                    round_ = (d["e1"] == 0) & (d["e2"] == 0)
                    d["e1"] = jnp.where(round_, ROUND_E, d["e1"])
        for i, comp in enumerate(self.spec["mass"]):
            if comp["type"] == "SHEAR":
                out["mass"][i].update(ra_0=0.0, dec_0=0.0)
            if comp["type"] == "MULTIPOLE":
                out["mass"][i]["m"] = float(comp["m"])
        return out["mass"], out["source"], out["lens_light"]

    def unconvolved(self, theta: jnp.ndarray, source: bool = True, lens_light: bool = True) -> jnp.ndarray:
        kl, ks, kll = self.kwargs(theta)
        add_ll = lens_light and self.has_lens_light
        return self.lens_image.model(kwargs_lens=kl, kwargs_source=ks, kwargs_lens_light=kll if add_ll else None,
                                     unconvolved=True, source_add=source, lens_light_add=add_ll,
                                     point_source_add=False)

    def image(self, theta: jnp.ndarray, psf: jnp.ndarray, source: bool = True, lens_light: bool = True) -> jnp.ndarray:
        return fftconvolve(self.unconvolved(theta, source, lens_light), psf, mode="same")

    def deflection(self, theta: jnp.ndarray, x: jnp.ndarray, y: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
        kl, _, _ = self.kwargs(theta)
        return self.mass_model.alpha(x, y, kl)

    def convergence(self, theta: jnp.ndarray, x: jnp.ndarray, y: jnp.ndarray, h: float = 1e-3) -> jnp.ndarray:
        """kappa = div(alpha) / 2 by central differences (works for every profile, internal ones included)."""
        ax_p, _ = self.deflection(theta, x + h, y)
        ax_m, _ = self.deflection(theta, x - h, y)
        _, ay_p = self.deflection(theta, x, y + h)
        _, ay_m = self.deflection(theta, x, y - h)
        return 0.5 * ((ax_p - ax_m) + (ay_p - ay_m)) / (2 * h)


def theta_vector(layout: ParamLayout, params: dict[str, Any]) -> np.ndarray:
    """Flat vector from {path: value}; vector parameters take lists."""
    theta = np.zeros(layout.size)
    for e in layout.entries:
        value = params[e.path]
        theta[e.offset:e.offset + e.size] = np.asarray(value, dtype=float).reshape(e.size)
    return theta
