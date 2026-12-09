"""Real, already-modeled lens systems (e.g. HST cutouts with expert models) as an eval-only set.

A manifest is a JSON file beside its arrays (.npy):
  name            the system's catalog name; kept for the curator, never shown to the agent
  is_fake         true only for the labeled stand-in that exercises the loader
  image           cutout path (square), in the same units as the noise
  pixel_scale     arcsec per pixel; supersampling optional (default 2)
  psf             kernel path (odd side; normalized here)
  noise           background_rms and exposure_time, each a number or a .npy map; correlation_kernel optional
  mask            optional .npy, 1 = usable pixel (interlopers and bad pixels at 0)
  reference       theta_E, theta_E_err, optional claims {external_shear, lens_light, subhalo, ...}, source
  level           optional: the level whose DSL, budget and claims the episode uses (default real_eval.level)
The agent sees an anonymous id derived from the name and LENSENV_TRUTH_SALT, so it cannot look the system up.
Data units are arbitrary: a cutout is rescaled so its brightest usable pixel sits where simulated peaks do, which
keeps light amplitudes inside the DSL's bounds whatever the exposure.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from lensenv.geometry import Geometry
from lensenv.truth import truth_salt

REAL_SYSTEMS_DIR = Path(__file__).parent / "data" / "real_systems"
DEFAULT_SUPERSAMPLING = 2
NORMALIZED_PEAK = 100.0  # brightest usable pixel after rescaling; simulated peaks reach about 100


@dataclass
class RealSystem:
    name: str
    anon_id: str
    is_fake: bool
    geometry: Geometry
    image: np.ndarray
    psf: np.ndarray
    noise: dict[str, Any]  # bkg_rms, exposure: float or map
    noise_kernel: np.ndarray | None
    mask: np.ndarray | None
    flux_scale: float  # factor the cutout and its background rms were multiplied by (exposure divided by)
    reference: dict[str, Any]
    level: int | None


def anonymous_id(name: str) -> str:
    return "real-" + hashlib.sha256(f"{truth_salt()}:{name}".encode()).hexdigest()[:10]


def _fake_image(seed: int, npix: int, pixel_scale: float, theta_e: float) -> np.ndarray:
    """A ring with noise: a placeholder so the loader path runs end to end. Not a lens model."""
    rng = np.random.default_rng(seed)
    axis = (np.arange(npix) - (npix - 1) / 2) * pixel_scale
    x, y = np.meshgrid(axis, axis)
    ring = 20 * np.exp(-0.5 * ((np.hypot(x, y) - theta_e) / 0.1) ** 2) * (1 + 0.5 * np.cos(np.arctan2(y, x)))
    return ring + rng.normal(0, 1, ring.shape)


def _array_or_number(value: Any, folder: Path) -> Any:
    return np.load(folder / value) if isinstance(value, str) else float(value)


def load_system(path: str | Path) -> RealSystem:
    """Read and check one manifest; raises ValueError naming what is wrong."""
    path = Path(path)
    m = json.loads(path.read_text())
    folder = path.parent
    scale = float(m["pixel_scale"])
    if m.get("is_fake"):
        image = _fake_image(int(m["synthetic_seed"]), int(m["npix"]), scale, float(m["reference"]["theta_E"]))
        k = np.exp(-0.5 * (np.arange(-5, 6)[:, None] ** 2 + np.arange(-5, 6)[None, :] ** 2) / 1.2**2)
        psf = k
    else:
        image = np.load(folder / m["image"])
        psf = np.load(folder / m["psf"])
    image = np.asarray(image, dtype=float)
    psf = np.asarray(psf, dtype=float)
    if image.ndim != 2 or image.shape[0] != image.shape[1]:
        raise ValueError(f"{path.name}: the cutout must be square, got shape {image.shape}")
    if psf.ndim != 2 or psf.shape[0] != psf.shape[1] or psf.shape[0] % 2 == 0:
        raise ValueError(f"{path.name}: the PSF must be square with an odd side, got shape {psf.shape}")
    if not np.all(np.isfinite(image)):
        raise ValueError(f"{path.name}: the cutout holds non-finite pixels; set them to 0 and mask them")
    noise = {"bkg_rms": _array_or_number(m["noise"]["background_rms"], folder),
             "exposure": _array_or_number(m["noise"]["exposure_time"], folder)}
    for key, value in noise.items():
        if np.ndim(value) and np.shape(value) != image.shape:
            raise ValueError(f"{path.name}: noise map {key} has shape {np.shape(value)}, the cutout {image.shape}")
        if not np.all(np.isfinite(value)) or np.any(np.asarray(value) <= 0):
            raise ValueError(f"{path.name}: noise {key} must be finite and positive everywhere; give unusable "
                             "pixels a finite placeholder and set them to 0 in the mask")
    kernel = m["noise"].get("correlation_kernel")
    mask = np.load(folder / m["mask"]).astype(float) if m.get("mask") else None
    if mask is not None and mask.shape != image.shape:
        raise ValueError(f"{path.name}: mask shape {mask.shape} differs from the cutout {image.shape}")
    usable = np.ones(image.shape, bool) if mask is None else mask > 0
    peak = float(np.max(image[usable])) if usable.any() else 0.0
    if peak <= 0:
        raise ValueError(f"{path.name}: no usable pixel is positive; check the mask and the background subtraction")
    k = NORMALIZED_PEAK / peak
    image = image * k  # variance rms^2 + model/exposure scales by k^2 with rms * k and exposure / k
    noise = {"bkg_rms": noise["bkg_rms"] * k, "exposure": noise["exposure"] / k}
    ref = m["reference"]
    if "theta_E" not in ref:
        raise ValueError(f"{path.name}: reference needs theta_E (and theta_E_err)")
    return RealSystem(
        name=m["name"], anon_id=anonymous_id(m["name"]), is_fake=bool(m.get("is_fake")),
        geometry=Geometry(image.shape[0], scale, int(m.get("supersampling", DEFAULT_SUPERSAMPLING))),
        image=image, psf=psf / psf.sum(), noise=noise,
        noise_kernel=None if kernel is None else np.load(folder / kernel), mask=mask, flux_scale=k, reference=ref,
        level=m.get("level"))


def real_systems_dir() -> Path:
    """Where manifests live: LENSENV_REAL_DIR on the runner (real systems never leave it), else the packaged fake."""
    return Path(os.environ.get("LENSENV_REAL_DIR", REAL_SYSTEMS_DIR))


def find_system(anon_id: str, directory: str | Path | None = None) -> RealSystem:
    """The system whose anonymous id is `anon_id`, so a player never names the system or its file."""
    for path in sorted(Path(directory or real_systems_dir()).glob("*.json")):
        if anonymous_id(json.loads(path.read_text())["name"]) == anon_id:
            return load_system(path)
    raise KeyError(f"no real system with id {anon_id!r}")


def load_all(directory: str | Path = REAL_SYSTEMS_DIR, include_fake: bool = False) -> list[RealSystem]:
    systems = [load_system(p) for p in sorted(Path(directory).glob("*.json"))]
    return [s for s in systems if include_fake or not s.is_fake]
