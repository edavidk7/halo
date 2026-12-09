"""Turn Project Dinos I (Tan et al. 2024) HST cutouts and lens models into lensenv real-system manifests.

Run on the runner only: the manifests pair each system with its expert model. Each written file is named by the
system's anonymous id, so a player that lists the directory learns nothing.

    python colab/import_dinos.py catalog --dinos /content/dinos-i                 # features and tiers, all 77
    python colab/import_dinos.py build --dinos /content/dinos-i --out /content/real_systems NAME [NAME ...]

Tiers come from expert-side information only, fixed before any agent runs. A complication is a hand-drawn mask
(interlopers) or a masked companion (an extra region away from the lens centre; one on it masks the core). Hard:
external shear of 0.10 or more, two or more complications, or a complication with shear of 0.05 or more. Medium:
one complication or shear in [0.05, 0.10). Easy: neither.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import yaml

from lensenv.real_systems import anonymous_id

BAND_PREFERENCE = ("F814W", "F606W", "F555W", "F475X", "F475W", "F390W", "F160W")
SURVEYS = ("SLACS", "SL2S", "BELLS")
SHEAR_PRESENT, SHEAR_ABSENT = 0.04, 0.015  # simulated shear spans 0.04-0.09; between the two the call is unscored
TIER_SHEAR = (0.05, 0.10)
CORE_REGION_OFFSET = 0.15  # arcsec: an extra masked region this close to the lens centre masks its core


def _key(name: str) -> str:
    return re.sub(r"[^0-9A-Za-z]", "", name).upper()


def mass_table(dinos: Path) -> dict[str, dict[str, Any]]:
    out = {}
    for survey in SURVEYS:
        with open(dinos / "3_model_parameters" / "Data" / f"{survey}_mass_params.csv") as f:
            for row in csv.DictReader(f):
                out[_key(row["Lens_name"])] = {**row, "survey": survey}
    return out


def _band(config: dict[str, Any]) -> tuple[int, str]:
    bands = list(config["band"])
    for b in BAND_PREFERENCE:
        if b in bands:
            return bands.index(b), b
    return 0, bands[0]


def _extra_regions(mask_cfg: dict[str, Any], i: int) -> list[list[float]]:
    regions = (mask_cfg.get("extra_regions") or [None] * (i + 1))[i]
    return [list(map(float, r)) for r in (regions or [])]


def features(dinos: Path, name: str, table: dict[str, dict[str, Any]]) -> dict[str, Any]:
    cfg = yaml.safe_load((dinos / "2_dolphin_modelling" / "settings" / f"{name}_config.yml").read_text())
    i, band = _band(cfg)
    mask_cfg = cfg.get("mask", {})
    row = table[_key(name)]
    shear = float(row["γ ext"])
    cx, cy = (float(v) for v in mask_cfg["centroid_offset"][i])
    regions = _extra_regions(mask_cfg, i)
    companions = int(sum(bool(np.hypot(x - cx, y - cy) > CORE_REGION_OFFSET) for x, y, _ in regions))
    custom = (mask_cfg.get("custom_mask") or [None] * (i + 1))[i] is not None
    complications = companions + int(custom)
    if shear >= TIER_SHEAR[1] or complications >= 2 or (complications and shear >= TIER_SHEAR[0]):
        tier = "hard"
    elif complications or shear >= TIER_SHEAR[0]:
        tier = "medium"
    else:
        tier = "easy"
    return {"name": name, "survey": row["survey"], "band": band, "band_index": i, "theta_E": float(row["R_Ein"]),
            "theta_E_err": 0.5 * (abs(float(row["R_Ein_e1"])) + abs(float(row["R_Ein_e2"]))), "shear": shear,
            "companions": companions, "core_masked": len(regions) > companions, "custom_mask": custom,
            "mask_radius": float(mask_cfg["radius"][i]),
            "tier": tier, "config": cfg}


def _data_mask(cfg: dict[str, Any], i: int, shape: tuple[int, int], transform: np.ndarray, ra0: float,
               dec0: float) -> np.ndarray:
    """dolphin's mask for band i: its custom 0/1 mask (row-major), or a circle of `radius` about `centroid_offset`
    minus each extra region (x, y, r). Pixel (column x, row y) sits at (ra0, dec0) + transform @ (x, y), as in
    lenstronomy."""
    mask_cfg = cfg["mask"]
    custom = (mask_cfg.get("custom_mask") or [None] * (i + 1))[i]
    if custom is not None:
        return np.asarray(custom, float).reshape(shape)
    rows, cols = np.indices(shape)
    ra = ra0 + transform[0, 0] * cols + transform[0, 1] * rows
    dec = dec0 + transform[1, 0] * cols + transform[1, 1] * rows
    cx, cy = (float(v) for v in mask_cfg["centroid_offset"][i])
    keep = np.hypot(ra - cx, dec - cy) <= float(mask_cfg["radius"][i])
    for x, y, r in _extra_regions(mask_cfg, i):
        keep &= np.hypot(ra - x, dec - y) > r
    return keep.astype(float)


def build(dinos: Path, out: Path, name: str, table: dict[str, dict[str, Any]]) -> dict[str, Any]:
    f = features(dinos, name, table)
    cfg, i, band = f.pop("config"), f["band_index"], f["band"]
    folder = dinos / "2_dolphin_modelling" / "data" / name
    with h5py.File(folder / f"image_{name}_{band}.h5") as h:
        image = np.asarray(h["image_data"][()], float)
        rms = float(h["background_rms"][()])
        exposure = np.asarray(h["exposure_time"][()], float)
        transform = np.asarray(h["transform_pix2angle"][()], float)
        ra0, dec0 = float(h["ra_at_xy_0"][()]), float(h["dec_at_xy_0"][()])
    with h5py.File(folder / f"psf_{name}_{band}.h5") as h:
        psf = np.asarray(h["kernel_point_source"][()], float)
    mask = _data_mask(cfg, i, image.shape, transform, ra0, dec0)
    bad = ~np.isfinite(image) | ~np.isfinite(exposure) | (exposure <= 0)
    mask[bad] = 0.0
    image[bad] = 0.0
    exposure[bad] = float(np.median(exposure[~bad]))
    scale = float(np.sqrt(abs(np.linalg.det(transform))))
    claims = {}
    if f["shear"] >= SHEAR_PRESENT:
        claims["external_shear"] = True
    elif f["shear"] <= SHEAR_ABSENT:
        claims["external_shear"] = False
    anon = anonymous_id(name)
    out.mkdir(parents=True, exist_ok=True)
    for suffix, arr in (("image", image), ("psf", psf), ("exposure", exposure), ("mask", mask)):
        np.save(out / f"{anon}_{suffix}.npy", arr)
    manifest = {
        "name": name, "image": f"{anon}_image.npy", "pixel_scale": scale, "psf": f"{anon}_psf.npy",
        "noise": {"background_rms": rms, "exposure_time": f"{anon}_exposure.npy"}, "mask": f"{anon}_mask.npy",
        "reference": {"theta_E": f["theta_E"], "theta_E_err": f["theta_E_err"], "claims": claims,
                      "external_shear_magnitude": f["shear"],
                      "source": f"Tan et al. 2024 (Project Dinos I), {f['survey']}, {band}"},
        "tier": f["tier"],
        "features": {k: f[k] for k in ("companions", "core_masked", "custom_mask", "mask_radius", "survey")},
    }
    (out / f"{anon}.json").write_text(json.dumps(manifest, indent=1))
    return {"anon_id": anon, **{k: f[k] for k in ("name", "tier", "band", "theta_E", "shear")},
            "npix": image.shape[0], "pixel_scale": round(scale, 4), "usable_fraction": round(float(mask.mean()), 3)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=("catalog", "build"))
    p.add_argument("names", nargs="*")
    p.add_argument("--dinos", type=Path, required=True)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    table = mass_table(args.dinos)
    if args.cmd == "catalog":
        names = sorted(q.name.removesuffix("_config.yml")
                       for q in (args.dinos / "2_dolphin_modelling" / "settings").glob("*_config.yml"))
        for name in names:
            f = features(args.dinos, name, table)
            f.pop("config")
            print(json.dumps(f))
        return
    for name in args.names:
        print(json.dumps(build(args.dinos, args.out, name, table)))


if __name__ == "__main__":
    main()
