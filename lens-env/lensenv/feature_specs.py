"""Specs derived from a truth: its own structure with the true values as init, and the counterfactual models with
and without one category's feature that the readiness test and the detectability check compare."""

from __future__ import annotations

import copy
import math
from collections.abc import Callable
from typing import Any

from lensenv.levels import LevelConfig
from lensenv.truth import TruthModel

ORACLE_SHAPELET_ORDER = 6


def spec_from_truth(truth: TruthModel, include_truth_only: bool = False,
                    shapelet_order: int = ORACLE_SHAPELET_ORDER) -> dict[str, Any]:
    """The truth's structure as a spec with the true values as init. Truth-only components (multipoles, Gaussian
    clumps) are kept with `include_truth_only`, otherwise dropped (multipoles) or replaced by shapelets (clumps)."""
    init: dict[str, Any] = {}
    spec: dict[str, Any] = {"mass": [], "lens_light": [], "source": [],
                            "noise": {"model": "free" if truth.flags["C"] else "given"}}
    for section in ("mass", "lens_light", "source"):
        for i, comp in enumerate(truth.spec[section]):
            if comp["type"] in ("MULTIPOLE", "GAUSSIAN") and not include_truth_only:
                continue
            j = len(spec[section])
            spec[section].append(dict(comp))
            prefix = f"{section}.{i}."
            for path, value in truth.params.items():
                if path.startswith(prefix):
                    name = path[len(prefix):]
                    if name in ("e1", "e2") and value == 0.0:
                        value = 1e-3  # the ellipticity gradient is undefined at exactly zero
                    init[f"{section}.{j}.{name}"] = value
    if any(c["type"] == "GAUSSIAN" for c in truth.spec["source"]) and not include_truth_only:
        k = len(spec["source"])
        spec["source"].append({"type": "SHAPELETS", "n_max": shapelet_order})
        init[f"source.{k}.center_x"], init[f"source.{k}.center_y"] = truth.source_position()
    if truth.flags["C"]:
        init["noise.log_bkg_scale"] = math.log(truth.noise_true["bkg_rms"] / truth.noise_stated["bkg_rms"])
        init["noise.log_exposure_scale"] = math.log(truth.noise_true["exposure"] / truth.noise_stated["exposure"])
    spec["init"] = init
    return spec


def _reindex_remove(spec: dict[str, Any], section: str, keep: Callable[[dict[str, Any]], bool]) -> dict[str, Any]:
    new = copy.deepcopy(spec)
    kept, mapping = [], {}
    for i, comp in enumerate(spec[section]):
        if keep(comp):
            mapping[i] = len(kept)
            kept.append(comp)
    new[section] = kept
    init = {}
    for path, value in spec.get("init", {}).items():
        parts = path.split(".")
        if parts[0] == section:
            i = int(parts[1])
            if i not in mapping:
                continue
            path = ".".join([section, str(mapping[i]), *parts[2:]])
        init[path] = value
    new["init"] = init
    return new


def _retype_main(spec: dict[str, Any], new_type: str) -> dict[str, Any]:
    new = copy.deepcopy(spec)
    new["mass"][0] = {"type": new_type}
    drop = {"SIS": ("e1", "e2", "gamma"), "SIE": ("gamma",)}.get(new_type, ())
    new["init"] = {k: v for k, v in spec["init"].items() if not (k.startswith("mass.0.") and k.split(".")[2] in drop)}
    return new


def spec_with_feature(category: str, spec: dict[str, Any], truth: TruthModel) -> dict[str, Any]:
    """The model with the feature, carrying no parameter beyond the feature's own that the truth pins: a round
    lens's ellipticity is fixed when the slope is tested (E), and multipoles share the lens centre (H)."""
    new = copy.deepcopy(spec)
    if category == "E" and not truth.flags["A"]:
        new["fixed"] = {**new.get("fixed", {}), "mass.0.e1": 0.0, "mass.0.e2": 0.0}
    if category == "H":
        for i, comp in enumerate(new["mass"]):
            if comp["type"] == "MULTIPOLE":
                new["tied"] = {**new.get("tied", {}), f"mass.{i}.center_x": "mass.0.center_x",
                               f"mass.{i}.center_y": "mass.0.center_y"}
    return new


def spec_without_feature(category: str, spec: dict[str, Any], truth: TruthModel) -> dict[str, Any]:
    if category == "A":
        return _retype_main(spec, "SIS")
    if category == "B":
        return _reindex_remove(spec, "mass", lambda c: c["type"] != "SHEAR")
    if category == "C":
        new = copy.deepcopy(spec)
        new["noise"] = {"model": "given"}
        new["init"] = {k: v for k, v in spec["init"].items() if not k.startswith("noise.")}
        return new
    if category == "D":
        return _reindex_remove(spec, "mass", lambda c: c["type"] != "SUBHALO")
    if category == "E":
        return _retype_main(spec, "SIE" if truth.flags["A"] else "SIS")
    if category == "F":
        return _reindex_remove(spec, "lens_light", lambda c: False)
    if category == "G":
        return _reindex_remove(spec, "source", lambda c: c["type"] == "SERSIC")
    if category == "H":
        return _reindex_remove(spec, "mass", lambda c: c["type"] != "MULTIPOLE")
    raise ValueError(category)


def counterfactual_shapelet_order(lc: LevelConfig) -> int:
    """Shapelet order of the shapelet source that stands in for a truth's clumps in the counterfactual models."""
    return min(ORACLE_SHAPELET_ORDER, lc.max_shapelet_order or 1)


def counterfactual_specs(category: str, truth: TruthModel,
                         shapelet_order: int) -> tuple[dict[str, Any], dict[str, Any]]:
    """The models with and without `category`'s feature for a system that carries it, from the true values.
    Multipoles are truth-only components, so H's models keep them where the truth has them."""
    spec = spec_from_truth(truth, category == "H", shapelet_order)
    return spec_with_feature(category, spec, truth), spec_without_feature(category, spec, truth)
