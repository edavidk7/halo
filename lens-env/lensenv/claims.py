"""Claims an agent submits, their validation, and which claim each category tests."""

from __future__ import annotations

from typing import Any

from lensenv.levels import EnvConfig, get_config

CLAIM_HELP = {
    "mass_family": "main deflector profile: 'SIS', 'SIE' or (level 2+) 'EPL'",
    "external_shear": "true if the data need external shear",
    "subhalo": "true if a subhalo is present; then also give subhalo_position [x, y] in arcsec",
    "noise_as_given": "true if the stated background rms and exposure describe the data",
    "lens_light": "true if the lens galaxy's light is in the image",
    "source_complex": "true if the source needs more than one Sersic (clumps, structure)",
    "model_adequate": "false if no model the DSL allows fits the data to the noise (structure outside the DSL)",
}
CATEGORY_CLAIM = {
    "A": "mass_family",
    "B": "external_shear",
    "C": "noise_as_given",
    "D": "subhalo",
    "E": "mass_family",
    "F": "lens_light",
    "G": "source_complex",
    "H": "model_adequate",
}


class ClaimsError(ValueError):
    def __init__(self, errors: list[str]):
        self.errors = errors
        super().__init__("invalid claims:\n- " + "\n- ".join(errors))


def mass_families(level: int, config: EnvConfig | None = None) -> list[str]:
    lc = (config or get_config()).level(level)
    return [t for t in ("SIS", "SIE", "EPL") if t in lc.components["mass"]]


def validate_claims(claims: Any, level: int, config: EnvConfig | None = None) -> dict[str, Any]:
    """Raise ClaimsError listing every problem; return the claims with `subhalo_position` set (None when absent)."""
    cfg = config or get_config()
    lc = cfg.level(level)
    if not isinstance(claims, dict):
        raise ClaimsError([f"claims: expected an object with keys {list(lc.claims)}"])
    errors = []
    allowed = set(lc.claims) | {"subhalo_position"}
    for key in claims:
        if key not in allowed:
            errors.append(f"claims.{key}: not a level-{level} claim; claims are {sorted(allowed)}")
    for key in lc.claims:
        if key not in claims:
            errors.append(f"claims.{key}: missing ({CLAIM_HELP[key]})")
            continue
        value = claims[key]
        if key == "mass_family":
            fams = mass_families(level, cfg)
            if value not in fams:
                errors.append(f"claims.mass_family: {value!r} must be one of {fams}")
        elif not isinstance(value, bool):
            errors.append(f"claims.{key}: must be true or false, got {value!r}")
    out = dict(claims)
    pos = claims.get("subhalo_position")
    if claims.get("subhalo") is True:
        if (not isinstance(pos, list) or len(pos) != 2
                or not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in pos)):
            errors.append("claims.subhalo_position: with subhalo true, give [x, y] in arcsec, e.g. [0.9, -0.4]")
    elif pos is not None:
        errors.append("claims.subhalo_position: give it only with subhalo true (use null or omit it)")
    out["subhalo_position"] = pos if claims.get("subhalo") is True else None
    if errors:
        raise ClaimsError(errors)
    return out
