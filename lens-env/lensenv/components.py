"""Model components the DSL can name, their parameters, bounds and transforms, and the flat parameter layout.

Pure Python: the runner maps these onto herculens profiles in `lensenv.physics.render`.
Parameter paths read `<section>.<index>.<param>` (`mass.0.theta_E`) or `noise.<param>`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

Scale = Literal["linear", "log", "real"]
SECTIONS = ("mass", "lens_light", "source")
# Light amplitudes are in data units per pixel, so one range holds on every grid; the renderer converts them to
# herculens's per-arcsec^2. The range is 0.01-1e4 per arcsec^2 at the 0.08" reference pixel.
REFERENCE_PIXEL_AREA = 0.08**2
AMP_LOW, AMP_HIGH = 0.01 * REFERENCE_PIXEL_AREA, 1e4 * REFERENCE_PIXEL_AREA
LIGHT_AMPLITUDES = ("amp", "amps")
FIELD_HALF_WIDTH = 3.2  # arcsec, half the widest level field (128 px x 0.05")


@dataclass(frozen=True)
class ParamDef:
    """One named parameter. `linear` and `log` are bounded through a sigmoid; `real` is unbounded."""

    name: str
    low: float
    high: float
    init: float
    scale: Scale = "linear"
    description: str = ""


@dataclass(frozen=True)
class ComponentDef:
    type: str
    section: str
    profile: str  # herculens profile name
    params: tuple[ParamDef, ...]
    description: str
    agent_visible: bool = True
    max_count: int = 1


_CENTER_LENS = (
    ParamDef("center_x", -0.6, 0.6, 0.0, description="lens center x (arcsec)"),
    ParamDef("center_y", -0.6, 0.6, 0.0, description="lens center y (arcsec)"),
)
_ELLIPTICITY = (
    ParamDef("e1", -0.4, 0.4, 0.02, description="ellipticity component e1 = (1-q)/(1+q) cos 2phi"),
    ParamDef("e2", -0.4, 0.4, -0.02, description="ellipticity component e2 = (1-q)/(1+q) sin 2phi"),
)
_THETA_E = ParamDef("theta_E", 0.3, 2.5, 1.2, description="Einstein radius (arcsec)")

COMPONENTS: dict[tuple[str, str], ComponentDef] = {}


def _register(c: ComponentDef) -> None:
    COMPONENTS[(c.section, c.type)] = c


_register(ComponentDef("SIS", "mass", "SIS", (_THETA_E, *_CENTER_LENS), "singular isothermal sphere"))
_register(ComponentDef("SIE", "mass", "SIE", (_THETA_E, *_ELLIPTICITY, *_CENTER_LENS), "singular isothermal ellipsoid"))
_register(
    ComponentDef(
        "EPL",
        "mass",
        "EPL",
        (_THETA_E, ParamDef("gamma", 1.4, 2.6, 2.0, description="3D density slope; 2 is isothermal"),
         *_ELLIPTICITY, *_CENTER_LENS),
        "elliptical power law with free slope",
    )
)
_register(
    ComponentDef(
        "SHEAR",
        "mass",
        "SHEAR",
        (ParamDef("gamma1", -0.25, 0.25, 0.0, description="external shear component 1"),
         ParamDef("gamma2", -0.25, 0.25, 0.0, description="external shear component 2")),
        "external shear centred on the origin",
    )
)
_register(
    ComponentDef(
        "SUBHALO",
        "mass",
        "SIS",
        (ParamDef("theta_E", 0.005, 0.5, 0.05, "log", "subhalo Einstein radius (arcsec)"),
         ParamDef("center_x", -FIELD_HALF_WIDTH, FIELD_HALF_WIDTH, 1.0, description="subhalo x (arcsec)"),
         ParamDef("center_y", -FIELD_HALF_WIDTH, FIELD_HALF_WIDTH, 0.0, description="subhalo y (arcsec)")),
        "SIS subhalo; give its init position from a residual peak",
    )
)
# Truth-only: angular structure the DSL cannot express (category H).
_register(
    ComponentDef(
        "MULTIPOLE",
        "mass",
        "MULTIPOLE",
        (ParamDef("m", 2.0, 6.0, 4.0, description="multipole order (fixed)"),
         ParamDef("a_m", 0.0, 0.2, 0.0, description="multipole strength (arcsec)"),
         ParamDef("phi_m", -3.1416, 3.1416, 0.0, description="multipole angle (rad)"),
         *_CENTER_LENS),
        "mass multipole (truth only)",
        agent_visible=False,
        max_count=2,
    )
)
_register(
    ComponentDef(
        "SERSIC",
        "lens_light",
        "SERSIC_ELLIPSE",
        (ParamDef("amp", AMP_LOW, AMP_HIGH, 10.0 * REFERENCE_PIXEL_AREA, "log",
                  "brightness at R_sersic, in data units per pixel"),
         ParamDef("R_sersic", 0.05, 3.0, 0.6, "log", "half-light radius (arcsec)"),
         ParamDef("n_sersic", 0.5, 6.0, 3.0, description="Sersic index"),
         *_ELLIPTICITY, *_CENTER_LENS),
        "elliptical Sersic lens light; a second one (e.g. n~1 beside n~4) fits a real elliptical's core and envelope",
        max_count=2,
    )
)
_register(
    ComponentDef(
        "SERSIC",
        "source",
        "SERSIC_ELLIPSE",
        (ParamDef("amp", AMP_LOW, AMP_HIGH, 10.0 * REFERENCE_PIXEL_AREA, "log",
                  "brightness at R_sersic, in data units per pixel"),
         ParamDef("R_sersic", 0.01, 1.5, 0.2, "log", "half-light radius (arcsec)"),
         ParamDef("n_sersic", 0.5, 6.0, 1.5, description="Sersic index"),
         *_ELLIPTICITY,
         ParamDef("center_x", -1.0, 1.0, 0.0, description="source x (arcsec)"),
         ParamDef("center_y", -1.0, 1.0, 0.0, description="source y (arcsec)")),
        "elliptical Sersic source",
    )
)
_register(
    ComponentDef(
        "SHAPELETS",
        "source",
        "SHAPELETS",
        (ParamDef("beta", 0.02, 0.6, 0.15, "log", "shapelet scale (arcsec)"),
         ParamDef("center_x", -1.0, 1.0, 0.0, description="shapelet centre x (arcsec)"),
         ParamDef("center_y", -1.0, 1.0, 0.0, description="shapelet centre y (arcsec)"),
         ParamDef("amps", float("-inf"), float("inf"), 0.0, "real", "shapelet coefficients, data units per pixel")),
        "Gauss-Hermite shapelets on top of the Sersic source; set n_max",
    )
)
# Truth-only compact clumps (category G); the agent models them with shapelets.
_register(
    ComponentDef(
        "GAUSSIAN",
        "source",
        "GAUSSIAN",
        (ParamDef("amp", 1e-4 * REFERENCE_PIXEL_AREA, 1e4 * REFERENCE_PIXEL_AREA, REFERENCE_PIXEL_AREA, "log",
                  "total flux times the pixel area"),
         ParamDef("sigma", 0.005, 0.5, 0.05, "log", "width (arcsec)"),
         ParamDef("center_x", -1.0, 1.0, 0.0),
         ParamDef("center_y", -1.0, 1.0, 0.0)),
        "round Gaussian clump (truth only)",
        agent_visible=False,
        max_count=4,
    )
)

NOISE_PARAMS = (
    ParamDef("log_bkg_scale", -1.6, 1.6, 0.0, description="ln of (true background rms / stated rms)"),
    ParamDef("log_exposure_scale", -2.5, 2.5, 0.0, description="ln of (true exposure / stated exposure)"),
)
MAIN_MASS_TYPES = ("SIS", "SIE", "EPL")


def get_component(section: str, ctype: str) -> ComponentDef:
    key = (section, ctype)
    if key not in COMPONENTS:
        known = sorted(t for s, t in COMPONENTS if s == section)
        raise KeyError(f"unknown {section} component {ctype!r}; known: {known}")
    return COMPONENTS[key]


def shapelet_count(n_max: int) -> int:
    return (n_max + 1) * (n_max + 2) // 2


def param_size(comp: dict[str, Any], pdef: ParamDef) -> int:
    if comp["type"] == "SHAPELETS" and pdef.name == "amps":
        return shapelet_count(int(comp["n_max"]))
    return 1


@dataclass(frozen=True)
class LayoutEntry:
    path: str
    section: str
    index: int  # component index within its section; -1 for noise
    ctype: str
    pdef: ParamDef
    offset: int
    size: int


@dataclass(frozen=True)
class ParamLayout:
    """Ordered flat layout of every parameter of a model structure, noise parameters last."""

    entries: tuple[LayoutEntry, ...]
    size: int
    structure_key: str

    def entry(self, path: str) -> LayoutEntry:
        for e in self.entries:
            if e.path == path:
                return e
        raise KeyError(path)

    def paths(self) -> list[str]:
        return [e.path for e in self.entries]

    def has(self, path: str) -> bool:
        return any(e.path == path for e in self.entries)

    @property
    def amplitude_slots(self) -> tuple[int, ...]:
        """Flat indices of every light amplitude (`amp`, `amps`): the image is linear in them."""
        return tuple(i for e in self.entries if e.section in ("lens_light", "source")
                     and e.pdef.name in LIGHT_AMPLITUDES for i in range(e.offset, e.offset + e.size))


def structure_key(spec: dict[str, Any]) -> str:
    """Canonical key of the model structure: what changes the compiled function, nothing else."""
    parts = []
    for section in SECTIONS:
        names = []
        for comp in spec.get(section, []):
            name = comp["type"]
            if comp["type"] == "SHAPELETS":
                name += f"(n={int(comp['n_max'])})"
            if comp["type"] == "MULTIPOLE":
                name += f"(m={int(comp['m'])})"
            names.append(name)
        parts.append(f"{section}:{'+'.join(names)}")
    return ";".join(parts)


def build_layout(spec: dict[str, Any]) -> ParamLayout:
    entries: list[LayoutEntry] = []
    offset = 0
    for section in SECTIONS:
        for i, comp in enumerate(spec.get(section, [])):
            cdef = get_component(section, comp["type"])
            for pdef in cdef.params:
                if comp["type"] == "MULTIPOLE" and pdef.name == "m":
                    continue  # order is structural, passed as a constant
                size = param_size(comp, pdef)
                entries.append(LayoutEntry(f"{section}.{i}.{pdef.name}", section, i, comp["type"], pdef, offset, size))
                offset += size
    for pdef in NOISE_PARAMS:
        entries.append(LayoutEntry(f"noise.{pdef.name}", "noise", -1, "NOISE", pdef, offset, 1))
        offset += 1
    return ParamLayout(tuple(entries), offset, structure_key(spec))


def main_mass_index(spec: dict[str, Any]) -> int:
    for i, comp in enumerate(spec.get("mass", [])):
        if comp["type"] in MAIN_MASS_TYPES:
            return i
    raise ValueError("spec has no main mass component (SIS, SIE or EPL)")


def find_component(spec: dict[str, Any], section: str, ctype: str) -> int | None:
    for i, comp in enumerate(spec.get(section, [])):
        if comp["type"] == ctype:
            return i
    return None
