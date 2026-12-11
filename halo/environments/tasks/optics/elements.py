"""Optical element specifications and 3D black-box configuration schema."""

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from halo.environments.tasks.optics.geometry import (
    CUBE_HALF_WIDTH_MM,
    PORT_APERTURE_RADIUS_MM,
    PORT_FRAMES,
    PORT_NAMES,
    PortName,
    normalize_vector,
)

CentralElementType = Literal["empty", "mirror", "beamsplitter", "polarizing_beamsplitter", "prism"]
PortElementType = Literal["empty", "lens", "polarizer", "waveplate", "single_slit", "diffraction_grating", "pinhole"]
PrismAxisName = Literal["x", "y", "z"]

CENTRAL_ELEMENT_TYPES: tuple[CentralElementType, ...] = (
    "empty",
    "mirror",
    "beamsplitter",
    "polarizing_beamsplitter",
    "prism",
)
PORT_ELEMENT_TYPES: tuple[PortElementType, ...] = (
    "empty",
    "lens",
    "polarizer",
    "waveplate",
    "single_slit",
    "diffraction_grating",
    "pinhole",
)

# BK7-like Cauchy coefficients: n(lambda_nm) = n0 + B / (lambda_nm / 1000)^2.
DEFAULT_PRISM_N0: float = 1.5046
DEFAULT_PRISM_CAUCHY_B: float = 0.0042  # n(650nm)=1.5145, n(532nm)=1.5194, n(450nm)=1.5253


@dataclass(frozen=True)
class CentralElement:
    """Optical element placed at the center ``(0, 0, 0)`` of the 3D optical cube."""

    kind: CentralElementType = "empty"
    # Unit normal for mirror / beamsplitter / polarizing_beamsplitter (3D tuple).
    normal: tuple[float, float, float] | None = None
    # Reflectance in (0, 1) for non-polarizing beamsplitter.
    reflectance: float | None = None
    # Equilateral prism parameters: extrusion axis ("x", "y", or "z"), rotation angle in deg, Cauchy n0 & B.
    prism_axis: PrismAxisName | None = None
    orientation_deg: float | None = None
    n0: float = DEFAULT_PRISM_N0
    cauchy_b: float = DEFAULT_PRISM_CAUCHY_B
    side_length_mm: float = 24.0

    def refractive_index(self, wavelength_nm: float) -> float:
        """Cauchy refractive index ``n(lambda)`` for dispersive prism elements."""
        lam_um = wavelength_nm / 1000.0
        return self.n0 + self.cauchy_b / (lam_um * lam_um)

    def unit_normal(self) -> np.ndarray:
        """Normalized 3D surface normal for planar central elements."""
        if self.normal is None:
            raise ValueError(f"Central element '{self.kind}' requires a normal vector.")
        return normalize_vector(np.array(self.normal, dtype=np.float64))

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-safe dict omitting unset optional fields."""
        out: dict[str, Any] = {"kind": self.kind}
        if self.normal is not None:
            n = self.unit_normal()
            out["normal"] = [round(float(c), 6) for c in n]
        if self.reflectance is not None:
            out["reflectance"] = round(float(self.reflectance), 4)
        if self.prism_axis is not None:
            out["prism_axis"] = self.prism_axis
        if self.orientation_deg is not None:
            out["orientation_deg"] = round(float(self.orientation_deg) % 360.0, 3)
        if self.kind == "prism":
            out["n0"] = round(float(self.n0), 5)
            out["cauchy_b"] = round(float(self.cauchy_b), 6)
            out["side_length_mm"] = round(float(self.side_length_mm), 3)
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CentralElement":
        normal_raw = data.get("normal")
        normal = tuple(float(c) for c in normal_raw) if normal_raw is not None else None
        return cls(
            kind=data.get("kind", "empty"),
            normal=normal,
            reflectance=float(data["reflectance"]) if data.get("reflectance") is not None else None,
            prism_axis=data.get("prism_axis"),
            orientation_deg=float(data["orientation_deg"]) if data.get("orientation_deg") is not None else None,
            n0=float(data.get("n0", DEFAULT_PRISM_N0)),
            cauchy_b=float(data.get("cauchy_b", DEFAULT_PRISM_CAUCHY_B)),
            side_length_mm=float(data.get("side_length_mm", 24.0)),
        )


@dataclass(frozen=True)
class PortElement:
    """Optical element placed in one of the 6 port slots at distance ``distance_mm`` from the cube center."""

    kind: PortElementType = "empty"
    # Distance from cube center (0, 0, 0) along the port's outward normal (mm).
    distance_mm: float = 25.0
    # Transverse optical-axis decenter in the port's (u, v) plane (mm); (0, 0) is centered.
    center_u_mm: float = 0.0
    center_v_mm: float = 0.0
    # Lens focal length in mm (positive = convex/converging, negative = concave/diverging).
    focal_length_mm: float | None = None
    # Orientation angle in [0, 180) deg in the port's (u, v) plane:
    # - polarizer: transmission axis
    # - waveplate: fast axis
    # - single_slit: slit long axis (diffraction spreads perpendicular to this axis)
    # - diffraction_grating: stripe/groove direction (diffraction orders spread perpendicular to stripes)
    angle_deg: float | None = None
    # Waveplate retardance in degrees (90 = quarter-wave, 180 = half-wave).
    retardance_deg: float | None = None
    # Single-slit width in mm.
    slit_width_mm: float | None = None
    # Diffraction grating groove spacing (pitch) in mm.
    grating_pitch_mm: float | None = None
    # Pinhole diameter in mm.
    pinhole_diameter_mm: float | None = None
    aperture_radius_mm: float = PORT_APERTURE_RADIUS_MM

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"kind": self.kind}
        if self.kind != "empty":
            out["distance_mm"] = round(float(self.distance_mm), 3)
            if abs(self.center_u_mm) > 1e-6 or abs(self.center_v_mm) > 1e-6:
                out["center_u_mm"] = round(float(self.center_u_mm), 3)
                out["center_v_mm"] = round(float(self.center_v_mm), 3)
        if self.focal_length_mm is not None:
            out["focal_length_mm"] = round(float(self.focal_length_mm), 3)
        if self.angle_deg is not None:
            out["angle_deg"] = round(float(self.angle_deg) % 180.0, 3)
        if self.retardance_deg is not None:
            out["retardance_deg"] = round(float(self.retardance_deg), 3)
        if self.slit_width_mm is not None:
            out["slit_width_mm"] = round(float(self.slit_width_mm), 5)
        if self.grating_pitch_mm is not None:
            out["grating_pitch_mm"] = round(float(self.grating_pitch_mm), 5)
        if self.pinhole_diameter_mm is not None:
            out["pinhole_diameter_mm"] = round(float(self.pinhole_diameter_mm), 5)
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PortElement":
        return cls(
            kind=data.get("kind", "empty"),
            distance_mm=float(data.get("distance_mm", 25.0)),
            center_u_mm=float(data.get("center_u_mm", 0.0)),
            center_v_mm=float(data.get("center_v_mm", 0.0)),
            focal_length_mm=float(data["focal_length_mm"]) if data.get("focal_length_mm") is not None else None,
            angle_deg=float(data["angle_deg"]) if data.get("angle_deg") is not None else None,
            retardance_deg=float(data["retardance_deg"]) if data.get("retardance_deg") is not None else None,
            slit_width_mm=float(data["slit_width_mm"]) if data.get("slit_width_mm") is not None else None,
            grating_pitch_mm=float(data["grating_pitch_mm"]) if data.get("grating_pitch_mm") is not None else None,
            pinhole_diameter_mm=(
                float(data["pinhole_diameter_mm"]) if data.get("pinhole_diameter_mm") is not None else None
            ),
            aperture_radius_mm=float(data.get("aperture_radius_mm", PORT_APERTURE_RADIUS_MM)),
        )


def _default_ports() -> dict[PortName, PortElement]:
    return {port: PortElement(kind="empty") for port in PORT_NAMES}


@dataclass(frozen=True)
class OpticalBlackBoxSpec:
    """Complete ground-truth specification of a 3D optical black-box cube."""

    center: CentralElement = field(default_factory=CentralElement)
    ports: dict[PortName, PortElement] = field(default_factory=_default_ports)
    cube_half_width_mm: float = CUBE_HALF_WIDTH_MM
    noise_level: float = 0.0
    difficulty: str = "medium"

    def port_element(self, port: PortName) -> PortElement:
        return self.ports.get(port, PortElement(kind="empty"))

    def port_slot_center(self, port: PortName) -> np.ndarray:
        elem = self.port_element(port)
        return elem.distance_mm * PORT_FRAMES[port].normal

    def to_dict(self) -> dict[str, Any]:
        return {
            "center": self.center.to_dict(),
            "ports": {p: self.port_element(p).to_dict() for p in PORT_NAMES},
            "cube_half_width_mm": self.cube_half_width_mm,
            "noise_level": self.noise_level,
            "difficulty": self.difficulty,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "OpticalBlackBoxSpec":
        ports_raw = data.get("ports", {})
        ports: dict[PortName, PortElement] = {
            p: PortElement.from_dict(ports_raw[p]) if p in ports_raw else PortElement(kind="empty") for p in PORT_NAMES
        }
        return cls(
            center=CentralElement.from_dict(data.get("center", {})),
            ports=ports,
            cube_half_width_mm=float(data.get("cube_half_width_mm", CUBE_HALF_WIDTH_MM)),
            noise_level=float(data.get("noise_level", 0.0)),
            difficulty=str(data.get("difficulty", "medium")),
        )


def coupling_normal(port_a: PortName, port_b: PortName) -> tuple[float, float, float]:
    """Unit normal of a 45-degree planar mirror/beamsplitter that couples orthogonal ports ``port_a`` and ``port_b``."""
    na = PORT_FRAMES[port_a].normal
    nb = PORT_FRAMES[port_b].normal
    if abs(float(np.dot(na, nb))) > 1e-6:
        raise ValueError(f"Ports {port_a!r} and {port_b!r} are not orthogonal; cannot form a 45-degree coupler.")
    n = normalize_vector(na + nb)
    return (float(n[0]), float(n[1]), float(n[2]))
