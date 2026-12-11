"""3D optical cube geometry, port frames, and vector coordinate transforms."""

from dataclasses import dataclass
from typing import Literal

import numpy as np

PortName = Literal["+x", "-x", "+y", "-y", "+z", "-z"]
SlotName = Literal["center", "+x", "-x", "+y", "-y", "+z", "-z"]

PORT_NAMES: tuple[PortName, ...] = ("+x", "-x", "+y", "-y", "+z", "-z")
SLOT_NAMES: tuple[SlotName, ...] = ("center", "+x", "-x", "+y", "-y", "+z", "-z")

# Default physical dimensions of the 3D optical black-box cube (millimeters).
CUBE_HALF_WIDTH_MM: float = 50.0
PORT_APERTURE_RADIUS_MM: float = 12.0
SCREEN_HALF_WIDTH_MM: float = 60.0
DEFAULT_WAVELENGTH_NM: float = 650.0
SUPPORTED_WAVELENGTH_RANGE_NM: tuple[float, float] = (400.0, 700.0)


@dataclass(frozen=True)
class PortFrame:
    """Right-handed orthonormal frame ``(u, v, normal)`` on one face of the optical cube."""

    name: PortName
    normal: np.ndarray
    u_axis: np.ndarray
    v_axis: np.ndarray
    opposite: PortName


def _build_port_frames() -> dict[PortName, PortFrame]:
    specs: tuple[tuple[PortName, tuple[float, float, float], tuple[float, float, float], tuple[float, float, float], PortName], ...] = (
        ("+x", (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), "-x"),
        ("-x", (-1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, 1.0), "+x"),
        ("+y", (0.0, 1.0, 0.0), (-1.0, 0.0, 0.0), (0.0, 0.0, 1.0), "-y"),
        ("-y", (0.0, -1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0), "+y"),
        ("+z", (0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), "-z"),
        ("-z", (0.0, 0.0, -1.0), (1.0, 0.0, 0.0), (0.0, -1.0, 0.0), "+z"),
    )
    frames: dict[PortName, PortFrame] = {}
    for name, n_vec, u_vec, v_vec, opp in specs:
        n_arr = np.array(n_vec, dtype=np.float64)
        u_arr = np.array(u_vec, dtype=np.float64)
        v_arr = np.array(v_vec, dtype=np.float64)
        n_arr.setflags(write=False)
        u_arr.setflags(write=False)
        v_arr.setflags(write=False)
        frames[name] = PortFrame(name=name, normal=n_arr, u_axis=u_arr, v_axis=v_arr, opposite=opp)
    return frames


PORT_FRAMES: dict[PortName, PortFrame] = _build_port_frames()


def normalize_vector(vec: np.ndarray) -> np.ndarray:
    """Return a unit vector along ``vec``; raises ``ValueError`` on a near-zero vector."""
    arr = np.asarray(vec, dtype=np.float64)
    norm = float(np.linalg.norm(arr))
    if norm < 1e-12:
        raise ValueError("Cannot normalize a near-zero vector.")
    return arr / norm


def build_transverse_basis(direction: np.ndarray, hint_u: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Build a right-handed transverse basis ``(e1, e2)`` orthogonal to unit ``direction``."""
    k = normalize_vector(direction)
    if hint_u is not None:
        proj = hint_u - float(np.dot(hint_u, k)) * k
        if float(np.linalg.norm(proj)) > 1e-8:
            e1 = proj / float(np.linalg.norm(proj))
            e2 = np.cross(k, e1)
            return e1, e2
    ref = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(np.dot(k, ref))) > 0.9:
        ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    e1 = normalize_vector(ref - float(np.dot(ref, k)) * k)
    e2 = np.cross(k, e1)
    return e1, e2


def port_local_to_world_vector(port: PortName, angle_deg: float) -> np.ndarray:
    """Unit vector in port ``port``'s ``(u, v)`` plane at ``angle_deg`` measured from ``u`` toward ``v``."""
    frame = PORT_FRAMES[port]
    rad = np.deg2rad(angle_deg)
    return np.cos(rad) * frame.u_axis + np.sin(rad) * frame.v_axis


def world_to_port_uv(port: PortName, point: np.ndarray) -> tuple[float, float]:
    """Project a 3D world point onto port ``port``'s ``(u, v)`` coordinates (mm)."""
    frame = PORT_FRAMES[port]
    return float(np.dot(point, frame.u_axis)), float(np.dot(point, frame.v_axis))


def ray_plane_intersection(
    origin: np.ndarray,
    direction: np.ndarray,
    plane_point: np.ndarray,
    plane_normal: np.ndarray,
) -> float | None:
    """Positive distance ``t`` along ``origin + t * direction`` to the plane, or ``None`` if parallel/behind."""
    denom = float(np.dot(direction, plane_normal))
    if abs(denom) < 1e-9:
        return None
    t = float(np.dot(plane_point - origin, plane_normal)) / denom
    if t <= 1e-7:
        return None
    return t


def find_exit_port(
    origin: np.ndarray,
    direction: np.ndarray,
    cube_half_width_mm: float = CUBE_HALF_WIDTH_MM,
) -> tuple[PortName, float, np.ndarray] | None:
    """Find the first cube face hit by an internal ray ``origin + t * direction``."""
    best_port: PortName | None = None
    best_t: float = float("inf")
    best_pos: np.ndarray | None = None

    for port in PORT_NAMES:
        frame = PORT_FRAMES[port]
        # Only faces the ray is moving outward toward can be exit faces.
        if float(np.dot(direction, frame.normal)) <= 1e-9:
            continue
        plane_pt = cube_half_width_mm * frame.normal
        t = ray_plane_intersection(origin, direction, plane_pt, frame.normal)
        if t is not None and t < best_t:
            best_t = t
            best_port = port
            best_pos = origin + t * direction

    if best_port is None or best_pos is None:
        return None
    return best_port, best_t, best_pos
