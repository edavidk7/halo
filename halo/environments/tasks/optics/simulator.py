"""3D compounding optical simulator: ray tracing, Gaussian ABCD beams, 3D Jones polarization, and diffraction."""

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from halo.environments.tasks.optics.elements import CentralElement, OpticalBlackBoxSpec, PortElement
from halo.environments.tasks.optics.geometry import (
    DEFAULT_WAVELENGTH_NM,
    PORT_APERTURE_RADIUS_MM,
    PORT_FRAMES,
    PORT_NAMES,
    SCREEN_HALF_WIDTH_MM,
    SUPPORTED_WAVELENGTH_RANGE_NM,
    PortName,
    build_transverse_basis,
    find_exit_port,
    normalize_vector,
    port_local_to_world_vector,
    ray_plane_intersection,
    world_to_port_uv,
)

PolarizationMode = Literal["linear", "circular_right", "circular_left", "unpolarized"]

INPUT_POWER_MW: float = 10.0
INPUT_BEAM_WAIST_MM: float = 1.0
CENTER_ELEMENT_APERTURE_MM: float = 18.0
MIN_POWER_THRESHOLD_MW: float = 1e-4
MAX_BOUNCES: int = 8
MAX_PRISM_INTERNAL_BOUNCES: int = 4

# Relative power weights for diffraction grating orders m = 0, +-1, +-2 (normalized over propagating orders).
_GRATING_ORDER_WEIGHTS: dict[int, float] = {0: 0.34, 1: 0.23, -1: 0.23, 2: 0.10, -2: 0.10}
# Single-slit Fraunhofer secondary maxima: (u_zero_multiple, relative_intensity).
_SINGLE_SLIT_SECONDARY_MAXIMA: tuple[tuple[float, float], ...] = ((1.4303, 0.0472), (2.4590, 0.0165))
# Circular pinhole Airy first bright ring: (radius_in_lambda_over_D, relative_intensity).
_AIRY_FIRST_RING_FACTOR: float = 1.635
_AIRY_FIRST_RING_INTENSITY: float = 0.0175


@dataclass(frozen=True)
class LaserExperiment:
    """Parameters of one benchtop laser measurement on the 3D optical black-box."""

    port: PortName
    offset_u_mm: float = 0.0
    offset_v_mm: float = 0.0
    angle_u_deg: float = 0.0
    angle_v_deg: float = 0.0
    wavelength_nm: float = DEFAULT_WAVELENGTH_NM
    polarization_mode: PolarizationMode = "linear"
    polarization_angle_deg: float = 0.0
    screen_distance_mm: float = 100.0
    analyzer_angle_deg: float | None = None
    input_power_mw: float = INPUT_POWER_MW


@dataclass
class _DiffractionState:
    """Tracks Fraunhofer diffraction envelope/rings propagated through downstream ABCD optics."""

    kind: Literal["single_slit", "pinhole"]
    aperture_mm: float
    spread_dir: np.ndarray
    abcd: np.ndarray  # 2x2 matrix [[A, B], [C, D]]


@dataclass
class _BeamState:
    """One coherent 3D paraxial beam branch inside the optical cube."""

    origin: np.ndarray
    direction: np.ndarray
    wavelength_nm: float
    electric_field: np.ndarray  # complex128 shape (3,), orthogonal to direction; ||E||^2 = power in mW
    q_param: complex  # Gaussian complex beam parameter q = z + i * z_R (mm)
    diffraction: _DiffractionState | None = None
    bounces: int = 0
    last_hit: str | None = None

    def power_mw(self) -> float:
        return float(np.vdot(self.electric_field, self.electric_field).real)

    def propagate(self, distance_mm: float) -> "_BeamState":
        new_diff = None
        if self.diffraction is not None:
            prop = np.array([[1.0, distance_mm], [0.0, 1.0]], dtype=np.float64)
            new_diff = _DiffractionState(
                kind=self.diffraction.kind,
                aperture_mm=self.diffraction.aperture_mm,
                spread_dir=self.diffraction.spread_dir.copy(),
                abcd=prop @ self.diffraction.abcd,
            )
        return _BeamState(
            origin=self.origin + distance_mm * self.direction,
            direction=self.direction.copy(),
            wavelength_nm=self.wavelength_nm,
            electric_field=self.electric_field.copy(),
            q_param=self.q_param + distance_mm,
            diffraction=new_diff,
            bounces=self.bounces,
            last_hit=self.last_hit,
        )

    def spot_radius_mm(self) -> float:
        """Gaussian 1/e^2 beam radius at the current plane (mm)."""
        lam_mm = self.wavelength_nm * 1e-6
        inv_q_imag = (1.0 / self.q_param).imag
        if inv_q_imag >= -1e-15:
            return INPUT_BEAM_WAIST_MM
        return float(np.sqrt(-lam_mm / (np.pi * inv_q_imag)))


@dataclass
class _RawPeak:
    """Accumulated physical peak on a port's external screen before noise/serialization."""

    u_mm: float
    v_mm: float
    width_u_mm: float
    width_v_mm: float
    stokes: np.ndarray = field(default_factory=lambda: np.zeros(4, dtype=np.float64))


def _project_field_orthogonal(e_field: np.ndarray, new_direction: np.ndarray) -> np.ndarray:
    """Project a complex 3D E-field orthogonal to ``new_direction`` while conserving total power."""
    power = float(np.vdot(e_field, e_field).real)
    if power < 1e-18:
        return np.zeros(3, dtype=np.complex128)
    proj = e_field - np.dot(e_field, new_direction) * new_direction
    proj_power = float(np.vdot(proj, proj).real)
    if proj_power < 1e-18:
        e1, _ = build_transverse_basis(new_direction)
        return np.sqrt(power) * e1.astype(np.complex128)
    return proj * np.sqrt(power / proj_power)


def _reflect_direction(direction: np.ndarray, normal: np.ndarray) -> np.ndarray:
    return normalize_vector(direction - 2.0 * float(np.dot(direction, normal)) * normal)


def _sp_decomposition(
    direction: np.ndarray,
    normal: np.ndarray,
    electric_field: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, complex, complex]:
    """Decompose ``electric_field`` into s-pol (perp to incidence plane) and p-pol (in incidence plane)."""
    s_raw = np.cross(direction, normal)
    s_norm = float(np.linalg.norm(s_raw))
    if s_norm < 1e-8:
        s_hat, p_hat = build_transverse_basis(direction)
    else:
        s_hat = s_raw / s_norm
        p_hat = normalize_vector(np.cross(direction, s_hat))
    e_s = complex(np.dot(electric_field, s_hat))
    e_p = complex(np.dot(electric_field, p_hat))
    return s_hat, p_hat, e_s, e_p


def _reflect_field(
    direction: np.ndarray,
    normal: np.ndarray,
    electric_field: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Reflect both propagation direction and 3D complex electric field off a planar surface."""
    k_ref = _reflect_direction(direction, normal)
    s_hat, _, e_s, e_p = _sp_decomposition(direction, normal, electric_field)
    p_ref = normalize_vector(np.cross(k_ref, s_hat))
    e_ref = -e_s * s_hat + e_p * p_ref
    return k_ref, e_ref


def _refract_ray_3d(
    direction: np.ndarray,
    outward_normal: np.ndarray,
    n_from: float,
    n_to: float,
) -> tuple[np.ndarray, bool]:
    """3D vector Snell's law. Returns ``(new_direction, is_tir)``."""
    # Orient normal against incoming ray so dot(direction, n) < 0.
    n = outward_normal if float(np.dot(direction, outward_normal)) < 0.0 else -outward_normal
    cos_i = -float(np.dot(direction, n))
    eta = n_from / n_to
    sin2_t = eta * eta * max(0.0, 1.0 - cos_i * cos_i)
    if sin2_t > 1.0 - 1e-12:
        return _reflect_direction(direction, n), True
    cos_t = float(np.sqrt(max(0.0, 1.0 - sin2_t)))
    k_t = normalize_vector(eta * direction + (eta * cos_i - cos_t) * n)
    return k_t, False


def _prism_face_planes(prism: CentralElement) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return ``(face_center, outward_normal)`` for the 3 side faces of an equilateral prism centered at origin."""
    axis = prism.prism_axis or "z"
    if axis == "z":
        u_ax, v_ax = np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])
    elif axis == "y":
        u_ax, v_ax = np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])
    else:
        u_ax, v_ax = np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])

    # Inradius of equilateral triangle of side L is L / (2 * sqrt(3)).
    inradius = prism.side_length_mm / (2.0 * np.sqrt(3.0))
    base_deg = prism.orientation_deg or 0.0
    planes: list[tuple[np.ndarray, np.ndarray]] = []
    for k in range(3):
        theta = np.deg2rad(base_deg + k * 120.0)
        normal = np.cos(theta) * u_ax + np.sin(theta) * v_ax
        planes.append((inradius * normal, normal))
    return planes


def _intersect_prism_entry(
    origin: np.ndarray,
    direction: np.ndarray,
    prism: CentralElement,
) -> tuple[float, int, np.ndarray] | None:
    """Slab-method ray intersection with the infinite triangular prism (clamped along extrusion axis)."""
    planes = _prism_face_planes(prism)
    t_enter = -float("inf")
    t_exit = float("inf")
    enter_face = -1
    for idx, (pt, normal) in enumerate(planes):
        denom = float(np.dot(direction, normal))
        numer = float(np.dot(pt - origin, normal))
        if abs(denom) < 1e-10:
            if numer < 0.0:
                return None
            continue
        t = numer / denom
        if denom < 0.0:
            if t > t_enter:
                t_enter = t
                enter_face = idx
        else:
            if t < t_exit:
                t_exit = t
    if enter_face < 0 or t_enter <= 1e-6 or t_enter >= t_exit - 1e-6:
        return None
    hit = origin + t_enter * direction
    # Finite prism height along extrusion axis.
    axis_idx = {"x": 0, "y": 1, "z": 2}[prism.prism_axis or "z"]
    if abs(float(hit[axis_idx])) > CENTER_ELEMENT_APERTURE_MM:
        return None
    return t_enter, enter_face, planes[enter_face][1]


def _trace_through_prism(beam: _BeamState, prism: CentralElement, entry_face: int, entry_normal: np.ndarray) -> list[_BeamState]:
    """Refract ``beam`` into, through, and out of an equilateral dispersive prism."""
    n_glass = prism.refractive_index(beam.wavelength_nm)
    planes = _prism_face_planes(prism)

    k_in, tir = _refract_ray_3d(beam.direction, entry_normal, 1.0, n_glass)
    if tir:
        return []
    e_cur = _project_field_orthogonal(beam.electric_field, k_in)
    pos = beam.origin.copy()
    k_cur = k_in
    q_cur = beam.q_param
    diff_cur = beam.diffraction
    last_face = entry_face

    for _ in range(MAX_PRISM_INTERNAL_BOUNCES):
        best_t = float("inf")
        hit_face = -1
        hit_normal = None
        for idx, (pt, normal) in enumerate(planes):
            if idx == last_face:
                continue
            if float(np.dot(k_cur, normal)) <= 1e-9:
                continue
            t = ray_plane_intersection(pos, k_cur, pt, normal)
            if t is not None and t < best_t:
                best_t = t
                hit_face = idx
                hit_normal = normal
        if hit_face < 0 or hit_normal is None:
            return []

        # Optical path inside glass shifts q by best_t / n_glass.
        pos = pos + best_t * k_cur
        q_cur = q_cur + best_t / n_glass
        if diff_cur is not None:
            prop = np.array([[1.0, best_t / n_glass], [0.0, 1.0]], dtype=np.float64)
            diff_cur = _DiffractionState(
                kind=diff_cur.kind,
                aperture_mm=diff_cur.aperture_mm,
                spread_dir=diff_cur.spread_dir.copy(),
                abcd=prop @ diff_cur.abcd,
            )

        k_out, is_tir = _refract_ray_3d(k_cur, hit_normal, n_glass, 1.0)
        if not is_tir:
            e_out = _project_field_orthogonal(e_cur, k_out)
            if diff_cur is not None:
                spread_out = diff_cur.spread_dir - float(np.dot(diff_cur.spread_dir, k_out)) * k_out
                if float(np.linalg.norm(spread_out)) > 1e-8:
                    diff_cur = _DiffractionState(
                        kind=diff_cur.kind,
                        aperture_mm=diff_cur.aperture_mm,
                        spread_dir=normalize_vector(spread_out),
                        abcd=diff_cur.abcd,
                    )
            return [
                _BeamState(
                    origin=pos + 1e-4 * k_out,
                    direction=k_out,
                    wavelength_nm=beam.wavelength_nm,
                    electric_field=e_out,
                    q_param=q_cur,
                    diffraction=diff_cur,
                    bounces=beam.bounces + 1,
                    last_hit="center",
                )
            ]

        # Internal reflection off prism face.
        k_cur, e_cur = _reflect_field(k_cur, hit_normal, e_cur)
        last_face = hit_face

    return []


def _apply_central_element(beam: _BeamState, center: CentralElement) -> list[_BeamState]:
    """Interact ``beam`` (already positioned at the central element hit point) with ``center``."""
    if center.kind == "empty":
        return [beam]

    if center.kind == "mirror":
        n = center.unit_normal()
        k_ref, e_ref = _reflect_field(beam.direction, n, beam.electric_field)
        new_diff = None
        if beam.diffraction is not None:
            s_ref = normalize_vector(
                beam.diffraction.spread_dir - 2.0 * float(np.dot(beam.diffraction.spread_dir, n)) * n
            )
            new_diff = _DiffractionState(
                kind=beam.diffraction.kind,
                aperture_mm=beam.diffraction.aperture_mm,
                spread_dir=s_ref,
                abcd=beam.diffraction.abcd.copy(),
            )
        return [
            _BeamState(
                origin=beam.origin + 1e-4 * k_ref,
                direction=k_ref,
                wavelength_nm=beam.wavelength_nm,
                electric_field=e_ref,
                q_param=beam.q_param,
                diffraction=new_diff,
                bounces=beam.bounces + 1,
                last_hit="center",
            )
        ]

    if center.kind == "beamsplitter":
        n = center.unit_normal()
        r_frac = center.reflectance if center.reflectance is not None else 0.5
        t_frac = 1.0 - r_frac
        k_ref, e_ref_full = _reflect_field(beam.direction, n, beam.electric_field)
        children: list[_BeamState] = []
        if t_frac > 1e-6:
            children.append(
                _BeamState(
                    origin=beam.origin + 1e-4 * beam.direction,
                    direction=beam.direction.copy(),
                    wavelength_nm=beam.wavelength_nm,
                    electric_field=np.sqrt(t_frac) * beam.electric_field,
                    q_param=beam.q_param,
                    diffraction=(
                        _DiffractionState(
                            beam.diffraction.kind,
                            beam.diffraction.aperture_mm,
                            beam.diffraction.spread_dir.copy(),
                            beam.diffraction.abcd.copy(),
                        )
                        if beam.diffraction is not None
                        else None
                    ),
                    bounces=beam.bounces + 1,
                    last_hit="center",
                )
            )
        if r_frac > 1e-6:
            new_diff = None
            if beam.diffraction is not None:
                s_ref = normalize_vector(
                    beam.diffraction.spread_dir - 2.0 * float(np.dot(beam.diffraction.spread_dir, n)) * n
                )
                new_diff = _DiffractionState(
                    beam.diffraction.kind,
                    beam.diffraction.aperture_mm,
                    s_ref,
                    beam.diffraction.abcd.copy(),
                )
            children.append(
                _BeamState(
                    origin=beam.origin + 1e-4 * k_ref,
                    direction=k_ref,
                    wavelength_nm=beam.wavelength_nm,
                    electric_field=np.sqrt(r_frac) * e_ref_full,
                    q_param=beam.q_param,
                    diffraction=new_diff,
                    bounces=beam.bounces + 1,
                    last_hit="center",
                )
            )
        return children

    if center.kind == "polarizing_beamsplitter":
        n = center.unit_normal()
        s_hat, p_hat, e_s, e_p = _sp_decomposition(beam.direction, n, beam.electric_field)
        k_ref = _reflect_direction(beam.direction, n)
        children = []
        if abs(e_p) ** 2 > MIN_POWER_THRESHOLD_MW:
            children.append(
                _BeamState(
                    origin=beam.origin + 1e-4 * beam.direction,
                    direction=beam.direction.copy(),
                    wavelength_nm=beam.wavelength_nm,
                    electric_field=e_p * p_hat,
                    q_param=beam.q_param,
                    diffraction=(
                        _DiffractionState(
                            beam.diffraction.kind,
                            beam.diffraction.aperture_mm,
                            beam.diffraction.spread_dir.copy(),
                            beam.diffraction.abcd.copy(),
                        )
                        if beam.diffraction is not None
                        else None
                    ),
                    bounces=beam.bounces + 1,
                    last_hit="center",
                )
            )
        if abs(e_s) ** 2 > MIN_POWER_THRESHOLD_MW:
            new_diff = None
            if beam.diffraction is not None:
                s_ref = normalize_vector(
                    beam.diffraction.spread_dir - 2.0 * float(np.dot(beam.diffraction.spread_dir, n)) * n
                )
                new_diff = _DiffractionState(
                    beam.diffraction.kind,
                    beam.diffraction.aperture_mm,
                    s_ref,
                    beam.diffraction.abcd.copy(),
                )
            children.append(
                _BeamState(
                    origin=beam.origin + 1e-4 * k_ref,
                    direction=k_ref,
                    wavelength_nm=beam.wavelength_nm,
                    electric_field=-e_s * s_hat,
                    q_param=beam.q_param,
                    diffraction=new_diff,
                    bounces=beam.bounces + 1,
                    last_hit="center",
                )
            )
        return children

    raise ValueError(f"Unsupported central element kind: {center.kind!r}")


def _apply_port_element(beam: _BeamState, port: PortName, elem: PortElement) -> list[_BeamState]:
    """Interact ``beam`` (already positioned at port ``port``'s slot plane) with ``elem``."""
    if elem.kind == "empty":
        return [beam]

    frame = PORT_FRAMES[port]
    r_perp = beam.origin - float(np.dot(beam.origin, frame.normal)) * frame.normal
    center_perp = elem.center_u_mm * frame.u_axis + elem.center_v_mm * frame.v_axis
    r_rel = r_perp - center_perp
    if float(np.linalg.norm(r_rel)) > elem.aperture_radius_mm:
        return []

    if elem.kind == "lens":
        f = elem.focal_length_mm
        if f is None or abs(f) < 1e-6:
            raise ValueError(f"Lens at port {port!r} requires a non-zero focal_length_mm.")
        # Thin-lens ray deflection relative to the lens optical center: k' = normalize(k - r_rel / f).
        k_new = normalize_vector(beam.direction - r_rel / f)
        e_new = _project_field_orthogonal(beam.electric_field, k_new)
        # Gaussian beam ABCD update: 1/q' = 1/q - 1/f.
        q_new = 1.0 / (1.0 / beam.q_param - 1.0 / f)
        new_diff = None
        if beam.diffraction is not None:
            lens_m = np.array([[1.0, 0.0], [-1.0 / f, 1.0]], dtype=np.float64)
            spread = beam.diffraction.spread_dir - float(np.dot(beam.diffraction.spread_dir, k_new)) * k_new
            spread_dir = normalize_vector(spread) if float(np.linalg.norm(spread)) > 1e-8 else beam.diffraction.spread_dir
            new_diff = _DiffractionState(
                kind=beam.diffraction.kind,
                aperture_mm=beam.diffraction.aperture_mm,
                spread_dir=spread_dir,
                abcd=lens_m @ beam.diffraction.abcd,
            )
        return [
            _BeamState(
                origin=beam.origin + 1e-4 * k_new,
                direction=k_new,
                wavelength_nm=beam.wavelength_nm,
                electric_field=e_new,
                q_param=q_new,
                diffraction=new_diff,
                bounces=beam.bounces + 1,
                last_hit=port,
            )
        ]

    if elem.kind == "polarizer":
        axis_world = port_local_to_world_vector(port, elem.angle_deg or 0.0)
        axis_perp = axis_world - float(np.dot(axis_world, beam.direction)) * beam.direction
        axis_hat = normalize_vector(axis_perp)
        e_new = np.dot(beam.electric_field, axis_hat) * axis_hat
        if float(np.vdot(e_new, e_new).real) < MIN_POWER_THRESHOLD_MW:
            return []
        return [
            _BeamState(
                origin=beam.origin + 1e-4 * beam.direction,
                direction=beam.direction.copy(),
                wavelength_nm=beam.wavelength_nm,
                electric_field=e_new,
                q_param=beam.q_param,
                diffraction=beam.diffraction,
                bounces=beam.bounces + 1,
                last_hit=port,
            )
        ]

    if elem.kind == "waveplate":
        fast_world = port_local_to_world_vector(port, elem.angle_deg or 0.0)
        fast_hat = normalize_vector(fast_world - float(np.dot(fast_world, beam.direction)) * beam.direction)
        slow_hat = normalize_vector(np.cross(beam.direction, fast_hat))
        gamma = np.deg2rad(elem.retardance_deg if elem.retardance_deg is not None else 180.0)
        e_fast = np.dot(beam.electric_field, fast_hat)
        e_slow = np.dot(beam.electric_field, slow_hat)
        e_new = e_fast * fast_hat + (np.exp(1j * gamma) * e_slow) * slow_hat
        return [
            _BeamState(
                origin=beam.origin + 1e-4 * beam.direction,
                direction=beam.direction.copy(),
                wavelength_nm=beam.wavelength_nm,
                electric_field=e_new,
                q_param=beam.q_param,
                diffraction=beam.diffraction,
                bounces=beam.bounces + 1,
                last_hit=port,
            )
        ]

    if elem.kind == "single_slit":
        slit_w = elem.slit_width_mm or 0.15
        slit_axis = port_local_to_world_vector(port, elem.angle_deg or 0.0)
        # Diffraction spreads perpendicular to the slit's long axis.
        spread_raw = np.cross(beam.direction, slit_axis)
        spread_dir = normalize_vector(spread_raw)
        # Slit transmission scales with overlap of Gaussian beam diameter and slit width.
        beam_d = max(2.0 * beam.spot_radius_mm(), slit_w)
        trans = min(1.0, slit_w / beam_d)
        # Also attenuate if beam center is far off-axis from the slit line.
        perp_offset = abs(float(np.dot(r_rel, spread_dir)))
        if perp_offset > max(beam.spot_radius_mm() * 2.5, slit_w * 2.0):
            return []
        trans *= float(np.exp(-2.0 * (perp_offset / max(beam.spot_radius_mm(), 0.25)) ** 2))
        e_new = np.sqrt(max(trans, 1e-6)) * beam.electric_field
        if float(np.vdot(e_new, e_new).real) < MIN_POWER_THRESHOLD_MW:
            return []
        return [
            _BeamState(
                origin=beam.origin + 1e-4 * beam.direction,
                direction=beam.direction.copy(),
                wavelength_nm=beam.wavelength_nm,
                electric_field=e_new,
                q_param=beam.q_param,
                diffraction=_DiffractionState(
                    kind="single_slit",
                    aperture_mm=slit_w,
                    spread_dir=spread_dir,
                    abcd=np.eye(2, dtype=np.float64),
                ),
                bounces=beam.bounces + 1,
                last_hit=port,
            )
        ]

    if elem.kind == "pinhole":
        diam = elem.pinhole_diameter_mm or 0.25
        # Circular pinhole (possibly decentered); check beam overlap with pinhole center.
        radial_offset = float(np.linalg.norm(r_rel))
        w = max(beam.spot_radius_mm(), 0.25)
        if radial_offset > max(w * 2.5, diam * 2.0):
            return []
        area_frac = min(1.0, (diam / (2.0 * w)) ** 2)
        trans = area_frac * float(np.exp(-2.0 * (radial_offset / w) ** 2))
        e_new = np.sqrt(max(trans, 1e-6)) * beam.electric_field
        if float(np.vdot(e_new, e_new).real) < MIN_POWER_THRESHOLD_MW:
            return []
        e1, _ = build_transverse_basis(beam.direction, frame.u_axis)
        return [
            _BeamState(
                origin=beam.origin + 1e-4 * beam.direction,
                direction=beam.direction.copy(),
                wavelength_nm=beam.wavelength_nm,
                electric_field=e_new,
                q_param=beam.q_param,
                diffraction=_DiffractionState(
                    kind="pinhole",
                    aperture_mm=diam,
                    spread_dir=e1,
                    abcd=np.eye(2, dtype=np.float64),
                ),
                bounces=beam.bounces + 1,
                last_hit=port,
            )
        ]

    if elem.kind == "diffraction_grating":
        pitch = elem.grating_pitch_mm or 0.01
        stripe_dir = port_local_to_world_vector(port, elem.angle_deg or 0.0)
        # Dispersion direction lies in the grating plane, perpendicular to the stripes.
        disp_dir = normalize_vector(np.cross(frame.normal, stripe_dir))
        lam_mm = beam.wavelength_nm * 1e-6

        # Project incoming k onto (disp_dir, stripe_dir, k_normal_sign * frame.normal).
        k_disp = float(np.dot(beam.direction, disp_dir))
        k_stripe = float(np.dot(beam.direction, stripe_dir))
        k_norm_sign = 1.0 if float(np.dot(beam.direction, frame.normal)) >= 0.0 else -1.0

        valid_orders: list[tuple[int, np.ndarray, float]] = []
        for order, weight in _GRATING_ORDER_WEIGHTS.items():
            k_disp_m = k_disp + order * (lam_mm / pitch)
            rem = 1.0 - k_disp_m * k_disp_m - k_stripe * k_stripe
            if rem <= 0.15:  # evanescent or grazing > ~67 deg
                continue
            k_m = normalize_vector(k_disp_m * disp_dir + k_stripe * stripe_dir + k_norm_sign * np.sqrt(rem) * frame.normal)
            valid_orders.append((order, k_m, weight))

        total_w = sum(w for _, _, w in valid_orders)
        children: list[_BeamState] = []
        for _, k_m, weight in valid_orders:
            e_m = _project_field_orthogonal(np.sqrt(weight / total_w) * beam.electric_field, k_m)
            if float(np.vdot(e_m, e_m).real) < MIN_POWER_THRESHOLD_MW:
                continue
            children.append(
                _BeamState(
                    origin=beam.origin + 1e-4 * k_m,
                    direction=k_m,
                    wavelength_nm=beam.wavelength_nm,
                    electric_field=e_m,
                    q_param=beam.q_param,
                    diffraction=beam.diffraction,
                    bounces=beam.bounces + 1,
                    last_hit=port,
                )
            )
        return children

    raise ValueError(f"Unsupported port element kind: {elem.kind!r}")


def _stokes_in_port_frame(electric_field: np.ndarray, port: PortName) -> np.ndarray:
    """Stokes vector ``[S0, S1, S2, S3]`` (mW) of a coherent field projected onto port ``port``'s ``(u, v)`` plane."""
    frame = PORT_FRAMES[port]
    eu = complex(np.dot(electric_field, frame.u_axis))
    ev = complex(np.dot(electric_field, frame.v_axis))
    s0 = float(abs(eu) ** 2 + abs(ev) ** 2)
    s1 = float(abs(eu) ** 2 - abs(ev) ** 2)
    s2 = float(2.0 * (eu * np.conj(ev)).real)
    s3 = float(2.0 * (eu * np.conj(ev)).imag)
    return np.array([s0, s1, s2, s3], dtype=np.float64)


def _apply_external_analyzer(stokes: np.ndarray, analyzer_angle_deg: float) -> np.ndarray:
    """Pass a Stokes vector through an ideal external linear polarizer at ``analyzer_angle_deg``."""
    rad2 = 2.0 * np.deg2rad(analyzer_angle_deg)
    c2 = float(np.cos(rad2))
    s2 = float(np.sin(rad2))
    out_i = 0.5 * (stokes[0] + c2 * stokes[1] + s2 * stokes[2])
    out_i = max(0.0, float(out_i))
    return np.array([out_i, out_i * c2, out_i * s2, 0.0], dtype=np.float64)


def _trace_single_beam(
    initial_beam: _BeamState,
    spec: OpticalBlackBoxSpec,
    internal_segments: list[dict[str, Any]] | None = None,
) -> list[tuple[PortName, _BeamState]]:
    """Trace one beam (and any split/diffracted children) until exiting a port or being absorbed."""
    queue: list[_BeamState] = [initial_beam]
    exited: list[tuple[PortName, _BeamState]] = []

    while queue:
        beam = queue.pop()
        if beam.bounces > MAX_BOUNCES or beam.power_mw() < MIN_POWER_THRESHOLD_MW:
            continue

        # Find the nearest event along the ray: active port slot, central element, or cube exit face.
        best_t = float("inf")
        event_kind: str | None = None
        event_payload: Any = None

        # 1. Port slot planes (only non-empty slots and not the one just hit).
        for port in PORT_NAMES:
            if beam.last_hit == port:
                continue
            elem = spec.port_element(port)
            if elem.kind == "empty":
                continue
            frame = PORT_FRAMES[port]
            plane_pt = elem.distance_mm * frame.normal
            t = ray_plane_intersection(beam.origin, beam.direction, plane_pt, frame.normal)
            if t is not None and t < best_t:
                hit = beam.origin + t * beam.direction
                # Only trigger if hit is inside the cube and near this port's arm.
                if np.all(np.abs(hit) <= spec.cube_half_width_mm + 1e-5):
                    r_perp = hit - float(np.dot(hit, frame.normal)) * frame.normal
                    if float(np.linalg.norm(r_perp)) <= elem.aperture_radius_mm + 2.0:
                        best_t = t
                        event_kind = "port_slot"
                        event_payload = (port, elem)

        # 2. Central element.
        if beam.last_hit != "center" and spec.center.kind != "empty":
            if spec.center.kind == "prism":
                prism_hit = _intersect_prism_entry(beam.origin, beam.direction, spec.center)
                if prism_hit is not None and prism_hit[0] < best_t:
                    best_t = prism_hit[0]
                    event_kind = "prism"
                    event_payload = (prism_hit[1], prism_hit[2])
            else:
                n = spec.center.unit_normal()
                t = ray_plane_intersection(beam.origin, beam.direction, np.zeros(3, dtype=np.float64), n)
                if t is not None and t < best_t:
                    hit = beam.origin + t * beam.direction
                    if float(np.linalg.norm(hit)) <= CENTER_ELEMENT_APERTURE_MM:
                        best_t = t
                        event_kind = "center"
                        event_payload = spec.center

        # 3. Cube exit face.
        exit_hit = find_exit_port(beam.origin, beam.direction, spec.cube_half_width_mm)
        if exit_hit is not None and exit_hit[1] < best_t:
            best_t = exit_hit[1]
            event_kind = "exit"
            event_payload = exit_hit[0]

        if event_kind is None:
            continue

        arrived = beam.propagate(best_t)
        if internal_segments is not None:
            internal_segments.append(
                {
                    "start": [round(float(c), 3) for c in beam.origin],
                    "end": [round(float(c), 3) for c in arrived.origin],
                    "power_mw": round(beam.power_mw(), 4),
                    "wavelength_nm": beam.wavelength_nm,
                }
            )
        if event_kind == "exit":
            port_out: PortName = event_payload
            u_face, v_face = world_to_port_uv(port_out, arrived.origin)
            if float(np.hypot(u_face, v_face)) <= PORT_APERTURE_RADIUS_MM:
                exited.append((port_out, arrived))
            continue

        if event_kind == "port_slot":
            slot_port, slot_elem = event_payload
            queue.extend(_apply_port_element(arrived, slot_port, slot_elem))
        elif event_kind == "prism":
            entry_face, entry_normal = event_payload
            queue.extend(_trace_through_prism(arrived, spec.center, entry_face, entry_normal))
        elif event_kind == "center":
            queue.extend(_apply_central_element(arrived, event_payload))

    return exited


def _merge_or_append_peak(peaks: list[_RawPeak], candidate: _RawPeak, merge_tol_mm: float = 0.05) -> None:
    """Incoherently sum Stokes vectors of peaks landing at the same screen coordinate."""
    for existing in peaks:
        if abs(existing.u_mm - candidate.u_mm) <= merge_tol_mm and abs(existing.v_mm - candidate.v_mm) <= merge_tol_mm:
            w_old = existing.stokes[0]
            w_new = candidate.stokes[0]
            w_tot = w_old + w_new
            if w_tot > 0:
                existing.width_u_mm = (w_old * existing.width_u_mm + w_new * candidate.width_u_mm) / w_tot
                existing.width_v_mm = (w_old * existing.width_v_mm + w_new * candidate.width_v_mm) / w_tot
            existing.stokes = existing.stokes + candidate.stokes
            return
    peaks.append(candidate)


def _expand_exiting_beam_on_screen(
    port_out: PortName,
    beam_at_face: _BeamState,
    screen_distance_mm: float,
    analyzer_angle_deg: float | None,
    screen_half_width_mm: float = SCREEN_HALF_WIDTH_MM,
) -> tuple[list[_RawPeak], float]:
    """Propagate an exiting beam to the external screen and return ``(peaks_on_screen, missed_power_mw)``."""
    frame = PORT_FRAMES[port_out]
    cos_exit = float(np.dot(beam_at_face.direction, frame.normal))
    if cos_exit <= 1e-6:
        return [], beam_at_face.power_mw()

    path_len = screen_distance_mm / cos_exit
    at_screen = beam_at_face.propagate(path_len)
    u_c, v_c = world_to_port_uv(port_out, at_screen.origin)
    stokes = _stokes_in_port_frame(at_screen.electric_field, port_out)
    if analyzer_angle_deg is not None:
        stokes = _apply_external_analyzer(stokes, analyzer_angle_deg)

    if stokes[0] < MIN_POWER_THRESHOLD_MW:
        return [], 0.0

    # Gaussian 1/e^2 diameter = 2 * spot_radius_mm.
    gauss_diam = 2.0 * at_screen.spot_radius_mm()
    lam_mm = at_screen.wavelength_nm * 1e-6

    generated: list[_RawPeak] = []
    missed_power = 0.0

    def _add_if_on_screen(u: float, v: float, wu: float, wv: float, s_vec: np.ndarray) -> None:
        nonlocal missed_power
        if abs(u) <= screen_half_width_mm and abs(v) <= screen_half_width_mm:
            generated.append(_RawPeak(u_mm=u, v_mm=v, width_u_mm=wu, width_v_mm=wv, stokes=s_vec))
        else:
            missed_power += float(s_vec[0])

    if at_screen.diffraction is None:
        _add_if_on_screen(u_c, v_c, gauss_diam, gauss_diam, stokes)
        return generated, missed_power

    b_eff = abs(float(at_screen.diffraction.abcd[0, 1]))
    ap = at_screen.diffraction.aperture_mm

    if at_screen.diffraction.kind == "single_slit":
        # Project spread direction onto output port (u, v) plane.
        du = float(np.dot(at_screen.diffraction.spread_dir, frame.u_axis))
        dv = float(np.dot(at_screen.diffraction.spread_dir, frame.v_axis))
        d_norm = float(np.hypot(du, dv))
        du, dv = (du / d_norm, dv / d_norm) if d_norm > 1e-8 else (1.0, 0.0)

        fringe_scale = (lam_mm / ap) * b_eff
        central_width = max(gauss_diam, 2.0 * fringe_scale)
        # Central lobe accounts for ~90.3% of total slit energy; secondary maxima carry the rest.
        wu = max(gauss_diam, abs(du) * central_width + abs(dv) * gauss_diam)
        wv = max(gauss_diam, abs(dv) * central_width + abs(du) * gauss_diam)
        _add_if_on_screen(u_c, v_c, wu, wv, 0.87 * stokes)
        if fringe_scale > 0.15:
            for mult, rel_i in _SINGLE_SLIT_SECONDARY_MAXIMA:
                offset = mult * fringe_scale
                sec_w = max(gauss_diam * 0.5, fringe_scale)
                swu = max(gauss_diam * 0.5, abs(du) * sec_w + abs(dv) * gauss_diam)
                swv = max(gauss_diam * 0.5, abs(dv) * sec_w + abs(du) * gauss_diam)
                for sign in (-1.0, 1.0):
                    _add_if_on_screen(u_c + sign * offset * du, v_c + sign * offset * dv, swu, swv, rel_i * stokes)
        return generated, missed_power

    # Circular pinhole: central Airy disk + circular first bright ring (sampled at 4 cardinal points).
    airy_scale = (lam_mm / ap) * b_eff
    airy_diam = max(gauss_diam, 2.0 * 1.22 * airy_scale)
    _add_if_on_screen(u_c, v_c, airy_diam, airy_diam, 0.84 * stokes)
    if airy_scale > 0.15:
        r_ring = _AIRY_FIRST_RING_FACTOR * airy_scale
        ring_w = max(gauss_diam * 0.4, 0.6 * airy_scale)
        for cu, cv in ((1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)):
            _add_if_on_screen(
                u_c + r_ring * cu,
                v_c + r_ring * cv,
                ring_w,
                ring_w,
                _AIRY_FIRST_RING_INTENSITY * stokes,
            )
    return generated, missed_power


def _build_initial_beams(experiment: LaserExperiment, spec: OpticalBlackBoxSpec) -> list[_BeamState]:
    """Construct 1 (coherent) or 2 (unpolarized incoherent) initial 3D beams at the input port face."""
    if not (SUPPORTED_WAVELENGTH_RANGE_NM[0] <= experiment.wavelength_nm <= SUPPORTED_WAVELENGTH_RANGE_NM[1]):
        raise ValueError(
            f"wavelength_nm={experiment.wavelength_nm} is outside supported range {SUPPORTED_WAVELENGTH_RANGE_NM}."
        )
    if experiment.screen_distance_mm < 0.0 or experiment.screen_distance_mm > 1000.0:
        raise ValueError("screen_distance_mm must be between 0 and 1000 mm.")
    if abs(experiment.angle_u_deg) > 45.0 or abs(experiment.angle_v_deg) > 45.0:
        raise ValueError("Laser incidence angles must be within [-45, 45] degrees.")

    frame = PORT_FRAMES[experiment.port]
    if float(np.hypot(experiment.offset_u_mm, experiment.offset_v_mm)) > PORT_APERTURE_RADIUS_MM:
        return []

    origin = (
        spec.cube_half_width_mm * frame.normal
        + experiment.offset_u_mm * frame.u_axis
        + experiment.offset_v_mm * frame.v_axis
    )
    k_raw = (
        -frame.normal
        + np.tan(np.deg2rad(experiment.angle_u_deg)) * frame.u_axis
        + np.tan(np.deg2rad(experiment.angle_v_deg)) * frame.v_axis
    )
    direction = normalize_vector(k_raw)
    lam_mm = experiment.wavelength_nm * 1e-6
    z_r = np.pi * (INPUT_BEAM_WAIST_MM ** 2) / lam_mm
    q0 = complex(0.0, z_r)

    e1, e2 = build_transverse_basis(direction, frame.u_axis)
    p0 = experiment.input_power_mw

    if experiment.polarization_mode == "linear":
        pol_port = port_local_to_world_vector(experiment.port, experiment.polarization_angle_deg)
        pol_hat = normalize_vector(pol_port - float(np.dot(pol_port, direction)) * direction)
        e_vec = np.sqrt(p0) * pol_hat.astype(np.complex128)
        return [_BeamState(origin=origin, direction=direction, wavelength_nm=experiment.wavelength_nm, electric_field=e_vec, q_param=q0)]

    if experiment.polarization_mode == "circular_right":
        e_vec = np.sqrt(p0 / 2.0) * (e1 + 1j * e2)
        return [_BeamState(origin=origin, direction=direction, wavelength_nm=experiment.wavelength_nm, electric_field=e_vec, q_param=q0)]

    if experiment.polarization_mode == "circular_left":
        e_vec = np.sqrt(p0 / 2.0) * (e1 - 1j * e2)
        return [_BeamState(origin=origin, direction=direction, wavelength_nm=experiment.wavelength_nm, electric_field=e_vec, q_param=q0)]

    if experiment.polarization_mode == "unpolarized":
        return [
            _BeamState(
                origin=origin,
                direction=direction,
                wavelength_nm=experiment.wavelength_nm,
                electric_field=np.sqrt(p0 / 2.0) * e1.astype(np.complex128),
                q_param=q0,
            ),
            _BeamState(
                origin=origin,
                direction=direction,
                wavelength_nm=experiment.wavelength_nm,
                electric_field=np.sqrt(p0 / 2.0) * e2.astype(np.complex128),
                q_param=q0,
            ),
        ]

    raise ValueError(f"Unknown polarization_mode: {experiment.polarization_mode!r}")


def trace_experiment_with_rays(
    spec: OpticalBlackBoxSpec,
    experiment: LaserExperiment,
    rng: np.random.Generator | None = None,
) -> dict[str, Any]:
    """Run one 3D laser measurement and also return external and internal 3D ray segments for visualization."""
    observation = simulate_experiment(spec, experiment, rng=rng)
    initial_beams = _build_initial_beams(experiment, spec)
    external_segments: list[dict[str, Any]] = []
    internal_segments: list[dict[str, Any]] = []

    if initial_beams:
        # Incoming laser segment from 80 mm outside the input port face to the port face.
        b0 = initial_beams[0]
        laser_start = b0.origin - 80.0 * b0.direction
        external_segments.append(
            {
                "start": [round(float(c), 3) for c in laser_start],
                "end": [round(float(c), 3) for c in b0.origin],
                "power_mw": round(experiment.input_power_mw, 4),
                "wavelength_nm": experiment.wavelength_nm,
                "kind": "incoming",
            }
        )
        for beam in initial_beams:
            exited = _trace_single_beam(beam, spec, internal_segments=internal_segments)
            for port_out, at_face in exited:
                frame = PORT_FRAMES[port_out]
                cos_exit = float(np.dot(at_face.direction, frame.normal))
                if cos_exit <= 1e-6:
                    continue
                path_len = experiment.screen_distance_mm / cos_exit
                end_pt = at_face.origin + path_len * at_face.direction
                external_segments.append(
                    {
                        "start": [round(float(c), 3) for c in at_face.origin],
                        "end": [round(float(c), 3) for c in end_pt],
                        "power_mw": round(at_face.power_mw(), 4),
                        "wavelength_nm": experiment.wavelength_nm,
                        "kind": "outgoing",
                        "port": port_out,
                    }
                )

    return {
        "observation": observation,
        "external_segments": external_segments,
        "internal_segments": internal_segments,
    }


def build_noise_rng(spec: OpticalBlackBoxSpec, noise_seed: int = 0) -> np.random.Generator:
    """The detector-noise generator of one box: the same box and `noise_seed` give the same noise in any process."""
    key = f"{noise_seed}:{json.dumps(spec.to_dict(), sort_keys=True)}".encode()
    return np.random.default_rng(int.from_bytes(hashlib.sha256(key).digest()[:8], "little"))


def simulate_experiment(
    spec: OpticalBlackBoxSpec,
    experiment: LaserExperiment,
    rng: np.random.Generator | None = None,
) -> dict[str, Any]:
    """Run one 3D laser measurement and return physical screen peak arrays and polarization readouts."""
    initial_beams = _build_initial_beams(experiment, spec)
    if not initial_beams:
        return {
            "input": {
                "port": experiment.port,
                "wavelength_nm": experiment.wavelength_nm,
                "screen_distance_mm": experiment.screen_distance_mm,
                "blocked_at_input_aperture": True,
            },
            "ports": {},
        }

    port_peaks: dict[PortName, list[_RawPeak]] = {p: [] for p in PORT_NAMES}
    port_missed: dict[PortName, float] = dict.fromkeys(PORT_NAMES, 0.0)

    for beam in initial_beams:
        for port_out, beam_at_face in _trace_single_beam(beam, spec):
            peaks, missed = _expand_exiting_beam_on_screen(
                port_out,
                beam_at_face,
                experiment.screen_distance_mm,
                experiment.analyzer_angle_deg,
            )
            port_missed[port_out] += missed
            for peak in peaks:
                _merge_or_append_peak(port_peaks[port_out], peak)

    noise = spec.noise_level
    active_ports: dict[str, Any] = {}
    for port in PORT_NAMES:
        raw_list = port_peaks[port]
        missed = port_missed[port]
        if not raw_list and missed < MIN_POWER_THRESHOLD_MW:
            continue

        # Sort peaks by descending intensity for deterministic, readable output.
        raw_list.sort(key=lambda pk: pk.stokes[0], reverse=True)
        serialized_peaks: list[dict[str, Any]] = []
        for pk in raw_list:
            s0, s1, s2, s3 = pk.stokes
            if s0 < MIN_POWER_THRESHOLD_MW:
                continue
            lin_mag = float(np.hypot(s1, s2))
            dolp = float(np.clip(lin_mag / s0, 0.0, 1.0))
            pol_angle: float | None = None
            if dolp > 0.05:
                pol_angle = float(0.5 * np.rad2deg(np.arctan2(s2, s1))) % 180.0

            u_val, v_val = pk.u_mm, pk.v_mm
            wu_val, wv_val = pk.width_u_mm, pk.width_v_mm
            i_val = float(s0)
            if noise > 0.0 and rng is not None:
                u_val += float(rng.normal(0.0, 0.15 * noise))
                v_val += float(rng.normal(0.0, 0.15 * noise))
                wu_val = max(0.05, wu_val * float(1.0 + rng.normal(0.0, 0.03 * noise)))
                wv_val = max(0.05, wv_val * float(1.0 + rng.normal(0.0, 0.03 * noise)))
                i_val = max(0.0, i_val * float(1.0 + rng.normal(0.0, 0.03 * noise)))
                if pol_angle is not None:
                    pol_angle = (pol_angle + float(rng.normal(0.0, 1.0 * noise))) % 180.0

            serialized_peaks.append(
                {
                    "u_mm": round(u_val, 3),
                    "v_mm": round(v_val, 3),
                    "intensity_mw": round(i_val, 4),
                    "spot_width_u_mm": round(wu_val, 3),
                    "spot_width_v_mm": round(wv_val, 3),
                    "polarization_angle_deg": round(pol_angle, 2) if pol_angle is not None else None,
                    "degree_of_linear_polarization": round(dolp, 3),
                }
            )

        port_entry: dict[str, Any] = {"peaks": serialized_peaks}
        if missed >= MIN_POWER_THRESHOLD_MW:
            port_entry["missed_screen_power_mw"] = round(missed, 4)
        active_ports[port] = port_entry

    return {
        "input": {
            "port": experiment.port,
            "offset_u_mm": experiment.offset_u_mm,
            "offset_v_mm": experiment.offset_v_mm,
            "angle_u_deg": experiment.angle_u_deg,
            "angle_v_deg": experiment.angle_v_deg,
            "wavelength_nm": experiment.wavelength_nm,
            "polarization_mode": experiment.polarization_mode,
            "polarization_angle_deg": experiment.polarization_angle_deg,
            "screen_distance_mm": experiment.screen_distance_mm,
            "analyzer_angle_deg": experiment.analyzer_angle_deg,
        },
        "ports": active_ports,
    }
