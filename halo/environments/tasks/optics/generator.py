"""Procedural generator for 3D optical black-box puzzles with difficulty tiers and solvability checks."""

from collections import deque
from typing import Any, Literal

import numpy as np

from halo.environments.tasks.optics.elements import (
    CentralElement,
    OpticalBlackBoxSpec,
    PortElement,
    PortElementType,
    PrismAxisName,
    coupling_normal,
)
from halo.environments.tasks.optics.geometry import (
    DEFAULT_WAVELENGTH_NM,
    PORT_APERTURE_RADIUS_MM,
    PORT_FRAMES,
    PORT_NAMES,
    PortName,
    find_exit_port,
    normalize_vector,
    ray_plane_intersection,
    world_to_port_uv,
)
from halo.environments.tasks.optics.simulator import LaserExperiment, simulate_experiment

Difficulty = Literal["easy", "medium", "hard"]
Split = Literal["train", "eval"]

# Box seeds of a split lie in [offset, offset + SPLIT_SEED_SPAN): train and eval never share a box seed.
SPLIT_SEED_SPAN: int = 1_000_000_000
SPLIT_SEED_OFFSETS: dict[Split, int] = {"train": 0, "eval": SPLIT_SEED_SPAN}
_BOX_SEED_STRIDE: int = 9973

# All 12 orthogonal port pairs (each corresponds to one 45-degree planar coupler orientation in 3D).
_ORTHOGONAL_COUPLING_PAIRS: tuple[tuple[PortName, PortName], ...] = (
    ("+x", "+y"),
    ("+x", "-y"),
    ("-x", "+y"),
    ("-x", "-y"),
    ("+x", "+z"),
    ("+x", "-z"),
    ("-x", "+z"),
    ("-x", "-z"),
    ("+y", "+z"),
    ("+y", "-z"),
    ("-y", "+z"),
    ("-y", "-z"),
)

_PRISM_AXES: tuple[PrismAxisName, ...] = ("x", "y", "z")
_NON_EMPTY_PORT_TYPES: tuple[PortElementType, ...] = (
    "lens",
    "polarizer",
    "waveplate",
    "single_slit",
    "diffraction_grating",
    "pinhole",
)
_EASY_PORT_TYPES: tuple[PortElementType, ...] = (
    "lens",
    "polarizer",
    "single_slit",
    "diffraction_grating",
    "pinhole",
)
_GRAZING_DOT_THRESHOLD: float = 0.15
_MAX_PRISM_INTERNAL_BOUNCES: int = 4


def _sample_central_element(rng: np.random.Generator, difficulty: Difficulty) -> CentralElement:
    if difficulty == "easy":
        kind = str(rng.choice(["empty", "mirror", "beamsplitter"], p=[0.25, 0.45, 0.30]))
    else:
        kind = str(
            rng.choice(
                ["empty", "mirror", "beamsplitter", "polarizing_beamsplitter", "prism"],
                p=[0.10, 0.25, 0.25, 0.25, 0.15],
            )
        )

    if kind == "empty":
        return CentralElement(kind="empty")

    if kind in ("mirror", "beamsplitter", "polarizing_beamsplitter"):
        pair = _ORTHOGONAL_COUPLING_PAIRS[int(rng.integers(0, len(_ORTHOGONAL_COUPLING_PAIRS)))]
        normal = coupling_normal(pair[0], pair[1])
        if difficulty == "hard":
            # Mild non-ideal tilt (~1-2 deg) so axial rays exit slightly off-center.
            n_arr = np.array(normal, dtype=np.float64) + rng.normal(0.0, 0.025, size=3)
            n_arr = n_arr / float(np.linalg.norm(n_arr))
            normal = (round(float(n_arr[0]), 5), round(float(n_arr[1]), 5), round(float(n_arr[2]), 5))
        reflectance = None
        if kind == "beamsplitter":
            reflectance = round(float(rng.choice([0.3, 0.4, 0.5, 0.6, 0.7])), 2)
        return CentralElement(kind=kind, normal=normal, reflectance=reflectance)  # type: ignore[arg-type]

    # Equilateral dispersive prism: pick an extrusion axis and an orientation that cleanly deflects axial rays.
    prism_axis = _PRISM_AXES[int(rng.integers(0, len(_PRISM_AXES)))]
    orientation_deg = float(rng.choice([0.0, 15.0, 30.0, 45.0, 60.0, 75.0, 90.0, 105.0]))
    return CentralElement(kind="prism", prism_axis=prism_axis, orientation_deg=orientation_deg)


def _sample_port_element(rng: np.random.Generator, kind: PortElementType, difficulty: Difficulty) -> PortElement:
    distance_mm = round(float(rng.uniform(16.0, 40.0)), 1)
    center_u_mm = 0.0
    center_v_mm = 0.0
    if difficulty in ("medium", "hard") and kind in ("lens", "single_slit", "pinhole"):
        # Mild off-axis decenter: forces transverse beam scanning to locate the optical center / aperture.
        max_shift = 2.0 if difficulty == "medium" else 3.0
        if kind in ("single_slit", "pinhole"):
            max_shift = min(max_shift, 2.2)
        center_u_mm = round(float(rng.uniform(-max_shift, max_shift)), 1)
        center_v_mm = round(float(rng.uniform(-max_shift, max_shift)), 1)

    if kind == "lens":
        sign = 1.0 if rng.random() < 0.55 else -1.0
        focal = round(sign * float(rng.uniform(45.0, 180.0)), 1)
        return PortElement(
            kind="lens",
            distance_mm=distance_mm,
            center_u_mm=center_u_mm,
            center_v_mm=center_v_mm,
            focal_length_mm=focal,
        )
    if kind == "polarizer":
        angle = round(float(rng.uniform(0.0, 180.0)), 1)
        return PortElement(kind="polarizer", distance_mm=distance_mm, angle_deg=angle)
    if kind == "waveplate":
        angle = round(float(rng.uniform(0.0, 180.0)), 1)
        retardance = float(rng.choice([90.0, 180.0]))
        return PortElement(kind="waveplate", distance_mm=distance_mm, angle_deg=angle, retardance_deg=retardance)
    if kind == "single_slit":
        angle = round(float(rng.uniform(0.0, 180.0)), 1)
        width = round(float(rng.uniform(0.08, 0.32)), 3)
        return PortElement(
            kind="single_slit",
            distance_mm=distance_mm,
            center_u_mm=center_u_mm,
            center_v_mm=center_v_mm,
            angle_deg=angle,
            slit_width_mm=width,
        )
    if kind == "diffraction_grating":
        angle = round(float(rng.uniform(0.0, 180.0)), 1)
        pitch = round(float(rng.uniform(0.008, 0.035)), 4)
        return PortElement(kind="diffraction_grating", distance_mm=distance_mm, angle_deg=angle, grating_pitch_mm=pitch)
    if kind == "pinhole":
        diameter = round(float(rng.uniform(0.12, 0.45)), 3)
        return PortElement(
            kind="pinhole",
            distance_mm=distance_mm,
            center_u_mm=center_u_mm,
            center_v_mm=center_v_mm,
            pinhole_diameter_mm=diameter,
        )
    return PortElement(kind="empty")


def is_solvable_box(spec: OpticalBlackBoxSpec) -> bool:
    """Verify every non-empty port is reachable by at least one exiting unpolarized probe beam."""
    for port in PORT_NAMES:
        elem = spec.port_element(port)
        if elem.kind == "empty":
            continue
        obs = simulate_experiment(
            spec,
            LaserExperiment(
                port=port,
                offset_u_mm=elem.center_u_mm,
                offset_v_mm=elem.center_v_mm,
                polarization_mode="unpolarized",
                screen_distance_mm=100.0,
            ),
        )
        if not obs["ports"]:
            return False
    return True


def generate_optical_box(
    seed: int,
    difficulty: Difficulty = "medium",
    max_attempts: int = 32,
) -> OpticalBlackBoxSpec:
    """Procedurally sample a solvable 3D optical black-box for the requested difficulty tier."""
    rng = np.random.default_rng(seed)

    if difficulty == "easy":
        num_active_range = (2, 3)
        port_pool = _EASY_PORT_TYPES
        noise_level = 0.0
    elif difficulty == "medium":
        num_active_range = (3, 5)
        port_pool = _NON_EMPTY_PORT_TYPES
        noise_level = 0.25
    elif difficulty == "hard":
        num_active_range = (4, 6)
        port_pool = _NON_EMPTY_PORT_TYPES
        noise_level = 0.5
    else:
        raise ValueError(f"Unknown difficulty: {difficulty!r}. Expected 'easy', 'medium', or 'hard'.")

    for _ in range(max_attempts):
        center = _sample_central_element(rng, difficulty)
        num_active = int(rng.integers(num_active_range[0], num_active_range[1] + 1))
        chosen_indices = rng.choice(len(PORT_NAMES), size=num_active, replace=False)
        chosen_ports = {PORT_NAMES[int(i)] for i in chosen_indices}

        ports: dict[PortName, PortElement] = {}
        for port in PORT_NAMES:
            if port in chosen_ports:
                kind = port_pool[int(rng.integers(0, len(port_pool)))]
                ports[port] = _sample_port_element(rng, kind, difficulty)
            else:
                ports[port] = PortElement(kind="empty")

        spec = OpticalBlackBoxSpec(center=center, ports=ports, noise_level=noise_level, difficulty=difficulty)
        if is_solvable_box(spec):
            return spec

    raise RuntimeError(f"Failed to generate a solvable 3D optical black-box after {max_attempts} attempts (seed={seed}).")


def _refract_prism_ray(
    direction: np.ndarray,
    outward_normal: np.ndarray,
    n_from: float,
    n_to: float,
) -> tuple[np.ndarray, bool]:
    """3D vector Snell's law returning ``(new_direction, is_tir)``."""
    n = outward_normal if float(np.dot(direction, outward_normal)) < 0.0 else -outward_normal
    cos_i = -float(np.dot(direction, n))
    eta = n_from / n_to
    sin2_t = eta * eta * max(0.0, 1.0 - cos_i * cos_i)
    if sin2_t > 1.0 - 1e-12:
        k_ref = normalize_vector(direction - 2.0 * float(np.dot(direction, n)) * n)
        return k_ref, True
    cos_t = float(np.sqrt(max(0.0, 1.0 - sin2_t)))
    k_t = normalize_vector(eta * direction + (eta * cos_i - cos_t) * n)
    return k_t, False


def _resolve_prism_planar_exit(port: PortName, spec: OpticalBlackBoxSpec) -> PortName | None:
    """Return the exit port hit by an axial probe from planar ``port`` through the central prism, or ``None``."""
    prism = spec.center
    axis = prism.prism_axis or "z"
    if port[1] == axis:
        return None

    if axis == "z":
        u_ax = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        v_ax = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    elif axis == "y":
        u_ax = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        v_ax = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    else:
        u_ax = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        v_ax = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    inradius = prism.side_length_mm / (2.0 * np.sqrt(3.0))
    base_deg = prism.orientation_deg or 0.0
    planes: list[tuple[np.ndarray, np.ndarray]] = []
    for k in range(3):
        theta = np.deg2rad(base_deg + k * 120.0)
        normal = np.cos(theta) * u_ax + np.sin(theta) * v_ax
        planes.append((inradius * normal, normal))

    origin = spec.cube_half_width_mm * PORT_FRAMES[port].normal
    direction = -PORT_FRAMES[port].normal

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
        elif t < t_exit:
            t_exit = t

    if enter_face < 0 or t_enter <= 1e-6 or t_enter >= t_exit - 1e-6:
        return None

    n_glass = prism.refractive_index(DEFAULT_WAVELENGTH_NM)
    k_cur, entry_tir = _refract_prism_ray(direction, planes[enter_face][1], 1.0, n_glass)
    if entry_tir:
        return None

    pos = origin + t_enter * direction
    last_face = enter_face

    for _ in range(_MAX_PRISM_INTERNAL_BOUNCES):
        best_t = float("inf")
        hit_face = -1
        hit_normal: np.ndarray | None = None
        for idx, (pt, normal) in enumerate(planes):
            if idx == last_face or float(np.dot(k_cur, normal)) <= 1e-9:
                continue
            t = ray_plane_intersection(pos, k_cur, pt, normal)
            if t is not None and t < best_t:
                best_t = t
                hit_face = idx
                hit_normal = normal
        if hit_face < 0 or hit_normal is None:
            return None

        pos = pos + best_t * k_cur
        k_out, is_tir = _refract_prism_ray(k_cur, hit_normal, n_glass, 1.0)
        if not is_tir:
            exit_hit = find_exit_port(pos + 1e-4 * k_out, k_out, spec.cube_half_width_mm)
            if exit_hit is None:
                return None
            port_out, _, hit_pos = exit_hit
            u_face, v_face = world_to_port_uv(port_out, hit_pos)
            return port_out if float(np.hypot(u_face, v_face)) <= PORT_APERTURE_RADIUS_MM else None

        k_cur = k_out
        last_face = hit_face

    return None


def _resolve_coupled_port_groups(spec: OpticalBlackBoxSpec) -> tuple[list[tuple[PortName, ...]], set[PortName]]:
    """Partition the 6 ports into coupled connected components and return splitter-plane ports."""
    if spec.center.kind == "empty":
        return [("+x", "-x"), ("+y", "-y"), ("+z", "-z")], set()

    adj: dict[PortName, set[PortName]] = {p: set() for p in PORT_NAMES}
    splitter_ports: set[PortName] = set()

    def _connect(a: PortName, b: PortName) -> None:
        adj[a].add(b)
        adj[b].add(a)

    if spec.center.kind == "prism":
        axis = spec.center.prism_axis or "z"
        pos_axis: PortName = f"+{axis}"  # type: ignore[assignment]
        neg_axis: PortName = f"-{axis}"  # type: ignore[assignment]
        _connect(pos_axis, neg_axis)
        for port in PORT_NAMES:
            if port[1] == axis:
                continue
            exit_port = _resolve_prism_planar_exit(port, spec)
            if exit_port is not None:
                _connect(port, exit_port)
    elif spec.center.kind in ("mirror", "beamsplitter", "polarizing_beamsplitter"):
        n = spec.center.unit_normal()
        r_frac = spec.center.reflectance if spec.center.reflectance is not None else 0.5
        refl_active = spec.center.kind in ("mirror", "polarizing_beamsplitter") or (
            spec.center.kind == "beamsplitter" and r_frac > 1e-6
        )
        trans_active = spec.center.kind == "polarizing_beamsplitter" or (
            spec.center.kind == "beamsplitter" and r_frac < 1.0 - 1e-6
        )

        for port in PORT_NAMES:
            k_in = -PORT_FRAMES[port].normal
            opp = PORT_FRAMES[port].opposite
            if abs(float(np.dot(k_in, n))) <= _GRAZING_DOT_THRESHOLD:
                _connect(port, opp)
                continue

            k_ref = k_in - 2.0 * float(np.dot(k_in, n)) * n
            q_ref = max(PORT_NAMES, key=lambda q: float(np.dot(k_ref, PORT_FRAMES[q].normal)))
            if refl_active:
                _connect(port, q_ref)
            if trans_active:
                _connect(port, opp)
            if refl_active and trans_active and q_ref != opp and q_ref != port:
                splitter_ports.update((port, opp, q_ref))
    else:
        raise ValueError(f"Unsupported central element kind: {spec.center.kind!r}")

    port_order = {p: idx for idx, p in enumerate(PORT_NAMES)}
    visited: set[PortName] = set()
    groups: list[tuple[PortName, ...]] = []
    for start in PORT_NAMES:
        if start in visited:
            continue
        component: list[PortName] = []
        queue: deque[PortName] = deque([start])
        visited.add(start)
        while queue:
            cur = queue.popleft()
            component.append(cur)
            for nxt in adj[cur]:
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append(nxt)
        groups.append(tuple(sorted(component, key=port_order.__getitem__)))

    return groups, splitter_ports


def estimate_min_experiments(spec: OpticalBlackBoxSpec) -> int:
    """Analytical lower-bound estimate of the minimum ``fire_laser`` shots needed to identify ``spec``."""
    groups, splitter_ports = _resolve_coupled_port_groups(spec)
    base_shots = sum(1 if len(group) <= 2 else (len(group) + 1) // 2 for group in groups)
    center_extra = 1 if spec.center.kind in ("polarizing_beamsplitter", "prism") else 0

    port_extra = 0
    for port in PORT_NAMES:
        elem = spec.port_element(port)
        decentered = abs(elem.center_u_mm) > 1e-6 or abs(elem.center_v_mm) > 1e-6
        if elem.kind == "lens":
            port_extra += 1 + (1 if decentered else 0)
        elif elem.kind == "waveplate":
            is_hwp = elem.retardance_deg is not None and abs(elem.retardance_deg - 180.0) < 1e-3
            port_extra += 1 if is_hwp else 2
        elif elem.kind == "diffraction_grating":
            port_extra += 1
        elif elem.kind == "single_slit":
            port_extra += 1 + (1 if decentered else 0)
        elif elem.kind == "pinhole":
            port_extra += 1 + (2 if decentered else 0)

    compounding_extra = 0
    if spec.center.kind in ("beamsplitter", "polarizing_beamsplitter"):
        for port in splitter_ports:
            if spec.port_element(port).kind in ("polarizer", "waveplate"):
                compounding_extra += 1

    for group in groups:
        if len(group) == 2:
            p1, p2 = group
            if spec.port_element(p1).kind in ("polarizer", "waveplate") and spec.port_element(p2).kind in (
                "polarizer",
                "waveplate",
            ):
                compounding_extra += 1

    return base_shots + center_extra + port_extra + compounding_extra


def build_task_prompt(spec: OpticalBlackBoxSpec, max_experiments: int) -> str:
    """Format the user-facing experimental task prompt for one 3D optical black-box puzzle."""
    noise_note = (
        "Detector measurements are noiseless."
        if spec.noise_level == 0.0
        else f"Detector measurements include realistic benchtop noise (noise_level={spec.noise_level})."
    )
    return (
        "Determine the internal contents of a sealed 3D cubic optical black-box without opening it.\n\n"
        f"- Cube dimensions: 100 mm x 100 mm x 100 mm (faces at +/-{spec.cube_half_width_mm:.0f} mm along x, y, z).\n"
        "- Six circular optical ports (radius 12 mm) centered on faces: +x, -x, +y, -y, +z, -z.\n"
        "- Seven element slots: `center` at (0, 0, 0) and one slot behind each port (+x, -x, +y, -y, +z, -z) "
        "at distance `distance_mm` in [15, 40] mm from the center. Elements may be mildly decentered "
        "(`center_u_mm`, `center_v_mm` within +/-3 mm) or slightly tilted, so transverse beam scanning may be needed.\n"
        f"- Measurement budget: at most {max_experiments} `fire_laser` experiments. {noise_note}\n"
        "- Laser wavelengths available: 400-700 nm (e.g., 450 nm blue, 532 nm green, 650 nm red), "
        "input power 10.0 mW, initial beam waist 1.0 mm, screen size 120 mm x 120 mm.\n\n"
        "Use `fire_laser` to probe the box, deduce the element type and quantitative parameters in every slot, "
        "and call `submit_hypothesis` once ready."
    )


def generate_dataset_rows(
    num_examples: int,
    seed: int = 0,
    difficulties: tuple[Difficulty, ...] = ("easy", "medium", "hard"),
    max_experiments_by_difficulty: dict[Difficulty, int] | None = None,
    split: Split = "train",
) -> list[dict[str, Any]]:
    """Build Halo dataset rows (``prompt``, ``answer``, ``box_spec``, ``difficulty``, ``seed``, ``split``) of `split`.

    Raises ValueError when a box seed would leave the split's seed range, where it could collide with the other split.
    """
    last = seed + (num_examples - 1) * _BOX_SEED_STRIDE
    if seed < 0 or last >= SPLIT_SEED_SPAN:
        raise ValueError(f"box seeds {seed}..{last} leave [0, {SPLIT_SEED_SPAN}); lower seed or num_examples")
    budgets = max_experiments_by_difficulty or {"easy": 12, "medium": 16, "hard": 20}
    rows: list[dict[str, Any]] = []
    for idx in range(num_examples):
        diff = difficulties[idx % len(difficulties)]
        box_seed = SPLIT_SEED_OFFSETS[split] + seed + idx * _BOX_SEED_STRIDE
        spec = generate_optical_box(seed=box_seed, difficulty=diff)
        spec_dict = spec.to_dict()
        rows.append(
            {
                "prompt": build_task_prompt(spec, max_experiments=budgets[diff]),
                "answer": spec_dict,
                "box_spec": spec_dict,
                "difficulty": diff,
                "max_experiments": budgets[diff],
                "seed": box_seed,
                "split": split,
            }
        )
    return rows
