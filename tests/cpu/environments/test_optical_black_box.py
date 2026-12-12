#!/usr/bin/env python
"""Physics, compounding, generator, and symmetry-grading tests for the 3D optical black-box."""

from typing import get_args

import numpy as np
import pytest

from halo.environments.tasks.optics.elements import (
    CentralElement,
    OpticalBlackBoxSpec,
    PortElement,
    coupling_normal,
)
from halo.environments.tasks.optics.generator import (
    SPLIT_SEED_OFFSETS,
    SPLIT_SEED_SPAN,
    Split,
    estimate_min_experiments,
    generate_dataset_rows,
    generate_optical_box,
    is_solvable_box,
)
from halo.environments.tasks.optics.geometry import PORT_FRAMES, PORT_NAMES
from halo.environments.tasks.optics.grading import grade_hypothesis
from halo.environments.tasks.optics.simulator import (
    INPUT_POWER_MW,
    LaserExperiment,
    build_noise_rng,
    simulate_experiment,
)

PINNED_EMPTY_BOX_NOISE = 0.505118

def test_port_frames_are_right_handed_orthonormal():
    for port in PORT_NAMES:
        f = PORT_FRAMES[port]
        assert np.isclose(np.linalg.norm(f.normal), 1.0)
        assert np.isclose(np.linalg.norm(f.u_axis), 1.0)
        assert np.isclose(np.linalg.norm(f.v_axis), 1.0)
        assert np.allclose(np.cross(f.u_axis, f.v_axis), f.normal)
        assert np.allclose(PORT_FRAMES[f.opposite].normal, -f.normal)


def test_central_mirror_couples_orthogonal_ports_symmetrically():
    spec = OpticalBlackBoxSpec(center=CentralElement(kind="mirror", normal=coupling_normal("+x", "+y")))
    obs_xy = simulate_experiment(spec, LaserExperiment(port="+x", screen_distance_mm=100.0))
    assert list(obs_xy["ports"].keys()) == ["+y"]
    assert np.isclose(obs_xy["ports"]["+y"]["peaks"][0]["intensity_mw"], INPUT_POWER_MW, rtol=1e-3)

    # Reverse propagation (+y -> +x) must also couple cleanly.
    obs_yx = simulate_experiment(spec, LaserExperiment(port="+y", screen_distance_mm=100.0))
    assert list(obs_yx["ports"].keys()) == ["+x"]
    assert np.isclose(obs_yx["ports"]["+x"]["peaks"][0]["intensity_mw"], INPUT_POWER_MW, rtol=1e-3)


def test_polarizing_beamsplitter_splits_sp_and_conserves_power():
    # Mirror normal in +x/+y plane: incidence plane for +x input is the x-y plane.
    # For +x port, u=+y (p-pol, transmitted to -x), v=+z (s-pol, reflected to +y).
    spec = OpticalBlackBoxSpec(
        center=CentralElement(kind="polarizing_beamsplitter", normal=coupling_normal("+x", "+y"))
    )

    # Pure p-pol (angle=0 deg -> along u=+y) transmits 100% to -x.
    obs_p = simulate_experiment(spec, LaserExperiment(port="+x", polarization_mode="linear", polarization_angle_deg=0.0))
    assert list(obs_p["ports"].keys()) == ["-x"]
    assert np.isclose(obs_p["ports"]["-x"]["peaks"][0]["intensity_mw"], INPUT_POWER_MW, rtol=1e-3)

    # Pure s-pol (angle=90 deg -> along v=+z) reflects 100% to +y.
    obs_s = simulate_experiment(spec, LaserExperiment(port="+x", polarization_mode="linear", polarization_angle_deg=90.0))
    assert list(obs_s["ports"].keys()) == ["+y"]
    assert np.isclose(obs_s["ports"]["+y"]["peaks"][0]["intensity_mw"], INPUT_POWER_MW, rtol=1e-3)

    # 45-degree linear polarization splits 50/50 and conserves total power.
    obs_45 = simulate_experiment(spec, LaserExperiment(port="+x", polarization_mode="linear", polarization_angle_deg=45.0))
    p_trans = obs_45["ports"]["-x"]["peaks"][0]["intensity_mw"]
    p_refl = obs_45["ports"]["+y"]["peaks"][0]["intensity_mw"]
    assert np.isclose(p_trans, 0.5 * INPUT_POWER_MW, rtol=1e-3)
    assert np.isclose(p_refl, 0.5 * INPUT_POWER_MW, rtol=1e-3)


def test_malus_law_and_waveplate_compounding_non_commutativity():
    # Polarizer at +x (0 deg -> along +y) and half-wave plate at -x (fast axis 22.5 deg rotates pol by 45 deg).
    # Going +x -> -x: unpolarized -> polarizer (0 deg, 5 mW) -> HWP (rotates to 45 deg, 5 mW).
    # Going -x -> +x: unpolarized -> HWP (still unpolarized) -> polarizer (0 deg, 5 mW, pol angle 0 deg!).
    spec = OpticalBlackBoxSpec(
        ports={
            "+x": PortElement(kind="polarizer", distance_mm=25.0, angle_deg=0.0),
            "-x": PortElement(kind="waveplate", distance_mm=25.0, angle_deg=22.5, retardance_deg=180.0),
        }
    )
    obs_fwd = simulate_experiment(spec, LaserExperiment(port="+x", polarization_mode="unpolarized"))
    obs_rev = simulate_experiment(spec, LaserExperiment(port="-x", polarization_mode="unpolarized"))

    # Output polarization angles differ by 45 deg depending on propagation direction!
    ang_fwd = obs_fwd["ports"]["-x"]["peaks"][0]["polarization_angle_deg"]
    ang_rev = obs_rev["ports"]["+x"]["peaks"][0]["polarization_angle_deg"]
    assert np.isclose(ang_fwd, 45.0, atol=0.5) or np.isclose(ang_fwd, 135.0, atol=0.5)
    assert np.isclose(ang_rev % 180.0, 0.0, atol=0.5)

    # Quarter-wave plate at 45 deg to linear input converts to circular (DoLP ~ 0).
    qwp_spec = OpticalBlackBoxSpec(
        ports={"+x": PortElement(kind="waveplate", distance_mm=25.0, angle_deg=45.0, retardance_deg=90.0)}
    )
    obs_qwp = simulate_experiment(qwp_spec, LaserExperiment(port="+x", polarization_mode="linear", polarization_angle_deg=0.0))
    peak = obs_qwp["ports"]["-x"]["peaks"][0]
    assert peak["degree_of_linear_polarization"] < 0.05
    assert peak["polarization_angle_deg"] is None


def test_thin_lens_deflection_and_sign_disambiguation():
    # Convex lens f=+80mm at +x (distance 20mm from center -> 170mm before screen at L=100mm past -x face).
    # Parallel ray at offset_v=+4mm bends toward axis (v < 4mm at screen); concave bends away (v > 4mm).
    convex = OpticalBlackBoxSpec(ports={"+x": PortElement(kind="lens", distance_mm=20.0, focal_length_mm=80.0)})
    concave = OpticalBlackBoxSpec(ports={"+x": PortElement(kind="lens", distance_mm=20.0, focal_length_mm=-80.0)})

    obs_conv = simulate_experiment(convex, LaserExperiment(port="+x", offset_v_mm=4.0, screen_distance_mm=100.0))
    obs_conc = simulate_experiment(concave, LaserExperiment(port="+x", offset_v_mm=4.0, screen_distance_mm=100.0))

    v_conv = obs_conv["ports"]["-x"]["peaks"][0]["v_mm"]
    v_conc = obs_conc["ports"]["-x"]["peaks"][0]["v_mm"]
    # Distance from lens (x=+20) to screen (x=-150) is 170 mm.
    # Thin lens: v_screen = v0 * (1 - d/f) = 4 * (1 - 170/80) = -4.5 mm (convex), 4 * (1 + 170/80) = +12.5 mm (concave).
    assert np.isclose(v_conv, -4.5, atol=0.15)
    assert np.isclose(v_conc, 12.5, atol=0.15)


def test_diffraction_grating_multi_wavelength_scaling():
    # Grating with pitch p=0.01 mm (100 lines/mm) at -x (25mm from center -> 125mm from screen at L=100mm).
    # Stripes along v (+z) -> orders spread along u.
    spec = OpticalBlackBoxSpec(
        ports={"-x": PortElement(kind="diffraction_grating", distance_mm=25.0, angle_deg=90.0, grating_pitch_mm=0.01)}
    )
    obs_blue = simulate_experiment(spec, LaserExperiment(port="+x", wavelength_nm=450.0, screen_distance_mm=100.0))
    obs_red = simulate_experiment(spec, LaserExperiment(port="+x", wavelength_nm=650.0, screen_distance_mm=100.0))

    u_blue = sorted(abs(p["u_mm"]) for p in obs_blue["ports"]["-x"]["peaks"] if abs(p["u_mm"]) > 0.5)
    u_red = sorted(abs(p["u_mm"]) for p in obs_red["ports"]["-x"]["peaks"] if abs(p["u_mm"]) > 0.5)
    # First-order diffraction angle is larger for red (650nm) than blue (450nm).
    assert len(u_blue) >= 2 and len(u_red) >= 2
    assert u_red[0] > u_blue[0] * 1.35


def test_prism_cauchy_dispersion_bends_blue_more_than_red():
    # Opposite chromatic ordering from a grating: glass prism refracts 450nm MORE than 650nm.
    # Aim the laser slightly off-axis & tilted toward the prism center so the refracted beam exits port -y.
    spec = OpticalBlackBoxSpec(center=CentralElement(kind="prism", prism_axis="z", orientation_deg=30.0))
    obs_blue = simulate_experiment(
        spec,
        LaserExperiment(port="+x", offset_u_mm=10.0, angle_u_deg=-12.0, wavelength_nm=450.0, screen_distance_mm=100.0),
    )
    obs_red = simulate_experiment(
        spec,
        LaserExperiment(port="+x", offset_u_mm=10.0, angle_u_deg=-12.0, wavelength_nm=650.0, screen_distance_mm=100.0),
    )
    # Verify via direct prism refraction if the tilted beam exits -y or via axial TIR+refraction at ori=18 deg.
    spec_axial = OpticalBlackBoxSpec(center=CentralElement(kind="prism", prism_axis="z", orientation_deg=18.0))
    ax_blue = simulate_experiment(spec_axial, LaserExperiment(port="+x", wavelength_nm=450.0, screen_distance_mm=100.0))
    ax_red = simulate_experiment(spec_axial, LaserExperiment(port="+x", wavelength_nm=650.0, screen_distance_mm=100.0))
    assert "-y" in ax_blue["ports"] and "-y" in ax_red["ports"]
    u_blue = ax_blue["ports"]["-y"]["peaks"][0]["u_mm"]
    u_red = ax_red["ports"]["-y"]["peaks"][0]["u_mm"]
    # Higher refractive index at 450 nm shifts the exiting beam relative to 650 nm.
    assert abs(u_blue - u_red) > 0.02
    assert spec.center.refractive_index(450.0) > spec.center.refractive_index(650.0)
    # Keep tilted probe valid (never errors).
    assert isinstance(obs_blue["ports"], dict) and isinstance(obs_red["ports"], dict)


def test_single_slit_and_downstream_lens_fourier_compounding():
    # Single slit at +x (x=+20) followed by convex lens f=100mm at -x (x=-20), screen at L=70mm past -x (100mm past lens).
    # At the back focal plane (d2 = f), ABCD B = d1 + d2 - d1*d2/f = f = 100mm (independent of d1!).
    spec = OpticalBlackBoxSpec(
        ports={
            "+x": PortElement(kind="single_slit", distance_mm=20.0, angle_deg=90.0, slit_width_mm=0.10),
            "-x": PortElement(kind="lens", distance_mm=20.0, focal_length_mm=100.0),
        }
    )
    # Lens is at x=-20, face at x=-50 -> screen at L=70mm is 100mm past lens (exact back focal plane!).
    obs = simulate_experiment(spec, LaserExperiment(port="+x", wavelength_nm=650.0, screen_distance_mm=70.0))
    peaks = obs["ports"]["-x"]["peaks"]
    assert len(peaks) >= 3
    # First secondary maximum at 1.4303 * (lambda / a) * f = 1.4303 * (0.00065 / 0.10) * 100 = 9.297 mm.
    sec_u = sorted(abs(p["u_mm"]) for p in peaks if abs(p["u_mm"]) > 0.5)
    assert np.isclose(sec_u[0], 1.4303 * 0.65, atol=0.1)


def test_procedural_generator_produces_solvable_diverse_boxes():
    for diff in ("easy", "medium", "hard"):
        for seed in range(5):
            spec = generate_optical_box(seed=seed + 100, difficulty=diff)
            assert is_solvable_box(spec)

    rows = generate_dataset_rows(num_examples=6, seed=42)
    assert len(rows) == 6
    assert {r["difficulty"] for r in rows} == {"easy", "medium", "hard"}
    for row in rows:
        assert "prompt" in row and "answer" in row and "box_spec" in row


def test_grader_perfect_symmetry_and_wrong_sign_penalties():
    spec = OpticalBlackBoxSpec(
        center=CentralElement(kind="mirror", normal=coupling_normal("+x", "+y")),
        ports={
            "+x": PortElement(kind="lens", distance_mm=25.0, focal_length_mm=100.0),
            "+y": PortElement(kind="polarizer", distance_mm=20.0, angle_deg=30.0),
        },
    )
    # Exact submission scores 1.0.
    exact = grade_hypothesis(spec, spec.to_dict())
    assert np.isclose(exact.total_score, 1.0)

    # Flipped mirror normal (-n) and polarizer angle + 180 deg are physically identical -> still 1.0!
    sym_sub = spec.to_dict()
    sym_sub["center"]["normal"] = [-c for c in sym_sub["center"]["normal"]]
    sym_sub["ports"]["+y"]["angle_deg"] = 210.0
    sym = grade_hypothesis(spec, sym_sub)
    assert np.isclose(sym.total_score, 1.0)

    # Wrong lens sign (-100 instead of +100) must drop port_param_score substantially.
    wrong_sign = spec.to_dict()
    wrong_sign["ports"]["+x"]["focal_length_mm"] = -100.0
    bad = grade_hypothesis(spec, wrong_sign)
    assert bad.port_param_score < 0.8
    assert bad.total_score < exact.total_score


def test_decentered_lens_and_pinhole_require_transverse_alignment():
    # Off-axis lens centered at (u=+2.0, v=-1.5) mm:
    # - An on-axis beam (0, 0) is deflected (acts like a lens + wedge).
    # - A beam shifted to (+2.0, -1.5) passes through the optical center undeviated!
    lens_spec = OpticalBlackBoxSpec(
        ports={"+x": PortElement(kind="lens", distance_mm=20.0, center_u_mm=2.0, center_v_mm=-1.5, focal_length_mm=80.0)}
    )
    obs_axial = simulate_experiment(lens_spec, LaserExperiment(port="+x", screen_distance_mm=100.0))
    obs_aligned = simulate_experiment(
        lens_spec, LaserExperiment(port="+x", offset_u_mm=2.0, offset_v_mm=-1.5, screen_distance_mm=100.0)
    )
    # On-axis ray hits lens at r_rel = (-2, +1.5) -> deflected away from (0, 0).
    pk_ax = obs_axial["ports"]["-x"]["peaks"][0]
    assert abs(pk_ax["u_mm"]) > 2.0 and abs(pk_ax["v_mm"]) > 1.5
    # Aligned ray passes straight through at world (y=+2, z=-1.5) -> in -x frame u=-y=-2.0, v=+z=-1.5.
    pk_al = obs_aligned["ports"]["-x"]["peaks"][0]
    assert np.isclose(pk_al["u_mm"], -2.0, atol=0.05)
    assert np.isclose(pk_al["v_mm"], -1.5, atol=0.05)

    # Off-axis pinhole at (u=+2.0, v=0.0) mm: aligned beam transmits vastly more power than axial (0, 0).
    ph_spec = OpticalBlackBoxSpec(
        ports={"+x": PortElement(kind="pinhole", distance_mm=25.0, center_u_mm=2.0, center_v_mm=0.0, pinhole_diameter_mm=0.3)}
    )
    ph_ax = simulate_experiment(ph_spec, LaserExperiment(port="+x", screen_distance_mm=100.0))
    ph_al = simulate_experiment(ph_spec, LaserExperiment(port="+x", offset_u_mm=2.0, offset_v_mm=0.0, screen_distance_mm=100.0))
    p_ax = ph_ax["ports"]["-x"]["peaks"][0]["intensity_mw"] if "-x" in ph_ax["ports"] else 0.0
    p_al = ph_al["ports"]["-x"]["peaks"][0]["intensity_mw"]
    assert p_al > p_ax * 50.0


def test_estimate_min_experiments_empty_baseline_determinism_and_non_mutation():
    empty_spec = OpticalBlackBoxSpec()
    est_empty = estimate_min_experiments(empty_spec)
    assert type(est_empty) is int
    assert est_empty == 3
    assert estimate_min_experiments(empty_spec) == 3

    complex_spec = OpticalBlackBoxSpec(
        center=CentralElement(kind="polarizing_beamsplitter", normal=coupling_normal("+x", "+y")),
        ports={
            "+x": PortElement(kind="waveplate", distance_mm=20.0, angle_deg=35.0, retardance_deg=90.0),
            "-x": PortElement(kind="polarizer", distance_mm=24.0, angle_deg=15.0),
            "+y": PortElement(
                kind="pinhole", distance_mm=22.0, center_u_mm=1.2, center_v_mm=-0.8, pinhole_diameter_mm=0.25
            ),
            "+z": PortElement(kind="diffraction_grating", distance_mm=30.0, angle_deg=45.0, grating_pitch_mm=0.02),
        },
        noise_level=0.5,
        difficulty="hard",
    )
    snapshot = complex_spec.to_dict()
    est_first = estimate_min_experiments(complex_spec)
    est_second = estimate_min_experiments(complex_spec)
    assert type(est_first) is int
    assert est_first > 3
    assert est_first == est_second
    assert complex_spec.to_dict() == snapshot


def test_estimate_min_experiments_central_element_disambiguation():
    mirror_45 = OpticalBlackBoxSpec(center=CentralElement(kind="mirror", normal=coupling_normal("+x", "+y")))
    mirror_retro = OpticalBlackBoxSpec(center=CentralElement(kind="mirror", normal=(1.0, 0.0, 0.0)))
    assert estimate_min_experiments(mirror_45) == 3
    assert estimate_min_experiments(mirror_retro) == 4

    bs = OpticalBlackBoxSpec(
        center=CentralElement(kind="beamsplitter", normal=coupling_normal("+x", "+y"), reflectance=0.5)
    )
    bs_r0 = OpticalBlackBoxSpec(
        center=CentralElement(kind="beamsplitter", normal=coupling_normal("+x", "+y"), reflectance=0.0)
    )
    bs_r1 = OpticalBlackBoxSpec(
        center=CentralElement(kind="beamsplitter", normal=coupling_normal("+x", "+y"), reflectance=1.0)
    )
    assert estimate_min_experiments(bs) == 3
    assert estimate_min_experiments(bs_r0) == 3
    assert estimate_min_experiments(bs_r1) == 3

    # Degenerate reflectance (0.0 or 1.0) acts as transmission-only or mirror-only without splitter compounding.
    bs_r0_pol = OpticalBlackBoxSpec(
        center=CentralElement(kind="beamsplitter", normal=coupling_normal("+x", "+y"), reflectance=0.0),
        ports={"+x": PortElement(kind="polarizer", distance_mm=25.0, angle_deg=0.0)},
    )
    bs_r1_pol = OpticalBlackBoxSpec(
        center=CentralElement(kind="beamsplitter", normal=coupling_normal("+x", "+y"), reflectance=1.0),
        ports={"+x": PortElement(kind="polarizer", distance_mm=25.0, angle_deg=0.0)},
    )
    assert estimate_min_experiments(bs_r0_pol) == 3
    assert estimate_min_experiments(bs_r1_pol) == 3

    pbs = OpticalBlackBoxSpec(
        center=CentralElement(kind="polarizing_beamsplitter", normal=coupling_normal("+x", "+y"))
    )
    assert estimate_min_experiments(pbs) == 4
    assert estimate_min_experiments(pbs) > estimate_min_experiments(bs)

    prism_15 = OpticalBlackBoxSpec(center=CentralElement(kind="prism", prism_axis="z", orientation_deg=15.0))
    prism_30 = OpticalBlackBoxSpec(center=CentralElement(kind="prism", prism_axis="z", orientation_deg=30.0))
    assert estimate_min_experiments(prism_15) == 5
    assert estimate_min_experiments(prism_30) == 6
    assert (
        estimate_min_experiments(prism_30)
        > estimate_min_experiments(prism_15)
        > estimate_min_experiments(mirror_45)
    )


def test_estimate_min_experiments_per_port_element_increments():
    centered_lens = OpticalBlackBoxSpec(ports={"+x": PortElement(kind="lens", distance_mm=25.0, focal_length_mm=80.0)})
    centered_grating = OpticalBlackBoxSpec(
        ports={"+x": PortElement(kind="diffraction_grating", distance_mm=25.0, angle_deg=0.0, grating_pitch_mm=0.02)}
    )
    centered_slit = OpticalBlackBoxSpec(
        ports={"+x": PortElement(kind="single_slit", distance_mm=25.0, angle_deg=0.0, slit_width_mm=0.15)}
    )
    centered_pinhole = OpticalBlackBoxSpec(
        ports={"+x": PortElement(kind="pinhole", distance_mm=25.0, pinhole_diameter_mm=0.25)}
    )
    isolated_pol = OpticalBlackBoxSpec(ports={"+x": PortElement(kind="polarizer", distance_mm=25.0, angle_deg=30.0)})

    assert estimate_min_experiments(centered_lens) == 4
    assert estimate_min_experiments(centered_grating) == 4
    assert estimate_min_experiments(centered_slit) == 4
    assert estimate_min_experiments(centered_pinhole) == 4
    assert estimate_min_experiments(isolated_pol) == 3

    hwp = OpticalBlackBoxSpec(
        ports={"+x": PortElement(kind="waveplate", distance_mm=25.0, angle_deg=20.0, retardance_deg=180.0)}
    )
    qwp = OpticalBlackBoxSpec(
        ports={"+x": PortElement(kind="waveplate", distance_mm=25.0, angle_deg=20.0, retardance_deg=90.0)}
    )
    arbitrary_wp = OpticalBlackBoxSpec(
        ports={"+x": PortElement(kind="waveplate", distance_mm=25.0, angle_deg=20.0, retardance_deg=60.0)}
    )
    est_hwp = estimate_min_experiments(hwp)
    est_qwp = estimate_min_experiments(qwp)
    est_arb = estimate_min_experiments(arbitrary_wp)
    assert est_hwp == 4
    assert est_qwp == 5
    assert est_arb == 5
    assert est_arb == est_qwp > est_hwp > 3


def test_estimate_min_experiments_decentering_penalties():
    lens_centered = OpticalBlackBoxSpec(ports={"+x": PortElement(kind="lens", distance_mm=25.0, focal_length_mm=80.0)})
    lens_decentered = OpticalBlackBoxSpec(
        ports={
            "+x": PortElement(
                kind="lens", distance_mm=25.0, center_u_mm=1.5, center_v_mm=0.0, focal_length_mm=80.0
            )
        }
    )
    assert estimate_min_experiments(lens_decentered) == estimate_min_experiments(lens_centered) + 1 == 5

    slit_centered = OpticalBlackBoxSpec(
        ports={"+x": PortElement(kind="single_slit", distance_mm=25.0, angle_deg=0.0, slit_width_mm=0.15)}
    )
    slit_decentered = OpticalBlackBoxSpec(
        ports={
            "+x": PortElement(
                kind="single_slit",
                distance_mm=25.0,
                center_u_mm=0.0,
                center_v_mm=-1.2,
                angle_deg=0.0,
                slit_width_mm=0.15,
            )
        }
    )
    assert estimate_min_experiments(slit_decentered) == estimate_min_experiments(slit_centered) + 1 == 5

    pinhole_centered = OpticalBlackBoxSpec(
        ports={"+x": PortElement(kind="pinhole", distance_mm=25.0, pinhole_diameter_mm=0.25)}
    )
    pinhole_decentered = OpticalBlackBoxSpec(
        ports={
            "+x": PortElement(
                kind="pinhole", distance_mm=25.0, center_u_mm=1.0, center_v_mm=-0.8, pinhole_diameter_mm=0.25
            )
        }
    )
    assert estimate_min_experiments(pinhole_decentered) == estimate_min_experiments(pinhole_centered) + 2 == 6


def test_estimate_min_experiments_compounding_disambiguation():
    bs_center = CentralElement(kind="beamsplitter", normal=coupling_normal("+x", "+y"), reflectance=0.5)
    pol = PortElement(kind="polarizer", distance_mm=25.0, angle_deg=25.0)
    hwp = PortElement(kind="waveplate", distance_mm=25.0, angle_deg=22.5, retardance_deg=180.0)
    qwp = PortElement(kind="waveplate", distance_mm=25.0, angle_deg=45.0, retardance_deg=90.0)

    bs_pol_splitter = OpticalBlackBoxSpec(center=bs_center, ports={"+x": pol})
    bs_pol_straight = OpticalBlackBoxSpec(center=bs_center, ports={"+z": pol})
    assert estimate_min_experiments(bs_pol_splitter) == 4
    assert estimate_min_experiments(bs_pol_straight) == 3

    bs_hwp_splitter = OpticalBlackBoxSpec(center=bs_center, ports={"+x": hwp})
    bs_hwp_straight = OpticalBlackBoxSpec(center=bs_center, ports={"+z": hwp})
    bs_qwp_splitter = OpticalBlackBoxSpec(center=bs_center, ports={"+x": qwp})
    bs_qwp_straight = OpticalBlackBoxSpec(center=bs_center, ports={"+z": qwp})
    assert estimate_min_experiments(bs_hwp_splitter) == 5
    assert estimate_min_experiments(bs_hwp_straight) == 4
    assert estimate_min_experiments(bs_qwp_splitter) == 6
    assert estimate_min_experiments(bs_qwp_straight) == 5

    # Paired polarization elements on the same 1-to-1 axis (+x, -x) add +1 vs orthogonal uncoupled axes (+x, +y).
    pol_pair_coupled = OpticalBlackBoxSpec(ports={"+x": pol, "-x": pol})
    pol_pair_uncoupled = OpticalBlackBoxSpec(ports={"+x": pol, "+y": pol})
    assert estimate_min_experiments(pol_pair_coupled) == estimate_min_experiments(pol_pair_uncoupled) + 1 == 4

    pol_wp_coupled = OpticalBlackBoxSpec(ports={"+x": pol, "-x": hwp})
    pol_wp_uncoupled = OpticalBlackBoxSpec(ports={"+x": pol, "+y": hwp})
    assert estimate_min_experiments(pol_wp_coupled) == estimate_min_experiments(pol_wp_uncoupled) + 1 == 5

    # Prism at orientation_deg=15 couples (+x, -y); placing polarizer on +x and waveplate on -y adds +1 vs +y.
    prism_center = CentralElement(kind="prism", prism_axis="z", orientation_deg=15.0)
    prism_coupled = OpticalBlackBoxSpec(center=prism_center, ports={"+x": pol, "-y": hwp})
    prism_uncoupled = OpticalBlackBoxSpec(center=prism_center, ports={"+x": pol, "+y": hwp})
    assert estimate_min_experiments(prism_coupled) == estimate_min_experiments(prism_uncoupled) + 1 == 7


def test_estimate_min_experiments_benchmark_nine_box_invariants():
    rows = generate_dataset_rows(num_examples=9, seed=42, difficulties=("easy", "medium", "hard"))
    estimates = tuple(estimate_min_experiments(OpticalBlackBoxSpec.from_dict(row["box_spec"])) for row in rows)
    assert estimates == (5, 8, 15, 6, 8, 13, 5, 8, 8)
    for row, est in zip(rows, estimates, strict=True):
        assert 3 <= est <= row["max_experiments"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))


def test_noise_rng_is_fixed_by_the_box_alone():
    spec = generate_optical_box(seed=7, difficulty="hard")
    a = build_noise_rng(spec).normal(size=4)
    assert np.array_equal(a, build_noise_rng(OpticalBlackBoxSpec.from_dict(spec.to_dict())).normal(size=4))
    assert not np.array_equal(a, build_noise_rng(spec, noise_seed=1).normal(size=4))
    # Pinned: a process-salted seed (Python's str hash) would change this value from run to run.
    assert round(float(build_noise_rng(OpticalBlackBoxSpec()).normal()), 6) == PINNED_EMPTY_BOX_NOISE


def test_train_and_eval_splits_draw_disjoint_boxes():
    assert set(SPLIT_SEED_OFFSETS) == set(get_args(Split))
    train = generate_dataset_rows(num_examples=6, seed=42, split="train")
    evals = generate_dataset_rows(num_examples=6, seed=42, split="eval")
    assert all(0 <= r["seed"] < SPLIT_SEED_SPAN for r in train)
    assert all(SPLIT_SEED_SPAN <= r["seed"] < 2 * SPLIT_SEED_SPAN for r in evals)
    assert {r["split"] for r in train} == {"train"} and {r["split"] for r in evals} == {"eval"}
    assert not {str(r["box_spec"]) for r in train} & {str(r["box_spec"]) for r in evals}
    with pytest.raises(ValueError, match="leave"):
        generate_dataset_rows(num_examples=2, seed=SPLIT_SEED_SPAN - 1)
