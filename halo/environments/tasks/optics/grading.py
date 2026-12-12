"""Symmetry-aware verifiable grader for 3D optical black-box hypotheses."""

from dataclasses import dataclass
from typing import Any

import numpy as np

from halo.environments.tasks.optics.elements import CentralElement, OpticalBlackBoxSpec, PortElement
from halo.environments.tasks.optics.geometry import PORT_NAMES, normalize_vector

CENTER_WEIGHT: float = 0.25
PORT_TYPE_WEIGHT: float = 0.35
PORT_PARAM_WEIGHT: float = 0.40


@dataclass(frozen=True)
class OpticsGrade:
    """Decomposed [0, 1] grade for a submitted 3D optical black-box hypothesis."""

    total_score: float
    center_score: float
    port_type_score: float
    port_param_score: float
    slot_scores: dict[str, float]


def _smooth_abs_score(pred: float | None, target: float, tol: float) -> float:
    """Smooth [0, 1] accuracy score: 1.0 at exact match, ~0.5 at ``|err| == tol``, decays smoothly."""
    if pred is None or not np.isfinite(pred):
        return 0.0
    err = abs(float(pred) - float(target))
    return float(1.0 / (1.0 + (err / tol) ** 2))


def _smooth_rel_score(pred: float | None, target: float, rel_tol: float, abs_floor: float = 1e-6) -> float:
    """Smooth [0, 1] relative accuracy score with an absolute floor."""
    if pred is None or not np.isfinite(pred):
        return 0.0
    tol = max(abs(target) * rel_tol, abs_floor)
    return _smooth_abs_score(pred, target, tol)


def _cyclic_angle_error_deg(pred: float, target: float, period_deg: float = 180.0) -> float:
    """Shortest angular distance in degrees modulo ``period_deg``."""
    diff = (float(pred) - float(target)) % period_deg
    return min(diff, period_deg - diff)


def _smooth_angle_score(pred: float | None, target: float, tol_deg: float, period_deg: float = 180.0) -> float:
    if pred is None or not np.isfinite(pred):
        return 0.0
    err = _cyclic_angle_error_deg(float(pred), float(target), period_deg=period_deg)
    return float(1.0 / (1.0 + (err / tol_deg) ** 2))


def _grade_central_element(pred: dict[str, Any] | None, target: CentralElement) -> float:
    if not isinstance(pred, dict):
        return 0.0
    pred_kind = str(pred.get("kind", "")).strip().lower()
    if pred_kind != target.kind:
        return 0.0
    if target.kind == "empty":
        return 1.0

    # Type matched -> 0.5 credit; remaining 0.5 for orientation/parameters.
    param_scores: list[float] = []
    if target.kind in ("mirror", "beamsplitter", "polarizing_beamsplitter"):
        n_raw = pred.get("normal")
        if isinstance(n_raw, (list, tuple)) and len(n_raw) == 3:
            try:
                n_pred = normalize_vector(np.array(n_raw, dtype=np.float64))
                n_true = target.unit_normal()
                # Planar surfaces are symmetric under n -> -n.
                cos_ang = float(np.clip(abs(np.dot(n_pred, n_true)), 0.0, 1.0))
                ang_err_deg = float(np.rad2deg(np.arccos(cos_ang)))
                param_scores.append(float(1.0 / (1.0 + (ang_err_deg / 5.0) ** 2)))
            except ValueError:
                param_scores.append(0.0)
        else:
            param_scores.append(0.0)

        if target.kind == "beamsplitter" and target.reflectance is not None:
            r_pred = pred.get("reflectance")
            param_scores.append(_smooth_abs_score(float(r_pred) if r_pred is not None else None, target.reflectance, 0.08))

    elif target.kind == "prism":
        axis_ok = 1.0 if str(pred.get("prism_axis", "")).strip().lower() == target.prism_axis else 0.0
        param_scores.append(axis_ok)
        if target.orientation_deg is not None:
            ori_pred = pred.get("orientation_deg")
            # Equilateral triangle has 120-degree rotational symmetry.
            param_scores.append(
                _smooth_angle_score(
                    float(ori_pred) if ori_pred is not None else None,
                    target.orientation_deg,
                    tol_deg=8.0,
                    period_deg=120.0,
                )
            )

    param_avg = float(np.mean(param_scores)) if param_scores else 1.0
    return 0.5 + 0.5 * param_avg


def _grade_port_params(pred: dict[str, Any], target: PortElement) -> float:
    """Grade quantitative parameters for a port whose element kind already matches."""
    if target.kind == "empty":
        return 1.0

    scores: list[float] = []

    def _opt_float(key: str) -> float | None:
        val = pred.get(key)
        if val is None:
            return None
        try:
            return float(val)
        except (TypeError, ValueError):
            return None

    # Polarizer & waveplate position along an axial ray has weak/no effect without a lens; only require
    # distance_mm for elements whose position materially affects observables (lens, slit, grating, pinhole).
    if target.kind in ("lens", "single_slit", "diffraction_grating", "pinhole"):
        scores.append(_smooth_abs_score(_opt_float("distance_mm"), target.distance_mm, tol=6.0))

    if abs(target.center_u_mm) > 1e-6 or abs(target.center_v_mm) > 1e-6:
        cu_pred = _opt_float("center_u_mm")
        cv_pred = _opt_float("center_v_mm")
        scores.append(_smooth_abs_score(cu_pred if cu_pred is not None else 0.0, target.center_u_mm, tol=0.8))
        scores.append(_smooth_abs_score(cv_pred if cv_pred is not None else 0.0, target.center_v_mm, tol=0.8))

    if target.kind == "lens" and target.focal_length_mm is not None:
        f_pred = _opt_float("focal_length_mm")
        # Sign error (convex vs concave) scores 0 on focal length.
        if f_pred is None or (f_pred * target.focal_length_mm <= 0.0):
            scores.append(0.0)
        else:
            scores.append(_smooth_rel_score(f_pred, target.focal_length_mm, rel_tol=0.12, abs_floor=5.0))

    elif target.kind == "polarizer" and target.angle_deg is not None:
        scores.append(_smooth_angle_score(_opt_float("angle_deg"), target.angle_deg, tol_deg=6.0, period_deg=180.0))

    elif target.kind == "waveplate":
        if target.retardance_deg is not None:
            ret_pred = _opt_float("retardance_deg")
            scores.append(_smooth_abs_score(ret_pred, target.retardance_deg, tol=15.0))
        if target.angle_deg is not None:
            # Quarter-wave and half-wave fast/slow axes are indistinguishable mod 90 deg for linear intensity probes
            # (for half-wave plates, rotating fast axis by 90 deg is physically identical!).
            period = 90.0 if (target.retardance_deg is not None and abs(target.retardance_deg - 180.0) < 1e-3) else 180.0
            scores.append(_smooth_angle_score(_opt_float("angle_deg"), target.angle_deg, tol_deg=6.0, period_deg=period))

    elif target.kind == "single_slit":
        if target.angle_deg is not None:
            scores.append(_smooth_angle_score(_opt_float("angle_deg"), target.angle_deg, tol_deg=6.0, period_deg=180.0))
        if target.slit_width_mm is not None:
            scores.append(_smooth_rel_score(_opt_float("slit_width_mm"), target.slit_width_mm, rel_tol=0.12, abs_floor=0.01))

    elif target.kind == "diffraction_grating":
        if target.angle_deg is not None:
            scores.append(_smooth_angle_score(_opt_float("angle_deg"), target.angle_deg, tol_deg=6.0, period_deg=180.0))
        if target.grating_pitch_mm is not None:
            scores.append(
                _smooth_rel_score(_opt_float("grating_pitch_mm"), target.grating_pitch_mm, rel_tol=0.10, abs_floor=0.001)
            )

    elif target.kind == "pinhole" and target.pinhole_diameter_mm is not None:
        scores.append(
            _smooth_rel_score(_opt_float("pinhole_diameter_mm"), target.pinhole_diameter_mm, rel_tol=0.12, abs_floor=0.015)
        )

    return float(np.mean(scores)) if scores else 1.0


def grade_hypothesis(spec: OpticalBlackBoxSpec, submission: dict[str, Any] | None) -> OpticsGrade:
    """Grade a submitted hypothesis dictionary against the ground-truth ``OpticalBlackBoxSpec``."""
    if not isinstance(submission, dict):
        return OpticsGrade(0.0, 0.0, 0.0, 0.0, dict.fromkeys(("center", *PORT_NAMES), 0.0))

    center_score = _grade_central_element(submission.get("center"), spec.center)
    ports_pred = submission.get("ports")
    if not isinstance(ports_pred, dict):
        ports_pred = {}

    type_hits: list[float] = []
    param_hits: list[float] = []
    slot_scores: dict[str, float] = {"center": center_score}

    for port in PORT_NAMES:
        target_elem = spec.port_element(port)
        pred_elem = ports_pred.get(port)
        pred_kind = str(pred_elem.get("kind", "empty")).strip().lower() if isinstance(pred_elem, dict) else "empty"

        type_match = 1.0 if pred_kind == target_elem.kind else 0.0
        type_hits.append(type_match)

        if target_elem.kind != "empty":
            p_score = _grade_port_params(pred_elem, target_elem) if (type_match == 1.0 and isinstance(pred_elem, dict)) else 0.0
            param_hits.append(p_score)
            slot_scores[port] = 0.5 * type_match + 0.5 * p_score
        else:
            slot_scores[port] = type_match

    port_type_score = float(np.mean(type_hits))
    port_param_score = float(np.mean(param_hits)) if param_hits else port_type_score
    total_score = (
        CENTER_WEIGHT * center_score + PORT_TYPE_WEIGHT * port_type_score + PORT_PARAM_WEIGHT * port_param_score
    )
    return OpticsGrade(
        total_score=round(float(total_score), 6),
        center_score=round(float(center_score), 6),
        port_type_score=round(float(port_type_score), 6),
        port_param_score=round(float(port_param_score), 6),
        slot_scores={k: round(v, 4) for k, v in slot_scores.items()},
    )
