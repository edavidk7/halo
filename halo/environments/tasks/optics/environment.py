"""Halo multi-turn RL environment for 3D optical black-box experimental design."""

import json
import re
from typing import Any

import numpy as np

from halo.environments.episodes.episode_keys import ANSWER_KEY, COMPLETED_KEY, CONTEXT_KEY
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import StepOutcome, Trajectory
from halo.environments.protocols.native_tool_use import NativeToolUseEnvironment
from halo.environments.tasks.optics.elements import (
    CENTRAL_ELEMENT_TYPES,
    PORT_ELEMENT_TYPES,
    OpticalBlackBoxSpec,
)
from halo.environments.tasks.optics.geometry import PORT_NAMES
from halo.environments.tasks.optics.grading import OpticsGrade, grade_hypothesis
from halo.environments.tasks.optics.simulator import LaserExperiment, simulate_experiment
from halo.environments.tools.definitions import NativeTool, NativeToolRegistry, ToolParameter

_SPEC_KEY = "optics_box_spec"
_RNG_KEY = "optics_box_rng"
_SUBMISSION_KEY = "optics_submission"
_EXPERIMENTS_KEY = "optics_experiments_run"
_GRADE_KEY = "optics_grade"
_DEFAULT_EXPERIMENT_BUDGET = 16

_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)

_OPTICS_SYSTEM_PROMPT = (
    "You are an experimental physicist investigating a sealed 3D cubic optical black-box.\n"
    "You cannot open the box and have no external calculator; reason carefully from first-principles optics.\n\n"
    "Coordinate system:\n"
    "- The cube is centered at (0, 0, 0) with faces at +/-50 mm along x, y, z.\n"
    "- Six circular ports (radius 12 mm) sit on faces: +x, -x, +y, -y, +z, -z.\n"
    "- Each port p has a right-handed local transverse frame (u, v, normal) with outward normal:\n"
    "  +x: u=+y, v=+z | -x: u=-y, v=+z | +y: u=-x, v=+z | -y: u=+x, v=+z | +z: u=+x, v=+y | -z: u=+x, v=-y.\n"
    "- Angles in a port's (u, v) plane are measured in degrees from +u toward +v.\n\n"
    "Possible elements:\n"
    f"- Central slot (`center`, at origin): {', '.join(CENTRAL_ELEMENT_TYPES)}.\n"
    "  * mirror: `normal` [nx, ny, nz]\n"
    "  * beamsplitter: `normal` [nx, ny, nz], `reflectance` in (0, 1)\n"
    "  * polarizing_beamsplitter: `normal` [nx, ny, nz] (transmits p-pol, reflects s-pol)\n"
    "  * prism: equilateral glass prism (n(650nm)~1.515, n(532nm)~1.519, n(450nm)~1.525), "
    "`prism_axis` ('x'|'y'|'z'), `orientation_deg` (0-120 deg)\n"
    f"- Port slots (+x, -x, +y, -y, +z, -z, at `distance_mm` in [15, 40] mm from origin): {', '.join(PORT_ELEMENT_TYPES)}.\n"
    "  * lens: `distance_mm`, `focal_length_mm` (+ convex, - concave)\n"
    "  * polarizer: `angle_deg` (transmission axis in [0, 180))\n"
    "  * waveplate: `angle_deg` (fast axis in [0, 180)), `retardance_deg` (90 or 180)\n"
    "  * single_slit: `distance_mm`, `angle_deg` (slit axis), `slit_width_mm`\n"
    "  * diffraction_grating: `distance_mm`, `angle_deg` (stripe direction), `grating_pitch_mm`\n"
    "  * pinhole: `distance_mm`, `pinhole_diameter_mm`\n\n"
    "Design adaptive `fire_laser` measurements within your budget to disambiguate every element and measure its "
    "properties accurately. When ready, call `submit_hypothesis` with your complete JSON diagnosis."
)


def _extract_json_dict(text: str) -> dict[str, Any] | None:
    """Parse a JSON hypothesis object from raw text or a fenced JSON code block."""
    if not text:
        return None
    match = _JSON_BLOCK_RE.search(text)
    candidate = match.group(1) if match else text.strip()
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start < 0 or end <= start:
            return None
        try:
            parsed = json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            return None
    return parsed if isinstance(parsed, dict) else None


def _fire_laser_handler(
    port: str,
    offset_u_mm: float = 0.0,
    offset_v_mm: float = 0.0,
    angle_u_deg: float = 0.0,
    angle_v_deg: float = 0.0,
    wavelength_nm: float = 650.0,
    polarization_mode: str = "linear",
    polarization_angle_deg: float = 0.0,
    screen_distance_mm: float = 100.0,
    analyzer_angle_deg: float | None = None,
) -> str:
    """Execute one 3D laser experiment on the active episode's optical black-box."""
    traj = NativeToolUseEnvironment.active_trajectory()
    if traj is None or _SPEC_KEY not in traj.info:
        raise RuntimeError("fire_laser called outside an active OpticalBlackBoxEnvironment episode.")

    if port not in PORT_NAMES:
        raise ValueError(f"Invalid port {port!r}. Expected one of {list(PORT_NAMES)}.")

    spec: OpticalBlackBoxSpec = traj.info[_SPEC_KEY]
    rng: np.random.Generator = traj.info[_RNG_KEY]
    experiment = LaserExperiment(
        port=port,  # type: ignore[arg-type]
        offset_u_mm=float(offset_u_mm),
        offset_v_mm=float(offset_v_mm),
        angle_u_deg=float(angle_u_deg),
        angle_v_deg=float(angle_v_deg),
        wavelength_nm=float(wavelength_nm),
        polarization_mode=polarization_mode,  # type: ignore[arg-type]
        polarization_angle_deg=float(polarization_angle_deg),
        screen_distance_mm=float(screen_distance_mm),
        analyzer_angle_deg=float(analyzer_angle_deg) if analyzer_angle_deg is not None else None,
    )
    observation = simulate_experiment(spec, experiment, rng=rng)
    shots_used = traj.info.get(_EXPERIMENTS_KEY, 0) + 1
    traj.info[_EXPERIMENTS_KEY] = shots_used
    budget = (traj.info.get("tool_budgets") or {}).get("fire_laser")
    observation["budget"] = {
        "shots_used": shots_used,
        "shots_remaining": max(0, int(budget) - shots_used) if budget is not None else None,
    }
    return json.dumps(observation)


def _submit_hypothesis_handler(hypothesis_json: str) -> str:
    """Record the agent's final structural and quantitative hypothesis for the optical black-box."""
    traj = NativeToolUseEnvironment.active_trajectory()
    if traj is None:
        raise RuntimeError("submit_hypothesis called outside an active OpticalBlackBoxEnvironment episode.")
    parsed = _extract_json_dict(hypothesis_json)
    if parsed is None:
        raise ValueError("hypothesis_json must be a valid JSON object with keys 'center' and 'ports'.")
    traj.info[_SUBMISSION_KEY] = parsed
    traj.info[COMPLETED_KEY] = True
    traj.info["final_response"] = hypothesis_json
    return "Hypothesis recorded. Episode complete."


def build_optics_tools() -> NativeToolRegistry:
    """Build the apparatus-only tool registry (no calculator) for the 3D optical black-box."""
    fire_laser = NativeTool(
        name="fire_laser",
        description=(
            "Fire a laser beam into one of the six cube ports and measure the exiting intensity peaks, "
            "spot widths, and polarization on external screens placed at `screen_distance_mm`."
        ),
        parameters=[
            ToolParameter("port", "string", "Input cube face port.", enum=list(PORT_NAMES), required=True),
            ToolParameter("offset_u_mm", "number", "Beam transverse u-offset at input port (mm, -12 to 12).", required=False),
            ToolParameter("offset_v_mm", "number", "Beam transverse v-offset at input port (mm, -12 to 12).", required=False),
            ToolParameter("angle_u_deg", "number", "Beam tilt along local u-axis (deg, -45 to 45).", required=False),
            ToolParameter("angle_v_deg", "number", "Beam tilt along local v-axis (deg, -45 to 45).", required=False),
            ToolParameter("wavelength_nm", "number", "Laser wavelength in nm (400 to 700; e.g. 450, 532, 650).", required=False),
            ToolParameter(
                "polarization_mode",
                "string",
                "Input laser polarization state.",
                enum=["linear", "circular_right", "circular_left", "unpolarized"],
                required=False,
            ),
            ToolParameter(
                "polarization_angle_deg",
                "number",
                "Linear polarization angle in input port (u, v) plane (deg, 0-180).",
                required=False,
            ),
            ToolParameter(
                "screen_distance_mm",
                "number",
                "Distance from output port face to external detector screen (mm, 0-1000).",
                required=False,
            ),
            ToolParameter(
                "analyzer_angle_deg",
                "number",
                "Optional external linear polarizer angle (deg) placed in front of the detector.",
                required=False,
            ),
        ],
        handler=_fire_laser_handler,
        budget_message="Measurement budget exhausted for `fire_laser`. Submit your best hypothesis now.",
    )
    submit_hypothesis = NativeTool(
        name="submit_hypothesis",
        description=(
            "Submit your final diagnosis of the optical black-box as a JSON string with top-level keys "
            "`center` and `ports` (mapping '+x','-x','+y','-y','+z','-z' to element objects)."
        ),
        parameters=[
            ToolParameter(
                "hypothesis_json",
                "string",
                "JSON object describing `center` and `ports` elements and their quantitative properties.",
                required=True,
            ),
        ],
        handler=_submit_hypothesis_handler,
    )
    return NativeToolRegistry().register(fire_laser).register(submit_hypothesis)


class OpticalBlackBoxEnvironment(NativeToolUseEnvironment):
    """Multi-turn 3D optical black-box experimental design environment (no calculator tool)."""

    DEFAULT_MAX_TURNS = 24
    requires_answer = True

    def __init__(
        self,
        max_experiments: int = _DEFAULT_EXPERIMENT_BUDGET,
        system_prompt: str | None = None,
        noise_seed: int = 0,
        **kwargs,
    ):
        self.default_max_experiments = int(max_experiments)
        self.noise_seed = int(noise_seed)
        tool_budgets = dict(kwargs.pop("tool_budgets", None) or {})
        tool_budgets.setdefault("fire_laser", self.default_max_experiments)
        super().__init__(
            tool_registry=build_optics_tools(),
            system_prompt=system_prompt or _OPTICS_SYSTEM_PROMPT,
            tool_budgets=tool_budgets,
            **kwargs,
        )

    def _reset_single(self, prompt: str | list[dict[str, str]], context: dict[str, Any] | None = None) -> Trajectory:
        trajectory = super()._reset_single(prompt, context)
        ctx = context or {}
        spec_raw = ctx.get("box_spec") or ctx.get(ANSWER_KEY)
        if not isinstance(spec_raw, dict):
            raise ValueError(
                "OpticalBlackBoxEnvironment requires a box specification dict in context['box_spec'] or context['answer']."
            )
        spec = OpticalBlackBoxSpec.from_dict(spec_raw)
        trajectory.info[_SPEC_KEY] = spec
        # Deterministic per-episode RNG derived from noise_seed and prompt/spec hash.
        seed = abs(hash((self.noise_seed, json.dumps(spec.to_dict(), sort_keys=True)))) % (2**32)
        trajectory.info[_RNG_KEY] = np.random.default_rng(seed)
        trajectory.info[_EXPERIMENTS_KEY] = 0
        # Allow per-row experiment budget override from dataset context.
        row_budget = ctx.get("max_experiments")
        if row_budget is not None and "tool_budgets" in trajectory.info:
            trajectory.info["tool_budgets"]["fire_laser"] = int(row_budget)
        return trajectory

    def _step_single(self, trajectory: Trajectory, action: str, context: dict[str, Any] | None = None) -> StepOutcome:
        outcome = super()._step_single(trajectory, action, context)
        if trajectory.info.get(_SUBMISSION_KEY) is not None:
            return StepOutcome(
                trajectory=outcome.trajectory,
                reward=outcome.reward,
                done=True,
                truncated=outcome.truncated,
                info=outcome.info,
            )
        return outcome

    def _grade_episode(self, trajectory: Trajectory, context: dict[str, Any] | None = None) -> EpisodeGrade:
        spec: OpticalBlackBoxSpec | None = trajectory.info.get(_SPEC_KEY)
        if spec is None:
            return self._null_answer_grade(trajectory)

        submission = trajectory.info.get(_SUBMISSION_KEY)
        if submission is None and trajectory.info.get(COMPLETED_KEY):
            submission = _extract_json_dict(trajectory.info.get("final_response", ""))

        grade: OpticsGrade = grade_hypothesis(spec, submission)
        trajectory.info[_GRADE_KEY] = grade
        return EpisodeGrade(objective=grade.total_score)

    def rollout_metrics(self, trajectory: Trajectory) -> dict[str, float]:
        metrics = super().rollout_metrics(trajectory)
        metrics["episode/experiments_run"] = float(trajectory.info.get(_EXPERIMENTS_KEY, 0))
        grade: OpticsGrade | None = trajectory.info.get(_GRADE_KEY)
        if grade is not None:
            metrics["outcome/center_score"] = grade.center_score
            metrics["outcome/port_type_score"] = grade.port_type_score
            metrics["outcome/port_param_score"] = grade.port_param_score
        return metrics
