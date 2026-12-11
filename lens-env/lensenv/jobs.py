"""Every piece of heavy work as a named job: JSON-able payload in, JSON-able result out. Runner side (JAX).

Runners (local process, Colab, Modal) only dispatch to these functions, so the same code runs everywhere.
Episode sessions live in this process's `sessions` table; the agent-side client holds only a session id.
"""

from __future__ import annotations

import json
import platform
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

import herculens as hcl
import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.signal import fftconvolve

from lensenv.agent_prompt import system_prompt
from lensenv.baselines import POLICIES, episode_record, run_baselines
from lensenv.category_tests import run_category_suite
from lensenv.dsl import fill_defaults
from lensenv.episodes import is_detectable, make_counterfactual_pair, make_task
from lensenv.geometry import grid_origin, pixel_coordinates
from lensenv.levels import get_config
from lensenv.physics.render import SphericalIsothermal
from lensenv.plots import save_png
from lensenv.policy_eval import eval_policy
from lensenv.real_systems import find_system
from lensenv.session import EpisodeSession
from lensenv.tasks import build_task, real_task
from lensenv.truth import episode_truths

JobFn = Callable[[dict[str, Any]], dict[str, Any]]
JOBS: dict[str, JobFn] = {}
sessions: dict[str, Any] = {}
policies: dict[str, str] = {}
finished: dict[str, dict[str, Any]] = {}


def register_job(name: str) -> Callable[[JobFn], JobFn]:
    def wrap(fn: JobFn) -> JobFn:
        JOBS[name] = fn
        return fn
    return wrap


def run_job(name: str, payload: dict[str, Any]) -> dict[str, Any]:
    if name not in JOBS:
        raise KeyError(f"unknown job {name!r}; jobs: {sorted(JOBS)}")
    t0 = time.perf_counter()
    result = JOBS[name](payload)
    return {"job": name, "seconds": round(time.perf_counter() - t0, 2), "result": result}


def _write(out_dir: str | None, name: str, obj: Any) -> str | None:
    if not out_dir:
        return None
    path = Path(out_dir) / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=float))
    return str(path)


@register_job("smoke")
def smoke(payload: dict[str, Any]) -> dict[str, Any]:
    """Check the herculens assumptions this package relies on, then run one end-to-end fit pair."""
    cfg = get_config()
    grid1 = cfg.level(1).geometry
    n, s = grid1.npix, grid1.pixel_scale
    out: dict[str, Any] = {"python": platform.python_version(), "jax": jax.__version__,
                           "herculens": hcl.__version__, "devices": [str(d) for d in jax.devices()],
                           "x64": bool(jax.config.read("jax_enable_x64"))}
    grid = hcl.PixelGrid(nx=n, ny=n, transform_pix2angle=s * np.eye(2), ra_at_xy_0=grid_origin(n, s),
                         dec_at_xy_0=grid_origin(n, s))
    hx, hy = grid.pixel_coordinates
    x, y = pixel_coordinates(n, s)
    out["grid_max_abs_diff"] = float(max(np.abs(np.asarray(hx) - x).max(), np.abs(np.asarray(hy) - y).max()))

    kernel = np.exp(-0.5 * (np.arange(-5, 6)[:, None] ** 2 + np.arange(-5, 6)[None, :] ** 2) / 1.5**2)
    kernel /= kernel.sum()
    kw_lens = [{"theta_E": 1.2, "e1": 0.1, "e2": -0.05, "center_x": 0.0, "center_y": 0.0}]
    kw_src = [{"amp": 50.0, "R_sersic": 0.2, "n_sersic": 1.5, "e1": 0.05, "e2": 0.0, "center_x": 0.1,
               "center_y": 0.05}]
    common = dict(lens_mass_model_class=hcl.MassModel([hcl.SIE()]), source_model_class=hcl.LightModel([hcl.Sersic()]),
                  kwargs_numerics={"supersampling_factor": grid1.supersampling})
    ours = fftconvolve(hcl.LensImage(grid, hcl.PSF(psf_type="NONE"), **common).model(
        kwargs_lens=kw_lens, kwargs_source=kw_src, unconvolved=True), jnp.asarray(kernel), mode="same")
    ref = hcl.LensImage(grid, hcl.PSF(psf_type="PIXEL", kernel_point_source=kernel), **common).model(
        kwargs_lens=kw_lens, kwargs_source=kw_src)
    out["psf_convolution_max_rel_diff"] = float(np.abs(np.asarray(ours) - np.asarray(ref)).max()
                                                / np.abs(np.asarray(ref)).max())
    # The renderer's SIE runs on the EPL backend and its SIS is its own: both must match herculens' NIE-based SIE.
    xs, ys = jnp.asarray(x), jnp.asarray(y)
    nie = np.stack(hcl.MassModel([hcl.SIE()]).alpha(xs, ys, kw_lens))
    epl = np.stack(hcl.MassModel([hcl.SIE(backend_profile="EPL")]).alpha(xs, ys, kw_lens))
    out["sie_epl_vs_nie_max_abs_diff"] = float(np.abs(epl - nie).max())
    kw_round = [{"theta_E": 1.2, "e1": 0.0, "e2": 1e-4, "center_x": 0.0, "center_y": 0.0}]
    sis_ref = np.stack(hcl.MassModel([hcl.SIE(backend_profile="EPL")]).alpha(xs, ys, kw_round))
    sis = np.stack(hcl.MassModel([SphericalIsothermal()]).alpha(xs, ys, [{"theta_E": 1.2}]))
    out["sis_vs_round_sie_max_abs_diff"] = float(np.abs(sis - sis_ref).max())

    on, _ = make_counterfactual_pair(1, "A", seed=int(payload.get("seed", 0)))
    if not (np.all(np.isfinite(on.data)) and np.all(np.isfinite(on.heldout))):
        raise RuntimeError("the simulated task holds non-finite pixels")
    session = EpisodeSession(on, visual=True)
    obs = session.observation()
    fits = {}
    for mass in ("SIS", "SIE"):
        r = session.call({"tool": "fit", "method": "MAP",
                          "spec": {"mass": [{"type": mass}], "source": [{"type": "SERSIC"}]}})
        if not r.get("ok"):
            raise RuntimeError(f"smoke fit {mass} failed: {r}")
        rec = session.fits[r["fit_id"]]
        fits[mass] = {"bic": r["bic"], "chi2": r["chi2_reduced"]["overall"], "converged": r["converged"],
                      "theta_E": r["posterior"]["mass.0.theta_E"], "m2": r["ring_harmonics"].get("m2"),
                      "compile_s": round(rec.outcome.compile_seconds, 1),
                      "fit_s": round(rec.outcome.fit_seconds, 2), "cost": r["cost"]}
        if payload.get("out_dir"):
            save_png(r["images"]["model_png"], Path(payload["out_dir"]) / f"smoke_{mass}_model.png")
            save_png(r["images"]["residual_png"], Path(payload["out_dir"]) / f"smoke_{mass}_residual.png")
    if payload.get("out_dir"):
        save_png(obs["image"]["data_png"], Path(payload["out_dir"]) / "smoke_data.png")
    # Refit the SIE on unchanged data and code: the second fit must not compile again.
    t0 = time.perf_counter()
    session.call({"tool": "fit", "method": "MAP", "spec": {"mass": [{"type": "SIE"}], "source": [{"type": "SERSIC"}]}})
    out["refit_seconds_total"] = round(time.perf_counter() - t0, 2)
    out["refit_compile_seconds"] = round(session.fits["fit_3"].outcome.compile_seconds, 3)
    out["true_theta_E"] = on.truth.theta_E
    out["fits"] = fits
    sub = session.call({"tool": "submit", "fit": "fit_2", "claims": {
        "mass_family": "SIE", "external_shear": False, "subhalo": False, "noise_as_given": True}})
    out["submit"] = {k: sub.get(k) for k in ("score", "components", "claims")}
    _write(payload.get("out_dir"), "smoke.json", out)
    return out


@register_job("warm")
def warm(payload: dict[str, Any]) -> dict[str, Any]:
    """Compile every level-1 structure (closed set) for MAP and mean-field VI before any episode. VI compiles once
    per sample count: payload `vi_samples` (default the baselines' 2 and the DSL default 4)."""
    vi_samples = payload.get("vi_samples", [2, 4])
    task = make_task(1, None, seed=int(payload.get("seed", 0)))
    session = EpisodeSession(task, visual=False)
    compiled = []
    t0 = time.perf_counter()
    for main in ("SIS", "SIE"):
        for shear in (False, True):
            for sub in (False, True):
                mass = [{"type": main}] + [{"type": "SHEAR"}] * shear + [{"type": "SUBHALO"}] * sub
                variants = [("MAP", {})] + [("VI", {"vi_samples": n}) for n in vi_samples]
                for method, extra in variants:
                    spec = {"mass": mass, "source": [{"type": "SERSIC"}], "inference": {"steps": 50, **extra}}
                    rec = session.run_normalized(fill_defaults(spec), method)
                    compiled.append({"structure": rec.summary["structure"], "method": method, **extra,
                                     "compile_s": round(rec.outcome.compile_seconds, 1)})
    return {"compiled": compiled, "seconds": round(time.perf_counter() - t0, 1)}


@register_job("session_start")
def session_start(payload: dict[str, Any]) -> dict[str, Any]:
    """A new episode: `real_system` (an anonymous id on this runner), or `episode` k of the
    level's balanced set for `split` (the one baselines and evals score), or a task drawn from `seed`. `policy`
    labels the record kept when the episode ends; `visual` (default: the config's) switches images on or off."""
    level, split = int(payload.get("level", 0)), payload.get("split", "train")
    if "real_system" in payload:
        task = real_task(find_system(payload["real_system"]))
    elif "episode" in payload:
        k = int(payload["episode"])
        task = build_task(episode_truths(level, k + 1, split, accept=is_detectable)[k])
    else:
        task = make_task(level, payload.get("categories"), int(payload["seed"]), split)
    sid = uuid.uuid4().hex
    sessions[sid] = EpisodeSession(task, payload.get("visual"))
    policies[sid] = payload.get("policy", "agent")
    observation = sessions[sid].observation()
    return {"session_id": sid, "briefing": system_prompt(observation), "observation": observation}


def _keep(sid: str, session: EpisodeSession, result: dict[str, Any]) -> None:
    finished[sid] = {"record": episode_record(session, result, policies.pop(sid, "agent")),
                     "transcript": session.transcript}
    sessions.pop(sid, None)


@register_job("health")
def health(payload: dict[str, Any]) -> dict[str, Any]:
    """Liveness check for HTTP and Modal runners."""
    return {"ok": True, "open_sessions": len(sessions), "finished_sessions": len(finished)}


@register_job("session_step")
def session_step(payload: dict[str, Any]) -> dict[str, Any]:
    session = sessions.get(payload["session_id"])
    if session is None:
        raise KeyError(f"no session {payload['session_id']!r} in this runner process")
    if payload.get("invalid_reply_error") is not None:
        result = session.count_invalid_reply(str(payload["invalid_reply_error"]))
    else:
        result = session.call(payload["action"])
    done = session.done
    info = {}
    if done:
        r = session.result
        info = session.agent_feedback()
        if not session.task.is_real:
            info.update(truth_flags=r["truth_flags"], confounder=r["confounder"])
        _keep(payload["session_id"], session, r)
    return {"result": result, "done": done, "reward": session.result["score"] if done else 0.0, "info": info}


@register_job("session_close")
def session_close(payload: dict[str, Any]) -> dict[str, Any]:
    """Release an open session so a long-running runner does not leak memory."""
    sid = payload["session_id"]
    session = sessions.pop(sid, None)
    if session is None:
        policies.pop(sid, None)
        return {"closed": False, "session_id": sid}
    if payload.get("forfeit"):
        _keep(sid, session, session.forfeit())
    else:
        policies.pop(sid, None)
    return {"closed": True, "session_id": sid}


@register_job("session_records")
def session_records(payload: dict[str, Any]) -> dict[str, Any]:
    """Records and transcripts of finished episodes; `forfeit_open` first ends every episode still running."""
    if payload.get("forfeit_open"):
        for sid, session in list(sessions.items()):
            _keep(sid, session, session.forfeit())
    return {"episodes": finished}


@register_job("episode")
def episode(payload: dict[str, Any]) -> dict[str, Any]:
    """One scripted-policy episode: the unit a parallel runner fans out."""

    task = make_task(int(payload["level"]), payload.get("categories"), int(payload["seed"]),
                     payload.get("split", "eval"))
    session = EpisodeSession(task, visual=False)
    result = POLICIES[payload["policy"]](session)
    return episode_record(session, result, payload["policy"])


@register_job("baseline_demo")
def baseline_demo(payload: dict[str, Any]) -> dict[str, Any]:
    """Run a scripted baseline and return the observation plus every (action, result) turn for SFT conversion."""
    level = int(payload["level"])
    split = payload.get("split", "train")
    visual = bool(payload.get("visual", False))
    policy_name = payload.get("policy", "staged")
    if policy_name not in POLICIES:
        raise KeyError(f"unknown policy {policy_name!r}; policies: {sorted(POLICIES)}")
    task = make_task(level, payload.get("categories"), int(payload["seed"]), split)
    session = EpisodeSession(task, visual=visual)
    obs = session.observation()
    turns: list[dict[str, Any]] = []
    orig_call = session.call

    def _recording_call(action: dict[str, Any]) -> dict[str, Any]:
        res = orig_call(action)
        turns.append({"turn": session.turns, "action": action, "result": res})
        return res

    session.call = _recording_call  # type: ignore[method-assign]
    result = POLICIES[policy_name](session)
    return {
        "briefing": system_prompt(obs),
        "observation": obs,
        "turns": turns,
        "record": episode_record(session, result, policy_name),
    }


@register_job("category_tests")
def category_tests(payload: dict[str, Any]) -> dict[str, Any]:

    res = run_category_suite(payload.get("n_pairs"), payload.get("out_dir", "category_tests"),
                             payload.get("categories"), payload.get("levels"))
    return {"table": res["table"], "results": [{k: v for k, v in r.items() if k != "pairs"} for r in res["results"]]}


@register_job("baselines")
def baselines(payload: dict[str, Any]) -> dict[str, Any]:

    res = run_baselines(int(payload["level"]), int(payload.get("n_episodes", 12)), payload.get("split", "eval"),
                        tuple(payload.get("policies", ("oracle", "staged", "oneshot"))))
    path = _write(payload.get("out_dir"), f"baselines_level{payload['level']}.json", res)
    return {"summary": res["summary"], "path": path}


@register_job("eval_policy")
def eval_policy_job(payload: dict[str, Any]) -> dict[str, Any]:
    report = eval_policy(payload["model"], int(payload["level"]), int(payload["n_episodes"]),
                         payload.get("client", "openai"), payload.get("out_dir", "evals"),
                         payload.get("baselines", False), payload.get("split", "eval"), payload.get("visual"),
                         **payload.get("client_kwargs", {}))
    return report
