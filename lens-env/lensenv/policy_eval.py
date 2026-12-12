"""Run an LLM through the environment and report its reward beside the scripted baselines, by category.

Each episode is logged as one JSONL line: observation, every reply, tool call and result, budget, claims and
score components. PNGs the model saw are written next to the log and referenced by path.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

from lensenv.agent_prompt import (
    content_parts,
    history_reply,
    parse_action,
    system_prompt,
    text_only,
    trim_images,
)
from lensenv.baselines import episode_record, run_baselines, summarize
from lensenv.episodes import is_detectable
from lensenv.levels import get_config
from lensenv.llm_clients import ChatClient, build_client
from lensenv.plots import save_png
from lensenv.session import EpisodeSession
from lensenv.tasks import build_task
from lensenv.truth import episode_truths

MAX_IMAGES_IN_CONTEXT = 8
MAX_ERROR_STREAK = 3


def _save_images(payload: Any, folder: Path, prefix: str) -> list[str]:
    paths = []
    if isinstance(payload, dict):
        for k, v in payload.items():
            if k.endswith("png") and isinstance(v, str):
                name = f"{prefix}_{k}_{hashlib.sha1(v.encode()).hexdigest()[:8]}.png"
                save_png(v, folder / name)
                paths.append(str(folder / name))
            else:
                paths += _save_images(v, folder, prefix)
    return paths


def run_llm_episode(session: EpisodeSession, client: ChatClient, image_dir: Path | None = None,
                    max_images: int = MAX_IMAGES_IN_CONTEXT) -> dict[str, Any]:
    obs = session.observation()
    log: dict[str, Any] = {"observation": text_only(obs), "turns": []}
    if image_dir is not None:
        log["observation_images"] = _save_images(obs, image_dir, "obs")
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt(obs)},
        {"role": "user", "content": content_parts("Observation:", obs)},
    ]
    errors_in_a_row = 0
    while not session.done:
        t0 = time.perf_counter()
        reply = client.complete(trim_images(messages, max_images))
        latency = time.perf_counter() - t0
        entry: dict[str, Any] = {"turn": session.turns + 1, "reply": reply, "latency_s": round(latency, 2)}
        try:
            action = parse_action(reply)
        except ValueError as err:
            action = None
            result = session.count_invalid_reply(str(err))
        else:
            result = session.call(action)
        messages.append({"role": "assistant", "content": history_reply(action)})
        errors_in_a_row = errors_in_a_row + 1 if not result.get("ok") else 0
        entry.update(action=action, result=text_only(result), budget_remaining=session.budget.remaining)
        if image_dir is not None:
            entry["images"] = _save_images(result, image_dir, f"turn{entry['turn']}")
        log["turns"].append(entry)
        if session.done:
            break
        header = "Tool result:" if result.get("ok") else "Tool error (fix and retry):"
        messages.append({"role": "user", "content": content_parts(header, result)})
        if errors_in_a_row >= MAX_ERROR_STREAK:
            messages[-1]["content"].insert(0, {"type": "text", "text": "Several errors in a row: re-read the "
                                                                       "tool format and the error messages."})
    return log


def eval_policy(model: str, level: int, n_episodes: int, client: str = "openai", out_dir: str | Path = "evals",
                baselines: bool | str = False, split: str = "eval", visual: bool | None = None,
                **client_kwargs: Any) -> dict[str, Any]:
    """Run `model` on `n_episodes` eval episodes of `level` and report mean reward by category.

    `baselines` True runs the scripted baselines on the same episodes; a path loads a run_baselines JSON. `visual`
    None keeps the config's observation.visual; the report and log directory name the modality.
    """
    chat = build_client(client, model, **client_kwargs)
    visual = get_config().observation["visual"] if visual is None else visual
    out = Path(out_dir) / f"{model.replace('/', '_')}_level{level}_{'visual' if visual else 'text'}"
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / "episodes.jsonl"
    records = []
    with log_path.open("w") as fh:
        for k, truth in enumerate(episode_truths(level, n_episodes, split, accept=is_detectable)):
            session = EpisodeSession(build_task(truth), visual)
            log = run_llm_episode(session, chat, out / "images" / f"ep{k:03d}")
            result = session.forfeit()
            rec = episode_record(session, result, model)
            fh.write(json.dumps({**log, **rec, "model": model, "client": client}) + "\n")
            fh.flush()
            records.append(rec)
    report: dict[str, Any] = {"model": model, "level": level, "n_episodes": n_episodes, "visual": visual,
                              "log": str(log_path),
                              "policy": summarize(records, level)[model]}
    if baselines is True:
        report["baselines"] = run_baselines(level, n_episodes, split)["summary"]
    elif isinstance(baselines, str):
        report["baselines"] = json.loads(Path(baselines).read_text())["summary"]
    report["table"] = comparison_table(report)
    (out / "report.json").write_text(json.dumps(report, indent=1))
    return report


def comparison_table(report: dict[str, Any]) -> str:
    rows = {report["model"]: report["policy"]}
    rows.update({k: v for k, v in report.get("baselines", {}).items() if k != "trainable"})
    cats = sorted(next(iter(rows.values()))["by_category"])
    header = "| policy | mean reward | stderr | claims | " + " | ".join(cats) + " |"
    lines = [header, "|" + "---|" * (4 + len(cats))]
    for name, s in rows.items():
        by = " | ".join("-" if s["by_category"][c] is None else f"{s['by_category'][c]:.2f}" for c in cats)
        lines.append(f"| {name} | {s['mean_score']:.3f} | {s['stderr']:.3f} | {s['claim_accuracy']:.2f} | {by} |")
    return "\n".join(lines)
