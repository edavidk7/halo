"""Convert lensenv episodes and rollouts into Halo's SFT, Offline GRPO, and DPO/SMPO JSONL schemas.

Pure Python (no JAX or torch imports). Enforces Halo's dataset contracts:
- SFT / SFT-VLM: `{"prompt": [{"role", "content"}, ...]}` where image parts use `{"type": "image", "image": ...}`
  (never OpenAI's `image_url`), and text-only turns keep plain string `content`.
- Offline GRPO: `{"prompt": [...], "completions": [[{"role": "assistant", "content": str}], ...], "rewards": [...]}`
  with images permitted only in `prompt`, never in `completions`, and finite rewards.
- Preference (DPO / SMPO): `{"prompt": [...], "chosen": [...], "rejected": [...]}`.
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

from lensenv.agent_prompt import content_parts, system_prompt, trim_images


def _save_data_uri_png(data_uri: str, image_dir: Path, prefix: str) -> str:
    b64 = data_uri.split(",", 1)[1] if "," in data_uri else data_uri
    raw = base64.b64decode(b64)
    digest = hashlib.sha1(raw).hexdigest()[:12]
    image_dir.mkdir(parents=True, exist_ok=True)
    path = image_dir / f"{prefix}_{digest}.png"
    if not path.exists():
        path.write_bytes(raw)
    return str(path.resolve())


def _convert_image_part(part: dict[str, Any], image_dir: Path | None, prefix: str) -> dict[str, Any]:
    if part.get("type") == "image" and "image" in part:
        val = part["image"]
        if image_dir is not None and isinstance(val, str) and val.startswith("data:"):
            val = _save_data_uri_png(val, image_dir, prefix)
        return {"type": "image", "image": val}
    if part.get("type") == "image_url":
        url = part["image_url"]["url"]
        if image_dir is not None and url.startswith("data:"):
            return {"type": "image", "image": _save_data_uri_png(url, image_dir, prefix)}
        return {"type": "image", "image": url}
    raise ValueError(f"unsupported image content part: {part.get('type')!r}")


def openai_to_halo_messages(
    messages: list[dict[str, Any]],
    *,
    image_dir: Path | None = None,
    image_prefix: str = "lens",
    strip_images: bool = False,
    max_images: int | None = None,
) -> list[dict[str, Any]]:
    """Convert OpenAI-format chat messages to Halo's message schema.

    Replaces `{"type": "image_url", ...}` with `{"type": "image", "image": ...}`, writes PNG files when
    `image_dir` is given, and collapses text-only part lists to plain strings.
    """
    src = trim_images(messages, max_images) if max_images is not None else messages
    out: list[dict[str, Any]] = []
    for idx, msg in enumerate(src):
        role = msg["role"]
        content = msg["content"]
        if isinstance(content, str):
            out.append({"role": role, "content": content})
            continue
        if not isinstance(content, list):
            raise ValueError(f"message {idx} has unexpected content type {type(content).__name__}")
        parts: list[dict[str, Any]] = []
        has_image = False
        for p_idx, part in enumerate(content):
            ptype = part.get("type")
            if ptype == "text":
                parts.append({"type": "text", "text": str(part["text"])})
            elif ptype in ("image_url", "image"):
                if strip_images:
                    continue
                parts.append(_convert_image_part(part, image_dir, f"{image_prefix}_m{idx}_p{p_idx}"))
                has_image = True
            else:
                raise ValueError(f"unsupported content part type {ptype!r} in message {idx}")
        if not has_image:
            out.append({"role": role, "content": "\n".join(p["text"] for p in parts)})
        else:
            out.append({"role": role, "content": parts})
    return out


def has_image_parts(messages: list[dict[str, Any]]) -> bool:
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, list) and any(p.get("type") in ("image", "image_url") for p in content):
            return True
    return False


def format_action_reply(action: dict[str, Any], rationale: str | None = None) -> str:
    """Format a structured tool action as an assistant reply matching `agent_prompt.parse_action`."""
    block = f"```json\n{json.dumps(action)}\n```"
    return f"{rationale.strip()}\n\n{block}" if rationale else block


def baseline_demo_to_sft_row(
    demo: dict[str, Any],
    *,
    image_dir: Path | None = None,
    max_images: int = 8,
    strip_images: bool = False,
) -> dict[str, Any]:
    """Convert a `baseline_demo` job result into a multi-turn Halo SFT row (`prompt` column)."""
    obs = demo["observation"]
    briefing = demo.get("briefing") or system_prompt(obs)
    turns = demo["turns"]
    if not turns:
        raise ValueError("baseline_demo has no turns to export")
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": briefing},
        {"role": "user", "content": content_parts("Observation:", obs)},
    ]
    for idx, turn in enumerate(turns):
        messages.append({"role": "assistant", "content": format_action_reply(turn["action"])})
        if idx < len(turns) - 1:
            result = turn["result"]
            header = "Tool result:" if result.get("ok") else "Tool error (fix and retry):"
            messages.append({"role": "user", "content": content_parts(header, result)})

    record = demo.get("record", {})
    prefix = f"demo_l{obs.get('level', 0)}_s{record.get('seed', 0)}"
    halo_msgs = openai_to_halo_messages(
        messages,
        image_dir=image_dir,
        image_prefix=prefix,
        strip_images=strip_images,
        max_images=max_images,
    )
    return {
        "prompt": halo_msgs,
        "score": float(record.get("score", 0.0)),
        "level": int(record.get("level", obs.get("level", 0))),
        "seed": record.get("seed"),
        "policy": record.get("policy", "baseline"),
    }


def rollout_to_sft_row(
    rollout: dict[str, Any],
    *,
    image_dir: Path | None = None,
    max_images: int = 8,
    strip_images: bool = False,
) -> dict[str, Any]:
    """Convert a recorded LLM rollout into a Halo SFT row ending on the last assistant turn."""
    messages = list(rollout["messages"])
    while messages and messages[-1]["role"] != "assistant":
        messages.pop()
    if not any(m["role"] == "assistant" for m in messages):
        raise ValueError("rollout contains no assistant turn")
    prefix = f"rollout_l{rollout.get('level', 0)}_s{rollout.get('seed', 0)}"
    halo_msgs = openai_to_halo_messages(
        messages,
        image_dir=image_dir,
        image_prefix=prefix,
        strip_images=strip_images,
        max_images=max_images,
    )
    return {
        "prompt": halo_msgs,
        "score": float(rollout["reward"]),
        "level": int(rollout.get("level", 0)),
        "seed": rollout.get("seed"),
    }


def _extract_group_items(rollouts: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Group candidate single-step completions that share an identical conversation prefix.

    Accepts either:
    - Decision-step items already carrying `group_id`, `prompt_messages`, `completion_text`, `reward`; or
    - Full multi-turn rollouts carrying `level`, `seed`, `messages`, `reward` (grouped at turn 0, where all
      rollouts for the same `(level, seed)` share the exact initial observation prompt).
    """
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in rollouts:
        if "prompt_messages" in item and "completion_text" in item:
            gid = str(item.get("group_id", f"l{item.get('level')}_s{item.get('seed')}_t{item.get('turn', 0)}"))
            groups[gid].append({
                "prompt_messages": item["prompt_messages"],
                "completion_text": str(item["completion_text"]),
                "reward": float(item["reward"]),
                "level": item.get("level"),
                "seed": item.get("seed"),
                "turn": item.get("turn", 0),
            })
            continue
        msgs = item.get("messages") or []
        first_asst = next((i for i, m in enumerate(msgs) if m["role"] == "assistant"), None)
        if first_asst is None:
            continue
        gid = str(item.get("group_id", f"l{item.get('level')}_s{item.get('seed')}_t0"))
        reply = msgs[first_asst]["content"]
        if not isinstance(reply, str):
            reply = "\n".join(p["text"] for p in reply if p.get("type") == "text")
        groups[gid].append({
            "prompt_messages": msgs[:first_asst],
            "completion_text": reply,
            "reward": float(item["reward"]),
            "level": item.get("level"),
            "seed": item.get("seed"),
            "turn": 0,
        })
    return groups


def rollouts_to_offline_grpo_rows(
    rollouts: list[dict[str, Any]],
    *,
    image_dir: Path | None = None,
    max_images: int = 8,
    strip_images: bool = False,
    min_group_size: int = 2,
    drop_ties: bool = True,
) -> list[dict[str, Any]]:
    """Convert grouped rollouts into Halo Offline GRPO rows (`prompt`, `completions`, `rewards`)."""
    groups = _extract_group_items(rollouts)
    rows: list[dict[str, Any]] = []
    for gid, items in groups.items():
        if len(items) < min_group_size:
            continue
        rewards = [float(it["reward"]) for it in items]
        if not all(math.isfinite(r) for r in rewards):
            raise ValueError(f"group {gid!r} contains a non-finite reward: {rewards}")
        if drop_ties and max(rewards) == min(rewards):
            continue
        prompt_msgs = openai_to_halo_messages(
            items[0]["prompt_messages"],
            image_dir=image_dir,
            image_prefix=f"grpo_{gid}",
            strip_images=strip_images,
            max_images=max_images,
        )
        completions = [[{"role": "assistant", "content": it["completion_text"]}] for it in items]
        if any(has_image_parts(c) for c in completions):
            raise ValueError(f"group {gid!r} placed an image part inside completions (refused by Halo Offline GRPO)")
        rows.append({
            "prompt": prompt_msgs,
            "completions": completions,
            "rewards": rewards,
            "group_id": gid,
            "level": items[0]["level"],
            "seed": items[0]["seed"],
            "turn": items[0]["turn"],
        })
    return rows


def rollouts_to_preference_rows(
    rollouts: list[dict[str, Any]],
    *,
    image_dir: Path | None = None,
    max_images: int = 8,
    strip_images: bool = False,
    min_score_gap: float = 0.05,
) -> list[dict[str, Any]]:
    """Pair the highest- and lowest-scoring completions in each group for Halo DPO / SMPO."""
    groups = _extract_group_items(rollouts)
    rows: list[dict[str, Any]] = []
    for gid, items in groups.items():
        if len(items) < 2:
            continue
        ranked = sorted(items, key=lambda x: float(x["reward"]))
        worst, best = ranked[0], ranked[-1]
        gap = float(best["reward"]) - float(worst["reward"])
        if gap < min_score_gap or best["completion_text"] == worst["completion_text"]:
            continue
        prompt_msgs = openai_to_halo_messages(
            best["prompt_messages"],
            image_dir=image_dir,
            image_prefix=f"pref_{gid}",
            strip_images=strip_images,
            max_images=max_images,
        )
        rows.append({
            "prompt": prompt_msgs,
            "chosen": [{"role": "assistant", "content": best["completion_text"]}],
            "rejected": [{"role": "assistant", "content": worst["completion_text"]}],
            "chosen_score": float(best["reward"]),
            "rejected_score": float(worst["reward"]),
            "group_id": gid,
        })
    return rows


def write_jsonl(rows: list[dict[str, Any]], path: str | Path) -> Path:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    return dest


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]
