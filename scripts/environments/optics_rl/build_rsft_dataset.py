#!/usr/bin/env python3
"""Build per-turn rejection-sampled SFT JSONL from collected `rft_episodes.jsonl` files."""

from __future__ import annotations

import argparse
import gzip
import json
import pathlib
import statistics
from collections import Counter, defaultdict
from typing import Any


def _strip_prior_reasoning(msg: dict[str, Any]) -> dict[str, Any]:
    """Match inference-time `_history_message`: strip `reasoning_content` from prior assistant turns."""
    if msg.get("role") != "assistant":
        return msg
    out: dict[str, Any] = {"role": "assistant", "content": msg.get("content") or ""}
    if msg.get("tool_calls"):
        out["tool_calls"] = msg["tool_calls"]
    return out


def _is_valid_target_assistant_turn(msg: dict[str, Any]) -> bool:
    """Keep assistant turns that emit valid tool calls (or non-empty JSON content) without empty stalls."""
    if msg.get("role") != "assistant":
        return False
    tcs = msg.get("tool_calls") or []
    if tcs:
        return True
    content = (msg.get("content") or "").strip()
    return "{" in content and "}" in content


def build_rsft_rows(
    episodes: list[dict[str, Any]],
    *,
    min_score: float = 0.30,
    max_turn_reasoning: int = 3850,
    max_per_box: int = 2,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Filter high-scoring self-submitted episodes and expand them into per-turn SFT training rows."""
    candidates: list[dict[str, Any]] = []
    reject_counts: Counter[str] = Counter()

    for ep in episodes:
        if not ep.get("self_submitted") or ep.get("forced_submit"):
            reject_counts["not_self_submitted"] += 1
            continue
        if ep.get("error") is not None or ep.get("timed_out"):
            reject_counts["error_or_timeout"] += 1
            continue
        if not ep.get("all_calls_valid", True):
            reject_counts["invalid_tool_call"] += 1
            continue
        if float(ep.get("total_score", 0.0)) < min_score:
            reject_counts["below_min_score"] += 1
            continue
        msgs = ep.get("messages") or []
        if len(msgs) < 3:
            reject_counts["too_short"] += 1
            continue
        candidates.append(ep)

    by_box: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for ep in candidates:
        by_box[str(ep.get("box_id"))].append(ep)

    selected_eps: list[dict[str, Any]] = []
    for box_id in sorted(by_box):
        ranked = sorted(
            by_box[box_id],
            key=lambda e: (
                float(e.get("total_score", 0.0)),
                -int(e.get("shots_used", 0)),
                -int(e.get("max_turn_reasoning_tokens", 0)),
            ),
            reverse=True,
        )
        selected_eps.extend(ranked[:max_per_box])

    sft_rows: list[dict[str, Any]] = []
    skipped_nudge_turns = 0
    skipped_capped_turns = 0

    for ep in selected_eps:
        msgs: list[dict[str, Any]] = ep["messages"]
        tools = ep["tools"]
        reasoning_tokens = ep["turn_reasoning_tokens"]
        turn_idx = 0
        assistant_idx = -1
        for idx, msg in enumerate(msgs):
            if msg.get("role") != "assistant":
                continue
            assistant_idx += 1
            # A turn whose thinking hit the budget was cut mid-thought; its siblings in the episode stay usable.
            if reasoning_tokens[assistant_idx] > max_turn_reasoning:
                skipped_capped_turns += 1
                continue
            if not _is_valid_target_assistant_turn(msg):
                skipped_nudge_turns += 1
                continue
            # Also skip if followed immediately by a nudge user message (meaning no valid action was parsed).
            if idx + 1 < len(msgs) and msgs[idx + 1].get("role") == "user":
                skipped_nudge_turns += 1
                continue
            prefix = [_strip_prior_reasoning(m) for m in msgs[:idx]]
            sft_rows.append(
                {
                    "messages": [*prefix, msg],
                    "tools": tools,
                    "box_id": ep.get("box_id"),
                    "difficulty": ep.get("difficulty"),
                    "rollout_idx": ep.get("rollout_idx"),
                    "turn": turn_idx,
                    "episode_score": ep.get("total_score"),
                }
            )
            turn_idx += 1

    stats = {
        "total_input_episodes": len(episodes),
        "candidates_passing_filters": len(candidates),
        "selected_episodes": len(selected_eps),
        "unique_boxes_covered": len(by_box),
        "selected_mean_score": round(statistics.mean(e["total_score"] for e in selected_eps), 4) if selected_eps else 0.0,
        "selected_min_score": round(min(e["total_score"] for e in selected_eps), 4) if selected_eps else 0.0,
        "selected_max_score": round(max(e["total_score"] for e in selected_eps), 4) if selected_eps else 0.0,
        "selected_mean_shots": round(statistics.mean(e["shots_used"] for e in selected_eps), 2) if selected_eps else 0.0,
        "selected_mean_max_reasoning": (
            round(statistics.mean(e["max_turn_reasoning_tokens"] for e in selected_eps), 1) if selected_eps else 0.0
        ),
        "difficulty_counts": dict(Counter(e.get("difficulty") for e in selected_eps)),
        "sft_rows": len(sft_rows),
        "skipped_nudge_turns": skipped_nudge_turns,
        "skipped_capped_turns": skipped_capped_turns,
        "reject_counts": dict(reject_counts),
    }
    return sft_rows, stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Filter RFT episodes and build per-turn SFT JSONL.")
    parser.add_argument("--input", type=pathlib.Path, nargs="+", required=True)
    parser.add_argument("--output", type=pathlib.Path, required=True)
    parser.add_argument("--min-score", type=float, default=0.30)
    parser.add_argument("--max-turn-reasoning", type=int, default=3850)
    parser.add_argument("--max-per-box", type=int, default=2)
    args = parser.parse_args()

    episodes: list[dict[str, Any]] = []
    for p in args.input:
        text = gzip.decompress(p.read_bytes()).decode("utf-8") if p.suffix == ".gz" else p.read_text(encoding="utf-8")
        for line in text.splitlines():
            if line.strip():
                episodes.append(json.loads(line))

    sft_rows, stats = build_rsft_rows(
        episodes,
        min_score=args.min_score,
        max_turn_reasoning=args.max_turn_reasoning,
        max_per_box=args.max_per_box,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(r) + "\n" for r in sft_rows), encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
