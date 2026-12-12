#!/usr/bin/env python3
"""Collect Offline GRPO groups for the optical black-box from a policy served on an OpenAI-compatible endpoint.

Every episode runs through ``benchmark_optics.run_episode``, the harness the eval uses. Two kinds of group come out,
each a shared prompt with single-reply completions, so the loss never covers a simulator's output:

- ``first_move``: the opening prompt of one box, and the first reply of each of its ``group_size`` episodes, rewarded
  with that episode's grade.
- ``answer``: one episode's measurement history ending in the forced-answer turn, and ``answer_samples`` diagnoses
  sampled from it, each rewarded with its own grade.

    python3 scripts/environments/collect_optics_grpo.py --dataset train.jsonl --base_url http://127.0.0.1:8000/v1 \\
        --output_dir runs/optics/grpo1/round1
"""

import argparse
import concurrent.futures
import json
import pathlib
import sys
import threading
from typing import Any

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import benchmark_optics as bench  # noqa: E402

_TOOLS = [{"type": "function", "function": tool} for tool in bench._TOOLS_CANONICAL]
# A JSON string, so the dataset loader keeps the schemas as written rather than unioning their keys.
_TOOLS_FIELD = json.dumps(_TOOLS)


def _tool_calls(raw: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    """A reply's tool calls as the chat template takes them: vLLM decodes the arguments before it renders a turn."""
    calls = []
    for tc in raw or []:
        fn = tc.get("function") or {}
        args = fn.get("arguments", "{}")
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                args = {"_unparsed_arguments": args}
        calls.append({"type": "function", "id": tc.get("id", "call_0"), "function": {"name": fn.get("name", ""),
                                                                                     "arguments": args}})
    return calls


def _training_message(message: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {"role": message["role"], "content": message.get("content") or ""}
    reasoning = message.get("reasoning_content") or message.get("reasoning")
    if message["role"] == "assistant" and reasoning:
        out["reasoning_content"] = reasoning
    if message.get("tool_calls"):
        out["tool_calls"] = _tool_calls(message["tool_calls"])
    if message.get("tool_call_id"):
        out["tool_call_id"] = message["tool_call_id"]
    return out


def _first_move_group(box: dict[str, Any], episodes: list[dict[str, Any]], effort: str,
                      max_row_tokens: int) -> dict[str, Any] | None:
    completions, rewards = [], []
    for ep in episodes:
        turn = ep["trace"][0] if ep.get("trace") else None
        if turn is None or "raw_message" not in turn:
            continue
        usage = turn.get("usage") or {}
        if usage.get("prompt_tokens", 0) + usage.get("completion_tokens", 0) > max_row_tokens:
            continue
        completions.append([_training_message({"role": "assistant", **turn["raw_message"]})])
        rewards.append(float(ep["scores"]["total"]))
    if len(completions) < 2:
        return None
    prompt = [_training_message(m) for m in episodes[0]["messages"][:2]]
    return {"prompt": prompt, "completions": completions, "rewards": rewards, "tools": _TOOLS_FIELD,
            "reasoning_effort": effort, "group_id": f"{box['id']}/first_move", "kind": "first_move"}


def _answer_group(box: dict[str, Any], ep: dict[str, Any], k: int, args: argparse.Namespace,
                  base_url: str) -> dict[str, Any] | None:
    """Sample ``k`` forced diagnoses from the episode's final history and grade each."""
    if not ep.get("forced_submit") or ep.get("error"):
        return None
    history = ep["messages"][:-1]  # the trailing message is the prefilled answer opening
    payload = {
        "model": args.model, "messages": history + [{"role": "assistant", "content": bench._FORCED_SUBMIT_PREFIX}],
        "tools": _TOOLS, "temperature": args.temperature, "max_tokens": bench._FORCED_SUBMIT_MAX_TOKENS, "n": k,
        "continue_final_message": True, "add_generation_prompt": False,
        "chat_template_kwargs": {"reasoning_effort": args.effort},
    }
    resp = bench._http_post_json(base_url.rstrip("/") + "/chat/completions", {}, payload, timeout=900)
    prompt_tokens = (resp.get("usage") or {}).get("prompt_tokens", 0)
    if prompt_tokens + bench._FORCED_SUBMIT_MAX_TOKENS > args.max_row_tokens:
        return None
    spec = bench.OpticalBlackBoxSpec.from_dict(box["box_spec"])
    completions, rewards = [], []
    for choice in resp.get("choices") or []:
        msg = choice.get("message") or {}
        text = bench._FORCED_SUBMIT_PREFIX + (msg.get("content") or msg.get("reasoning_content")
                                              or msg.get("reasoning") or "")
        completions.append([{"role": "assistant", "content": text}])
        rewards.append(float(bench.grade_hypothesis(spec, bench._extract_json_dict(text)).total_score))
    if len(completions) < 2:
        return None
    return {"prompt": [_training_message(m) for m in history], "completions": completions, "rewards": rewards,
            "tools": _TOOLS_FIELD, "reasoning_effort": args.effort, "group_id": f"{box['id']}/{ep['episode']}/answer",
            "kind": "answer"}


def _read_jsonl(path: pathlib.Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--dataset", type=pathlib.Path, required=True, help="Train-split boxes (generate_optics_dataset)")
    parser.add_argument("--base_url", required=True)
    parser.add_argument("--model", default="policy")
    parser.add_argument("--output_dir", type=pathlib.Path, required=True)
    parser.add_argument("--group_size", type=int, default=4, help="Episodes per box")
    parser.add_argument("--answer_samples", type=int, default=4, help="Diagnoses sampled per episode history")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--max_tokens", type=int, default=8192)
    parser.add_argument("--max_turns", type=int, default=24)
    parser.add_argument("--effort", default="medium", help="Chat-template reasoning_effort, as the eval sends it")
    parser.add_argument("--concurrency", type=int, default=32)
    parser.add_argument("--max_row_tokens", type=int, default=12000,
                        help="Drop a completion whose prompt and reply exceed this many tokens (one-H200 memory)")
    args = parser.parse_args()

    boxes = {row["id"]: row for row in _read_jsonl(args.dataset)}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    episodes_path = args.output_dir / "episodes.jsonl"
    episodes = _read_jsonl(episodes_path)
    done = {(ep["id"], ep["episode"]) for ep in episodes}
    todo = [(box_id, g) for box_id in boxes for g in range(args.group_size) if (box_id, g) not in done]
    print(f"{len(done)} episodes on disk, {len(todo)} to run", flush=True)

    lock = threading.Lock()

    def play(item: tuple[str, int]) -> dict[str, Any]:
        box_id, g = item
        ep = bench.run_episode(boxes[box_id], "openai", args.model, "", args.base_url, args.temperature,
                               args.max_tokens, args.max_turns, thinking_level=args.effort,
                               episode_timeout_s=3600, per_turn_timeout_s=900, record_messages=True)
        ep["episode"] = g
        with lock, episodes_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(ep) + "\n")
        return ep

    with concurrent.futures.ThreadPoolExecutor(max(1, args.concurrency)) as pool:
        for ep in pool.map(play, todo):
            episodes.append(ep)
            totals = [e["scores"]["total"] for e in episodes]
            print(f"[{len(episodes)}/{len(boxes) * args.group_size}] {ep['id']}#{ep['episode']} "
                  f"total={ep['scores']['total']:.3f} shots={ep['shots_used']} "
                  f"end={'forced' if ep.get('forced_submit') else 'self' if ep['submitted'] else 'none'} | "
                  f"mean={np.mean(totals):.3f}", flush=True)

    by_box: dict[str, list[dict[str, Any]]] = {}
    for ep in episodes:
        by_box.setdefault(ep["id"], []).append(ep)
    groups = [g for box_id, eps in by_box.items()
              if (g := _first_move_group(boxes[box_id], eps, args.effort, args.max_row_tokens)) is not None]
    n_first = len(groups)

    with concurrent.futures.ThreadPoolExecutor(max(1, args.concurrency)) as pool:
        answers = list(pool.map(lambda ep: _answer_group(boxes[ep["id"]], ep, args.answer_samples, args,
                                                         args.base_url), episodes))
    groups += [g for g in answers if g is not None]

    with (args.output_dir / "offline_grpo.jsonl").open("w", encoding="utf-8") as fh:
        for group in groups:
            fh.write(json.dumps(group) + "\n")
    informative = [g for g in groups if max(g["rewards"]) > min(g["rewards"])]
    answer_rewards = [r for g in groups if g["kind"] == "answer" for r in g["rewards"]]
    summary = {
        "n_boxes": len(by_box), "n_episodes": len(episodes),
        "episode_mean": round(float(np.mean([e["scores"]["total"] for e in episodes])), 4),
        "self_submitted": sum(bool(e["submitted"]) and not e.get("forced_submit") for e in episodes),
        "first_move_groups": n_first, "answer_groups": len(groups) - n_first,
        "answer_sample_mean": round(float(np.mean(answer_rewards)), 4) if answer_rewards else None,
        "informative_groups": len(informative),
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
