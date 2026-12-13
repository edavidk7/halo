#!/usr/bin/env python3
"""Collect grouped multi-turn decision-fork rollouts on 3D Optical Black-Box for Halo Offline GRPO.

Talks to a running OpenAI-compatible vLLM server serving Inkling-2-Mini (or a merged `_vllm` checkpoint),
plays anchor episodes + turn-forked completions using the exact optics simulator/grader, assigns globally
unique `tool_call_id`s, validates chat-template prefix invariants and token budgets, filters degenerate
groups, and writes `offline_grpo.jsonl` ready for `scripts/training/grpo/offline.py`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import copy
import json
import math
import pathlib
import statistics
import sys
import time
import types
from collections import Counter
from typing import Any

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
try:
    import torch  # noqa: F401
except ModuleNotFoundError:
    for _mod_name, _rel in (
        ("halo", "halo"),
        ("halo.environments", "halo/environments"),
        ("halo.environments.tasks", "halo/environments/tasks"),
    ):
        if _mod_name not in sys.modules:
            _pkg = types.ModuleType(_mod_name)
            _pkg.__path__ = [str(_REPO_ROOT / _rel)]
            sys.modules[_mod_name] = _pkg

from halo.environments.tasks.optics.elements import OpticalBlackBoxSpec  # noqa: E402
from halo.environments.tasks.optics.grading import grade_hypothesis  # noqa: E402
from halo.environments.tasks.optics.simulator import build_noise_rng  # noqa: E402
from scripts.environments.benchmark_optics import (  # noqa: E402
    _FORCED_SUBMIT_MAX_TOKENS,
    _FORCED_SUBMIT_MESSAGE,
    _FORCED_SUBMIT_PREFIX,
    _SYSTEM_PROMPT,
    _TOOLS_CANONICAL,
    _call_openai,
    _execute_tool,
    _extract_json_dict,
    _history_message,
)

DEFAULT_MODEL_PATH = "thinkingmachines/Inkling-2-Mini"
_TOOLS_OPENAI = [{"type": "function", "function": t} for t in _TOOLS_CANONICAL]
_TOOLS_JSON_STR = json.dumps(_TOOLS_OPENAI)


def compute_reward(
    *,
    submitted: bool,
    forced_submit: bool,
    total_score: float,
    reward_mode: str = "original",
    empty_no_action: bool = False,
    empty_turn_penalty: float = -0.25,
) -> float:
    """Compute trajectory reward under `original`, `shaped` (stronger self-submit bonus) or `score` (the score alone).

    `score` pays forced and self submissions alike, so a group's advantage follows answer quality, not how it ended.
    """
    if empty_no_action:
        return float(empty_turn_penalty)
    if reward_mode == "score":
        return float(total_score) if submitted else 0.0
    if reward_mode == "shaped":
        if submitted and not forced_submit:
            return 0.80 * float(total_score) + 0.40
        if forced_submit and submitted:
            return 0.25 * float(total_score)
        return 0.0
    if submitted and not forced_submit:
        return 0.75 * float(total_score) + 0.25
    if forced_submit and submitted:
        return 0.50 * float(total_score)
    return 0.0


def _parse_args_dict(raw_args: Any) -> tuple[dict[str, Any], bool]:
    """Parse tool call arguments into a dict; return (parsed_dict, is_valid_json_object)."""
    if isinstance(raw_args, dict):
        if "_unparsed_arguments" in raw_args:
            return raw_args, False
        return raw_args, True
    if isinstance(raw_args, str):
        text = raw_args.strip()
        if not text:
            return {}, True
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            return {"_unparsed_arguments": raw_args}, False
        if isinstance(parsed, dict) and "_unparsed_arguments" not in parsed:
            return parsed, True
        return {"_unparsed_arguments": raw_args}, False
    return {"_unparsed_arguments": str(raw_args)}, False


def _rewrite_assistant_message(
    raw_msg: dict[str, Any],
    *,
    id_prefix: str,
) -> tuple[dict[str, Any], list[dict[str, Any]], bool]:
    """Normalize a vLLM assistant message with globally unique `tool_call_id`s and wire-form JSON arguments."""
    reasoning = raw_msg.get("reasoning_content") or raw_msg.get("reasoning") or ""
    content = (raw_msg.get("content") or "").strip()
    raw_calls = raw_msg.get("tool_calls") or []

    stored_calls: list[dict[str, Any]] = []
    exec_calls: list[dict[str, Any]] = []
    all_valid = True

    for idx, tc in enumerate(raw_calls):
        fn = tc.get("function") or {}
        name = str(fn.get("name") or "")
        if not name:
            all_valid = False
        parsed_args, valid = _parse_args_dict(fn.get("arguments", "{}"))
        if not valid:
            all_valid = False
        uid = f"{id_prefix}_{idx}"
        wire_args = json.dumps(parsed_args, separators=(",", ":")) if valid else str(fn.get("arguments", ""))
        stored_calls.append({"id": uid, "type": "function", "function": {"name": name, "arguments": wire_args}})
        exec_calls.append({"id": uid, "name": name, "arguments": parsed_args})

    trainable_msg: dict[str, Any] = {
        "role": "assistant",
        "content": content,
        "reasoning_content": str(reasoning),
        "tool_calls": stored_calls,
    }
    return trainable_msg, exec_calls, all_valid


def _conversation_for_template(messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], bool]:
    """Convert wire-form `arguments` strings into dicts (matching Halo's `resolve_template_conversation`)."""
    out: list[dict[str, Any]] = []
    for msg in messages:
        tool_calls = msg.get("tool_calls")
        if tool_calls:
            parsed_tcs: list[dict[str, Any]] = []
            for tc in tool_calls:
                fn = tc.get("function") or {}
                args_dict, valid = _parse_args_dict(fn.get("arguments", "{}"))
                if not valid:
                    return [], False
                parsed_tcs.append({**tc, "function": {**fn, "arguments": args_dict}})
            out.append({**msg, "tool_calls": parsed_tcs})
        else:
            out.append(msg)
    return out, True


def _has_unique_tool_ids(prompt_msgs: list[dict[str, Any]], completion_msgs: list[dict[str, Any]]) -> bool:
    """Verify every tool_call id in prompt+completion is globally unique and every tool message resolves cleanly."""
    seen_tc_ids: set[str] = set()
    prompt_tc_ids: set[str] = set()
    for msg in prompt_msgs:
        for tc in msg.get("tool_calls") or []:
            tid = tc.get("id")
            if not tid or tid in seen_tc_ids:
                return False
            seen_tc_ids.add(tid)
            prompt_tc_ids.add(tid)
        if msg.get("role") == "tool":
            tid = msg.get("tool_call_id")
            if not tid or tid not in prompt_tc_ids:
                return False
    for msg in completion_msgs:
        for tc in msg.get("tool_calls") or []:
            tid = tc.get("id")
            if not tid or tid in seen_tc_ids:
                return False
            seen_tc_ids.add(tid)
        if msg.get("role") == "tool":
            return False
    return True


def _render_and_count_tokens(
    tokenizer: Any,
    prompt_msgs: list[dict[str, Any]],
    completion_msgs: list[dict[str, Any]] | None = None,
) -> tuple[bool, int, int, str]:
    """Check `render_prompt_completions` prefix invariant and return (ok, prompt_tokens, comp_tokens, error)."""
    parsed_prompt, ok_p = _conversation_for_template(prompt_msgs)
    if not ok_p:
        return False, 0, 0, "invalid_tool_json_in_prompt"
    try:
        prompt_text = tokenizer.apply_chat_template(
            parsed_prompt, tokenize=False, add_generation_prompt=False, tools=_TOOLS_OPENAI
        )
    except Exception as exc:  # noqa: BLE001
        return False, 0, 0, f"template_prompt_error:{exc}"

    prompt_len = len(tokenizer(prompt_text, add_special_tokens=False)["input_ids"])
    if completion_msgs is None:
        return True, prompt_len, 0, ""

    parsed_comp, ok_c = _conversation_for_template(completion_msgs)
    if not ok_c:
        return False, prompt_len, 0, "invalid_tool_json_in_completion"
    try:
        full_text = tokenizer.apply_chat_template(
            parsed_prompt + parsed_comp, tokenize=False, add_generation_prompt=False, tools=_TOOLS_OPENAI
        )
    except Exception as exc:  # noqa: BLE001
        return False, prompt_len, 0, f"template_full_error:{exc}"

    if not full_text.startswith(prompt_text):
        return False, prompt_len, 0, "prefix_invariant_failed"

    comp_text = full_text[len(prompt_text) :]
    if not comp_text:
        return False, prompt_len, 0, "empty_completion_render"
    comp_len = len(tokenizer(comp_text, add_special_tokens=False)["input_ids"])
    return True, prompt_len, comp_len, ""


def _build_initial_messages(row: dict[str, Any], episode_timeout_s: float, per_turn_timeout_s: float) -> list[dict[str, Any]]:
    prompt_with_time = (
        row["prompt"]
        + f"\n\nTime limit: You have a strict wall-clock limit of {episode_timeout_s:.0f} seconds for this entire box "
        f"(and {per_turn_timeout_s:.0f} seconds per turn). Keep your reasoning concise, batch/plan measurements "
        f"efficiently, and call `submit_hypothesis` well before time runs out."
    )
    return [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user", "content": prompt_with_time},
    ]


def _run_trajectory(
    row: dict[str, Any],
    *,
    round_idx: int,
    box_idx: int,
    fork_tag: str,
    start_turn: int,
    init_messages: list[dict[str, Any]],
    init_shots_used: int,
    init_rng_state: dict[str, Any] | None,
    record_snapshots: bool,
    stop_on_invalid_first_turn: bool,
    model: str,
    api_key: str,
    base_url: str,
    temperature: float,
    max_tokens: int,
    max_turns: int,
    thinking_budget: int | None,
    reasoning_effort: str | None,
    episode_timeout_s: float,
    per_turn_timeout_s: float,
    reward_mode: str = "original",
    penalize_empty_turns: bool = False,
    empty_turn_penalty: float = -0.25,
    record_full_messages: bool = False,
) -> dict[str, Any]:
    """Run an anchor or forked continuation episode and return scores, reward, snapshots, and first completion."""
    t0 = time.monotonic()
    deadline = t0 + episode_timeout_s
    spec = OpticalBlackBoxSpec.from_dict(row["box_spec"])
    max_exp = int(row.get("max_experiments", 16))
    rng = build_noise_rng(spec)
    if init_rng_state is not None:
        rng.bit_generator.state = copy.deepcopy(init_rng_state)

    messages = copy.deepcopy(init_messages)
    trainable_messages = copy.deepcopy(init_messages) if record_full_messages else None
    shots_used = init_shots_used
    submission: dict[str, Any] | None = None
    error_msg: str | None = None
    timed_out = False
    nudges_left = 2

    snapshots: list[dict[str, Any]] = []
    first_completion: dict[str, Any] | None = None
    first_turn_valid = True
    first_turn_has_action = True
    first_turn_empty_no_action = False
    all_calls_valid = True
    turn_reasoning_tokens: list[int] = []
    turns_taken = 0

    for turn in range(start_turn, max_turns):
        if record_snapshots:
            snapshots.append(
                {
                    "turn": turn,
                    "messages": copy.deepcopy(messages),
                    "shots_used": shots_used,
                    "rng_state": copy.deepcopy(rng.bit_generator.state),
                    "last_role": messages[-1]["role"],
                }
            )

        remaining_s = deadline - time.monotonic()
        if remaining_s <= 0:
            timed_out = True
            error_msg = f"Episode wall-clock timeout ({episode_timeout_s:.0f}s) exceeded."
            break
        turn_timeout = min(per_turn_timeout_s, max(5.0, remaining_s))

        try:
            text, _, meta = _call_openai(
                model,
                api_key,
                base_url,
                messages,
                temperature,
                max_tokens,
                timeout=turn_timeout,
                thinking_budget=thinking_budget,
                reasoning_effort=reasoning_effort,
            )
        except Exception as exc:  # noqa: BLE001
            error_msg = str(exc)
            if first_completion is None:
                first_turn_valid = False
                first_turn_has_action = False
            break

        usage = meta.get("usage") or {}
        rt_val = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
        if isinstance(rt_val, int):
            turn_reasoning_tokens.append(rt_val)

        id_prefix = f"call_r{round_idx}_b{box_idx}_t{turn}_{fork_tag}"
        trainable_msg, exec_calls, calls_valid = _rewrite_assistant_message(meta["raw_message"], id_prefix=id_prefix)
        if not calls_valid:
            all_calls_valid = False
        has_output = bool(
            trainable_msg["content"] or trainable_msg["reasoning_content"] or trainable_msg["tool_calls"]
        )
        has_action = bool(exec_calls) or (_extract_json_dict(text) is not None)
        if first_completion is None:
            first_completion = trainable_msg
            first_turn_valid = calls_valid and has_output
            first_turn_has_action = has_action
            if stop_on_invalid_first_turn and not first_turn_valid:
                error_msg = "invalid_first_turn_output"
                break
            if stop_on_invalid_first_turn and penalize_empty_turns and not has_action:
                first_turn_empty_no_action = True
                turns_taken += 1
                break

        messages.append(_history_message(trainable_msg))
        if trainable_messages is not None:
            trainable_messages.append(trainable_msg)
        turns_taken += 1

        if not exec_calls:
            parsed = _extract_json_dict(text)
            if parsed is not None:
                submission = parsed
                break
            if nudges_left > 0:
                nudges_left -= 1
                nudge = (
                    "No tool call or JSON hypothesis was recorded on that turn. "
                    "Please call `fire_laser` for another measurement or call `submit_hypothesis` now with your complete JSON diagnosis."
                )
                messages.append({"role": "user", "content": nudge})
                if trainable_messages is not None:
                    trainable_messages.append({"role": "user", "content": nudge})
                continue
            break

        for tc in exec_calls:
            result_str, shots_used, maybe_sub = _execute_tool(
                tc["name"], tc["arguments"], spec, rng, shots_used, max_exp
            )
            if tc["name"] == "fire_laser":
                res_obj = json.loads(result_str)
                rem_after = max(0.0, deadline - time.monotonic())
                res_obj["budget"] = {
                    "shots_used": shots_used,
                    "shots_remaining": max(0, max_exp - shots_used),
                    "time_remaining_s": round(rem_after, 1),
                }
                if rem_after < max(20.0, 0.2 * episode_timeout_s) or shots_used >= max_exp:
                    res_obj["budget"]["warning"] = "Budget nearly exhausted — call submit_hypothesis now."
                result_str = json.dumps(res_obj)
            if maybe_sub is not None:
                submission = maybe_sub
            tool_msg = {"role": "tool", "tool_call_id": tc["id"], "content": result_str}
            messages.append(tool_msg)
            if trainable_messages is not None:
                trainable_messages.append(tool_msg)

        if submission is not None:
            break

    forced = False
    if submission is None and error_msg is None and not first_turn_empty_no_action:
        forced = True
        messages.append({"role": "user", "content": _FORCED_SUBMIT_MESSAGE})
        messages.append({"role": "assistant", "content": _FORCED_SUBMIT_PREFIX})
        try:
            text, _, meta = _call_openai(
                model,
                api_key,
                base_url,
                messages,
                temperature,
                _FORCED_SUBMIT_MAX_TOKENS,
                timeout=per_turn_timeout_s,
                continue_final_message=True,
            )
        except Exception as exc:  # noqa: BLE001
            error_msg = f"forced submit failed: {exc}"
        else:
            raw = meta["raw_message"]
            text = _FORCED_SUBMIT_PREFIX + (text or raw.get("reasoning_content") or raw.get("reasoning") or "")
            submission = _extract_json_dict(text)

    grade = grade_hypothesis(spec, submission)
    submitted = submission is not None
    reward = (
        compute_reward(
            submitted=submitted,
            forced_submit=forced,
            total_score=grade.total_score,
            reward_mode=reward_mode,
            empty_no_action=first_turn_empty_no_action,
            empty_turn_penalty=empty_turn_penalty,
        )
        if error_msg is None
        else 0.0
    )
    elapsed_s = round(time.monotonic() - t0, 2)

    return {
        "box_id": row.get("id"),
        "box_idx": box_idx,
        "difficulty": row.get("difficulty", "medium"),
        "fork_tag": fork_tag,
        "start_turn": start_turn,
        "turns_taken": turns_taken,
        "shots_used": shots_used,
        "max_experiments": max_exp,
        "submitted": submitted,
        "forced_submit": forced,
        "self_submitted": submitted and not forced,
        "timed_out": timed_out,
        "error": error_msg,
        "total_score": float(grade.total_score),
        "center_score": float(grade.center_score),
        "port_type_score": float(grade.port_type_score),
        "port_param_score": float(grade.port_param_score),
        "reward": float(reward),
        "elapsed_s": elapsed_s,
        "first_completion": first_completion,
        "first_turn_valid": first_turn_valid,
        "first_turn_has_action": first_turn_has_action,
        "first_turn_empty_no_action": first_turn_empty_no_action,
        "all_calls_valid": all_calls_valid,
        "turn_reasoning_tokens": turn_reasoning_tokens,
        "max_turn_reasoning_tokens": max(turn_reasoning_tokens) if turn_reasoning_tokens else 0,
        "trainable_messages": trainable_messages,
        "snapshots": snapshots,
    }


def _select_fork_snapshots(
    snapshots: list[dict[str, Any]],
    *,
    max_fork_turns: int,
    tokenizer: Any | None,
    max_prompt_length: int,
) -> list[dict[str, Any]]:
    """Select turn 0 plus up to `max_fork_turns - 1` clean mid/late tool-response turns within `max_prompt_length`."""
    eligible: list[dict[str, Any]] = []
    for snap in snapshots:
        turn = snap["turn"]
        if turn > 0 and snap["last_role"] != "tool":
            continue
        _, ok_args = _conversation_for_template(snap["messages"])
        if not ok_args:
            continue
        if tokenizer is not None:
            ok_tok, p_len, _, _ = _render_and_count_tokens(tokenizer, snap["messages"], None)
            if not ok_tok or p_len > max_prompt_length:
                continue
            snap["prompt_tokens"] = p_len
        eligible.append(snap)

    if not eligible:
        return []

    selected: list[dict[str, Any]] = []
    if eligible[0]["turn"] == 0:
        selected.append(eligible[0])
        later = eligible[1:]
    else:
        later = eligible

    need_later = max(0, max_fork_turns - len(selected))
    if need_later > 0 and later:
        if len(later) <= need_later:
            selected.extend(later)
        elif need_later == 1:
            selected.append(later[-1])
        else:
            # Always include the latest clean turn (highest evidence) plus evenly spaced earlier/mid turns.
            idxs = sorted({int(round(i * (len(later) - 1) / (need_later - 1))) for i in range(need_later)})
            selected.extend(later[i] for i in idxs)
    return selected


def collect_round_rollouts(
    *,
    rows: list[dict[str, Any]],
    round_idx: int,
    base_url: str,
    model: str,
    api_key: str,
    tokenizer_path: str | None,
    out_dir: pathlib.Path,
    group_size: int = 4,
    fork_turns: int = 3,
    concurrency: int = 24,
    temperature: float = 0.7,
    max_tokens: int = 8192,
    max_turns: int = 24,
    thinking_budget: int | None = 4096,
    reasoning_effort: str | None = None,
    episode_timeout_s: float = 3600.0,
    per_turn_timeout_s: float = 900.0,
    max_prompt_length: int = 9800,
    max_completion_length: int = 6000,
    max_total_length: int = 15360,
    reward_mode: str = "original",
    penalize_empty_turns: bool = False,
    empty_turn_penalty: float = -0.25,
) -> dict[str, Any]:
    """Collect anchor + turn-forked rollouts for `rows`, validate groups, and write `offline_grpo.jsonl`."""
    t_start = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = None
    if tokenizer_path:
        from transformers import AutoTokenizer  # noqa: PLC0415

        tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
        if tokenizer.pad_token is None and "<|endoftext|>" in tokenizer.get_vocab():
            tokenizer.pad_token = "<|endoftext|>"

    print(
        f"[round {round_idx}] Collecting anchors for {len(rows)} boxes "
        f"(concurrency={concurrency}, temp={temperature}, thinking_budget={thinking_budget}, "
        f"reasoning_effort={reasoning_effort}, reward_mode={reward_mode}, penalize_empty={penalize_empty_turns})...",
        flush=True,
    )

    def run_anchor(box_idx: int, row: dict[str, Any]) -> dict[str, Any]:
        init_msgs = _build_initial_messages(row, episode_timeout_s, per_turn_timeout_s)
        return _run_trajectory(
            row,
            round_idx=round_idx,
            box_idx=box_idx,
            fork_tag="a",
            start_turn=0,
            init_messages=init_msgs,
            init_shots_used=0,
            init_rng_state=None,
            record_snapshots=True,
            stop_on_invalid_first_turn=False,
            model=model,
            api_key=api_key,
            base_url=base_url,
            temperature=temperature,
            max_tokens=max_tokens,
            max_turns=max_turns,
            thinking_budget=thinking_budget,
            reasoning_effort=reasoning_effort,
            episode_timeout_s=episode_timeout_s,
            per_turn_timeout_s=per_turn_timeout_s,
            reward_mode=reward_mode,
            penalize_empty_turns=penalize_empty_turns,
            empty_turn_penalty=empty_turn_penalty,
        )

    anchors: list[dict[str, Any]] = [None] * len(rows)  # type: ignore[list-item]
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        fut_map = {pool.submit(run_anchor, idx, row): idx for idx, row in enumerate(rows)}
        for done_count, fut in enumerate(concurrent.futures.as_completed(fut_map), start=1):
            idx = fut_map[fut]
            res = fut.result()
            anchors[idx] = res
            print(
                f"  [anchor {done_count}/{len(rows)}] {res['box_id']} ({res['difficulty']}): "
                f"score={res['total_score']:.3f} reward={res['reward']:.3f} shots={res['shots_used']} "
                f"turns={res['turns_taken']} self={res['self_submitted']} ({res['elapsed_s']}s)",
                flush=True,
            )

    anchors_meta = [
        {k: v for k, v in a.items() if k not in ("snapshots", "first_completion", "trainable_messages")} for a in anchors
    ]
    (out_dir / "anchors.jsonl").write_text(
        "".join(json.dumps(m) + "\n" for m in anchors_meta), encoding="utf-8"
    )

    fork_jobs: list[tuple[int, dict[str, Any], dict[str, Any], int]] = []
    snapshots_by_group: dict[tuple[int, int], dict[str, Any]] = {}
    for box_idx, (row, anchor) in enumerate(zip(rows, anchors, strict=True)):
        chosen = _select_fork_snapshots(
            anchor["snapshots"],
            max_fork_turns=fork_turns,
            tokenizer=tokenizer,
            max_prompt_length=max_prompt_length,
        )
        for snap in chosen:
            turn = snap["turn"]
            snapshots_by_group[(box_idx, turn)] = snap
            for c_idx in range(group_size):
                fork_jobs.append((box_idx, row, snap, c_idx))

    print(
        f"[round {round_idx}] Launching {len(fork_jobs)} fork episodes across {len(snapshots_by_group)} "
        f"decision points (G={group_size}, concurrency={concurrency})...",
        flush=True,
    )

    def run_fork(job: tuple[int, dict[str, Any], dict[str, Any], int]) -> tuple[tuple[int, int], int, dict[str, Any]]:
        box_idx, row, snap, c_idx = job
        turn = snap["turn"]
        res = _run_trajectory(
            row,
            round_idx=round_idx,
            box_idx=box_idx,
            fork_tag=f"f{turn}_c{c_idx}",
            start_turn=turn,
            init_messages=snap["messages"],
            init_shots_used=snap["shots_used"],
            init_rng_state=snap["rng_state"],
            record_snapshots=False,
            stop_on_invalid_first_turn=True,
            model=model,
            api_key=api_key,
            base_url=base_url,
            temperature=temperature,
            max_tokens=max_tokens,
            max_turns=max_turns,
            thinking_budget=thinking_budget,
            reasoning_effort=reasoning_effort,
            episode_timeout_s=episode_timeout_s,
            per_turn_timeout_s=per_turn_timeout_s,
            reward_mode=reward_mode,
            penalize_empty_turns=penalize_empty_turns,
            empty_turn_penalty=empty_turn_penalty,
        )
        return (box_idx, turn), c_idx, res

    grouped_forks: dict[tuple[int, int], list[dict[str, Any]]] = {k: [] for k in snapshots_by_group}
    all_forks: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        futs = [pool.submit(run_fork, job) for job in fork_jobs]
        for done_i, fut in enumerate(concurrent.futures.as_completed(futs), start=1):
            g_key, c_idx, res = fut.result()
            res["fork_idx"] = c_idx
            grouped_forks[g_key].append(res)
            all_forks.append(res)
            if done_i % 24 == 0 or done_i == len(fork_jobs):
                self_rate = 100.0 * sum(1 for f in all_forks if f["self_submitted"]) / len(all_forks)
                mean_rew = statistics.mean(f["reward"] for f in all_forks)
                print(
                    f"  [forks {done_i}/{len(fork_jobs)}] mean_reward={mean_rew:.3f} self_submit={self_rate:.1f}%",
                    flush=True,
                )

    forks_meta = [
        {k: v for k, v in f.items() if k not in ("snapshots", "first_completion", "trainable_messages")}
        for f in all_forks
    ]
    (out_dir / "forks.jsonl").write_text("".join(json.dumps(m) + "\n" for m in forks_meta), encoding="utf-8")

    # Validate groups & write offline_grpo.jsonl
    drop_reasons: Counter[str] = Counter()
    kept_rows: list[dict[str, Any]] = []
    prompt_lengths: list[int] = []
    completion_lengths: list[int] = []
    empty_no_action_kept = 0

    for g_key in sorted(snapshots_by_group):
        box_idx, fork_turn = g_key
        snap = snapshots_by_group[g_key]
        prompt_msgs = snap["messages"]
        row = rows[box_idx]
        forks = sorted(grouped_forks[g_key], key=lambda f: f["fork_idx"])

        if penalize_empty_turns:
            has_valid_action = any(
                f["first_turn_valid"] and f["first_turn_has_action"] and f["first_completion"] is not None
                for f in forks
            )
            if not has_valid_action:
                drop_reasons["group_no_valid_action_completions"] += 1
                continue

        valid_completions: list[list[dict[str, Any]]] = []
        valid_rewards: list[float] = []
        valid_empty_flags: list[bool] = []
        group_prompt_len = 0

        for f in forks:
            comp_msg = f["first_completion"]
            if not f["first_turn_valid"] or comp_msg is None:
                drop_reasons["completion_invalid_first_turn"] += 1
                continue
            if not _has_unique_tool_ids(prompt_msgs, [comp_msg]):
                drop_reasons["completion_duplicate_tool_id"] += 1
                continue
            rew = float(f["reward"])
            if not math.isfinite(rew):
                drop_reasons["completion_nonfinite_reward"] += 1
                continue
            if tokenizer is not None:
                ok_tok, p_len, c_len, err = _render_and_count_tokens(tokenizer, prompt_msgs, [comp_msg])
                if not ok_tok:
                    drop_reasons[f"completion_{err}"] += 1
                    continue
                if p_len <= 0 or p_len > max_prompt_length:
                    drop_reasons["completion_prompt_too_long"] += 1
                    continue
                if c_len <= 0 or c_len > max_completion_length:
                    drop_reasons["completion_too_long"] += 1
                    continue
                if p_len + c_len > max_total_length:
                    drop_reasons["completion_total_too_long"] += 1
                    continue
                group_prompt_len = p_len
                completion_lengths.append(c_len)
            valid_completions.append([comp_msg])
            valid_rewards.append(rew)
            valid_empty_flags.append(bool(f.get("first_turn_empty_no_action")))

        if len(valid_completions) < 2:
            drop_reasons["group_too_few_valid_completions"] += 1
            continue
        if max(valid_rewards) <= min(valid_rewards):
            drop_reasons["group_degenerate_rewards"] += 1
            continue

        empty_no_action_kept += sum(1 for flag in valid_empty_flags if flag)
        if group_prompt_len > 0:
            prompt_lengths.append(group_prompt_len)

        kept_rows.append(
            {
                "prompt": prompt_msgs,
                "completions": valid_completions,
                "rewards": valid_rewards,
                "tools": _TOOLS_JSON_STR,
                "group_id": f"r{round_idx}_b{box_idx}_t{fork_turn}",
                "box_id": row.get("id"),
                "difficulty": row.get("difficulty", "medium"),
                "turn": fork_turn,
                "round": round_idx,
            }
        )

    grpo_path = out_dir / "offline_grpo.jsonl"
    grpo_path.write_text("".join(json.dumps(r) + "\n" for r in kept_rows), encoding="utf-8")

    elapsed_s = round(time.monotonic() - t_start, 1)
    summary = {
        "round": round_idx,
        "model": model,
        "n_boxes": len(rows),
        "n_anchors": len(anchors),
        "anchor_mean_score": round(statistics.mean(a["total_score"] for a in anchors), 4) if anchors else 0.0,
        "anchor_mean_reward": round(statistics.mean(a["reward"] for a in anchors), 4) if anchors else 0.0,
        "anchor_self_submit_rate": round(
            sum(1 for a in anchors if a["self_submitted"]) / max(1, len(anchors)), 4
        ),
        "n_forks": len(all_forks),
        "fork_mean_score": round(statistics.mean(f["total_score"] for f in all_forks), 4) if all_forks else 0.0,
        "fork_mean_reward": round(statistics.mean(f["reward"] for f in all_forks), 4) if all_forks else 0.0,
        "fork_self_submit_rate": round(
            sum(1 for f in all_forks if f["self_submitted"]) / max(1, len(all_forks)), 4
        ),
        "fork_first_turn_has_action_rate": round(
            sum(1 for f in all_forks if f["first_turn_has_action"]) / max(1, len(all_forks)), 4
        ),
        "empty_no_action_kept": empty_no_action_kept,
        "candidate_groups": len(snapshots_by_group),
        "kept_groups": len(kept_rows),
        "total_training_completions": sum(len(r["completions"]) for r in kept_rows),
        "drop_reasons": dict(drop_reasons),
        "sampling_config": {
            "temperature": temperature,
            "thinking_budget": thinking_budget,
            "reasoning_effort": reasoning_effort,
            "reward_mode": reward_mode,
            "penalize_empty_turns": penalize_empty_turns,
            "empty_turn_penalty": empty_turn_penalty,
            "max_tokens": max_tokens,
            "max_turns": max_turns,
            "group_size": group_size,
            "fork_turns": fork_turns,
            "episode_timeout_s": episode_timeout_s,
            "per_turn_timeout_s": per_turn_timeout_s,
            "max_prompt_length": max_prompt_length,
            "max_completion_length": max_completion_length,
            "max_total_length": max_total_length,
        },
        "token_stats": {
            "prompt_tokens_max": max(prompt_lengths) if prompt_lengths else 0,
            "prompt_tokens_mean": round(statistics.mean(prompt_lengths), 1) if prompt_lengths else 0.0,
            "completion_tokens_max": max(completion_lengths) if completion_lengths else 0,
            "completion_tokens_mean": round(statistics.mean(completion_lengths), 1) if completion_lengths else 0.0,
        },
        "elapsed_s": elapsed_s,
        "offline_grpo_jsonl": str(grpo_path),
    }
    (out_dir / "rollout_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[round {round_idx}] Rollout summary:\n{json.dumps(summary, indent=2)}", flush=True)
    return summary


def collect_rft_episodes(
    *,
    rows: list[dict[str, Any]],
    round_idx: int,
    base_url: str,
    model: str,
    api_key: str,
    out_dir: pathlib.Path,
    best_of_n: int = 4,
    concurrency: int = 24,
    temperature: float = 0.7,
    max_tokens: int = 8192,
    max_turns: int = 24,
    thinking_budget: int | None = 4096,
    reasoning_effort: str | None = None,
    episode_timeout_s: float = 3600.0,
    per_turn_timeout_s: float = 900.0,
) -> dict[str, Any]:
    """Collect N full-episode rollouts per box with full trainable messages for rejection-sampled SFT."""
    t_start = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(box_idx, row, rollout_idx) for box_idx, row in enumerate(rows) for rollout_idx in range(best_of_n)]
    print(
        f"[RFT] Collecting {len(jobs)} full episodes ({len(rows)} boxes x N={best_of_n}, "
        f"concurrency={concurrency}, temp={temperature}, thinking_budget={thinking_budget}, "
        f"reasoning_effort={reasoning_effort})...",
        flush=True,
    )

    def run_ep(job: tuple[int, dict[str, Any], int]) -> tuple[int, dict[str, Any]]:
        box_idx, row, rollout_idx = job
        init_msgs = _build_initial_messages(row, episode_timeout_s, per_turn_timeout_s)
        res = _run_trajectory(
            row,
            round_idx=round_idx,
            box_idx=box_idx,
            fork_tag=f"rft{rollout_idx}",
            start_turn=0,
            init_messages=init_msgs,
            init_shots_used=0,
            init_rng_state=None,
            record_snapshots=False,
            stop_on_invalid_first_turn=False,
            model=model,
            api_key=api_key,
            base_url=base_url,
            temperature=temperature,
            max_tokens=max_tokens,
            max_turns=max_turns,
            thinking_budget=thinking_budget,
            reasoning_effort=reasoning_effort,
            episode_timeout_s=episode_timeout_s,
            per_turn_timeout_s=per_turn_timeout_s,
            record_full_messages=True,
        )
        return rollout_idx, res

    episodes: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        futs = [pool.submit(run_ep, j) for j in jobs]
        for done_i, fut in enumerate(concurrent.futures.as_completed(futs), start=1):
            rollout_idx, res = fut.result()
            ep_row = {
                "box_id": res["box_id"],
                "box_idx": res["box_idx"],
                "difficulty": res["difficulty"],
                "rollout_idx": rollout_idx,
                "total_score": res["total_score"],
                "center_score": res["center_score"],
                "port_type_score": res["port_type_score"],
                "port_param_score": res["port_param_score"],
                "shots_used": res["shots_used"],
                "max_experiments": res["max_experiments"],
                "turns_taken": res["turns_taken"],
                "submitted": res["submitted"],
                "forced_submit": res["forced_submit"],
                "self_submitted": res["self_submitted"],
                "timed_out": res["timed_out"],
                "error": res["error"],
                "all_calls_valid": res["all_calls_valid"],
                "max_turn_reasoning_tokens": res["max_turn_reasoning_tokens"],
                "turn_reasoning_tokens": res["turn_reasoning_tokens"],
                "elapsed_s": res["elapsed_s"],
                "messages": res["trainable_messages"],
                "tools": _TOOLS_JSON_STR,
            }
            episodes.append(ep_row)
            if done_i % 12 == 0 or done_i == len(jobs):
                self_rate = 100.0 * sum(1 for e in episodes if e["self_submitted"]) / len(episodes)
                mean_score = statistics.mean(e["total_score"] for e in episodes)
                print(
                    f"  [RFT {done_i}/{len(jobs)}] mean_score={mean_score:.3f} self_submit={self_rate:.1f}%",
                    flush=True,
                )

    episodes.sort(key=lambda e: (e["box_idx"], e["rollout_idx"]))
    ep_path = out_dir / "rft_episodes.jsonl"
    ep_path.write_text("".join(json.dumps(e) + "\n" for e in episodes), encoding="utf-8")

    self_eps = [e for e in episodes if e["self_submitted"] and e["all_calls_valid"] and e["error"] is None]
    summary = {
        "round": round_idx,
        "model": model,
        "n_boxes": len(rows),
        "best_of_n": best_of_n,
        "n_episodes": len(episodes),
        "mean_score": round(statistics.mean(e["total_score"] for e in episodes), 4) if episodes else 0.0,
        "self_submit_rate": round(sum(1 for e in episodes if e["self_submitted"]) / max(1, len(episodes)), 4),
        "self_submitted_count": len(self_eps),
        "self_submitted_mean_score": round(statistics.mean(e["total_score"] for e in self_eps), 4) if self_eps else 0.0,
        "boxes_with_any_self_submit": len({e["box_id"] for e in self_eps}),
        "reasoning_effort": reasoning_effort,
        "thinking_budget": thinking_budget,
        "temperature": temperature,
        "elapsed_s": round(time.monotonic() - t_start, 1),
        "rft_episodes_jsonl": str(ep_path),
    }
    (out_dir / "rft_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[RFT] Summary:\n{json.dumps(summary, indent=2)}", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect grouped optics RL rollouts or RFT episodes.")
    parser.add_argument("--mode", choices=["grpo", "rft"], default="grpo")
    parser.add_argument("--dataset", type=pathlib.Path, required=True)
    parser.add_argument("--base_url", required=True)
    parser.add_argument("--model", default="policy")
    parser.add_argument("--api_key", default="local")
    parser.add_argument("--tokenizer_path", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--out_dir", type=pathlib.Path, required=True)
    parser.add_argument("--round_idx", type=int, default=1)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--best_of_n", type=int, default=4)
    parser.add_argument("--group_size", type=int, default=4)
    parser.add_argument("--fork_turns", type=int, default=3)
    parser.add_argument("--concurrency", type=int, default=24)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max_tokens", type=int, default=8192)
    parser.add_argument("--max_turns", type=int, default=24)
    parser.add_argument("--thinking_budget", type=int, default=4096)
    parser.add_argument("--reasoning_effort", default=None)
    parser.add_argument("--episode_timeout_s", type=float, default=3600.0)
    parser.add_argument("--per_turn_timeout_s", type=float, default=900.0)
    parser.add_argument("--max_prompt_length", type=int, default=9800)
    parser.add_argument("--max_completion_length", type=int, default=6000)
    parser.add_argument("--max_total_length", type=int, default=15360)
    parser.add_argument("--reward_mode", choices=["original", "shaped", "score"], default="original")
    parser.add_argument("--penalize_empty_turns", action="store_true")
    parser.add_argument("--empty_turn_penalty", type=float, default=-0.25)
    args = parser.parse_args()

    rows = [json.loads(line) for line in args.dataset.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.limit is not None:
        rows = rows[: args.limit]

    if args.mode == "rft":
        collect_rft_episodes(
            rows=rows,
            round_idx=args.round_idx,
            base_url=args.base_url,
            model=args.model,
            api_key=args.api_key,
            out_dir=args.out_dir,
            best_of_n=args.best_of_n,
            concurrency=args.concurrency,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            max_turns=args.max_turns,
            thinking_budget=args.thinking_budget,
            reasoning_effort=args.reasoning_effort,
            episode_timeout_s=args.episode_timeout_s,
            per_turn_timeout_s=args.per_turn_timeout_s,
        )
        return

    collect_round_rollouts(
        rows=rows,
        round_idx=args.round_idx,
        base_url=args.base_url,
        model=args.model,
        api_key=args.api_key,
        tokenizer_path=args.tokenizer_path or None,
        out_dir=args.out_dir,
        group_size=args.group_size,
        fork_turns=args.fork_turns,
        concurrency=args.concurrency,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        max_turns=args.max_turns,
        thinking_budget=args.thinking_budget,
        reasoning_effort=args.reasoning_effort,
        episode_timeout_s=args.episode_timeout_s,
        per_turn_timeout_s=args.per_turn_timeout_s,
        max_prompt_length=args.max_prompt_length,
        max_completion_length=args.max_completion_length,
        max_total_length=args.max_total_length,
        reward_mode=args.reward_mode,
        penalize_empty_turns=args.penalize_empty_turns,
        empty_turn_penalty=args.empty_turn_penalty,
    )


if __name__ == "__main__":
    main()
