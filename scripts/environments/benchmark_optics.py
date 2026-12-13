#!/usr/bin/env python3
"""Benchmark Gemini, Claude, or OpenAI-compatible models on the 3D Optical Black-Box dataset.

Zero extra SDK dependencies (uses Python stdlib HTTPS + our exact 3D optics simulator and grader).

Examples:
    # Gemini (requires GEMINI_API_KEY)
    python3 scripts/environments/benchmark_optics.py \\
        --dataset /tmp/optics_bench.jsonl --provider gemini --model gemini-2.5-pro \\
        --output /tmp/results_gemini.jsonl

    # Claude (requires ANTHROPIC_API_KEY)
    python3 scripts/environments/benchmark_optics.py \\
        --dataset /tmp/optics_bench.jsonl --provider anthropic --model claude-sonnet-4-20250514 \\
        --output /tmp/results_claude.jsonl

    # OpenAI / vLLM / Inkling-2-Mini (requires OPENAI_API_KEY or local --base_url)
    python3 scripts/environments/benchmark_optics.py \\
        --dataset /tmp/optics_bench.jsonl --provider openai --model gpt-4.1 \\
        --output /tmp/results_openai.jsonl
"""

import argparse
import concurrent.futures
import json
import os
import pathlib
import re
import sys
import time
import types
import urllib.error
import urllib.request
from collections import defaultdict
from typing import Any

import numpy as np

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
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

from halo.environments.tasks.optics.elements import (  # noqa: E402
    OpticalBlackBoxSpec,
)
from halo.environments.tasks.optics.geometry import PORT_NAMES  # noqa: E402
from halo.environments.tasks.optics.grading import grade_hypothesis  # noqa: E402
from halo.environments.tasks.optics.prompts import SYSTEM_PROMPT as _SYSTEM_PROMPT  # noqa: E402
from halo.environments.tasks.optics.simulator import (  # noqa: E402
    LaserExperiment,
    build_noise_rng,
    simulate_experiment,
)

_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)

_FIRE_LASER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "port": {"type": "string", "enum": list(PORT_NAMES), "description": "Input cube face port."},
        "offset_u_mm": {"type": "number", "description": "Beam transverse u-offset at input port (mm, -12 to 12)."},
        "offset_v_mm": {"type": "number", "description": "Beam transverse v-offset at input port (mm, -12 to 12)."},
        "angle_u_deg": {"type": "number", "description": "Beam tilt along local u-axis (deg, -45 to 45)."},
        "angle_v_deg": {"type": "number", "description": "Beam tilt along local v-axis (deg, -45 to 45)."},
        "wavelength_nm": {"type": "number", "description": "Laser wavelength in nm (400 to 700; e.g. 450, 532, 650)."},
        "polarization_mode": {
            "type": "string",
            "enum": ["linear", "circular_right", "circular_left", "unpolarized"],
            "description": "Input laser polarization state.",
        },
        "polarization_angle_deg": {"type": "number", "description": "Linear polarization angle in input (u, v) plane (deg)."},
        "screen_distance_mm": {"type": "number", "description": "Distance from exit port face to detector screen (mm, 0-1000)."},
        "analyzer_angle_deg": {"type": "number", "description": "Optional external linear polarizer angle (deg) before detector."},
    },
    "required": ["port"],
}

_SUBMIT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "hypothesis_json": {
            "type": "string",
            "description": "JSON string describing `center` and `ports` ('+x','-x','+y','-y','+z','-z') elements and parameters.",
        }
    },
    "required": ["hypothesis_json"],
}

_TOOLS_CANONICAL = [
    {
        "name": "fire_laser",
        "description": (
            "Fire a laser beam into one of the six cube ports and measure exiting intensity peaks, "
            "spot widths, and polarization on external screens placed at `screen_distance_mm`."
        ),
        "parameters": _FIRE_LASER_SCHEMA,
    },
    {
        "name": "submit_hypothesis",
        "description": "Submit your final JSON diagnosis of all 7 slots (`center` and ports `+x..-z`).",
        "parameters": _SUBMIT_SCHEMA,
    },
]


_FORCED_SUBMIT_MESSAGE = (
    "No more measurements are available. Call `submit_hypothesis` now with your best complete JSON diagnosis "
    "of `center` and all six ports."
)
_FORCED_SUBMIT_PREFIX = "My final diagnosis:\n```json\n{\"center\": {\"kind\": \""
_FORCED_SUBMIT_MAX_TOKENS = 1024


def _history_message(message: dict[str, Any]) -> dict[str, Any]:
    """An assistant turn as later turns see it: its text and tool calls, without its reasoning.

    A reply cut at the token limit is all reasoning; fed back, it seeds the next reply with the same runaway thought.
    """
    return {k: v for k, v in message.items() if k in ("role", "content", "tool_calls")}


def _load_dotenv(path: pathlib.Path) -> None:
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k and k not in os.environ:
            os.environ[k] = v


def _extract_json_dict(text: str) -> dict[str, Any] | None:
    if not text:
        return None
    m = _JSON_BLOCK_RE.search(text)
    cand = m.group(1) if m else text.strip()
    try:
        parsed = json.loads(cand)
    except json.JSONDecodeError:
        s, e = text.find("{"), text.rfind("}")
        if s < 0 or e <= s:
            return None
        try:
            parsed = json.loads(text[s : e + 1])
        except json.JSONDecodeError:
            return None
    return parsed if isinstance(parsed, dict) else None


def _http_post_json(url: str, headers: dict[str, str], payload: dict[str, Any], timeout: float = 360.0) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json", **headers}, method="POST")
    for attempt in range(6):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="replace")
            if e.code in (429, 500, 502, 503, 504) and attempt < 5:
                wait_s = min(60.0, 2.0 ** (attempt + 1))
                m_retry = re.search(r"retry in (\d+(?:\.\d+)?)s", body, re.IGNORECASE)
                if m_retry:
                    wait_s = min(65.0, float(m_retry.group(1)) + 1.5)
                time.sleep(wait_s)
                continue
            safe_url = url.split("?", 1)[0]
            raise RuntimeError(f"HTTP {e.code} from {safe_url}: {body[:600]}") from e
        except (urllib.error.URLError, TimeoutError) as e:
            if attempt < 5:
                time.sleep(2.0 ** (attempt + 1))
                continue
            safe_url = url.split("?", 1)[0]
            raise RuntimeError(f"Network/timeout error calling {safe_url}: {e}") from e
    raise RuntimeError(f"Exhausted retries calling {url}")


def _call_gemini(
    model: str,
    api_key: str,
    contents: list[dict[str, Any]],
    temperature: float,
    max_tokens: int,
    thinking_budget: int | None = None,
    thinking_level: str | None = None,
    timeout: float = 45.0,
) -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    gen_cfg: dict[str, Any] = {"temperature": temperature, "maxOutputTokens": max_tokens}
    if thinking_level is not None:
        gen_cfg["thinkingConfig"] = {"thinkingLevel": thinking_level}
    elif thinking_budget is not None:
        gen_cfg["thinkingConfig"] = {"thinkingBudget": thinking_budget}
    payload = {
        "systemInstruction": {"parts": [{"text": _SYSTEM_PROMPT}]},
        "contents": contents,
        "tools": [{"functionDeclarations": _TOOLS_CANONICAL}],
        "generationConfig": gen_cfg,
    }
    resp = _http_post_json(url, {}, payload, timeout=timeout)
    cand = (resp.get("candidates") or [{}])[0]
    parts = (cand.get("content") or {}).get("parts") or []
    texts: list[str] = []
    calls: list[dict[str, Any]] = []
    for idx, part in enumerate(parts):
        if "text" in part and not part.get("thought"):
            texts.append(part["text"])
        if "functionCall" in part:
            fc = part["functionCall"]
            calls.append({"id": f"call_{idx}", "name": fc["name"], "arguments": fc.get("args", {})})
    usage = resp.get("usageMetadata", {})
    return "\n".join(texts).strip(), calls, {"raw_parts": parts, "usage": usage}


def _call_anthropic(
    model: str,
    api_key: str,
    messages: list[dict[str, Any]],
    temperature: float,
    max_tokens: int,
    thinking_budget: int | None = None,
    thinking_level: str | None = None,
    timeout: float = 45.0,
) -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
    url = "https://api.anthropic.com/v1/messages"
    tools = [
        {"name": t["name"], "description": t["description"], "input_schema": t["parameters"]}
        for t in _TOOLS_CANONICAL
    ]
    payload: dict[str, Any] = {
        "model": model,
        "system": _SYSTEM_PROMPT,
        "messages": messages,
        "tools": tools,
        "max_tokens": max_tokens,
    }
    if thinking_level is not None:
        payload["thinking"] = {"type": "adaptive"}
        payload["output_config"] = {"effort": thinking_level}
    elif thinking_budget is not None and thinking_budget > 0:
        payload["thinking"] = {"type": "enabled", "budget_tokens": thinking_budget}
        payload["max_tokens"] = max(max_tokens, thinking_budget + 4096)
    else:
        payload["temperature"] = temperature
    headers = {"x-api-key": api_key, "anthropic-version": "2023-06-01"}
    resp = _http_post_json(url, headers, payload, timeout=timeout)
    blocks = resp.get("content") or []
    texts: list[str] = []
    calls: list[dict[str, Any]] = []
    for blk in blocks:
        if blk.get("type") == "text":
            texts.append(blk.get("text", ""))
        elif blk.get("type") == "tool_use":
            calls.append({"id": blk["id"], "name": blk["name"], "arguments": blk.get("input", {})})
    return "\n".join(texts).strip(), calls, {"raw_blocks": blocks, "usage": resp.get("usage", {})}


def _call_openai(
    model: str,
    api_key: str,
    base_url: str,
    messages: list[dict[str, Any]],
    temperature: float,
    max_tokens: int,
    timeout: float = 45.0,
    thinking_budget: int | None = None,
    tool_choice: dict[str, Any] | None = None,
    reasoning_effort: str | None = None,
    continue_final_message: bool = False,
    seed: int | None = None,
) -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
    url = base_url.rstrip("/") + "/chat/completions"
    tools = [{"type": "function", "function": t} for t in _TOOLS_CANONICAL]
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "tools": tools,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if continue_final_message:
        # vLLM: extend the trailing assistant message instead of opening a new turn (no thinking block).
        payload.update(continue_final_message=True, add_generation_prompt=False)
    if thinking_budget is not None:
        payload["thinking_token_budget"] = thinking_budget  # vLLM: enforced by the server's reasoning parser
    if tool_choice is not None:
        payload["tool_choice"] = tool_choice
    if seed is not None:
        payload["seed"] = seed
    if reasoning_effort is not None:
        # Chat-template variable (Inkling 2 defaults to 0.9, which runs past any practical reply budget).
        payload["chat_template_kwargs"] = {"reasoning_effort": reasoning_effort}
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    resp = _http_post_json(url, headers, payload, timeout=timeout)
    msg = (resp.get("choices") or [{}])[0].get("message") or {}
    text = msg.get("content") or ""
    calls: list[dict[str, Any]] = []
    for tc in msg.get("tool_calls") or []:
        fn = tc.get("function") or {}
        raw_args = fn.get("arguments", "{}")
        try:
            args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
        except json.JSONDecodeError:
            args = {"_unparsed_arguments": raw_args}  # the tool answers with an argument error the model can fix
        calls.append({"id": tc.get("id", "call_0"), "name": fn.get("name", ""), "arguments": args})
    return text.strip(), calls, {"raw_message": msg, "usage": resp.get("usage", {})}


def _execute_tool(
    name: str,
    args: dict[str, Any],
    spec: OpticalBlackBoxSpec,
    rng: np.random.Generator,
    shots_used: int,
    max_experiments: int,
) -> tuple[str, int, dict[str, Any] | None]:
    if name == "fire_laser":
        if shots_used >= max_experiments:
            return json.dumps({"error": f"Measurement budget ({max_experiments}) exhausted. Call submit_hypothesis now."}), shots_used, None
        try:
            port = str(args["port"])
            if port not in PORT_NAMES:
                raise ValueError(f"Invalid port {port!r}; must be one of {list(PORT_NAMES)}")
            exp = LaserExperiment(
                port=port,  # type: ignore[arg-type]
                offset_u_mm=float(args.get("offset_u_mm", 0.0)),
                offset_v_mm=float(args.get("offset_v_mm", 0.0)),
                angle_u_deg=float(args.get("angle_u_deg", 0.0)),
                angle_v_deg=float(args.get("angle_v_deg", 0.0)),
                wavelength_nm=float(args.get("wavelength_nm", 650.0)),
                polarization_mode=str(args.get("polarization_mode", "linear")),  # type: ignore[arg-type]
                polarization_angle_deg=float(args.get("polarization_angle_deg", 0.0)),
                screen_distance_mm=float(args.get("screen_distance_mm", 100.0)),
                analyzer_angle_deg=(
                    float(args["analyzer_angle_deg"]) if args.get("analyzer_angle_deg") is not None else None
                ),
            )
            obs = simulate_experiment(spec, exp, rng=rng)
            return json.dumps(obs), shots_used + 1, None
        except Exception as e:
            return json.dumps({"error": f"Invalid fire_laser arguments: {e}"}), shots_used, None

    if name == "submit_hypothesis":
        raw = args.get("hypothesis_json", "")
        parsed = raw if isinstance(raw, dict) else _extract_json_dict(str(raw))
        if parsed is None:
            return json.dumps({"error": "hypothesis_json must be a valid JSON object with 'center' and 'ports'."}), shots_used, None
        return json.dumps({"status": "submitted"}), shots_used, parsed

    return json.dumps({"error": f"Unknown tool: {name!r}"}), shots_used, None


def run_episode(
    row: dict[str, Any],
    provider: str,
    model: str,
    api_key: str,
    base_url: str,
    temperature: float,
    max_tokens: int,
    max_turns: int,
    thinking_budget: int | None = None,
    thinking_level: str | None = None,
    episode_timeout_s: float = 120.0,
    per_turn_timeout_s: float = 45.0,
    record_messages: bool = False,
    seed: int | None = None,
) -> dict[str, Any]:
    """Play one box and grade the model's answer. ``record_messages`` (openai provider) keeps each turn's raw reply,
    reasoning included, and the conversation as the model last saw it, for building training groups."""
    t0 = time.monotonic()
    deadline = t0 + episode_timeout_s
    spec = OpticalBlackBoxSpec.from_dict(row["box_spec"])
    max_exp = int(row.get("max_experiments", 16))
    rng = build_noise_rng(spec)

    shots_used = 0
    submission: dict[str, Any] | None = None
    trace: list[dict[str, Any]] = []
    error_msg: str | None = None
    timed_out = False

    # Provider-specific conversation buffers (include explicit wall-clock budget so the model paces itself).
    prompt_with_time = (
        row["prompt"]
        + f"\n\nTime limit: You have a strict wall-clock limit of {episode_timeout_s:.0f} seconds for this entire box "
        f"(and {per_turn_timeout_s:.0f} seconds per turn). Keep your reasoning concise, batch/plan measurements "
        f"efficiently, and call `submit_hypothesis` well before time runs out."
    )
    gemini_contents: list[dict[str, Any]] = [{"role": "user", "parts": [{"text": prompt_with_time}]}]
    anthropic_messages: list[dict[str, Any]] = [{"role": "user", "content": prompt_with_time}]
    openai_messages: list[dict[str, Any]] = [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user", "content": prompt_with_time},
    ]

    nudges_left = 2
    for turn in range(max_turns):
        remaining_s = deadline - time.monotonic()
        if remaining_s <= 0:
            timed_out = True
            error_msg = f"Episode wall-clock timeout ({episode_timeout_s:.0f}s) exceeded."
            break
        turn_timeout = min(per_turn_timeout_s, max(5.0, remaining_s))

        try:
            if provider == "gemini":
                text, calls, meta = _call_gemini(
                    model, api_key, gemini_contents, temperature, max_tokens, thinking_budget, thinking_level, timeout=turn_timeout
                )
                gemini_contents.append({"role": "model", "parts": meta["raw_parts"]})
            elif provider == "anthropic":
                text, calls, meta = _call_anthropic(
                    model, api_key, anthropic_messages, temperature, max_tokens, thinking_budget, thinking_level, timeout=turn_timeout
                )
                anthropic_messages.append({"role": "assistant", "content": meta["raw_blocks"]})
            elif provider == "openai":
                text, calls, meta = _call_openai(
                    model, api_key, base_url, openai_messages, temperature, max_tokens, timeout=turn_timeout,
                    thinking_budget=thinking_budget, reasoning_effort=thinking_level, seed=seed,
                )
                openai_messages.append(_history_message(meta["raw_message"]))
            else:
                raise ValueError(f"Unsupported provider: {provider!r}")
        except Exception as e:
            error_msg = str(e)
            break

        turn_record: dict[str, Any] = {"turn": turn + 1, "text": text, "tool_calls": [], "usage": meta.get("usage", {})}
        if record_messages and provider == "openai":
            turn_record["raw_message"] = meta["raw_message"]
        if not calls:
            # Allow final JSON answer in text if model stopped without tool call.
            parsed = _extract_json_dict(text)
            if parsed is not None:
                submission = parsed
                trace.append(turn_record)
                break
            trace.append(turn_record)
            if nudges_left > 0:
                nudges_left -= 1
                nudge = (
                    "No tool call or JSON hypothesis was recorded on that turn. "
                    "Please call `fire_laser` for another measurement or call `submit_hypothesis` now with your complete JSON diagnosis."
                )
                if provider == "gemini":
                    gemini_contents.append({"role": "user", "parts": [{"text": nudge}]})
                elif provider == "anthropic":
                    anthropic_messages.append({"role": "user", "content": nudge})
                elif provider == "openai":
                    openai_messages.append({"role": "user", "content": nudge})
                continue
            break

        gemini_resp_parts: list[dict[str, Any]] = []
        anthropic_results: list[dict[str, Any]] = []

        for tc in calls:
            result_str, shots_used, maybe_sub = _execute_tool(
                tc["name"], tc["arguments"], spec, rng, shots_used, max_exp
            )
            # Attach live shot & time budget status so the model wraps up before hitting the wall-clock cap.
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

            turn_record["tool_calls"].append({"name": tc["name"], "arguments": tc["arguments"], "result": result_str})
            if maybe_sub is not None:
                submission = maybe_sub

            if provider == "gemini":
                gemini_resp_parts.append(
                    {"functionResponse": {"name": tc["name"], "response": json.loads(result_str)}}
                )
            elif provider == "anthropic":
                anthropic_results.append(
                    {"type": "tool_result", "tool_use_id": tc["id"], "content": result_str}
                )
            elif provider == "openai":
                openai_messages.append({"role": "tool", "tool_call_id": tc["id"], "content": result_str})

        trace.append(turn_record)
        if submission is not None:
            break

        if provider == "gemini":
            gemini_contents.append({"role": "user", "parts": gemini_resp_parts})
        elif provider == "anthropic":
            anthropic_messages.append({"role": "user", "content": anthropic_results})

    forced = False
    if submission is None and error_msg is None and provider == "openai":
        # Every episode ends graded on the model's own conclusion: when it stops without submitting (turns, nudges
        # or shots used up), one last turn asks for the diagnosis with the reply prefilled into its JSON answer.
        forced = True
        openai_messages.append({"role": "user", "content": _FORCED_SUBMIT_MESSAGE})
        openai_messages.append({"role": "assistant", "content": _FORCED_SUBMIT_PREFIX})
        try:
            text, _, meta = _call_openai(
                model, api_key, base_url, openai_messages, temperature, _FORCED_SUBMIT_MAX_TOKENS,
                timeout=per_turn_timeout_s, continue_final_message=True, seed=seed,
            )
        except Exception as e:
            error_msg = f"forced submit failed: {e}"
        else:
            raw = meta["raw_message"]
            # A reasoning parser may file a continued reply as reasoning when it carries no thinking block.
            text = _FORCED_SUBMIT_PREFIX + (text or raw.get("reasoning_content") or raw.get("reasoning") or "")
            submission = _extract_json_dict(text)
            trace.append({"turn": len(trace) + 1, "text": text, "tool_calls": [], "usage": meta.get("usage", {}),
                          "forced_submit": True})

    grade = grade_hypothesis(spec, submission)
    elapsed_s = round(time.monotonic() - t0, 2)
    recorded = {"messages": openai_messages} if record_messages and provider == "openai" else {}
    return {
        **recorded,
        "id": row.get("id"),
        "difficulty": row.get("difficulty", "medium"),
        "provider": provider,
        "model": model,
        "shots_used": shots_used,
        "max_experiments": max_exp,
        "submitted": submission is not None,
        "forced_submit": forced,
        "timed_out": timed_out,
        "error": error_msg,
        "elapsed_s": elapsed_s,
        "scores": {
            "total": grade.total_score,
            "center": grade.center_score,
            "port_type": grade.port_type_score,
            "port_param": grade.port_param_score,
            "slots": grade.slot_scores,
        },
        "ground_truth": row["box_spec"],
        "submission": submission,
        "trace": trace,
    }


def _stderr(values: list[float]) -> float:
    return float(np.std(values, ddof=1) / np.sqrt(len(values))) if len(values) > 1 else 0.0


def _self_submitted(result: dict[str, Any]) -> bool:
    return bool(result["submitted"]) and not result.get("forced_submit", False)


def _running_line(results: list[dict[str, Any]]) -> str:
    """Mean total score so far (overall with stderr, then per difficulty) and how episodes ended."""
    totals = [r["scores"]["total"] for r in results]
    parts = [f"running n={len(results)} total={np.mean(totals):.3f}±{_stderr(totals):.3f}"]
    for diff in ("easy", "medium", "hard"):
        bucket = [r["scores"]["total"] for r in results if r["difficulty"] == diff]
        if bucket:
            parts.append(f"{diff}={np.mean(bucket):.3f}(n={len(bucket)})")
    self_pct = 100.0 * np.mean([_self_submitted(r) for r in results])
    forced_pct = 100.0 * np.mean([bool(r.get("forced_submit")) for r in results])
    parts.append(f"self-submit={self_pct:.0f}% forced={forced_pct:.0f}%")
    return " | ".join(parts)


def _print_summary(results: list[dict[str, Any]]) -> None:
    by_diff: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in results:
        by_diff[r["difficulty"]].append(r)

    print("\n=== 3D Optical Black-Box Benchmark Summary ===")
    print(f"{'Split':<10} {'N':>4} {'Total':>8} {'SE':>7} {'Center':>8} {'Type':>8} {'Param':>8} {'Shots':>7} "
          f"{'Submit%':>8} {'Self%':>7}")
    print("-" * 84)
    for split in ("easy", "medium", "hard", "ALL"):
        bucket = results if split == "ALL" else by_diff.get(split, [])
        if not bucket:
            continue
        n = len(bucket)
        totals = [r["scores"]["total"] for r in bucket]
        tot = float(np.mean(totals))
        cen = float(np.mean([r["scores"]["center"] for r in bucket]))
        typ = float(np.mean([r["scores"]["port_type"] for r in bucket]))
        par = float(np.mean([r["scores"]["port_param"] for r in bucket]))
        sh = float(np.mean([r["shots_used"] for r in bucket]))
        sub = 100.0 * float(np.mean([1.0 if r["submitted"] else 0.0 for r in bucket]))
        own = 100.0 * float(np.mean([1.0 if _self_submitted(r) else 0.0 for r in bucket]))
        print(f"{split:<10} {n:>4} {tot:>8.3f} {_stderr(totals):>7.3f} {cen:>8.3f} {typ:>8.3f} {par:>8.3f} {sh:>7.1f} "
              f"{sub:>7.1f}% {own:>6.1f}%")


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Gemini / Claude / OpenAI models on 3D Optical Black-Box")
    parser.add_argument("--dataset", type=pathlib.Path, required=True, help="Path to JSONL dataset")
    parser.add_argument("--provider", choices=["gemini", "anthropic", "openai"], required=True)
    parser.add_argument("--model", required=True, help="Model ID (e.g. gemini-2.5-pro, claude-sonnet-4-20250514)")
    parser.add_argument("--base_url", default="https://api.openai.com/v1", help="Base URL for --provider openai")
    parser.add_argument("--api_key_env", default=None, help="Override env var name for API key")
    parser.add_argument("--env_file", type=pathlib.Path, default=_REPO_ROOT / ".env", help="Optional .env file")
    parser.add_argument("--output", type=pathlib.Path, required=True, help="Output JSONL trajectories & scores")
    parser.add_argument("--limit", type=int, default=None, help="Evaluate only the first N rows")
    parser.add_argument("--concurrency", type=int, default=4, help="Parallel episodes")
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=None, help="Sampling seed sent with every openai-provider request")
    parser.add_argument("--max_tokens", type=int, default=4096)
    parser.add_argument("--max_turns", type=int, default=24)
    parser.add_argument("--thinking_budget", type=int, default=None, help="Thinking token budget (Gemini 2.5 / Claude)")
    parser.add_argument("--thinking_level", default=None,
                        help="Thinking level: Gemini 3.x (low, medium, high); openai provider sends it as the chat "
                             "template's reasoning_effort (Inkling 2: none, minimal, low, medium, high, xhigh, max)")
    parser.add_argument("--episode_timeout_s", type=float, default=120.0, help="Hard wall-clock cap per box in seconds (default: 120)")
    parser.add_argument("--per_turn_timeout_s", type=float, default=45.0, help="Hard per-API-call timeout in seconds (default: 45)")
    args = parser.parse_args()

    _load_dotenv(args.env_file)
    default_env = {"gemini": "GEMINI_API_KEY", "anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY"}[args.provider]
    key_env = args.api_key_env or default_env
    api_key = os.environ.get(key_env, "")
    if not api_key and args.provider != "openai":
        raise SystemExit(f"Missing API key in environment variable {key_env}.")

    rows = [json.loads(line) for line in args.dataset.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.limit is not None:
        rows = rows[: args.limit]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as pool:
        futs = [
            pool.submit(
                run_episode,
                row,
                args.provider,
                args.model,
                api_key,
                args.base_url,
                args.temperature,
                args.max_tokens,
                args.max_turns,
                args.thinking_budget,
                args.thinking_level,
                args.episode_timeout_s,
                args.per_turn_timeout_s,
                seed=args.seed,
            )
            for row in rows
        ]
        with args.output.open("w", encoding="utf-8") as out_f:
            for fut in concurrent.futures.as_completed(futs):
                res = fut.result()
                results.append(res)
                out_f.write(json.dumps(res) + "\n")
                out_f.flush()
                print(
                    f"[{len(results)}/{len(rows)}] {res['id']} ({res['difficulty']}): "
                    f"total={res['scores']['total']:.3f} center={res['scores']['center']:.2f} "
                    f"type={res['scores']['port_type']:.2f} param={res['scores']['port_param']:.2f} "
                    f"shots={res['shots_used']}/{res['max_experiments']} turns={len(res['trace'])} "
                    f"end={'forced' if res.get('forced_submit') else 'self' if res['submitted'] else 'none'} "
                    f"({res['elapsed_s']}s)"
                    + (f" ERROR={res['error']}" if res["error"] else ""),
                    flush=True,
                )
                print(f"    {_running_line(results)}", flush=True)

    _print_summary(results)
    print(f"\nSaved full trajectories to {args.output}")


if __name__ == "__main__":
    main()
