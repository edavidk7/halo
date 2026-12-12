#!/usr/bin/env python3
"""Milestone 1 Modal runner: CPU tests, Inkling-2-Mini chat-template probe, and R1 4096 baseline eval.

Usage:
    MODAL_PROFILE=postrainingcomp modal run scripts/environments/optics_rl/modal_baseline_and_tests.py --step all
"""

import json
import os
import pathlib
import subprocess
import time
import urllib.request
from typing import Any

import modal

REPO = pathlib.Path(__file__).resolve().parents[3] if modal.is_local() else pathlib.Path("/workspace")
ARTIFACTS_DIR = REPO / "artifacts" / "optics_rl"
BASE_MODEL = "thinkingmachines/Inkling-2-Mini"

_COMMON_ENV = {
    "HF_HOME": "/mnt/hf-cache",
    "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
    "TMPDIR": "/mnt/halo/tmp",
    "HALO_DATA_ROOT": "/mnt/halo",
    "HF_HUB_OFFLINE": "1",
}

hf_cache_volume = modal.Volume.from_name("halo-inkling2-mini-hf-cache")
runs_volume = modal.Volume.from_name("halo-optics-rl-runs", create_if_missing=True, version=2)

hopper_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.1")
    .entrypoint([])
    .env({**_COMMON_ENV, "PYTHONPATH": "/workspace", "HALO_IN_CONTAINER": "1"})
    .add_local_dir(REPO / "halo", "/workspace/halo", ignore=["**/__pycache__", "**/*.pyc"])
    .add_local_dir(REPO / "tests", "/workspace/tests", ignore=["**/__pycache__", "**/*.pyc"])
    .add_local_dir(REPO / "scripts", "/workspace/scripts", ignore=["**/__pycache__", "**/*.pyc"])
    .add_local_file(REPO / "pyproject.toml", "/workspace/pyproject.toml")
)

vllm_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.34.0rc1.dev1133")
    .entrypoint([])
    .env({**_COMMON_ENV, "VLLM_ENFORCE_STRICT_TOOL_CALLING": "0", "OPENAI_API_KEY": "local"})
    .add_local_dir(REPO / "halo" / "environments", "/workspace/halo/environments", ignore=["**/__pycache__", "**/*.pyc"])
    .add_local_dir(
        REPO / "scripts" / "environments", "/workspace/scripts/environments", ignore=["**/__pycache__", "**/*.pyc"]
    )
)

app = modal.App("optics-rl-m1")

_ENV_STUB = """
import sys, types
for name, rel in (("halo", "halo"), ("halo.environments", "halo/environments"), ("halo.environments.tasks", "halo/environments/tasks")):
    m = types.ModuleType(name); m.__path__ = ["/workspace/" + rel]; sys.modules[name] = m
"""


def _ensure_mnt_dirs() -> None:
    for rel in ("hf/datasets", "tmp", "datasets", "evals"):
        pathlib.Path("/mnt/halo", rel).mkdir(parents=True, exist_ok=True)


@app.function(
    image=hopper_image,
    cpu=4,
    memory=16384,
    volumes={"/mnt/hf-cache": hf_cache_volume, "/mnt/halo": runs_volume},
    timeout=1800,
)
def run_cpu_tests() -> dict[str, Any]:
    """Run optical black-box CPU tests and ruff check inside halo:hopper-1.3.1."""
    _ensure_mnt_dirs()
    env = {**os.environ, "PYTHONPATH": "/workspace"}

    pytest_res = subprocess.run(
        ["pytest", "-m", "cpu", "tests/cpu/environments/test_optical_black_box.py", "-v"],
        cwd="/workspace",
        env=env,
        capture_output=True,
        text=True,
    )
    ruff_res = subprocess.run(
        ["ruff", "check", "scripts/environments/optics_rl/"],
        cwd="/workspace",
        env=env,
        capture_output=True,
        text=True,
    )
    log_text = (
        "=== pytest -m cpu tests/cpu/environments/test_optical_black_box.py -v ===\n"
        f"{pytest_res.stdout}\n{pytest_res.stderr}\n"
        f"pytest_exit_code={pytest_res.returncode}\n\n"
        "=== ruff check scripts/environments/optics_rl/ ===\n"
        f"{ruff_res.stdout}\n{ruff_res.stderr}\n"
        f"ruff_exit_code={ruff_res.returncode}\n"
    )
    return {
        "pytest_returncode": pytest_res.returncode,
        "ruff_returncode": ruff_res.returncode,
        "log": log_text,
    }


def _build_synthetic_trajectory(num_turns: int, system_prompt: str, task_prompt: str) -> list[dict[str, Any]]:
    """Build a realistic multi-turn optical_black_box message history for length and rendering checks."""
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": task_prompt},
    ]
    sample_obs = json.dumps(
        {
            "input": {
                "port": "+x",
                "offset_u_mm": 0.0,
                "offset_v_mm": 0.0,
                "angle_u_deg": 0.0,
                "angle_v_deg": 0.0,
                "wavelength_nm": 532.0,
                "polarization_mode": "linear",
                "polarization_angle_deg": 0.0,
                "screen_distance_mm": 100.0,
                "analyzer_angle_deg": None,
            },
            "ports": {
                "-x": {
                    "peaks": [
                        {
                            "u_mm": 0.012,
                            "v_mm": -0.023,
                            "intensity_mw": 4.98,
                            "spot_width_u_mm": 2.01,
                            "spot_width_v_mm": 1.99,
                            "polarization_angle_deg": 45.1,
                            "degree_of_linear_polarization": 0.99,
                        }
                    ]
                },
                "+y": {
                    "peaks": [
                        {
                            "u_mm": -0.008,
                            "v_mm": 0.015,
                            "intensity_mw": 4.95,
                            "spot_width_u_mm": 1.98,
                            "spot_width_v_mm": 2.02,
                            "polarization_angle_deg": 135.0,
                            "degree_of_linear_polarization": 0.98,
                        }
                    ]
                },
            },
            "budget": {"shots_used": 1, "shots_remaining": 15, "time_remaining_s": 3500.0},
        }
    )
    ports = ["+x", "-x", "+y", "-y", "+z", "-z"]
    for t in range(num_turns):
        call_id = f"call_hist_{t}"
        args = json.dumps(
            {
                "port": ports[t % len(ports)],
                "wavelength_nm": 532,
                "screen_distance_mm": 100,
                "polarization_mode": "linear",
                "polarization_angle_deg": (t * 45) % 180,
            }
        )
        messages.append(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": call_id, "type": "function", "function": {"name": "fire_laser", "arguments": args}}],
            }
        )
        messages.append({"role": "tool", "tool_call_id": call_id, "content": sample_obs})
    return messages


@app.function(
    image=hopper_image,
    cpu=4,
    memory=32768,
    volumes={"/mnt/hf-cache": hf_cache_volume, "/mnt/halo": runs_volume},
    timeout=1800,
)
def run_template_probe(matched9_first_row_json: str) -> dict[str, Any]:
    """Probe Inkling-2-Mini chat template prefix invariants, generation prompt gap, and trajectory lengths."""
    from transformers import AutoTokenizer  # noqa: PLC0415

    from halo.data.chat_render import (  # noqa: PLC0415
        find_generation_prompt_gap,
        probe_tokenizer_specials,
        render_chat_template,
        resolve_template_conversation,
        supports_wire_form_arguments,
    )
    from halo.data.pipeline.prompt_completion import (  # noqa: PLC0415
        render_prompt_completions,
        tokenize_prompt_completions,
    )
    from halo.environments.tasks.optics.prompts import SYSTEM_PROMPT  # noqa: PLC0415
    from scripts.environments.benchmark_optics import _TOOLS_CANONICAL, _history_message  # noqa: PLC0415

    _ensure_mnt_dirs()
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, local_files_only=True)
    if tokenizer.pad_token is None and "<|endoftext|>" in tokenizer.get_vocab():
        tokenizer.pad_token = "<|endoftext|>"

    tools = [{"type": "function", "function": t} for t in _TOOLS_CANONICAL]
    row0 = json.loads(matched9_first_row_json)
    task_prompt = row0["prompt"]

    # Historical turn constructed via _history_message (strips reasoning_content from past assistant turns).
    past_raw = {
        "role": "assistant",
        "content": "",
        "reasoning_content": "Thinking that should be stripped in history.",
        "tool_calls": [
            {
                "id": "call_hist_0",
                "type": "function",
                "function": {
                    "name": "fire_laser",
                    "arguments": json.dumps({"port": "+x", "wavelength_nm": 532, "screen_distance_mm": 100}),
                },
            }
        ],
    }
    prompt_turn0 = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": task_prompt},
    ]
    prompt_multiturn = [
        *prompt_turn0,
        _history_message(past_raw),
        {
            "role": "tool",
            "tool_call_id": "call_hist_0",
            "content": json.dumps({"ports": {"-x": {"peaks": [{"u_mm": 0.0, "v_mm": 0.0, "intensity_mw": 5.0}]}}}),
        },
    ]

    sample_hypothesis = json.dumps(
        {
            "center": {"kind": "empty"},
            "ports": {
                "+x": {"kind": "empty"},
                "-x": {"kind": "empty"},
                "+y": {"kind": "empty"},
                "-y": {"kind": "empty"},
                "+z": {"kind": "empty"},
                "-z": {"kind": "empty"},
            },
        }
    )
    completions: dict[str, list[dict[str, Any]]] = {
        "reasoning_plus_fire_laser": [
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": "Let us test +z with circular polarization to check waveplates.",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "fire_laser",
                            "arguments": json.dumps({"port": "+z", "polarization_mode": "circular_right"}),
                        },
                    }
                ],
            }
        ],
        "reasoning_plus_submit_hypothesis": [
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": "All seven slots are now determined with high confidence.",
                "tool_calls": [
                    {
                        "id": "call_2",
                        "type": "function",
                        "function": {
                            "name": "submit_hypothesis",
                            "arguments": json.dumps({"hypothesis_json": sample_hypothesis}),
                        },
                    }
                ],
            }
        ],
        "reasoning_plus_plain_content": [
            {
                "role": "assistant",
                "content": f"My final diagnosis:\n```json\n{sample_hypothesis}\n```",
                "reasoning_content": "Summarizing final findings from all beam paths.",
            }
        ],
        "plain_content_only": [
            {
                "role": "assistant",
                "content": "Final answer ready.",
            }
        ],
    }

    def _probe_prompt_suite(prompt_msgs: list[dict[str, Any]]) -> dict[str, Any]:
        p_false = render_chat_template(tokenizer, prompt_msgs, add_generation_prompt=False, tools=tools)
        p_true = render_chat_template(tokenizer, prompt_msgs, add_generation_prompt=True, tools=tools)
        per_comp: dict[str, Any] = {}
        for name, comp in completions.items():
            full_false = render_chat_template(tokenizer, prompt_msgs + comp, add_generation_prompt=False, tools=tools)
            starts_false = full_false.startswith(p_false)
            starts_true = full_false.startswith(p_true)
            common_false = len(os.path.commonprefix([p_false, full_false]))
            common_true = len(os.path.commonprefix([p_true, full_false]))
            rpc_ok = True
            rpc_err = None
            try:
                render_prompt_completions(
                    lambda conv: render_chat_template(tokenizer, conv, add_generation_prompt=False, tools=tools),
                    prompt_msgs,
                    [(name, comp)],
                )
            except Exception as exc:
                rpc_ok = False
                rpc_err = str(exc)
            per_comp[name] = {
                "render_prompt_completions_ok": rpc_ok,
                "render_prompt_completions_error": rpc_err,
                "starts_with_add_gen_false": starts_false,
                "diff_add_gen_false": None
                if starts_false
                else {"prompt_tail": p_false[common_false:], "full_tail": full_false[common_false : common_false + 300]},
                "starts_with_add_gen_true": starts_true,
                "diff_add_gen_true": None
                if starts_true
                else {"prompt_tail": p_true[common_true:], "full_tail": full_false[common_true : common_true + 300]},
                "completion_after_common_true": full_false[len(p_true) : len(p_true) + 300] if starts_true else None,
            }
        return {
            "prompt_add_gen_false_tail": p_false[-200:],
            "prompt_add_gen_true_tail": p_true[-200:],
            "completions": per_comp,
        }

    specials = probe_tokenizer_specials(tokenizer)
    gen_gap_default = find_generation_prompt_gap(tokenizer)
    wire_no_tools = supports_wire_form_arguments(tokenizer, with_tools=False)
    wire_with_tools = supports_wire_form_arguments(tokenizer, with_tools=True)
    resolved_sample = resolve_template_conversation(tokenizer, prompt_multiturn, with_tools=True)

    eos_ids = frozenset(
        tid
        for tid in (
            tokenizer.eos_token_id,
            tokenizer.convert_tokens_to_ids("<|end_message|>")
            if "<|end_message|>" in tokenizer.get_vocab()
            else None,
            tokenizer.convert_tokens_to_ids("<|endoftext|>")
            if "<|endoftext|>" in tokenizer.get_vocab()
            else None,
        )
        if tid is not None
    )

    trajectory_lengths: dict[str, Any] = {}
    for n_turns in (6, 12):
        traj_prompt = _build_synthetic_trajectory(n_turns, SYSTEM_PROMPT, task_prompt)
        p_txt, c_txts = render_prompt_completions(
            lambda conv: render_chat_template(tokenizer, conv, add_generation_prompt=False, tools=tools),
            traj_prompt,
            [("reasoning_plus_fire_laser", completions["reasoning_plus_fire_laser"])],
        )
        p_txt_true = render_chat_template(tokenizer, traj_prompt, add_generation_prompt=True, tools=tools)
        long_reasoning = "Step-by-step physics deduction: " + ("beam deflection and polarization analysis. " * 400)
        long_comp = [
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": long_reasoning,
                "tool_calls": completions["reasoning_plus_fire_laser"][0]["tool_calls"],
            }
        ]
        _, long_c_txts = render_prompt_completions(
            lambda conv: render_chat_template(tokenizer, conv, add_generation_prompt=False, tools=tools),
            traj_prompt,
            [("long_reasoning_call", long_comp)],
        )
        p_ids, short_c_ids = tokenize_prompt_completions(
            p_txt,
            c_txts,
            tokenizer,
            max_prompt_length=10240,
            max_completion_length=6144,
            truncation_mode="keep_end",
            joint_boundary=True,
            eos_token_ids=eos_ids,
        )
        _, long_c_ids = tokenize_prompt_completions(
            p_txt,
            long_c_txts,
            tokenizer,
            max_prompt_length=10240,
            max_completion_length=6144,
            truncation_mode="keep_end",
            joint_boundary=True,
            eos_token_ids=eos_ids,
        )
        raw_p_len = len(tokenizer(p_txt, add_special_tokens=False)["input_ids"])
        raw_long_c_len = len(tokenizer(long_c_txts[0], add_special_tokens=False)["input_ids"])
        trajectory_lengths[f"{n_turns}_turns"] = {
            "render_prompt_completions_ok": True,
            "prompt_add_gen_true_tokens": len(tokenizer(p_txt_true, add_special_tokens=False)["input_ids"]),
            "prompt_add_gen_false_tokens": raw_p_len,
            "tokenized_prompt_tokens": len(p_ids),
            "fits_max_prompt_10240": raw_p_len <= 10240,
            "short_completion_tokens": len(short_c_ids[0]),
            "long_4096_reasoning_completion_tokens": raw_long_c_len,
            "tokenized_long_completion_tokens": len(long_c_ids[0]),
            "fits_max_completion_6144": raw_long_c_len <= 6144,
            "total_tokens_with_long_reasoning": raw_p_len + raw_long_c_len,
            "fits_total_16384": (raw_p_len + raw_long_c_len) <= 16384,
        }

    return {
        "model": BASE_MODEL,
        "tokenizer_class": type(tokenizer).__name__,
        "eos_token": tokenizer.eos_token,
        "eos_token_id": tokenizer.eos_token_id,
        "pad_token": tokenizer.pad_token,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_ids_checked": sorted(eos_ids),
        "chat_template": str(getattr(tokenizer, "chat_template", "")),
        "specials": {
            "adds_leading_bos": specials.adds_leading_bos,
            "trailing_special_ids": list(specials.trailing_special_ids),
            "trailing_special_text": specials.trailing_special_text,
        },
        "supports_wire_form_arguments": {
            "with_tools_false": wire_no_tools,
            "with_tools_true": wire_with_tools,
        },
        "resolved_arguments_is_dict": isinstance(
            resolved_sample[2]["tool_calls"][0]["function"]["arguments"], dict
        ),
        "find_generation_prompt_gap_default": list(gen_gap_default) if gen_gap_default is not None else None,
        "turn0_probe": _probe_prompt_suite(prompt_turn0),
        "multiturn_probe": _probe_prompt_suite(prompt_multiturn),
        "trajectory_lengths": trajectory_lengths,
    }


@app.function(
    image=vllm_image,
    gpu="H200",
    cpu=16,
    memory=65536,
    volumes={"/mnt/hf-cache": hf_cache_volume, "/mnt/halo": runs_volume},
    timeout=4 * 3600,
)
def run_baseline_4096(matched9_jsonl: str, concurrency: int = 9) -> dict[str, Any]:
    """Serve Inkling-2-Mini via vLLM on 1x H200 and run benchmark_optics.py at thinking_budget=4096."""
    _ensure_mnt_dirs()
    ds_path = pathlib.Path("/mnt/halo/datasets/matched9.jsonl")
    ds_path.write_text(matched9_jsonl, encoding="utf-8")
    out_path = pathlib.Path("/mnt/halo/evals/baseline_4096_matched9.jsonl")
    vllm_log_path = pathlib.Path("/mnt/halo/evals/baseline_4096_vllm.log")

    vllm_log = vllm_log_path.open("w", encoding="utf-8")  # noqa: SIM115
    server = subprocess.Popen(
        [
            "vllm",
            "serve",
            BASE_MODEL,
            "--port",
            "8000",
            "--served-model-name",
            "policy",
            "--max-model-len",
            "65536",
            "--gpu-memory-utilization",
            "0.85",
            "--moe-backend",
            "triton",
            "--enable-prefix-caching",
            "--quantization",
            "inkling2",
            "--enable-auto-tool-choice",
            "--tool-call-parser",
            "inkling",
            "--reasoning-parser",
            "inkling",
        ],
        stdout=vllm_log,
        stderr=subprocess.STDOUT,
    )

    try:
        for _ in range(360):
            if server.poll() is not None:
                raise RuntimeError("vllm exited prematurely:\n" + vllm_log_path.read_text(encoding="utf-8")[-4000:])
            try:
                urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=5)
                break
            except Exception:
                time.sleep(5)
        else:
            raise RuntimeError("vllm health check timed out after 1800s")

        t0 = time.time()
        cmd = _ENV_STUB + (
            f"import runpy; sys.argv = ['b', '--dataset', '{ds_path}', '--provider', 'openai', "
            f"'--base_url', 'http://127.0.0.1:8000/v1', '--model', 'policy', '--output', '{out_path}', "
            f"'--concurrency', '{concurrency}', '--temperature', '0.2', '--max_tokens', '8192', "
            f"'--max_turns', '24', '--thinking_budget', '4096', '--episode_timeout_s', '3600', "
            f"'--per_turn_timeout_s', '900']\n"
            "runpy.run_path('/workspace/scripts/environments/benchmark_optics.py', run_name='__main__')"
        )
        res = subprocess.run(["python", "-c", cmd], capture_output=True, text=True)
        elapsed_s = time.time() - t0
    finally:
        server.terminate()
        try:
            server.wait(timeout=30)
        except subprocess.TimeoutExpired:
            server.kill()
        vllm_log.close()

    bench_log = res.stdout + "\n" + res.stderr
    pathlib.Path("/mnt/halo/evals/baseline_4096_benchmark.log").write_text(bench_log, encoding="utf-8")
    jsonl_text = out_path.read_text(encoding="utf-8") if out_path.exists() else ""
    runs_volume.commit()

    return {
        "returncode": res.returncode,
        "elapsed_s": round(elapsed_s, 1),
        "benchmark_log": bench_log,
        "jsonl_text": jsonl_text,
    }


@app.local_entrypoint()
def main(step: str = "all", concurrency: int = 9) -> None:
    """Run requested Milestone 1 steps ('cpu', 'probe', 'baseline', or 'all')."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    matched9_path = ARTIFACTS_DIR / "matched9.jsonl"
    if step in ("probe", "baseline", "all") and not matched9_path.exists():
        raise FileNotFoundError(
            f"{matched9_path} not found. Run `python3 scripts/environments/optics_rl/prepare_datasets.py` first."
        )

    if step in ("cpu", "all"):
        print("\n[M1a] Running CPU tests & ruff inside halo:hopper-1.3.1 ...")
        cpu_res = run_cpu_tests.remote()
        (ARTIFACTS_DIR / "cpu_tests.log").write_text(cpu_res["log"], encoding="utf-8")
        print(cpu_res["log"])
        if cpu_res["pytest_returncode"] != 0:
            raise SystemExit(f"CPU tests failed with exit code {cpu_res['pytest_returncode']}")
        if cpu_res["ruff_returncode"] != 0:
            raise SystemExit(f"ruff check failed with exit code {cpu_res['ruff_returncode']}")

    if step in ("probe", "all"):
        print("\n[M1b] Running Inkling-2-Mini chat-template probe inside halo:hopper-1.3.1 ...")
        first_row = matched9_path.read_text(encoding="utf-8").splitlines()[0]
        probe_res = run_template_probe.remote(first_row)
        probe_path = ARTIFACTS_DIR / "template_probe.json"
        probe_path.write_text(json.dumps(probe_res, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(probe_res, indent=2))

    if step in ("baseline", "all"):
        print("\n[M1c] Running R1 4096 thinking-budget baseline on 1x H200 (vLLM) ...")
        matched9_text = matched9_path.read_text(encoding="utf-8")
        base_res = run_baseline_4096.remote(matched9_text, concurrency=concurrency)
        print(f"Benchmark exited {base_res['returncode']} in {base_res['elapsed_s']}s")
        print(base_res["benchmark_log"])
        if base_res["returncode"] != 0:
            raise SystemExit(f"Baseline eval failed with exit code {base_res['returncode']}")
        out_jsonl = ARTIFACTS_DIR / "baseline_4096_matched9.jsonl"
        out_jsonl.write_text(base_res["jsonl_text"], encoding="utf-8")
        expected_ids = {json.loads(line)["id"] for line in matched9_text.splitlines() if line.strip()}
        actual_rows = [json.loads(line) for line in base_res["jsonl_text"].splitlines() if line.strip()]
        actual_ids = {r["id"] for r in actual_rows}
        if len(actual_rows) != 9 or actual_ids != expected_ids:
            raise SystemExit(f"Expected 9 matched IDs {sorted(expected_ids)}, got {sorted(actual_ids)}")
        print(f"Verified 9 matched rows saved to {out_jsonl}")
