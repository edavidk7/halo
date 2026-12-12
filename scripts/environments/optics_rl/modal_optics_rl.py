#!/usr/bin/env python3
"""Milestone 2 Modal runner: 2-round Iterative Offline GRPO RL for Inkling-2-Mini on 3D Optical Black-Box.

Usage:
    MODAL_PROFILE=postrainingcomp modal run scripts/environments/optics_rl/modal_optics_rl.py
"""

from __future__ import annotations

import json
import os
import pathlib
import re
import shutil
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
    .env(
        {
            **_COMMON_ENV,
            "PYTHONPATH": "/workspace",
            "HALO_IN_CONTAINER": "1",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
    )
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

app = modal.App("optics-rl-m2")

_ENV_STUB = """
import sys, types
for name, rel in (("halo", "halo"), ("halo.environments", "halo/environments"), ("halo.environments.tasks", "halo/environments/tasks")):
    m = types.ModuleType(name); m.__path__ = ["/workspace/" + rel]; sys.modules[name] = m
"""


def _ensure_mnt_dirs() -> None:
    for rel in ("hf/datasets", "tmp", "datasets", "evals", "runs"):
        pathlib.Path("/mnt/halo", rel).mkdir(parents=True, exist_ok=True)


def _resolve_base_snapshot_dir() -> str:
    """Resolve `BASE_MODEL`'s cached HF snapshot directory without `.resolve()` (entries symlink into `blobs/`)."""
    from huggingface_hub import try_to_load_from_cache  # noqa: PLC0415

    cfg_path = try_to_load_from_cache(BASE_MODEL, "config.json")
    if not isinstance(cfg_path, str):
        raise FileNotFoundError(
            f"Cached config.json not found for {BASE_MODEL!r} under HF_HOME={os.environ.get('HF_HOME', '')!r}"
        )
    snapshot_dir = pathlib.Path(cfg_path).parent
    if not snapshot_dir.is_dir() or not (snapshot_dir / "model.safetensors.index.json").is_file():
        raise FileNotFoundError(
            f"Resolved snapshot directory {snapshot_dir} for {BASE_MODEL!r} is missing model.safetensors.index.json"
        )
    return str(snapshot_dir)


def _shard_keys(shard: pathlib.Path) -> set[str]:
    with shard.open("rb") as f:
        header = json.loads(f.read(int.from_bytes(f.read(8), "little")))
    return {k for k in header if k != "__metadata__"}


def _export_for_vllm(merged_dir: str) -> str:
    """Write `<merged_dir>_vllm` by swapping merged non-expert tensors into the release's NVFP4/MXFP8 layout."""
    from safetensors import safe_open  # noqa: PLC0415
    from safetensors.torch import load_file, save_file  # noqa: PLC0415

    release = pathlib.Path(_resolve_base_snapshot_dir())
    src, dst = pathlib.Path(merged_dir), pathlib.Path(merged_dir + "_vllm")
    merged_files = {k: f for f in src.glob("*.safetensors") for k in _shard_keys(f)}
    release_keys = {k for f in release.glob("*.safetensors") for k in _shard_keys(f)}
    unknown = sorted(k for k in merged_files if k not in release_keys)
    if unknown:
        raise RuntimeError(f"Merged tensors absent from release (vLLM would fail): {unknown[:5]}")
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    handles = {f: safe_open(f, "pt") for f in set(merged_files.values())}
    try:
        for f in release.iterdir():
            if f.suffix == ".safetensors":
                tensors = load_file(f)
                for k, t in tensors.items():
                    if k in merged_files and ".mlp.experts." not in k:
                        tensors[k] = handles[merged_files[k]].get_tensor(k).to(t.dtype)
                save_file(tensors, dst / f.name, metadata={"format": "pt"})
            elif f.is_file():
                shutil.copy2(f, dst / f.name)
    finally:
        for h in handles.values():
            del h
    return str(dst)


def _run_streaming(cmd: list[str], log_path: pathlib.Path, cwd: str = "/workspace") -> tuple[int, str]:
    """Run a subprocess, streaming combined stdout/stderr live and persisting to `log_path`."""
    print(f"$ {' '.join(cmd)}", flush=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    with log_path.open("w", encoding="utf-8") as lf:
        proc = subprocess.Popen(
            cmd,
            cwd=cwd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="", flush=True)
            lf.write(line)
            lines.append(line)
        rc = proc.wait()
    return rc, "".join(lines)


@app.function(
    image=vllm_image,
    gpu="H200",
    cpu=16,
    memory=65536,
    volumes={"/mnt/hf-cache": hf_cache_volume, "/mnt/halo": runs_volume},
    timeout=4 * 3600,
)
def collect_round_rollouts(
    *,
    run_name: str,
    round_idx: int,
    model_path: str,
    boxes_jsonl: str,
    group_size: int = 4,
    fork_turns: int = 3,
    concurrency: int = 24,
    temperature: float = 0.7,
    max_num_seqs: int = 48,
) -> dict[str, Any]:
    """Serve `model_path` via vLLM on 1x H200 and run `rollout_collector.py` for one round."""
    runs_volume.reload()
    _ensure_mnt_dirs()

    round_dir = pathlib.Path("/mnt/halo/runs") / run_name / f"round{round_idx}"
    data_dir = round_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    ds_path = round_dir / f"round{round_idx}_boxes.jsonl"
    ds_path.write_text(boxes_jsonl, encoding="utf-8")
    vllm_log_path = round_dir / "vllm_rollout.log"

    if model_path != BASE_MODEL and not pathlib.Path(model_path).exists():
        raise FileNotFoundError(f"Served checkpoint path does not exist: {model_path}")

    vllm_log = vllm_log_path.open("w", encoding="utf-8")  # noqa: SIM115
    server = subprocess.Popen(
        [
            "vllm",
            "serve",
            model_path,
            "--port",
            "8000",
            "--served-model-name",
            "policy",
            "--max-model-len",
            "65536",
            "--max-num-seqs",
            str(max_num_seqs),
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
        t_vllm = time.monotonic()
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
        print(f"[round {round_idx}] vLLM healthy in {time.monotonic() - t_vllm:.1f}s ({model_path})", flush=True)

        cmd = _ENV_STUB + (
            f"import runpy; sys.argv = ['rollout_collector', "
            f"'--dataset', '{ds_path}', "
            f"'--base_url', 'http://127.0.0.1:8000/v1', "
            f"'--model', 'policy', "
            f"'--tokenizer_path', '{BASE_MODEL}', "
            f"'--out_dir', '{data_dir}', "
            f"'--round_idx', '{round_idx}', "
            f"'--group_size', '{group_size}', "
            f"'--fork_turns', '{fork_turns}', "
            f"'--concurrency', '{concurrency}', "
            f"'--temperature', '{temperature}', "
            f"'--max_tokens', '8192', "
            f"'--max_turns', '24', "
            f"'--thinking_budget', '4096', "
            f"'--episode_timeout_s', '3600', "
            f"'--per_turn_timeout_s', '900']\n"
            "runpy.run_path('/workspace/scripts/environments/optics_rl/rollout_collector.py', run_name='__main__')"
        )
        res = subprocess.run(["python", "-c", cmd], capture_output=False, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"rollout_collector exited with code {res.returncode}")
    finally:
        server.terminate()
        try:
            server.wait(timeout=60)
        except subprocess.TimeoutExpired:
            server.kill()
        vllm_log.close()

    summary_path = data_dir / "rollout_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    runs_volume.commit()
    return summary


@app.function(
    image=hopper_image,
    gpu="H200",
    cpu=16,
    memory=131072,
    volumes={"/mnt/hf-cache": hf_cache_volume, "/mnt/halo": runs_volume},
    timeout=4 * 3600,
)
def train_and_merge_round(
    *,
    run_name: str,
    round_idx: int,
    model_name_or_path: str,
    learning_rate: float = 2.0e-5,
    kl_beta: float = 0.05,
    num_train_epochs: float = 2.0,
) -> dict[str, Any]:
    """Train Offline GRPO LoRA for one round, verify adapter, merge to bf16, and export `_vllm` checkpoint."""
    import yaml  # noqa: PLC0415

    runs_volume.reload()
    _ensure_mnt_dirs()

    resolved_model_path = _resolve_base_snapshot_dir() if model_name_or_path == BASE_MODEL else model_name_or_path

    round_dir = pathlib.Path("/mnt/halo/runs") / run_name / f"round{round_idx}"
    grpo_ds = round_dir / "data" / "offline_grpo.jsonl"
    if not grpo_ds.exists():
        raise FileNotFoundError(f"Missing rollout dataset: {grpo_ds}")

    n_groups = sum(1 for line in grpo_ds.read_text(encoding="utf-8").splitlines() if line.strip())
    if n_groups < 4:
        raise RuntimeError(f"Round {round_idx} has only {n_groups} non-degenerate groups; need >= 4 for train/test")

    # Guarantee >= 2 groups land in `test` while keeping >= 75-90% in `train`.
    test_size = max(0.10, min(0.25, round(2.0 / n_groups + 0.02, 2)))
    if int(round(n_groups * test_size)) < 2:
        test_size = min(0.30, round(2.01 / n_groups, 2))

    ckpt_dir = round_dir / "ckpt_grpo_lora"
    if ckpt_dir.exists():
        shutil.rmtree(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    template = pathlib.Path("/workspace/scripts/environments/optics_rl/inkling2_mini_optics_offline_grpo.yaml")
    cfg = yaml.safe_load(template.read_text(encoding="utf-8"))
    cfg.update(
        {
            "model_name_or_path": resolved_model_path,
            "dataset": str(grpo_ds),
            "test_size": test_size,
            "output_dir": str(ckpt_dir),
            "learning_rate": learning_rate,
            "kl_beta": kl_beta,
            "num_train_epochs": num_train_epochs,
        }
    )
    cfg_path = round_dir / "offline_grpo.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    t_train = time.monotonic()
    trainer_log_path = round_dir / "trainer.log"
    rc, log_text = _run_streaming(
        ["python", "scripts/training/grpo/offline.py", str(cfg_path), "--report_to=none"],
        trainer_log_path,
    )
    train_elapsed_s = round(time.monotonic() - t_train, 1)
    if rc != 0:
        raise RuntimeError(f"Round {round_idx} Offline GRPO exited with code {rc}")

    ckpts = sorted(ckpt_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
    adapter_dir = ckpts[-1] if ckpts else ckpt_dir
    if not (adapter_dir / "adapter_model.safetensors").exists():
        raise FileNotFoundError(f"Expected adapter_model.safetensors in {adapter_dir}")

    trainer_state: dict[str, Any] = {}
    state_path = adapter_dir / "trainer_state.json"
    if state_path.exists():
        trainer_state = json.loads(state_path.read_text(encoding="utf-8"))

    kept_lines = _extract_kept_group_logs(log_text)

    merged_dir = round_dir / "ckpt_grpo_merged"
    if merged_dir.exists():
        shutil.rmtree(merged_dir)

    t_merge = time.monotonic()
    merge_log_path = round_dir / "merge.log"
    rc_merge, _ = _run_streaming(
        [
            "python",
            "scripts/after_training/merge_peft_adapters.py",
            "--adapter_dir",
            str(adapter_dir),
            "--output_dir",
            str(merged_dir),
        ],
        merge_log_path,
    )
    merge_elapsed_s = round(time.monotonic() - t_merge, 1)
    if rc_merge != 0:
        raise RuntimeError(f"Round {round_idx} merge_peft_adapters exited with code {rc_merge}")

    t_export = time.monotonic()
    vllm_dir = _export_for_vllm(str(merged_dir))
    export_elapsed_s = round(time.monotonic() - t_export, 1)
    print(f"[round {round_idx}] Exported vLLM checkpoint to {vllm_dir} in {export_elapsed_s}s", flush=True)

    runs_volume.commit()

    return {
        "round": round_idx,
        "model_name_or_path": resolved_model_path,
        "n_groups_input": n_groups,
        "test_size": test_size,
        "kept_group_logs": kept_lines,
        "adapter_dir": str(adapter_dir),
        "merged_dir": str(merged_dir),
        "vllm_dir": vllm_dir,
        "train_elapsed_s": train_elapsed_s,
        "merge_elapsed_s": merge_elapsed_s,
        "export_elapsed_s": export_elapsed_s,
        "global_step": trainer_state.get("global_step"),
        "log_history": trainer_state.get("log_history", []),
        "trainer_log": log_text,
    }


def _extract_kept_group_logs(log_text: str) -> list[str]:
    kept_lines = re.findall(r"(?:drop_degenerate_groups|Kept)\s*:?\s*kept\s+\d+/\d+[^\n]*", log_text, re.IGNORECASE)
    if not kept_lines:
        kept_lines = [line.strip() for line in log_text.splitlines() if "kept " in line.lower() and "group" in line.lower()]
    return kept_lines


@app.function(
    image=hopper_image,
    cpu=2,
    memory=4096,
    volumes={"/mnt/hf-cache": hf_cache_volume, "/mnt/halo": runs_volume},
    timeout=300,
)
def check_round_state(run_name: str, round_idx: int) -> dict[str, Any]:
    """Check whether rollouts and/or merged+vLLM checkpoints already exist on `runs_volume` for `round_idx`."""
    runs_volume.reload()
    round_dir = pathlib.Path("/mnt/halo/runs") / run_name / f"round{round_idx}"
    grpo_ds = round_dir / "data" / "offline_grpo.jsonl"
    roll_summary_path = round_dir / "data" / "rollout_summary.json"
    has_rollouts = (
        grpo_ds.is_file()
        and grpo_ds.stat().st_size > 0
        and roll_summary_path.is_file()
        and roll_summary_path.stat().st_size > 0
    )
    rollout_summary = json.loads(roll_summary_path.read_text(encoding="utf-8")) if has_rollouts else None

    merged_dir = round_dir / "ckpt_grpo_merged"
    vllm_dir = round_dir / "ckpt_grpo_merged_vllm"
    has_checkpoints = (merged_dir / "config.json").is_file() and (vllm_dir / "config.json").is_file()

    train_res: dict[str, Any] | None = None
    if has_checkpoints:
        ckpt_dir = round_dir / "ckpt_grpo_lora"
        ckpts = sorted(ckpt_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
        adapter_dir = ckpts[-1] if ckpts else ckpt_dir
        trainer_state: dict[str, Any] = {}
        state_path = adapter_dir / "trainer_state.json"
        if state_path.exists():
            trainer_state = json.loads(state_path.read_text(encoding="utf-8"))
        trainer_log_path = round_dir / "trainer.log"
        log_text = trainer_log_path.read_text(encoding="utf-8") if trainer_log_path.exists() else ""
        n_groups = (
            sum(1 for line in grpo_ds.read_text(encoding="utf-8").splitlines() if line.strip())
            if grpo_ds.is_file()
            else 0
        )
        train_res = {
            "round": round_idx,
            "model_name_or_path": None,
            "n_groups_input": n_groups,
            "test_size": None,
            "kept_group_logs": _extract_kept_group_logs(log_text),
            "adapter_dir": str(adapter_dir),
            "merged_dir": str(merged_dir),
            "vllm_dir": str(vllm_dir),
            "train_elapsed_s": None,
            "merge_elapsed_s": None,
            "export_elapsed_s": None,
            "global_step": trainer_state.get("global_step"),
            "log_history": trainer_state.get("log_history", []),
            "trainer_log": log_text,
        }

    return {
        "has_rollouts": has_rollouts,
        "rollout_summary": rollout_summary,
        "has_checkpoints": has_checkpoints,
        "train_res": train_res,
    }


@app.function(
    image=vllm_image,
    gpu="H200",
    cpu=16,
    memory=65536,
    volumes={"/mnt/hf-cache": hf_cache_volume, "/mnt/halo": runs_volume},
    timeout=4 * 3600,
)
def evaluate_checkpoint(
    *,
    eval_name: str,
    model_path: str,
    dataset_jsonl: str,
    concurrency: int = 9,
) -> dict[str, Any]:
    """Serve `model_path` via vLLM on 1x H200 and run `benchmark_optics.py` with pinned R1 settings."""
    runs_volume.reload()
    _ensure_mnt_dirs()

    served_path = _resolve_base_snapshot_dir() if model_path == BASE_MODEL else model_path
    if not pathlib.Path(served_path).exists():
        raise FileNotFoundError(f"Evaluated model path does not exist: {served_path}")

    ds_path = pathlib.Path("/mnt/halo/evals") / f"{eval_name}_dataset.jsonl"
    ds_path.write_text(dataset_jsonl, encoding="utf-8")
    out_path = pathlib.Path("/mnt/halo/evals") / f"{eval_name}.jsonl"
    vllm_log_path = pathlib.Path("/mnt/halo/evals") / f"{eval_name}_vllm.log"
    bench_log_path = pathlib.Path("/mnt/halo/evals") / f"{eval_name}_benchmark.log"

    vllm_log = vllm_log_path.open("w", encoding="utf-8")  # noqa: SIM115
    server = subprocess.Popen(
        [
            "vllm",
            "serve",
            served_path,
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
        t_vllm = time.monotonic()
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
        print(f"[eval {eval_name}] vLLM healthy in {time.monotonic() - t_vllm:.1f}s ({served_path})", flush=True)

        t0 = time.monotonic()
        cmd = _ENV_STUB + (
            f"import runpy; sys.argv = ['benchmark_optics', '--dataset', '{ds_path}', '--provider', 'openai', "
            f"'--base_url', 'http://127.0.0.1:8000/v1', '--model', 'policy', '--output', '{out_path}', "
            f"'--concurrency', '{concurrency}', '--temperature', '0.2', '--max_tokens', '8192', "
            f"'--max_turns', '24', '--thinking_budget', '4096', '--episode_timeout_s', '3600', "
            f"'--per_turn_timeout_s', '900']\n"
            "runpy.run_path('/workspace/scripts/environments/benchmark_optics.py', run_name='__main__')"
        )
        res = subprocess.run(["python", "-c", cmd], capture_output=True, text=True)
        elapsed_s = time.monotonic() - t0
    finally:
        server.terminate()
        try:
            server.wait(timeout=60)
        except subprocess.TimeoutExpired:
            server.kill()
        vllm_log.close()

    bench_log = res.stdout + "\n" + res.stderr
    bench_log_path.write_text(bench_log, encoding="utf-8")
    jsonl_text = out_path.read_text(encoding="utf-8") if out_path.exists() else ""
    runs_volume.commit()

    return {
        "eval_name": eval_name,
        "model_path": model_path,
        "served_path": served_path,
        "returncode": res.returncode,
        "elapsed_s": round(elapsed_s, 1),
        "benchmark_log": bench_log,
        "jsonl_text": jsonl_text,
    }


def _select_round_boxes(all_rows: list[dict[str, Any]], round_idx: int) -> list[dict[str, Any]]:
    """Split the 45 balanced train boxes into two balanced 24-box rounds covering all 45 boxes."""
    if len(all_rows) >= 45:
        return all_rows[:24] if round_idx == 1 else all_rows[21:45]
    half = max(1, len(all_rows) // 2)
    return all_rows[:half] if round_idx == 1 else all_rows[half:]


@app.function(
    image=hopper_image,
    cpu=4,
    memory=32768,
    volumes={"/mnt/hf-cache": hf_cache_volume, "/mnt/halo": runs_volume},
    timeout=1800,
)
def run_preflight() -> dict[str, Any]:
    """Run ruff check, YAML config validation, and OfflineGRPO Arrow/template round-trip test."""
    import tempfile  # noqa: PLC0415
    from functools import partial  # noqa: PLC0415

    import yaml  # noqa: PLC0415
    from transformers import AutoTokenizer  # noqa: PLC0415

    from halo.configs.grpo_offline import OfflineGRPOConfig, OfflineGRPOScriptArguments  # noqa: PLC0415
    from halo.configs.parallelism_arguments import ParallelismArguments  # noqa: PLC0415
    from halo.configs.parser import HaloArgumentParser  # noqa: PLC0415
    from halo.configs.script_arguments import ModelArguments  # noqa: PLC0415
    from halo.data.pipeline.coordinated_map import coordinated_map  # noqa: PLC0415
    from halo.data.sources.loading import load_datasets  # noqa: PLC0415
    from halo.trainers.grpo.offline.group_rows import tokenize_offline_splits  # noqa: PLC0415
    from scripts.environments.optics_rl.rollout_collector import (  # noqa: PLC0415
        _TOOLS_JSON_STR,
        _has_unique_tool_ids,
        _render_and_count_tokens,
        _rewrite_assistant_message,
    )
    from scripts.training.grpo.offline import render_offline_grpo_row  # noqa: PLC0415

    _ensure_mnt_dirs()
    ruff_res = subprocess.run(
        ["ruff", "check", "scripts/environments/optics_rl/"],
        cwd="/workspace",
        capture_output=True,
        text=True,
    )
    if ruff_res.returncode != 0:
        raise RuntimeError(f"ruff check failed:\n{ruff_res.stdout}\n{ruff_res.stderr}")

    cfg_path = pathlib.Path("/workspace/scripts/environments/optics_rl/inkling2_mini_optics_offline_grpo.yaml")
    raw_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    # Validate every YAML key against Halo's Offline GRPO dataclasses (on CPU without requiring CUDA).
    HaloArgumentParser((OfflineGRPOScriptArguments, OfflineGRPOConfig, ModelArguments, ParallelismArguments)).parse_dict(
        {**raw_cfg, "output_dir": "/mnt/halo/tmp/preflight_out", "use_cpu": True, "bf16": False}
    )

    base_snapshot_dir = _resolve_base_snapshot_dir()
    tokenizer = AutoTokenizer.from_pretrained(base_snapshot_dir, local_files_only=True)
    if tokenizer.pad_token is None and "<|endoftext|>" in tokenizer.get_vocab():
        tokenizer.pad_token = "<|endoftext|>"

    m_hist, _, ok0 = _rewrite_assistant_message(
        {
            "role": "assistant",
            "content": "",
            "reasoning_content": "strip me",
            "tool_calls": [
                {"id": "x", "type": "function", "function": {"name": "fire_laser", "arguments": '{"port":"+x"}'}}
            ],
        },
        id_prefix="call_r1_b0_t0_a",
    )
    assert ok0
    prompt_msgs = [
        {"role": "system", "content": "You are an optics physicist."},
        {"role": "user", "content": "Probe the box."},
        {"role": "assistant", "content": m_hist["content"], "tool_calls": m_hist["tool_calls"]},
        {"role": "tool", "tool_call_id": "call_r1_b0_t0_a_0", "content": '{"ports":{}}'},
    ]
    c1, _, ok1 = _rewrite_assistant_message(
        {
            "role": "assistant",
            "content": "",
            "reasoning_content": "Let us submit.",
            "tool_calls": [
                {
                    "id": "call_0",
                    "type": "function",
                    "function": {"name": "submit_hypothesis", "arguments": '{"hypothesis_json":"{}"}'},
                }
            ],
        },
        id_prefix="call_r1_b0_t1_f1_c0",
    )
    c2, _, ok2 = _rewrite_assistant_message(
        {"role": "assistant", "content": "", "reasoning_content": "Stalled thinking...", "tool_calls": []},
        id_prefix="call_r1_b0_t1_f1_c1",
    )
    assert ok1 and ok2
    assert _has_unique_tool_ids(prompt_msgs, [c1])
    assert _has_unique_tool_ids(prompt_msgs, [c2])
    ok_r1, p_len1, c_len1, err1 = _render_and_count_tokens(tokenizer, prompt_msgs, [c1])
    ok_r2, p_len2, c_len2, err2 = _render_and_count_tokens(tokenizer, prompt_msgs, [c2])
    assert ok_r1 and ok_r2, f"render failed: {err1} / {err2}"

    sample_row_1 = {
        "prompt": prompt_msgs,
        "completions": [[c1], [c2]],
        "rewards": [0.85, 0.10],
        "tools": _TOOLS_JSON_STR,
        "group_id": "r1_b0_t1",
    }
    sample_row_0 = {
        "prompt": prompt_msgs[:2],
        "completions": [[c1], [c2]],
        "rewards": [0.75, 0.25],
        "tools": _TOOLS_JSON_STR,
        "group_id": "r1_b0_t0",
    }
    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as tf:
        tf.write(json.dumps(sample_row_0) + "\n")
        tf.write(json.dumps(sample_row_1) + "\n")
        tf.write(json.dumps(sample_row_0) + "\n")
        tf.write(json.dumps(sample_row_1) + "\n")
        tmp_jsonl = tf.name

    # Exercise the exact load_datasets + coordinated_map + tokenize_offline_splits path used by offline.py.
    from halo.entrypoints.script import init_distributed  # noqa: PLC0415

    init_distributed()
    ds_dict = load_datasets(
        tmp_jsonl,
        test_size=0.5,
        dataset_ratio=None,
        conversation_field="prompt",
        conversation_knob="prompt_field",
        template_columns={"tools_field": "tools"},
    )
    rendered = coordinated_map(
        ds_dict,
        partial(render_offline_grpo_row, tokenizer=tokenizer, tools_field="tools", reasoning_effort_field=None),
        desc="Preflight render",
        num_proc=1,
    )
    args_ns, cfg_obj, model_cfg, _ = HaloArgumentParser(
        (OfflineGRPOScriptArguments, OfflineGRPOConfig, ModelArguments, ParallelismArguments)
    ).parse_dict({**raw_cfg, "output_dir": "/mnt/halo/tmp/preflight_out", "use_cpu": True, "bf16": False})
    train_tok, eval_tok = tokenize_offline_splits(
        rendered["train"],
        rendered["test"],
        cfg_obj,
        tokenizer,
        None,
        None,
        is_vlm=False,
    )
    assert len(train_tok) == 4 and len(eval_tok) == 4
    return {
        "ruff": "ok",
        "base_snapshot_dir": base_snapshot_dir,
        "yaml_keys": len(raw_cfg),
        "p_len": p_len1,
        "c_lens": [c_len1, c_len2],
        "train_tokenized_rows": len(train_tok),
        "eval_tokenized_rows": len(eval_tok),
        "advantages": list(train_tok["advantage"]),
    }


@app.local_entrypoint()
def main(
    step: str = "all",
    run_name: str = "optics_rl_v1",
    rounds: int = 2,
    group_size: int = 4,
    fork_turns: int = 3,
    concurrency: int = 24,
    temperature: float = 0.7,
    learning_rate: float = 2.0e-5,
    kl_beta: float = 0.05,
    num_train_epochs: float = 2.0,
    reuse_existing: bool = True,
    eval_model_path: str = "",
    include_base_heldout: bool = True,
) -> None:
    """Orchestrate preflight, 2 rounds of Iterative Offline GRPO, and post-training Modal evals."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    if step in ("preflight", "all"):
        print("\n=== [Preflight] Running ruff check, YAML validation, and OfflineGRPO tokenization test ===")
        pre_res = run_preflight.remote()
        print(json.dumps(pre_res, indent=2), flush=True)
        if step == "preflight":
            return

    if step in ("train", "all", "train_and_eval"):
        train_boxes_path = ARTIFACTS_DIR / "train_boxes.jsonl"
        if not train_boxes_path.exists():
            raise FileNotFoundError(
                f"{train_boxes_path} not found. Run `python3 scripts/environments/optics_rl/prepare_datasets.py` first."
            )

        all_train_rows = [
            json.loads(line) for line in train_boxes_path.read_text(encoding="utf-8").splitlines() if line.strip()
        ]

        t_all = time.monotonic()
        served_model = BASE_MODEL
        train_base = BASE_MODEL

        run_summary: dict[str, Any] = {
            "run_name": run_name,
            "base_model": BASE_MODEL,
            "rounds_requested": rounds,
            "group_size": group_size,
            "fork_turns": fork_turns,
            "concurrency": concurrency,
            "temperature": temperature,
            "learning_rate": learning_rate,
            "kl_beta": kl_beta,
            "num_train_epochs": num_train_epochs,
            "reuse_existing": reuse_existing,
            "rounds": [],
        }
        training_metrics: dict[str, Any] = {
            "run_name": run_name,
            "base_model": BASE_MODEL,
            "rounds": {},
        }

        for r in range(1, rounds + 1):
            round_rows = _select_round_boxes(all_train_rows, r)
            boxes_jsonl = "".join(json.dumps(row) + "\n" for row in round_rows)

            state = (
                check_round_state.remote(run_name, r)
                if reuse_existing
                else {"has_rollouts": False, "has_checkpoints": False}
            )

            if state["has_rollouts"]:
                roll_summary = state["rollout_summary"]
                print(
                    f"\n=== [Round {r}/{rounds}] Reusing existing rollouts on volume "
                    f"(kept_groups={roll_summary['kept_groups']}/{roll_summary['candidate_groups']}) ==="
                )
            else:
                print(
                    f"\n=== [Round {r}/{rounds}] Rollout collection ({len(round_rows)} boxes) from {served_model} ==="
                )
                roll_summary = collect_round_rollouts.remote(
                    run_name=run_name,
                    round_idx=r,
                    model_path=served_model,
                    boxes_jsonl=boxes_jsonl,
                    group_size=group_size,
                    fork_turns=fork_turns,
                    concurrency=concurrency,
                    temperature=temperature,
                )
            (ARTIFACTS_DIR / f"round{r}_rollout_summary.json").write_text(
                json.dumps(roll_summary, indent=2) + "\n", encoding="utf-8"
            )

            if state["has_checkpoints"]:
                train_res = state["train_res"]
                print(
                    f"\n=== [Round {r}/{rounds}] Reusing existing merged+vLLM checkpoints on volume "
                    f"({train_res['vllm_dir']}) ==="
                )
            else:
                print(f"\n=== [Round {r}/{rounds}] Offline GRPO training + merge + vLLM export (base={train_base}) ===")
                train_res = train_and_merge_round.remote(
                    run_name=run_name,
                    round_idx=r,
                    model_name_or_path=train_base,
                    learning_rate=learning_rate,
                    kl_beta=kl_beta,
                    num_train_epochs=num_train_epochs,
                )
            (ARTIFACTS_DIR / f"round{r}_trainer.log").write_text(train_res["trainer_log"], encoding="utf-8")

            train_meta = {k: v for k, v in train_res.items() if k != "trainer_log"}
            round_entry = {"round": r, "rollout": roll_summary, "training": train_meta}
            run_summary["rounds"].append(round_entry)
            training_metrics["rounds"][f"round{r}"] = {
                "rollout": roll_summary,
                "kept_group_logs": train_res["kept_group_logs"],
                "global_step": train_res["global_step"],
                "log_history": train_res["log_history"],
                "adapter_dir": train_res["adapter_dir"],
                "merged_dir": train_res["merged_dir"],
                "vllm_dir": train_res["vllm_dir"],
                "train_elapsed_s": train_res["train_elapsed_s"],
                "merge_elapsed_s": train_res["merge_elapsed_s"],
                "export_elapsed_s": train_res["export_elapsed_s"],
            }

            train_base = train_res["merged_dir"]
            served_model = train_res["vllm_dir"]
            print(
                f"[Round {r} complete] kept_groups={roll_summary['kept_groups']}/{roll_summary['candidate_groups']}, "
                f"anchor_score={roll_summary['anchor_mean_score']:.3f}, anchor_self={roll_summary['anchor_self_submit_rate']:.1%}, "
                f"fork_self={roll_summary['fork_self_submit_rate']:.1%}, vllm_dir={served_model}"
            )

        run_summary["total_elapsed_s"] = round(time.monotonic() - t_all, 1)
        run_summary["final_merged_dir"] = train_base
        run_summary["final_vllm_dir"] = served_model
        training_metrics["final_merged_dir"] = train_base
        training_metrics["final_vllm_dir"] = served_model
        training_metrics["total_elapsed_s"] = run_summary["total_elapsed_s"]

        (ARTIFACTS_DIR / "rl_run_summary.json").write_text(json.dumps(run_summary, indent=2) + "\n", encoding="utf-8")
        (ARTIFACTS_DIR / "training_metrics.json").write_text(
            json.dumps(training_metrics, indent=2) + "\n", encoding="utf-8"
        )
        print(f"\n=== Milestone 2 Complete in {run_summary['total_elapsed_s']}s ===")
        print(f"Final merged bf16 checkpoint: {train_base}")
        print(f"Final vLLM checkpoint:        {served_model}")

    if step in ("eval", "train_and_eval"):
        ckpt_vllm_path = eval_model_path
        if not ckpt_vllm_path:
            summary_path = ARTIFACTS_DIR / "rl_run_summary.json"
            if summary_path.exists():
                ckpt_vllm_path = json.loads(summary_path.read_text(encoding="utf-8")).get("final_vllm_dir", "")
            if not ckpt_vllm_path:
                ckpt_vllm_path = f"/mnt/halo/runs/{run_name}/round{rounds}/ckpt_grpo_merged_vllm"

        matched9_path = ARTIFACTS_DIR / "matched9.jsonl"
        heldout_path = ARTIFACTS_DIR / "heldout_eval.jsonl"
        for p in (matched9_path, heldout_path):
            if not p.exists():
                raise FileNotFoundError(f"Missing evaluation dataset: {p}")

        matched9_text = matched9_path.read_text(encoding="utf-8")
        heldout_text = heldout_path.read_text(encoding="utf-8")

        eval_specs: list[tuple[str, str, str, int, pathlib.Path]] = [
            (
                "finetuned_4096_matched9",
                ckpt_vllm_path,
                matched9_text,
                9,
                ARTIFACTS_DIR / "finetuned_4096_matched9.jsonl",
            ),
            (
                "finetuned_4096_heldout",
                ckpt_vllm_path,
                heldout_text,
                18,
                ARTIFACTS_DIR / "finetuned_4096_heldout.jsonl",
            ),
        ]
        if include_base_heldout:
            eval_specs.append(
                (
                    "baseline_4096_heldout",
                    BASE_MODEL,
                    heldout_text,
                    18,
                    ARTIFACTS_DIR / "baseline_4096_heldout.jsonl",
                )
            )

        print(f"\n=== [Eval] Spawning {len(eval_specs)} Modal H200 evaluations (ckpt={ckpt_vllm_path}) ===")
        handles = [
            (
                eval_name,
                ds_text,
                out_path,
                evaluate_checkpoint.spawn(
                    eval_name=eval_name,
                    model_path=m_path,
                    dataset_jsonl=ds_text,
                    concurrency=conc,
                ),
            )
            for eval_name, m_path, ds_text, conc, out_path in eval_specs
        ]

        for eval_name, ds_text, out_path, handle in handles:
            ev_res = handle.get()
            (ARTIFACTS_DIR / f"{eval_name}_benchmark.log").write_text(ev_res["benchmark_log"], encoding="utf-8")
            print(f"\n--- [{eval_name}] exited {ev_res['returncode']} in {ev_res['elapsed_s']}s ---")
            print(ev_res["benchmark_log"])
            if ev_res["returncode"] != 0:
                raise SystemExit(f"Evaluation {eval_name} failed with exit code {ev_res['returncode']}")
            out_path.write_text(ev_res["jsonl_text"], encoding="utf-8")
            expected_ids = {json.loads(line)["id"] for line in ds_text.splitlines() if line.strip()}
            actual_rows = [json.loads(line) for line in ev_res["jsonl_text"].splitlines() if line.strip()]
            actual_ids = {r["id"] for r in actual_rows}
            if len(actual_rows) != len(expected_ids) or actual_ids != expected_ids:
                raise SystemExit(
                    f"[{eval_name}] Expected {len(expected_ids)} IDs {sorted(expected_ids)}, "
                    f"got {len(actual_rows)} rows with IDs {sorted(actual_ids)}"
                )
            bad = [r["id"] for r in actual_rows if r.get("error") or r.get("timed_out")]
            if bad:
                raise SystemExit(f"[{eval_name}] Errors/timeouts on rows: {bad}")
            print(f"[{eval_name}] Verified {len(actual_rows)} rows (0 errors/timeouts) -> {out_path}")
