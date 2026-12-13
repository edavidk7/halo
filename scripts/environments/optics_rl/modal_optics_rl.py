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


def _await_call(call: modal.FunctionCall[Any], label: str) -> Any:
    """Poll a spawned Modal FunctionCall in 5-minute chunks, refreshing the handle on timeout/JWT expiry."""
    call_id = call.object_id
    while True:
        try:
            return modal.FunctionCall.from_id(call_id).get(timeout=300)
        except TimeoutError:
            print(f"[{label}] still running on Modal (call_id={call_id})...", flush=True)
        except Exception as exc:
            if "Jwt is expired" in str(exc) or "AuthError" in type(exc).__name__:
                print(f"[{label}] refreshing Modal handle after auth error: {exc}", flush=True)
                time.sleep(2)
                continue
            raise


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
    max_num_seqs: int = 64,
    reasoning_effort: str | None = None,
    reward_mode: str = "original",
    penalize_empty_turns: bool = False,
    empty_turn_penalty: float = -0.25,
) -> dict[str, Any]:
    """Serve `model_path` via vLLM on 1x H200 and run `rollout_collector.py` for one round."""
    os.environ["TMPDIR"] = "/tmp"
    if model_path != BASE_MODEL and not pathlib.Path(model_path).exists():
        try:
            runs_volume.reload()
        except RuntimeError as exc:
            print(f"[round {round_idx}] skipping runs_volume.reload() after warning: {exc}", flush=True)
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

        extra_args = (
            f", '--reward_mode', '{reward_mode}', '--empty_turn_penalty', '{empty_turn_penalty}'"
            + (f", '--reasoning_effort', '{reasoning_effort}'" if reasoning_effort else "")
            + (", '--penalize_empty_turns'" if penalize_empty_turns else "")
        )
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
            f"'--per_turn_timeout_s', '900'{extra_args}]\n"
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
    lora_r: int | None = None,
    lora_alpha: int | None = None,
) -> dict[str, Any]:
    """Train Offline GRPO LoRA for one round, verify adapter, merge to bf16, and export `_vllm` checkpoint."""
    import yaml  # noqa: PLC0415

    os.environ["TMPDIR"] = "/tmp"
    try:
        runs_volume.reload()
    except RuntimeError as exc:
        print(f"[round {round_idx}] skipping runs_volume.reload() after warning: {exc}", flush=True)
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
    if lora_r is not None and lora_r > 0:
        cfg["lora_r"] = lora_r
    if lora_alpha is not None and lora_alpha > 0:
        cfg["lora_alpha"] = lora_alpha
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
        import yaml  # noqa: PLC0415

        ckpt_dir = round_dir / "ckpt_grpo_lora"
        ckpts = sorted(ckpt_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
        adapter_dir = ckpts[-1] if ckpts else ckpt_dir
        trainer_state: dict[str, Any] = {}
        state_path = adapter_dir / "trainer_state.json"
        if state_path.exists():
            trainer_state = json.loads(state_path.read_text(encoding="utf-8"))
        trainer_log_path = round_dir / "trainer.log"
        log_text = trainer_log_path.read_text(encoding="utf-8") if trainer_log_path.exists() else ""
        cfg_path = round_dir / "offline_grpo.yaml"
        saved_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
        log_history = trainer_state.get("log_history", [])
        train_runtime = next((e.get("train_runtime") for e in reversed(log_history) if "train_runtime" in e), None)
        n_groups = (
            sum(1 for line in grpo_ds.read_text(encoding="utf-8").splitlines() if line.strip())
            if grpo_ds.is_file()
            else 0
        )
        train_res = {
            "round": round_idx,
            "model_name_or_path": saved_cfg.get("model_name_or_path"),
            "n_groups_input": n_groups,
            "test_size": saved_cfg.get("test_size"),
            "kept_group_logs": _extract_kept_group_logs(log_text),
            "adapter_dir": str(adapter_dir),
            "merged_dir": str(merged_dir),
            "vllm_dir": str(vllm_dir),
            "train_elapsed_s": round(float(train_runtime), 1) if train_runtime is not None else None,
            "merge_elapsed_s": None,
            "export_elapsed_s": None,
            "global_step": trainer_state.get("global_step"),
            "log_history": log_history,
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
    os.environ["TMPDIR"] = "/tmp"
    if model_path != BASE_MODEL and not pathlib.Path(model_path).exists():
        try:
            runs_volume.reload()
        except RuntimeError as exc:
            print(f"[eval {eval_name}] skipping runs_volume.reload() after warning: {exc}", flush=True)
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


def _select_round_boxes(
    all_rows: list[dict[str, Any]], round_idx: int, total_rounds: int = 2
) -> list[dict[str, Any]]:
    """Split training boxes across rounds (preserving the exact 24/24 split on 45-box 2-round runs)."""
    if len(all_rows) == 45 and total_rounds == 2:
        return all_rows[:24] if round_idx == 1 else all_rows[21:45]
    if total_rounds <= 1:
        return all_rows
    chunk = max(1, len(all_rows) // total_rounds)
    start = (round_idx - 1) * chunk
    end = len(all_rows) if round_idx == total_rounds else start + chunk
    return all_rows[start:end]


@app.function(
    image=vllm_image,
    gpu="H200",
    cpu=16,
    memory=65536,
    volumes={"/mnt/hf-cache": hf_cache_volume, "/mnt/halo": runs_volume},
    timeout=4 * 3600,
)
def collect_rft_episodes_remote(
    *,
    run_name: str,
    tag: str,
    model_path: str,
    boxes_jsonl: str,
    best_of_n: int = 4,
    concurrency: int = 24,
    temperature: float = 0.7,
    reasoning_effort: str | None = None,
    max_num_seqs: int = 64,
) -> dict[str, Any]:
    """Serve `model_path` via vLLM on 1x H200 and run `rollout_collector.py --mode rft`."""
    os.environ["TMPDIR"] = "/tmp"
    if model_path != BASE_MODEL and not pathlib.Path(model_path).exists():
        try:
            runs_volume.reload()
        except RuntimeError as exc:
            print(f"[rft {tag}] skipping runs_volume.reload() after warning: {exc}", flush=True)
    _ensure_mnt_dirs()

    served_path = _resolve_base_snapshot_dir() if model_path == BASE_MODEL else model_path
    rft_dir = pathlib.Path("/mnt/halo/runs") / run_name / "rft" / tag
    rft_dir.mkdir(parents=True, exist_ok=True)
    ds_path = rft_dir / f"{tag}_boxes.jsonl"
    ds_path.write_text(boxes_jsonl, encoding="utf-8")
    vllm_log_path = rft_dir / "vllm_rft.log"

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
        print(f"[rft {tag}] vLLM healthy in {time.monotonic() - t_vllm:.1f}s ({served_path})", flush=True)

        extra = f", '--reasoning_effort', '{reasoning_effort}'" if reasoning_effort else ""
        cmd = _ENV_STUB + (
            f"import runpy; sys.argv = ['rollout_collector', "
            f"'--mode', 'rft', "
            f"'--dataset', '{ds_path}', "
            f"'--base_url', 'http://127.0.0.1:8000/v1', "
            f"'--model', 'policy', "
            f"'--tokenizer_path', '{BASE_MODEL}', "
            f"'--out_dir', '{rft_dir}', "
            f"'--best_of_n', '{best_of_n}', "
            f"'--concurrency', '{concurrency}', "
            f"'--temperature', '{temperature}', "
            f"'--max_tokens', '8192', "
            f"'--max_turns', '24', "
            f"'--thinking_budget', '4096', "
            f"'--episode_timeout_s', '3600', "
            f"'--per_turn_timeout_s', '900'{extra}]\n"
            "runpy.run_path('/workspace/scripts/environments/optics_rl/rollout_collector.py', run_name='__main__')"
        )
        res = subprocess.run(["python", "-c", cmd], capture_output=False, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"rollout_collector --mode rft exited with code {res.returncode}")
    finally:
        server.terminate()
        try:
            server.wait(timeout=60)
        except subprocess.TimeoutExpired:
            server.kill()
        vllm_log.close()

    summary = json.loads((rft_dir / "rft_summary.json").read_text(encoding="utf-8"))
    episodes_text = (rft_dir / "rft_episodes.jsonl").read_text(encoding="utf-8")
    runs_volume.commit()
    return {"summary": summary, "episodes_jsonl": episodes_text}


@app.function(
    image=hopper_image,
    gpu="H200",
    cpu=16,
    memory=131072,
    volumes={"/mnt/hf-cache": hf_cache_volume, "/mnt/halo": runs_volume},
    timeout=4 * 3600,
)
def train_and_merge_sft(
    *,
    run_name: str,
    model_name_or_path: str,
    sft_jsonl_text: str,
    learning_rate: float = 1.0e-4,
    num_train_epochs: float = 2.0,
    lora_r: int = 32,
    lora_alpha: int = 64,
    max_length: int = 16384,
) -> dict[str, Any]:
    """Train LoRA SFT on rejection-sampled trajectories, merge to bf16, and export `_vllm` checkpoint."""
    import yaml  # noqa: PLC0415

    os.environ["TMPDIR"] = "/tmp"
    try:
        runs_volume.reload()
    except RuntimeError as exc:
        print(f"[sft {run_name}] skipping runs_volume.reload() after warning: {exc}", flush=True)
    _ensure_mnt_dirs()

    resolved_model_path = _resolve_base_snapshot_dir() if model_name_or_path == BASE_MODEL else model_name_or_path
    sft_dir = pathlib.Path("/mnt/halo/runs") / run_name / "sft"
    sft_dir.mkdir(parents=True, exist_ok=True)
    sft_ds = sft_dir / "sft_train.jsonl"
    sft_ds.write_text(sft_jsonl_text, encoding="utf-8")

    n_rows = sum(1 for line in sft_jsonl_text.splitlines() if line.strip())
    if n_rows < 8:
        raise RuntimeError(f"SFT dataset has only {n_rows} rows; need >= 8 for train/test")

    test_size = max(0.05, min(0.15, round(4.0 / n_rows + 0.01, 2)))
    ckpt_dir = sft_dir / "ckpt_sft_lora"
    if ckpt_dir.exists():
        shutil.rmtree(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    template = pathlib.Path("/workspace/scripts/environments/optics_rl/inkling2_mini_optics_sft.yaml")
    cfg = yaml.safe_load(template.read_text(encoding="utf-8"))
    cfg.update(
        {
            "model_name_or_path": resolved_model_path,
            "dataset": str(sft_ds),
            "test_size": test_size,
            "output_dir": str(ckpt_dir),
            "learning_rate": learning_rate,
            "num_train_epochs": num_train_epochs,
            "lora_r": lora_r,
            "lora_alpha": lora_alpha,
            "max_length": max_length,
        }
    )
    cfg_path = sft_dir / "sft.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    t_train = time.monotonic()
    trainer_log_path = sft_dir / "trainer.log"
    rc, log_text = _run_streaming(
        ["python", "scripts/training/sft.py", str(cfg_path), "--report_to=none"],
        trainer_log_path,
    )
    train_elapsed_s = round(time.monotonic() - t_train, 1)
    if rc != 0:
        raise RuntimeError(f"SFT {run_name} exited with code {rc}")

    ckpts = sorted(ckpt_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
    adapter_dir = ckpts[-1] if ckpts else ckpt_dir
    if not (adapter_dir / "adapter_model.safetensors").exists():
        raise FileNotFoundError(f"Expected adapter_model.safetensors in {adapter_dir}")

    trainer_state: dict[str, Any] = {}
    state_path = adapter_dir / "trainer_state.json"
    if state_path.exists():
        trainer_state = json.loads(state_path.read_text(encoding="utf-8"))

    merged_dir = sft_dir / "ckpt_sft_merged"
    if merged_dir.exists():
        shutil.rmtree(merged_dir)

    t_merge = time.monotonic()
    merge_log_path = sft_dir / "merge.log"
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
        raise RuntimeError(f"SFT {run_name} merge_peft_adapters exited with code {rc_merge}")

    t_export = time.monotonic()
    vllm_dir = _export_for_vllm(str(merged_dir))
    export_elapsed_s = round(time.monotonic() - t_export, 1)
    print(f"[sft {run_name}] Exported vLLM checkpoint to {vllm_dir} in {export_elapsed_s}s", flush=True)

    runs_volume.commit()
    return {
        "run_name": run_name,
        "n_rows": n_rows,
        "test_size": test_size,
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
        _conversation_for_template,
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

    # Validate SFT YAML + Inkling-2-Mini multi-turn chat template & completion masking.
    from transformers import AutoConfig  # noqa: PLC0415
    from trl import SFTConfig  # noqa: PLC0415

    from halo.configs.sft import SFTScriptArguments  # noqa: PLC0415
    from halo.data.collators.factory import select_data_collator  # noqa: PLC0415
    from halo.data.pipeline.text_rows import tokenize_training_row  # noqa: PLC0415
    from halo.data.turn_markers import resolve_eos_token_ids  # noqa: PLC0415

    sft_cfg_path = pathlib.Path("/workspace/scripts/environments/optics_rl/inkling2_mini_optics_sft.yaml")
    sft_raw = yaml.safe_load(sft_cfg_path.read_text(encoding="utf-8"))
    sft_args, sft_cfg, _, _ = HaloArgumentParser(
        (SFTScriptArguments, SFTConfig, ModelArguments, ParallelismArguments)
    ).parse_dict({**sft_raw, "output_dir": "/mnt/halo/tmp/preflight_sft_out", "use_cpu": True, "bf16": False})
    hf_cfg = AutoConfig.from_pretrained(base_snapshot_dir, local_files_only=True)
    eos_ids = resolve_eos_token_ids(tokenizer, hf_cfg, None)

    full_conv = [
        {"role": "system", "content": "You are an optics physicist."},
        {"role": "user", "content": "Probe the box."},
        m_hist,
        {"role": "tool", "tool_call_id": "call_r1_b0_t0_a_0", "content": '{"ports":{}}'},
        c1,
    ]
    full_parsed, ok_full = _conversation_for_template(full_conv)
    assert ok_full
    full_rendered = tokenizer.apply_chat_template(
        full_parsed, tokenize=False, add_generation_prompt=False, tools=json.loads(_TOOLS_JSON_STR)
    )
    keeps_prior_reasoning = "strip me" in full_rendered
    sft_row_full = {"messages": full_conv, "tools": _TOOLS_JSON_STR}
    sft_row_turn0 = {"messages": full_conv[:3], "tools": _TOOLS_JSON_STR}
    enc_full = tokenize_training_row(
        sft_row_full,
        tokenizer,
        eos_ids,
        conversation_field="messages",
        tools_field="tools",
    )
    enc_turn0 = tokenize_training_row(
        sft_row_turn0,
        tokenizer,
        eos_ids,
        conversation_field="messages",
        tools_field="tools",
    )
    collator = select_data_collator(
        tokenizer=tokenizer,
        padding_free=False,
        packing=False,
        train_on_completions_only=True,
        assistant_message_template=sft_args.assistant_message_template,
        pad_to_multiple_of=None,
        use_context_parallel=False,
        train_on_last_assistant_only=False,
        model_config=hf_cfg,
        generation_config=None,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
    )
    batch_full = collator([{"input_ids": enc_full["input_ids"], "attention_mask": enc_full["attention_mask"]}])
    batch_turn0 = collator([{"input_ids": enc_turn0["input_ids"], "attention_mask": enc_turn0["attention_mask"]}])
    unmasked_full = int((batch_full["labels"] != -100).sum().item())
    unmasked_turn0 = int((batch_turn0["labels"] != -100).sum().item())
    assert unmasked_full > 0 and unmasked_turn0 > 0, (
        f"SFT masking dropped all tokens: unmasked_full={unmasked_full}, unmasked_turn0={unmasked_turn0}"
    )

    return {
        "ruff": "ok",
        "base_snapshot_dir": base_snapshot_dir,
        "yaml_keys": len(raw_cfg),
        "p_len": p_len1,
        "c_lens": [c_len1, c_len2],
        "train_tokenized_rows": len(train_tok),
        "eval_tokenized_rows": len(eval_tok),
        "advantages": list(train_tok["advantage"]),
        "sft_keeps_prior_turn_reasoning": keeps_prior_reasoning,
        "sft_full_len": len(enc_full["input_ids"]),
        "sft_full_unmasked_labels": unmasked_full,
        "sft_turn0_len": len(enc_turn0["input_ids"]),
        "sft_turn0_unmasked_labels": unmasked_turn0,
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
    max_eval_concurrency: int = 2,
    skip_existing_evals: bool = False,
    dataset_path: str = "",
    box_start: int = 0,
    box_end: int = 0,
    init_model_path: str = "",
    init_vllm_path: str = "",
    lora_r: int = 0,
    lora_alpha: int = 0,
    reward_mode: str = "original",
    penalize_empty_turns: bool = False,
    empty_turn_penalty: float = -0.25,
    reasoning_effort: str = "",
    out_dir: str = "",
    best_of_n: int = 4,
    rft_tag: str = "rft",
    sft_jsonl_path: str = "",
    sft_epochs: float = 2.0,
    sft_lr: float = 1.0e-4,
    eval_dataset_path: str = "",
    eval_tag: str = "",
    eval_concurrency: int = 30,
) -> None:
    """Orchestrate preflight, Offline GRPO / RFT / SFT training, and post-training Modal evals."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    run_out_dir = pathlib.Path(out_dir) if out_dir else ARTIFACTS_DIR
    run_out_dir.mkdir(parents=True, exist_ok=True)

    if step in ("preflight", "all"):
        print("\n=== [Preflight] Running ruff check, YAML validation, and GRPO/SFT tokenization tests ===")
        pre_res = run_preflight.remote()
        print(json.dumps(pre_res, indent=2), flush=True)
        if step == "preflight":
            return

    if step == "rft_collect":
        src_path = pathlib.Path(dataset_path) if dataset_path else ARTIFACTS_DIR / "train_boxes_extra.jsonl"
        rows = [json.loads(line) for line in src_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if box_end > box_start:
            rows = rows[box_start:box_end]
        boxes_jsonl = "".join(json.dumps(row) + "\n" for row in rows)
        model_to_serve = init_vllm_path or BASE_MODEL
        rft_res = _await_call(
            collect_rft_episodes_remote.spawn(
                run_name=run_name,
                tag=rft_tag,
                model_path=model_to_serve,
                boxes_jsonl=boxes_jsonl,
                best_of_n=best_of_n,
                concurrency=concurrency,
                temperature=temperature,
                reasoning_effort=reasoning_effort or None,
            ),
            f"rft_{rft_tag}",
        )
        (run_out_dir / f"{rft_tag}_summary.json").write_text(
            json.dumps(rft_res["summary"], indent=2) + "\n", encoding="utf-8"
        )
        (run_out_dir / f"{rft_tag}_episodes.jsonl").write_text(rft_res["episodes_jsonl"], encoding="utf-8")
        print(json.dumps(rft_res["summary"], indent=2), flush=True)
        return

    if step == "rsft_train":
        if not sft_jsonl_path:
            raise ValueError("--sft-jsonl-path is required for --step rsft_train")
        sft_text = pathlib.Path(sft_jsonl_path).read_text(encoding="utf-8")
        sft_res = _await_call(
            train_and_merge_sft.spawn(
                run_name=run_name,
                model_name_or_path=init_model_path or BASE_MODEL,
                sft_jsonl_text=sft_text,
                learning_rate=sft_lr,
                num_train_epochs=sft_epochs,
                lora_r=lora_r if lora_r > 0 else 32,
                lora_alpha=lora_alpha if lora_alpha > 0 else 64,
            ),
            f"sft_{run_name}",
        )
        (run_out_dir / "sft_trainer.log").write_text(sft_res["trainer_log"], encoding="utf-8")
        sft_meta = {k: v for k, v in sft_res.items() if k != "trainer_log"}
        (run_out_dir / "sft_summary.json").write_text(json.dumps(sft_meta, indent=2) + "\n", encoding="utf-8")
        print(f"=== SFT Complete: merged={sft_res['merged_dir']} vllm={sft_res['vllm_dir']} ===")
        if not eval_model_path:
            eval_model_path = sft_res["vllm_dir"]

    if step in ("train", "all", "train_and_eval"):
        train_boxes_path = pathlib.Path(dataset_path) if dataset_path else ARTIFACTS_DIR / "train_boxes.jsonl"
        if not train_boxes_path.exists():
            raise FileNotFoundError(
                f"{train_boxes_path} not found. Run `python3 scripts/environments/optics_rl/prepare_datasets.py` first."
            )

        all_train_rows = [
            json.loads(line) for line in train_boxes_path.read_text(encoding="utf-8").splitlines() if line.strip()
        ]
        if box_end > box_start:
            all_train_rows = all_train_rows[box_start:box_end]

        t_all = time.monotonic()
        served_model = init_vllm_path or BASE_MODEL
        train_base = init_model_path or BASE_MODEL

        run_summary: dict[str, Any] = {
            "run_name": run_name,
            "base_model": train_base,
            "rounds_requested": rounds,
            "group_size": group_size,
            "fork_turns": fork_turns,
            "concurrency": concurrency,
            "temperature": temperature,
            "learning_rate": learning_rate,
            "kl_beta": kl_beta,
            "num_train_epochs": num_train_epochs,
            "lora_r": lora_r if lora_r > 0 else 16,
            "lora_alpha": lora_alpha if lora_alpha > 0 else 32,
            "reward_mode": reward_mode,
            "penalize_empty_turns": penalize_empty_turns,
            "reasoning_effort": reasoning_effort or None,
            "reuse_existing": reuse_existing,
            "rounds": [],
        }
        training_metrics: dict[str, Any] = {
            "run_name": run_name,
            "base_model": train_base,
            "rounds": {},
        }

        for r in range(1, rounds + 1):
            round_rows = _select_round_boxes(all_train_rows, r, total_rounds=rounds)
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
                roll_summary = _await_call(
                    collect_round_rollouts.spawn(
                        run_name=run_name,
                        round_idx=r,
                        model_path=served_model,
                        boxes_jsonl=boxes_jsonl,
                        group_size=group_size,
                        fork_turns=fork_turns,
                        concurrency=concurrency,
                        temperature=temperature,
                        reasoning_effort=reasoning_effort or None,
                        reward_mode=reward_mode,
                        penalize_empty_turns=penalize_empty_turns,
                        empty_turn_penalty=empty_turn_penalty,
                    ),
                    f"round{r}_rollouts",
                )
            (run_out_dir / f"round{r}_rollout_summary.json").write_text(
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
                train_res = _await_call(
                    train_and_merge_round.spawn(
                        run_name=run_name,
                        round_idx=r,
                        model_name_or_path=train_base,
                        learning_rate=learning_rate,
                        kl_beta=kl_beta,
                        num_train_epochs=num_train_epochs,
                        lora_r=lora_r if lora_r > 0 else None,
                        lora_alpha=lora_alpha if lora_alpha > 0 else None,
                    ),
                    f"round{r}_train",
                )
            (run_out_dir / f"round{r}_trainer.log").write_text(train_res["trainer_log"], encoding="utf-8")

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

        (run_out_dir / "rl_run_summary.json").write_text(json.dumps(run_summary, indent=2) + "\n", encoding="utf-8")
        (run_out_dir / "training_metrics.json").write_text(
            json.dumps(training_metrics, indent=2) + "\n", encoding="utf-8"
        )
        print(f"\n=== Training Complete in {run_summary['total_elapsed_s']}s ===")
        print(f"Final merged bf16 checkpoint: {train_base}")
        print(f"Final vLLM checkpoint:        {served_model}")

    if step in ("eval", "train_and_eval", "rsft_train"):
        ckpt_vllm_path = eval_model_path
        if not ckpt_vllm_path:
            summary_path = run_out_dir / "rl_run_summary.json"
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
                f"{run_name}_4096_matched9" if out_dir else "finetuned_4096_matched9",
                ckpt_vllm_path,
                matched9_text,
                9,
                run_out_dir / "finetuned_4096_matched9.jsonl",
            ),
            (
                f"{run_name}_4096_heldout" if out_dir else "finetuned_4096_heldout",
                ckpt_vllm_path,
                heldout_text,
                18,
                run_out_dir / "finetuned_4096_heldout.jsonl",
            ),
        ]
        if eval_dataset_path:
            if not eval_tag:
                raise ValueError("--eval-tag is required with --eval-dataset-path")
            eval_specs = [
                (
                    eval_tag,
                    ckpt_vllm_path,
                    pathlib.Path(eval_dataset_path).read_text(encoding="utf-8"),
                    eval_concurrency,
                    run_out_dir / f"{eval_tag}.jsonl",
                )
            ]
        elif include_base_heldout and not out_dir:
            eval_specs.append(
                (
                    "baseline_4096_heldout",
                    BASE_MODEL,
                    heldout_text,
                    18,
                    run_out_dir / "baseline_4096_heldout.jsonl",
                )
            )

        if skip_existing_evals:
            filtered_specs = []
            for spec in eval_specs:
                eval_name, _, ds_text, _, out_path = spec
                if out_path.is_file() and out_path.stat().st_size > 0:
                    expected_ids = {json.loads(line)["id"] for line in ds_text.splitlines() if line.strip()}
                    actual_rows = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines() if line.strip()]
                    actual_ids = {r["id"] for r in actual_rows}
                    if len(actual_rows) == len(expected_ids) and actual_ids == expected_ids:
                        print(f"[Eval] Skipping existing verified output for {eval_name}: {out_path}")
                        continue
                filtered_specs.append(spec)
            eval_specs = filtered_specs

        max_workers = max(1, min(2, max_eval_concurrency))
        print(
            f"\n=== [Eval] Running {len(eval_specs)} Modal H200 evaluations "
            f"(max_concurrent_gpus={max_workers}, ckpt={ckpt_vllm_path}) ==="
        )
        for batch_start in range(0, len(eval_specs), max_workers):
            batch = eval_specs[batch_start : batch_start + max_workers]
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
                for eval_name, m_path, ds_text, conc, out_path in batch
            ]

            for eval_name, ds_text, out_path, handle in handles:
                ev_res = _await_call(handle, f"eval_{eval_name}")
                log_stem = out_path.stem
                (run_out_dir / f"{log_stem}_benchmark.log").write_text(ev_res["benchmark_log"], encoding="utf-8")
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
