"""Single-GPU Modal runner for Halo 1.3.1 + lensenv Iterative Offline RL (Inkling-2-Mini).

Runs two clean Modal images in one app:
- `LensSessionWorker` (T4, JAX + herculens 0.4.0): executes lensenv physics fits and stateful episodes.
- `run_halo_pipeline` (1x H200 on `halo:hopper-1.3.1`, or 1x B200 on `halo:blackwell-1.3.1`): runs Halo SFT-VLM,
  LoRA merge, live multimodal rollouts against `LensSessionWorker`, Halo Offline GRPO-VLM, and held-out eval.

Usage (from your local terminal, authenticated with `modal setup`):
    MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run lens-env/scripts/run_halo_modal.py --mode smoke
    MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run --detach lens-env/scripts/run_halo_modal.py --mode train \
        --level 2 --rounds 2 --n-demos 128 --n-rollout-seeds 32 --group-size 4 --fork-turns 1 --n-eval 24 \
        --n-shards 8 --run-name level2-run1

    MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run lens-env/scripts/run_halo_modal.py --mode eval --level 2 \
        --model thinkingmachines/Inkling-2-Mini --n-eval 24 --run-name base-l2

`--mode train` runs a remote orchestrator that fans eval, demo and rollout shards out over H200 containers; a rerun
with the same `--run-name` reuses every finished stage in the volume.
"""


import contextlib
import gc
import json
import os
import shutil
import subprocess
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import modal

APP_NAME = "halo-lensenv-inkling2-mini"
# Inside a container this file sits at /root, and the local directories below are already mounted.
_REPO_ROOT = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/")
_LENS_ROOT = _REPO_ROOT / "lens-env"

jax_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "jax[cuda12]",
        "herculens==0.4.0",
        "optax>=0.2.2",
        "tqdm",
        "matplotlib>=3.7",
        "numpy>=1.24",
        "jsonschema>=4.0",
        "pyyaml>=6.0",
    )
    .env({"JAX_ENABLE_X64": "1", "JAX_COMPILATION_CACHE_DIR": "/mnt/halo/jax_compile"})
    .add_local_dir(str(_LENS_ROOT / "lensenv"), remote_path="/root/lensenv")
)

_JAX_VENV = (
    "uv venv --python 3.12 /opt/jaxenv",
    "uv pip install --python /opt/jaxenv/bin/python 'jax[cuda12]' herculens==0.4.0 'optax>=0.2.2' tqdm "
    "'matplotlib>=3.7' 'numpy>=1.24' 'jsonschema>=4.0' 'pyyaml>=6.0'",
)

halo_hopper_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.1")
    .entrypoint([])
    .pip_install("modal>=1.0", "jsonschema>=4.0", "pyyaml>=6.0", "uv")
    # lensenv's JAX stack in its own venv, so it shares the H200 with the policy without touching Halo's packages.
    .run_commands(*_JAX_VENV)
    .env(
        {
            "PYTHONPATH": "/workspace:/workspace/lens-env",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
            "HALO_IN_CONTAINER": "1",
        }
    )
    .add_local_dir(str(_LENS_ROOT), remote_path="/workspace/lens-env")
)

# Halo's Inkling 2 vLLM build registers Inkling2LoopForConditionalGeneration: the policy samples there, since HF
# `generate` on Mini runs at ~5 tokens/s (launch-bound per-expert MoE loop and eager decode attention).
vllm_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.34.0rc1.dev1133")
    .entrypoint([])
    .run_commands("python -m pip install uv")
    .run_commands(*_JAX_VENV)
    .env(
        {
            "PYTHONPATH": "/workspace/lens-env",
            "HF_HOME": "/mnt/halo/hf",
            "TMPDIR": "/mnt/halo/tmp",
            "VLLM_ENFORCE_STRICT_TOOL_CALLING": "0",
            "LENSENV_LLM_API_KEY": "local",
        }
    )
    .add_local_dir(str(_LENS_ROOT), remote_path="/workspace/lens-env")
)

volume = modal.Volume.from_name("halo-lensenv-runs", create_if_missing=True, version=2)
app = modal.App(APP_NAME)


@app.cls(image=jax_image, gpu="T4", volumes={"/mnt/halo": volume}, timeout=3600, scaledown_window=1800)
class LensSessionWorker:
    """Stateful T4 worker running JAX + herculens lensenv jobs.

    Episode sessions live in the container's memory, so every caller binds its own `shard`: each parameter value
    gets its own container pool, and one sequential caller per shard keeps every session_step on the container that
    ran its session_start. The long scaledown window outlives the slowest policy turn.
    """

    shard: str = modal.parameter(default="default")

    @modal.enter()
    def _enter(self) -> None:
        from lensenv.jobs import run_job  # noqa: PLC0415 - resolved inside Modal container

        Path("/mnt/halo/jax_compile").mkdir(parents=True, exist_ok=True)
        self._run_job = run_job

    @modal.method()
    def call(self, job: str, payload: dict[str, Any]) -> dict[str, Any]:
        return self._run_job(job, payload)["result"]


class _AppModalRunner:
    """Runner protocol adapter calling this app's LensSessionWorker."""

    def __init__(self, shard: str = "default") -> None:
        self._worker = LensSessionWorker(shard=shard)

    def call(self, job: str, payload: dict[str, Any]) -> dict[str, Any]:
        return self._worker.call.remote(job, payload)


@contextlib.contextmanager
def _colocated_lens_servers(n: int) -> Iterator[list[Any]]:
    """`n` lensenv servers on this GPU; each serializes its fits, so concurrent episodes spread over them."""
    with contextlib.ExitStack() as stack:
        yield [stack.enter_context(_colocated_lens_server(8765 + i)) for i in range(n)]


@contextlib.contextmanager
def _vllm_policy(model: str, gpu_memory_utilization: float = 0.6, port: int = 8000) -> Iterator[str]:
    """Serve `model` (the NVFP4 release or a merged bf16 checkpoint) with vLLM on this GPU; yield its base URL."""
    import urllib.request  # noqa: PLC0415

    served = model if model == BASE_MODEL else model + "_vllm"
    cmd = ["vllm", "serve", served, "--port", str(port), "--served-model-name", "policy",
           "--max-model-len", "65536", "--gpu-memory-utilization", str(gpu_memory_utilization),
           "--moe-backend", "triton", "--enable-prefix-caching", "--quantization", "inkling2"]
    server = subprocess.Popen(cmd)
    try:
        deadline = time.time() + 1800
        while True:
            if server.poll() is not None:
                raise RuntimeError(f"vllm serve {model} exited with code {server.returncode}")
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5)
                break
            except Exception:  # noqa: BLE001 - not listening yet
                if time.time() > deadline:
                    raise RuntimeError(f"vllm serve {model} not healthy after 30 min") from None
                time.sleep(5)
        yield f"http://127.0.0.1:{port}/v1"
    finally:
        server.terminate()
        server.wait(timeout=120)


@contextlib.contextmanager
def _colocated_lens_server(port: int = 8765) -> Iterator[Any]:
    """Run lensenv's HTTP server on this container's GPU from the JAX venv and yield an `HTTPRunner` to it.

    A shard that waited on its own T4 worker held its H200 meanwhile, so once the account's GPU limit was reached
    every shard waited on a T4 that could not start. JAX takes memory on demand beside the policy.
    """
    from lensenv.runner.http import HTTPRunner  # noqa: PLC0415 - resolved inside Modal container

    env = {
        **os.environ,
        "PYTHONPATH": "/workspace/lens-env",
        "JAX_ENABLE_X64": "1",
        "JAX_COMPILATION_CACHE_DIR": "/mnt/halo/jax_compile",
        "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
    }
    server = subprocess.Popen(
        ["/opt/jaxenv/bin/python", "-m", "lensenv.runner.http", "--host", "127.0.0.1", "--port", str(port)], env=env
    )
    runner = HTTPRunner(f"http://127.0.0.1:{port}", timeout=1800.0)
    try:
        for _ in range(600):
            if server.poll() is not None:
                raise RuntimeError(f"lensenv server exited with code {server.returncode} before it was healthy")
            try:
                runner.call("health", {})
                break
            except Exception:  # noqa: BLE001 - not listening yet
                time.sleep(1.0)
        else:
            raise RuntimeError("lensenv server did not answer /health within 600 s")
        yield runner
    finally:
        server.terminate()
        server.wait(timeout=30)


def _write_yaml_override(template: Path, out_yaml: Path, updates: dict[str, Any]) -> Path:
    import yaml  # noqa: PLC0415 - resolved inside Modal container

    cfg = yaml.safe_load(template.read_text(encoding="utf-8"))
    cfg.update(updates)
    out_yaml.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return out_yaml


def _run(cmd: list[str], cwd: str = "/workspace") -> None:
    print(f"$ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)


@app.function(
    image=halo_hopper_image,
    gpu="H200",
    volumes={"/mnt/halo": volume},
    timeout=4 * 3600,
)
def run_halo_pipeline(
    mode: str = "smoke",
    level: int = 1,
    visual: bool = True,
    rounds: int = 1,
    n_demos: int = 4,
    n_rollout_seeds: int = 1,
    group_size: int = 2,
    fork_turns: int = 0,
    n_eval: int = 2,
    max_tokens: int = 512,
    run_name: str = "modal-smoke",
) -> dict[str, Any]:
    """Run Path 1 (SFT-VLM -> merge -> live rollouts -> Offline GRPO-VLM -> eval) on 1x H200."""
    import torch  # noqa: PLC0415 - resolved inside Modal container

    from lensenv.halo_data import read_jsonl, write_jsonl  # noqa: PLC0415
    from lensenv.llm_clients import build_client  # noqa: PLC0415
    from lensenv.rollout_collect import (  # noqa: PLC0415
        collect_baseline_sft,
        collect_policy_rollouts,
        evaluate_policy_remote,
    )

    base_model = "thinkingmachines/Inkling-2-Mini"
    for subdir in ("hf", "hf/datasets", "tmp", "jax_compile", "runs"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)

    work_dir = Path("/mnt/halo/runs") / run_name
    work_dir.mkdir(parents=True, exist_ok=True)
    runner = _AppModalRunner()
    summary: dict[str, Any] = {"mode": mode, "level": level, "visual": visual, "work_dir": str(work_dir)}

    print("=== [1/5] Verifying JAX T4 worker & collecting train-split baseline SFT demos ===", flush=True)
    summary["jax_health"] = runner.call("health", {})
    sft_jsonl = work_dir / "sft_warmstart.jsonl"
    summary["demos"] = collect_baseline_sft(
        runner,
        level=level,
        n_episodes=n_demos,
        split="train",
        policy="staged",
        visual=visual,
        min_score=0.0 if mode == "smoke" else 0.5,
        out_path=sft_jsonl,
        image_dir=work_dir / "sft_images" if visual else None,
    )
    volume.commit()

    print("=== [2/5] Running Halo SFT-VLM on Inkling-2-Mini (1x H200) ===", flush=True)
    sft_ckpt = work_dir / "ckpt_sft_lora"
    sft_updates: dict[str, Any] = {
        "model_name_or_path": base_model,
        "dataset": str(sft_jsonl),
        "packing": not visual,
        "output_dir": str(sft_ckpt),
        "dataset_num_proc": 2,
    }
    if mode == "smoke":
        sft_updates.update(
            test_size=0.25,
            gradient_accumulation_steps=1,
            warmup_steps=0,
            max_steps=2,
            eval_strategy="no",
            save_strategy="steps",
            save_steps=2,
        )
    sft_yaml = _write_yaml_override(
        Path("/workspace/lens-env/halo_configs/inkling2-mini-sft-lora.yaml"),
        work_dir / "sft.yaml",
        sft_updates,
    )
    _run(["python", "scripts/training/sft.py", str(sft_yaml), "--report_to=none"])

    # Locate saved LoRA adapter (checkpoint-* subdir or root output dir).
    ckpts = sorted(sft_ckpt.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
    adapter_dir = ckpts[-1] if ckpts else sft_ckpt
    merged_sft = work_dir / "ckpt_sft_merged"
    print(f"=== [3/5] Merging SFT LoRA adapter ({adapter_dir}) to bf16 ===", flush=True)
    _run([
        "python",
        "scripts/after_training/merge_peft_adapters.py",
        "--adapter_dir",
        str(adapter_dir),
        "--output_dir",
        str(merged_sft),
    ])
    volume.commit()

    current_model = str(merged_sft)
    summary["rounds"] = []
    for r in range(1, rounds + 1):
        round_dir = work_dir / f"round{r}"
        start_seed = n_demos + (r - 1) * n_rollout_seeds
        seeds = list(range(start_seed, start_seed + n_rollout_seeds))
        print(f"=== [4/5] Round {r}: Collecting live rollouts via T4 LensSessionWorker ===", flush=True)
        client = build_client("transformers", current_model, temperature=0.7, max_tokens=max_tokens)
        roll_summary = collect_policy_rollouts(
            runner,
            client,
            level=level,
            seeds=seeds,
            group_size=group_size,
            split="train",
            visual=visual,
            fork_turns=fork_turns,
            out_dir=round_dir / "data",
        )
        # Release GPU weights before launching Offline GRPO subprocess: the caching allocator keeps them otherwise.
        del client
        gc.collect()
        torch.cuda.empty_cache()

        grpo_ds = round_dir / "data" / "offline_grpo.jsonl"
        live_groups = read_jsonl(grpo_ds) if grpo_ds.exists() else []
        if mode == "smoke" and len(live_groups) < 4:
            # Top up with synthetic 2-completion visual groups from our real demos: the train/test split needs rows.
            demo_rows = read_jsonl(sft_jsonl)
            fallback = list(live_groups)
            alt_action = json.dumps({
                "tool": "fit",
                "spec": {"mass": [{"type": "SIS"}], "source": [{"type": "SERSIC"}]},
                "method": "MAP",
            })
            alt_reply = f"```json\n{alt_action}\n```"
            for i, row in enumerate(demo_rows):
                msgs = row["prompt"]
                first_asst = next(idx for idx, m in enumerate(msgs) if m["role"] == "assistant")
                fallback.append({
                    "prompt": msgs[:first_asst],
                    "completions": [
                        [{"role": "assistant", "content": msgs[first_asst]["content"]}],
                        [{"role": "assistant", "content": alt_reply}],
                    ],
                    "rewards": [0.95, 0.2],
                    "group_id": f"smoke_g{i}",
                })
            write_jsonl(fallback, grpo_ds)

        grpo_ckpt = round_dir / "ckpt_grpo_lora"
        grpo_updates: dict[str, Any] = {
            "model_name_or_path": current_model,
            "dataset": str(grpo_ds),
            "output_dir": str(grpo_ckpt),
            "dataset_num_proc": 2,
        }
        if mode == "smoke":
            grpo_updates.update(
                test_size=0.25,
                gradient_accumulation_steps=1,
                warmup_steps=0,
                max_steps=2,
                eval_strategy="no",
                save_strategy="steps",
                save_steps=2,
                dataloader_num_workers=0,
            )
        grpo_yaml = _write_yaml_override(
            Path("/workspace/lens-env/halo_configs/inkling2-mini-offline-grpo-lora.yaml"),
            round_dir / "offline_grpo.yaml",
            grpo_updates,
        )
        print(f"=== [4/5] Round {r}: Running Halo Offline GRPO-VLM ===", flush=True)
        _run(["python", "scripts/training/grpo/offline.py", str(grpo_yaml), "--report_to=none"])

        g_ckpts = sorted(grpo_ckpt.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
        g_adapter = g_ckpts[-1] if g_ckpts else grpo_ckpt
        merged_grpo = round_dir / "ckpt_grpo_merged"
        _run([
            "python",
            "scripts/after_training/merge_peft_adapters.py",
            "--adapter_dir",
            str(g_adapter),
            "--output_dir",
            str(merged_grpo),
        ])
        current_model = str(merged_grpo)
        summary["rounds"].append({"round": r, "rollouts": roll_summary, "merged_model": current_model})
        volume.commit()

    print(f"=== [5/5] Held-out eval ({n_eval} episodes, split='eval') ===", flush=True)
    eval_client = build_client("transformers", current_model, temperature=0.0, max_tokens=max_tokens)
    summary["eval"] = evaluate_policy_remote(
        runner,
        eval_client,
        level=level,
        n_episodes=n_eval,
        split="eval",
        visual=visual,
        out_dir=work_dir / "eval_final",
    )
    (work_dir / "run_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    volume.commit()
    return summary


BASE_MODEL = "thinkingmachines/Inkling-2-Mini"
_RUNS = Path("/mnt/halo/runs")
_SFT_TEMPLATE = Path("/workspace/lens-env/halo_configs/inkling2-mini-sft-lora.yaml")
_GRPO_TEMPLATE = Path("/workspace/lens-env/halo_configs/inkling2-mini-offline-grpo-lora.yaml")
_GPU_FN = {"image": halo_hopper_image, "gpu": "H200", "volumes": {"/mnt/halo": volume}}


def _shards(seeds: list[int], n_shards: int, per_gpu: int = 16) -> list[list[int]]:
    """Split `seeds` into contiguous, non-empty chunks of about `per_gpu`, over at most `n_shards` GPUs."""
    n = max(1, min(n_shards, -(-len(seeds) // per_gpu)))
    size, extra = divmod(len(seeds), n)
    out, i = [], 0
    for k in range(n):
        step = size + (1 if k < extra else 0)
        out.append(seeds[i : i + step])
        i += step
    return out


def _concat_jsonl(paths: list[Path], dest: Path) -> int:
    rows = 0
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", encoding="utf-8") as out:
        for p in paths:
            if not p.exists():
                continue
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    out.write(line + "\n")
                    rows += 1
    return rows


@app.function(image=halo_hopper_image, volumes={"/mnt/halo": volume}, cpu=8, memory=131072, timeout=3600)
def export_for_vllm(merged_dir: str) -> str:
    """Write the vLLM-loadable copy of an existing merged checkpoint."""
    volume.reload()
    out = _export_for_vllm(merged_dir)
    volume.commit()
    return out


_VLLM_FN = {"image": vllm_image, "gpu": "H200", "cpu": 16, "memory": 65536, "volumes": {"/mnt/halo": volume}}


@app.function(**_VLLM_FN, timeout=8 * 3600)
def eval_shard(
    model: str, level: int, seeds: list[int], visual: bool, max_tokens: int, out_dir: str, shard: str,
    parallel: int = 16, env_servers: int = 8,
) -> list[dict[str, Any]]:
    """Greedy held-out eval of `model` on `split='eval'` seeds, `parallel` episodes at a time; one record each."""
    from concurrent.futures import ThreadPoolExecutor  # noqa: PLC0415

    from lensenv.halo_data import read_jsonl  # noqa: PLC0415
    from lensenv.llm_clients import build_client  # noqa: PLC0415
    from lensenv.rollout_collect import evaluate_policy_remote  # noqa: PLC0415

    volume.reload()
    with _vllm_policy(model) as url, _colocated_lens_servers(env_servers) as runners:
        client = build_client("openai", "policy", temperature=0.0, max_tokens=max_tokens, base_url=url)

        def one(i_seed: tuple[int, int]) -> list[dict[str, Any]]:
            i, seed = i_seed
            seed_dir = Path(out_dir) / f"seed{seed}"
            done = seed_dir / "eval_episodes.jsonl"
            if not done.exists():
                evaluate_policy_remote(runners[i % len(runners)], client, level=level, n_episodes=1,
                                       start_seed=seed, split="eval", visual=visual, out_dir=seed_dir)
            recs = read_jsonl(done)
            print(f"[eval_shard {shard}] seed {seed}: reward {recs[-1]['reward']:.4f}", flush=True)
            return recs

        with ThreadPoolExecutor(parallel) as pool:
            records = [r for recs in pool.map(one, enumerate(seeds)) for r in recs]
    volume.commit()
    return records


@app.function(**_VLLM_FN, timeout=10 * 3600)
def rollout_shard(
    model: str, level: int, seeds: list[int], group_size: int, fork_turns: int, visual: bool,
    max_tokens: int, temperature: float, out_dir: str, shard: str, env_servers: int = 8,
) -> dict[str, Any]:
    """Grouped train-split rollouts of `model`, one thread per seed; writes the shard's merged Halo JSONLs."""
    from concurrent.futures import ThreadPoolExecutor  # noqa: PLC0415

    from lensenv.llm_clients import build_client  # noqa: PLC0415
    from lensenv.rollout_collect import collect_policy_rollouts  # noqa: PLC0415

    volume.reload()
    out = Path(out_dir)
    with _vllm_policy(model) as url, _colocated_lens_servers(env_servers) as runners:
        client = build_client("openai", "policy", temperature=temperature, max_tokens=max_tokens, base_url=url)

        def one(i_seed: tuple[int, int]) -> dict[str, Any]:
            i, seed = i_seed
            res = collect_policy_rollouts(
                runners[i % len(runners)], client, level=level, seeds=[seed], group_size=group_size,
                split="train", visual=visual, fork_turns=fork_turns, out_dir=out / f"seed{seed}",
            )
            print(f"[rollout_shard {shard}] seed {seed}: mean reward {res['mean_reward']}", flush=True)
            return res

        with ThreadPoolExecutor(len(seeds)) as pool:
            per_seed = list(pool.map(one, enumerate(seeds)))
    for name in ("offline_grpo", "sft", "preference", "rollouts_meta"):
        _concat_jsonl([out / f"seed{s}" / f"{name}.jsonl" for s in seeds], out / f"{name}.jsonl")
    n = sum(r["n_rollouts"] for r in per_seed)
    volume.commit()
    return {"n_rollouts": n, "mean_reward": sum(r["mean_reward"] * r["n_rollouts"] for r in per_seed) / max(1, n),
            "n_offline_grpo_groups": sum(r["n_offline_grpo_groups"] for r in per_seed)}


@app.function(image=halo_hopper_image, volumes={"/mnt/halo": volume}, timeout=4 * 3600)
def demo_shard(level: int, seeds: list[int], policy: str, visual: bool, min_score: float, out_dir: str) -> dict:
    """Export scripted train-split baseline demonstrations for `seeds` as Halo SFT rows."""
    from lensenv.rollout_collect import collect_baseline_sft  # noqa: PLC0415

    out = Path(out_dir)
    res = collect_baseline_sft(
        _AppModalRunner(f"demo-{seeds[0]}"), level=level, n_episodes=len(seeds), start_seed=seeds[0],
        split="train", policy=policy, visual=visual, min_score=min_score,
        out_path=out / "sft.jsonl", image_dir=out / "images" if visual else None,
    )
    volume.commit()
    return res


def _shard_keys(shard: Path) -> set[str]:
    with shard.open("rb") as f:
        header = json.loads(f.read(int.from_bytes(f.read(8), "little")))
    return {k for k in header if k != "__metadata__"}


def _export_for_vllm(merged_dir: str) -> str:
    """Write `<merged_dir>_vllm`, the release with the merged checkpoint's non-expert tensors swapped in.

    vLLM's Inkling 2 build loads only the release layout: its own `config.json` (not transformers' re-serialized one)
    and NVFP4 / MXFP8 expert banks. The adapters train the text tower's attention alone, so the experts stay the
    release's; every other merged tensor replaces the release's in the release's dtype. Raises if the merge changed a
    tensor the release does not hold.
    """
    from huggingface_hub import snapshot_download  # noqa: PLC0415
    from safetensors import safe_open  # noqa: PLC0415
    from safetensors.torch import load_file, save_file  # noqa: PLC0415

    release = Path(snapshot_download(BASE_MODEL))
    src, dst = Path(merged_dir), Path(merged_dir + "_vllm")
    merged_files = {k: f for f in src.glob("*.safetensors") for k in _shard_keys(f)}
    release_keys = {k for f in release.glob("*.safetensors") for k in _shard_keys(f)}
    if unknown := sorted(k for k in merged_files if k not in release_keys):
        raise RuntimeError(f"merged tensors absent from the release, which vLLM would not load: {unknown[:5]}")
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    handles = {f: safe_open(f, "pt") for f in set(merged_files.values())}
    for f in release.iterdir():
        if f.suffix == ".safetensors":
            tensors = load_file(f)
            for k, t in tensors.items():
                if k in merged_files and ".mlp.experts." not in k:
                    tensors[k] = handles[merged_files[k]].get_tensor(k).to(t.dtype)
            save_file(tensors, dst / f.name, metadata={"format": "pt"})
        elif f.is_file():
            shutil.copy2(f, dst / f.name)
    return str(dst)


@app.function(**_GPU_FN, timeout=8 * 3600)
def train_and_merge(kind: str, updates: dict[str, Any], merged_dir: str) -> str:
    """Run Halo LoRA SFT (`kind='sft'`) or Offline GRPO (`kind='grpo'`), then merge the adapter to bf16."""
    volume.reload()
    template, script = {
        "sft": (_SFT_TEMPLATE, "scripts/training/sft.py"),
        "grpo": (_GRPO_TEMPLATE, "scripts/training/grpo/offline.py"),
    }[kind]
    out_dir = Path(updates["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = _write_yaml_override(template, out_dir.parent / f"{kind}.yaml", updates)
    _run(["python", script, str(cfg), "--report_to=none"])
    ckpts = sorted(out_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
    adapter = ckpts[-1] if ckpts else out_dir
    _run(["python", "scripts/after_training/merge_peft_adapters.py",
          "--adapter_dir", str(adapter), "--output_dir", merged_dir])
    _export_for_vllm(merged_dir)
    volume.commit()
    return merged_dir


def _eval_all(model: str, level: int, n_eval: int, visual: bool, max_tokens: int, out_dir: Path,
              n_shards: int) -> dict[str, Any]:
    from lensenv.levels import get_config  # noqa: PLC0415 - resolved inside Modal container

    first = get_config().splits["eval"][0]
    chunks = _shards(list(range(first, first + n_eval)), n_shards)
    tag = out_dir.name
    args = [(model, level, c, visual, max_tokens, str(out_dir), f"{tag}-{k}") for k, c in enumerate(chunks)]
    records = [r for shard in eval_shard.starmap(args) for r in shard]
    scores = [float(r["reward"]) for r in records]
    mean = sum(scores) / len(scores)
    var = sum((s - mean) ** 2 for s in scores) / max(1, len(scores) - 1)
    report = {"model": model, "level": level, "visual": visual, "split": "eval", "n_episodes": len(scores),
              "mean_reward": round(mean, 4), "stderr": round((var / len(scores)) ** 0.5, 4),
              "rewards": {r["seed"]: r["reward"] for r in records}}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "eval_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    volume.commit()
    print(f"[eval] {tag}: {report['mean_reward']} ± {report['stderr']} (n={len(scores)})", flush=True)
    return report


@app.function(image=halo_hopper_image, volumes={"/mnt/halo": volume}, timeout=12 * 3600)
def run_eval(model: str, level: int, n_eval: int, visual: bool, max_tokens: int, n_shards: int, name: str) -> dict:
    """Greedy held-out eval of one model (Hub ID or volume path) over the first `n_eval` eval-split seeds."""
    return _eval_all(model, level, n_eval, visual, max_tokens, _RUNS / "evals" / name, n_shards)


@app.function(image=halo_hopper_image, volumes={"/mnt/halo": volume}, timeout=24 * 3600)
def orchestrate_train(
    level: int, visual: bool, rounds: int, n_demos: int, demo_policy: str, n_rollout_seeds: int,
    group_size: int, fork_turns: int, n_eval: int, max_tokens: int, n_shards: int, run_name: str,
    base_eval: bool, start_model: str,
) -> dict[str, Any]:
    """Sharded Path 1: base eval -> demos -> SFT -> eval -> rounds of (rollouts -> Offline GRPO -> eval).

    Stages whose output already exists in the volume are reused, so a rerun resumes after a failure.
    """
    work = _RUNS / run_name
    work.mkdir(parents=True, exist_ok=True)
    summary_path = work / "run_summary.json"
    summary: dict[str, Any] = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    summary.update(level=level, visual=visual, run_name=run_name)

    def save() -> None:
        summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        volume.commit()

    def evaluate(model: str, name: str) -> dict[str, Any]:
        report_path = work / name / "eval_report.json"
        if report_path.exists():
            return json.loads(report_path.read_text())
        return _eval_all(model, level, n_eval, visual, max_tokens, work / name, n_shards)

    if base_eval:
        summary["eval_base"] = evaluate(BASE_MODEL, "eval_base")
        save()

    current = start_model
    if not current:
        merged_sft = work / "ckpt_sft_merged"
        if not (merged_sft / "config.json").exists():
            demo_dir = work / "demos"
            chunks = _shards(list(range(n_demos)), n_shards)
            args = [(level, c, demo_policy, visual, 0.5, str(demo_dir / f"shard{k}")) for k, c in enumerate(chunks)]
            summary["demos"] = list(demo_shard.starmap(args))
            volume.reload()
            sft_jsonl = work / "sft_warmstart.jsonl"
            summary["n_sft_rows"] = _concat_jsonl([demo_dir / f"shard{k}" / "sft.jsonl"
                                                   for k in range(len(chunks))], sft_jsonl)
            save()
            train_and_merge.remote("sft", {
                "model_name_or_path": BASE_MODEL, "dataset": str(sft_jsonl), "packing": not visual,
                "output_dir": str(work / "ckpt_sft_lora"), "dataset_num_proc": 2,
            }, str(merged_sft))
            volume.reload()
        current = str(merged_sft)
        summary["eval_sft"] = evaluate(current, "eval_sft")
        save()

    for r in range(1, rounds + 1):
        rd = work / f"round{r}"
        merged = rd / "ckpt_grpo_merged"
        if not (merged / "config.json").exists():
            start = 100_000 + (r - 1) * n_rollout_seeds
            chunks = _shards(list(range(start, start + n_rollout_seeds)), n_shards)
            args = [(current, level, c, group_size, fork_turns, visual, max_tokens, 0.8,
                     str(rd / "data" / f"shard{k}"), f"r{r}-{run_name}-{k}") for k, c in enumerate(chunks)]
            rolls = list(rollout_shard.starmap(args))
            volume.reload()
            grpo_ds = rd / "offline_grpo.jsonl"
            n_groups = _concat_jsonl([rd / "data" / f"shard{k}" / "offline_grpo.jsonl"
                                      for k in range(len(chunks))], grpo_ds)
            n_roll = sum(x["n_rollouts"] for x in rolls)
            summary[f"round{r}_rollouts"] = {
                "n_rollouts": n_roll, "n_offline_grpo_groups": n_groups,
                "mean_reward": round(sum(x["mean_reward"] * x["n_rollouts"] for x in rolls) / max(1, n_roll), 4),
            }
            save()
            if n_groups < 2:
                raise RuntimeError(f"round {r}: {n_groups} non-degenerate rollout groups; the train/test split "
                                   "needs at least 2, so collect more seeds or a larger group")
            train_and_merge.remote("grpo", {
                "model_name_or_path": current, "dataset": str(grpo_ds),
                "output_dir": str(rd / "ckpt_grpo_lora"), "dataset_num_proc": 2,
            }, str(merged))
            volume.reload()
        current = str(merged)
        summary[f"eval_round{r}"] = evaluate(current, f"eval_round{r}")
        save()

    summary["final_model"] = current
    save()
    return summary


@app.local_entrypoint()
def main(
    mode: str = "smoke",
    level: int = 1,
    visual: bool = True,
    rounds: int = 1,
    n_demos: int = 4,
    demo_policy: str = "staged",
    n_rollout_seeds: int = 1,
    group_size: int = 2,
    fork_turns: int = 0,
    n_eval: int = 2,
    max_tokens: int = 1024,
    n_shards: int = 8,
    base_eval: bool = True,
    start_model: str = "",
    model: str = BASE_MODEL,
    run_name: str = "modal-smoke",
) -> None:
    if mode == "eval":
        res = run_eval.remote(model, level, n_eval, visual, max_tokens, n_shards, run_name)
    elif mode == "smoke":
        res = run_halo_pipeline.remote(
            mode=mode, level=level, visual=visual, rounds=rounds, n_demos=n_demos,
            n_rollout_seeds=n_rollout_seeds, group_size=group_size, fork_turns=fork_turns,
            n_eval=n_eval, max_tokens=max_tokens, run_name=run_name,
        )
    elif mode == "train":
        res = orchestrate_train.remote(
            level=level, visual=visual, rounds=rounds, n_demos=n_demos, demo_policy=demo_policy,
            n_rollout_seeds=n_rollout_seeds, group_size=group_size, fork_turns=fork_turns, n_eval=n_eval,
            max_tokens=max_tokens, n_shards=n_shards, run_name=run_name, base_eval=base_eval,
            start_model=start_model,
        )
    else:
        raise ValueError(f"unknown mode {mode!r}; use 'smoke', 'train' or 'eval'")
    print(json.dumps(res, indent=2))
