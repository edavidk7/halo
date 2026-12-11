"""Single-GPU Modal runner for Halo 1.3.1 + lensenv Iterative Offline RL (Inkling-2-Mini).

Runs two clean Modal images in one app:
- `LensSessionWorker` (T4, JAX + herculens 0.4.0): executes lensenv physics fits and stateful episodes.
- `run_halo_pipeline` (1x H200 on `halo:hopper-1.3.1`, or 1x B200 on `halo:blackwell-1.3.1`): runs Halo SFT-VLM,
  LoRA merge, live multimodal rollouts against `LensSessionWorker`, Halo Offline GRPO-VLM, and held-out eval.

Usage (from your local terminal, authenticated with `modal setup`):
    MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run lens-env/scripts/run_halo_modal.py --mode smoke
    MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run lens-env/scripts/run_halo_modal.py --mode train --level 2 --rounds 2
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import modal

APP_NAME = "halo-lensenv-inkling2-mini"
_REPO_ROOT = Path(__file__).resolve().parents[2]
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

halo_hopper_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.1")
    .entrypoint([])
    .pip_install("modal>=1.0", "jsonschema>=4.0", "pyyaml>=6.0")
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

volume = modal.Volume.from_name("halo-lensenv-runs", create_if_missing=True, version=2)
app = modal.App(APP_NAME)


@app.cls(image=jax_image, gpu="T4", volumes={"/mnt/halo": volume}, timeout=3600, max_containers=8)
class LensSessionWorker:
    """Stateful T4 worker running JAX + herculens lensenv jobs."""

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

    def __init__(self) -> None:
        self._worker = LensSessionWorker()

    def call(self, job: str, payload: dict[str, Any]) -> dict[str, Any]:
        return self._worker.call.remote(job, payload)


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
        # Release GPU weights before launching Offline GRPO subprocess.
        del client

        grpo_ds = round_dir / "data" / "offline_grpo.jsonl"
        if mode == "smoke" and not read_jsonl(grpo_ds):
            # Fallback synthetic 2-completion visual groups from our real demos so smoke always exercises offline.py.
            demo_rows = read_jsonl(sft_jsonl)
            fallback = []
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


@app.local_entrypoint()
def main(
    mode: str = "smoke",
    level: int = 1,
    visual: bool = True,
    rounds: int = 1,
    n_demos: int = 4,
    n_rollout_seeds: int = 1,
    group_size: int = 2,
    fork_turns: int = 0,
    n_eval: int = 2,
    max_tokens: int = 1024,
    run_name: str = "modal-smoke",
) -> None:
    if mode == "train" and n_demos == 4:
        n_demos, n_rollout_seeds, group_size, fork_turns, n_eval = 64, 32, 4, 1, 24
    res = run_halo_pipeline.remote(
        mode=mode,
        level=level,
        visual=visual,
        rounds=rounds,
        n_demos=n_demos,
        n_rollout_seeds=n_rollout_seeds,
        group_size=group_size,
        fork_turns=fork_turns,
        n_eval=n_eval,
        max_tokens=max_tokens,
        run_name=run_name,
    )
    print(json.dumps(res, indent=2))
