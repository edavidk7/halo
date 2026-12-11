# Engineering Worklog — `ft-inkling` (`thinkingmachines/Inkling-2-Mini` on `lens-env`)

Last updated: 2026-12-11
Branch: `work` (descends from `halo/competition` tip `f46dfdbb0bd1217101ed308fd449485d0602d01e`, Halo 1.3.1)
Cutoff: Dec 13, 11:59 PM PT (Dec 14, 7:59 AM UTC)

## 1. Track & Architecture Decisions

- **Track / Model**: `ft-inkling` on `thinkingmachines/Inkling-2-Mini` (`inkling2_loop` / `inkling2_loop_text`).
  Recorded in `competition/submission.yaml` and `competition/SUBMISSION.md` (with `@edavidk7` acknowledgment).
- **Training method (Path 1 — Iterative Offline RL in Halo 1.3.1)**:
  - Halo refuses live Online / Async Environmental GRPO on `Inkling-2-Mini` (`INKLING2_LOOP` has no validated adapter or weight sync).
  - Halo 1.3.1 natively supports **SFT-VLM** (`scripts/training/sft.py`) and **Offline GRPO-VLM** (`scripts/training/grpo/offline.py`, image groups in `prompt`) plus **DPO / SMPO** on `Inkling-2-Mini`.
  - `Inkling-2-Mini` dequantizes from NVFP4/MXFP8 to bf16 (~49.2 GB) via `from_pretrained` and trains LoRA r16 on text-tower attention `*.linear` on 1× H200 (141 GB) or 1× B200 (180 GB) at EP1.
- **JAX isolation**:
  - Halo's container is PyTorch-only (no `jax` / `herculens`), so `lens-env` runs out-of-process behind a `Runner` boundary — either a local stdlib HTTP server (`lensenv.runner.http`) or a Modal T4 `LensSessionWorker` (`lens-env/scripts/run_halo_modal.py`, `lensenv/runner/modal_app.py`).

## 2. What Has Been Built & Verified

### Branch & setup (`738dd326`, `c8f7a5d0`, `8e35c8da`)
- Merged `halo/competition` (Halo 1.3.1, `f46dfdbb`) and `origin/lensing-env` (`3735557c`) into `work`.
- Updated `base_commit` to `f46dfdbb0bd1217101ed308fd449485d0602d01e`, set `track: "ft-inkling"`, `extra.model: "thinkingmachines/Inkling-2-Mini"`, and recorded acknowledgment in `competition/SUBMISSION.md`.
- Cleaned up temporary `training_infra` branch (deleted locally, on `origin`, and on `rci4`).

### Halo Path 1 pipeline (`25bf86d6`, `ae805412`, `dfb235da`)
- **HTTP & Stateful Modal runners**:
  - `lens-env/lensenv/runner/http.py`: stdlib `ThreadingHTTPServer` (`/health`, `/call`, `/session_start`, `/session_step`, `/session_close`, `/baseline_demo`, optional `LENSENV_SERVER_TOKEN`, serialized execution lock) + `HTTPRunner` (loopback bypasses `HTTP_PROXY`).
  - `lens-env/lensenv/runner/modal_app.py`: added stateful `LensSessionWorker` (`@app.cls(gpu="T4")`) + `StatefulModalRunner` alongside stateless `ModalRunner`; added missing `optax` and `tqdm` to image deps.
  - `lens-env/lensenv/jobs.py` & `lens-env/lensenv/env.py`: added `health`, `session_close`, `baseline_demo`, `invalid_reply_error` forwarding, and `LensEnv` context-manager cleanup.
- **Local HF client, Halo data exporters, rollout collector**:
  - `lens-env/lensenv/llm_clients.py`: added `TransformersClient` (`--client transformers`, optional `--adapter-path`) for multimodal/text sampling directly from `Inkling-2-Mini` inside Halo without vLLM.
  - `lens-env/lensenv/halo_data.py`: converts OpenAI `image_url` parts to Halo's `{"type": "image", "image": <path_or_data_uri>}`, collapses text-only turns to plain strings, and exports Halo SFT (`prompt`), Offline GRPO (`prompt`, `completions`, `rewards` — enforcing finite rewards and image-free completions), and DPO/SMPO (`prompt`, `chosen`, `rejected`) JSONLs.
  - `lens-env/lensenv/rollout_collect.py`: CLI (`baseline-sft`, `rollouts`, `eval`) with deterministic mid-episode action-prefix forking (`--fork-turns`) and `split="train"` guard on SFT export.
- **Halo 1.3.1 configs & drivers**:
  - `lens-env/halo_configs/inkling2-mini-sft-lora.yaml` (LoRA r16 text-tower `*.linear`, `pad_token: "<|endoftext|>"`, `assistant_message_template: "<|message_model|>"`, `packing: false` for VLM, no `freeze_vision_tower`).
  - `lens-env/halo_configs/inkling2-mini-offline-grpo-lora.yaml` (`use_chunked_grpo_logprobs: true`, `per_device_train_batch_size: 1`, `generate_eval_examples: false`, `kl_beta: 0.05`, `loss_type: dapo`, `quantile_norm`).
  - `lens-env/scripts/run_iterative_offline_rl.sh`: shell loop (rewrites `dataset:` into per-run YAMLs since `HaloArgumentParser` rejects `--dataset=` on CLI).
  - `lens-env/scripts/run_halo_modal.py`: single-GPU Modal app pairing T4 `LensSessionWorker` with 1× H200 `public.ecr.aws/whitecircle/halo:hopper-1.3.1` (`--mode smoke` and `--mode train`).

### `lens-env` blocker fixes (`38c5182e`)
1. **Compact PSF summary**: added `psf_summary(psf, pixel_scale)` in `lens-env/lensenv/geometry.py` and wired it into `lens-env/lensenv/session.py`, replacing the raw PSF matrix dump with compact scalars (`shape`, `pixel_scale`, `peak_fraction`, `sum`, `fwhm_arcsec`, `axis_ratio`, `position_angle_deg`; <300 chars even for 41×41 Hubble PSFs). `obs["psf"]["png"]` is unchanged when `visual=True`.
2. **Bounded WLS light amplitudes**: replaced unconstrained WLS in `lens-env/lensenv/inference.py` with a fixed-iteration primal-dual active-set solver `_box_masked_solve` (`jax.lax.scan`, exact KKT optimum) and fixed `_masked_solve` to mask off-diagonal blocks. Bounded `amp` slots stay inside `[low, high]` (> 0) across Adam/VI, implicit-function-theorem backward pass (inactive set only), MAP Newton polish + Laplace sampling (mapped via `from_theta`/`to_theta` in `z` space), and VI conditional draws, while unbounded shapelet `amps` remain signed.

### Verification completed
- **Local unit tests + lint**: `113 passed, 6 skipped`, `ruff check lens-env/` clean.
- **JAX `float64` runner tests on `rci4`**: `22 passed` across `test_agent_io.py`, `test_runner_linear.py` (including Level-1/Level-3 gradient parity, bounded-vs-signed box solve, and MAP/VI non-negative amplitude tests), `test_runner_polish.py`, `test_runner_noise.py`, `test_runner_nesting.py`.
- **End-to-end H200 smoke test on `rci4` (`h02`, NVIDIA H200 NVL 141 GiB)**:
  - `lensenv` JAX GPU smoke: passed (22.9s; SIS 1.79s, SIE 2.78s, cached refit 0.0s, score 0.995).
  - HTTP server + `baseline-sft --visual`: collected 4 Level-1 visual demos (`mean_score: 0.7543`).
  - Halo SFT-VLM (`scripts/training/sft.py`): 2 steps on 4,881-token visual rows in 18.5s (`loss 0.5171 -> 0.4743`, token acc `94.6% -> 95.2%`), saved 15 MB PEFT adapter.
  - Live multimodal rollout (`TransformersClient` + Stage A LoRA ↔ `HTTPRunner` on same H200 with `XLA_PYTHON_CLIENT_PREALLOCATE=false`): executed live `SIS` → `SIE+SHEAR` → `SUBHALO` fits from lens PNGs.
  - Halo Offline GRPO-VLM (`scripts/training/grpo/offline.py`): 2 steps on image-in-prompt groups in 8.4s (`loss 0.6428 / -0.6353`, `kl 0.0054`, completed cleanly).

## 3. Environment & Infrastructure Notes

- **`rci4` (`/mnt/personal/korcadav/`)**:
  - Repo checkout on `work`: `/mnt/personal/korcadav/halo-private`
  - Cached `Inkling-2-Mini`: `/mnt/personal/korcadav/cache/hf`
  - JAX + `herculens 0.4.0` venv: `/mnt/personal/korcadav/scratch/lensenv-venv`
  - Halo 1.3.1 Apptainer SIF: `/mnt/personal/korcadav/apptainer/halo-hopper-1.3.1.sif` (11 GB) — **note**: RCI's `h02` runs non-LTS NVIDIA driver `575.51.03` (CUDA 12.9), which rejects Halo's `torch+cu130` / CUDA 13.2 forward-compat (`Error 803`). Use `/mnt/personal/korcadav/scratch/halo-cu128-venv` (`torch 2.11.0+cu128` + Halo 1.3.1's exact pinned `transformers 5.26.0`, `trl 1.14.2`, `peft 0.22.0`, `liger-kernel 0.8.6`, `fla-core 0.6.0`) on RCI.
- **Modal (`edavidk7`)**:
  - `MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run lens-env/scripts/run_halo_modal.py --mode smoke` (and `--mode train --level 2 --rounds 2 --run-name level2-run1`) runs on stock `public.ecr.aws/whitecircle/halo:hopper-1.3.1` (CUDA 13 works natively on Modal).
  - Must be invoked from a host/terminal with direct gRPC access to `api.modal.com` (blocked inside proxied agent shells).
- **Teammate branch note**: `origin/dan_experiments` currently points to `origin/main` (`6de58dbc`, 0 commits of its own). Before pushing work there, branch from `origin/work` instead of `main`.

## 4. What Is Left To Do (Priority Order)

1. **Smoke-test `merge_peft_adapters.py` + Modal smoke run**:
   - Run `MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run lens-env/scripts/run_halo_modal.py --mode smoke` (validates stock Halo 1.3.1 image + `merge_peft_adapters.py` bf16 merge on `Inkling-2-Mini` + Modal T4 worker end-to-end).
2. **Validate `lens-env` post-fix physics readiness (quick)**:
   - Re-run Level-2/3 category tests (especially E & H) and baselines after the bounded-WLS fix; confirm real Hubble eval runs cleanly with the compact PSF summary.
3. **Run base `Inkling-2-Mini` held-out evaluation** (`split="eval"`, `--temperature 0.0`, `--max-tokens 1536`, Level 2 — and Level 1 / real Hubble if included in eval) across 3 seeds / fixed eval set to establish `result.baseline`.
4. **Full Halo post-training run on Level 2 (or Level 2+3)**:
   - Generate ~100–300 train-split SFT demonstrations (`staged`/`oracle` baselines + optional filtered teacher rollouts; log any teacher in `finetune.generated_with`).
   - Train cold-start Halo SFT-VLM (`scripts/training/sft.py`) → merge bf16 → eval on held-out `split="eval"`.
   - Run 2–3 rounds of Iterative Offline GRPO-VLM (`lensenv.rollout_collect rollouts --fork-turns 1` + `scripts/training/grpo/offline.py`; optionally shard seeds across 2–4 GPUs since HF `generate` is ~25s/turn) → merge → eval each round.
   - Run a general capability check to verify no regression.
5. **Reproducible eval & competition submission (before Dec 13, 11:59 PM PT)**:
   - Ensure `finetune.eval_command` & `run.command` run cleanly from a fresh checkout on both base and trained checkpoints (3 seeds).
   - Upload final checkpoint/adapter, full training dataset, and eval dataset to **public** HuggingFace repos (with White Circle Halo Competition cards; verify zero train/eval overlap).
   - Fill `competition/submission.yaml` (sections 1, 2, 3, 5, 7, plus section 6 & `partner_tracks: [modal]` if Modal was used) and `competition/SUBMISSION.md` (naming branch `work`).
   - Publish public writeup on HuggingFace Space or Lovable (with `Team lead: @edavidk7` and `Platforms used` section) and X post (`finetune.post`).
   - Scan/redact agent trajectories with `trufflehog` if attaching them (`trajectories`).
   - Set `final_review: true`, verify `ruff` / `pytest` / YAML schema / file size limits (<10 MB per file, <100 MB total) / zero secrets, push `work` to `origin`, then push `work` to `public` before the cutoff.
