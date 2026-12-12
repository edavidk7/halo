# Engineering Worklog — `ft-inkling` (`thinkingmachines/Inkling-2-Mini` on `lens-env`)

Last updated: 2026-12-12 15:15 UTC (Modal session, `level2-grpo1` in progress)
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

### Modal bring-up (2026-12-12, `06da3bed` and later)
- **Modal works from the agent shell** (`modal profile current` = `edavidk7`); no separate terminal needed.
- **Fixed on the way to a working Modal run**:
  - Eval seeds are absolute (`levels.yaml`: train `[0, 1e6)`, eval `[1e6, 2e6)`); `evaluate_policy_remote` defaulted `start_seed=0` on `split="eval"`, which `check_seed` refuses. It now defaults to the split's first seed.
  - `LensSessionWorker` keeps sessions in container memory: each caller now binds its own `shard` parameter (own container pool) and `scaledown_window=1800`, so `session_step` always reaches its session.
  - `run_halo_modal.py` computed `parents[2]` of its own path at import, which fails inside the container (`/root`); local paths are now resolved only when `modal.is_local()`.
  - Smoke Offline GRPO with 1 live group failed Halo's train/test split; smoke tops up to 4 groups, the orchestrator refuses a round with < 2 groups.
  - Base eval OOMed on 1× H200 (`eager_attention_forward` fp32 `[heads, T, T]` on multi-image prompts). `TransformersClient` now loads VLMs via Halo's `load_frozen_auxiliary_model` (family patches + `inkling2_relative_flex` prefill).
- **Verified on Modal (smoke run `modal-smoke-1212c`)**: T4 demos, Halo SFT-VLM on H200 (2 steps, `train_loss 0.4748`, 29 s), `merge_peft_adapters.py` bf16 merge of Inkling-2-Mini, live multimodal rollouts against the T4 worker. Offline GRPO and eval re-verifying in `modal-smoke-1212d`.
- **New modes** in `lens-env/scripts/run_halo_modal.py`: `--mode train` (remote orchestrator; eval / demo / rollout shards fanned over `--n-shards` H200s; resumes finished stages by `--run-name`) and `--mode eval --model <hub id or /mnt/halo path>` (the single-command eval).

### Physics re-validation after `38c5182e` (Modal T4, 2026-12-12)
- Category tests (`category_tests`, 6 pairs each): every Level-2 (A–G) and Level-3 (A–H) category is `ready`, with BIC separation 1.0 everywhere except L3-H 0.833. Weakest threshold accuracy: L3-B 0.583, L3-E 0.583, L3-H 0.5. Fits take 5–30 s each on a T4.
- `staged` baseline, Level 2, `split="train"`, 12 episodes: mean score 0.5937 ± 0.0667, claim accuracy 0.736 (per category: A 0.583, B 0.75, C 1.0, D 0.25, E 0.583, F 0.917, G 0.917).
- Not measured yet: the eval-split `oracle` / `staged` / `oneshot` baselines for Levels 2 and 3 (preempted twice and then stopped).

### Modal GPU-quota deadlock (fixed)
- Each H200 eval/rollout shard used to call its own T4 `LensSessionWorker`. With 8 shards plus other jobs, the T4 containers queued behind the account's GPU limit while the H200s held theirs, and no episode ever started.
- Shards now run `lensenv.runner.http` inside their own container from a separate JAX venv (`/opt/jaxenv`, `XLA_PYTHON_CLIENT_PREALLOCATE=false`) and talk to it over `HTTPRunner`: one GPU per shard. Only demo collection (CPU container) still calls the T4 worker.
- HF `generate` on Mini is launch-bound (policy process ~95% CPU, GPU ~22%) because decode runs eager attention over 48 layer calls a token; per-episode time decides the rollout budget.

### Policy sampling moved to vLLM (2026-12-12)
- Measured HF `generate` on Mini (smoke `modal-smoke-1212e`, L1, `max_tokens=1024`): 90–220 s a turn (~5 tok/s), ~25 min a 10-turn episode. Too slow for any real rollout budget.
- `public.ecr.aws/whitecircle/halo:vllm-0.34.0rc1.dev1133` registers `Inkling2LoopForConditionalGeneration`. Release with `--quantization inkling2 --moe-backend triton`: 160 s load, 1024 tokens in 8.3 s single-stream.
- That build refuses transformers' re-serialized config (`loop_num_passes ... need loop_config.is_varloop=true`) and bf16 expert banks. `_export_for_vllm` therefore writes `<merged>_vllm` = the release files with every merged **non-expert** tensor swapped in (cast to the release dtype); experts stay the release's NVFP4/MXFP8 (valid because the LoRA targets text attention only).
- Eval/rollout shards (`vllm_image` + `/opt/jaxenv`) serve the policy with vLLM, run 8 co-located lensenv servers, and play ~16 episodes concurrently through `OpenAICompatibleClient`. Training and merging stay on `halo:hopper-1.3.1`.
- End-to-end check (`runs/evals/vllm-e2e-smoke-l2`, smoke-merged model, L2, 4 eps, `max_tokens=1536`): mean 0.4477 ± 0.2616; 2 episodes hit 0 after 12 invalid replies each (completions cut at `max_tokens` before a JSON action). Generation 44–174 s an episode.
- Smoke `modal-smoke-1212e` passed all 5 stages on Modal (SFT → merge → rollouts → Offline GRPO → merge → eval; L1 eval 0.9869 on 2 episodes).
- **Launched `level2-run2`**: `--level 2 --rounds 3 --n-demos 128 --n-rollout-seeds 64 --group-size 4 --fork-turns 1 --n-eval 48 --max-tokens 2048`. Results land in `/mnt/halo/runs/level2-run2/run_summary.json` (volume `halo-lensenv-runs`).

### `level2-run2` results and the eval-harness fault (2026-12-12)
- `level2-run2` (old harness, greedy, n=48 eval seeds, `max_tokens=2048`): base 0.473 ± 0.064 → SFT 0.338 ± 0.059 → GRPO r1 0.327 ± 0.059; r1 train rollouts (T=0.8) 0.736. Stopped by the participant after r1 (all Modal GPUs killed); artifacts stay on the volume under `runs/level2-run2`.
- **Why the SFT demos hurt** (`sft_warmstart.jsonl`, 81 of 128 `staged` demos kept at score ≥ 0.5, kept mean 0.777): all 564 assistant turns are a bare JSON action with no reasoning; the scripted thresholds behind each escalation never appear in the transcript; one rigid template (every MAP fit 1000 steps, one VI 600-step fit, then submit; 0 `compare`). `staged` was never measured on eval seeds. SFT from scripted demos is dropped; GRPO now starts from the base model.
- **Why greedy eval sat far below rollouts**: eval episodes averaged 7.1–9.7 invalid replies (first at turn 3) and only 21–28 of 48 submitted, against 244 of 256 for rollouts. Single-H200 repro (`runs/diag/repro1`, 6 eval seeds × {greedy, T=0.8}, raw replies logged): invalid replies are completions cut at `max_tokens`. Two kinds: long but sane reasoning (finished replies: median 666, max 1886 tokens) and repetition loops (8-gram repeat fraction median 0.67 in cut replies vs 0.00 in finished ones). Every cut reply stayed in the chat history and seeded the next one with its loop; greedy loops more than T=0.8.
- **Fix (`c2b4949b`)**: past assistant turns keep only their JSON action (`agent_prompt.history_reply`), or a note when the reply had none, the same form replayed fork prefixes already used, so train and eval prompts match; the raw reply moves to `turn_logs[].reply`. Runs use `--max-tokens 4096`. Base eval with the fix: **0.692 ± 0.037** (n=48, greedy). Numbers from before `c2b4949b` are not comparable with later ones.
- Known gap: `rollout_to_sft_row` now sees compacted history, so rollout SFT rows would be bare-JSON again; unused while training is GRPO-only, and must keep full replies before any rejection-sampling SFT.

### `level2-grpo1` (launched 2026-12-12 ~12:50 UTC, app `ap-9CFxFgPhOqEZj3ywlae8Fm`)
- `--mode train --level 2 --rounds 3 --n-rollout-seeds 24 --group-size 4 --fork-turns 1 --n-eval 48 --max-tokens 4096 --n-shards 1 --start-model thinkingmachines/Inkling-2-Mini --run-name level2-grpo1`: one H200 at a time (plus the CPU orchestrator), at the participant's request.
- `eval_base` 0.6921 ± 0.037 (n=48). Round 1 rollouts: 20 of 24 seeds finished after ~1h50m at mean 0.857 (T=0.8); long episodes make a slow tail. Many groups score 0.95–0.99 across all members, so few carry an advantage; if round 1 gives too few informative groups, oversample hard seeds or failing L2 categories.
- RCI (`rci4`, SLURM, H200 NVL) was tried and dropped: no Docker (Apptainer only), a 30-min interactive job and a full queue (23 of 24 GPUs busy). `~/personal/apptainer/` there holds `halo-hopper-1.3.1.sif` and `vllm-inkling2.sif` (vLLM 0.34.0rc1.dev1133); the repo clone is `~/personal/halo-private`.

## 3. Environment & Infrastructure Notes

- **`rci4` (`/mnt/personal/korcadav/`)**:
  - Repo checkout on `work`: `/mnt/personal/korcadav/halo-private`
  - Cached `Inkling-2-Mini`: `/mnt/personal/korcadav/cache/hf`
  - JAX + `herculens 0.4.0` venv: `/mnt/personal/korcadav/scratch/lensenv-venv`
  - Halo 1.3.1 Apptainer SIF: `/mnt/personal/korcadav/apptainer/halo-hopper-1.3.1.sif` (11 GB) — **note**: RCI's `h02` runs non-LTS NVIDIA driver `575.51.03` (CUDA 12.9), which rejects Halo's `torch+cu130` / CUDA 13.2 forward-compat (`Error 803`). Use `/mnt/personal/korcadav/scratch/halo-cu128-venv` (`torch 2.11.0+cu128` + Halo 1.3.1's exact pinned `transformers 5.26.0`, `trl 1.14.2`, `peft 0.22.0`, `liger-kernel 0.8.6`, `fla-core 0.6.0`) on RCI.
- **Modal (`edavidk7`)**:
  - `MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run lens-env/scripts/run_halo_modal.py --mode smoke` (and `--mode train --level 2 --rounds 2 --run-name level2-run1`) runs on stock `public.ecr.aws/whitecircle/halo:hopper-1.3.1` (CUDA 13 works natively on Modal).
  - Must be invoked from a host/terminal with direct gRPC access to `api.modal.com` (blocked inside proxied agent shells).
- **Teammate branch note (`origin/dan_experiments`, commit `a99b12ec`)**:
  - Contains Dan's 3D Optical Black-Box environment (`halo/environments/tasks/optics/`, registered as `optical_black_box` in `halo/environments/registry.py`, plus dataset/benchmark/visualizer/Modal vLLM scripts and 17 physics/grader tests).
  - Currently branched off `origin/main` (`6de58dbc`), NOT `competition`/`work`, so it must be cherry-picked onto a branch descending from `origin/work` before it counts as competition work.

## 4. What Is Left To Do — Both Environments (Priority Order)

### A. Lensing Environment (`lens-env` — on `work`, Path 1 Iterative Offline RL for `Inkling-2-Mini`)
Done: Modal end-to-end smoke, physics re-validation, vLLM sampling, eval-harness fix, base eval (0.692 ± 0.037, L2, n=48).
1. **Finish `level2-grpo1`** (in progress): 3 GRPO rounds from base, `eval_round{r}` after each; the trained model must beat 0.692 on the same 48 seeds. If a round's groups are mostly ties, rerun with harder seeds or more forks.
2. **`lens-env/scripts/eval_local.sh`**: the one-command local eval for judges (vLLM Inkling 2 image + JAX venv, 1 H200, 48 eval seeds, base or trained model).
3. **Private HF repos under `dave7k`**: vLLM-ready model (release layout with trained attention swapped in), training data (rollouts / GRPO rows), eval seed spec; public only when the participant says so.
4. **Optional if time allows**: eval the trained model at T=0.8 too; L3 training.

### B. Dan's 3D Optical Black-Box Environment (`optical_black_box` — on `work` as `7d07fff2`, cherry-picked from `a99b12ec`)
1. **Branch ancestry**: done (`7d07fff2` on `work`). Stretch goal given the cutoff; lens-env comes first.
2. **Fix 4 code/eval bugs in `halo/environments/tasks/optics/` & `scripts/environments/`**:
   - **Deterministic RNG**: replace process-salted Python `hash(...)` in `halo/environments/tasks/optics/environment.py` (line 229) with `hashlib.sha256` so Ray actors and repeated evals share identical noise.
   - **Unify prompt & tool loop**: remove the duplicated `_SYSTEM_PROMPT`/tool loop in `scripts/environments/benchmark_optics.py` (which already drifted on `center_u_mm`/`center_v_mm` decentering) and route eval through `OpticalBlackBoxEnvironment` / `scripts/environments/inference/eval_env.py --env_type optical_black_box`.
   - **Dataset schema & train/eval split hygiene**: update `scripts/environments/generate_optics_dataset.py` to emit disjoint `train` vs `eval` seed splits, include an `answer` column (required by `requires_answer = True`), forward `box_spec`/`max_experiments`/`difficulty` via `context_fields`, and stamp `trajectory.info["slices"] = {"difficulty": ...}` for per-tier Halo metrics.
   - **Add environment lifecycle tests**: expand `tests/cpu/environments/test_optical_black_box.py` to test `build_environment("optical_black_box", ...)`, `reset` → `fire_laser` → per-row budget exhaustion → `submit_hypothesis` early termination → text-JSON fallback → `_grade_episode` → `rollout_metrics`.
3. **Pass Halo convention & doc gates**:
   - Run `ruff` and `pytest -m cpu tests/cpu/conventions tests/cpu/environments` in Halo 1.3.1 (fix any import-layering, inline-import, docstring, or registry-roster test failures).
   - Document `optical_black_box` in `agent-docs/training-methods/async-grpo/environments/README.md` (and `skills/docs/docs-ownership.md`).
4. **Wire Halo training & verify Inkling-2 serving**:
   - **If training `Inkling-2-Small` (or Qwen3/Gemma/etc.) via live Async Environmental GRPO**: add an `examples/grpo/environmental/` YAML (`environment_type: optical_black_box`, `max_turns: 24`, `rewards: [{source: environment}]`, `context_fields: [box_spec, max_experiments, difficulty]`). Pure NumPy runs natively inside Halo's Ray CPU actors with no sidecar server.
   - **If training `Inkling-2-Mini`**: Halo refuses live Environmental GRPO on Mini (`INKLING2_LOOP`), so add an Iterative Offline RL (SFT + Offline GRPO) collector/exporter over `OpticalBlackBoxEnvironment` + `Inkling-2-Mini` LoRA configs (same Path 1 pattern as `lens-env`).
   - **Verify `scripts/environments/modal_serve_inkling2_mini.py` & `run_inkling2_mini_optics_eval.sh` live**: `docker/vllm/patches/patch_vllm_inkling2.py` only strips `quantization_config` for `model_type == "inkling2"` (Small), not `"inkling2_loop"` (Mini) — test whether vLLM serves Mini or fall back to HF `TransformersClient` / merged bf16 weights.
5. **Run base eval → Halo training → post-training eval**:
   - Measure base model on held-out `eval` split (3 seeds), train with Halo, re-evaluate on the exact same held-out split, and check for general regressions.

### C. Final Submission Checklist (Shared — Before Dec 13, 11:59 PM PT)
1. **Pick the final submission scope** (single combined multi-environment post-trained model or primary environment on `ft-inkling`) and verify zero train/eval overlap plus a general capability regression check.
2. **Verify single-command reproduction**: test `finetune.eval_command` and `run.command` from a clean checkout on both the base model and trained model (3 seeds).
3. **Publish on HuggingFace (public before cutoff, White Circle Halo Competition cards)**:
   - Final checkpoint/adapter (`finetune.checkpoint`), full training dataset (`finetune.dataset`), eval dataset (`finetune.eval_data`).
4. **Complete manifest & writeup**:
   - Fill `competition/submission.yaml` (sections 1, 2, 3, 5, 7, plus section 6 & `partner_tracks: [modal]` if Modal ran) and matching one-page `competition/SUBMISSION.md` naming branch `work`.
   - Publish public writeup on HuggingFace Space or Lovable (`Team lead: @edavidk7`, `Platforms used` section) and X post (`finetune.post`).
   - Scan/redact agent trajectories with `trufflehog` if attaching them (`trajectories`).
5. **Final push**: set `final_review: true`, run `ruff` / `pytest` / YAML schema check / file-size check (<10 MB per file, <100 MB total) / secret check, push `work` to `origin`, then push `work` to `public` before the cutoff.
