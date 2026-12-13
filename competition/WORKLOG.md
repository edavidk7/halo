# Engineering Worklog — `ft-inkling` (`thinkingmachines/Inkling-2-Mini`; focus moved from `lens-env` to `optical_black_box`)

Last updated: 2026-12-12 ~18:50 UTC (optical black-box base eval done: 0.202 ± 0.016)
Branch: `work` (descends from Halo's `competition` tip `f46dfdbb0bd1217101ed308fd449485d0602d01e`, Halo 1.3.1)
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
- Merged Halo's `competition` (Halo 1.3.1, `f46dfdbb`) and `origin/lensing-env` (`3735557c`) into `work`.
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

### `level2-grpo2` and dropping lens-env (2026-12-12)
- `level2-grpo1` round 1 was nearly a no-op: Halo kept 23 of 45 groups (every turn-1 fork prompt exceeded `max_prompt_length=4096` once its images expand, ~5.5k tokens; the rest tied), giving a few optimizer steps inside an 8-step warmup. eval_round1 0.6756 ± 0.037 vs base 0.6921. Stopped.
- `7dc10d86`: Offline GRPO template now 8192 prompt / 4096 completion tokens, grad-accum 4, warmup 2, 2 epochs; the orchestrator reuses a round's collected rollouts. `level2-grpo2` (app `ap-KgxR3p7ZuLZYYQ9KmyZtt4`) retrained round 1 on the same base rollouts: 45/45 groups kept, 802 s on 1 H200, no OOM.
- **eval_round1 0.6698 ± 0.0392** (n=48); paired with base −0.022 ± 0.026 (13 seeds better, 15 worse): no measurable effect. Likely causes: groups exist only at turns 0–1 while episodes are decided later; rollouts average ~0.81 with many groups ≈0.95+ across members, so few groups carry advantage; eval noise ≈ ±0.035.
- `d3114266` added `lens-env/scripts/eval_local.sh` (one-command Docker eval; not run end to end) and `rollout_collect.evaluate_seeds` (parallel, resumable eval shared by the CLI and Modal).
- **Lens-env is dropped at the participant's decision** (run stopped 2026-12-12 ~17:15 UTC). Everything stays on the volume under `runs/level2-grpo{1,2}`. Lessons that carry over: keep only actions in past assistant turns (cut replies seed loops), size `max_prompt_length` from measured prompts with images expanded, and check Halo's "Kept N/M groups" line before trusting a round.

### Optical black-box review and fixes (2026-12-12, `fbc7d32d`)
- How it works: a seeded generator builds a sealed 100 mm cube (center: empty / mirror / beamsplitter / polarizing beamsplitter / prism; each of 6 ports: empty or lens / polarizer / waveplate / slit / grating / pinhole, decentered or tilted on medium/hard). The agent calls `fire_laser` (port, offset, tilt, wavelength, polarization, screen distance, analyzer) within a 12/16/20-shot budget and reads screen peaks (position, intensity, width, polarization); `submit_hypothesis` ends the episode. A numpy simulator (ray tracing, Gaussian beams, 3D Jones polarization, dispersion, diffraction) answers in milliseconds. Grade in [0, 1]: 0.25 center + 0.35 port types + 0.40 port parameters, smooth partial credit, symmetry-aware.
- Fixed: noise seeded by SHA-256 of the box (`build_noise_rng`) instead of process-salted `hash()`, in the environment and the benchmark; disjoint box-seed splits (train `[0, 1e9)`, eval `[1e9, 2e9)`, rows carry `seed` and `split`, `--split` on the dataset script); one system prompt in `optics/prompts.py` (torch-free) shared by the environment and `benchmark_optics.py`. 19 optics CPU tests pass (run with `halo` stubbed, not yet in the image).
- The generator already writes the `answer` column (an earlier note said it did not).

### Optical black-box base eval: harness fixes (2026-12-12, `990e30b3`)
- First base eval (`runs/optics/base-eval60`, 60 eval-split boxes, 20 per difficulty, greedy, `max_tokens` 4096, vLLM `--enable-auto-tool-choice --tool-call-parser inkling --reasoning-parser inkling`): **0.000 on all 60, 0 submissions**. Tool calls parse fine (6–8 shots a box). 177 replies were cut at the cap inside the thinking block (finished replies: median 253 tokens); 59 of 60 episodes ended on a cut reply; the benchmark stopped after 2 nudges with no hypothesis.
- Causes: Inkling 2's chat template defaults to `reasoning_effort` 0.9 and re-renders `reasoning_content` of past turns, so each runaway thought (~4.1k tokens) was fed back; the benchmark aborted an episode on malformed tool-call JSON.
- Tried and not enough: vLLM `thinking_token_budget` (the Inkling reasoning parser closes the whole message when the cap binds, so no tool call follows); `reasoning_effort: none` and a named `tool_choice` on a final turn (Mini still thinks ~8k tokens).
- Fix in `benchmark_optics.py` (OpenAI provider): past assistant turns keep only text and tool calls (prompts stay ~3.9k tokens); `--thinking_level` goes out as the template's `reasoning_effort`; malformed tool arguments come back as an argument error; an episode that ends without a submission gets one last turn prefilled into its JSON answer (`continue_final_message`, no thinking block), recorded as `forced_submit`. 6-box check (`base-check6-prefill`, effort medium, `max_tokens` 8192): 100% graded, mean 0.195 (easy 0.27, medium 0.19, hard 0.12; n=6, not a result).
- one-H200 Modal eval (now `scripts/environments/modal_optics_grpo.py --mode eval`) (eval-split dataset → vLLM → benchmark → `runs/optics/<out-name>`). Full base run `base-eval60-v2` launched with effort medium, `max_tokens` 8192.
- Implication for training: Mini rarely submits on its own; the rollout collector must use the same harness (history without reasoning, forced final answer), and GRPO should reward submitting before the budget runs out.

### Optical black-box base result (2026-12-12, `base-eval60-v2`)
- Inkling-2-Mini, 60 eval-split boxes (seed 0, `--split eval`, 20 per difficulty), greedy, `max_tokens` 8192, `--thinking_level medium`, forced final answer when no submission; 1 H200, 26 min, 0 errors.

  | Split | n | Total | All-empty floor | Center | Port type | Port param | Shots |
  |---|---|---|---|---|---|---|---|
  | easy | 20 | 0.248 ± 0.029 | 0.239 | 0.302 | 0.450 | 0.037 | 6.2 |
  | medium | 20 | 0.224 ± 0.027 | 0.156 | 0.195 | 0.392 | 0.096 | 8.4 |
  | hard | 20 | 0.134 ± 0.023 | 0.053 | 0.191 | 0.200 | 0.040 | 8.4 |
  | all | 60 | **0.202 ± 0.016** | 0.149 | 0.229 | 0.347 | 0.058 | 7.7 |

- The all-empty floor is the grade of a hypothesis with every slot `empty` on the same boxes. Mini is ~0.05 above it overall and within noise of it on easy boxes; parameter credit is near zero.
- 59 of 60 answers came from the forced final turn; 1 episode called `submit_hypothesis` itself. Mini fires ~8 shots, then reasons until the token cap.
- Training targets: submit unprompted, choose discriminating shots, read parameters. Report a trained model against both 0.202 and the 0.149 floor.
- Docs: `agent-docs/training-methods/async-grpo/environments/tasks/optical-black-box.md` (environment, reward, data splits, benchmark), registry and runtime rows in the environments README, ownership row in `skills/docs/docs-ownership.md`.

### Optical black-box iterated Offline GRPO `grpo1` (launched 2026-12-12 ~23:20 UTC, `fbbd71cf`)
- `scripts/environments/collect_optics_grpo.py` + `scripts/environments/modal_optics_grpo.py --mode train --run-name grpo1 --rounds 3 --n-boxes 32 --group-size 4 --answer-samples 4`; config `examples/grpo/offline/inkling2/inkling2-mini-optics-lora.yaml` (attention LoRA r16, lr 5e-5, kl_beta 0.05, 1 epoch, grad-acc 8). One H200 at a time; outputs `runs/optics/grpo1/round<r>/`.
- Groups: `first_move` (box opening prompt, first reply of 4 episodes at T=0.8, episode grade) and `answer` (one episode's history to the forced-answer turn, 4 sampled diagnoses, each graded). Render check (`--mode check-render`) confirmed tools, `reasoning_effort` medium (`Thinking effort level: 0.7`), native tool calls and the prefilled answer opening render as vLLM served them.
- Round 1: 128 episodes, mean 0.224 at T=0.8, 2 self-submitted; 32 first-move + 122 answer groups, 147/149 train groups kept; 74 steps, 1,603 s on one H200.
- Round 1 eval (same 60 boxes, greedy): **0.215 ± 0.016**, paired vs base +0.013 ± 0.016 (29 wins, 24 losses): within noise. Center 0.229 → 0.290, port type 0.347 → 0.328, port param 0.058 → 0.069, shots 7.7 → 6.8, 0 self-submitted.
- Round 2 (from round 1's checkpoint, fresh boxes): 128 episodes, mean 0.229 at T=0.8; 147/148 train groups kept; 1,643 s. Eval **0.195 ± 0.015**, paired vs base −0.007 ± 0.017: within noise. Center 0.190, port type 0.336, port param 0.075, shots 7.0, 0 self-submitted.
- Round 3: 128 episodes, mean 0.230 at T=0.8; 143/147 train groups kept; 1,575 s. Eval **0.190 ± 0.016**, paired vs base −0.012 ± 0.016. Center 0.190, port type 0.350, port param 0.051, shots 7.6, 0 self-submitted.
- Verdict on `grpo1`: no round differs from base beyond noise (paired +0.013, −0.007, −0.012, each ±0.016); none learned to submit unprompted. Checkpoints stay in the volume (`runs/optics/grpo1/round<r>/ckpt_merged{,_vllm}`).
- `grpo2` (app `ap-70n6MZxpcKJ1JOSpdc1eEx`, launched 2026-12-13 ~05:40 UTC): answer-weighted single round from base, 64 boxes × 2 episodes, 8 sampled answers per history, 2 epochs (`--overrides '{"num_train_epochs": 2.0}'`).
- `grpo2` result: 128 episodes, mean 0.205 at T=0.8; 180 informative groups, 174/176 train groups kept; 2 epochs, 6,193 s on one H200. Eval **0.230 ± 0.017**, paired vs base +0.028 ± 0.018 (34 wins, 20 losses): best run so far, still under 2 standard errors. Center 0.235, port type 0.372, port param 0.102 (base 0.058), shots 6.3, 0 self-submitted, 0 errors. Checkpoint `runs/optics/grpo2/round1/ckpt_merged{,_vllm}`.
- `grpo2` round 2 (from round 1's checkpoint, fresh boxes, seed 2000; app `ap-sKxa44E4BUxQNV1Qg6jbvP` after a cancelled first attempt): 128 episodes, mean 0.248 at T=0.8, 2 self-submitted; 64 first-move + 117 answer groups, 174/175 train groups kept; 2 epochs, 6,103 s. Eval **0.240 ± 0.018**, paired vs base +0.038 ± 0.017 (31 wins, 22 losses), vs round 1 +0.011 ± 0.018. Center 0.303, port type 0.364, port param 0.093, shots 6.9, 0 self-submitted, 0 errors. Checkpoint `runs/optics/grpo2/round2/ckpt_merged{,_vllm}`.
- Round 1 group signal: first-move groups mean reward spread 0.200 (sd 0.080), answer groups 0.166 (sd 0.066). The groups carry signal; ~600 rows and one epoch per round have not moved the greedy eval beyond its ±0.016 noise.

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

### A. Optical Black-Box (`optical_black_box`) — current focus
1. **Base eval**: done, 0.202 ± 0.016 (all-empty floor 0.149), `runs/optics/base-eval60-v2`.
2. **Offline training loop for Mini**: built and running (`grpo1`, see above). Round 1 is within noise of base; rounds 2–3 running. Next levers if flat: more answer samples per history (dense signal on parameter reading), rejection-sampling SFT on the best episodes' turns.
3. **Remaining fixes**: the tool schemas are still written twice (environment and benchmark); the benchmark adds a wall-clock line to the user prompt that training would not see; no lifecycle tests (`build_environment` → reset → `fire_laser` → budget → submit → grade); no `context_fields`/difficulty slices config; `fire_laser` does not enforce its documented ±12 mm / ±45° ranges; an all-empty hypothesis scores ~0.2 on easy boxes from correctly empty ports; `is_solvable_box` checks reachability, not identifiability; Dan's scripts stub `halo` only when torch is missing.
4. **Gates in the image**: `ruff`, `pytest -m cpu tests/cpu/conventions tests/cpu/environments`; document `optical_black_box` in `agent-docs/training-methods/async-grpo/environments/README.md` and `skills/docs/docs-ownership.md`.
5. **One-command eval + HF repos** for the trained model and data (private under `dave7k` until the participant says otherwise).

### B. Lensing Environment (`lens-env`) — dropped
Base 0.6921 ± 0.037 (L2, n=48) and GRPO round 1 0.6698 ± 0.0392 stay recorded; no further work planned.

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
