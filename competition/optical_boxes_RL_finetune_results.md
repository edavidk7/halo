# Optical black-box RL fine-tune of Inkling-2-Mini

Can reinforcement learning on a simulated optics experiment make `thinkingmachines/Inkling-2-Mini` better at
experimental design? The task is a sealed 3D cube modeled on the EuPhO 2023 optical black box: one element at the
center, up to six at the faces (mirrors, wave plates, polarizers, gratings and others). The model fires a laser
into a port with a chosen wavelength, offset, angle and polarization, reads intensities, peak positions and
polarization at every port, and has 12, 16 or 20 shots (easy, medium, hard) before it submits a JSON description
of the contents. The grader scores the center element, the type of each face element and its parameters; the
total is in [0, 1]. Every run uses a 4,096-token thinking budget per turn.

## Headline result

A rejection-sampled SFT warm-start followed by one round of offline GRPO (Ablation 2) raises the mean score on 60
held-out boxes from **0.231 to 0.296**, averaged over three eval repeats per side. Box by box the gain is
**+0.065 ± 0.011**, with 46 boxes up and 14 down. It improves every difficulty. Neither step does this alone: in
the single-run comparison below, SFT only gives +0.010 and GRPO from the base model +0.021, both inside their
error. Rewarding GRPO with the score alone instead of a submission bonus (Ablation 3) gives +0.060 ± 0.022 in that
comparison; the two rewards differ by 0.020 ± 0.025, so this test cannot tell them apart.

| Three eval repeats | Repeat 1 | Repeat 2 | Repeat 3 | Mean |
|---|---|---|---|---|
| Base | 0.232 | 0.237 | 0.223 | 0.231 |
| Ablation 2 | 0.312 | 0.286 | 0.291 | 0.296 |

The comparison of all six models uses one eval run each; the base model and Ablation 2 rows are their first
repeats.

![Scores on the 60-box held-out set](../artifacts/optics_rl/figures/heldout60_scores.png)

| Model | n | Total ± SE | Δ vs base (paired) ± SE | W/L | Center | Type | Params | Self-submit | Budget used |
|---|---|---|---|---|---|---|---|---|---|
| Base | 60 | 0.232 ± 0.018 | — | — | 0.336 | 0.358 | 0.057 | 2% | 49% |
| GRPO v1 | 60 | 0.230 ± 0.019 | −0.002 ± 0.015 | 25/24 | 0.307 | 0.378 | 0.052 | 2% | 48% |
| Ablation 1 | 60 | 0.253 ± 0.022 | +0.021 ± 0.022 | 28/27 | 0.373 | 0.381 | 0.066 | 37% | 77% |
| RSFT only | 60 | 0.242 ± 0.020 | +0.010 ± 0.019 | 28/28 | 0.317 | 0.375 | 0.078 | 13% | 70% |
| **Ablation 2** (RSFT → GRPO, shaped reward) | 60 | **0.312 ± 0.023** | **+0.079 ± 0.024** | 32/24 | 0.482 | 0.394 | 0.133 | 80% | 95% |
| Ablation 3 (RSFT → GRPO, score reward) | 60 | 0.292 ± 0.024 | +0.060 ± 0.022 | 37/21 | 0.424 | 0.403 | 0.112 | 62% | 93% |

Paired deltas compare each model with the base model box by box; W/L counts the boxes where it scores higher and
lower. "Budget used" is shots used over shots allowed. The gain comes from the center element (0.34 to 0.48) and
the face elements' parameters (0.057 to 0.133); identifying the type of each face element barely moves.

![Total score by difficulty on the 60-box held-out set](../artifacts/optics_rl/figures/heldout60_by_difficulty.png)

## How the base model fails, and what training changes

The base model ends 56 of 60 episodes the same way: one turn spends its whole 4,096-token thinking budget and emits
no tool call, so the harness forces a final answer. It uses half of its shots and submits on its own once.

| Model | Self-submitted | Ran out of shots | Stalled, then forced |
|---|---|---|---|
| Base | 1 | 3 | 56 |
| GRPO v1 | 1 | 3 | 56 |
| Ablation 1 | 22 | 9 | 29 |
| RSFT only | 8 | 7 | 45 |
| Ablation 2 | 48 | 7 | 5 |
| Ablation 3 | 37 | 10 | 13 |

Ablation 1 and RSFT only each remove part of the stalling, and their answers stay as accurate as the base model's.
Ablation 2 removes nearly all of it, and the shots it gains turn into better answers: the two models that start GRPO
from the warm-start are the only ones whose port-parameter score clearly rises. One reading, not tested further
here: the warm-start makes the policy's rollouts finish more often (its forked continuations score 0.19 to 0.20
against Ablation 1's 0.15), so GRPO's groups mostly differ in answer quality, where Ablation 1's mostly differ in
whether the episode stalled.

## Method

**Data.** `prepare_datasets.py` generates boxes from disjoint seed ranges and asserts that no seed and no box
specification is shared across splits: 45 + 96 train boxes, the 9 boxes of an earlier 2,048-budget benchmark
(`matched9`), an 18-box held-out set and the 60-box held-out set (20 per difficulty) used for the headline.

**Rollouts.** vLLM serves the policy on one H200. For each train box, `rollout_collector.py` plays one anchor
episode, picks up to four decision points from it (the first turn and later turns after a tool reply), and from
each plays four full continuations. A continuation's reward comes from grading its final answer; the first turns
of the four continuations from one decision point form one GRPO group. Groups whose rewards all match are dropped.

**RSFT data.** From 276 base-model episodes on 63 train boxes (`build_rsft_dataset.py`), keep self-submitted
episodes scoring at least 0.30, at most two per box: 27 episodes on 21 boxes. Each assistant turn whose thinking
stayed under the budget becomes one row, with the earlier turns' reasoning stripped as at inference: 66 rows.

**Training.** Halo's Offline GRPO (`scripts/training/grpo/offline.py`, DAPO loss) and SFT trainer train a LoRA on
the text tower's attention, which is merged and exported back into the release's NVFP4/MXFP8 layout for vLLM. Every
job runs on Modal on one H200 (`modal_optics_rl.py`).

| Run | Start | Data | Reward | Settings |
|---|---|---|---|---|
| GRPO v1 | base | 2 rounds × 24 boxes | 0.75·score + 0.25 if self-submitted, 0.5·score if forced | lr 2e-5, KL 0.05, r 16, 2 epochs, T 0.7 |
| Ablation 1 | base | 2 rounds × 18 boxes | shaped: 0.8·score + 0.4 self-submitted, 0.25·score forced; −0.25 for a stalled first turn | lr 5e-5, KL 0.01, r 32, 3 epochs, T 0.8 |
| RSFT only | base | 66 rows | — (SFT on the last turn of each row) | lr 1e-4, r 32, 2 epochs |
| Ablation 2 | RSFT | 1 round × 18 boxes | shaped, as Ablation 1 | as Ablation 1 |
| Ablation 3 | RSFT | 1 round × the same 18 boxes | score: the graded score, forced or not; −0.25 for a stalled first turn | as Ablation 1 |

Each GRPO round takes 1 to 1.4 hours of rollouts and 35 to 40 minutes of training; the RSFT step takes 4 minutes of
training plus the merge and export.

## Problems found along the way

- Stalled turns were trained as valid. When the thinking budget binds, vLLM's Inkling parser ends the message
  with no tool call. The first collector kept those turns as ordinary completions, so GRPO v1 learned from them.
  From Ablation 1 on, a stalled first turn scores −0.25.
- The first GRPO run barely moved the policy. At KL 0.05 and lr 2e-5 the mean KL stayed near 0.005.
- The small evals misled twice. On 18 boxes Ablation 1 showed +0.089 over the base model; on 60 it is
  +0.021 ± 0.022, because the base model happened to score low on those 18 (0.205 there, 0.232 on 60). GRPO v1's
  +0.112 on `matched9` is −0.002 on 60. Every claim in this report uses the 60-box set; the small-set numbers are
  under "Small eval sets" below.
- The shaped reward favors submitting over being right. A self-submission earns 0.4 on its own while a
  better answer moves a continuation's reward by about 0.08 within its group. From the base model this raised
  self-submission from 2% to 37% with little change in score. Ablation 3 replaces it with the score alone.
- The RSFT filter kept nothing. It dropped a whole episode when any turn hit the thinking budget, which every
  good episode does; it now drops only those turns. The SFT config also trained every earlier assistant turn of a
  row, whose reasoning had been stripped, which would teach acting without thinking; it now trains only the row's
  last turn (`train_on_last_assistant_only`).

## Reproduce

```bash
python3 scripts/environments/optics_rl/prepare_datasets.py
R=scripts/environments/optics_rl/modal_optics_rl.py
A=artifacts/optics_rl/ablations
python3 scripts/environments/optics_rl/build_rsft_dataset.py \
  --input $A/rft_probe/probe_medium_episodes.jsonl.gz $A/rft_probe/probe_none_episodes.jsonl.gz \
          $A/ablation2_rsft_only/rft_extra12_episodes.jsonl.gz $A/ablation2_rsft_only/rft_base45_episodes.jsonl.gz \
  --output $A/ablation2_rsft_only/sft_train.jsonl
modal run $R --step rsft_train --run-name ablation2_rsft --sft-jsonl-path $A/ablation2_rsft_only/sft_train.jsonl \
  --sft-epochs 2 --sft-lr 1e-4 --lora-r 32 --lora-alpha 64 --out-dir $A/ablation2_rsft_only
modal run $R --step train_and_eval --run-name ablation2_rsft_grpo \
  --dataset-path artifacts/optics_rl/train_boxes_extra.jsonl --box-start 54 --box-end 72 --rounds 1 \
  --init-model-path /mnt/halo/runs/ablation2_rsft/sft/ckpt_sft_merged \
  --init-vllm-path /mnt/halo/runs/ablation2_rsft/sft/ckpt_sft_merged_vllm \
  --group-size 4 --fork-turns 4 --concurrency 24 --temperature 0.8 --learning-rate 5e-5 --kl-beta 0.01 \
  --num-train-epochs 3 --lora-r 32 --lora-alpha 64 --reward-mode shaped --penalize-empty-turns \
  --out-dir $A/ablation2_rsft_grpo
modal run $R --step eval --run-name large_rsft_grpo \
  --eval-model-path /mnt/halo/runs/ablation2_rsft_grpo/round1/ckpt_grpo_merged_vllm \
  --eval-dataset-path artifacts/optics_rl/heldout_eval_large.jsonl --eval-tag large_rsft_grpo \
  --out-dir artifacts/optics_rl/eval_large
```

Ablation 3 is the GRPO command with `--reward-mode score`. The eval of the base model passes
`--eval-model-path thinkingmachines/Inkling-2-Mini`. `plot_results.py` rebuilds every table and figure here from
the eval JSONLs under `artifacts/optics_rl/`.

## Limits

- One seed per run, one GRPO round for Ablations 2 and 3, and 18 boxes of rollouts per round. Ablation 1 trained on
  other train boxes than Ablations 2 and 3, so Ablation 1 against Ablation 2 is not a single-variable comparison.
- The evals sample at temperature 0.2, so a rerun moves each score by a few hundredths.
- Part of the gain is that the trained model uses its shots instead of stalling. Using the experiment budget well
  is part of the task, but the gain should not be read as better optics reasoning per shot.
- The tasks come from the same simulator the model trains on; nothing here measures transfer to real optics
  problems or to other physics.

## Small eval sets

The 18-box held-out set and `matched9`, kept because earlier decisions were made on them.

| Model | Held-out 18 | Δ paired | `matched9` | Δ paired |
|---|---|---|---|---|
| Base | 0.205 ± 0.029 | — | 0.218 ± 0.029 | — |
| GRPO v1 | 0.187 ± 0.028 | −0.019 ± 0.028 | 0.331 ± 0.062 | +0.112 ± 0.061 |
| Ablation 1 | 0.295 ± 0.047 | +0.089 ± 0.051 | 0.244 ± 0.041 | +0.026 ± 0.048 |
| RSFT only | 0.243 ± 0.027 | +0.038 ± 0.021 | 0.253 ± 0.045 | +0.034 ± 0.042 |
| Ablation 2 | 0.321 ± 0.032 | +0.115 ± 0.039 | 0.321 ± 0.077 | +0.103 ± 0.064 |
| Ablation 3 | 0.285 ± 0.029 | +0.079 ± 0.033 | 0.315 ± 0.046 | +0.096 ± 0.038 |
