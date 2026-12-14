# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: modal
- Team lead: @edavidk7
- Branch of the public fork that holds the final code: work

## What changed and why

An RL environment modeled on the EuPhO 2023 optical black box: the model fires a laser into a sealed 3D cube
through tool calls, reads the detectors at six ports, and submits the cube's contents, which the simulator grades.
Two rounds of Halo's Offline GRPO train an attention LoRA on Inkling-2-Mini, one H200 per round on Modal. Each
round's groups are the first move of two episodes per box, rewarded with the episode's grade, and 8 sampled final
answers per episode history, each graded. The code is `scripts/environments/collect_optics_grpo.py`,
`scripts/environments/modal_optics_grpo.py`, `scripts/environments/eval_optics.py` and
`halo/environments/tasks/optics/`. The writeup also reports the team's RSFT-then-GRPO ablations
([optical_boxes_RL_finetune_results.md](optical_boxes_RL_finetune_results.md)), measured on a different protocol.

## Result

Mean total score on the first 60 eval-split boxes (score in [0, 1]): **0.202** for the base model, **0.2404**
for the submitted checkpoint (`dave7k/Inkling-2-Mini-optics-grpo`). One H200, vLLM with the Inkling tool and
reasoning parsers, greedy, reasoning effort medium, one run per side, training seed 42. Box by box the gain is
+0.038 ± 0.017, with 31 boxes up and 22 down.

| Point | Base | Fine-tuned |
|---|---|---|
| After GRPO round 1, greedy | 0.202 | 0.2298 |
| After GRPO round 2 (submitted), greedy | 0.202 | 0.2404 |
| Center element score | 0.229 | 0.303 |
| Port parameter score | 0.058 | 0.093 |

## How to reproduce

```bash
bash scripts/environments/eval_optics.sh dave7k/Inkling-2-Mini-optics-grpo optics_eval 0 1 2
```

It serves the model in the public vLLM Inkling 2 image and scores the 60 eval boxes once per seed at temperature
0.6; with `thinkingmachines/Inkling-2-Mini` it scores the base model. One H100 or H200, about 40 minutes per seed
on an H200. Training is `finetune.command` in `submission.yaml`, on Modal.

## What it builds on

Nothing beyond Halo. The task is modeled on the EuPhO 2023 experimental problem.

## Limits

One greedy eval run per side, so the gain is about two standard errors. The model never submits on its own: every
answer comes from the forced final turn. The writeup's headline is a teammate's RSFT-then-GRPO model on a
different eval protocol, not this checkpoint. Simulator tasks only; transfer to real optics is not measured.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @edavidk7, 2026-12-09
