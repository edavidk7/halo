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

An RL environment modeled on the EuPhO 2023 optical black box: the model fires a laser into a sealed 3D cube,
reads intensities, peak positions and polarization at six ports, and submits the cube's contents, which the
simulator grades. The base model ends most episodes by spending a whole turn's 4,096-token thinking budget
without acting. A LoRA SFT on 66 turns of the base model's own good episodes, then one round of Halo's Offline
GRPO on 18 train boxes, makes it use its experiments and submit on its own. The code is in
`scripts/environments/optics_rl/` and `halo/environments/tasks/optics/`; the full report, with the ablations
that did not help, is [optical_boxes_RL_finetune_results.md](optical_boxes_RL_finetune_results.md).

## Result

Mean total score on 60 held-out optical black boxes (score in [0, 1]): **0.2306** for the base model,
**0.2961** fine-tuned. One H200, vLLM with the Inkling tool and reasoning parsers, temperature 0.2, 4,096-token
thinking budget, 3 eval repeats per side, training seed 42. Box by box over the three repeats the gain is
+0.065 ± 0.011, with 46 boxes up and 14 down.

| Point | Base | Fine-tuned |
|---|---|---|
| Easy, 20 boxes, 3 repeats | 0.3103 | 0.3909 |
| Medium, 20 boxes, 3 repeats | 0.2462 | 0.2997 |
| Hard, 20 boxes, 3 repeats | 0.1354 | 0.1976 |
| Share of episodes the model submits itself, 3 repeats | 0.0222 | 0.7167 |
| 18-box held-out set, 1 run | 0.2052 | 0.3207 |
| `matched9` set, 1 run | 0.2183 | 0.3210 |

## How to reproduce

```bash
bash scripts/environments/run_inkling2_mini_optics_eval.sh
```

It scores the base model on the 60 held-out boxes; `MODEL_ID=<checkpoint>` scores the fine-tuned model. It
needs one GPU; measured on an H200, one run takes 21 minutes once the model is downloaded. Training
is `finetune.command` in `submission.yaml`, on Modal.

## What it builds on

Nothing beyond Halo. The task is modeled on the EuPhO 2023 experimental problem.

## Limits

One training seed and one GRPO round on 18 train boxes. Part of the gain is that the model uses its experiments
instead of stalling, so it should not be read as better optics reasoning per shot. The tasks come from the same
simulator the model trains on; transfer to real optics or other physics is not measured.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @edavidk7, 2026-12-09
