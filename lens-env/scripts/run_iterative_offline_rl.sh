#!/usr/bin/env bash
# End-to-end Iterative Offline RL (Path 1) for Inkling-2-Mini on lensenv using Halo 1.3.1.
#
# Prerequisites:
#   1. Start the JAX lensenv HTTP server in its own venv/container (or set USE_MODAL=1):
#        python -m lensenv.runner.http --host 0.0.0.0 --port 8765 --warm
#   2. Run this script inside the Halo 1.3.1 Docker container from the repository root:
#        RUNNER_URL=http://127.0.0.1:8765 WORK_DIR="$HALO_SCRATCH/lensenv-run1" \
#          bash lens-env/scripts/run_iterative_offline_rl.sh
#
# All outputs go under WORK_DIR (outside the git tree).

set -euo pipefail

BASE_MODEL="${BASE_MODEL:-thinkingmachines/Inkling-2-Mini}"
RUNNER_URL="${RUNNER_URL:-http://127.0.0.1:8765}"
USE_MODAL="${USE_MODAL:-0}"
LEVEL="${LEVEL:-2}"
VISUAL="${VISUAL:-0}"                 # 1 = include PNG observations, 0 = text-only diagnostics
N_DEMO_EPISODES="${N_DEMO_EPISODES:-64}"
DEMO_POLICY="${DEMO_POLICY:-staged}"
N_ROLLOUT_SEEDS="${N_ROLLOUT_SEEDS:-32}"
GROUP_SIZE="${GROUP_SIZE:-4}"
FORK_TURNS="${FORK_TURNS:-1}"
N_EVAL_EPISODES="${N_EVAL_EPISODES:-24}"
ROUNDS="${ROUNDS:-2}"
WORK_DIR="${WORK_DIR:-${HALO_SCRATCH:-/tmp}/lensenv-iterative-rl}"

export PYTHONPATH="${PWD}/lens-env:${PYTHONPATH:-}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

RUNNER_FLAGS=()
if [[ "${USE_MODAL}" == "1" ]]; then
  RUNNER_FLAGS+=(--modal)
else
  RUNNER_FLAGS+=(--runner-url "${RUNNER_URL}")
fi

VISUAL_FLAG=()
SFT_PACKING="true"
if [[ "${VISUAL}" == "1" ]]; then
  VISUAL_FLAG+=(--visual)
  SFT_PACKING="false"
fi

mkdir -p "${WORK_DIR}"

write_config_with_dataset() {
  local template="$1"
  local dataset_path="$2"
  local out_yaml="$3"
  python - "$template" "$dataset_path" "$out_yaml" <<'PY'
import sys
from pathlib import Path
import yaml

src, ds_path, dst = sys.argv[1], sys.argv[2], sys.argv[3]
cfg = yaml.safe_load(Path(src).read_text(encoding="utf-8"))
cfg["dataset"] = ds_path
Path(dst).write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
PY
}

echo "=== [0/3] Evaluating base model (${BASE_MODEL}) on held-out eval split ==="
python -m lensenv.rollout_collect eval \
  "${RUNNER_FLAGS[@]}" "${VISUAL_FLAG[@]}" \
  --client transformers --model "${BASE_MODEL}" \
  --temperature 0.0 --level "${LEVEL}" --n-episodes "${N_EVAL_EPISODES}" \
  --out-dir "${WORK_DIR}/eval_base"

echo "=== [1/3] Collecting cold-start baseline demonstrations (train split) ==="
python -m lensenv.rollout_collect baseline-sft \
  "${RUNNER_FLAGS[@]}" "${VISUAL_FLAG[@]}" \
  --level "${LEVEL}" --n-episodes "${N_DEMO_EPISODES}" --policy "${DEMO_POLICY}" \
  --out "${WORK_DIR}/sft_warmstart.jsonl" \
  --image-dir "${WORK_DIR}/sft_images"

echo "=== [2/3] Cold-start LoRA SFT in Halo ==="
write_config_with_dataset \
  lens-env/halo_configs/inkling2-mini-sft-lora.yaml \
  "${WORK_DIR}/sft_warmstart.jsonl" \
  "${WORK_DIR}/sft_warmstart.yaml"

python scripts/training/sft.py "${WORK_DIR}/sft_warmstart.yaml" \
  --model_name_or_path="${BASE_MODEL}" \
  --packing="${SFT_PACKING}" \
  --output_dir="${WORK_DIR}/ckpt_sft_lora" \
  --report_to=none

python scripts/after_training/merge_peft_adapters.py \
  --adapter_dir "${WORK_DIR}/ckpt_sft_lora" \
  --output_dir "${WORK_DIR}/ckpt_sft_merged"

python -m lensenv.rollout_collect eval \
  "${RUNNER_FLAGS[@]}" "${VISUAL_FLAG[@]}" \
  --client transformers --model "${WORK_DIR}/ckpt_sft_merged" \
  --temperature 0.0 --level "${LEVEL}" --n-episodes "${N_EVAL_EPISODES}" \
  --out-dir "${WORK_DIR}/eval_sft"

CURRENT_MODEL="${WORK_DIR}/ckpt_sft_merged"

echo "=== [3/3] Iterative Offline GRPO (${ROUNDS} rounds) ==="
for ((r = 1; r <= ROUNDS; r++)); do
  ROUND_DIR="${WORK_DIR}/round${r}"
  START_SEED=$(( (r - 1) * N_ROLLOUT_SEEDS + N_DEMO_EPISODES ))

  echo "--- Round ${r}: collecting grouped rollouts (seeds ${START_SEED}..$((START_SEED + N_ROLLOUT_SEEDS - 1))) ---"
  python -m lensenv.rollout_collect rollouts \
    "${RUNNER_FLAGS[@]}" "${VISUAL_FLAG[@]}" \
    --client transformers --model "${CURRENT_MODEL}" \
    --level "${LEVEL}" --start-seed "${START_SEED}" --n-seeds "${N_ROLLOUT_SEEDS}" \
    --group-size "${GROUP_SIZE}" --fork-turns "${FORK_TURNS}" \
    --out-dir "${ROUND_DIR}/data"

  echo "--- Round ${r}: training Offline GRPO LoRA in Halo ---"
  write_config_with_dataset \
    lens-env/halo_configs/inkling2-mini-offline-grpo-lora.yaml \
    "${ROUND_DIR}/data/offline_grpo.jsonl" \
    "${ROUND_DIR}/offline_grpo.yaml"

  python scripts/training/grpo/offline.py "${ROUND_DIR}/offline_grpo.yaml" \
    --model_name_or_path="${CURRENT_MODEL}" \
    --output_dir="${ROUND_DIR}/ckpt_grpo_lora" \
    --report_to=none

  python scripts/after_training/merge_peft_adapters.py \
    --adapter_dir "${ROUND_DIR}/ckpt_grpo_lora" \
    --output_dir "${ROUND_DIR}/ckpt_grpo_merged"

  CURRENT_MODEL="${ROUND_DIR}/ckpt_grpo_merged"

  echo "--- Round ${r}: evaluating ${CURRENT_MODEL} on held-out eval split ---"
  python -m lensenv.rollout_collect eval \
    "${RUNNER_FLAGS[@]}" "${VISUAL_FLAG[@]}" \
    --client transformers --model "${CURRENT_MODEL}" \
    --temperature 0.0 --level "${LEVEL}" --n-episodes "${N_EVAL_EPISODES}" \
    --out-dir "${ROUND_DIR}/eval"
done

echo "Done. Final merged checkpoint: ${CURRENT_MODEL}"
