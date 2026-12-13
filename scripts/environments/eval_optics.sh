#!/usr/bin/env bash
# Score a model on the 60 optical black-box eval boxes, one sampled pass per seed, in the public vLLM Inkling 2 image.
# Usage: bash scripts/environments/eval_optics.sh [MODEL] [OUTPUT_DIR] [SEED ...]
#   MODEL defaults to thinkingmachines/Inkling-2-Mini; seeds default to 0 1 2. Needs one H100/H200 and Docker.
set -euo pipefail
model="${1:-thinkingmachines/Inkling-2-Mini}"
out="${2:-optics_eval}"
shift $(( $# < 2 ? $# : 2 ))
seeds=("${@:-0 1 2}")
hf_cache="${HF_HOME:-$HOME/.cache/huggingface}"
mkdir -p "$hf_cache"
docker run --rm --gpus all --ipc=host --entrypoint "" \
  -e HF_HOME=/hf -v "$hf_cache:/hf" -v "$PWD:/workspace" -w /workspace \
  public.ecr.aws/whitecircle/halo:vllm-0.34.0rc1.dev1133 \
  python scripts/environments/eval_optics.py --model "$model" --output_dir "$out" --seeds ${seeds[*]}
