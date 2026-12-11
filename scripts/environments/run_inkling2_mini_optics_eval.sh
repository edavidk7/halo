#!/usr/bin/env bash
# Turnkey Option A launcher for benchmarking thinkingmachines/Inkling-2-Mini on the 3D Optical Black-Box
# Run on a GPU host with >=80 GB VRAM (e.g. 1x H200 / B300 / RTX 6000 Pro) and Docker + NVIDIA runtime.
#
# Usage:
#   bash scripts/environments/run_inkling2_mini_optics_eval.sh
#   VLLM_CUDA_DEVICES=0,1 VLLM_TP=2 bash scripts/environments/run_inkling2_mini_optics_eval.sh

set -euo pipefail

VLLM_IMAGE="${VLLM_IMAGE:-halo:vllm-0.34.0rc1.dev1133}"
VLLM_PORT="${VLLM_PORT:-8000}"
VLLM_CUDA_DEVICES="${VLLM_CUDA_DEVICES:-0}"
VLLM_TP="${VLLM_TP:-1}"
NUM_BOXES="${NUM_BOXES:-9}"
EPISODE_TIMEOUT_S="${EPISODE_TIMEOUT_S:-180}"
PER_TURN_TIMEOUT_S="${PER_TURN_TIMEOUT_S:-60}"
CONCURRENCY="${CONCURRENCY:-3}"

echo "=== 1. Preflight: GPU, RAM, and scratch volume ==="
nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv,noheader
free -h

# Dynamically resolve a verified large scratch volume (>20 GB free, non-root, non-tmpfs).
if [[ -z "${HALO_SCRATCH:-}" ]]; then
  HALO_SCRATCH="$(findmnt -rbno TARGET,AVAIL,FSTYPE | awk '$1!="/" && $3!~/tmpfs|overlay|squashfs|nfs|fuse|autofs/ && $2+0>20e9{print $2,$1}' | sort -rn | head -1 | awk '{print $2}')"
fi
if [[ -z "${HALO_SCRATCH:-}" ]]; then
  echo "ERROR: Could not auto-detect a large scratch volume (>20 GB). Export HALO_SCRATCH=/path/to/large/volume." >&2
  exit 1
fi
echo "Using HALO_SCRATCH=${HALO_SCRATCH}"
df -h "${HALO_SCRATCH}"

MODEL_DIR="${INKLING2_MINI_DIR:-${HALO_SCRATCH}/models/Inkling-2-Mini}"
DATASET_PATH="${HALO_SCRATCH}/optics_benchmark_30.jsonl"
OUTPUT_PATH="${HALO_SCRATCH}/bench_inkling2_mini.jsonl"

echo "=== 2. Check vLLM Inkling-2 image (${VLLM_IMAGE}) ==="
if ! docker image inspect "${VLLM_IMAGE}" >/dev/null 2>&1; then
  echo "Image ${VLLM_IMAGE} not found locally; building via make build-vllm-inkling2..."
  make build-vllm-inkling2
fi

echo "=== 3. Download thinkingmachines/Inkling-2-Mini (if not already present) ==="
if [[ ! -f "${MODEL_DIR}/config.json" ]]; then
  mkdir -p "${MODEL_DIR}"
  docker run --rm --env-file .env \
    -e HF_HOME="${HALO_SCRATCH}/hf" \
    -v "${HALO_SCRATCH}:${HALO_SCRATCH}" \
    "${VLLM_IMAGE}" \
    bash -lc "hf download thinkingmachines/Inkling-2-Mini --local-dir '${MODEL_DIR}'"
else
  echo "Found existing checkpoint at ${MODEL_DIR}"
fi

echo "=== 4. Start vLLM server on port ${VLLM_PORT} (GPUs: ${VLLM_CUDA_DEVICES}, TP=${VLLM_TP}) ==="
HALO_SCRATCH="${HALO_SCRATCH}" \
  VLLM_IMAGE="${VLLM_IMAGE}" \
  VLLM_MODEL="${MODEL_DIR}" \
  VLLM_TP="${VLLM_TP}" \
  VLLM_PORT="${VLLM_PORT}" \
  VLLM_CUDA_DEVICES="${VLLM_CUDA_DEVICES}" \
  VLLM_TOOL_PARSER=inkling \
  VLLM_REASONING_PARSER=inkling \
  VLLM_EXTRA_ARGS="--quantization inkling2 --max-model-len 16384" \
  docker compose -f docker-compose.vllm.yml up -d vllm-server

echo "Waiting for http://127.0.0.1:${VLLM_PORT}/health ..."
for _ in $(seq 1 120); do
  if curl -sf "http://127.0.0.1:${VLLM_PORT}/health" >/dev/null 2>&1; then
    echo "vLLM server is healthy!"
    break
  fi
  sleep 5
done
curl -sf "http://127.0.0.1:${VLLM_PORT}/health" >/dev/null

echo "=== 5. Generate exact matched 30-box dataset (seed=42) ==="
python3 scripts/environments/generate_optics_dataset.py \
  --num_examples 30 --seed 42 --output "${DATASET_PATH}"

echo "=== 6. Run matched ${NUM_BOXES}-box benchmark against Inkling-2-Mini ==="
python3 scripts/environments/benchmark_optics.py \
  --dataset "${DATASET_PATH}" \
  --limit "${NUM_BOXES}" \
  --provider openai \
  --base_url "http://127.0.0.1:${VLLM_PORT}/v1" \
  --model "${MODEL_DIR}" \
  --episode_timeout_s "${EPISODE_TIMEOUT_S}" \
  --per_turn_timeout_s "${PER_TURN_TIMEOUT_S}" \
  --concurrency "${CONCURRENCY}" \
  --output "${OUTPUT_PATH}"

echo "Done! Results saved to ${OUTPUT_PATH}"
