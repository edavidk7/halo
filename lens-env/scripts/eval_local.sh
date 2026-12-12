#!/usr/bin/env bash
# Score Inkling-2-Mini (base or trained) on the lens-env held-out eval seeds with one command on one Hopper GPU.
#
#   lens-env/scripts/eval_local.sh                                  # base: thinkingmachines/Inkling-2-Mini
#   lens-env/scripts/eval_local.sh <hub id or local model dir>      # trained model in the release layout
#
# Needs Docker with the NVIDIA runtime and one H100/H200 (80 GB+). Pulls the public vLLM Inkling 2 image, builds a
# JAX venv for the lens physics once (cached), serves the model with vLLM, runs the lens servers on the same GPU
# and plays the eval-split seeds greedily. Writes <out>/eval_report.json (mean, stderr, per-seed rewards).
# Knobs (environment): LEVEL (2), N_EVAL (48), MAX_TOKENS (4096), PARALLEL (16), ENV_SERVERS (8), GPU (0),
# OUT (./lens-env-eval/<model>), CACHE (~/.cache/lensenv-eval), IMAGE.
set -euo pipefail

MODEL="${1:-thinkingmachines/Inkling-2-Mini}"
LEVEL="${LEVEL:-2}"
N_EVAL="${N_EVAL:-48}"
MAX_TOKENS="${MAX_TOKENS:-4096}"
PARALLEL="${PARALLEL:-16}"
ENV_SERVERS="${ENV_SERVERS:-8}"
GPU="${GPU:-0}"
IMAGE="${IMAGE:-public.ecr.aws/whitecircle/halo:vllm-0.34.0rc1.dev1133}"
CACHE="${CACHE:-$HOME/.cache/lensenv-eval}"
LENS_ENV="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${OUT:-$PWD/lens-env-eval/$(basename "$MODEL")-level$LEVEL}"
mkdir -p "$CACHE" "$OUT"

MODEL_MOUNT=()
SERVED="$MODEL"
if [ -d "$MODEL" ]; then
  MODEL_MOUNT=(-v "$(cd "$MODEL" && pwd):/model:ro")
  SERVED=/model
fi

docker run --rm --gpus "device=$GPU" --ipc=host --shm-size=16g \
  -v "$LENS_ENV:/workspace/lens-env:ro" -v "$CACHE:/cache" -v "$OUT:/out" "${MODEL_MOUNT[@]}" \
  -e HF_HOME=/cache/hf -e HF_TOKEN -e PYTHONPATH=/workspace/lens-env -e LENSENV_LLM_API_KEY=local \
  -e VLLM_ENFORCE_STRICT_TOOL_CALLING=0 -e JAX_COMPILATION_CACHE_DIR=/cache/jax_compile \
  -e SERVED="$SERVED" -e LEVEL="$LEVEL" -e N_EVAL="$N_EVAL" -e MAX_TOKENS="$MAX_TOKENS" -e PARALLEL="$PARALLEL" \
  -e ENV_SERVERS="$ENV_SERVERS" \
  --entrypoint bash "$IMAGE" -c '
set -euo pipefail
JAXENV=/cache/jaxenv
if [ ! -x "$JAXENV/bin/python" ]; then
  python3 -m venv "$JAXENV.tmp"
  "$JAXENV.tmp/bin/pip" install -q "jax[cuda12]" herculens==0.4.0 "optax>=0.2.2" tqdm "matplotlib>=3.7" \
    "numpy>=1.24" "jsonschema>=4.0" "pyyaml>=6.0"
  mv "$JAXENV.tmp" "$JAXENV"
fi

vllm serve "$SERVED" --port 8000 --served-model-name policy --max-model-len 65536 --gpu-memory-utilization 0.6 \
  --moe-backend triton --enable-prefix-caching --quantization inkling2 > /out/vllm.log 2>&1 &
URLS=()
for i in $(seq 0 $((ENV_SERVERS - 1))); do
  JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false \
    "$JAXENV/bin/python" -m lensenv.runner.http --host 127.0.0.1 --port $((8765 + i)) > "/out/lens$i.log" 2>&1 &
  URLS+=("http://127.0.0.1:$((8765 + i))")
done
trap "kill \$(jobs -p) 2>/dev/null || true" EXIT

for url in http://127.0.0.1:8000 "${URLS[@]}"; do
  for _ in $(seq 1 360); do
    curl -sf "$url/health" > /dev/null && break
    sleep 5
  done
  curl -sf "$url/health" > /dev/null || { echo "$url never became healthy; see /out/*.log" >&2; exit 1; }
done

python3 -m lensenv.rollout_collect eval --client openai --model policy --base-url http://127.0.0.1:8000/v1 \
  --runner-url "$(IFS=,; echo "${URLS[*]}")" --timeout 1800 --visual --temperature 0 --max-tokens "$MAX_TOKENS" \
  --level "$LEVEL" --n-episodes "$N_EVAL" --parallel "$PARALLEL" --out-dir /out
'
echo "report: $OUT/eval_report.json"
