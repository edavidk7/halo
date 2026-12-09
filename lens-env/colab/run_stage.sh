#!/usr/bin/env bash
# Run one stage of the pipeline on the Colab runtime; every result lands under $OUT (default /content/lensenv_out).
#   smoke | tests | category <level> | baselines <level> <n_episodes> | eval <model> <level> <n> [client] [visual|text]
# The eval's modality defaults to observation.visual in levels.yaml.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=${OUT:-/content/lensenv_out}
export JAX_COMPILATION_CACHE_DIR=${JAX_COMPILATION_CACHE_DIR:-/content/jax_cache}
mkdir -p "$OUT"
stage=${1:?stage}
case "$stage" in
  smoke)     python -m lensenv.runner smoke --payload "{\"out_dir\": \"$OUT/smoke\"}" --out "$OUT/smoke.json" ;;
  tests)     python -m pytest -q tests | tee "$OUT/pytest.txt" ;;
  category)  python -m lensenv.runner category_tests \
               --payload "{\"levels\": [${2:?level}], \"n_pairs\": ${3:-6}, \"out_dir\": \"$OUT/category_tests\"}" \
               --out "$OUT/category_level$2.json" ;;
  baselines) python -m lensenv.runner baselines \
               --payload "{\"level\": ${2:?level}, \"n_episodes\": ${3:-12}, \"out_dir\": \"$OUT/baselines\"}" \
               --out "$OUT/baselines_level$2_summary.json" ;;
  eval)      case "${6:-}" in
               visual) modality=', "visual": true' ;;
               text)   modality=', "visual": false' ;;
               "")     modality='' ;;
               *) echo "modality must be visual or text, got $6" >&2; exit 2 ;;
             esac
             python -m lensenv.runner eval_policy \
               --payload "{\"model\": \"${2:?model}\", \"level\": ${3:?level}, \"n_episodes\": ${4:?n}, \"client\": \"${5:-openai}\", \"out_dir\": \"$OUT/evals\", \"baselines\": \"$OUT/baselines/baselines_level$3.json\"$modality}" \
               --out "$OUT/eval_$3_${6:-default}.json" ;;
  *) echo "unknown stage $stage" >&2; exit 2 ;;
esac
