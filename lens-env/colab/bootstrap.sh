#!/usr/bin/env bash
# Install the runner dependencies on a fresh Colab GPU runtime, from the lens-env folder's parent or anywhere.
set -euo pipefail
cd "$(dirname "$0")/.."
python -m pip install -q "herculens==0.4.0" matplotlib jsonschema pyyaml pytest
python -m pip install -q -e . --no-deps
if ! python -c "import jax, sys; sys.exit(0 if jax.default_backend() == 'gpu' else 1)"; then
  echo "JAX has no GPU backend here; installing jax[cuda12]" >&2
  python -m pip install -q "jax[cuda12]<0.13"
fi
python - <<'PY'
import jax, herculens
print("jax", jax.__version__, "backend", jax.default_backend(), jax.devices())
print("herculens", herculens.__version__, herculens.__file__)
PY
