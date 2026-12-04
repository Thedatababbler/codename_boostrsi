#!/bin/bash
# Build the benchmark's own uv environments (scripts/env/specs/*.json, unchanged) under the scratch copy.
# frontier-v1-summit: GPy 1.10.0 does not build against NumPy 2 headers, so its build (only) is constrained to numpy<2.
set -u
S=/scratch/pioneer/users/yxs1432/projects/boostrsi
FE=$S/third_party/Frontier-Engineering
PY=$HOME/.local/share/uv/python/cpython-3.12.9-linux-x86_64-gnu/bin/python3
export PATH=$HOME/.local/bin:$PATH PYTHONNOUSERSITE=1 UV_CACHE_DIR=/scratch/pioneer/users/yxs1432/uv-cache
cd "$FE"
for s in frontier-eval-driver frontier-v1-main frontier-v1-sustaindc frontier-v1-kernel frontier-v1-summit; do
  echo "=== $s $(date)"
  if [ "$s" = frontier-v1-summit ]; then export UV_BUILD_CONSTRAINT=$S/runs/feng/logs/summit_build_constraints.txt; fi
  "$PY" scripts/env/ensure_uv_env.py scripts/env/specs/$s.json --root "$FE" --envs-dir "$FE/.venvs" > "$S/runs/feng/logs/env_$s.log" 2>&1
  echo "rc=$? $s $(date)"
done
