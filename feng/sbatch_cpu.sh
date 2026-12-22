#!/bin/bash
# Submit a CPU-only Slurm job (does not count toward the GPU-job limit) from inside this session's own allocation:
# the session runs inside a Slurm job, so its SLURM_* variables are dropped first. Usage:
#   feng/sbatch_cpu.sh <name> <cpus> <mem> <time> <command...>
name=$1 cpus=$2 mem=$3 tm=$4; shift 4
REPO=${REPO:-/scratch/pioneer/users/yxs1432/projects/boostrsi}
unset $(env | grep -o '^SLURM_[A-Z_]*') 2>/dev/null
exec sbatch -A vxc204 -p batch --constraint=rds -c "$cpus" --mem="$mem" -t "$tm" --job-name="$name" \
  --output="$REPO/runs/slurm/%x-%j.out" --chdir="$REPO" \
  --wrap "export SSL_CERT_FILE=/etc/pki/tls/certs/ca-bundle.crt PYTHONNOUSERSITE=1 PYTHONUTF8=1 FRONTIER_MALLOC_TOOLCHAIN=/scratch/pioneer/users/yxs1432/frontier-eval-cache/malloc-wasm FRONTIER_EVAL_UNIFIED_OCTAVE_EXECUTABLE=$REPO/feng/bin/octave-cli; $*"
