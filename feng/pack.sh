#!/bin/bash
# One packed CPU job (user, 2026-12-03: at most 6 jobs in total; several runs per job, in parallel inside it).
# Runs all four methods for the given tasks, seed 0 for every task first (in parallel, one process per task: the
# benchmark's evaluator reads its timeout from a process-wide variable), then seed 1.
#   feng/pack.sh <endpoints file> <eval workers per task> <task> [<task> ...]
S=/scratch/pioneer/users/yxs1432/projects/boostrsi
cd "$S"
EP=$1 W=$2; shift 2
PY=third_party/Frontier-Engineering/.venvs/frontier-eval-driver/bin/python
# Packed evaluators oversubscribed the cores (multi-threaded numeric libraries): evaluations ran 1.5-5x slower than
# alone and reizman_suzuki_pareto's start timed out at 600 s. Each evaluator process is capped at 2 threads.
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2
for seed in 0 1; do
  echo "=== seed $seed start $(date)"
  for t in "$@"; do
    $PY -m feng.main --tasks "$t" --methods B_chain,B_indep,H_share,B_oe --seeds $seed --budget 100 \
      --eval-workers "$W" --endpoints "$EP" --out runs/feng/train > "runs/feng/logs/main_$(echo $t | tr / _)_s$seed.log" 2>&1 &
  done
  wait
  echo "=== seed $seed done $(date)"
done
