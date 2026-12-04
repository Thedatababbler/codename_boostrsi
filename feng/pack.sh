#!/bin/bash
# One packed CPU job (user, 2026-12-03: at most 6 jobs in total; several runs per job, in parallel inside it).
# Runs all four methods for the given tasks, seed 0 for every task first (in parallel, one process per task: the
# benchmark's evaluator reads its timeout from a process-wide variable), then seed 1.
#   feng/pack.sh <endpoints file> <eval workers per task> <task> [<task> ...]
S=/scratch/pioneer/users/yxs1432/projects/boostrsi
cd "$S"
EP=$1 W=$2; shift 2
PY=third_party/Frontier-Engineering/.venvs/frontier-eval-driver/bin/python
for seed in 0 1; do
  echo "=== seed $seed start $(date)"
  for t in "$@"; do
    $PY -m feng.main --tasks "$t" --methods B_chain,B_indep,H_share,B_oe --seeds $seed --budget 100 \
      --eval-workers "$W" --endpoints "$EP" --out runs/feng/train > "runs/feng/logs/main_$(echo $t | tr / _)_s$seed.log" 2>&1 &
  done
  wait
  echo "=== seed $seed done $(date)"
done
