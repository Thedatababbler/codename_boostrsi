#!/bin/bash
# Part 1: one CPU job per task, 3 evaluations of the starting solution each (feng.measure_start).
S=/scratch/pioneer/users/yxs1432/projects/boostrsi
cd "$S"
for t in "$@"; do
  n=$(echo "$t" | tr '/' '_')
  feng/sbatch_cpu.sh "feng-start-${n:0:40}" 8 32G 05:00:00 \
    third_party/Frontier-Engineering/.venvs/frontier-eval-driver/bin/python -m feng.measure_start \
    --tasks "$t" --repeats 3 --out "runs/feng/start/$n.jsonl"
done
