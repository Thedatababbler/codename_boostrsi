#!/bin/bash
#SBATCH --cpus-per-task=32
#SBATCH --mem=240G
# Frontier-Eng selection-only control arm (user 2026-12-25; run after NewtonBench pre-check 2). One GPU job: the two
# gpt-oss-120b servers (slurm/feng_serve.sbatch, same settings as the replication) run in the background, the driver
# in the foreground (the CPU queue was full). 4 heldout tasks x reps 0,1,2 = 12 runs.
W=/mnt/rds/VipinRDS/VipinRDS/users/yxs1432/projects/boostrsi-wt-tausa; cd $W
export REPO=$W FENG_EXTRA_ARGS="--enable-auto-tool-choice --tool-call-parser openai"
bash slurm/feng_serve.sbatch > runs/slurm/feng-selonly-serve-$SLURM_JOB_ID.out 2>&1 &
SP=$!
E=runs/feng/endpoints/$SLURM_JOB_ID.txt
for i in $(seq 1 180); do [ -s $E ] && break; kill -0 $SP 2>/dev/null || { echo "server script exited"; tail -20 runs/slurm/feng-selonly-serve-$SLURM_JOB_ID.out; exit 3; }; sleep 20; done
[ -s $E ] || { echo "no endpoints after 60 min"; exit 3; }
echo "$(date) endpoints: $(paste -sd, $E)"; sleep 30
P=$W/third_party/Frontier-Engineering/.venvs/frontier-eval-driver/bin/python
FENG_SA_EVAL_SLOTS=16 PYTHONPATH=$W $P -m feng.sa.selonly --reps 0,1,2 --parallel 4 --out runs/feng_sa_sel --endpoints $E
rc=$?; echo "$(date) driver exit $rc"
touch runs/feng/endpoints/$SLURM_JOB_ID.stop; sleep 60
rsync -a $W/runs/feng_sa_sel/ /mnt/rds/VipinRDS/VipinRDS/users/yxs1432/projects/boostrsi/runs/feng_sa_sel_copy/
exit $rc
