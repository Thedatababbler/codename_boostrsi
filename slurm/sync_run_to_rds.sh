#!/bin/bash
# Copy a run directory from scratch to RDS after each stage (scratch is purged by file age).
S=/scratch/pioneer/users/yxs1432/projects/boostrsi-tausa-v2; R=/mnt/rds/VipinRDS/VipinRDS/users/yxs1432/projects/boostrsi/runs
rsync -a $S/runs/tau_sa_luna_a100_v2/ $R/tau_sa_luna_a100_v2_copy/ && rsync -a $S/runs/slurm/ $R/tau_sa_luna_a100_v2_copy/slurm_logs/ && echo "synced $(date)"
du -sh $R/tau_sa_luna_a100_v2_copy
