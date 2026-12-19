#!/bin/bash
# Re-create the scratch copies needed on aisct (A100) nodes, which read RDS too slowly.
# Copies are made WITHOUT preserving modification times (rsync -rlp, no -t): /scratch is purged by file age and
# the 2026-12-17 copies (made with -a, November mtimes) were deleted on 2026-12-18.
set -euo pipefail
R=/mnt/rds/VipinRDS/VipinRDS/users/yxs1432; S=/scratch/pioneer/users/yxs1432; t0=$(date +%s)
C="rsync -rlp"
$C $R/envs/boostrsi-vllm-0.19.0/ $S/envs/boostrsi-vllm-0.19.0/
$C $R/envs/tau2/ $S/envs/tau2/
$C $R/projects/boostrsi/third_party/tau2-bench/ $S/third_party/tau2-bench/
$C $R/models/hub/models--Qwen--Qwen3-14B/ $S/models/hub/models--Qwen--Qwen3-14B/
for env in boostrsi-vllm-0.19.0 tau2; do
  grep -rlI --null "$R/envs/$env" $S/envs/$env/bin 2>/dev/null | xargs -0 -r sed -i "s#$R/envs/$env#$S/envs/$env#g"
done
sed -i "s#$R/projects/boostrsi/third_party/tau2-bench#$S/third_party/tau2-bench#g" $S/envs/tau2/lib/python3*/site-packages/_editable_impl_tau2.pth
cat $S/envs/tau2/lib/python3*/site-packages/_editable_impl_tau2.pth; echo
# code: a fresh clone of the RDS repo (fresh mtimes, complete git objects); cache: the earlier A100 cache, fresh mtimes
D=$S/projects/boostrsi-tausa-v2
[ -d $D/.git ] || git clone -q -b tau-sa $R/projects/boostrsi $D
git -C $D log --oneline -1
mkdir -p $D/cache/tau $D/runs/slurm
$C $S/projects/boostrsi-tau-sa/cache/tau/ $D/cache/tau/
ls -la $S/envs/boostrsi-vllm-0.19.0/bin/python $S/envs/tau2/bin/python
du -sh $S/envs/boostrsi-vllm-0.19.0 $S/envs/tau2 $S/third_party/tau2-bench $S/models/hub/models--Qwen--Qwen3-14B $D/cache
echo "setup done in $(( $(date +%s) - t0 ))s"
