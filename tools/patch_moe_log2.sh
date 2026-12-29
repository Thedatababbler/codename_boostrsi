#!/bin/bash
# vLLM's _moe_C.abi3.so needs only log2@GLIBC_2.29 (EL8 has glibc 2.28). Clear that symbol's version so it binds to
# libm's log2 (same function); original kept as .orig. Then try to load it on this EL8 node.
set -euo pipefail
E=/scratch/pioneer/users/yxs1432/envs/vllm-0.11.0
UV=/home/yxs1432/.local/bin/uv; export UV_CACHE_DIR=/scratch/pioneer/users/yxs1432/uv-cache
$UV pip install -p $E/bin/python patchelf >/dev/null 2>&1
P=$E/bin/patchelf; $P --version
L=$E/lib/python3.12/site-packages/vllm/_moe_C.abi3.so
[ -f $L.orig ] || cp $L $L.orig
cp $L.orig $L
$P --clear-symbol-version log2 $L
$E/bin/python /mnt/rds/VipinRDS/VipinRDS/users/yxs1432/projects/boostrsi-wt-newton/runs/slurm/patch_moe_weak.py $L
readelf -VW $L | grep -A1 "GLIBC_2.29" | head -3
echo "after patch:"; objdump -T $L | grep -E "GLIBC_2\.(29|3)" || echo "no GLIBC_2.29+ symbols left"
objdump -p $L | grep -A30 "Version References" | grep -E "GLIBC" | head
$E/bin/python - <<'PY'
import os, torch, vllm
d = os.path.dirname(vllm.__file__)
for lib in ("_C.abi3.so", "_moe_C.abi3.so"):
    try:
        torch.ops.load_library(os.path.join(d, lib)); print("loaded", lib)
    except Exception as e:
        print("FAILED", lib, str(e)[:500])
print("topk_softmax" , hasattr(torch.ops._moe_C, "topk_softmax"))
PY
