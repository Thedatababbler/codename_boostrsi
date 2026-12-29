#!/bin/bash
# vLLM 0.11.0 for the aisc A100 nodes (user 2026-12-29): its wheel is manylinux1 (no glibc 2.31 requirement, unlike
# 0.12+), and it supports gpt-oss. Plain install, no compile. Env on scratch (fresh mtimes). Full log kept.
set -euo pipefail; date
UV=/home/yxs1432/.local/bin/uv
E=/scratch/pioneer/users/yxs1432/envs/vllm-0.11.0
export UV_CACHE_DIR=/scratch/pioneer/users/yxs1432/uv-cache
rm -rf $E
$UV venv -p 3.12 $E
$UV pip install -p $E/bin/python "vllm==0.11.0"
$E/bin/python -c "import vllm, torch; print('vllm', vllm.__version__, 'torch', torch.__version__, 'cuda', torch.version.cuda)"
for f in $E/lib/python3.12/site-packages/vllm/*.so; do echo "$f: $(objdump -T $f 2>/dev/null | grep -o 'GLIBC_[0-9.]*' | sort -V | tail -1)"; done
date
