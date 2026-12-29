#!/bin/bash
# User 2026-12-29: NewtonBench agent/planner switched to Qwen3.5-27B served with SGLang (no gpt-oss, no vLLM).
# CPU job: SGLang env on scratch + Qwen3.5-27B weights to scratch. Public download, no token used.
set -uo pipefail; date
UV=/home/yxs1432/.local/bin/uv; S=/scratch/pioneer/users/yxs1432
export UV_CACHE_DIR=$S/uv-cache HF_HOME=$S/hf-home HF_HUB_CACHE=$S/models/hub HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_TOKEN=
E=$S/envs/sglang
rm -rf $E; $UV venv -p 3.12 $E
$UV pip install -p $E/bin/python "sglang[all]" huggingface_hub 2>&1 | tail -5
$E/bin/python -c "import sglang, torch, transformers; print('sglang', sglang.__version__, 'torch', torch.__version__, torch.version.cuda, 'transformers', transformers.__version__)"
echo "max GLIBC needed by compiled libraries:"
find $E/lib/python3.12/site-packages -name "*.so*" -size +1M 2>/dev/null | while read f; do v=$(objdump -T "$f" 2>/dev/null | grep -o 'GLIBC_2\.[0-9]*' | sort -V | tail -1); case "$v" in GLIBC_2.29|GLIBC_2.3[0-9]) echo "  $v $f";; esac; done | sort | uniq | head -30
$E/bin/hf download Qwen/Qwen3.5-27B --exclude "*.md" 2>&1 | tail -2 || $E/bin/huggingface-cli download Qwen/Qwen3.5-27B 2>&1 | tail -2
du -sh $S/models/hub/models--Qwen--Qwen3.5-27B; date
