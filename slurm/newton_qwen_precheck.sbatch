#!/bin/bash
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
# NewtonBench pre-check with Qwen3.5-27B on SGLang (user 2026-12-29). Server, unit tests, one tool-call smoke test and
# the pre-check run inside this one GPU job (the CPU queue was full). Two copies may be queued (A100 and H200): the first
# to start takes the lock runs/newton/qwen_lock and cancels the other; a copy that finds the lock taken exits.
set -uo pipefail
N=/mnt/rds/VipinRDS/VipinRDS/users/yxs1432/projects/boostrsi-wt-newton; cd $N
mkdir runs/newton/qwen_lock 2>/dev/null || { echo "lock taken: another copy runs the pre-check"; exit 0; }
echo $SLURM_JOB_ID > runs/newton/qwen_lock/job
for j in $(cat runs/newton/qwen_jobs.txt); do [ "$j" != "$SLURM_JOB_ID" ] && scancel $j 2>/dev/null && echo "cancelled $j"; done
S=/scratch/pioneer/users/yxs1432; E=$S/envs/sglang; PY=/mnt/rds/VipinRDS/VipinRDS/users/yxs1432/envs/newtonbench/bin/python
export HF_HUB_CACHE=$S/models/hub HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_TOKEN=
# Toolchain for JIT kernels (flashinfer, triton): CUDA 12.8 and GCC 12.3 (EL8 system gcc 8.5 is too old).
C=/usr/local/easybuild_allnodes/software/CUDA/12.8.0; G=/usr/local/easybuild_allnodes/software/GCCcore/12.3.0
export CUDA_HOME=$C PATH=$E/bin:$C/bin:$G/bin:$PATH LD_LIBRARY_PATH=$G/lib64:${LD_LIBRARY_PATH:-}
# Per-job caches on scratch: the home-directory caches (~/.triton, ~/.cache) hold modules built on the EL9 H200 nodes,
# which cannot load on these EL8 nodes ("Triton cache error: compiled module cuda_utils.so could not be loaded").
CACHE=$S/cache/job-$SLURM_JOB_ID; mkdir -p $CACHE
export XDG_CACHE_HOME=$CACHE TRITON_CACHE_DIR=$CACHE/triton TORCHINDUCTOR_CACHE_DIR=$CACHE/inductor \
       FLASHINFER_WORKSPACE_BASE=$CACHE/flashinfer
MODEL=$(ls -d $HF_HUB_CACHE/models--Qwen--Qwen3.5-27B/snapshots/*/ | head -1)
IFS=, read -ra G <<< "$CUDA_VISIBLE_DEVICES"; NG=${#G[@]}
OUT=$N/runs/slurm/job-$SLURM_JOB_ID; mkdir -p $OUT; PORT=$((21000 + (SLURM_JOB_ID % 2000) * 4))
# SGLang refuses to start with torch 2.9.1 + cuDNN < 9.15 (known Conv3d bug, pytorch#168167); upgrade cuDNN in our env.
$E/bin/python -c "import torch,sys; sys.exit(0 if torch.backends.cudnn.version() >= 91500 else 1)" 2>/dev/null || \
  UV_CACHE_DIR=$S/uv-cache /home/yxs1432/.local/bin/uv pip install -p $E/bin/python "nvidia-cudnn-cu12>=9.15,<10" 2>&1 | tail -3
echo "cuDNN $($E/bin/python -c 'import torch; print(torch.backends.cudnn.version())')"
nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=index,name,memory.total,driver_version --format=csv,noheader | tee $OUT/gpus.txt
echo "== unit tests"; $PY -m pytest -q -p no:cacheprovider tests/newton 2>&1 | tail -3
BASE=(--model-path "$MODEL" --served-model-name qwen3.5-27b --host 127.0.0.1 --port $PORT --tp-size $NG
      --context-length 131072 --mem-fraction-static 0.85 --reasoning-parser qwen3 --tool-call-parser qwen3_coder
      --random-seed 0)
# Start-up configurations tried in order; the first that serves is used and recorded.
CONFIGS=("" "--attention-backend triton" "--attention-backend triton --disable-cuda-graph")
OK=
for k in 0 1 2; do
  X=${CONFIGS[$k]}
  echo "sglang $($E/bin/python -c 'import sglang; print(sglang.__version__)') ${BASE[*]} $X" | tee $OUT/server_config.txt
  $E/bin/python -m sglang.launch_server "${BASE[@]}" $X > $OUT/sglang-$k.log 2>&1 &
  PID=$!; trap 'kill $PID 2>/dev/null; wait 2>/dev/null' EXIT
  for i in $(seq 1 120); do
    curl -sf http://127.0.0.1:$PORT/v1/models >/dev/null && { OK=1; break; }
    kill -0 $PID 2>/dev/null || break; sleep 15; done
  [ -n "$OK" ] && break
  echo "configuration $k failed:"; grep -iE "Error|error" $OUT/sglang-$k.log | tail -8 | cut -c1-300
  kill $PID 2>/dev/null; wait $PID 2>/dev/null; sleep 10
done
[ -n "$OK" ] || { echo "no server configuration started"; exit 3; }
U=http://127.0.0.1:$PORT/v1; echo "$(date) server ready $U"; echo $U > runs/newton/qwen_endpoint.txt
echo "== smoke test (tool call, then a text answer)"
$PY - $U > runs/newton/qwen_smoke.json <<'PY'
import json, sys, time
sys.path.insert(0, ".")
from newton.llm_config import make_llm
llm = make_llm([sys.argv[1]])
tool = {"type": "function", "function": {"name": "run_experiment", "description": "Run experiments.",
        "parameters": {"type": "object", "properties": {"experiments": {"type": "array", "items": {"type": "object"}}},
                       "required": ["experiments"]}}}
r1 = llm.chat([{"role": "user", "content": "Call run_experiment once with the single experiment {\"x\": 2}."}],
              tools=[tool], seed=1, max_tokens=4096)
r2 = llm.chat([{"role": "user", "content": "Reply with <final_law>def f(x): return 2*x</final_law> and nothing else."}],
              seed=2, max_tokens=4096)
print(json.dumps({"tool_call": [c["function"] for c in r1["tool_calls"]], "finish1": r1["finish_reason"],
                  "content2": r2["content"][:200], "reasoning2_chars": len(r2["reasoning"]), "usage1": r1["usage"]}))
PY
cat runs/newton/qwen_smoke.json
grep -q '"run_experiment"' runs/newton/qwen_smoke.json && grep -q 'final_law' runs/newton/qwen_smoke.json \
  || { echo "SMOKE TEST FAILED"; exit 4; }
echo "== pre-check"
# PRECHECK_ARGS may hold several argument sets separated by ";" (conditions run one after another).
rc=0
IFS=';' read -ra SETS <<< "${PRECHECK_ARGS:---out runs/newton/precheck}"
for A in "${SETS[@]}"; do
  echo "== pre-check: $A"
  $PY -m newton.precheck --endpoints $U --parallel 16 $A; r=$?; [ $r -ne 0 ] && rc=$r
  echo "$(date) pre-check ($A) exit $r"
done
echo "$(date) pre-check exit $rc"
rsync -a $N/runs/newton/ /mnt/rds/VipinRDS/VipinRDS/users/yxs1432/projects/boostrsi/runs/newton_copy/
exit $rc
