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
nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=index,name,memory.total,driver_version,compute_mode --format=csv,noheader | tee $OUT/gpus.txt
# Stage the code and the NewtonBench env on scratch: on aisct01 every fresh Python process took minutes to import numpy
# from RDS, so each law evaluation (a new process) timed out (2026-12-31). Results are still written to RDS.
STG=$S/stage/job-$SLURM_JOB_ID; mkdir -p $STG; t0=$(date +%s)
rsync -a --no-times --exclude runs --exclude .git $N/ $STG/repo/
rsync -a --no-times /mnt/rds/VipinRDS/VipinRDS/users/yxs1432/envs/newtonbench/ $STG/newtonbench/
PY=$STG/newtonbench/bin/python; echo "staged on scratch in $(( $(date +%s) - t0 )) s"; cd $STG/repo
echo "== unit tests"; $PY -m pytest -q -p no:cacheprovider tests/newton 2>&1 | tail -3
BASE=(--model-path "$MODEL" --served-model-name qwen3.5-27b --host 127.0.0.1 --port $PORT --tp-size $NG
      --context-length 131072 --mem-fraction-static 0.85 --reasoning-parser qwen3 --tool-call-parser qwen3_coder
      --random-seed 0 --disable-fast-image-processor)
# --disable-fast-image-processor: SGLang otherwise preprocesses the warm-up image on the GPU from its main process;
# on the aisc A100 nodes that extra CUDA context is refused ("device busy or unavailable", 2026-12-31, aisct03).
# Our tasks are text only, so preprocessing on the CPU changes nothing for them.
# Start-up configurations tried in order; each must pass the smoke test (one tool call, one text answer with
# <final_law>). On A100 the default configuration served broken output (2026-12-31: empty tool call, reasoning ran to
# the token limit), so A100 tries triton attention first.
# 2026-12-31: on 2 A100 (tensor parallel 2, Exclusive_Process) every configuration served garbage; on 1 H200 (tensor
# parallel 1) the default configuration was fine. Jobs now use one GPU (the model fits in 80 GB).
CONFIGS=("" "--attention-backend triton" "--attention-backend triton --disable-cuda-graph")
cat > $STG/smoke.py <<'PY'
import json, sys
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
OK=
for k in 0 1 2; do
  X=${CONFIGS[$k]}
  echo "sglang $($E/bin/python -c 'import sglang; print(sglang.__version__)') ${BASE[*]} $X" | tee $OUT/server_config.txt
  $E/bin/python -m sglang.launch_server "${BASE[@]}" $X > $OUT/sglang-$k.log 2>&1 &
  PID=$!; trap 'kill $PID 2>/dev/null; wait 2>/dev/null' EXIT
  UP=
  for i in $(seq 1 120); do
    curl -sf http://127.0.0.1:$PORT/v1/models >/dev/null && { UP=1; break; }
    kill -0 $PID 2>/dev/null || break; sleep 15; done
  if [ -n "$UP" ]; then
    U=http://127.0.0.1:$PORT/v1; echo "$(date) server up (configuration $k), smoke test"
    $PY $STG/smoke.py $U > $N/runs/newton/qwen_smoke-$k.json 2>&1; cat $N/runs/newton/qwen_smoke-$k.json | cut -c1-400
    if grep -q '"run_experiment"' $N/runs/newton/qwen_smoke-$k.json && grep -q 'final_law' $N/runs/newton/qwen_smoke-$k.json; then
      OK=1; echo "configuration $k passed"; break; fi
    echo "configuration $k: SMOKE TEST FAILED"
  else
    echo "configuration $k did not start:"; grep -iE "Error|error" $OUT/sglang-$k.log | tail -8 | cut -c1-300
  fi
  kill $PID 2>/dev/null; wait $PID 2>/dev/null; sleep 20
done
[ -n "$OK" ] || { echo "no server configuration passed the smoke test"; exit 3; }
echo $U > $N/runs/newton/qwen_endpoint.txt
echo "== pre-check"
# PRECHECK_ARGS may hold several argument sets separated by ";" (conditions run one after another).
rc=0
IFS=';' read -ra SETS <<< "${PRECHECK_ARGS:---out $N/runs/newton/precheck}"
for A in "${SETS[@]}"; do
  echo "== pre-check: $A"
  $PY -m newton.precheck --endpoints $U --parallel 16 $A; r=$?; [ $r -ne 0 ] && rc=$r
  echo "$(date) pre-check ($A) exit $r"
done
echo "$(date) pre-check exit $rc"
rsync -a $N/runs/newton/ /mnt/rds/VipinRDS/VipinRDS/users/yxs1432/projects/boostrsi/runs/newton_copy/
exit $rc
