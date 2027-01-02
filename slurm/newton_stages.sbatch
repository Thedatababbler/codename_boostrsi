#!/bin/bash
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
# NewtonBench stages 1 and 2 (user 2027-01-01): Qwen3.5-27B agent on SGLang, one server per GPU (tensor parallel 1),
# planner / classifier gpt-6-luna through the CLIProxyAPI relay (CPU job). Resumable: runs are stored by (graph, task,
# seed) and planner calls are cached, so a resubmitted job continues where the last one stopped.
set -uo pipefail
N=/mnt/rds/VipinRDS/VipinRDS/users/yxs1432/projects/boostrsi-wt-newton; cd $N
# relay: the CLIProxyAPI relay runs inside this job on 127.0.0.1 (the aisc nodes cannot reach a relay on the compt
# nodes, 2027-01-02). Its config (with the proxy's own client key) is copied to a per-job file on scratch (mode 600);
# the client key goes into this job's environment only (never printed).
R=/scratch/pioneer/users/yxs1432/tools/cliproxyapi
RPORT=$((18000 + SLURM_JOB_ID % 1000)); RCFG=$R/config-job-$SLURM_JOB_ID.yaml
( umask 077; sed "s/^  port: .*/  port: $RPORT/; s/^  host: .*/  host: \"127.0.0.1\"/" $R/config.yaml > $RCFG )
( cd $R && exec ./pkg/cli-proxy-api -config $RCFG >> $R/logs/serve-$SLURM_JOB_ID.log 2>&1 ) &
RPID=$!
export NEWTON_RELAY_BASE=http://127.0.0.1:$RPORT/v1 NEWTON_RELAY_KEY=$(cat $R/client_key)
for i in $(seq 1 30); do curl -sf -m 10 -H "Authorization: Bearer $NEWTON_RELAY_KEY" $NEWTON_RELAY_BASE/models >/dev/null && break; sleep 5; done
curl -sf -m 10 -H "Authorization: Bearer $NEWTON_RELAY_KEY" $NEWTON_RELAY_BASE/models >/dev/null \
  && echo "relay up on this node" || { echo "relay did not start"; kill $RPID; exit 4; }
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
# SGLang's idle-time KV "memory leak" check raised on Qwen3.5 (hybrid mamba) although available + evictable = pool size
# (2027-01-02: 3 of 4 servers exited with it); as a warning instead of an exit:
export SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_IDLE=0
# one server per GPU, each on its own port; the start-up configuration that passed on A100 in pre-check 2 is tried first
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
print(json.dumps({"tool_call": [c["function"] for c in r1["tool_calls"]], "content2": r2["content"][:200]}))
PY
start_server() {  # $1 gpu index in CUDA_VISIBLE_DEVICES list, $2 config index -> echoes pid
  local g=$1 k=$2 p=$((PORT + $1))
  CUDA_VISIBLE_DEVICES=${G[$g]} $E/bin/python -m sglang.launch_server --model-path "$MODEL" --served-model-name qwen3.5-27b \
    --host 127.0.0.1 --port $p --tp-size 1 --context-length 131072 --mem-fraction-static 0.85 --reasoning-parser qwen3 \
    --tool-call-parser qwen3_coder --random-seed 0 --disable-fast-image-processor ${CONFIGS[$k]} >> $OUT/sglang-g$g-k$k.log 2>&1 &
  echo $!
}
wait_up() { for i in $(seq 1 120); do curl -sf http://127.0.0.1:$1/v1/models >/dev/null && return 0; kill -0 $2 2>/dev/null || return 1; sleep 15; done; return 1; }
smoke() { $PY $STG/smoke.py http://127.0.0.1:$1/v1 > $OUT/smoke-$1.json 2>&1; grep -q '"run_experiment"' $OUT/smoke-$1.json && grep -q final_law $OUT/smoke-$1.json; }
PIDS=(); URLS=(); K=
for k in 0 1 2; do
  pid=$(start_server 0 $k)
  if wait_up $PORT $pid && smoke $PORT; then K=$k; PIDS+=($pid); URLS+=(http://127.0.0.1:$PORT/v1); echo "config $k passed on GPU 0"; break; fi
  echo "config $k failed on GPU 0"; kill $pid 2>/dev/null; wait $pid 2>/dev/null; sleep 20
done
[ -n "$K" ] || { echo "no server configuration passed the smoke test"; exit 3; }
PF=$OUT/server_pids; echo "0 ${PIDS[0]}" > $PF; UG=(0)
trap 'kill $(awk "{print \$2}" $PF) $WPID $RPID 2>/dev/null; rm -f $RCFG; wait 2>/dev/null' EXIT
for g in $(seq 1 $((NG - 1))); do
  pid=$(start_server $g $K); p=$((PORT + g))
  if wait_up $p $pid && smoke $p; then echo "$g $pid" >> $PF; UG+=($g); URLS+=(http://127.0.0.1:$p/v1); echo "GPU $g up";
  else echo "GPU $g FAILED its smoke test; not used"; kill $pid 2>/dev/null; fi
done
# watchdog: a server that exits is started again with the same configuration (logged); the client skips a server that
# refuses connections for 120 s, so runs continue on the others meanwhile
( while true; do sleep 60
    while read g pid; do
      if ! kill -0 $pid 2>/dev/null; then
        echo "$(date) server on GPU $g exited; restarting" | tee -a $OUT/watchdog.log
        np=$(start_server $g $K); sed -i "s/^$g .*/$g $np/" $PF
      fi
    done < <(cat $PF)
  done ) &
WPID=$!
EP=$(IFS=,; echo "${URLS[*]}"); echo "$(date) ${#URLS[@]} servers: $EP"
echo "== stages"
$PY -m newton.stages --endpoints $EP --workers $((16 * ${#URLS[@]})) --out $N/runs/newton/stages ${STAGES_ARGS:-}
rc=$?; echo "$(date) stages exit $rc"
rsync -a $N/runs/newton/ /mnt/rds/VipinRDS/VipinRDS/users/yxs1432/projects/boostrsi/runs/newton_copy/
exit $rc
