#!/bin/bash
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
# NewtonBench (user 2026-12-29): Qwen3.5-27B served with SGLang (no gpt-oss, no vLLM). One server per job on all GPUs
# of the job (tensor parallel = number of GPUs). Flags from the model card: --reasoning-parser qwen3
# --tool-call-parser qwen3_coder. Served name qwen3.5-27b. Endpoints are published like feng_serve.sbatch
# (runs/feng/endpoints/<job>.txt); the server stops when runs/feng/endpoints/<job>.stop exists.
# Usage: sbatch -p aisc -A vxc204_aisc --gres=gpu:2 --time=... slurm/sglang_serve.sbatch
set -uo pipefail
REPO=${REPO:?set REPO}
S=/scratch/pioneer/users/yxs1432
E=${SGLANG_ENV:-$S/envs/sglang}
export HF_HUB_CACHE=$S/models/hub HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_TOKEN=
export PATH=$E/bin:/usr/bin:/bin
[ -n "${SGL_CUDA_HOME:-}" ] && export CUDA_HOME=$SGL_CUDA_HOME PATH=$E/bin:$SGL_CUDA_HOME/bin:/usr/bin:/bin
MODEL=$(ls -d $HF_HUB_CACHE/models--Qwen--Qwen3.5-27B/snapshots/*/ | head -1)
: "${CUDA_VISIBLE_DEVICES:?Slurm did not set CUDA_VISIBLE_DEVICES}"
IFS=, read -ra GPUS <<< "$CUDA_VISIBLE_DEVICES"; NGPU=${#GPUS[@]}
PORT=$((21000 + (SLURM_JOB_ID % 2000) * 4))
OUT=$REPO/runs/slurm/job-$SLURM_JOB_ID; mkdir -p "$OUT"; cd "$REPO"
nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=index,name,memory.total,driver_version --format=csv,noheader | tee "$OUT/gpus.txt"
ARGS=(--model-path "$MODEL" --served-model-name qwen3.5-27b --host 0.0.0.0 --port $PORT --tp-size $NGPU
      --context-length ${SGL_CTX:-131072} --mem-fraction-static ${SGL_MEM:-0.85} --reasoning-parser qwen3
      --tool-call-parser qwen3_coder --random-seed 0 ${SGL_EXTRA:-})
echo "sglang $($E/bin/python -c 'import sglang; print(sglang.__version__)') args: ${ARGS[*]}" | tee "$OUT/server_config.txt"
$E/bin/python -m sglang.launch_server "${ARGS[@]}" > "$OUT/sglang.log" 2>&1 &
PID=$!
trap 'kill $PID 2>/dev/null; wait 2>/dev/null' EXIT
for i in $(seq 1 120); do
  curl -sf "http://127.0.0.1:$PORT/v1/models" > /dev/null && break
  kill -0 $PID 2>/dev/null || { echo "server exited during start-up"; tail -30 "$OUT/sglang.log"; exit 3; }
  sleep 15
done
curl -sf "http://127.0.0.1:$PORT/v1/models" > /dev/null || { echo "server not ready after 30 min"; exit 3; }
EP=$REPO/runs/feng/endpoints; mkdir -p $EP
echo "http://${SLURMD_NODENAME}:$PORT/v1" > $EP/$SLURM_JOB_ID.txt
echo "$(date) ready: $(cat $EP/$SLURM_JOB_ID.txt)"
while [ ! -f "$EP/$SLURM_JOB_ID.stop" ]; do kill -0 $PID 2>/dev/null || { echo "server died"; exit 3; }; sleep 30; done
echo "$(date) stop file seen"
