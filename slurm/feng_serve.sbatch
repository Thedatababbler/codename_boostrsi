#!/bin/bash
#SBATCH --job-name=feng-serve
#SBATCH --partition=aiscii
#SBATCH --account=aiscii
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
# --gres, --time, --output are given on the sbatch command line (see below).
#
# Frontier-Eng (user plan 2026-12-03): N identical gpt-oss-120b servers (one per H200, vLLM 0.19.0, official MXFP4
# weights, served name gpt-oss-120b, max-model-len 131072, max-num-seqs 256: the default 1024 runs out of memory in
# vLLM's sampler warm-up). Serve only; drivers and evaluators run in CPU jobs on rds nodes. Usage:
#   sbatch --gres=gpu:N --time=HH:MM:SS --output=runs/slurm/%x-%j.out slurm/feng_serve.sbatch
#
# One job = N identical model servers (one per GPU, all the same GPU type) + the driver that uses them. The job exits
# when the driver exits (its work queue is empty), so no GPU is held idle. Usage:
#
#   sbatch --gres=gpu:N --time=HH:MM:SS --output=runs/slurm/%x-%j.out slurm/tau_serve_and_run.sbatch \
#          tau/run.py --methods B0 --split test --trials 4 --out runs/tau_retail/b0
#
# The driver gets --api-base <comma list of the N servers>; requests are routed by item (workflow.llm.RoutedLLM),
# so no request is generated twice. Server settings (identical on every server, user plan of 2026-11-27):
# Qwen3-14B bf16, --max-model-len 40960, --kv-cache-dtype fp8; per-request settings (agent / user simulator) are set
# in tau/run.py.
# Env: uv venv, official vLLM 0.19.0 wheel + torch cu128 (aiscii: H200, driver 570 / CUDA 12.8, RHEL 9).
# Weights: local HF cache, offline. No credentials are read: models/env.sh is not sourced.
set -uo pipefail
REPO=${REPO:-/scratch/pioneer/users/yxs1432/projects/boostrsi}
E=${VLLM_ENV:-/mnt/rds/VipinRDS/VipinRDS/users/yxs1432/envs/boostrsi-vllm-0.19.0}
# FENG_HF_HUB_CACHE (2026-12-22): a scratch copy of the weights for aisc (A100) nodes, which read RDS too slowly
export HF_HUB_CACHE=${FENG_HF_HUB_CACHE:-/mnt/rds/VipinRDS/VipinRDS/users/yxs1432/models/hub}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export VLLM_CACHE_ROOT=/scratch/pioneer/users/yxs1432/boostrsi/vllm-cache
mkdir -p "$VLLM_CACHE_ROOT"
# torch inductor runs `nvcc --version` on PATH entries: drop missing / non-searchable directories (marsi notes)
export PATH=$E/bin:/usr/bin:/bin
if [ -n "${FENG_CUDA_HOME:-}" ]; then export CUDA_HOME=$FENG_CUDA_HOME; export PATH=$E/bin:$CUDA_HOME/bin:/usr/bin:/bin; fi
MODEL=$HF_HUB_CACHE/models--openai--gpt-oss-120b/snapshots/b5c939de8f754692c1647ca79fbf85e8c1e70f8a
HOST=${SLURMD_NODENAME}
# Only the GPUs Slurm allocated: aiscii nodes do not hide the other GPUs (nvidia-smi lists all 8), so the list
# comes from CUDA_VISIBLE_DEVICES as set by Slurm (job 4320351 started a server on a GPU of another job).
: "${CUDA_VISIBLE_DEVICES:?Slurm did not set CUDA_VISIBLE_DEVICES}"
IFS=, read -ra GPUS <<< "$CUDA_VISIBLE_DEVICES"
NGPU=${#GPUS[@]}
# FENG_TP (2026-12-22): tensor-parallel size per server (A100 80GB: one gpt-oss-120b server on 2 GPUs leaves room for
# the KV cache); the job runs NGPU/FENG_TP servers. Unset or 1: one server per GPU as before.
TP=${FENG_TP:-1}
NSRV=$((NGPU / TP))
BASE=$((20000 + (SLURM_JOB_ID % 2000) * 8))
OUT=$REPO/runs/slurm/job-$SLURM_JOB_ID
mkdir -p "$OUT"
cd "$REPO"
PIDS=()
cleanup() { for p in "${PIDS[@]}"; do kill "$p" 2>/dev/null; done; wait 2>/dev/null; }
trap cleanup EXIT
nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=index,name,memory.total,memory.used,driver_version --format=csv,noheader \
  | tee "$OUT/gpus.txt"
[ "$(wc -l < "$OUT/gpus.txt")" = "$NGPU" ] || { echo "GPU list mismatch"; exit 2; }
if [ "$(cut -d, -f2 "$OUT/gpus.txt" | sort -u | wc -l)" != 1 ]; then echo "mixed GPU types"; exit 2; fi

COMMON=(--served-model-name gpt-oss-120b --host 0.0.0.0 --max-model-len 131072
        --gpu-memory-utilization 0.85 --max-num-seqs 256 --enable-prefix-caching --seed 0)
# FENG_EXTRA_ARGS (single-agent line, 2026-12-05): "--enable-auto-tool-choice --tool-call-parser openai" for the
# agent's native tool calls; recorded in server_config.txt.
# shellcheck disable=SC2206
COMMON+=(${FENG_EXTRA_ARGS:-})
CONFIGS=("" "--enforce-eager")   # the same choice is applied to every server; recorded in server_config.txt
ok=0
for cfg in "${CONFIGS[@]}"; do
  PIDS=()
  echo "=== starting $NSRV servers (tensor parallel $TP), extra args: '${cfg}'"
  for i in $(seq 0 $((NSRV - 1))); do
    DEV=$(IFS=,; echo "${GPUS[*]:$((i * TP)):$TP}")
    TPARG=(); [ "$TP" -gt 1 ] && TPARG=(--tensor-parallel-size "$TP")
    # shellcheck disable=SC2086
    CUDA_VISIBLE_DEVICES=$DEV vllm serve "$MODEL" "${COMMON[@]}" "${TPARG[@]}" --port $((BASE + i)) $cfg > "$OUT/vllm-$i${cfg:+-eager}.log" 2>&1 &
    PIDS+=($!)
  done
  for t in $(seq 1 180); do                       # up to 30 min to load
    up=0; dead=0
    for i in $(seq 0 $((NSRV - 1))); do
      kill -0 "${PIDS[$i]}" 2>/dev/null || dead=1
      curl -sf "http://127.0.0.1:$((BASE + i))/health" >/dev/null && up=$((up + 1))
    done
    if [ "$dead" = 1 ]; then echo "=== a server exited during startup"; break; fi
    if [ "$up" = "$NSRV" ]; then ok=1; break; fi
    sleep 10
  done
  [ "$ok" = 1 ] && break
  cleanup
done
if [ "$ok" != 1 ]; then echo "=== no configuration started"; exit 1; fi
{ echo "gpu_type=$(cut -d, -f2 "$OUT/gpus.txt" | sort -u | xargs)"; echo "n_servers=$NSRV"; echo "tensor_parallel=$TP"; echo "node=$HOST";
  echo "vllm_args=${COMMON[*]} ${cfg}"; "$E/bin/python" -c "import vllm, torch; print('vllm', vllm.__version__, 'torch', torch.__version__)"; } \
  | tee "$OUT/server_config.txt"
API=$(for i in $(seq 0 $((NSRV - 1))); do printf "http://127.0.0.1:%d/v1," $((BASE + i)); done); API=${API%,}
echo "=== READY $API"
# Serve-only mode: publish the endpoints (host names, reachable from the CPU nodes that run the drivers and the
# benchmark's evaluators) and keep the servers up until runs/feng/endpoints/<job>.stop exists or the time limit.
EP=$REPO/runs/feng/endpoints
mkdir -p "$EP"
for i in $(seq 0 $((NSRV - 1))); do printf "http://%s:%d/v1\n" "$HOST" $((BASE + i)); done > "$EP/$SLURM_JOB_ID.txt"
echo "=== SERVING $(paste -sd, "$EP/$SLURM_JOB_ID.txt")"
while [ ! -f "$EP/$SLURM_JOB_ID.stop" ]; do
  for i in $(seq 0 $((NSRV - 1))); do kill -0 "${PIDS[$i]}" 2>/dev/null || { echo "=== server $i died"; exit 3; }; done
  sleep 30
done
echo "=== stop file seen; stopping servers"
rm -f "$EP/$SLURM_JOB_ID.txt"
exit 0
