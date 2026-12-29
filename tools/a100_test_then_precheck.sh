#!/bin/bash
# User 2026-12-29: gpt-oss-120b on 2 A100 (aisc) with vLLM 0.11.0 (+ log2 version patch of _moe_C). 1) wait for the
# server, 2) one chat request with a tool (must return a tool call), 3) if it passes: cancel the queued H200 jobs and
# their driver, run the NewtonBench pre-check here. If it fails: stop the server and exit 3 (switch to Qwen, per user).
N=/mnt/rds/VipinRDS/VipinRDS/users/yxs1432/projects/boostrsi-wt-newton; cd $N
A=$(cat runs/newton/a100_job.txt); E=runs/feng/endpoints/$A.txt
while [ ! -s $E ]; do [ -z "$(squeue -j $A -h 2>/dev/null)" ] && { echo "$(date) A100 serve job gone (start-up failed?)"; exit 4; }; sleep 60; done
U=$(head -1 $E); echo "$(date) endpoint $U"; sleep 20
/mnt/rds/VipinRDS/VipinRDS/users/yxs1432/envs/newtonbench/bin/python - "$U" > runs/newton/a100_test.json <<'PY'
import json, sys, time, urllib.request
u = sys.argv[1].rstrip("/") + "/chat/completions"
tool = {"type": "function", "function": {"name": "run_experiment", "description": "Run experiments.",
        "parameters": {"type": "object", "properties": {"experiments": {"type": "array", "items": {"type": "object"}}},
                       "required": ["experiments"]}}}
body = {"model": "gpt-oss-120b", "messages": [{"role": "user", "content": "Call run_experiment once with the single "
        "experiment {\"x\": 2}."}], "tools": [tool], "temperature": 1.0, "top_p": 1.0, "max_tokens": 2048,
        "reasoning_effort": "medium", "seed": 1}
t = time.time()
r = json.loads(urllib.request.urlopen(urllib.request.Request(u, json.dumps(body).encode(),
               {"Content-Type": "application/json"}), timeout=600).read())
m = r["choices"][0]["message"]
print(json.dumps({"seconds": round(time.time() - t, 1), "finish": r["choices"][0]["finish_reason"],
                  "tool_calls": m.get("tool_calls"), "content": (m.get("content") or "")[:300],
                  "usage": r.get("usage")}))
PY
cat runs/newton/a100_test.json
if grep -q '"name": "run_experiment"' runs/newton/a100_test.json; then
  echo "$(date) A100 test passed"
  if squeue -j 4491245,4493832 -h -o %T 2>/dev/null | grep -q RUNNING; then
    echo "$(date) an H200 serve job is already running the pre-check: A100 does the test only"; rc=0
    touch runs/feng/endpoints/$A.stop; exit 0
  fi
  scancel 4491245 4493832 4493833 2>/dev/null; echo "cancelled queued H200 jobs and their driver"
  /mnt/rds/VipinRDS/VipinRDS/users/yxs1432/envs/newtonbench/bin/python -m newton.precheck --endpoints $E --out runs/newton/precheck --parallel 16
  rc=$?; echo "$(date) pre-check exit $rc"
else
  echo "$(date) A100 test FAILED"; rc=3
fi
touch runs/feng/endpoints/$A.stop
rsync -a $N/runs/newton/ /mnt/rds/VipinRDS/VipinRDS/users/yxs1432/projects/boostrsi/runs/newton_copy/
exit $rc
