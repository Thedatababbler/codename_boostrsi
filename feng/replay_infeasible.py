"""Report item 4 (user, 2026-12-04): evaluator messages of B_chain's infeasible candidates.

The search logs kept only the evaluator's short error_message, which is empty for many constraint violations. This
re-evaluates the saved infeasible B_chain candidates (cands/c0_sNNN.*, unchanged) with the benchmark's evaluator to
collect its full message: error_message, failure_summary, the evaluator's own artifacts (user_artifact::*),
non-numeric metrics and the tail of stdout/stderr. No new candidates, no model calls; timeouts are not replayed (their
kind is "timeout"). Output: one JSON line per candidate.

    python -m feng.replay_infeasible --runs runs/feng/train --tasks <id> --out runs/feng/replay/<task>.jsonl
"""
from __future__ import annotations

import argparse
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from feng import bench


def message(r: dict) -> str:
    a, parts = r["artifacts"], []
    for k in ("error_message", "failure_summary"):
        if a.get(k):
            parts.append(f"{k}: {a[k]}")
    for k, v in a.items():
        if k.startswith("user_artifact::") and k not in ("user_artifact::error_message",
                                                       "user_artifact::failure_summary"):
            parts.append(f"{k[len('user_artifact::'):]}: {str(v)[:600]}")
    if a.get("metrics_non_numeric"):
        parts.append(f"metrics: {str(a['metrics_non_numeric'])[:600]}")
    for k in ("benchmark_stderr", "benchmark_stdout"):
        if a.get(k):
            parts.append(f"{k}: {str(a[k])[-800:]}")
    return "\n".join(parts)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    by = {t["id"]: t for t in bench.v1_tasks()}
    lock = threading.Lock()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    f = open(args.out, "w")
    jobs = []
    for tid in args.tasks.split(","):
        t = by[tid]
        for s in map(int, args.seeds.split(",")):
            d = Path(args.runs) / tid.replace("/", "__") / f"B_chain_s{s}"
            if not (d / "steps.jsonl").exists():
                continue
            for line in open(d / "steps.jsonl"):
                r = json.loads(line)
                if r["feasible"] or r["reason"] in ("timeout", "no_code", "llm_error"):
                    continue
                c = next(d.glob(f"cands/c0_s{r['step']:03d}.*"), None)
                if c is not None:
                    jobs.append((t, s, r, c))

    def go(job):
        t, s, r, c = job
        e = bench.evaluate(t, c)
        row = {"task": t["id"], "seed": s, "step": r["step"], "reason_logged": r["reason"],
               "replay_reason": bench.infeasible_reason(e["metrics"]), "message": message(e)}
        with lock:
            f.write(json.dumps(row) + "\n")
            f.flush()

    with ThreadPoolExecutor(args.workers) as ex:
        list(ex.map(go, jobs))
    print(len(jobs), "replayed")


if __name__ == "__main__":
    main()
