"""Part 1 (user plan 2026-12-03): evaluate each task's starting solution 3 times with the benchmark's own evaluator.

Records per run: seconds, valid, timeout, combined_score, error message (if any), and the agent-context size.
Deterministic = the 3 runs give the same validity and the same combined_score.

    .venvs/frontier-eval-driver/bin/python -m feng.measure_start --tasks <id,...|all> --out runs/feng/start/<name>.jsonl
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from feng import bench


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="all")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    tasks = bench.v1_tasks()
    if args.tasks != "all":
        want = args.tasks.split(",")
        tasks = [t for t in tasks if t["id"] in want]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "a") as f:
        for t in tasks:
            try:
                init = bench.spec_of(t).initial_program_path
            except Exception as e:  # noqa: BLE001
                f.write(json.dumps({"task": t["id"], "rep": -1, "error": f"spec: {type(e).__name__}: {e}"}) + "\n")
                f.flush()
                continue
            for rep in range(args.repeats):
                try:
                    r = bench.evaluate(t, init)
                    m, a = r["metrics"], r["artifacts"]
                    row = {"task": t["id"], "rep": rep, "seconds": r["seconds"], "valid": m.get("valid"),
                           "timeout": m.get("timeout"), "combined_score": m.get("combined_score"),
                           "metrics": m, "error": a.get("error_message"),
                           "stderr_tail": str(a.get("benchmark_stderr", ""))[-1500:],
                           "context_chars": len(bench.agent_context(a))}
                except Exception as e:  # noqa: BLE001
                    row = {"task": t["id"], "rep": rep, "error": f"{type(e).__name__}: {e}"}
                f.write(json.dumps(row, default=str) + "\n")
                f.flush()
                print(t["id"], rep, row.get("seconds"), row.get("valid"), row.get("combined_score"),
                      str(row.get("error"))[:120], flush=True)


if __name__ == "__main__":
    main()
