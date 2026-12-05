"""One evaluation of the benchmark's own evaluator in its own process (single-agent line, 2026-12-05).

The evaluator reads its time limit from a process-wide variable, so formal evaluations (task time limit) and trial
runs (short limits) cannot share one process; each call runs here, in a fresh interpreter, unchanged evaluator.

    python -m feng.sa.evalproc <task id> <candidate path> <timeout s> <out.json>
"""
import json
import sys

from feng import bench


def main():
    tid, cand, timeout, out = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4]
    t = next(x for x in bench.v1_tasks() if x["id"] == tid)
    t = {**t, "timeout": timeout}
    r = bench.evaluate(t, cand)
    json.dump({"metrics": r["metrics"], "artifacts": {k: str(v) for k, v in r["artifacts"].items()},
               "seconds": r["seconds"]}, open(out, "w"))


if __name__ == "__main__":
    main()
