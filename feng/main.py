"""Run the Part 2/3 methods for one or more tasks (user plan 2026-12-03). One CPU job per task; LLM on the GPU servers
listed in an endpoints file (slurm/feng_serve.sbatch). Runs of a task go in parallel; concurrent evaluator calls are
capped at --eval-workers (the job's CPUs). A finished run (result.json present) is skipped on restart.

    python -m feng.main --tasks JobShop/abz --methods B_chain,B_indep,H_share,B_oe --seeds 0,1 \
        --endpoints runs/feng/endpoints/<job>.txt --out runs/feng/train
"""
from __future__ import annotations

import argparse
import json
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from feng import bench
from feng.llm import LLM
from feng.oe_run import run_oe
from feng.runner import Run


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--methods", default="B_chain,B_indep,H_share,B_oe")
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--endpoints", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--eval-workers", type=int, default=8)
    ap.add_argument("--budget", type=int, default=100)
    args = ap.parse_args(argv)
    bases = [x.strip() for x in open(args.endpoints) if x.strip()]
    llm = LLM(bases)
    sem = threading.Semaphore(args.eval_workers)
    by_id = {t["id"]: t for t in bench.v1_tasks()}
    jobs = []
    for tid in args.tasks.split(","):
        for m in args.methods.split(","):
            for s in map(int, args.seeds.split(",")):
                out = Path(args.out) / tid.replace("/", "__") / f"{m}_s{s}"
                if (out / "result.json").exists():
                    continue
                jobs.append((by_id[tid], m, s, out))

    def go(job):
        t, m, s, out = job
        try:
            if m == "B_oe":
                r = run_oe(t, s, out, bases, budget=args.budget)
            else:
                r = Run(t, m, s, out, llm, sem, budget=args.budget).run()
            print(json.dumps({k: r.get(k) for k in ("task", "method", "seed", "start", "best", "n_eval",
                                                    "infeasible", "wall_s")}), flush=True)
        except Exception:  # noqa: BLE001
            out.mkdir(parents=True, exist_ok=True)
            (out / "error.txt").write_text(traceback.format_exc())
            print(f"ERROR {t['id']} {m} s{s}: {traceback.format_exc().splitlines()[-1]}", flush=True)

    with ThreadPoolExecutor(max_workers=max(1, len(jobs))) as ex:
        list(ex.map(go, jobs))


if __name__ == "__main__":
    main()
