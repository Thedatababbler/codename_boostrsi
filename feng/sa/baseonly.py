"""Frontier-Eng base-graph-only arm (user 2026-12-24): the stage-2 heldout tasks, the base graph for the full 60
main-line steps, no rounds, no planner, no candidates, no playbook. Same agent model, serving settings and harness as
the stage-2 replication (FEAdapter / Arm, unchanged; the tools-disabled final-answer fix of the NewtonBench branch is
NOT in this code). Seed tag s2:<task>:base:rep<i>, i = 0, 1, 2.

    python -m feng.sa.baseonly --endpoints runs/feng/endpoints/<job>.txt --out runs/feng_sa_base --reps 0,1,2
"""
from __future__ import annotations

import argparse
import json
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from feng import bench
from feng.sa.adapter import FEAdapter, base_graph
from feng.sa.llm import ToolLLM
from feng.sa.run import stage2_tasks

STEPS = 60


def run_one(tid: str, out: Path, llm, tag: str) -> dict:
    if (out / "summary.json").exists():
        return json.load(open(out / "summary.json"))
    if out.exists():
        out.rename(out.with_name(out.name + f"_incomplete_{int(time.time())}"))
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    t = next(x for x in bench.v1_tasks() if x["id"] == tid)
    ad = FEAdapter(t, out, llm, tag)
    g = base_graph()
    g.save(out / "graph_base.json")
    ad.base_steps(g, STEPS)
    s = {"task": tid, "seed_tag": tag, "start_score": ad.start_score, "final_best": ad.line.best["score"],
         "main_steps": len(ad.main_steps), "curve": ad.curve,
         "best_at": {str(k): (ad.curve[k - 1] if len(ad.curve) >= k else (ad.curve[-1] if ad.curve else
                                                                          ad.start_score)) for k in (10, 20, 30, 40,
                                                                                                     50, 60)},
         "usage": ad.base_usage, "seconds": round(time.time() - t0)}
    json.dump(s, open(out / "summary.json", "w"), indent=1, default=str)
    return s


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoints", required=True)
    ap.add_argument("--out", default="runs/feng_sa_base")
    ap.add_argument("--reps", default="0,1,2")
    ap.add_argument("--parallel", type=int, default=4)
    ap.add_argument("--tasks", default=None)
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    bases = [x.strip() for x in open(args.endpoints) if x.strip()]
    llm = ToolLLM(bases, out / "calls.jsonl")
    tasks = args.tasks.split(",") if args.tasks else stage2_tasks()
    jobs = [(t, r) for r in (int(x) for x in args.reps.split(",")) for t in tasks]

    def one(j):
        tid, rep = j
        try:
            return run_one(tid, out / tid.replace("/", "__") / f"base_rep{rep}", llm, f"s2:{tid}:base:rep{rep}")
        except Exception as e:  # noqa: BLE001
            return {"task": tid, "rep": rep, "error": f"{type(e).__name__}: {str(e)[:1000]}",
                    "traceback": traceback.format_exc()[-3000:]}
    res = []
    with ThreadPoolExecutor(args.parallel) as ex:
        for r in ex.map(one, jobs):
            res.append(r)
            json.dump(res, open(out / "baseonly_summary.json", "w"), indent=1, default=str)
            print(json.dumps({k: r.get(k) for k in ("task", "seed_tag", "final_best", "main_steps", "error")}),
                  flush=True)


if __name__ == "__main__":
    main()
