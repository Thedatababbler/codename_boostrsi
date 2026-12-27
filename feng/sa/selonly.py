"""Frontier-Eng "selection-only" control arm (user 2026-12-27).

Identical to a stage-2 growth run (feng.sa.run.run_task: 10 base steps, then 5 rounds of 4 arms x 10 steps from the
same state, the main line continuing with one arm and adopting the best program of any arm, 60 main-line steps) except
that all 4 arms are the UNCHANGED base graph: no planner, no candidates, no playbook. The arm kept on the main line is
the one with the best score in the round (ties: control first, then cand1..cand3). Same model, serving settings and
harness (FEAdapter.trial / commit) as the replication. Seed tags are those of the growth runs without playbook
(s2:<task>:empty[:rep<i>]) and the arm labels are the growth arms' (control, cand1, cand2, cand3), so every arm draws
the same sampling seeds as the corresponding growth arm.

    python -m feng.sa.selonly --endpoints runs/feng/endpoints/<job>.txt --out runs/feng_sa_sel --reps 0,1,2
"""
from __future__ import annotations

import argparse
import json
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from feng import bench
from feng.sa.adapter import BASE_STEPS, FEAdapter, base_graph
from feng.sa.llm import ToolLLM
from feng.sa.run import stage2_tasks

ROUNDS = 5
LABELS = ["cand1", "cand2", "cand3"]


def evaluations(out: Path) -> int:
    """Formal evaluations over the whole run (all arms): one per step record."""
    return sum(sum(1 for _ in open(f)) for f in out.rglob("steps.jsonl"))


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
    ad.base_steps(g, BASE_STEPS)
    rounds = []
    for rnd in range(ROUNDS):
        arms = [{"label": lab, "graph": g.copy(), "cand": {}} for lab in LABELS]
        runs = ad.trial(g, arms, rnd)
        for a in runs.values():
            if hasattr(a, "finalize_void"):
                a.finalize_void()
        summ = {lab: ad.arm_summary(a, {}) for lab, a in runs.items()}
        order = ["control"] + LABELS
        best = max(order, key=lambda k: (summ[k]["best_after"], -order.index(k)))
        dec = {"best": best, "accepted": best != "control"}
        ad.commit(runs, dec, g)
        rows = {k: {"best_after": summ[k]["best_after"], "steps": summ[k]["steps"], "usage": summ[k]["usage"]}
                for k in order}
        rounds.append({"round": rnd, "kept": best, "best_after_round": ad.line.best["score"], "arms": rows})
        with open(out / "rounds.jsonl", "a") as f:
            f.write(json.dumps(rounds[-1], default=str) + "\n")
    usage = [ad.base_usage] + [a["usage"] for r in rounds for a in r["arms"].values()]
    tokens = sum((u or {}).get("tokens", 0) for u in usage)
    s = {"task": tid, "seed_tag": tag, "start_score": ad.start_score, "final_best": ad.line.best["score"],
         "main_steps": len(ad.main_steps), "evaluations": evaluations(out), "tokens": tokens,
         "kept": [r["kept"] for r in rounds], "curve": ad.curve,
         "best_at": {str(k): (ad.curve[k - 1] if len(ad.curve) >= k else (ad.curve[-1] if ad.curve else
                                                                          ad.start_score)) for k in (10, 20, 30, 40,
                                                                                                     50, 60)},
         "seconds": round(time.time() - t0)}
    json.dump(s, open(out / "summary.json", "w"), indent=1, default=str)
    return s


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoints", required=True)
    ap.add_argument("--out", default="runs/feng_sa_sel")
    ap.add_argument("--reps", default="0,1,2")
    ap.add_argument("--parallel", type=int, default=4)
    ap.add_argument("--tasks", default=None)
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    bases = [x for x in open(args.endpoints).read().split() if x]
    llm = ToolLLM(bases, out / "calls.jsonl")
    tasks = args.tasks.split(",") if args.tasks else stage2_tasks()
    jobs = [(t, r) for r in (int(x) for x in args.reps.split(",")) for t in tasks]

    def one(j):
        tid, rep = j
        tag = f"s2:{tid}:empty" + (f":rep{rep}" if rep else "")
        try:
            return run_one(tid, out / tid.replace("/", "__") / f"sel_rep{rep}", llm, tag)
        except Exception as e:  # noqa: BLE001
            return {"task": tid, "rep": rep, "error": f"{type(e).__name__}: {str(e)[:1000]}",
                    "traceback": traceback.format_exc()[-3000:]}
    res = []
    with ThreadPoolExecutor(args.parallel) as ex:
        for r in ex.map(one, jobs):
            res.append(r)
            json.dump(res, open(out / "selonly_summary.json", "w"), indent=1, default=str)
            print(json.dumps({k: r.get(k) for k in ("task", "seed_tag", "final_best", "evaluations", "error")}),
                  flush=True)


if __name__ == "__main__":
    main()
