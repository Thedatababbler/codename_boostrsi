"""Part 2/3 report (user plan 2026-12-03) over the train tasks.

Per run: normalized score = (best feasible - start) / |start| on the benchmark's combined_score (higher is better for
every task here, so no sign flip is needed); infeasible candidates score as the start, so a run without any feasible
improvement has normalized 0. Raw best score is reported too.

Per method: mean normalized score over train tasks (mean of the two seeds per task), share of task x seed runs that
improved over the start, share of infeasible candidates (over all budget steps), tokens per run, wall time per run.
Noise: per-task difference between the method's two seeds (seed 1 - seed 0): mean and SD across tasks.
Paired per-task differences on the two-seed mean: two-sided 90% percentile interval and one-sided 10th percentile
(tau.analyze.boot: 4000 resamples over tasks, seed 0).
Curves: best-so-far normalized score after 10, 25, 50, 100 evaluations (mean over tasks and seeds).

    python -m feng.report --runs runs/feng/train --tasks configs/feng_tasks.json --out runs/feng/train_report.json
"""
from __future__ import annotations

import argparse
import json
import random
import statistics as st
from pathlib import Path

METHODS = ["B_chain", "B_indep", "B_oe", "H_share"]
SEEDS = [0, 1]
CHECK = [10, 25, 50, 100]


def boot(d, n=4000, seed=0):
    rng = random.Random(seed)
    m = len(d)
    ms = sorted(sum(d[rng.randrange(m)] for _ in range(m)) / m for _ in range(n))
    return ms[int(0.05 * n)], ms[int(0.95 * n) - 1], ms[int(0.10 * n)]


def norm(best, start):
    if best is None or best <= start:
        return 0.0
    return (best - start) / abs(start) if start != 0 else float("nan")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", default="0,1")
    args = ap.parse_args(argv)
    global SEEDS
    SEEDS = [int(x) for x in args.seeds.split(",")]
    train = json.load(open(args.tasks))["splits"]["train"]
    R = {}
    for t in train:
        for m in METHODS:
            for s in SEEDS:
                p = Path(args.runs) / t.replace("/", "__") / f"{m}_s{s}" / "result.json"
                if p.exists():
                    R[(t, m, s)] = json.load(open(p))
    res = {"n_runs": len(R), "missing": [f"{t} {m} s{s}" for t in train for m in METHODS for s in SEEDS
                                         if (t, m, s) not in R], "per_run": {}, "methods": {}, "noise": {},
           "pairs": {}, "curves": {}}
    N = {}
    for (t, m, s), r in R.items():
        start = r["start"]
        n = norm(r["best"], start)
        N[(t, m, s)] = n
        curve = [norm(b, start) if b is not None else 0.0 for b in r["curve"]]
        res["per_run"][f"{t}|{m}|s{s}"] = {"start": start, "best": r["best"], "norm": n, "n_eval": r["n_eval"],
                                           "infeasible": r["infeasible"], "tokens": r["tokens"],
                                           "wall_s": r["wall_s"],
                                           "curve_at": {k: (curve[k - 1] if len(curve) >= k else
                                                            (curve[-1] if curve else 0.0)) for k in CHECK}}
    complete = [t for t in train if all((t, m, s) in R for m in METHODS for s in SEEDS)]
    res["complete_tasks"] = complete
    task_mean = {m: {t: st.fmean(N[(t, m, s)] for s in SEEDS) for t in complete} for m in METHODS}
    for m in METHODS:
        rs = [R[(t, m, s)] for t in complete for s in SEEDS]
        if not rs:
            continue
        res["methods"][m] = {
            "mean_norm": st.fmean(task_mean[m].values()),
            "share_runs_improved": st.fmean(N[(t, m, s)] > 0 for t in complete for s in SEEDS),
            "share_tasks_improved_both_seeds_mean": st.fmean(v > 0 for v in task_mean[m].values()),
            "share_infeasible": sum(r["infeasible"] for r in rs) / max(1, sum(r["n_eval"] for r in rs)),
            "tokens_per_run": st.fmean(r["tokens"]["prompt"] + r["tokens"]["completion"] for r in rs),
            "prompt_tokens_per_run": st.fmean(r["tokens"]["prompt"] for r in rs),
            "completion_tokens_per_run": st.fmean(r["tokens"]["completion"] for r in rs),
            "wall_s_per_run": st.fmean(r["wall_s"] for r in rs),
            "n_eval_per_run": st.fmean(r["n_eval"] for r in rs)}
        if len(SEEDS) == 2:
            d = [N[(t, m, 1)] - N[(t, m, 0)] for t in complete]
            res["noise"][m] = {"mean": st.fmean(d), "sd_tasks": st.pstdev(d), "mean_abs": st.fmean(abs(x) for x in d)}
        else:
            res["noise"][m] = {"mean": float("nan"), "sd_tasks": float("nan"), "mean_abs": float("nan")}
        reasons = {}
        for r in rs:
            for k, v in (r.get("reasons") or {}).items():
                reasons[k] = reasons.get(k, 0) + v
            if r.get("no_candidate_iterations"):
                reasons["no_candidate"] = reasons.get("no_candidate", 0) + r["no_candidate_iterations"]
        tot = sum(reasons.values())
        res["methods"][m]["infeasible_by_reason"] = {k: v / tot for k, v in sorted(reasons.items())} if tot else {}
        res["curves"][m] = {k: st.fmean(res["per_run"][f"{t}|{m}|s{s}"]["curve_at"][k] for t in complete
                                        for s in SEEDS) for k in CHECK}
    for a, b in (("H_share", "B_chain"), ("H_share", "B_indep"), ("B_chain", "B_indep")):
        d = [task_mean[a][t] - task_mean[b][t] for t in complete]
        if d:
            lo, hi, p10 = boot(d)
            res["pairs"][f"{a} - {b}"] = {"mean": st.fmean(d), "sd_tasks": st.pstdev(d), "lo90": lo, "hi90": hi,
                                          "p10": p10, "wtl": [sum(x > 1e-12 for x in d),
                                                              sum(abs(x) <= 1e-12 for x in d),
                                                              sum(x < -1e-12 for x in d)]}
    res["task_mean_norm"] = task_mean
    Path(args.out).write_text(json.dumps(res, indent=1, default=str))
    print("complete tasks", len(complete), "missing runs", len(res["missing"]))
    for m, v in res["methods"].items():
        print(f"{m:8s} norm {v['mean_norm']:+.3f} improved {v['share_runs_improved']:.2f} infeas "
              f"{v['share_infeasible']:.2f} tok {v['tokens_per_run']:.0f} wall {v['wall_s_per_run'] / 60:.0f}m "
              f"noise {res['noise'][m]['mean']:+.3f} sd {res['noise'][m]['sd_tasks']:.3f} "
              f"curve {[round(res['curves'][m][k], 3) for k in CHECK]}")
    for k, v in res["pairs"].items():
        print(f"{k:20s} {v['mean']:+.3f} [{v['lo90']:+.3f}, {v['hi90']:+.3f}] p10 {v['p10']:+.3f} {v['wtl']}")


if __name__ == "__main__":
    main()
