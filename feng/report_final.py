"""Final report additions (user, 2026-12-04) on the train tasks, both seeds.

1. Equal-weight scores: per-task relative gain (best - start) / (best over all methods and seeds on that task - start)
   in [0, 1] (0 for every run of a task on which no run improved); average rank per task across the four methods
   (methods ranked by their two-seed mean best score, higher better, ties share the mean rank; lower is better);
   win/tie/loss. Paired differences and intervals recomputed on the relative gain (two-seed mean per task; bootstrap
   over tasks, 4000 resamples, seed 0; two-sided 90% interval, one-sided 10th percentile).
   The old normalized score (best - start) / |start| is kept alongside.
2. Per-task table: start, best per method per seed, evaluation index (1-based) at which each run last improved.
3. Stagnation: share of runs with no improvement after evaluation 25 and after evaluation 50.
4. Wasted budget (B_chain): among infeasible candidates, how many repeat a violation of the same kind as an earlier
   infeasible candidate in the same run. Kind = the evaluator's message (from feng.replay_infeasible) normalized: numbers
   replaced by '#', paths and whitespace collapsed; timeouts are one kind ("timeout").
Noise: per-task difference between the two seeds (seed 1 - seed 0), on both scores.

    python -m feng.report_final --runs runs/feng/train --tasks configs/feng_tasks.json --replay runs/feng/replay \
        --out runs/feng/final_report.json
"""
from __future__ import annotations

import argparse
import glob
import json
import re
import statistics as st
from pathlib import Path

from feng.report import boot

METHODS = ["B_chain", "B_indep", "B_oe", "H_share"]
SEEDS = [0, 1]


def last_improvement(curve, start):
    best, last = start, 0
    for i, b in enumerate(curve):
        if b is not None and b > best:
            best, last = b, i + 1
    return last


def kind(msg: str) -> str:
    m = re.sub(r"/[\w./-]+", "<path>", msg)
    m = re.sub(r"0x[0-9a-f]+", "#", m)
    m = re.sub(r"[-+]?\d+(\.\d+)?(e[-+]?\d+)?", "#", m)
    return re.sub(r"\s+", " ", m).strip()[:400]


def paired(d):
    lo, hi, p10 = boot(d)
    return {"mean": st.fmean(d), "sd_tasks": st.pstdev(d), "lo90": lo, "hi90": hi, "p10": p10,
            "wtl": [sum(x > 1e-12 for x in d), sum(abs(x) <= 1e-12 for x in d), sum(x < -1e-12 for x in d)]}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--replay", default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    train = json.load(open(args.tasks))["splits"]["train"]
    R = {}
    for t in train:
        for m in METHODS:
            for s in SEEDS:
                p = Path(args.runs) / t.replace("/", "__") / f"{m}_s{s}" / "result.json"
                if p.exists():
                    R[(t, m, s)] = json.load(open(p))
    tasks = [t for t in train if all((t, m, s) in R for m in METHODS for s in SEEDS)]
    out = {"tasks": tasks, "missing": [f"{t}|{m}|s{s}" for t in train for m in METHODS for s in SEEDS
                                       if (t, m, s) not in R]}
    start = {t: R[(t, "B_chain", 0)]["start"] for t in tasks}
    best = {k: (r["best"] if r["best"] is not None else start[k[0]]) for k, r in R.items() if k[0] in tasks}
    top = {t: max(best[(t, m, s)] for m in METHODS for s in SEEDS) for t in tasks}
    rel = {k: ((best[k] - start[k[0]]) / (top[k[0]] - start[k[0]]) if top[k[0]] > start[k[0]] else 0.0)
           for k in best}
    old = {k: (max(0.0, best[k] - start[k[0]]) / abs(start[k[0]])) for k in best}
    # 1. scores
    tm = {sc: {m: {t: st.fmean(D[(t, m, s)] for s in SEEDS) for t in tasks} for m in METHODS}
          for sc, D in (("relative_gain", rel), ("old_normalized", old))}
    ranks = {m: [] for m in METHODS}
    for t in tasks:
        vals = {m: st.fmean(best[(t, m, s)] for s in SEEDS) for m in METHODS}
        order = sorted(METHODS, key=lambda m: -vals[m])
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and abs(vals[order[j + 1]] - vals[order[i]]) <= 1e-12:
                j += 1
            for k in range(i, j + 1):
                ranks[order[k]].append((i + j) / 2 + 1)
            i = j + 1
    out["scores"] = {m: {"relative_gain_mean": st.fmean(tm["relative_gain"][m].values()),
                         "relative_gain_median": st.median(tm["relative_gain"][m].values()),
                         "old_normalized_mean": st.fmean(tm["old_normalized"][m].values()),
                         "old_normalized_median": st.median(tm["old_normalized"][m].values()),
                         "avg_rank": st.fmean(ranks[m]),
                         "share_runs_improved": st.fmean(best[(t, m, s)] > start[t] for t in tasks for s in SEEDS)}
                     for m in METHODS}
    out["pairs"] = {}
    for sc in ("relative_gain", "old_normalized"):
        out["pairs"][sc] = {f"{a} - {b}": paired([tm[sc][a][t] - tm[sc][b][t] for t in tasks])
                            for a, b in (("H_share", "B_chain"), ("H_share", "B_indep"), ("B_chain", "B_indep"),
                                         ("B_chain", "B_oe"))}
    D = {"relative_gain": rel, "old_normalized": old}
    out["noise"] = {sc: {m: {"mean": st.fmean(D[sc][(t, m, 1)] - D[sc][(t, m, 0)] for t in tasks),
                             "sd_tasks": st.pstdev([D[sc][(t, m, 1)] - D[sc][(t, m, 0)] for t in tasks]),
                             "mean_abs": st.fmean(abs(D[sc][(t, m, 1)] - D[sc][(t, m, 0)]) for t in tasks)}
                         for m in METHODS} for sc in D}
    # 2. per-task table
    out["per_task"] = {t: {"start": start[t], "best_over_all": top[t],
                           "runs": {f"{m}_s{s}": {"best": R[(t, m, s)]["best"], "relative_gain": rel[(t, m, s)],
                                                  "last_improved_at": last_improvement(R[(t, m, s)]["curve"], start[t]),
                                                  "n_eval": R[(t, m, s)]["n_eval"]}
                                    for m in METHODS for s in SEEDS}} for t in tasks}
    # 3. stagnation
    out["stagnation"] = {}
    for m in METHODS:
        li = [out["per_task"][t]["runs"][f"{m}_s{s}"]["last_improved_at"] for t in tasks for s in SEEDS]
        out["stagnation"][m] = {"no_improvement_after_25": st.fmean(x <= 25 for x in li),
                                "no_improvement_after_50": st.fmean(x <= 50 for x in li),
                                "median_last_improved_at": st.median(li)}
    # 4. wasted budget, B_chain
    if args.replay:
        msgs = {}
        for f in glob.glob(f"{args.replay}/*.jsonl"):
            for line in open(f):
                r = json.loads(line)
                msgs[(r["task"], r["seed"], r["step"])] = r
        rows, examples = [], []
        for t in tasks:
            for s in SEEDS:
                p = Path(args.runs) / t.replace("/", "__") / f"B_chain_s{s}" / "steps.jsonl"
                seen = {}
                for line in open(p):
                    r = json.loads(line)
                    if r["feasible"]:
                        continue
                    if r["reason"] == "timeout":
                        k = "timeout"
                    elif r["reason"] in ("no_code", "llm_error"):
                        k = r["reason"]
                    else:
                        rp = msgs.get((t, s, r["step"]))
                        k = kind(rp["message"]) if rp and rp["message"] else f"{r['reason']} (no message)"
                    rep = k in seen
                    rows.append({"task": t, "seed": s, "step": r["step"], "kind": k, "repeat": rep,
                                 "first_at": seen.get(k)})
                    if rep and k not in ("timeout",) and len(examples) < 50:
                        examples.append({"task": t, "seed": s, "step": r["step"], "first_at": seen[k],
                                         "message": (msgs.get((t, s, r["step"])) or {}).get("message", "")[:600]})
                    seen.setdefault(k, r["step"])
        n = len(rows)
        out["wasted_budget_B_chain"] = {
            "infeasible": n, "repeats_same_kind": sum(r["repeat"] for r in rows),
            "repeats_excluding_timeouts": sum(r["repeat"] for r in rows if r["kind"] != "timeout"),
            "infeasible_excluding_timeouts": sum(r["kind"] != "timeout" for r in rows),
            "by_task": {t: {"infeasible": sum(r["task"] == t for r in rows),
                            "repeats": sum(r["task"] == t and r["repeat"] for r in rows),
                            "kinds": len({r["kind"] for r in rows if r["task"] == t})} for t in tasks},
            "examples": examples}
    Path(args.out).write_text(json.dumps(out, indent=1, default=str))
    for m, v in out["scores"].items():
        print(m, {k: round(x, 3) for k, x in v.items()})
    for sc, ps in out["pairs"].items():
        for k, v in ps.items():
            print(sc, k, f"{v['mean']:+.3f} [{v['lo90']:+.3f}, {v['hi90']:+.3f}] p10 {v['p10']:+.3f} {v['wtl']}")
    print(json.dumps(out["noise"], indent=0)[:1500])
    print(out["stagnation"])
    if "wasted_budget_B_chain" in out:
        w = out["wasted_budget_B_chain"]
        print({k: w[k] for k in ("infeasible", "repeats_same_kind", "infeasible_excluding_timeouts",
                                 "repeats_excluding_timeouts")})


if __name__ == "__main__":
    main()
