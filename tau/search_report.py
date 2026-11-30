"""Test tables for the boosting search on tau2 retail (40 test tasks, 4 trials, base trial seeds).

Each seed's final boosting workflow and each ablation (no-stage search) result is mapped to a test run: an empty
hook list is B0 and uses the existing B0 run's conversations as they are; any other workflow uses its run in
runs/tau_retail/search_test (workflows.json there maps names to hook lists). B0, B1 and H4 are the existing runs.

Paired differences are over tasks (per-task mean over trials), percentile bootstrap from tau.analyze (4000
resamples, seed 0): two-sided 90% interval, one-sided 10th percentile, win/tie/loss. Pooled over seeds: per task,
the mean over the 3 seeds of the boosting value minus the comparator's (mean over seeds too for the ablation),
then the same bootstrap over tasks.

    python -m tau.search_report --out runs/tau_retail/search_report [--exclude-tasks 8,41,87]
"""
from __future__ import annotations

import argparse
import json
import statistics as st
from pathlib import Path

from tau.analyze import boot, load, metrics, per_task
from tau.hooks import wf_from_json, wf_key

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "runs" / "tau_retail"
RUNS = [R / "b0_simthink_on_t06", R / "part3_t06_a", R / "part3_t06_b", R / "search_test"]
FIXED = {"B0": "B0", "B1": "B1_vote3", "H4": "H4_policy_arg_check"}
SEEDS = (0, 1, 2)


def final_methods():
    named = json.load(open(R / "search_test" / "workflows.json"))
    by_key = {wf_key(wf_from_json(v)): k for k, v in named.items()}
    out = {}
    for kind, pre in (("boost", "BOOST"), ("global", "ABL")):
        for s in SEEDS:
            res = json.load(open(R / "search" / f"{kind}_s{s}" / "result.json"))
            wf = wf_from_json(res["final_wf"])
            out[f"{pre}_s{s}"] = {"source": "B0" if not wf else by_key[wf_key(wf)], "workflow": res["final"]}
    return out


def task_means(rows, method, key):
    return {t: st.fmean(v) for t, v in per_task(rows, method, key).items()}


def paired_d(d):
    lo, hi, p10 = boot(d)
    return {"diff": st.fmean(d), "lo": lo, "hi": hi, "p10": p10, "win": sum(x > 1e-12 for x in d),
            "tie": sum(abs(x) <= 1e-12 for x in d), "loss": sum(x < -1e-12 for x in d), "n": len(d)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--exclude-tasks", default="")
    args = ap.parse_args(argv)
    rows = load([d for d in RUNS if (d / "checkpoint.jsonl").exists()])
    excl = {t for t in args.exclude_tasks.split(",") if t}
    rows = {k: r for k, r in rows.items() if k[1] not in excl}
    fm = final_methods()
    src = {**FIXED, **{m: v["source"] for m, v in fm.items()}}
    res = {"final_methods": fm, "excluded": sorted(excl, key=int), "metrics": {}, "pairs": {}}
    for key in ("db_reward", "official"):
        res["metrics"][key] = {}
        for m, s in src.items():
            x = metrics(rows, s, key)
            x["source_method"] = s
            res["metrics"][key][m] = x
        T = {m: task_means(rows, s, key) for m, s in src.items()}
        if any(v is None for d in T.values() for v in d.values()):
            res["pairs"][key] = None
            continue
        tasks = sorted(T["B0"], key=int)
        pairs = {}
        for s in SEEDS:
            b = T[f"BOOST_s{s}"]
            for c in ("B0", "H4", "B1", f"ABL_s{s}"):
                pairs[f"BOOST_s{s} - {c}"] = paired_d([b[t] - T[c][t] for t in tasks])
        boost_pool = {t: st.fmean(T[f"BOOST_s{s}"][t] for s in SEEDS) for t in tasks}
        abl_pool = {t: st.fmean(T[f"ABL_s{s}"][t] for s in SEEDS) for t in tasks}
        for c, ref in (("B0", T["B0"]), ("H4", T["H4"]), ("B1", T["B1"]), ("ABL", abl_pool)):
            pairs[f"BOOST_pooled - {c}"] = paired_d([boost_pool[t] - ref[t] for t in tasks])
        res["pairs"][key] = pairs
    json.dump(res, open(args.out, "w"), indent=1)
    for key in ("db_reward", "official"):
        print(f"\n== {key} (excluded {res['excluded']})")
        for m, x in res["metrics"][key].items():
            s = "pend" if x["pending"] else f"{x['success']:.3f} all4 {x['solved_all_trials']:.3f}"
            print(f"{m:9s} <- {x['source_method']:20s} {s}  tok {x['agent_tokens']:8.0f} calls {x['agent_calls']:5.1f}"
                  f"  n_conv {x['n_conv']}")
        for k, p in (res["pairs"][key] or {}).items():
            print(f"  {k:22s} {p['diff']:+.3f} [{p['lo']:+.3f}, {p['hi']:+.3f}] p10 {p['p10']:+.3f} "
                  f"{p['win']}/{p['tie']}/{p['loss']}")


if __name__ == "__main__":
    main()
