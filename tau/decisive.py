"""Decisive check on tau2 retail (user plan 2026-12-03): simulator on deepseek-v4-flash, agent local Qwen3-14B,
train + heldout (60 tasks) x 8 trial seeds (trial_seeds(8)), B0 / arg_check alone / H1 / H4, DB-only reward.

For each method minus B0 at the first k = 4 and 8 trials: mean paired per-task difference, SD across tasks,
two-sided 90% percentile interval, one-sided 10th percentile (tau.analyze.boot: 4000 resamples, seed 0), W/T/L.
B0 noise reference: trials 4-7 minus trials 0-3, the same statistics.
Decision rule fixed by the user beforehand: keep tau2 retail only if some method has diff >= 0.03 and p10 > 0 at
8 trials AND the B0 split-half 90% interval contains 0.

    python -m tau.decisive --run runs/tau_retail/decisive_dsv4_60x8 --out .../decisive.json
"""
from __future__ import annotations

import argparse
import json
import statistics as st
from collections import defaultdict
from pathlib import Path

import numpy as np

from tau.analyze import boot

METHODS = {"B0": "B0", "arg_check": "H3_arg_check", "H1": "H1_policy_check", "H4": "H4_policy_arg_check"}


def stats(d):
    lo, hi, p10 = boot(list(d))
    return {"mean": float(st.fmean(d)), "sd_tasks": float(st.pstdev(d)), "lo90": lo, "hi90": hi, "p10": p10,
            "wtl": [int(sum(x > 1e-12 for x in d)), int(sum(abs(x) <= 1e-12 for x in d)),
                    int(sum(x < -1e-12 for x in d))]}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    run = Path(args.run)
    rows = [json.loads(line) for line in open(run / "checkpoint.jsonl")]
    R = defaultdict(dict)
    for r in rows:
        R[r["method"]].setdefault(r["task"], {})[r["trial"]] = r["db_reward"]
    tasks = sorted(R["B0"], key=int)
    T = max(len(v) for v in R["B0"].values())
    A = {k: np.array([[R[m][t][j] for j in range(T)] for t in tasks]) for k, m in METHODS.items()}
    res = {"n_tasks": len(tasks), "n_trials": T, "success": {}, "pairs": {}, "b0_noise": {}, "per_conv": {},
           "crashes": {}, "simulator": {}}
    for k, m in METHODS.items():
        rs = [r for r in rows if r["method"] == m]
        res["success"][k] = {f"@{n}": float(A[k][:, :n].mean()) for n in (4, 8)}
        res["per_conv"][k] = {f: float(st.fmean(r[f] for r in rs)) for f in
                              ("agent_tokens", "user_tokens", "agent_calls", "user_calls", "turns")}
        res["crashes"][k] = sum(bool(r["error"]) for r in rs)
    for h in ("arg_check", "H1", "H4"):
        for n in (4, 8):
            res["pairs"][f"{h}-B0@{n}"] = stats(A[h][:, :n].mean(1) - A["B0"][:, :n].mean(1))
    res["b0_noise"]["halves@4"] = stats(A["B0"][:, 4:8].mean(1) - A["B0"][:, :4].mean(1))
    # simulator use over all conversations (incl. ones served from the cache)
    res["simulator"]["all_conversations"] = {"calls": sum(r["user_calls"] for r in rows),
                                             "tokens": sum(r["user_tokens"] for r in rows)}
    # calls actually sent to the proxy in this run (not cache hits): external_new in the driver log
    p8 = [res["pairs"][f"{h}-B0@8"] for h in ("arg_check", "H1", "H4")]
    nz = res["b0_noise"]["halves@4"]
    res["decision"] = {"some_method_ge_0.03_and_p10_gt_0_at_8": bool(any(p["mean"] >= 0.03 and p["p10"] > 0 for p in p8)),
                       "b0_split_half_interval_contains_0": bool(nz["lo90"] <= 0 <= nz["hi90"])}
    res["decision"]["keep_tau2"] = bool(all(res["decision"].values()))
    res["b0_trial0_failures"] = [t for i, t in enumerate(tasks) if A["B0"][i, 0] < 1]
    json.dump(res, open(args.out, "w"), indent=1)
    print(json.dumps({k: res[k] for k in ("success", "per_conv", "crashes", "simulator", "decision")}, indent=1))
    for k, v in {**res["pairs"], **res["b0_noise"]}.items():
        print(f"{k:16s} {v['mean']:+.3f} sd {v['sd_tasks']:.3f} [{v['lo90']:+.3f}, {v['hi90']:+.3f}] "
              f"p10 {v['p10']:+.3f} {v['wtl']}")
    print("B0 trial-0 failures:", res["b0_trial0_failures"])


if __name__ == "__main__":
    main()
