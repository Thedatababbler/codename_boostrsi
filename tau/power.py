"""Positive control on the 30 heldout tasks (user plan 2026-12-03, Part B): B0, H1, H4 with 16 trials, same trial seeds.

DB-only reward. For H - B0 at the first k = 4, 8, 12, 16 trials: mean paired per-task difference, SD across tasks,
two-sided 90% percentile interval and one-sided 10th percentile (tau.analyze.boot, 4000 resamples, seed 0).
B0 noise: disjoint halves of B0's trials (0-3 vs 4-7; 0-7 vs 8-15), the same statistics.

Gate power (inferred): the search's gate is "one-sided 10th percentile of the paired per-task heldout gain > 0"
(tau.search.p10: 2000 resamples, random.Random(0), 30 tasks). For n trials per task: R outer draws, each resamples
30 tasks with replacement and, per task, n trial indices with replacement from the 16 (the same indices for both
methods: trials are paired by seed); the per-task gain is the difference of the means over those trials; the gate
is applied exactly as in tau.search (same bootstrap index pattern). Power = share of draws that pass.

    python -m tau.power --run runs/tau_retail/posctl_heldout16 --out runs/tau_retail/posctl_heldout16/power.json
"""
from __future__ import annotations

import argparse
import json
import random
import statistics as st
from collections import defaultdict
from pathlib import Path

import numpy as np

from tau.analyze import boot

METHODS = {"B0": "B0", "H1": "H1_policy_check", "H4": "H4_policy_arg_check"}
N_BOOT, ALPHA = 2000, 0.10


def gate_index(n_tasks: int) -> np.ndarray:
    rng = random.Random(0)                       # the same index pattern as tau.search.p10
    return np.array([[rng.randrange(n_tasks) for _ in range(n_tasks)] for _ in range(N_BOOT)])


def gate_p10(d: np.ndarray, idx: np.ndarray) -> float:
    ms = np.sort(d[idx].mean(axis=1))
    return float(ms[int(ALPHA * N_BOOT)])


def stats(d):
    lo, hi, p10 = boot(list(d))
    return {"mean": float(st.fmean(d)), "sd_tasks": float(st.pstdev(d)), "lo90": lo, "hi90": hi, "p10": p10,
            "wtl": [int(sum(x > 1e-12 for x in d)), int(sum(abs(x) <= 1e-12 for x in d)), int(sum(x < -1e-12 for x in d))]}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=2000)
    args = ap.parse_args(argv)
    R = defaultdict(dict)                         # method -> task -> trial -> reward
    for line in open(Path(args.run) / "checkpoint.jsonl"):
        r = json.loads(line)
        R[r["method"]].setdefault(r["task"], {})[r["trial"]] = r["db_reward"]
    tasks = sorted(R["B0"], key=int)
    T = len(next(iter(R["B0"].values())))
    A = {k: np.array([[R[m][t][j] for j in range(T)] for t in tasks]) for k, m in METHODS.items()}
    res = {"n_tasks": len(tasks), "n_trials": T, "success": {k: float(v.mean()) for k, v in A.items()},
           "pairs": {}, "b0_noise": {}, "power": {}}
    for h in ("H1", "H4"):
        for k in (4, 8, 12, 16):
            d = A[h][:, :k].mean(1) - A["B0"][:, :k].mean(1)
            res["pairs"][f"{h}-B0@{k}"] = stats(d)
    for k in (4, 8):
        d = A["B0"][:, k:2 * k].mean(1) - A["B0"][:, :k].mean(1)
        res["b0_noise"][f"halves@{k}"] = stats(d)
    idx = gate_index(len(tasks))
    rng = np.random.default_rng(0)
    for h in ("H1", "H4"):
        D = A[h] - A["B0"]                        # task x trial, paired by seed
        res["power"][h] = {}
        for n in (4, 8, 12, 16, 24, 32, 48, 64):
            ok = 0
            for _ in range(args.reps):
                ts = rng.integers(0, len(tasks), len(tasks))
                tr = rng.integers(0, T, (len(tasks), n))
                d = D[ts[:, None], tr].mean(1)
                ok += gate_p10(d, idx) > 0
            res["power"][h][n] = ok / args.reps
    json.dump(res, open(args.out, "w"), indent=1)
    print(json.dumps(res["success"]))
    for k, v in {**res["pairs"], **res["b0_noise"]}.items():
        print(f"{k:12s} {v['mean']:+.3f} sd {v['sd_tasks']:.3f} [{v['lo90']:+.3f}, {v['hi90']:+.3f}] p10 {v['p10']:+.3f}"
              f" {v['wtl']}")
    for h, p in res["power"].items():
        print(h, "gate pass rate by trials:", p)


if __name__ == "__main__":
    main()
