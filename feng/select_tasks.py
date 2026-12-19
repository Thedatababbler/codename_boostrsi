"""Part 1 steps 1, 2 and 4 (user plan 2026-12-03): task table, selection, splits.

Task table: category (the paper's five), what the evaluator needs, seconds per evaluation of the starting solution
(median of the 3 runs in runs/feng/start; the first run of a job includes cold-start costs), deterministic (the 3 runs
give the same validity and the same combined_score).

Selection, revised rule (user, 2026-12-03, second message): evaluator runs on CPU or in a Singularity container on
this cluster, median evaluation of the starting solution < 300 s (was 120 s), starting solution feasible in all 3
runs, and either deterministic or varying by less than 1% across the 3 runs ((max - min) / |mean| < 0.01; was:
deterministic only). Noisy-but-kept tasks are marked "noisy": their final candidates (and the start) are scored as the
mean of 3 evaluations when comparing final candidates (feng/final_eval.py); single evaluations guide the search.

Splits: stratified by category, seed SPLIT_SEED. The first selection's assignment (configs/feng_tasks_v1.json) is
kept unchanged. That assignment was made by shuffling each category's tasks with
random.Random(f"{SPLIT_SEED}-{category}") and dealing them to train / heldout / test in rotation, the rotation running
on across categories in a fixed order. Newly selected tasks are added by the same rule: shuffled per category with
random.Random(f"{SPLIT_SEED}-{category}-added") and dealt on, continuing the same rotation from where the first
assignment ended.

    python -m feng.select_tasks --start runs/feng/start --out configs/feng_tasks.json
"""
from __future__ import annotations

import argparse
import json
import random
import statistics as st
from pathlib import Path

from feng import bench

SPLIT_SEED = 20261203
CAT_ORDER = ["computing_quantum", "operations_research", "robotics_control_energy", "optics_communication",
             "physical_engineering"]
NEEDS = {
    "KernelEngineering/FlashAttention": "GPU (CUDA/Triton kernel timing)",
    "KernelEngineering/MLA": "GPU (CUDA/Triton kernel timing)",
    "KernelEngineering/TriMul": "GPU (CUDA/Triton kernel timing)",
    "Aerodynamics/CarAerodynamicsSensing": "GPU + PhySense data/checkpoint (public)",
    "EngDesign": "container: Docker image built from the benchmark's Dockerfile (webots base); README asks for a "
                 "Docker Hub login",
    "Astrodynamics/MannedLunarLanding": "special software: GNU Octave (run here from a Singularity image)",
    "ComputerSystems/MallocLab": "CPU + WebAssembly toolchain (wasi-sdk, wasmtime; benchmark setup script)",
    "SingleCellAnalysis/predict_modality": "CPU + OpenProblems data download (public S3)",
    "SustainableDataCenterControl/hand_written_control": "CPU + dc-rl checkout (public GitHub)",
    "ReactionOptimisation/snar_multiobjective": "CPU (Summit emulator, python 3.9 env)",
    "ReactionOptimisation/mit_case1_mixed": "CPU (Summit emulator, python 3.9 env)",
    "ReactionOptimisation/reizman_suzuki_pareto": "CPU (Summit emulator, python 3.9 env)",
    "Cryptographic/AES-128": "CPU (C++ build, OpenSSL check)",
    "Cryptographic/SHA-256": "CPU (C++ build, OpenSSL check)",
    "Cryptographic/SHA3-256": "CPU (C++ build, OpenSSL check)",
}
LIMIT_S = 300.0
NOISE_REL = 0.01
PREVIOUS = "configs/feng_tasks_v1.json"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    rows = []
    for t in bench.v1_tasks():
        if not t["in_paper"]:
            continue
        f = Path(args.start) / (t["id"].replace("/", "_") + ".jsonl")
        runs = [json.loads(x) for x in open(f)] if f.exists() else []
        runs = [r for r in runs if r.get("rep", -1) >= 0]
        need = NEEDS.get(t["id"], "CPU")
        row = {"task": t["id"], "category": t["category"], "needs": need, "timeout_s": t["timeout"],
               "n_runs": len(runs)}
        if runs:
            secs = [r["seconds"] for r in runs if r.get("seconds") is not None]
            row["seconds"] = [round(s, 1) for s in secs]
            row["seconds_median"] = round(st.median(secs), 1) if secs else None
            row["valid"] = [r.get("valid") for r in runs]
            row["score"] = [r.get("combined_score") for r in runs]
            row["deterministic"] = len({r.get("valid") for r in runs}) == 1 and len({r.get("combined_score")
                                                                                   for r in runs}) == 1
            sc = [r.get("combined_score") for r in runs if r.get("valid") == 1.0]
            row["rel_spread"] = ((max(sc) - min(sc)) / abs(st.fmean(sc))) if len(sc) == len(runs) and st.fmean(sc) \
                else None
            row["start_mean"] = st.fmean(sc) if sc else None
            row["error"] = next((r.get("error") for r in runs if r.get("error")), None)
        reasons = []
        if need.startswith("GPU"):
            reasons.append("needs a GPU")
        if need.startswith("container"):
            reasons.append("needs a Docker image (no Docker here; Singularity cannot build from the Dockerfile; "
                           "Docker Hub login asked)")
        if not runs:
            reasons.append("not measured")
        else:
            if not all(v == 1.0 for v in row["valid"]):
                reasons.append("starting solution not feasible in every run"
                               + (f" ({row['error'][:80]})" if row.get("error") else ""))
            if row["seconds_median"] is not None and row["seconds_median"] >= LIMIT_S:
                reasons.append(f"evaluation {row['seconds_median']:.0f} s >= {LIMIT_S:.0f} s")
            if not row["deterministic"]:
                if row["rel_spread"] is None or row["rel_spread"] >= NOISE_REL:
                    sp = "n/a" if row["rel_spread"] is None else f"{100 * row['rel_spread']:.1f}%"
                    reasons.append(f"varies across the 3 runs by {sp} (>= 1%; no seed controls it)")
        row["noisy"] = bool(runs) and not row.get("deterministic", True) and not reasons
        row["selected"] = not reasons
        row["excluded_because"] = reasons
        rows.append(row)
    sel = [r for r in rows if r["selected"]]
    names = ["train", "heldout", "test"]
    prev = json.load(open(PREVIOUS))
    splits = {k: list(v) for k, v in prev["splits"].items()}
    assigned = {t for v in splits.values() for t in v}
    k = len(assigned)
    added = {n: [] for n in names}
    for c in CAT_ORDER:
        ts = sorted(r["task"] for r in sel if r["category"] == c and r["task"] not in assigned)
        random.Random(f"{SPLIT_SEED}-{c}-added").shuffle(ts)
        for t in ts:
            splits[names[k % 3]].append(t)
            added[names[k % 3]].append(t)
            k += 1
    dropped = sorted(assigned - {r["task"] for r in sel})
    assert not dropped, dropped
    out = {"split_seed": SPLIT_SEED, "rule": f"CPU or Singularity, median start evaluation < {LIMIT_S:.0f} s, "
                                              "feasible start, deterministic or < 1% spread over 3 runs",
           "tasks": rows, "selected": [r["task"] for r in sel], "noisy": [r["task"] for r in sel if r["noisy"]],
           "splits": splits, "added_in_revision": added, "previous": PREVIOUS}
    Path(args.out).write_text(json.dumps(out, indent=1))
    for r in rows:
        print(f"{r['task'][:46]:46s} {r['category'][:12]:12s} {str(r.get('seconds_median')):>7s} "
              f"det={str(r.get('deterministic'))[:1]} spread={r.get('rel_spread') or 0:.4f} sel={str(r['selected'])[:1]} {'; '.join(r['excluded_because'])[:90]}")
    print({k: len(v) for k, v in splits.items()})
    for c in CAT_ORDER:
        print(c, {k: sum(1 for t in v if next(r for r in rows if r['task'] == t)['category'] == c)
                  for k, v in splits.items()})
    print('added', json.dumps(added, indent=1))
    print('noisy', out['noisy'])


if __name__ == "__main__":
    main()
