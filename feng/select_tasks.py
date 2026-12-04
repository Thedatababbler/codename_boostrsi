"""Part 1 steps 1, 2 and 4 (user plan 2026-12-03): task table, selection, splits.

Task table: category (the paper's five), what the evaluator needs, seconds per evaluation of the starting solution
(median of the 3 runs in runs/feng/start; the first run of a job includes cold-start costs), deterministic (the 3 runs
give the same validity and the same combined_score).

Selection (user's rule): evaluator runs on CPU or in a Singularity container on this cluster, median evaluation
< 120 s, starting solution feasible, deterministic (or seed-controllable: none of the non-deterministic evaluators
here takes a seed - their scores depend on measured run time or are already seeded and still vary).

Splits: stratified by category, equal thirds overall. Seed SPLIT_SEED. Within each category the tasks are shuffled
with random.Random(f"{SPLIT_SEED}-{category}") and dealt to train / heldout / test in rotation; the rotation continues
across categories (categories in a fixed order), so the three splits differ in size by at most one.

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
LIMIT_S = 120.0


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
                reasons.append("not deterministic (score varies across the 3 runs; no seed controls it)")
        row["selected"] = not reasons
        row["excluded_because"] = reasons
        rows.append(row)
    sel = [r for r in rows if r["selected"]]
    splits = {"train": [], "heldout": [], "test": []}
    names = ["train", "heldout", "test"]
    k = 0
    for c in CAT_ORDER:
        ts = sorted(r["task"] for r in sel if r["category"] == c)
        random.Random(f"{SPLIT_SEED}-{c}").shuffle(ts)
        for t in ts:
            splits[names[k % 3]].append(t)
            k += 1
    out = {"split_seed": SPLIT_SEED, "rule": f"CPU or Singularity, median start evaluation < {LIMIT_S:.0f} s, "
                                              "feasible start, deterministic", "tasks": rows,
           "selected": [r["task"] for r in sel], "splits": splits}
    Path(args.out).write_text(json.dumps(out, indent=1))
    for r in rows:
        print(f"{r['task'][:46]:46s} {r['category'][:12]:12s} {str(r.get('seconds_median')):>7s} "
              f"det={str(r.get('deterministic'))[:1]} sel={str(r['selected'])[:1]} {'; '.join(r['excluded_because'])[:90]}")
    print({k: len(v) for k, v in splits.items()})
    for c in CAT_ORDER:
        print(c, {k: sum(1 for t in v if next(r for r in rows if r['task'] == t)['category'] == c)
                  for k, v in splits.items()})
    print(json.dumps(splits, indent=1))


if __name__ == "__main__":
    main()
