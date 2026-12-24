"""Tables for the NewtonBench pre-check report (part 3) from runs/newton/precheck/runs.jsonl.

    python -m newton.precheck_report runs/newton/precheck [gpu_hours]
"""
from __future__ import annotations

import collections
import itertools
import json
import statistics as stt
import sys
from pathlib import Path

CATS = ["invalid_expression", "no_submission", "few_experiments", "narrow_variable", "confound_not_isolated",
        "own_error_high", "single_hypothesis"]


def mean(x):
    x = list(x)
    return stt.fmean(x) if x else float("nan")


def main():
    d = Path(sys.argv[1])
    gpu_h = float(sys.argv[2]) if len(sys.argv) > 2 else None
    rows = [json.loads(l) for l in open(d / "runs.jsonl")]
    errs = [json.loads(l) for l in open(d / "errors.jsonl")] if (d / "errors.jsonl").exists() else []
    code = [r for r in rows if r["code_assisted"]]
    noin = [r for r in rows if not r["code_assisted"]]
    out = {"n_runs": {"code": len(code), "nointerp": len(noin), "errors": len(errs)}}
    for name, rs in (("code", code), ("nointerp", noin)):
        if not rs:
            continue
        by = lambda key: {k: mean(r["s"] for r in g) for k, g in itertools.groupby(sorted(rs, key=key), key=key)}
        out[name] = {
            "mean_s": mean(r["s"] for r in rs), "share_s0": mean(r["s"] == 0 for r in rs),
            "share_submitted": mean(r["submitted"] for r in rs),
            "per_difficulty": by(lambda r: r["task"].split("/")[1]),
            "per_domain": by(lambda r: r["task"].split("/")[0]),
            "tokens_per_run": mean(r["tokens"]["prompt"] + r["tokens"]["completion"] for r in rs),
            "completion_tokens_per_run": mean(r["tokens"]["completion"] for r in rs),
            "model_calls_per_run": mean(r["model_calls"] for r in rs),
            "agent_tool_calls_per_run": mean(sum(r["tool_calls"]["agent"].values()) for r in rs),
            "experiments_per_run": mean(r["experiments_used"] for r in rs),
            "input_sets_per_run": mean(r["input_sets"] for r in rs),
            "python_calls_per_run": mean(r["python_calls"] for r in rs),
            "wall_s_per_run": mean(r["wall_s"] for r in rs),
            "symptom_share": {c: mean(c in r["categories"] for r in rs) for c in CATS},
            "symptom_share_failed": {c: mean(c in r["categories"] for r in rs if r["s"] < 0.9) for c in CATS},
            "final_modes": collections.Counter(e["final_mode"] for r in rs for e in r["events"]),
        }
    # seed spread vs between-task spread (code runs, 3 seeds)
    per = collections.defaultdict(dict)
    for r in code:
        per[r["task"]][r["seed"]] = r["s"]
    full = {t: v for t, v in per.items() if len(v) >= 2}
    mad = [mean(abs(a - b) for a, b in itertools.combinations(v.values(), 2)) for v in full.values()]
    tmeans = [mean(v.values()) for v in full.values()]
    between = mean(abs(a - b) for a, b in itertools.combinations(tmeans, 2)) if len(tmeans) > 1 else float("nan")
    out["spread"] = {"tasks": len(full), "seed_mad_mean": mean(mad), "between_task_mad_of_means": between,
                     "between_task_sd_of_means": stt.pstdev(tmeans) if len(tmeans) > 1 else float("nan")}
    if gpu_h:
        out["gpu_hours"] = gpu_h
        out["runs_per_gpu_hour"] = len(rows) / gpu_h
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
