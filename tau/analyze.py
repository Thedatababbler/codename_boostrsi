"""Tables for the tau2 pre-check from <run>/checkpoint.jsonl (+ <run>/scores.jsonl from tau.score if present).

reward per conversation: 'official' = tau.score's reward (DB x NL judge; None while the judge is pending);
'db' = the DB check alone (known for every conversation; equals official on tasks whose basis is DB only).
Per task the value is the mean over its trials; paired differences are over tasks (percentile bootstrap,
two-sided 90% interval and one-sided 10th percentile, 4000 resamples, seed 0).

    python -m tau.analyze --run runs/tau_retail/precheck [--run runs/tau_retail/b0 ...] --gpu-hours X
"""
from __future__ import annotations

import argparse
import json
import random
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path

from tau.run import category

CATS = ["success", "wrong_final_db", "limit_reached", "malformed_tool_call", "other"]


def load(runs):
    rows = {}
    for d in runs:
        d = Path(d)
        sc = {}
        if (d / "scores.jsonl").exists():
            for line in open(d / "scores.jsonl"):
                x = json.loads(line)
                sc[(x["method"], x["task"], x["trial"])] = x
        for line in open(d / "checkpoint.jsonl"):
            r = json.loads(line)
            k = (r["method"], r["task"], r["trial"])
            s = sc.get(k)
            r["official"] = (s["reward"] if s else (r["db_reward"] if not r["needs_nl"] else None))
            rows[k] = r
    return rows


def boot(d, n=4000, seed=0):
    rng = random.Random(seed)
    m = len(d)
    ms = sorted(sum(d[rng.randrange(m)] for _ in range(m)) / m for _ in range(n))
    return ms[int(0.05 * n)], ms[int(0.95 * n) - 1], ms[int(0.10 * n)]


def per_task(rows, method, key):
    by = defaultdict(list)
    for (m, t, k), r in rows.items():
        if m == method:
            by[t].append(r[key])
    return by


def metrics(rows, method, key):
    rs = [r for (m, _, _), r in rows.items() if m == method]
    by = per_task(rows, method, key)
    pending = any(v is None for vs in by.values() for v in vs)
    out = {"n_conv": len(rs), "n_tasks": len(by), "pending": pending}
    if not pending:
        out["success"] = st.fmean(st.fmean(v) for v in by.values())
        out["solved_all_trials"] = st.fmean(all(x >= 1 for x in v) for v in by.values())
    for f in ("agent_tokens", "user_tokens", "agent_completion_tokens", "agent_calls", "user_calls", "tool_calls",
              "turns", "messages", "truncated"):
        out[f] = st.fmean(r[f] for r in rs)
    cats = Counter(category(r, r[key] if r[key] is not None else r["db_reward"]) for r in rs)
    out["endings"] = {c: cats.get(c, 0) for c in CATS}
    out["malformed_any"] = sum(r["malformed_any"] for r in rs)
    out["exceptions"] = sum(r["error"] is not None for r in rs)
    return out


def paired(rows, a, b, key):
    A, B = per_task(rows, a, key), per_task(rows, b, key)
    ts = sorted(set(A) & set(B), key=int)
    if any(v is None for t in ts for v in A[t] + B[t]):
        return None
    d = [st.fmean(A[t]) - st.fmean(B[t]) for t in ts]
    lo, hi, p10 = boot(d)
    return {"diff": st.fmean(d), "lo": lo, "hi": hi, "p10": p10, "win": sum(x > 1e-12 for x in d),
            "tie": sum(abs(x) <= 1e-12 for x in d), "loss": sum(x < -1e-12 for x in d), "n": len(d)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True)
    ap.add_argument("--gpu-hours", type=float, default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--exclude-tasks", default="", help="comma list of task ids dropped for every method "
                    "(e.g. the B0-simulator-fault tasks)")
    args = ap.parse_args(argv)
    rows = load(args.run)
    excl = {t for t in args.exclude_tasks.split(",") if t}
    if excl:
        rows = {k: r for k, r in rows.items() if k[1] not in excl}
        print(f"excluded tasks: {sorted(excl, key=int)}")
    methods = sorted({m for m, _, _ in rows}, key=lambda m: (m != "B0", m != "B1_vote3", m))
    res = {"metrics": {}, "pairs": {}}
    for key in ("db_reward", "official"):
        res["metrics"][key] = {m: metrics(rows, m, key) for m in methods}
        res["pairs"][key] = {f"{h} - {b}": paired(rows, h, b, key) for h in methods if h.startswith("H")
                             for b in ("B0", "B1_vote3") if b in methods}
    res["subsets"] = {}
    for sub, flag in (("with_nl", True), ("without_nl", False)):
        sr = {k: r for k, r in rows.items() if r["needs_nl"] == flag}
        res["subsets"][sub] = {key: {m: metrics(sr, m, key) for m in methods} for key in ("db_reward", "official")}
        for key in ("db_reward", "official"):
            line = "  ".join(f"{m}={'pend' if x['pending'] else format(x['success'], '.3f')}"
                             for m, x in res["subsets"][sub][key].items())
            print(f"[{sub} n_tasks={len({t for _, t, _ in sr})}] {key}: {line}")
    calls = sum(sum(1 for _ in open(Path(d) / "calls.jsonl")) for d in args.run if (Path(d) / "calls.jsonl").exists())
    res["new_calls"] = calls
    if args.gpu_hours:
        res["gpu_hours"] = args.gpu_hours
        res["calls_per_gpu_hour"] = calls / args.gpu_hours
    for key in ("db_reward", "official"):
        print(f"\n== reward: {key}")
        print(f"{'method':22s} {'succ':>6s} {'all4':>5s} {'agTok':>8s} {'agCalls':>7s} {'usTok':>7s} {'tools':>6s} "
              f"{'turns':>5s}  endings")
        for m, x in res["metrics"][key].items():
            s = "  pend" if x["pending"] else f"{x['success']:6.3f}"
            a = "  pnd" if x["pending"] else f"{x['solved_all_trials']:5.2f}"
            print(f"{m:22s} {s} {a} {x['agent_tokens']:8.0f} {x['agent_calls']:7.1f} {x['user_tokens']:7.0f} "
                  f"{x['tool_calls']:6.1f} {x['turns']:5.1f}  {x['endings']}")
        for k, p in res["pairs"][key].items():
            if p:
                print(f"  {k:32s} {p['diff']:+.3f} [{p['lo']:+.3f}, {p['hi']:+.3f}] p10 {p['p10']:+.3f}  "
                      f"{p['win']}/{p['tie']}/{p['loss']}")
    print("new calls", calls, res.get("calls_per_gpu_hour"))
    if args.out:
        json.dump(res, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
