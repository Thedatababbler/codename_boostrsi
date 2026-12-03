"""Part C (user plan 2026-12-03, cache only): does a hook workflow's conversation differ from B0's on the same task
and trial seed, and where does it first differ?

Input: a cache-only replay (tau/run.py --cache-only --seeds ...) of B0 and hook workflows on the same tasks and seeds,
so sims/<method>/<task>_<trial>.json exist for both. Two trajectories are compared message by message (role, text,
tool calls with arguments, tool results). The first diverging message is reported as an agent-turn index (number of
assistant messages before it, the greeting counted as turn 0) and by kind (agent text / agent tool call / user /
tool result). Hook firings (key, changed) come from the replay's checkpoint events.

    python -m tau.hook_divergence --run runs/tau_retail/partC_replay/base --out .../divergence.json
"""
from __future__ import annotations

import argparse
import json
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path


def norm(m: dict):
    tc = [(t["name"], json.dumps(t.get("arguments"), sort_keys=True)) for t in (m.get("tool_calls") or [])]
    return (m["role"], (m.get("content") or "").strip(), tuple(tc))


def kind(m: dict) -> str:
    if m["role"] == "assistant":
        return "agent_tool_call" if m.get("tool_calls") else "agent_text"
    return {"user": "user", "tool": "tool_result"}.get(m["role"], m["role"])


def first_diff(a: list, b: list):
    for i in range(min(len(a), len(b))):
        if norm(a[i]) != norm(b[i]):
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    run = Path(args.run)
    rows = {(r["method"], r["task"], r["trial"]): r for r in map(json.loads, open(run / "checkpoint.jsonl"))}
    methods = sorted({m for m, _, _ in rows} - {"B0"})
    res = {}
    for m in methods:
        n = same = 0
        turn, kinds, outcome = [], Counter(), Counter()
        fired_conv = fired_same = 0
        per = []
        for (mm, t, k), r in rows.items():
            if mm != m:
                continue
            b = rows[("B0", t, k)]
            sa = json.loads((run / "sims" / m / f"{t}_{k}.json").read_text())["messages"]
            sb = json.loads((run / "sims" / "B0" / f"{t}_{k}.json").read_text())["messages"]
            i = first_diff(sa, sb)
            n += 1
            hooks = [e for e in r["events"] if e.get("kind") == "hook"]
            if hooks:
                fired_conv += 1
            if i is None:
                same += 1
                fired_same += bool(hooks)
            else:
                turn.append(sum(1 for x in sa[:i] if x["role"] == "assistant"))
                kinds[kind(sa[i]) if i < len(sa) else "ended_earlier"] += 1
            outcome[(b["db_reward"] >= 1, r["db_reward"] >= 1)] += 1
            per.append({"task": t, "trial": k, "first_diff_msg": i, "n_msgs": [len(sa), len(sb)],
                        "b0": b["db_reward"], "wf": r["db_reward"], "hook_firings": len(hooks),
                        "hook_changed": sum(bool(e.get("changed")) for e in hooks)})
        res[m] = {"n_conv": n, "identical_to_b0": same, "fired_conv": fired_conv, "fired_but_identical": fired_same,
                  "first_diff_agent_turn_median": st.median(turn) if turn else None,
                  "first_diff_agent_turn_hist": dict(sorted(Counter(turn).items())),
                  "first_diff_kind": dict(kinds),
                  "outcome_b0_vs_wf": {f"b0={'S' if a else 'F'} wf={'S' if b else 'F'}": c
                                       for (a, b), c in sorted(outcome.items())},
                  "success": [st.fmean(rows[("B0", p["task"], p["trial"])]["db_reward"] for p in per),
                              st.fmean(p["wf"] for p in per)],
                  "per_conv": per}
        x = res[m]
        print(f"{m:24s} n {n} identical {same} fired {fired_conv} (fired&identical {fired_same}) "
              f"median first-diff turn {x['first_diff_agent_turn_median']} kinds {dict(kinds)} "
              f"succ B0/wf {x['success'][0]:.3f}/{x['success'][1]:.3f} {x['outcome_b0_vs_wf']}")
    json.dump(res, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
