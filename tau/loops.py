"""Step-limit endings of a run: which are goodbye loops, and which of those had the correct final DB.

A conversation that hit the step limit is a *goodbye loop* when its last WINDOW messages contain no tool call and
at least FRACTION of them are farewells (regex below) - i.e. the task talk is over and the agent and the simulator
only trade goodbyes until max_steps (the simulator never sends ###STOP###). The final DB is re-checked with tau2's
own EnvironmentEvaluator on the saved trajectory (the official evaluator gives 0 to any max_steps ending before
looking at the DB). Also lists conversations that did end by a stop but only after a long farewell stretch.

    python -m tau.loops --run runs/tau_retail/b0_simthink_on [--method B0] [--out loops.json]
"""
from __future__ import annotations

import argparse
import json
import re

from tau import run as tr  # noqa: F401  (sets env vars, sys.path)

FAREWELL = re.compile(r"\b(bye|goodbye|farewell|take care|you too|have an? (\w+ )?(day|one|evening|week)|"
                      r"you'?re (very |most )?welcome|thank(s| you)|glad (i|to|we)|happy to help|appreciate|"
                      r"cheers|all set|anything else)\b", re.I)
WINDOW, FRACTION, STRETCH = 20, 0.75, 20


def farewell_tail(msgs) -> int:
    """Number of trailing text messages (no tool calls) that are farewells."""
    n = 0
    for m in reversed(msgs):
        if getattr(m, "role", None) == "tool" or getattr(m, "tool_calls", None):
            break
        if FAREWELL.search(m.content or "") or "###STOP###" in (m.content or ""):
            n += 1
        else:
            break
    return n


def is_goodbye_loop(msgs) -> bool:
    tail = [m for m in msgs[-WINDOW:]]
    if len(tail) < WINDOW or any(getattr(m, "role", None) == "tool" or getattr(m, "tool_calls", None) for m in tail):
        return False
    return sum(bool(FAREWELL.search(m.content or "")) for m in tail) >= FRACTION * WINDOW


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--method", default="B0")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    from pathlib import Path

    from tau2.data_model.simulation import SimulationRun
    from tau2.evaluator.evaluator_env import EnvironmentEvaluator
    from tau2.registry import registry

    run = Path(args.run)
    tasks = {t.id: t for t in registry.get_tasks_loader("retail")(None)}
    rows = [json.loads(x) for x in open(run / "checkpoint.jsonl")]
    rows = [r for r in rows if r["method"] == args.method]
    limit, loops, long_stops = [], [], []
    for r in sorted(rows, key=lambda r: (int(r["task"]), r["trial"])):
        p = run / "sims" / args.method / f"{r['task']}_{r['trial']}.json"
        if not p.exists():
            continue
        sim = SimulationRun.model_validate_json(p.read_text())
        msgs = sim.messages
        if r["termination"] in tr.LIMIT_REASONS:
            ri = EnvironmentEvaluator.calculate_reward(registry.get_env_constructor("retail"), tasks[r["task"]],
                                                       msgs, solo_mode=False)
            d = {"task": r["task"], "trial": r["trial"], "termination": r["termination"],
                 "goodbye_loop": is_goodbye_loop(msgs), "farewell_tail": farewell_tail(msgs),
                 "db_correct": bool(ri.db_check and ri.db_check.db_match)}
            limit.append(d)
            if d["goodbye_loop"]:
                loops.append(d)
        elif farewell_tail(msgs[:-1]) >= STRETCH:
            long_stops.append({"task": r["task"], "trial": r["trial"], "termination": r["termination"],
                               "farewell_tail": farewell_tail(msgs[:-1])})
    res = {"run": str(run), "method": args.method, "conversations": len(rows), "step_limit": len(limit),
           "goodbye_loops": len(loops), "goodbye_loops_db_correct": sum(d["db_correct"] for d in loops),
           "step_limit_rows": limit, "stopped_after_long_farewell": long_stops,
           "rule": {"window": WINDOW, "fraction": FRACTION, "stretch": STRETCH, "regex": FAREWELL.pattern}}
    print(json.dumps({k: v for k, v in res.items() if k != "rule"}, indent=1))
    if args.out:
        json.dump(res, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
