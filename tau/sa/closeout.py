"""tau2 close-out (user instruction of 2026-12-22, parts B and C): evaluation only, no search, no acceptance.

Part B, retail test (40 tasks): G0 base, G1 = base + v2 r0, G2 = base + v2 r0 + r1, G3 = v2 final, H4 (hand-written),
GD = final graph of the completed deepseek-1017 stage 1. Seeds: trial_seeds(24) - the first 8 are the seeds of the
earlier test runs (their dialogues are reused from the store / cache), the last 16 are new. All graphs on all 24 seeds.
Part C, airline transfer: the airline tasks NOT among the 20 used before (up to 30), trial_seeds(8), three arms on the
same seeds: the base graph, "playbook entry 3" (pb021) and cand1 of the earlier airline round, graphs as saved then.

Statistics (per pair, tasks paired): mean of per-task differences, two-sided 90% percentile interval and one-sided
10th percentile from 20,000 task-bootstrap resamples, win/tie/loss; on all 24 trials and on the 16 new ones.

    python -m tau.sa.closeout --out runs/tau_sa_luna_a100_v2 --deepseek-graph <path> --api-base ... \
        --user-model openai/gpt-6-luna --tag kvfp8-a100
"""
from __future__ import annotations

import argparse
import json
import random
import statistics as stt
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tau import run as tr  # noqa: E402  (sets TAU2_DATA_DIR and LiteLLM's environment first)
from tau.sa.evaluator import TauEval  # noqa: E402
from tau.sa.run import AIRLINE_SELECT_SEED, H4_AGENT  # noqa: E402

PAIRS = [("G3", "G0"), ("G1", "G0"), ("G3", "G1"), ("GD", "G0"), ("GD", "G3"), ("G3", "H4"), ("GD", "H4"),
         ("H4", "G0")]
N_BOOT = 20000


def paired(a: dict, b: dict, n_boot: int = N_BOOT, seed: int = 0) -> dict:
    ts = sorted(a)
    diffs = [a[t] - b[t] for t in ts]
    n = len(diffs)
    rng = random.Random(seed)
    ms = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return {"mean_diff": stt.fmean(diffs), "ci90": [ms[int(0.05 * n_boot)], ms[int(0.95 * n_boot) - 1]],
            "p10": ms[int(0.10 * n_boot)], "win": sum(x > 0 for x in diffs), "tie": sum(x == 0 for x in diffs),
            "loss": sum(x < 0 for x in diffs), "n_tasks": n}


def per_task(rows, seeds=None) -> dict:
    d: dict = {}
    for r in rows:
        if seeds is None or r["seed"] in seeds:
            d.setdefault(r["task"], []).append(1.0 if r["success"] else 0.0)
    return {t: stt.fmean(v) for t, v in d.items()}


def usage(rows, seeds=None) -> dict:
    rs = [r for r in rows if seeds is None or r["seed"] in seeds]
    n = max(1, len(rs))
    return {"n": len(rs), "success": sum(r["success"] for r in rs) / n,
            "agent_side_tokens_per_conv": sum(r.get("agent_side_tokens") or 0 for r in rs) / n,
            "agent_side_calls_per_conv": sum(r.get("agent_side_calls") or 0 for r in rs) / n,
            "user_tokens_per_conv": sum(r.get("user_tokens") or 0 for r in rs) / n,
            "user_calls_per_conv": sum(r.get("user_calls") or 0 for r in rs) / n,
            "errors": sum(1 for r in rs if r.get("error")),
            "served_user_models": sorted({m for r in rs for m in (r.get("served_user_models") or [])})}


def report(rows: dict, pairs, seed_sets: dict) -> dict:
    out = {}
    for name, seeds in seed_sets.items():
        pt = {k: per_task(v, seeds) for k, v in rows.items()}
        out[name] = {"usage": {k: usage(v, seeds) for k, v in rows.items()},
                     "paired": {f"{a}-{b}": paired(pt[a], pt[b]) for a, b in pairs},
                     "per_task": pt}
    return out


def main(argv=None):
    from sagraph.graph import Graph
    from tau.sa.adapter import TauAdapter
    from tau.sa.graph_agent import base_graph

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="the v2 run directory (its store and stage-1 graphs)")
    ap.add_argument("--deepseek-graph", required=True)
    ap.add_argument("--api-base", required=True)
    ap.add_argument("--cache-dir", default=str(ROOT / "cache" / "tau"))
    ap.add_argument("--tag", default="kvfp8-a100")
    ap.add_argument("--user-model", required=True)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--parts", default="B,C")
    args = ap.parse_args(argv)
    from loguru import logger
    logger.remove()
    logger.add(sys.stderr, level="WARNING")
    out = Path(args.out)
    d = out / "closeout"
    d.mkdir(parents=True, exist_ok=True)
    bases = [b for b in args.api_base.split(",") if b]
    ev = TauEval(out, bases, args.cache_dir, args.tag, user_model=args.user_model, planner_model=args.user_model,
                 workers=args.workers)
    ev.need_endpoint()
    with open(d / "run_config.jsonl", "a") as f:
        f.write(json.dumps({"t": time.time(), "argv": sys.argv, "user_args": ev.user_args,
                            "user_model": ev.user_model, "agent_model": tr.MODEL, "n_servers": len(bases)}) + "\n")
    t0 = time.time()
    parts = set(args.parts.split(","))
    from tau2.registry import registry
    all_air = sorted((t.id for t in registry.get_tasks_loader("airline")(None)), key=int)
    used_air = sorted(random.Random(AIRLINE_SELECT_SEED).sample(all_air, 20), key=int)
    new_air = [t for t in all_air if t not in set(used_air)][:30]
    test = tr.load_split("test")
    ev.assign({"retail": test, "airline": new_air})
    if "B" in parts:
        seeds24 = tr.trial_seeds(24)
        assert seeds24[:8] == tr.trial_seeds(8)
        new16 = seeds24[8:]
        graphs = {"G0": base_graph(),
                  "G1": Graph.load(out / "stage1" / "graph_after_r0.json"),
                  "G2": Graph.load(out / "stage1" / "graph_after_r1.json"),
                  "G3": Graph.load(out / "stage1" / "graph_final.json"),
                  "GD": Graph.load(Path(args.deepseek_graph))}
        for k, g in graphs.items():
            g.save(d / f"graph_{k}.json")
        probe = TauAdapter(ev, "retail", "closeout_test", test, seeds24, d / "_test", None, weighted=False)
        agents, rows = {"H4": H4_AGENT}, {}
        for k in ("G0", "G3", "G1", "G2", "GD"):
            print(f"part B: {k} on {len(test)} test tasks x {len(seeds24)} seeds", flush=True)
            agents[k], rows[k] = probe.run_graph(graphs[k], test, seeds24)
        print("part B: H4", flush=True)
        us = probe.ordered_units(H4_AGENT, test, seeds24)
        r = ev.run(us)
        rows["H4"] = [r[u] for u in us]
        rep = report(rows, PAIRS, {"all24": set(seeds24), "new16": set(new16), "old8": set(seeds24[:8])})
        s = {"test_tasks": test, "seeds24": seeds24, "new16": new16, "agents": agents, **rep,
             "graph_text": {k: g.text() for k, g in graphs.items()}}
        json.dump(s, open(d / "partB_summary.json", "w"), indent=1, default=str)
        print(json.dumps({k: {p: (round(v["mean_diff"], 4), round(v["p10"], 4)) for p, v in rep[k]["paired"].items()}
                          for k in ("all24", "new16")}), flush=True)
    if "C" in parts:
        seeds8 = tr.trial_seeds(8)
        src = out / "stage3" / "airline" / "round0"
        graphs = {"base": Graph.load(src / "graph_control.json"), "pb021": Graph.load(src / "graph_playbook3.json"),
                  "cand1": Graph.load(src / "graph_cand1.json")}
        probe = TauAdapter(ev, "airline", "closeout_airline", new_air, seeds8, d / "_airline", None, weighted=False)
        agents, rows = {}, {}
        for k, g in graphs.items():
            print(f"part C: {k} on {len(new_air)} airline tasks x {len(seeds8)} seeds", flush=True)
            agents[k], rows[k] = probe.run_graph(g, new_air, seeds8)
        rep = report(rows, [("pb021", "base"), ("cand1", "base")], {"all8": set(seeds8)})
        s = {"airline_tasks": new_air, "excluded_used_before": used_air, "seeds": seeds8, "agents": agents, **rep,
             "graph_text": {k: g.text() for k, g in graphs.items()}}
        json.dump(s, open(d / "partC_summary.json", "w"), indent=1, default=str)
        print(json.dumps({p: (round(v["mean_diff"], 4), round(v["p10"], 4)) for p, v in rep["all8"]["paired"].items()}),
              flush=True)
    print(f"closeout done in {(time.time() - t0) / 60:.1f} min; new conversations {ev.n_new}; new local calls "
          f"{ev.lc.new_calls}; external calls {ev.lc.external_calls} ({ev.lc.external_new} new)", flush=True)


if __name__ == "__main__":
    main()
