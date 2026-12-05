"""Salvage estimate for the T16 search (user, 2026-12-05): which saved conversations used only the
deepseek-v4-flash-0731 simulator, and the candidate-vs-current heldout comparison restricted to those.

Phase `replay` (no model calls): every conversation in the search's stores is re-run in cache-only mode (each agent
and simulator call is served from the request cache; a miss raises, nothing is sent anywhere); the model name the
provider reported in each cached simulator response is recorded per conversation, and the replayed DB reward is
checked against the stored one.
Phase `report`: per candidate, conversations kept (all simulator calls 0731), and for each round's heldout gate the
paired per-task gain restricted to (task, seed) pairs where both conversations are 0731-only.

    python -m tau.salvage0731 replay --search runs/tau_retail/search2 --out runs/tau_retail/salvage0731
    python -m tau.salvage0731 report --search runs/tau_retail/search2 --out runs/tau_retail/salvage0731
"""
from __future__ import annotations

import argparse
import json
import random
import statistics as st
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tau import llm as tl
from tau import run as tr
from tau.search import load_splits, p10
from tau.search2 import SEEDS8, SEEDS_EXT

V0731 = "deepseek-v4-flash-0731"
USER_MODEL = "openai/deepseek-v4-flash"
MODES = ("boost_s0", "boost_s1", "global_s0", "global_s1")


def workflows(search: Path) -> dict:
    from tau.hooks import register_workflow, wf_from_json
    names = {(): "llm_agent"}
    for m in MODES:
        f = search / m / "candidates.jsonl"
        if f.exists():
            for l in open(f):
                wf = wf_from_json(json.loads(l)["workflow"])
                names[wf] = register_workflow(wf)
    return names


def replay(args):
    from tau2.data_model.simulation import TextRunConfig
    from tau2.evaluator.evaluator import EvaluationType
    from tau2.registry import registry
    from tau2.runner.build import build_text_orchestrator
    from tau2.runner.simulation import run_simulation

    from tau.agents import register

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    lc = tl.install(tl.LocalCompletion(args.cache_dir, [], "kvfp8-h200", cache_only=True,
                                       external_models=frozenset({USER_MODEL})))
    lc.external_kwargs = {}
    register("retail")
    tasks = {t.id: t for t in registry.get_tasks_loader("retail")(None)}
    sp = load_splits()
    lc.assign(sp["train"] + sp["heldout"])
    workflows(Path(args.search))
    rows = {}
    for m in MODES:
        f = Path(args.search) / m / "evals.jsonl"
        if f.exists():
            for l in open(f):
                r = json.loads(l)
                rows.setdefault((r["agent"], r["task"], r["seed"]), r)
    done = set()
    res_f = out / "served.jsonl"
    if res_f.exists():
        for l in open(res_f):
            r = json.loads(l)
            done.add((r["agent"], r["task"], r["seed"]))
    lock = threading.Lock()
    fh = open(res_f, "a")

    def one(k):
        agent, tid, seed = k
        cfg = TextRunConfig(domain="retail", agent=agent, llm_agent=tr.MODEL, llm_args_agent=tr.AGENT_ARGS,
                            user="user_simulator", llm_user=USER_MODEL, llm_args_user=tr.EXT_USER_ARGS, max_steps=200,
                            max_errors=10, seed=seed, num_trials=1)
        err = None
        with tl.conversation(tid) as meter:
            sim = None
            try:
                sim = run_simulation(build_text_orchestrator(cfg, tasks[tid], seed=seed),
                                     evaluation_type=EvaluationType.ENV)
            except LookupError as e:          # cache miss: cannot be replayed without a model call
                err = f"cache miss: {e}"
            except Exception as e:  # noqa: BLE001 - crashed conversations crash again the same way
                err = f"{type(e).__name__}: {str(e)[:200]}"
            served = Counter(c.get("served") for c in meter.calls if c.get("role") == "user" and c.get("external"))
            misses = sum(1 for c in meter.calls if not c.get("hit"))
        rew = None
        if sim is not None and sim.reward_info is not None:
            rew = sim.reward_info.reward
        rec = {"agent": agent, "task": tid, "seed": seed, "served": dict(served), "n_sim_calls": sum(served.values()),
               "all_0731": bool(served) and set(served) == {V0731}, "replay_reward": rew,
               "stored_reward": rows[k]["db_reward"], "error": err, "stored_error": rows[k].get("error"),
               "uncached_calls": misses}
        with lock:
            fh.write(json.dumps(rec) + "\n")
            fh.flush()

    todo = [k for k in rows if k not in done][:args.limit or None]
    print(len(rows), "conversations,", len(todo), "to replay", flush=True)
    with ThreadPoolExecutor(args.workers) as ex:
        list(ex.map(one, todo))


def boot_ci(d, seed=0, n=10000):
    rng = random.Random(seed)
    ms = sorted(sum(d[rng.randrange(len(d))] for _ in d) / len(d) for _ in range(n))
    return ms[int(0.05 * n)], ms[int(0.95 * n)]


def report(args):
    from tau.hooks import wf_from_json, wf_key
    out = Path(args.out)
    sv = {}
    for l in open(out / "served.jsonl"):
        r = json.loads(l)
        sv[(r["agent"], r["task"], r["seed"])] = r
    names = workflows(Path(args.search))
    key2name = {wf_key(wf): n for wf, n in names.items()}
    key2name["B0"] = "llm_agent"
    sp = load_splits()
    res = {"served_totals": dict(sum((Counter(r["served"]) for r in sv.values()), Counter())),
           "conversations": len(sv), "all_0731": sum(r["all_0731"] for r in sv.values()),
           "replay_reward_mismatch": sum(1 for r in sv.values() if r["error"] is None and r["replay_reward"] is not None
                                         and abs(r["replay_reward"] - r["stored_reward"]) > 1e-9),
           "not_replayable": sum(1 for r in sv.values() if r["error"] and r["error"].startswith("cache miss")),
           "per_agent": {}, "gates": []}
    for a in sorted({k[0] for k in sv}):
        ks = [k for k in sv if k[0] == a]
        res["per_agent"][a] = {"conversations": len(ks), "all_0731": sum(sv[k]["all_0731"] for k in ks)}
    for m in ("boost_s0", "boost_s1"):
        for l in open(Path(args.search) / m / "rounds.jsonl"):
            r = json.loads(l)
            if "candidate_wf" not in r:
                continue
            cand = key2name[wf_key(wf_from_json(r["candidate_wf"]))]
            cur = key2name.get(r["current"]) or "llm_agent"
            seeds = SEEDS8 + (SEEDS_EXT if r.get("decided_at") == 16 else [])
            diffs, kept, total = [], 0, 0
            for t in sp["heldout"]:
                pairs = []
                for s in seeds:
                    a, b = sv.get((cand, t, s)), sv.get((cur, t, s))
                    if a is None or b is None:
                        continue
                    total += 1
                    if a["all_0731"] and b["all_0731"]:
                        pairs.append(a["stored_reward"] - b["stored_reward"])
                if pairs:
                    kept += len(pairs)
                    diffs.append(st.fmean(pairs))
            g = {"mode": m, "round": r["round"], "candidate": r["candidate"], "accepted": r["accepted"],
                 "decided_at": r.get("decided_at"), "logged_gain": r.get("heldout_gain_16") if r.get(
                     "decided_at") == 16 else r.get("heldout_gain_8"),
                 "pairs_total": total, "pairs_kept_0731": kept, "tasks_with_pairs": len(diffs)}
            if diffs:
                lo, hi = boot_ci(diffs)
                g.update(salvage_gain=st.fmean(diffs), lo90=lo, hi90=hi, p10=p10(diffs),
                         wtl=[sum(x > 0 for x in diffs), sum(x == 0 for x in diffs), sum(x < 0 for x in diffs)])
            res["gates"].append(g)
    json.dump(res, open(out / "salvage0731.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "per_agent"}, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["replay", "report"])
    ap.add_argument("--search", default="runs/tau_retail/search2")
    ap.add_argument("--out", default="runs/tau_retail/salvage0731")
    ap.add_argument("--cache-dir", default="cache/tau")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    replay(args) if args.phase == "replay" else report(args)


if __name__ == "__main__":
    main()
