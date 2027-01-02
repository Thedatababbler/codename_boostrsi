"""NewtonBench stages 1 and 2 (user instruction 2027-01-01). Condition H2 only; source domains only.

  stage1        growth over the source train tasks (3 seeds), heldout gate, up to 5 rounds, patience 2
  stage1_test   source test tasks x 6 seeds, same seeds for every graph: G0, G1..Gk, GF, H, B2 (if GF >= 1.5x G0 tokens)
  stage2        single-task growth on the worst train tasks (all 3 base seeds < 0.5; at most 6, lowest means), up to 4
                rounds each (never stop early), 3 fresh seeds per round, confirmation on 3 new seeds; at the end base
                and final graph on 6 new seeds
Seeds: stage 1 train/heldout 0,1,2; stage-1 test 100..105; stage 2 round r trial seeds 1000+10r+{0,1,2}, its
confirmation 1000+10r+{5,6,7}; the final comparison 2000..2005. Every run is from scratch (newton.adapter.RunStore).
"""
from __future__ import annotations

import argparse
import json
import statistics as stt
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sagraph.design import GrowthOptions  # noqa: E402
from sagraph.graph import Graph  # noqa: E402
from sagraph.playbook import Playbook  # noqa: E402
from sagraph.rounds import grow  # noqa: E402

from newton import adapter as AD  # noqa: E402
from newton import agent as A  # noqa: E402
from newton.graphs import hand_graph  # noqa: E402

SPLITS = ROOT / "configs" / "newton_splits_h2.json"
TRAIN_SEEDS = [0, 1, 2]
TEST_SEEDS = list(range(100, 106))
FINAL_SEEDS = list(range(2000, 2006))


def splits() -> dict:
    return json.load(open(SPLITS))["splits"]


def paired(a: dict, b: dict, q_lo=0.05, q_hi=0.95, p10=0.10, n=20000, seed=0) -> dict:
    """a, b: per-task means. Mean difference, two-sided 90% interval, one-sided p10, win/tie/loss (task bootstrap)."""
    ts = sorted(set(a) & set(b))
    d = [a[t] - b[t] for t in ts]
    import random
    rng = random.Random(seed)
    k = len(d)
    means = sorted(stt.fmean(d[rng.randrange(k)] for _ in range(k)) for _ in range(n))
    q = lambda x: means[min(n - 1, int(x * n))]  # noqa: E731
    return {"n_tasks": k, "mean": stt.fmean(d), "ci90": [q(q_lo), q(q_hi)], "p10": q(p10),
            "wtl": [sum(x > 1e-9 for x in d), sum(abs(x) <= 1e-9 for x in d), sum(x < -1e-9 for x in d)]}


def stage1(store, relay, out: Path, opts: GrowthOptions, max_rounds=5, patience=2):
    sp = splits()
    train, held = sp["train"], sp["heldout"]
    pb = Playbook(out / "playbook.json")
    ad = AD.NewtonAdapter(store, relay, "stage1", train, TRAIN_SEEDS, out, pb, heldout=held, growth_options=opts)
    g0 = A.base_graph(True)
    ad.set_graph(g0)
    prior = []
    rp = out / "rounds.jsonl"
    if rp.exists():                          # continuation: rebuild the current graph from the last round
        prior = [json.loads(x) for x in open(rp)]
        g = Graph.from_json(prior[-1]["graph_after"])
        ad.next_round = len(prior)
        ad.set_graph(g)
    else:
        g = g0
    left = max_rounds - sum(not p.get("not_counted") for p in prior)
    if left > 0:
        g, _ = grow(ad, g, pb, out, left, patience=patience, task_tag="stage1", start_round=len(prior),
                    prior_rounds=prior)
    g.save(out / "graph_final.json")
    pb.save()
    return g


def accepted_graphs(out: Path) -> list[Graph]:
    """G1..Gk: the graph after each accepted round, in order."""
    gs = []
    for line in open(out / "rounds.jsonl"):
        r = json.loads(line)
        if r["decision"].get("accepted"):
            gs.append(Graph.from_json(r["graph_after"]))
    return gs


def stage1_test(store, out: Path, s1: Path):
    sp = splits()
    test = sp["test"]
    g0, h = A.base_graph(True), hand_graph()
    gks = accepted_graphs(s1)
    gf = gks[-1] if gks else g0
    jobs = [("G0", g0, test, TEST_SEEDS), ("H", h, test, TEST_SEEDS)]
    jobs += [(f"G{k + 1}", g, test, TEST_SEEDS) for k, g in enumerate(gks)]
    res = store.run_many(jobs)
    tok = lambda rows: AD.summary(rows)["tokens_per_run"]  # noqa: E731
    b2 = None
    if gks and tok(res[f"G{len(gks)}"]) >= 1.5 * tok(res["G0"]):
        # B2: the base graph run twice (the G0 runs and a second run with seeds +50), keeping the law with the lower
        # error on the agent's own measurements; cost = both runs
        second = store.run(g0, test, [s + 50 for s in TEST_SEEDS])
        by = {(r["task"], r["seed"]): r for r in second}
        rows = []
        for r in res["G0"]:
            r2 = by[(r["task"], r["seed"] + 50)]
            e1 = r.get("own_rmsle") if r.get("own_rmsle") is not None else float("inf")
            e2 = r2.get("own_rmsle") if r2.get("own_rmsle") is not None else float("inf")
            keep = r if e1 <= e2 else r2
            tk = {"prompt": r["tokens"]["prompt"] + r2["tokens"]["prompt"],
                  "completion": r["tokens"]["completion"] + r2["tokens"]["completion"]}
            rows.append({**keep, "seed": r["seed"], "tokens": tk,
                         "experiments_used": r.get("experiments_used", 0) + r2.get("experiments_used", 0),
                         "python_calls": r.get("python_calls", 0) + r2.get("python_calls", 0)})
        res["B2"] = rows
        b2 = True
    names = ["G0"] + [f"G{k + 1}" for k in range(len(gks))] + ["H"] + (["B2"] if b2 else [])
    gf_name = f"G{len(gks)}" if gks else "G0"
    table = {n: {k: v for k, v in AD.summary(res[n]).items() if k != "per_task"} for n in names}
    pt = {n: AD.per_task(res[n]) for n in names}
    comps = {"GF-G0": (gf_name, "G0"), "GF-H": (gf_name, "H"), "H-G0": ("H", "G0")}
    for k in range(1, len(gks) + 1):
        comps[f"G{k}-G{k - 1}"] = (f"G{k}", f"G{k - 1}")
    if b2:
        comps["GF-B2"] = (gf_name, "B2")
    pairs = {c: paired(pt[a], pt[b]) for c, (a, b) in comps.items()}
    rep = {"graphs": names, "GF": gf_name, "table": table, "paired": pairs, "per_task": pt,
           "b2_run": bool(b2), "seeds": TEST_SEEDS, "tasks": test}
    json.dump(rep, open(s1 / "test_results.json", "w"), indent=1)
    return rep


def stage2_tasks(store, n=6) -> list:
    sp = splits()
    rows = store.run(A.base_graph(True), sp["train"], TRAIN_SEEDS)
    by: dict = {}
    for r in rows:
        by.setdefault(r["task"], []).append(float(r["s"]))
    bad = [(stt.fmean(v), t) for t, v in by.items() if all(x < 0.5 for x in v)]
    return [t for _, t in sorted(bad)[:n]]


def stage2_one(store, relay, task: str, out: Path, opts: GrowthOptions, pb: Playbook, rounds=4):
    rs = lambda r: [1000 + 10 * r + i for i in range(3)]  # noqa: E731
    cs = lambda r: [1000 + 10 * r + 5 + i for i in range(3)]  # noqa: E731
    ad = AD.NewtonAdapter(store, relay, task, [task], rs(0), out, pb, growth_options=opts, round_seeds=rs,
                          confirm_seeds=cs)
    g0 = A.base_graph(True)
    rp = out / "rounds.jsonl"
    prior = [json.loads(x) for x in open(rp)] if rp.exists() else []
    g = Graph.from_json(prior[-1]["graph_after"]) if prior else g0
    ad.next_round = len(prior)
    ad.set_graph(g)
    left = rounds - sum(not p.get("not_counted") for p in prior)
    if left > 0:
        g, _ = grow(ad, g, pb, out, left, patience=None, task_tag=task, start_round=len(prior),
                    prior_rounds=prior)
    g.save(out / "graph_final.json")
    fin = store.run_many([("base", g0, [task], FINAL_SEEDS), ("final", g, [task], FINAL_SEEDS)])
    b = [float(r["s"]) for r in fin["base"]]
    f = [float(r["s"]) for r in fin["final"]]
    rec = {"task": task, "base_mean": stt.fmean(b), "final_mean": stt.fmean(f), "diff": stt.fmean(f) - stt.fmean(b),
           "seeds_favour_final": sum(x > y + 1e-9 for x, y in zip(f, b)), "base_s": b, "final_s": f,
           "final_graph_nodes": sorted(g.nodes), "base_summary": AD.summary(fin["base"]),
           "final_summary": AD.summary(fin["final"])}
    json.dump(rec, open(out / "final_compare.json", "w"), indent=1)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "runs" / "newton" / "stages"))
    ap.add_argument("--parts", default="stage1,stage1_test,stage2")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--endpoints", required=True)
    ap.add_argument("--ablation", default="")
    a = ap.parse_args()
    from newton.llm_config import make_llm
    from newton.precheck import parse_endpoints
    from newton.relay import Relay
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    relay = Relay(out / "relay")            # stops here if the relay variables are not set
    llm = make_llm(parse_endpoints(a.endpoints), log_path=out / "agent_calls.jsonl")
    store = AD.RunStore(out / "store", llm, workers=a.workers)
    opts = GrowthOptions.for_ablation(a.ablation)
    parts = a.parts.split(",")
    t0 = time.time()
    log = lambda m: print(f"[{time.strftime('%m-%d %H:%M')}] {m}", flush=True)  # noqa: E731
    if "stage1" in parts:
        log("stage 1")
        stage1(store, relay, out / "stage1", opts)
    if "stage1_test" in parts:
        log("stage 1 test")
        stage1_test(store, out, out / "stage1")
    if "stage2" in parts:
        tasks = stage2_tasks(store)
        log(f"stage 2 tasks {tasks}")
        pb = Playbook(out / "stage2" / "playbook.json")
        for t in tasks:
            stage2_one(store, relay, t, out / "stage2" / t.replace("/", "__"), opts, pb)
    json.dump({"relay_usage": relay.usage, "new_runs": store.n_new, "seconds": round(time.time() - t0)},
              open(out / f"usage_{int(t0)}.json", "w"), indent=1)
    log("done")


if __name__ == "__main__":
    main()
