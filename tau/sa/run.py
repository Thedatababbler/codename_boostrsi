"""Driver of the single-agent method on tau2 (design doc section 7 with the user's overrides of 2026-12-08; notes T17).

    slurm/tau_serve_and_run.sbatch tau/sa/run.py --stage 1 --out runs/tau_sa      (the job script adds --api-base)
    ... --stage 2 --out runs/tau_sa        (needs stage 1's graph_final.json and playbook)
    ... --stage 3 --out runs/tau_sa        (test-split transfer + the airline round)

Fixed: agent local Qwen3-14B (tau/run.py AGENT_ARGS, thinking on); user simulator, planner and failure classifier
openai/gemini-2.5-flash through the relay (OPENAI_BASE_URL; LiteLLM reads the key from the environment, this code
never does); every external call cached and version-checked (<out>/served_versions.json; abort on change); DB-check
success (EvaluationType.ENV); tau2's evaluation, simulator prompt and step limit (200) unchanged.

Stage 1: growth on the 30 train tasks x trial_seeds(8), heldout gate on the 30 heldout tasks x the same seeds; at most
6 rounds, stop after 2 rounds in a row without acceptance (also across a restart).
Stage 2: the 6 train tasks on which the final stage-1 graph does worst (ties by task id), one after another; per task
16 trials (trial_seeds(16)) per arm, at most 3 rounds, never stopping early; the playbook of stage 1 and of earlier
tasks in use; then the stage-1 graph and the grown graph on 16 fresh seeds (trial_seeds(32)[16:]).
Stage 3: the final stage-1 graph, the base graph and H4 on the 40 test tasks x trial_seeds(8); airline: the base
graph on 20 airline tasks x trial_seeds(4), then one round with the top retail playbook entries and 3 freshly
derived candidates against the control.
Every stage is resumable: conversation results are stored by (agent, domain, task, seed) in <out>/evals.jsonl,
model calls are cached, the round loop continues from rounds.jsonl.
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
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tau import run as tr  # noqa: E402  (sets TAU2_DATA_DIR and LiteLLM's environment first)
from tau.sa.evaluator import DEEPSEEK, PLANNER_ARGS, TauEval  # noqa: E402

H4_AGENT = "tau_H4_policy_arg_check"
AIRLINE_SELECT_SEED = 20261208


def load_rounds(d: Path) -> list:
    p = d / "rounds.jsonl"
    return [json.loads(l) for l in open(p)] if p.exists() else []


def trailing_rejections(rounds: list) -> int:
    k = 0
    for r in reversed(rounds):
        if r["decision"].get("accepted"):
            break
        k += 1
    return k


def group_playbook(ev, pb, after: str, flag: Path):
    from sagraph import planner as P
    if flag.exists():
        return
    from tau.sa.adapter import hash_seed
    seed = hash_seed(f"group:{after}")
    groups, raw = P.group_entries(lambda m: {"content": ev.ext.chat(m, "planner_group", seed, PLANNER_ARGS)["content"]},
                                  pb.entries)
    pb.record_grouping(after, groups, raw)
    flag.write_text("ok")


def frozen_report(graphs: list) -> list:
    from sagraph.graph import frozen_unchanged
    return [{"from": i, "to": j, "changed": frozen_unchanged(graphs[i], graphs[j])}
            for i in range(len(graphs)) for j in range(i + 1, len(graphs))]


def grow_set(ad, g, pb, d: Path, rounds: int, patience: int | None, tag: str):
    """grow() with the stop rule kept across restarts: grow() counts rounds without acceptance from 0, so after a
    restart that follows one rejected round, one round is run with patience 1 first."""
    from sagraph.graph import Graph
    from sagraph.rounds import grow

    while True:
        prior = load_rounds(d)
        left = rounds - len(prior)
        tr_ = trailing_rejections(prior)
        if left <= 0 or (patience is not None and tr_ >= patience):
            break
        if prior:
            g = Graph.from_json(prior[-1]["graph_after"])
        ad.next_round = len(prior)
        if patience is not None and tr_ > 0:
            grow(ad, g, pb, d, max_rounds=1, patience=patience - tr_, task_tag=tag, start_round=len(prior),
                 prior_rounds=prior)
        else:
            grow(ad, g, pb, d, max_rounds=left, patience=patience, task_tag=tag, start_round=len(prior),
                 prior_rounds=prior)
            break
    prior = load_rounds(d)
    return (Graph.from_json(prior[-1]["graph_after"]) if prior else g), prior


def prepare(ad, pb, d: Path, g, extra_categories=()):
    """Restore a continuation: the playbook as it was before the first unfinished round, the current graph, the
    categories the planner added in finished rounds."""
    from sagraph.graph import Graph

    prior = load_rounds(d)
    snap = d / f"playbook_before_r{len(prior)}.json"
    if snap.exists():
        pb.restore_from(snap)
    if prior:
        g = Graph.from_json(prior[-1]["graph_after"])
    ad.set_graph(g)
    for nc in list(extra_categories) + [nc for r in prior for nc in r["planner"].get("new_categories") or []]:
        try:
            ad.add_category(nc)
        except Exception:  # noqa: BLE001
            pass
    return g, prior


def round_table(rounds: list) -> list:
    out = []
    for r in rounds:
        d = r["decision"]
        out.append({"round": r["round"], "accepted": d.get("accepted"), "best": d.get("best"),
                    "measure": d.get("measure"), "control": d.get("control_result"),
                    "task_weights": d.get("task_weights"), "symptoms": r["symptoms"],
                    "candidates": [{"label": c["label"], "source": c["source"], "target": c.get("target_symptom"),
                                    "aspect": c.get("aspect"), "n_changes": c.get("n_changes"),
                                    **({k: (d.get("arms") or {}).get(c["label"], {}).get(k) for k in (
                                        "weighted", "success", "agent_side_tokens_per_conv",
                                        "agent_side_calls_per_conv", "user_calls_per_conv", "voided")})}
                                   for c in r["candidates"]],
                    "heldout": d.get("heldout") and {k: d["heldout"][k] for k in ("candidate", "candidate_mean",
                                                                                   "current_mean", "ok")},
                    "planner_dropped": len(r["planner"].get("dropped") or []),
                    "set_violations": r["planner"].get("set_violations"),
                    "frozen_check_problems": r.get("frozen_check_problems")})
    return out


# ---- stages ---------------------------------------------------------------------------------------------------------
def stage1(args, ev: TauEval):
    from sagraph.graph import Graph
    from sagraph.playbook import Playbook
    from tau.sa.adapter import TauAdapter
    from tau.sa.graph_agent import base_graph

    d = Path(args.out) / "stage1"
    d.mkdir(parents=True, exist_ok=True)
    train, heldout = tr.load_split("train")[: args.max_tasks], tr.load_split("heldout")[: args.max_tasks]
    seeds = tr.trial_seeds(args.trials or 8)
    ev.assign({"retail": train + heldout})
    pb = Playbook(d / "playbook.json")
    ad = TauAdapter(ev, "retail", "retail_train", train, seeds, d, pb, heldout=heldout, weighted=True,
                    void_rule=args.void_rule)
    base = base_graph()
    base.save(d / "graph_base.json")
    print(f"stage 1: base graph on {len(train)} train + {len(heldout)} heldout tasks x {len(seeds)} trials", flush=True)
    g, prior = prepare(ad, pb, d, base)
    base_train = ad.run_graph(base, train, seeds)[1]
    base_held = ad.run_graph(base, heldout, seeds)[1]
    final, rounds = grow_set(ad, g, pb, d, args.rounds, args.patience, "retail_train")
    final.save(d / "graph_final.json")
    ad.set_graph(final)
    group_playbook(ev, pb, "stage1", d / "grouped.flag")
    graphs = [base] + [Graph.from_json(r["graph_after"]) for r in rounds]
    fr = frozen_report(graphs)
    w = ad.task_weights()
    s = {"stage": 1, "train": train, "heldout": heldout, "seeds": seeds, "rounds": len(rounds),
         "accepted": [r["decision"]["best"] if r["decision"].get("accepted") else None for r in rounds],
         "stopped_by": ("patience" if trailing_rejections(rounds) >= (args.patience or 99) else
                        "max_rounds" if len(rounds) >= args.rounds else "other"),
         "base": {"train": ad.summary(base_train, {t: 1 / len(train) for t in train}),
                  "heldout_mean": stt.fmean(1.0 if r["success"] else 0.0 for r in base_held)},
         "final": {"agent": ad.cur_agent, "train": ad.summary(ad.cur_train, w, final),
                   "heldout_mean": stt.fmean(1.0 if r["success"] else 0.0 for r in ad.cur_heldout)},
         "final_graph_text": final.text(), "round_table": round_table(rounds),
         "frozen_check_ok": all(not x["changed"] for x in fr), "frozen_check": fr,
         "ext_usage": ev.ext.usage, "playbook_ranking": pb.ranking(), "new_conversations_this_run": ev.n_new}
    json.dump(s, open(d / "summary.json", "w"), indent=1, default=str)
    print(json.dumps({k: s[k] for k in ("rounds", "accepted", "stopped_by", "frozen_check_ok")}), flush=True)


def stage2(args, ev: TauEval):
    from sagraph.graph import Graph
    from sagraph.playbook import Playbook
    from tau.sa.adapter import TauAdapter

    out = Path(args.out)
    s1 = out / "stage1"
    d = out / "stage2"
    d.mkdir(parents=True, exist_ok=True)
    if not (s1 / "graph_final.json").exists():
        sys.exit("stage 2 needs stage 1's graph_final.json")
    final1 = Graph.load(s1 / "graph_final.json")
    train = tr.load_split("train")[: args.max_tasks]
    seeds16 = tr.trial_seeds(16)
    fresh = tr.trial_seeds(32)[16:]
    assert not set(fresh) & set(seeds16)
    ev.assign({"retail": train})
    s1_cats = [nc for r in load_rounds(s1) for nc in r["planner"].get("new_categories") or []]
    pb = Playbook(d / "playbook.json") if (d / "playbook.json").exists() else Playbook(s1 / "playbook.json").copy_to(
        d / "playbook.json")
    # the 6 worst train tasks of the final stage-1 graph (its stage-1 results, trial_seeds(8)); ties by task id
    probe = TauAdapter(ev, "retail", "probe", train, tr.trial_seeds(8), d / "_probe", None, weighted=False)
    _, rows = probe.run_graph(final1, train, tr.trial_seeds(8))
    p = probe.per_task(rows)
    worst = sorted(train, key=lambda t: (p[t], int(t) if t.isdigit() else 10 ** 9, t))[: args.stage2_tasks]
    json.dump({"per_task_success_stage1_final": p, "worst": worst}, open(d / "tasks.json", "w"), indent=1)
    print(f"stage 2 tasks: {worst}", flush=True)
    res = []
    for tid in worst:
        td = d / f"task_{tid}"
        if (td / "summary.json").exists():
            res.append(json.load(open(td / "summary.json")))
            continue
        td.mkdir(parents=True, exist_ok=True)
        ad = TauAdapter(ev, "retail", f"retail_task_{tid}", [tid], seeds16, td, pb, weighted=False,
                        void_rule=args.void_rule)
        g, prior = prepare(ad, pb, td, final1, s1_cats)
        final, rounds = grow_set(ad, g, pb, td, args.stage2_rounds, None, f"retail_task_{tid}")
        final.save(td / "graph_final.json")
        _, before = ad.run_graph(final1, [tid], fresh)
        _, after = ad.run_graph(final, [tid], fresh)
        group_playbook(ev, pb, f"retail_task_{tid}", td / "grouped.flag")
        graphs = [final1] + [Graph.from_json(r["graph_after"]) for r in rounds]
        fr = frozen_report(graphs)
        s = {"task": tid, "rounds": len(rounds),
             "accepted": [r["decision"]["best"] if r["decision"].get("accepted") else None for r in rounds],
             "success_per_round_control": [r["decision"].get("control_result") for r in rounds],
             "fresh_seeds": fresh, "before_fresh": sum(r["success"] for r in before),
             "after_fresh": sum(r["success"] for r in after), "n_fresh": len(fresh),
             "final_graph_text": final.text(), "round_table": round_table(rounds),
             "frozen_check_ok": all(not x["changed"] for x in fr), "frozen_check": fr}
        json.dump(s, open(td / "summary.json", "w"), indent=1, default=str)
        print(json.dumps({k: s[k] for k in ("task", "rounds", "accepted", "before_fresh", "after_fresh")}), flush=True)
        res.append(s)
    json.dump({"tasks": res, "ext_usage": ev.ext.usage, "playbook_ranking": pb.ranking()},
              open(d / "summary.json", "w"), indent=1, default=str)


def paired(a: dict, b: dict, n_boot=2000, seed=0) -> dict:
    """Per-task differences a - b: mean, two-sided 90% percentile-bootstrap interval over tasks, win/tie/loss."""
    ts = sorted(a)
    diffs = [a[t] - b[t] for t in ts]
    rng = random.Random(seed)
    n = len(diffs)
    ms = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return {"mean_diff": stt.fmean(diffs), "ci90": [ms[int(0.05 * n_boot)], ms[int(0.95 * n_boot) - 1]],
            "win": sum(x > 0 for x in diffs), "tie": sum(x == 0 for x in diffs), "loss": sum(x < 0 for x in diffs),
            "n_tasks": n}


def stage3(args, ev: TauEval):
    from sagraph.graph import Graph
    from sagraph.playbook import Playbook
    from tau.sa.adapter import TauAdapter
    from tau.sa.graph_agent import base_graph

    out = Path(args.out)
    d = out / "stage3"
    d.mkdir(parents=True, exist_ok=True)
    final1 = Graph.load(out / "stage1" / "graph_final.json")
    test = tr.load_split("test")[: args.max_tasks]
    seeds = tr.trial_seeds(args.trials or 8)
    from tau2.registry import registry
    have_airline = "airline" in set(registry.get_domains()) and not args.skip_airline
    airline_ids = []
    if have_airline:
        ids = sorted((t.id for t in registry.get_tasks_loader("airline")(None)), key=lambda x: int(x))
        airline_ids = sorted(random.Random(AIRLINE_SELECT_SEED).sample(ids, min(args.airline_tasks, len(ids))),
                             key=int)
    ev.assign({"retail": test, "airline": airline_ids})
    probe = TauAdapter(ev, "retail", "test", test, seeds, d / "_test", None, weighted=False)
    agents, rows = {"H4": H4_AGENT}, {}
    agents["final_stage1"], rows["final_stage1"] = probe.run_graph(final1, test, seeds)
    agents["base"], rows["base"] = probe.run_graph(base_graph(), test, seeds)
    us = probe.ordered_units(H4_AGENT, test, seeds)
    r = ev.run(us)
    rows["H4"] = [r[u] for u in us]
    per = {k: probe.per_task(v) for k, v in rows.items()}
    s = {"test_tasks": test, "seeds": seeds, "agents": agents,
         "success": {k: stt.fmean(1.0 if x["success"] else 0.0 for x in v) for k, v in rows.items()},
         "per_task": per, "paired_final_minus_base": paired(per["final_stage1"], per["base"]),
         "paired_final_minus_H4": paired(per["final_stage1"], per["H4"]),
         "usage": {k: probe.summary(v, {t: 1 / len(test) for t in test}) for k, v in rows.items()},
         "final_graph_text": final1.text()}
    json.dump(s, open(d / "test_summary.json", "w"), indent=1, default=str)
    print(json.dumps({"success": s["success"], "vs_base": s["paired_final_minus_base"],
                      "vs_H4": s["paired_final_minus_H4"]}), flush=True)
    if not have_airline:
        msg = ("airline domain not available in this tau2 installation (or --skip-airline): the airline part is not "
               "run; it would need setting up first")
        json.dump({"stopped": msg}, open(d / "airline_summary.json", "w"), indent=1)
        print(msg, flush=True)
        return
    # airline: the same local agent and the same simulator - no new service or key is needed
    src = out / "stage2" / "playbook.json"
    src = src if src.exists() else out / "stage1" / "playbook.json"
    ap = d / "airline_playbook.json"
    pb = Playbook(ap) if ap.exists() else Playbook(src).copy_to(ap)
    a_seeds = tr.trial_seeds(args.airline_trials)
    json.dump({"tasks": airline_ids, "rule": f"random.Random({AIRLINE_SELECT_SEED}).sample(sorted ids, "
               f"{args.airline_tasks}), sorted", "seeds": a_seeds, "playbook_source": str(src)},
              open(d / "airline_tasks.json", "w"), indent=1)
    ad = TauAdapter(ev, "airline", "airline", airline_ids, a_seeds, d / "airline", pb, weighted=True,
                    void_rule=args.void_rule)
    res = airline_round(ad, pb, d / "airline", args.airline_pb_k)
    json.dump(res, open(d / "airline_summary.json", "w"), indent=1, default=str)
    print(json.dumps({"airline_control": res["decision"]["control_result"], "accepted": res["decision"]["accepted"],
                      "best": res["decision"]["best"],
                      "arms": {k: (v["result"], v["win"]) for k, v in res["decision"]["per_arm"].items()}}),
          flush=True)


def airline_round(ad, pb, d: Path, k: int) -> dict:
    """One round on airline (section 7 stage 3.2): the base graph is the control; the planner derives 3 fresh
    candidates from the airline failures; the top-k applicable retail playbook entries (rank score, then tries) are
    tried as well; all against the control. grow() offers only one playbook entry per round, so this round is
    assembled here from the same pieces (sagraph.planner.derive, apply_patch, rename_new_nodes, the adapter's trial
    and select)."""
    from sagraph import planner as P
    from sagraph.graph import apply_patch, n_changes, rename_new_nodes, validate_patch
    from sagraph.weights import SymptomTracker
    from tau.sa.graph_agent import base_graph

    if (d / "airline_round.json").exists():
        return json.load(open(d / "airline_round.json"))
    g = base_graph()
    ad.set_graph(g)
    ad.next_round = 0
    tracker = SymptomTracker(ad.categories)
    window = ad.window()
    tracker.observe(ad.shares(window))
    table, weights = tracker.table(), tracker.weights()
    ranked = [r["category"] for r in table if r["weight"] > 0]
    top2 = ranked[:2]
    matches = pb.matching(ranked)
    plog = []
    res = P.derive(ad.chat_planner, ad.purpose, g, ad.catalog, ad.catalog_text, ad.symptoms_text(table, window),
                   ad.playbook_text(matches), list(tracker.categories), top2, log=plog.append)
    for nc in res["new_categories"]:
        if nc.get("name") and ad.add_category(nc):
            tracker.add_category(nc["name"])
    arms = [{"label": f"cand{i + 1}", "source": "planner", "cand": c,
             "graph": apply_patch(g, c["changes"], c.get("prompts") or {}, tag="airline:r0")}
            for i, c in enumerate(res["candidates"]) if c.get("target_symptom") in tracker.categories]
    ranked_pb = sorted(pb.entries, key=lambda e: (-pb.stats(e["id"])["score"], -pb.stats(e["id"])["tries"], e["id"]))
    skipped, chosen = [], []
    for e in ranked_pb:
        if len(chosen) >= k:
            break
        ch, pr = rename_new_nodes(e["branch"]["changes"], e["branch"].get("prompts") or {}, set(g.nodes), "pb_")
        try:
            h = apply_patch(g, ch, pr, tag="airline:r0")
            probs = validate_patch(g, h, ad.catalog) + ad.catalog["prompt_paths"](pr)
        except Exception as ex:  # noqa: BLE001
            probs = [f"{type(ex).__name__}: {ex}"]
        if probs:
            skipped.append({"id": e["id"], "problems": probs[:5]})
            continue
        stt_ = pb.stats(e["id"])
        c = {"target_symptom": e["symptom"]["category"], "aspect": e["branch"].get("aspect"),
             "why": f"retail playbook entry {e['id']} ({stt_['wins']}/{stt_['tries']} wins, mean effect "
                    f"{stt_['mean_effect']:+.4f})", "changes": ch, "prompts": pr, "playbook_id": e["id"],
             "n_changes": n_changes(ch)}
        chosen.append(e["id"])
        arms.append({"label": f"playbook{len(chosen)}", "source": "playbook", "cand": c, "graph": h})
    results = ad.trial(g, arms, 0) if arms else {"control": ad.cur_train}
    dec = ad.select(results, arms, weights) if arms else {"accepted": False, "best": None, "per_arm": {},
                                                           "control_result": ad.wsucc(ad.cur_train, ad._w),
                                                           "measure": "weighted_train_success"}
    for a in arms:
        ev_ = dec["per_arm"][a["label"]]
        c = a["cand"]
        cat = c["target_symptom"]
        pb.record({"category": cat, "description": ad.category_description(cat), "detect": ad.category_detect(cat)},
                  {"changes": c["changes"], "prompts": c.get("prompts") or {}, "aspect": c.get("aspect")},
                  {"task": "airline", "round": "airline:r0", "candidate": ev_["result"],
                   "control": dec["control_result"], "measure": dec["measure"], "effect": ev_["effect"],
                   "win": ev_["win"], "label": a["label"], "accepted": dec["accepted"] and a["label"] == dec["best"],
                   "voided": ev_.get("voided")}, source=a["source"])
    rec = {"tasks": ad.train, "seeds": ad.seeds, "symptoms": table, "weights": weights, "top2": top2,
           "planner": {"replies": res["raw"], "log": plog, "dropped": res["dropped"],
                       "set_violations": res["set_violations"], "new_categories": res["new_categories"],
                       "usage": res["usage"]},
           "playbook_entries_tried": chosen, "playbook_entries_not_applicable": skipped,
           "candidates": [{"label": a["label"], "source": a["source"], **{kk: a["cand"].get(kk) for kk in (
               "target_symptom", "aspect", "aspect_replacement_reason", "why", "changes", "prompts", "n_changes",
               "playbook_id")}} for a in arms],
           "decision": dec, "beats_control": {lab: v["win"] for lab, v in dec["per_arm"].items()}}
    json.dump(rec, open(d / "airline_round.json", "w"), indent=1, default=str)
    return rec


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, choices=[1, 2, 3], required=True)
    ap.add_argument("--out", default="runs/tau_sa")
    ap.add_argument("--api-base", default="", help="comma list of the local Qwen servers (the job script sets it)")
    ap.add_argument("--cache-dir", default=str(ROOT / "cache" / "tau"))
    ap.add_argument("--tag", default="kvfp8-h200")
    ap.add_argument("--workers", type=int, default=None, help="concurrent conversations (default 32 per server)")
    ap.add_argument("--user-model", default=DEEPSEEK)
    ap.add_argument("--planner-model", default=DEEPSEEK)
    ap.add_argument("--cache-only", action="store_true")
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--patience", type=int, default=2)
    ap.add_argument("--trials", type=int, default=None, help="stage 1 / 3 trials per task (default 8)")
    ap.add_argument("--stage2-tasks", type=int, default=6)
    ap.add_argument("--stage2-rounds", type=int, default=3)
    ap.add_argument("--void-rule", choices=["all", "first10"], default="all")
    ap.add_argument("--airline-tasks", type=int, default=20)
    ap.add_argument("--airline-trials", type=int, default=4)
    ap.add_argument("--airline-pb-k", type=int, default=3)
    ap.add_argument("--skip-airline", action="store_true")
    ap.add_argument("--max-tasks", type=int, default=None, help="smoke tests only: first N tasks of each split")
    args = ap.parse_args(argv)
    from loguru import logger
    logger.remove()
    logger.add(sys.stderr, level="WARNING")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    bases = [b for b in args.api_base.split(",") if b]
    if not bases and not args.cache_only:
        sys.exit("no --api-base (local Qwen servers) given; stopping before any model call")
    ev = TauEval(out, bases, args.cache_dir, args.tag, user_model=args.user_model, planner_model=args.planner_model,
                 workers=args.workers, cache_only=args.cache_only)
    ev.need_endpoint()
    with open(out / f"run_config_stage{args.stage}.jsonl", "a") as f:
        f.write(json.dumps({"t": time.time(), "argv": sys.argv, "args": vars(args), "agent_args": tr.AGENT_ARGS,
                            "user_args": ev.user_args, "user_model": ev.user_model, "agent_model": tr.MODEL,
                            "planner_args": PLANNER_ARGS, "n_servers": len(bases), "workers": ev.workers}) + "\n")
    t0 = time.time()
    {1: stage1, 2: stage2, 3: stage3}[args.stage](args, ev)
    print(f"stage {args.stage} done in {(time.time() - t0) / 60:.1f} min; new conversations {ev.n_new}; new local "
          f"calls {ev.lc.new_calls}; external calls {ev.lc.external_calls} ({ev.lc.external_new} new)", flush=True)


if __name__ == "__main__":
    main()
