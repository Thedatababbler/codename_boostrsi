"""Single-agent line on Frontier-Eng (design doc section 8): stage 1 (single-task breakthrough, 4 train tasks one
after another, playbook carried over) and stage 2 (transfer, 4 heldout tasks, each with an empty playbook and with
the stage-1 playbook).

    python -m feng.sa.run --stage 1 --endpoints runs/feng/endpoints/<job>.txt --out runs/feng_sa
    python -m feng.sa.run --stage 2 --endpoints ... --out runs/feng_sa

Per task: BASE_STEPS steps with the base graph, then up to `rounds` rounds of sagraph.rounds.grow (stop after 2
rounds in a row without acceptance). After each task the planner groups the playbook entries (saved with reasons).
A finished task (summary.json) is skipped on restart; an unfinished one is restarted from scratch in a fresh
directory (the old one is kept, renamed).
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from feng import bench
from feng.sa.adapter import BASE_STEPS, FEAdapter, base_graph
from feng.sa.llm import ToolLLM
from sagraph import planner as P
from sagraph.graph import Graph, frozen_unchanged
from sagraph.playbook import Playbook
from sagraph.rounds import grow

STAGE1 = ["Optics/holographic_multifocus_power_ratio", "Robotics/QuadrupedGaitOptimization", "Robotics/PIDTuning",
          "JobShop/abz"]
STAGE1_CONTINUATION_ORDER = ["Robotics/PIDTuning", "JobShop/abz", "Optics/holographic_multifocus_power_ratio",
                             "Robotics/QuadrupedGaitOptimization"]


def stage2_tasks() -> list[str]:
    """4 heldout tasks from different categories (rule fixed before stage 1 ran): the first 4 categories in the fixed
    order of feng/select_tasks.py CAT_ORDER; in each, the first heldout task in the split file's order. Gives
    QuantumComputing/task_01_routing_qftentangled, InventoryOptimization/finite_horizon_dp,
    Robotics/UAVInspectionCoverageWithWind, Optics/fiber_wdm_channel_power_allocation."""
    from feng.select_tasks import CAT_ORDER
    sp = json.load(open(Path(__file__).resolve().parents[2] / "configs" / "feng_tasks.json"))
    cat = {r["task"]: r["category"] for r in sp["tasks"]}
    out = []
    for c in CAT_ORDER:
        t = next((x for x in sp["splits"]["heldout"] if cat[x] == c), None)
        if t:
            out.append(t)
    return out[:4]


def run_task(tid: str, out: Path, llm, playbook: Playbook, rounds: int, seed_tag: str,
             patience: int | None = None) -> dict:
    """Single-task growth: `rounds` rounds, never stopping early (patience None; user 2026-12-05). Continues a task
    from its saved state if it has completed base steps (and possibly rounds): same main line, same graph, symptom
    weights (unresolved counts) restored, the shared playbook as it stands. A partially run round is moved aside
    and run again. A task without completed base steps starts from scratch."""
    if (out / "summary.json").exists():
        s = json.load(open(out / "summary.json"))
        if s.get("rounds", 0) >= rounds or patience is not None:
            return s
        (out / "summary.json").rename(out / f"summary_after_r{s['rounds']}.json")
    t0 = time.time()
    t = next(x for x in bench.v1_tasks() if x["id"] == tid)
    prior = [json.loads(l) for l in open(out / "rounds.jsonl")] if (out / "rounds.jsonl").exists() else []
    n_main = sum(1 for _ in open(out / "main_steps.jsonl")) if (out / "main_steps.jsonl").exists() else 0
    resume = (out / "start.json").exists() and n_main >= BASE_STEPS
    if not resume and out.exists():
        out.rename(out.with_name(out.name + f"_incomplete_{int(time.time())}"))
    out.mkdir(parents=True, exist_ok=True)
    ad = FEAdapter(t, out, llm, seed_tag, resume=resume)
    g = base_graph()
    if resume:
        for d in sorted(out.glob("round*")):           # a partially run round is moved aside (run again)
            if d.is_dir() and d.name[5:].isdigit() and int(d.name[5:]) >= len(prior):
                d.rename(out / f"{d.name}_aborted_{int(time.time())}")
        ad.restore(prior)
        if prior:
            g = Graph.from_json(prior[-1]["graph_after"])
        with open(out / "continuations.jsonl", "a") as f:
            f.write(json.dumps({"t": time.time(), "from_round": len(prior), "best": ad.line.best["score"],
                                "main_steps": len(ad.main_steps),
                                "steps_since_improve": ad.line.steps_since_improve}) + "\n")
    else:
        g.save(out / "graph_base.json")
        ad.base_steps(g, BASE_STEPS)
    base_best = ad.curve[BASE_STEPS - 1] if len(ad.curve) >= BASE_STEPS else ad.line.best["score"]
    final, hist = grow(ad, g, playbook, out, max_rounds=max(0, rounds - len(prior)), patience=patience,
                       task_tag=tid, start_round=len(prior), prior_rounds=prior)
    final.save(out / "graph_final.json")
    allr = [json.loads(l) for l in open(out / "rounds.jsonl")] if (out / "rounds.jsonl").exists() else []
    graphs = [base_graph()] + [Graph.from_json(h["graph_after"]) for h in allr]
    frozen = [{"from": i, "to": j, "changed": frozen_unchanged(graphs[i], graphs[j])}
              for i in range(len(graphs)) for j in range(i + 1, len(graphs))]
    s = {"task": tid, "start_score": ad.start_score, "best_after_base": base_best, "final_best": ad.line.best["score"],
         "rounds": len(allr), "accepted": [h["decision"]["best"] if h["decision"]["accepted"] else None for h in allr],
         "best_after_round": [r["best_after_round"] for r in ad.round_rows], "main_steps": len(ad.main_steps),
         "curve": ad.curve, "best_at": {str(k): (ad.curve[k - 1] if len(ad.curve) >= k else
                                                 (ad.curve[-1] if ad.curve else ad.start_score))
                                         for k in (10, 20, 30, 40, 50, 60, 70)},
         "stopped_before_60": len(ad.curve) < 60, "continued_from_round": len(prior) if resume else None,
         "frozen_check_ok": all(not x["changed"] for x in frozen), "frozen_check": frozen,
         "planner_usage": ad.planner_usage, "base_usage": ad.base_usage, "round_usage": ad.round_rows,
         "final_graph_text": final.text(), "seconds_this_run": round(time.time() - t0)}
    json.dump(s, open(out / "summary.json", "w"), indent=1, default=str)
    return s


def group_playbook(llm, playbook: Playbook, after_task: str):
    groups, raw = P.group_entries(lambda m: {"content": llm.chat(m, seed=7, role="planner_group")["content"]},
                                  playbook.entries)
    playbook.record_grouping(after_task, groups, raw)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, choices=[1, 2], required=True)
    ap.add_argument("--endpoints", required=True)
    ap.add_argument("--out", default="runs/feng_sa")
    ap.add_argument("--tasks", default=None, help="override the task list (smoke tests)")
    ap.add_argument("--rounds", type=int, default=None)
    ap.add_argument("--reps", default="", help="stage 2 replication (user 2026-12-22): comma-separated seed indices; "
                    "run i uses seed tag s2:<task>:<mode>:rep<i> and the directory <task>/<mode>_rep<i>")
    ap.add_argument("--stage1-playbook", default=None, help="stage-1 playbook to copy for the with-playbook arm")
    ap.add_argument("--parallel", type=int, default=2, help="stage 2: runs at a time")
    args = ap.parse_args(argv)
    out = Path(args.out)
    bases = [x.strip() for x in open(args.endpoints) if x.strip()]
    if args.stage == 1:
        d = out / "stage1"
        d.mkdir(parents=True, exist_ok=True)
        llm = ToolLLM(bases, d / "calls.jsonl")
        pb = Playbook(d / "playbook.json")
        # user 2026-12-05: finish PIDTuning and abz with all 6 rounds, then continue holographic_multifocus and
        # QuadrupedGait (stopped after 2 rounds) for rounds 3-6 from their saved state
        tasks = args.tasks.split(",") if args.tasks else STAGE1_CONTINUATION_ORDER
        res = []
        for tid in tasks:
            s = run_task(tid, d / tid.replace("/", "__"), llm, pb, args.rounds or 6, f"s1:{tid}", patience=None)
            flag = d / tid.replace("/", "__") / f"grouped_r{s['rounds']}.flag"
            if not flag.exists():
                group_playbook(llm, pb, tid)
                flag.write_text("ok")
            res.append(s)
            print(json.dumps({k: s[k] for k in ("task", "start_score", "best_after_base", "final_best", "rounds",
                                                 "accepted")}), flush=True)
        json.dump(res, open(d / "stage1_summary.json", "w"), indent=1, default=str)
    else:
        d = out / "stage2"
        d.mkdir(parents=True, exist_ok=True)
        llm = ToolLLM(bases, d / "calls.jsonl")
        s1 = Playbook(Path(args.stage1_playbook) if args.stage1_playbook else out / "stage1" / "playbook.json")
        tasks = args.tasks.split(",") if args.tasks else stage2_tasks()
        reps = [int(x) for x in args.reps.split(",") if x.strip()] or [0]
        jobs = []
        for rep in reps:
          for tid in tasks:
            for mode in ("empty", "stage1"):
                pdir = d / tid.replace("/", "__") / (mode if rep == 0 else f"{mode}_rep{rep}")
                pdir.mkdir(parents=True, exist_ok=True)
                pb_path = pdir / "playbook.json"
                if mode == "empty":
                    pb = Playbook(pb_path)
                else:
                    pb = Playbook(pb_path) if pb_path.exists() else s1.copy_to(pb_path)
                jobs.append((tid, mode, pdir / "run", pb, rep))
        def one(j):
            tag = f"s2:{j[0]}:{j[1]}" + (f":rep{j[4]}" if j[4] else "")
            try:
                return {**run_task(j[0], j[2], llm, j[3], args.rounds or 5, tag, patience=None), "mode": j[1],
                        "rep": j[4]}
            except Exception as e:  # noqa: BLE001 - one failed run must not lose the others
                import traceback
                return {"task": j[0], "mode": j[1], "rep": j[4], "error": f"{type(e).__name__}: {str(e)[:1000]}",
                        "traceback": traceback.format_exc()[-3000:]}
        name = "stage2_summary.json" if reps == [0] else f"stage2_summary_reps{'_'.join(map(str, reps))}.json"
        res = []
        with ThreadPoolExecutor(args.parallel) as ex:
            for r in ex.map(one, jobs):
                res.append(r)
                json.dump(res, open(d / name, "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
