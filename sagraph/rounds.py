"""One round, repeated (design doc 2.2; R2a, R2b, R2c, R3, R5) - shared by Frontier-Eng and tau2.

  1 observe   the adapter's latest window of the main line (records of the current graph);
  2 diagnose  symptom shares of that window, symptom weights f * 2^m (sagraph.weights.SymptomTracker);
  3 derive    the planner returns 3 candidates; the top-ranked matching playbook entry (applicable, not yet tried on
              this task) is a 4th;
  4 trial     every candidate and a no-change control run from the same state on the same data (adapter.trial);
  5 select    adapter.select: the best candidate, accepted only if it beats the control on the deciding measure;
  6 freeze    the accepted patch is applied and the whole graph frozen; every candidate tried, winner or loser, is
              written to the playbook; the adapter continues the main line (adapter.commit);
  7 repeat    at most max_rounds; stop after `patience` rounds in a row without acceptance.
Everything is logged per round (rounds.jsonl) including the planner's replies verbatim and the frozen-node check.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from sagraph import design as D
from sagraph import planner as P
from sagraph.graph import Graph, apply_patch, frozen_unchanged, n_changes, rename_new_nodes, validate_patch
from sagraph.playbook import Playbook
from sagraph.weights import SymptomTracker

EXPLORE_TRIGGERS = ("stagnation", "flat")
MAX_LOST = 3


def grow(adapter, graph: Graph, playbook: Playbook, out: Path, max_rounds: int, patience: int | None = 2,
         task_tag: str = "", start_round: int = 0, prior_rounds: list | None = None) -> tuple[Graph, list]:
    """patience=None: never stop early (single-task growth; user 2026-12-05: the 2-rounds-without-acceptance stop
    applies only when growing over a set of tasks). prior_rounds: rounds.jsonl records of rounds already completed
    on this task (continuation): the symptom tracker (windows, targeted categories -> unresolved counts m) and the
    playbook entries already tried as the 4th candidate are restored from them."""
    out.mkdir(parents=True, exist_ok=True)
    tracker = SymptomTracker(adapter.categories)
    tried_pb: set = set()
    for pr in prior_rounds or []:
        for row in pr["symptoms"]:
            tracker.add_category(row["category"])
        tracker.observe({row["category"]: row["share"] for row in pr["symptoms"]})
        tracker.mark_targeted({c["target_symptom"] for c in pr["candidates"]})
        tried_pb |= {c["playbook_id"] for c in pr["candidates"] if c.get("playbook_id")}
    # adapter options (Frontier-Eng, user 2026-12-22; defaults keep the earlier behaviour used by tau2):
    #   explore_policy "no_accept_or_flat": exploration is required after a round without acceptance or when "flat"
    #     is present, and the exploration candidate must add a node type/impl not yet tried for its symptom;
    #   max_planner_asks: planner asks per derivation; repeat_lost_rounds: a round whose planner output gave no legal
    #     candidate is derived again (new seed) up to this many times before it counts as a round.
    policy = getattr(adapter, "explore_policy", "unresolved")
    max_asks = getattr(adapter, "max_planner_asks", 2)
    max_repeat = getattr(adapter, "repeat_lost_rounds", 0)
    # design rules M1-M5 (2026-12-24): only when the adapter sets growth_options (NewtonBench); otherwise unchanged
    opts = getattr(adapter, "growth_options", None)
    if opts is not None:
        max_asks, max_repeat = opts.max_planner_asks, opts.repeat_lost_rounds
        if opts.slots_by_code:
            policy = "slots"          # M2b replaces the exploration rule: unresolved symptoms need a new node type
    domain = getattr(adapter, "domain", "")
    tried_types: dict = {}
    last_accepted = None
    for pr in prior_rounds or []:
        for c in pr["candidates"]:
            tried_types.setdefault(c.get("target_symptom"), set()).update(P.added_types(c))
        last_accepted = bool(pr["decision"].get("accepted"))
    stall, hist = 0, []
    # NewtonBench (opts set, 2027-01-02): a round lost to invalid planner output (no legal candidate after all
    # repeats) does not count - neither toward max_rounds nor toward patience; at most MAX_LOST such rounds per call
    extra, lost_rounds = 0, 0
    rnd = start_round - 1
    while True:
        rnd += 1
        if rnd >= start_round + max_rounds + extra:
            break
        t0 = time.time()
        tag = f"{task_tag}:r{rnd}"
        # 1-2 observe, diagnose
        window = adapter.window()
        shares = adapter.shares(window)
        tracker.observe(shares)
        table = tracker.table()
        weights = tracker.weights()
        ranked = [r["category"] for r in table if r["weight"] > 0]
        top2 = ranked[:2]
        use_pb = opts is None or opts.use_playbook
        matches = playbook.matching(ranked) if use_pb else []
        slots = None
        if opts is not None and opts.slots_by_code:
            unres_last = D.unresolved_last_round(tracker) if opts.weighted_slots else []
            slots = D.assign_slots(table, opts.n_slots, rnd, unres_last, opts.weighted_slots)
        mem_rows = D.memory_rows(list(prior_rounds or []) + hist) if opts is not None else []
        memory = D.memory_text(mem_rows) if opts is not None and opts.tried_memory else None
        rejected = [r for r in mem_rows if r["status"] in ("rejected", "voided")]
        # user fix 6 (2026-12-08): once "stagnation" or "flat" has gone one round unresolved (m >= 1), at least one
        # candidate must deliberately move far from the current best (it may start from another state)
        # unresolved for a round = present in the previous round's window and not down by 30% in this one (whether
        # or not a candidate aimed at it), or counted in m
        prev = tracker.windows[-2] if len(tracker.windows) >= 2 else {}
        unres = [r["category"] for r in table if r["category"] in EXPLORE_TRIGGERS and (
            r["unresolved_rounds"] >= 1 or (prev.get(r["category"], 0) > 0
                                            and r["share"] > 0.7 * prev.get(r["category"], 0)))]
        explore = (", ".join(unres) + " unresolved for at least one round") if unres else ""
        tt = None
        if policy == "slots":
            explore, tt = "", {k: set(v) for k, v in tried_types.items()}
        if policy == "no_accept_or_flat":
            why = []
            if last_accepted is False:
                why.append("the previous round accepted nothing")
            if any(r["category"] == "flat" and r["share"] > 0 for r in table):
                why.append("the \"flat\" symptom is present")
            explore = "; ".join(why)
            tt = {k: set(v) for k, v in tried_types.items()}
        # 3 derive (a derivation without any legal candidate is repeated with a new seed, up to max_repeat times)
        plog = []
        lost = []
        for rep in range(max_repeat + 1):
            adapter.planner_repeat = rep
            try:
                res = P.derive(adapter.chat_planner, adapter.purpose, graph, adapter.catalog, adapter.catalog_text,
                               adapter.symptoms_text(table, window), adapter.playbook_text(matches),
                               list(tracker.categories), top2, log=plog.append, explore=explore,
                               start_options=getattr(adapter, "start_options", ""), max_asks=max_asks,
                               tried_types=tt, slots=slots, rejected=rejected if slots is not None else None,
                               memory=memory,
                               repeat_threshold=opts.repeat_similarity if opts is not None else 0.9)
            except Exception as e:  # noqa: BLE001 - planner unreachable: the round has no fresh candidates (logged)
                plog.append({"error": f"{type(e).__name__}: {str(e)[:500]}"})
                res = {"candidates": [], "dropped": [], "set_violations": ["planner call failed"],
                       "new_categories": [], "raw": [], "usage": [], "fix_requested": False}
            if res["candidates"] or rep == max_repeat:
                break
            lost.append({"repeat": rep, "raw": res["raw"], "dropped": res["dropped"],
                         "set_violations": res["set_violations"], "usage": res["usage"]})
            plog.append({"lost_derivation": rep, "note": "no legal candidate; derived again with a new seed"})
        adapter.planner_repeat = 0
        for nc in res["new_categories"]:
            try:
                if nc.get("name") and adapter.add_category(nc):
                    tracker.add_category(nc["name"])
            except Exception as e:  # noqa: BLE001
                plog.append({"new_category_error": f"{nc.get('name')}: {type(e).__name__}: {str(e)[:300]}"})
        keep = []
        for c in res["candidates"]:      # a candidate aimed at a proposed category that was not added is dropped
            if c.get("target_symptom") in tracker.categories:
                keep.append(c)
            else:
                res["dropped"].append({"candidate": c, "problems": ["target category was not added (no valid "
                                                                    "detection rule or prompt)"]})
        res["candidates"] = keep
        arms = []
        for i, c in enumerate(res["candidates"]):
            arms.append({"label": f"cand{i + 1}", "source": "planner", "cand": c,
                         "graph": apply_patch(graph, c["changes"], c.get("prompts") or {}, tag=tag)})

        rewrite = opts is not None and opts.playbook_rewrite

        def applicable(e, _g=graph):
            # doc 3: the playbook is written from the first task on and USED from the second task on - an entry is
            # offered only if it has evidence from another task (on its own task it was already tried, won or lost)
            if not any(r.get("task") != adapter.task_id for r in e.get("evidence", [])):
                return False
            if rewrite and D.needs_rewrite(e, _g, domain):
                return True              # M5: recorded on another graph or domain - the planner rewrites it first
            ch, pr = rename_new_nodes(e["branch"]["changes"], e["branch"].get("prompts") or {}, set(_g.nodes),
                                      f"pb{rnd}_")
            try:
                return not validate_patch(_g, apply_patch(_g, ch, pr), adapter.catalog)
            except Exception:  # noqa: BLE001 - not applicable to this graph
                return False

        pb = playbook.top_candidate(ranked, applicable, exclude=tried_pb) if use_pb else None
        if pb is not None:
            tried_pb.add(pb["id"])
            orig = {"changes": pb["branch"]["changes"], "prompts": pb["branch"].get("prompts") or {},
                    "domain": pb["branch"].get("domain"), "graph_signature": pb["branch"].get("graph_signature"),
                    "depends_on": pb["branch"].get("depends_on")}
            rw = None
            if rewrite and D.needs_rewrite(pb, graph, domain):
                rw = D.rewrite_entry(adapter.chat_planner, pb, graph, adapter.catalog, adapter.catalog_text, domain,
                                     max_asks=max_asks, log=plog.append)
                if rw is None:
                    plog.append({"playbook_rewrite_failed": pb["id"]})
            if rw is not None or not (rewrite and D.needs_rewrite(pb, graph, domain)):
                src_ch, src_pr = (rw["changes"], rw["prompts"]) if rw else (orig["changes"], orig["prompts"])
                ch, pr = rename_new_nodes(src_ch, src_pr, set(graph.nodes), f"pb{rnd}_")
                c = {"target_symptom": pb["symptom"]["category"], "aspect": pb["branch"].get("aspect"),
                     "why": f"playbook entry {pb['id']} ({pb['stats']['wins']}/{pb['stats']['tries']} wins, mean "
                            f"effect {pb['stats']['mean_effect']:+.4f}, {pb['stats']['status']})"
                            + ("; rewritten for this graph" if rw else ""),
                     "changes": ch, "prompts": pr, "playbook_id": pb["id"], "n_changes": n_changes(ch)}
                if opts is not None:
                    c["playbook_original"] = orig
                    c["playbook_rewritten"] = ({"changes": rw["changes"], "prompts": rw["prompts"],
                                                "note": rw["note"]} if rw else None)
                arms.append({"label": "playbook", "source": "playbook", "cand": c,
                             "graph": apply_patch(graph, ch, pr, tag=tag)})
        if not arms:                     # nothing to try: a round without acceptance, graph unchanged
            stall += 1
            rec = {"round": tag, "graph_before": graph.to_json(), "graph_after": graph.to_json(), "symptoms": table,
                   "weights": weights, "top2": top2, "window_steps": len(window), "explore_required": explore,
                   "planner": {"replies": res["raw"], "log": plog, "dropped": res["dropped"],
                               "set_violations": res["set_violations"], "usage": res["usage"],
                               "lost_derivations": lost},
                   "slots": slots, "growth_options": opts.to_json() if opts is not None else None,
                   "candidates": [], "decision": {"accepted": False, "best": None, "measure": None,
                                                  "note": "no legal candidate; no trial"},
                   "frozen_check_problems": [], "seconds": round(time.time() - t0)}
            with open(out / "rounds.jsonl", "a") as f:
                f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
            hist.append(rec)
            last_accepted = False
            if opts is not None and lost_rounds < MAX_LOST:
                lost_rounds += 1
                extra += 1
                stall -= 1
                rec["not_counted"] = True
                with open(out / "rounds.jsonl", "r+") as f:     # mark the logged record as not counted
                    lines = f.read().splitlines()
                    lines[-1] = json.dumps(rec, ensure_ascii=False, default=str)
                    f.seek(0)
                    f.write("\n".join(lines) + "\n")
                    f.truncate()
            if patience is not None and stall >= patience:
                break
            continue
        tracker.mark_targeted({a["cand"]["target_symptom"] for a in arms})
        for a in arms:
            tried_types.setdefault(a["cand"].get("target_symptom"), set()).update(P.added_types(a["cand"]))
        # 4 trial (control + candidates, same start state)
        results = adapter.trial(graph, arms, rnd)
        # 5 select
        dec = adapter.select(results, arms, weights)
        # 6 freeze, playbook, continue
        before = graph
        if dec["accepted"]:
            win = next(a for a in arms if a["label"] == dec["best"])
            graph = win["graph"].copy()
            graph.history.append({"round": tag, "label": win["label"], "source": win["source"],
                                  "changes": win["cand"]["changes"], "prompts": win["cand"].get("prompts") or {}})
            if opts is None or opts.freeze:
                graph.freeze(tag)
            stall = 0
        else:
            stall += 1
        last_accepted = bool(dec["accepted"])
        frozen_problems = frozen_unchanged(before, graph)
        for a in (arms if use_pb else []):
            ev = dec["per_arm"][a["label"]]
            c = a["cand"]
            br = {"changes": c["changes"], "prompts": c.get("prompts") or {}, "aspect": c.get("aspect")}
            if opts is not None:         # M5: what the entry depends on and where it was recorded
                br.update({"depends_on": [f"{h.get('round')}:{h.get('label')}" for h in before.history],
                           "domain": domain, "graph_signature": D.graph_signature(before),
                           "graph_nodes": sorted(before.nodes)})
            playbook.record(
                {"category": c["target_symptom"], "description": adapter.category_description(c["target_symptom"]),
                 "detect": adapter.category_detect(c["target_symptom"])},
                br,
                {"task": adapter.task_id, "round": tag, "candidate": ev["result"], "control": dec["control_result"],
                 "measure": dec["measure"], "effect": ev["effect"], "win": ev["win"], "label": a["label"],
                 "accepted": dec["accepted"] and a["label"] == dec["best"], "voided": ev.get("voided")},
                source=a["source"])
        adapter.commit(results, dec, graph)
        rec = {"round": tag, "graph_before": before.to_json(), "graph_after": graph.to_json(),
               "symptoms": table, "weights": weights, "top2": top2, "window_steps": len(window),
               "explore_required": explore,
               "planner": {"input": {"top_symptoms": table[:5], "playbook_matches": [m["id"] for m in matches],
                                     "graph_nodes": list(before.nodes)},
                           "replies": res["raw"], "log": plog, "dropped": res["dropped"],
                           "set_violations": res["set_violations"], "new_categories": res["new_categories"],
                           "usage": res["usage"], "fix_requested": res["fix_requested"],
                           "lost_derivations": lost},
               "candidates": [{"label": a["label"], "source": a["source"], **{k: a["cand"].get(k) for k in (
                   "target_symptom", "aspect", "aspect_replacement_reason", "why", "changes", "prompts",
                   "n_changes", "playbook_id", "explore", "start_from", "slot", "slot_spec", "playbook_original",
                   "playbook_rewritten")}} for a in arms],
               "slots": slots, "growth_options": opts.to_json() if opts is not None else None,
               "decision": dec, "frozen_check_problems": frozen_problems, "seconds": round(time.time() - t0)}
        with open(out / "rounds.jsonl", "a") as f:
            f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
        hist.append(rec)
        graph.save(out / f"graph_after_r{rnd}.json")
        if patience is not None and stall >= patience:
            break
    return graph, hist
