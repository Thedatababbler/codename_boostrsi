"""Unit tests for the design rules M1-M5 (sagraph.design) and their wiring into sagraph.rounds."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sagraph import design as D
from sagraph import planner as P
from sagraph.graph import END, Edge, Graph, Node
from sagraph.weights import SymptomTracker

CATALOG = {"tool": {"run_tool": {}},
           "skill": {"skill": {"allowed_tools": lambda v: True, "max_tool_calls": lambda v: 0 <= v <= 30,
                               "output": lambda v: True}},
           "check": {"cond": {}}, "agent_tools": {"t1", "t2"}, "placeholders": set()}


def base_graph():
    return Graph("g", "a", [Node("a", "skill", "skill", {"allowed_tools": [], "max_tool_calls": 0}, "p_a"),
                            Node("b", "tool", "run_tool", {})],
                 [Edge("a", "b"), Edge("b", END)], {"p_a": "do it"})


def table(**shares):
    tr = SymptomTracker(list(shares))
    tr.observe(shares)
    return tr.table(), tr


# ---- M1 / M2a/b: slots ------------------------------------------------------------------------------------------
def test_three_slots_take_three_aspects_and_top_symptom_gets_one():
    t, _ = table(x=0.6, y=0.3, z=0.1)
    s = D.assign_slots(t, 3, rnd=0)
    assert sorted(x["aspect"] for x in s) == ["A", "B", "C"]
    assert "x" in [x["symptom"] for x in s]
    t2, _ = table(x=0.05, y=0.9, z=0.9)
    s2 = D.assign_slots(t2, 3, rnd=1)
    assert len(s2) == 3 and {x["symptom"] for x in s2} >= {"y", "z"}


def test_slots_in_proportion_to_weight():
    t, _ = table(x=0.8, y=0.2)
    syms = [x["symptom"] for x in D.assign_slots(t, 3, rnd=0)]
    assert syms.count("x") == 2 and syms.count("y") == 1


def test_highest_weight_always_gets_a_slot_even_when_rounding_would_drop_it():
    t, _ = table(a=0.34, b=0.33, c=0.33, d=0.32)
    assert "a" in [x["symptom"] for x in D.assign_slots(t, 3, rnd=0)]


def test_unresolved_symptom_gets_an_extra_slot_and_a_new_type():
    tr = SymptomTracker(["x", "y"])
    tr.observe({"x": 0.5, "y": 0.5})
    tr.mark_targeted({"y"})
    tr.observe({"x": 0.5, "y": 0.45})       # y targeted, fell by only 10%: unresolved, weight doubles
    assert D.unresolved_last_round(tr) == ["y"]
    s = D.assign_slots(tr.table(), 3, rnd=1, unresolved=D.unresolved_last_round(tr))
    ys = [x for x in s if x["symptom"] == "y"]
    assert len(ys) >= 2 and sum(x["require_new_type"] for x in ys) == 1
    assert tr.weights()["y"] == pytest.approx(0.9)


def test_uniform_slots_for_no_weights_ablation():
    t, _ = table(x=0.9, y=0.05, z=0.05)
    syms = [x["symptom"] for x in D.assign_slots(t, 3, rnd=0, weighted=False)]
    assert sorted(syms) == ["x", "y", "z"]


def test_single_candidate_ablation_rotates_aspect():
    t, _ = table(x=0.5)
    assert [D.assign_slots(t, 1, rnd=r)[0]["aspect"] for r in range(3)] == ["A", "B", "C"]


# ---- M1: slot checks --------------------------------------------------------------------------------------------
def cand(aspect, sym, changes, prompts=None, slot=None):
    c = {"target_symptom": sym, "aspect": aspect, "why": "w", "changes": changes, "prompts": prompts or {}}
    if slot:
        c["slot"] = slot
    return c


TOOL_ADD = [{"op": "add_node", "node": {"id": "t", "type": "tool", "impl": "run_tool", "params": {}}},
            {"op": "insert", "edge": {"src": "a", "when": None}, "path": ["t"]}]
BUDGET_ADD = [{"op": "add_node", "node": {"id": "s", "type": "skill", "impl": "skill", "prompt": "p_s",
                                          "params": {"max_tool_calls": 3}}},
              {"op": "insert", "edge": {"src": "a", "when": None}, "path": ["s"]}]


def slots3():
    return [{"slot": 1, "aspect": "A", "symptom": "x", "require_new_type": False, "reason": ""},
            {"slot": 2, "aspect": "B", "symptom": "x", "require_new_type": False, "reason": ""},
            {"slot": 3, "aspect": "C", "symptom": "y", "require_new_type": True, "reason": ""}]


def test_slot_mismatch_is_invalid():
    g = base_graph()
    cs = [cand("A", "x", TOOL_ADD), cand("C", "x", BUDGET_ADD, {"p_s": "q"}), cand("C", "x", BUDGET_ADD,
                                                                                  {"p_s": "q"})]
    per, se = D.check_slot_candidates(g, cs, CATALOG, ["x", "y"], slots3(), {}, [])
    assert per[0] == []
    assert any("aspect is 'C'" in e for e in per[1])
    assert any("targets y" in e for e in per[2])


def test_aspect_needs_evidence_in_changes():
    g = base_graph()
    s = [{"slot": 1, "aspect": "A", "symptom": "x", "require_new_type": False, "reason": ""}]
    per, _ = D.check_slot_candidates(g, [cand("A", "x", BUDGET_ADD, {"p_s": "q"})], CATALOG, ["x"], s, {}, [])
    assert any("no change of aspect A" in e for e in per[0])
    assert D.aspect_evidence(cand("B", "x", BUDGET_ADD, {"p_s": "q"})) >= {"B", "C"}


def test_required_new_type():
    g = base_graph()
    s = [{"slot": 1, "aspect": "A", "symptom": "y", "require_new_type": True, "reason": ""}]
    per, _ = D.check_slot_candidates(g, [cand("A", "y", TOOL_ADD)], CATALOG, ["y"], s,
                                     {"y": {("tool", "run_tool")}}, [])
    assert any("not yet tried" in e for e in per[0])
    per, _ = D.check_slot_candidates(g, [cand("A", "y", TOOL_ADD)], CATALOG, ["y"], s, {"y": set()}, [])
    assert per[0] == []


def test_repeat_of_rejected_is_invalid_but_different_content_is_not():
    g = base_graph()
    s = [{"slot": 1, "aspect": "B", "symptom": "x", "require_new_type": False, "reason": ""}]
    rej = [{**cand("B", "x", BUDGET_ADD, {"p_s": "use fewer calls and stop early when the fit is good"}),
            "round": "r0", "label": "cand2"}]
    same = cand("B", "x", BUDGET_ADD, {"p_s": "use fewer calls and stop early when the fit is good."})
    per, _ = D.check_slot_candidates(g, [same], CATALOG, ["x"], s, {}, rej)
    assert any("repeats a rejected candidate" in e for e in per[0])
    other = cand("B", "x", BUDGET_ADD, {"p_s": "vary one variable at a time over three decades, then fit"})
    per, _ = D.check_slot_candidates(g, [other], CATALOG, ["x"], s, {}, rej)
    assert per[0] == []


def test_planner_asked_again_on_slot_mismatch_up_to_three_times():
    g = base_graph()
    s = [{"slot": 1, "aspect": "A", "symptom": "x", "require_new_type": False, "reason": ""}]
    bad = json.dumps({"candidates": [cand("B", "x", BUDGET_ADD, {"p_s": "q"})]})
    good = json.dumps({"candidates": [cand("A", "x", TOOL_ADD)]})
    replies = iter([bad, bad, good])
    calls = []

    def chat(m):
        calls.append(m)
        return {"content": next(replies), "usage": {}}

    r = P.derive(chat, "p", g, CATALOG, "cat", "sym", "", ["x"], ["x"], max_asks=3, slots=s, rejected=[],
                 memory="(none yet)")
    assert len(calls) == 3 and len(r["candidates"]) == 1 and r["candidates"][0]["slot"] == 1
    prompt = calls[0][1]["content"]
    assert "slot 1: aspect A" in prompt and "Candidates tried so far" in prompt
    assert "take A, B and C" not in prompt


# ---- M2c / M3 ---------------------------------------------------------------------------------------------------
def test_weighted_task_mean_weights_hard_tasks_more():
    r = D.weighted_task_mean({"easy": 1.0, "hard": 0.0}, {"easy": 0.9, "hard": 0.1})
    assert r["unweighted"] == 0.5 and r["weighted"] < 0.5


def test_replicated_acceptance_needs_margin_and_two_of_three_seeds():
    ctrl = [0.50, 0.50, 0.50]
    d = D.replicated_decision(ctrl, {"c1": [0.56, 0.49, 0.48], "c2": [0.52, 0.53, 0.49]})
    assert d["best"] == "c2" and d["per_arm"]["c2"]["seed_wins"] == 2 and d["accepted"]
    d = D.replicated_decision(ctrl, {"c1": [0.70, 0.45, 0.45]})     # mean higher but wins only 1 of 3
    assert not d["accepted"]
    d = D.replicated_decision([1.0, 1.0, 1.0], {"c1": [1.005, 1.005, 1.005]})   # below 1% of |control|
    assert not d["accepted"]


# ---- M4 / M5 ----------------------------------------------------------------------------------------------------
def test_memory_lists_accepted_rejected_and_voided():
    rec = {"round": "t:r0", "candidates": [{"label": "cand1", **cand("A", "x", TOOL_ADD)},
                                           {"label": "cand2", **cand("B", "x", BUDGET_ADD)}],
           "decision": {"accepted": True, "best": "cand1", "control_result": 0.4,
                        "per_arm": {"cand1": {"result": 0.6, "effect": 0.2}, "cand2": {"result": 0.0, "effect": -0.4}},
                        "voided_arms": {"cand2": {"reason": "same verdict 30/30"}}}}
    rows = D.memory_rows([rec])
    assert [r["status"] for r in rows] == ["accepted", "voided"]
    txt = D.memory_text(rows)
    assert "tool/run_tool" in txt and "same verdict" in txt and "vs control 0.4" in txt


def test_playbook_rewrite_when_domain_differs():
    g = base_graph()
    entry = {"id": "pb000", "symptom": {"category": "x"},
             "branch": {"changes": TOOL_ADD, "prompts": {}, "aspect": "A", "domain": "other",
                        "graph_signature": "zzz", "depends_on": ["r0:cand1"], "graph_nodes": ["a", "b"]}}
    assert D.needs_rewrite(entry, g, "here")
    replies = iter(['{"changes": [{"op": "set_params", "node": "a", "params": {}}]}',
                    json.dumps({"changes": TOOL_ADD, "prompts": {}, "note": "re-anchored"})])
    r = D.rewrite_entry(lambda m: {"content": next(replies)}, entry, g, CATALOG, "cat", "here")
    assert r is not None and r["note"] == "re-anchored" and len(r["raw"]) == 2
    same = {**entry, "branch": {**entry["branch"], "domain": "here", "graph_signature": D.graph_signature(g)}}
    assert not D.needs_rewrite(same, g, "here")


def test_ablation_flags():
    assert D.GrowthOptions.for_ablation("no_weights").weighted_slots is False
    assert D.GrowthOptions.for_ablation("single_candidate").n_slots == 1
    assert D.GrowthOptions.for_ablation("no_freeze").freeze is False
    assert D.GrowthOptions.for_ablation("no_playbook").use_playbook is False
    with pytest.raises(ValueError):
        D.GrowthOptions.for_ablation("nonsense")


# ---- wiring into rounds.grow ------------------------------------------------------------------------------------
class _StubAdapter:
    """Minimal adapter: the planner fills each slot from the prompt; arm B wins on all 3 seeds."""

    def __init__(self, opts):
        self.categories, self.task_id, self.domain, self.purpose = ["x", "y"], "t1", "dom", "p"
        self.catalog, self.catalog_text, self.growth_options = CATALOG, "cat", opts
        self.prompts_seen, self.n = [], 0

    def window(self):
        return [1]

    def shares(self, window):
        return {"x": 0.6, "y": 0.4}

    def symptoms_text(self, table, window):
        return "s"

    def playbook_text(self, matches):
        return ""

    def chat_planner(self, msgs):
        import re
        txt = msgs[1]["content"]
        self.prompts_seen.append(txt)
        self.n += 1
        cands = []
        for k, a, s in re.findall(r"slot (\d+): aspect ([ABC]) = .*?; target symptom (\w+)", txt):
            i = f"n{self.n}_{k}"
            if a == "A":
                ch = [{"op": "add_node", "node": {"id": i, "type": "tool", "impl": "run_tool", "params": {}}},
                      {"op": "insert", "edge": {"src": "a", "when": None}, "path": [i]}]
                pr = {}
            else:
                ch = [{"op": "add_node", "node": {"id": i, "type": "skill", "impl": "skill", "prompt": f"p{i}",
                                                  "params": {"max_tool_calls": 2 if a == "B" else 0}}},
                      {"op": "insert", "edge": {"src": "a", "when": None}, "path": [i]}]
                pr = {f"p{i}": f"prompt {a} {self.n} {k} " + "x" * (self.n * 7)}
            cands.append({"slot": int(k), "target_symptom": s, "aspect": a, "why": "w", "changes": ch,
                          "prompts": pr})
        return {"content": json.dumps({"candidates": cands}), "usage": {}}

    def add_category(self, nc):
        return False

    def category_description(self, c):
        return c

    def category_detect(self, c):
        return {}

    def trial(self, graph, arms, rnd):
        return {a["label"]: a for a in arms}

    def select(self, results, arms, weights):
        sc = {a["label"]: ([0.6, 0.6, 0.6] if a["cand"]["aspect"] == "B" else [0.4, 0.4, 0.4]) for a in arms}
        d = D.replicated_decision([0.5, 0.5, 0.5], sc)
        per = {k: {"result": v["mean"], "effect": v["effect"], "win": v["win"]} for k, v in d["per_arm"].items()}
        return {"accepted": d["accepted"], "best": d["best"], "measure": "mean_score", "control_result": 0.5,
                "per_arm": per}

    def commit(self, results, dec, graph):
        pass


@pytest.mark.parametrize("ablation", ["", "no_freeze", "no_playbook", "single_candidate"])
def test_grow_with_design_options(tmp_path, ablation):
    from sagraph.playbook import Playbook
    from sagraph.rounds import grow
    ad = _StubAdapter(D.GrowthOptions.for_ablation(ablation))
    pb = Playbook(tmp_path / "pb.json")
    g, hist = grow(ad, base_graph(), pb, tmp_path / "out", max_rounds=2, patience=None, task_tag="t1")
    n = 1 if ablation == "single_candidate" else 3
    assert all(len(h["slots"]) == n for h in hist)
    assert "Candidates tried so far" in ad.prompts_seen[-1]
    if ablation != "single_candidate" or hist[0]["slots"][0]["aspect"] == "B":
        assert hist[0]["decision"]["accepted"]
        assert bool(g.frozen_nodes) == (ablation != "no_freeze")
    if ablation == "no_playbook":
        assert pb.entries == []
    elif ablation == "":
        assert pb.entries and pb.entries[0]["branch"]["domain"] == "dom" and "graph_signature" in pb.entries[0][
            "branch"]
        assert "[accepted]" in ad.prompts_seen[-1]
