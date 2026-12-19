"""Stage-1 selection (largest weighted train gain; accept iff above the control on weighted train AND heldout mean not
below the current graph's), voiding of constant checks, playbook win = success improvement only."""
from fakes import CAND_A, CAND_C

from sagraph.graph import apply_patch
from tau.sa.adapter import TauAdapter, void_check
from tau.sa.graph_agent import base_graph

TRAIN = ["t1", "t2", "t3"]
HELD = ["h1", "h2"]
SEEDS = [11, 22]


def rows(agent, succ: dict, tasks, verdicts=None):
    """succ: task -> number of successes out of len(SEEDS)."""
    out = []
    for s_i, s in enumerate(SEEDS):
        for t in tasks:
            out.append({"agent": agent, "domain": "retail", "task": t, "seed": s, "success": s_i < succ[t],
                        "agent_side_tokens": 100, "agent_side_calls": 3, "user_tokens": 50, "user_calls": 2,
                        "check_verdicts": (verdicts or {}).get((t, s), {})})
    return out


class StubEval:
    def __init__(self, held):
        self.held, self.runs = held, 0
        self.store = None

    def run(self, units):
        self.runs += 1
        return {u: r for u in units for r in self.held if r["task"] == u[2] and r["seed"] == u[3]}


def adapter(held_rows):
    ad = TauAdapter.__new__(TauAdapter)
    ad.ev = StubEval(held_rows)
    ad.domain, ad.train, ad.seeds, ad.heldout = "retail", TRAIN, SEEDS, HELD
    ad.weighted, ad.void_rule = True, "all"
    ad.cur_train = rows("ctrl", {"t1": 2, "t2": 1, "t3": 0}, TRAIN)
    ad.cur_heldout = rows("ctrl", {"h1": 1, "h2": 1}, HELD)
    ad._w = ad.task_weights()
    g = base_graph()
    ad._arm_graph = {"control": g, "cand1": apply_patch(g, CAND_A["changes"]),
                     "cand2": apply_patch(g, CAND_C["changes"], CAND_C["prompts"])}
    ad._agents = {k: k for k in ad._arm_graph}
    return ad


def arms():
    return [{"label": "cand1"}, {"label": "cand2"}]


def test_weights_favour_failed_tasks():
    ad = adapter([])
    assert ad._w["t3"] > ad._w["t2"] > ad._w["t1"]
    assert abs(sum(ad._w.values()) - 1) < 1e-9


def test_accept_when_train_and_heldout_pass(monkeypatch):
    held = rows("cand2", {"h1": 1, "h2": 1}, HELD)
    ad = adapter(held)
    monkeypatch.setattr("tau.sa.adapter.register_graph", lambda g, d: "cand2")
    res = {"control": ad.cur_train, "cand1": rows("cand1", {"t1": 2, "t2": 2, "t3": 0}, TRAIN),
           "cand2": rows("cand2", {"t1": 1, "t2": 1, "t3": 1}, TRAIN)}       # cand2: lower raw, higher weighted
    d = ad.select(res, arms(), {})
    assert d["best"] == "cand2" and d["accepted"] and d["heldout"]["ok"]
    assert d["arms"]["cand2"]["weighted"] > d["arms"]["cand1"]["weighted"]
    assert d["per_arm"]["cand1"]["win"] and d["per_arm"]["cand2"]["win"]


def test_heldout_below_current_rejects(monkeypatch):
    held = rows("cand2", {"h1": 1, "h2": 0}, HELD)
    ad = adapter(held)
    monkeypatch.setattr("tau.sa.adapter.register_graph", lambda g, d: "cand2")
    res = {"control": ad.cur_train, "cand1": ad.cur_train,
           "cand2": rows("cand2", {"t1": 2, "t2": 1, "t3": 2}, TRAIN)}
    d = ad.select(res, arms(), {})
    assert d["best"] == "cand2" and not d["accepted"] and not d["heldout"]["ok"]
    assert not d["per_arm"]["cand2"]["win"]          # failed the gate: no win
    assert not d["per_arm"]["cand1"]["win"]          # equal to the control: no win


def test_no_gain_no_heldout_run():
    ad = adapter([])
    res = {"control": ad.cur_train, "cand1": ad.cur_train, "cand2": rows("x", {"t1": 0, "t2": 0, "t3": 0}, TRAIN)}
    d = ad.select(res, arms(), {})
    assert not d["accepted"] and d["heldout"] is None and ad.ev.runs == 0
    assert d["per_arm"]["cand2"]["effect"] < 0


def test_constant_check_voids_candidate(monkeypatch):
    ad = adapter(rows("cand1", {"h1": 2, "h2": 2}, HELD))
    monkeypatch.setattr("tau.sa.adapter.register_graph", lambda g, d: "cand1")
    # cand2's model check "pol" said NO every time (12 uses) -> voided although it is best on train
    v_const = {(t, s): {"is_write": "nny", "pol": "nn"} for t in TRAIN for s in SEEDS}
    res = {"control": ad.cur_train, "cand1": rows("cand1", {"t1": 2, "t2": 2, "t3": 1}, TRAIN),
           "cand2": rows("cand2", {"t1": 2, "t2": 2, "t3": 2}, TRAIN, v_const)}
    d = ad.select(res, arms(), {})
    assert d["per_arm"]["cand2"]["voided"] and d["per_arm"]["cand2"]["effect"] == -1.0
    assert not d["per_arm"]["cand2"]["win"] and d["per_arm"]["cand2"]["measured_effect"] > 0
    assert d["best"] == "cand1" and d["accepted"]


def test_void_rules():
    g = apply_patch(base_graph(), CAND_C["changes"], CAND_C["prompts"])
    gate_first_no = [{"check_verdicts": {"is_write": "n" * 10 + "y", "pol": "yn"}}]
    assert void_check(gate_first_no, g, "all") is None
    assert void_check(gate_first_no, g, "first10")["node"] == "is_write"
    few = [{"check_verdicts": {"is_write": "nnn", "pol": "nnn"}}]
    assert void_check(few, g, "all") is None          # fewer than 10 uses: undecided
    frozen = base_graph()                              # no new check node: never voided
    assert void_check([{"check_verdicts": {}}], frozen) is None
