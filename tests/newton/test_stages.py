"""Tests for the NewtonBench stage code (2027-01-02): noise seeding, relay client, voiding, selection with the heldout
gate and the stage-2 confirmation, the paired statistics, and one grow() round through the adapter with fakes."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from sagraph.design import GrowthOptions  # noqa: E402
from sagraph.graph import Edge, Node  # noqa: E402
from sagraph.playbook import Playbook  # noqa: E402
from sagraph.rounds import grow  # noqa: E402

from newton import adapter as AD  # noqa: E402
from newton import agent as A  # noqa: E402
from newton import bench as B  # noqa: E402
from newton import relay as R  # noqa: E402
from newton import stages as ST  # noqa: E402

TID = "m0_gravity/medium/complex_system/v0"


# ---- noise ------------------------------------------------------------------------------------------------------
def test_noise_reproducible_from_seed():
    exps = [{"mass1": 1.0, "mass2": 2.0, "distance": 3.0}, {"mass1": 4.0, "mass2": 5.0, "distance": 6.0}]
    a, _ = B.run_experiments(TID, exps, 1e-4, noise_seed=123)
    b, _ = B.run_experiments(TID, exps, 1e-4, noise_seed=123)
    c, _ = B.run_experiments(TID, exps, 1e-4, noise_seed=124)
    assert json.dumps(a, default=str) == json.dumps(b, default=str)
    assert json.dumps(a, default=str) != json.dumps(c, default=str)


def test_noise_seed_depends_on_run_and_call():
    assert A.noise_seed(TID, 0, 0) == A.noise_seed(TID, 0, 0)
    assert len({A.noise_seed(TID, s, c) for s in range(3) for c in range(3)}) == 9


def test_relay_vars_not_passed_to_child(monkeypatch):
    monkeypatch.setenv("NEWTON_RELAY_KEY", "secret-not-real")
    out = A.run_python("import os; print(repr(os.environ.get('NEWTON_RELAY_KEY')))")
    assert "secret-not-real" not in out and "None" in out


# ---- relay ------------------------------------------------------------------------------------------------------
def test_relay_requires_env(tmp_path, monkeypatch):
    monkeypatch.delenv("NEWTON_RELAY_KEY", raising=False)
    monkeypatch.delenv("NEWTON_RELAY_BASE", raising=False)
    with pytest.raises(SystemExit):
        R.Relay(tmp_path)


def test_relay_version_change_aborts(tmp_path):
    rl = R.Relay(tmp_path, cache_only=True)
    m1 = [{"role": "user", "content": "a"}]
    m2 = [{"role": "user", "content": "b"}]
    for m, served in ((m1, "gpt-6-luna-2026-11"), (m2, "gpt-6-luna-2027-01")):
        with open(tmp_path / "relay_cache.jsonl", "a") as f:
            f.write(json.dumps({"key": rl._key_of(m, 1), "resp": {"content": "x", "served": served, "usage": {}}})
                    + "\n")
    rl = R.Relay(tmp_path, cache_only=True)
    assert rl.chat(m1, "planner", 1)["content"] == "x"
    with pytest.raises(R.VersionChanged):
        rl.chat(m2, "planner", 1)
    assert (tmp_path / "VERSION_ABORT.txt").exists()
    assert "secret" not in (tmp_path / "relay_calls.jsonl").read_text()


# ---- voiding ----------------------------------------------------------------------------------------------------
def _graph_with_check():
    g = A.base_graph(True)
    g.freeze("r0")
    g.nodes["chk"] = Node("chk", "check", "has_law", {})
    return g


def test_void_needs_30_uses_all_same():
    g = _graph_with_check()
    rows = [{"check_verdicts": {"chk": ["yes"] * 10}} for _ in range(3)]
    assert AD.void_check(rows, g)["uses"] == 30
    assert AD.void_check(rows[:2], g) is None                     # 20 uses
    rows[1]["check_verdicts"]["chk"][3] = "no"
    assert AD.void_check(rows, g) is None                         # not the same verdict every time
    g.frozen_nodes.add("chk")
    assert AD.void_check([{"check_verdicts": {"chk": ["yes"] * 40}}], g) is None   # frozen checks never void


# ---- selection --------------------------------------------------------------------------------------------------
class FakeStore:
    """Rows from a table {graph_hash: {task: s}}; seeds add nothing. Records every (graph, tasks, seeds) asked."""

    def __init__(self, score):
        self.score, self.asked, self.n_new = score, [], 0

    def _rows(self, g, tasks, seeds):
        h = AD.graph_hash(g)
        self.asked.append((h, tuple(tasks), tuple(seeds)))
        return [{"graph": h, "task": t, "seed": s, "s": self.score(g, t, s), "label": f"x{s}", "dir": "/nonexistent",
                 "categories": ["own_error_high"] if self.score(g, t, s) < 0.5 else [], "submitted": True,
                 "experiments_used": 5, "python_calls": 3, "tokens": {"prompt": 100, "completion": 10},
                 "check_verdicts": {}, "own_rmsle": 0.1} for s in seeds for t in tasks]

    def run(self, g, tasks, seeds):
        return self._rows(g, tasks, seeds)

    def run_many(self, jobs):
        return {lab: self._rows(g, t, s) for lab, g, t, s in jobs}


def _cand_graph(g, tag):
    c = g.copy()
    c.nodes[tag] = Node(tag, "tool", "notes_read", {"into": tag})
    e = next(x for x in c.edges if x.src == "task")
    c.edges = [x for x in c.edges if x is not e] + [Edge("task", tag), Edge(tag, e.dst)]
    return c


def _adapter(tmp_path, score, heldout=True, confirm=False):
    st = FakeStore(score)
    train = [f"t{i}" for i in range(4)]
    held = [f"h{i}" for i in range(6)] if heldout else None
    ad = AD.NewtonAdapter(st, None, "x", train, [0, 1, 2], tmp_path, None, heldout=held,
                          growth_options=GrowthOptions(),
                          confirm_seeds=(lambda r: [7, 8, 9]) if confirm else None)
    g = A.base_graph(True)
    ad.set_graph(g)
    ad.window()
    return ad, g, st


def test_select_heldout_gate_accepts_clear_gain(tmp_path):
    def score(g, t, s):
        return 0.8 if "c1" in g.nodes else 0.4
    ad, g, _ = _adapter(tmp_path, score)
    arms = [{"label": "cand1", "graph": _cand_graph(g, "c1")}, {"label": "cand2", "graph": _cand_graph(g, "c2")}]
    res = ad.trial(g, arms, 0)
    dec = ad.select(res, arms, {})
    assert dec["best"] == "cand1" and dec["accepted"] and dec["gate"]["kind"] == "heldout"
    assert dec["gate"]["p20"] > 0 and dec["per_arm"]["cand2"]["win"] is False


def test_select_margin_and_heldout_rejection(tmp_path):
    def small(g, t, s):                       # +0.5% on train: below the 1% margin
        return 0.402 if "c1" in g.nodes else 0.4
    ad, g, st = _adapter(tmp_path, small)
    arms = [{"label": "cand1", "graph": _cand_graph(g, "c1")}]
    dec = ad.select(ad.trial(g, arms, 0), arms, {})
    assert not dec["beats_control_on_train"] and not dec["accepted"] and dec["gate"] is None

    def train_only(g, t, s):                  # better on train, worse on heldout
        if "c1" in g.nodes:
            return 0.9 if t.startswith("t") else 0.3
        return 0.4
    ad, g, _ = _adapter(tmp_path / "b", train_only)
    arms = [{"label": "cand1", "graph": _cand_graph(g, "c1")}]
    dec = ad.select(ad.trial(g, arms, 0), arms, {})
    assert dec["beats_control_on_train"] and not dec["accepted"] and not dec["gate"]["ok"]
    assert dec["per_arm"]["cand1"]["win"] is False


def test_select_stage2_confirmation(tmp_path):
    def score(g, t, s):                       # wins on trial seeds 0-2, loses on confirmation seeds 7-9
        if "c1" in g.nodes:
            return 0.6 if s < 5 else 0.2
        return 0.4
    ad, g, _ = _adapter(tmp_path, score, heldout=False, confirm=True)
    arms = [{"label": "cand1", "graph": _cand_graph(g, "c1")}]
    dec = ad.select(ad.trial(g, arms, 0), arms, {})
    assert dec["gate"]["kind"] == "confirm" and dec["gate"]["seeds"] == [7, 8, 9] and not dec["accepted"]


def test_weighted_selection_uses_task_weights(tmp_path):
    # control: t0 0.0, others 1.0. cand1 raises t0 to 0.5 and drops the others to 0.8 (unweighted mean falls,
    # weighted mean rises because t0 carries the highest weight)
    def score(g, t, s):
        if "c1" in g.nodes:
            return 0.5 if t in ("t0", "h0") else 0.8
        return 0.0 if t in ("t0", "h0") else 1.0
    ad, g, _ = _adapter(tmp_path, score, heldout=False)
    arms = [{"label": "cand1", "graph": _cand_graph(g, "c1")}]
    dec = ad.select(ad.trial(g, arms, 0), arms, {})
    assert dec["measure"] == "weighted_s"
    assert dec["arms"]["cand1"]["mean_s"] < dec["arms"]["control"]["mean_s"]
    assert dec["arms"]["cand1"]["weighted_s"] > dec["arms"]["control"]["weighted_s"]


def test_paired_stats():
    a = {f"t{i}": 0.5 + 0.1 for i in range(10)}
    b = {f"t{i}": 0.5 for i in range(10)}
    p = ST.paired(a, b)
    assert abs(p["mean"] - 0.1) < 1e-9 and p["p10"] > 0 and p["wtl"] == [10, 0, 0]


# ---- one round of grow() through the adapter ----------------------------------------------------------------------
class FakeRelay:
    def __init__(self, replies):
        self.replies, self.calls, self.usage = list(replies), [], {}

    def chat(self, msgs, role, seed):
        self.calls.append((role, msgs))
        return {"content": self.replies.pop(0) if self.replies else "{}", "usage": {}, "served": "fake"}


def test_grow_round_without_legal_candidate_is_logged_and_sees_no_test_data(tmp_path):
    st = FakeStore(lambda g, t, s: 0.3)
    rl = FakeRelay(["not json"] * 20)
    pb = Playbook(tmp_path / "playbook.json")
    ad = AD.NewtonAdapter(st, rl, "stage1", ["t0", "t1"], [0, 1, 2], tmp_path, pb, heldout=["h0"],
                          growth_options=GrowthOptions())
    g = A.base_graph(True)
    ad.set_graph(g)
    g2, hist = grow(ad, g, pb, tmp_path, 1, patience=2, task_tag="stage1")
    # a lost round does not count: 1 counted round + up to MAX_LOST lost rounds, all logged
    from sagraph.rounds import MAX_LOST
    assert len(hist) == 1 + MAX_LOST and all(h.get("not_counted") for h in hist[:MAX_LOST])
    assert not hist[-1].get("not_counted") and not hist[-1]["decision"]["accepted"]
    assert hist[0]["slots"] and len(hist[0]["slots"]) == 3
    assert len(hist[0]["planner"]["lost_derivations"]) == GrowthOptions().repeat_lost_rounds
    text = json.dumps([m for _, m in rl.calls])
    assert "own_error_high" in text                       # the planner saw the symptom table
    assert "test_points" not in text and "ground_truth" not in text
