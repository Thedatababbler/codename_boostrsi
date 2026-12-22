"""Shared core with a fake model (design doc section 8): frozen nodes are never modified by later rounds; a rejected
round leaves the graph unchanged; the weight formulas; playbook merge and ranking; a graph file runs unchanged on a
second task (Frontier-Eng node implementations, fake environment and fake model)."""
import json
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sagraph.graph import END, Edge, Graph, GraphError, Node, apply_patch, frozen_unchanged, structure_hash, \
    validate, validate_patch  # noqa: E402
from sagraph.playbook import Playbook  # noqa: E402
from sagraph.rounds import grow  # noqa: E402
from sagraph.weights import SymptomTracker, task_weights, weighted_rate  # noqa: E402

CAT = {"tool": {"evaluate": {}, "try_run": {"time_limit": lambda v: 5 <= v <= 300}},
       "skill": {"skill": {"allowed_tools": lambda v: True, "max_tool_calls": lambda v: 0 <= v <= 30,
                           "output": lambda v: True}},
       "check": {"replace_if_better": {}, "stagnating": {"k": lambda v: 1 <= v <= 50}, "model_check": {}},
       "agent_tools": {"read_task_file", "try_run"}, "placeholders": {"best_program", "candidate", "slot"}}


def base():
    g = Graph("b", "improve", [Node("improve", "skill", "skill", {"allowed_tools": [], "max_tool_calls": 0,
                                                                   "output": "candidate"}, "p"),
                               Node("evaluate", "tool", "evaluate"), Node("rib", "check", "replace_if_better")],
              [Edge("improve", "evaluate"), Edge("evaluate", "rib"), Edge("rib", END, "branch", "yes"),
               Edge("rib", END, "branch", "no")], {"p": "improve {best_program}"})
    g.freeze("base")
    return g


INSERT_TRY = [{"op": "add_node", "node": {"id": "tr", "type": "tool", "impl": "try_run",
                                          "params": {"time_limit": 30}}},
              {"op": "insert", "edge": {"src": "improve", "when": None}, "path": ["tr"]}]
BRANCH_STAG = [{"op": "add_node", "node": {"id": "stag", "type": "check", "impl": "stagnating", "params": {"k": 3}}},
               {"op": "add_node", "node": {"id": "rethink", "type": "skill", "impl": "skill", "prompt": "rt",
                                           "params": {"allowed_tools": ["read_task_file"], "max_tool_calls": 3,
                                                      "output": "candidate"}}},
               {"op": "insert", "edge": {"src": "evaluate", "when": None}, "path": ["stag"], "on": "no"},
               {"op": "add_edge", "src": "stag", "dst": "rethink", "kind": "branch", "when": "yes"},
               {"op": "add_edge", "src": "rethink", "dst": "rib", "kind": "seq"}]


def test_graph_patch_validation_and_freeze():
    g = base()
    assert validate(g, CAT) == []
    h = apply_patch(g, INSERT_TRY)
    assert validate_patch(g, h, CAT) == [] and h.next_edge("improve", None).dst == "tr"
    h2 = apply_patch(g, BRANCH_STAG, {"rt": "rethink {best_program}"})
    assert validate_patch(g, h2, CAT) == []
    # touching a frozen node is refused
    with pytest.raises(GraphError):
        apply_patch(g, [{"op": "set_params", "node": "improve", "params": {"max_tool_calls": 5}}])
    with pytest.raises(GraphError):
        apply_patch(g, [{"op": "add_edge", "src": "rib", "dst": "improve", "kind": "loop", "when": "no",
                         "max_iter": 2}])
    # a patch that cuts a frozen edge without leading back to its target is refused
    bad = apply_patch(g, [{"op": "add_node", "node": {"id": "x", "type": "tool", "impl": "evaluate"}},
                          {"op": "insert", "edge": {"src": "improve", "when": None}, "path": ["x"]}])
    bad.edges = [e for e in bad.edges if not (e.src == "x")] + [Edge("x", END)]
    assert any("frozen edge" in e or "reach" in e for e in validate_patch(g, bad, CAT))
    # unknown tool / placeholder
    h3 = apply_patch(g, [{"op": "add_node", "node": {"id": "y", "type": "tool", "impl": "nuke"}},
                         {"op": "insert", "edge": {"src": "improve", "when": None}, "path": ["y"]}])
    assert any("unknown tool implementation" in e for e in validate_patch(g, h3, CAT))
    # same structure, other ids / prompt text -> same hash
    ren = json.loads(json.dumps(BRANCH_STAG).replace('"stag"', '"s2"').replace('"rethink"', '"r2"'))
    assert structure_hash(ren) == structure_hash(BRANCH_STAG) != structure_hash(INSERT_TRY)


def test_weights():
    w = task_weights({"a": 0.0, "b": 1.0, "c": 0.5})
    assert abs(sum(w.values()) - 1) < 1e-9 and w["a"] > w["c"] > w["b"]
    raw = {"a": 10.0, "b": 1 / 1.1, "c": 1 / 0.6}
    assert abs(w["a"] / w["b"] - raw["a"] / raw["b"]) < 1e-9
    w2 = task_weights({**{f"t{i}": 1.0 for i in range(20)}, "z": 0.0})        # cap at 5x the mean
    m = sum({**{f"t{i}": 1 / 1.1 for i in range(20)}, "z": 10.0}.values()) / 21
    assert abs(w2["z"] / w2["t0"] - (5 * m) / (1 / 1.1)) < 1e-9
    tr = SymptomTracker(["timeout", "crash"])
    tr.observe({"timeout": 0.5, "crash": 0.2})
    assert tr.weights() == {"timeout": 0.5, "crash": 0.2}
    tr.mark_targeted({"timeout", "crash"})
    tr.observe({"timeout": 0.4, "crash": 0.1})           # timeout fell 20% (< 30%): unresolved; crash fell 50%
    assert tr.m("timeout") == 1 and tr.m("crash") == 0
    assert tr.weights() == {"timeout": 0.4 * 2, "crash": 0.1}
    for _ in range(5):
        tr.mark_targeted({"timeout"})
        tr.observe({"timeout": 0.4, "crash": 0.1})
    assert tr.m("timeout") == 3                          # capped
    assert abs(weighted_rate({"timeout": 0.5, "crash": 1.0}, {"timeout": 2.0, "crash": 0.5}) - 1.5) < 1e-12


def test_playbook_merge_rank_general(tmp_path):
    pb = Playbook(tmp_path / "pb.json")
    s = {"category": "timeout", "description": "d", "detect": "rule"}
    br = {"changes": INSERT_TRY, "prompts": {}, "aspect": "B"}
    br2 = {"changes": json.loads(json.dumps(INSERT_TRY).replace('"tr"', '"zz"')), "prompts": {}, "aspect": "B"}
    i1 = pb.record(s, br, {"task": "t1", "round": "r0", "candidate": 1, "control": 0, "measure": "gain",
                           "effect": 0.2, "win": True}, "planner")
    i2 = pb.record(s, br2, {"task": "t2", "round": "r0", "candidate": 1, "control": 0, "measure": "gain",
                            "effect": 0.1, "win": True}, "planner")
    assert i1 == i2 and len(pb.entries) == 1                      # same category + same structure: merged
    i3 = pb.record(s, {"changes": BRANCH_STAG, "prompts": {"rt": "x"}, "aspect": "A"},
                   {"task": "t1", "round": "r1", "candidate": 0, "control": 1, "measure": "gain", "effect": -0.1,
                    "win": False}, "planner")
    st1, st3 = pb.stats(i1), pb.stats(i3)
    assert st1["tries"] == 2 and st1["wins"] == 2 and abs(st1["score"] - (3 / 4) * 0.15) < 1e-12
    assert st1["status"] == "general" and st3["status"] == "unverified"
    assert [r["id"] for r in pb.ranking()["timeout"]] == [i1, i3]
    pb.record_grouping("t2", [{"members": [i1, i3], "reason": "same idea"}], "raw")
    assert pb.stats(i3)["tries"] == 3                             # grouped evidence is pooled
    pb2 = Playbook(tmp_path / "pb.json")                          # persisted
    assert len(pb2.entries) == 2 and pb2.groupings


class FakeAdapter:
    """A line whose score depends only on the graph: each try_run node adds +1, each stagnation branch +2."""
    task_id = "fake"
    purpose = "test"
    categories = ["timeout", "crash"]
    catalog = CAT
    catalog_text = "catalog"

    def __init__(self, reject_all=False):
        self.reject_all = reject_all
        self.commits = []

    def window(self):
        return [1] * 10

    def shares(self, w):
        return {"timeout": 0.6, "crash": 0.3}

    def symptoms_text(self, t, w):
        return "symptoms"

    def playbook_text(self, m):
        return ""

    def add_category(self, nc):
        return False

    def category_description(self, c):
        return c

    def category_detect(self, c):
        return "rule"

    def chat_planner(self, msgs):
        r = random.Random(len(self.commits))
        k = r.randrange(1000)
        cands = [{"target_symptom": "timeout", "aspect": "A", "why": "w",
                  "changes": json.loads(json.dumps(INSERT_TRY).replace('"tr"', f'"tr{k}"'))},
                 {"target_symptom": "timeout", "aspect": "B", "why": "w",
                  "changes": json.loads(json.dumps(BRANCH_STAG).replace('"stag"', f'"stag{k}"')
                                        .replace('"rethink"', f'"re{k}"').replace('"rt"', f'"rt{k}"')),
                  "prompts": {f"rt{k}": "rethink {best_program}"}},
                 {"target_symptom": "crash", "aspect": "C", "why": "w",     # illegal: edits a frozen node
                  "changes": [{"op": "set_params", "node": "improve", "params": {"max_tool_calls": 3}}]}]
        return {"content": json.dumps({"candidates": cands}), "usage": {}}

    def trial(self, graph, arms, rnd):
        return {"control": graph, **{a["label"]: a["graph"] for a in arms}}

    def select(self, runs, arms, weights):
        sc = {k: sum(n.impl == "try_run" for n in g.nodes.values()) + 2 * sum(n.impl == "stagnating"
                                                                              for n in g.nodes.values())
              for k, g in runs.items()}
        labels = [a["label"] for a in arms]
        best = max(labels, key=lambda k: sc[k])
        acc = (not self.reject_all) and sc[best] > sc["control"]
        return {"measure": "gain", "best": best, "accepted": acc, "control_result": sc["control"], "arms": sc,
                "per_arm": {k: {"result": sc[k], "effect": sc[k] - sc["control"], "win": sc[k] > sc["control"]}
                            for k in labels}}

    def commit(self, runs, dec, graph):
        self.commits.append(dec["accepted"])


def test_grow_frozen_and_rejected(tmp_path):
    g0 = base()
    ad = FakeAdapter()
    pb = Playbook(tmp_path / "pb.json")
    final, hist = grow(ad, g0, pb, tmp_path / "a", max_rounds=3)
    assert len(hist) == 3 and all(h["decision"]["accepted"] for h in hist)
    assert all(h["frozen_check_problems"] == [] for h in hist)
    graphs = [g0] + [Graph.from_json(h["graph_after"]) for h in hist]
    for i in range(len(graphs)):
        for j in range(i + 1, len(graphs)):
            assert frozen_unchanged(graphs[i], graphs[j]) == []
    assert all(len(h["planner"]["dropped"]) == 1 for h in hist)      # the frozen-node edit is dropped and logged
    assert len(final.nodes) > len(g0.nodes) and final.frozen_nodes == set(final.nodes)
    assert len(pb.entries) >= 2 and all(e["evidence"] for e in pb.entries)
    # entries from this task only are not offered back to the same task
    assert not any(c["source"] == "playbook" for h in hist for c in h["candidates"])
    # on a second task the top-ranked matching entry is tried as a 4th candidate
    ad.task_id = "fake2"
    _, hist_b = grow(ad, g0, pb, tmp_path / "c", max_rounds=1)
    assert [c["source"] for c in hist_b[0]["candidates"]].count("playbook") == 1
    # rejected rounds leave the graph unchanged and stop after patience 2
    ad2 = FakeAdapter(reject_all=True)
    final2, hist2 = grow(ad2, g0, Playbook(tmp_path / "pb2.json"), tmp_path / "b", max_rounds=6)
    assert len(hist2) == 2 and final2.to_json() == g0.to_json()
    assert all(h["graph_after"] == h["graph_before"] for h in hist2)


# ---- a graph file runs unchanged on a second task (Frontier-Eng node implementations) -----------------------------
class FakeEnv:
    def __init__(self, tid, target):
        self.t = {"id": tid, "timeout": 60}
        self.rel, self.suffix, self.files, self.constraints = "sol.py", ".py", ["Task.md"], "only edit sol.py"
        self.target = target
        self.start_code = "x = 0\n"

    def statement(self):
        return f"maximise -(x - {self.target})^2"

    def list_task_files(self):
        return "Task.md (10 bytes)"

    def read_task_file(self, path, offset=0, max_chars=20000):
        return self.statement()

    def evaluate(self, code, tag):
        try:
            ns = {}
            exec(code, ns)
            x = float(ns["x"])
        except Exception as e:  # noqa: BLE001
            return {"feasible": False, "score": None, "reason": "crash", "artifacts": {"error_message": str(e)},
                    "metrics": {}, "seconds": 0.0, "file": None, "candidate_file": None}
        return {"feasible": True, "score": -(x - self.target) ** 2, "reason": None, "artifacts": {},
                "metrics": {"combined_score": -(x - self.target) ** 2}, "seconds": 0.0, "file": None,
                "candidate_file": None}

    def try_run(self, code, time_limit, tag):
        return {"finished": True, "time_limit_s": time_limit, "wall_s": 0.1, "stdout_tail": "", "stderr_tail": ""}

    @staticmethod
    def eval_report(r, limit=6000):
        return f"feasible: {r['feasible']} score: {r['score']}"


class FakeLLM:
    def __init__(self):
        self.n = 0

    def chat(self, messages, tools=None, seed=0, role="", **kw):
        self.n += 1
        has_tool_msg = any(m.get("role") == "tool" for m in messages)
        if tools and not has_tool_msg:
            return {"content": "", "tool_calls": [{"id": "c1", "function": {"name": "read_task_file",
                                                                            "arguments": '{"path": "Task.md"}'}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 2}}
        if role.startswith("check"):
            return {"content": "ok\nYES", "tool_calls": [], "usage": {}}
        x = random.Random(seed).randint(0, 9)
        return {"content": f"```python\nx = {x}\n```", "tool_calls": [], "usage": {"prompt_tokens": 10,
                                                                                   "completion_tokens": 5}}


def test_graph_file_runs_on_second_task(tmp_path):
    from feng.sa.adapter import base_graph
    from feng.sa.agent import Arm, LineState

    g = base_graph()
    grown = apply_patch(g, [
        {"op": "add_node", "node": {"id": "tr", "type": "tool", "impl": "try_run", "params": {"time_limit": 20}}},
        {"op": "add_node", "node": {"id": "ok", "type": "check", "impl": "try_run_finished"}},
        {"op": "add_node", "node": {"id": "fix", "type": "skill", "impl": "skill", "prompt": "fix",
                                    "params": {"allowed_tools": ["read_task_file", "notes_write"],
                                               "max_tool_calls": 2, "output": "candidate"}}},
        {"op": "insert", "edge": {"src": "improve", "when": None}, "path": ["tr", "ok"], "on": "yes"},
        {"op": "add_edge", "src": "ok", "dst": "fix", "kind": "branch", "when": "no"},
        {"op": "add_edge", "src": "fix", "dst": "evaluate", "kind": "seq"}],
        {"fix": "Fix {candidate} given {last_try_run}; notes {notes}"})
    grown.freeze("t")
    p = tmp_path / "g.json"
    grown.save(p)
    for tid, target in (("A/one", 3), ("B/two", 7)):
        env = FakeEnv(tid, target)
        line = LineState(-(target ** 2), env.start_code)
        arm = Arm("main", Graph.load(p), line, env, FakeLLM(), tmp_path / tid.replace("/", "_"), 5, "t")
        arm.run()
        assert getattr(arm, "errors", 0) == 0
        assert len(arm.steps) == 5 and all(s["feasible"] for s in arm.steps)
        assert arm.usage.tool_calls_program.get("try_run") == 5 and arm.usage.tool_calls_agent.get("read_task_file")
        assert line.best["score"] >= -(target ** 2)
    assert Graph.load(p).to_json() == grown.to_json()


def test_insert_with_explicit_edges():
    """The planner's typical form: explicit branch edges for a check node it also inserts (smoke run, 2026-12-05)."""
    g = base()
    ch = [{"op": "add_node", "node": {"id": "s", "type": "check", "impl": "stagnating", "params": {"k": 5}}},
          {"op": "add_node", "node": {"id": "r", "type": "skill", "impl": "skill", "prompt": "rt",
                                      "params": {"allowed_tools": [], "max_tool_calls": 0, "output": "candidate"}}},
          {"op": "add_edge", "src": "s", "dst": "r", "kind": "branch", "when": "yes"},
          {"op": "add_edge", "src": "s", "dst": "rib", "kind": "branch", "when": "no"},
          {"op": "add_edge", "src": "r", "dst": "rib", "kind": "seq"},
          {"op": "insert", "edge": {"src": "evaluate", "when": None}, "path": ["s"], "on": "yes"}]
    h = apply_patch(g, ch, {"rt": "x {best_program}"})
    assert validate_patch(g, h, CAT) == []
    assert {(e.when, e.dst) for e in h.edges if e.src == "s"} == {("yes", "r"), ("no", "rib")}


def test_skill_loop_edge_ends_pass_after_max_iter():
    from sagraph.engine import run_pass
    g = base()
    ch = [{"op": "add_node", "node": {"id": "f", "type": "check", "impl": "stagnating", "params": {"k": 1}}},
          {"op": "add_node", "node": {"id": "r", "type": "skill", "impl": "skill", "prompt": "rt",
                                      "params": {"allowed_tools": [], "max_tool_calls": 0, "output": "candidate"}}},
          {"op": "insert", "edge": {"src": "evaluate", "when": None}, "path": ["f"], "on": "no"},
          {"op": "add_edge", "src": "f", "dst": "r", "kind": "branch", "when": "yes"},
          {"op": "add_edge", "src": "r", "dst": "improve", "kind": "loop", "max_iter": 2}]
    h = apply_patch(g, ch, {"rt": "x {best_program}"})
    assert validate_patch(g, h, CAT) == []
    tr = []
    res = run_pass(h, None, lambda n, s: "yes" if n.type == "check" else None, tr)
    assert res == "end" and [x for x, _ in tr].count("r") == 3 and [x for x, _ in tr].count("improve") == 3


# ---- fixes of 2026-12-08 ---------------------------------------------------------------------------------------------
def test_tool_output_must_reach_following_skill():
    """Fix 1: the old failure - a program-called trial run whose result no prompt shows (the agent never saw the
    104 trial results with VALID speed=... on QuadrupedGait) - is now illegal."""
    from feng.sa.adapter import base_graph, catalog_for
    g = base_graph()
    cat = catalog_for(FakeEnv("A/one", 3))
    assert validate(g, cat) == []

    def cand(prompt):
        return apply_patch(g, [
            {"op": "add_node", "node": {"id": "tr", "type": "tool", "impl": "try_run", "params": {"time_limit": 20}}},
            {"op": "add_node", "node": {"id": "ok", "type": "check", "impl": "try_run_finished"}},
            {"op": "add_node", "node": {"id": "fix", "type": "skill", "impl": "skill", "prompt": "fix",
                                        "params": {"allowed_tools": [], "max_tool_calls": 0, "output": "candidate"}}},
            {"op": "insert", "edge": {"src": "improve", "when": None}, "path": ["tr", "ok"], "on": "yes"},
            {"op": "add_edge", "src": "ok", "dst": "fix", "kind": "branch", "when": "no"},
            {"op": "add_edge", "src": "fix", "dst": "evaluate", "kind": "seq"}], {"fix": prompt})
    old = cand("Rewrite {candidate} so that it finishes.")                 # trial result never shown
    assert any("not shown in the prompt of the following skill node fix" in e for e in validate_patch(g, old, cat))
    for ok_prompt in ("Fix {candidate}; trial: {last_try_run}", "Fix {candidate}; {slot:try_run}", "{tool_outputs}"):
        assert validate_patch(g, cand(ok_prompt), cat) == [], ok_prompt
    # a tool whose output nothing reads (no following skill, no check reading it) is illegal
    lone = apply_patch(g, [{"op": "add_node", "node": {"id": "h", "type": "tool", "impl": "history",
                                                       "params": {"n": 5}}},
                           {"op": "insert", "edge": {"src": "evaluate", "when": None}, "path": ["h"]}])
    assert any("tool node h" in e for e in validate_patch(g, lone, cat))
    # a trial run read only by its check (no skill after it) is legal
    chk = apply_patch(g, [
        {"op": "add_node", "node": {"id": "tr", "type": "tool", "impl": "try_run", "params": {"time_limit": 20}}},
        {"op": "add_node", "node": {"id": "ok", "type": "check", "impl": "try_run_finished"}},
        {"op": "insert", "edge": {"src": "improve", "when": None}, "path": ["tr", "ok"], "on": "yes"},
        {"op": "add_edge", "src": "ok", "dst": END, "kind": "branch", "when": "no"}])
    assert validate_patch(g, chk, cat) == []
    # the base improve skill now has every agent tool except evaluate (fix 2)
    assert set(g.nodes["improve"].params["allowed_tools"]) == {"list_task_files", "read_task_file", "try_run",
                                                              "history", "notes_read", "notes_write"}


def test_check_node_with_constant_verdict_voids_its_candidate(tmp_path):
    """User 2026-12-22: a new check node voids its arm only if it gave the same verdict on EVERY use across the whole
    trial, with at least 30 uses; decided when the arm's trial is over (the arm runs all its steps)."""
    from feng.sa.adapter import base_graph
    from feng.sa.agent import VOID_USES, Arm, LineState
    assert VOID_USES == 30
    g = base_graph()
    h = apply_patch(g, [
        {"op": "add_node", "node": {"id": "gate", "type": "check", "impl": "model_check", "prompt": "gp"}},
        {"op": "insert", "edge": {"src": "improve", "when": None}, "path": ["gate"], "on": "yes"},
        {"op": "add_edge", "src": "gate", "dst": END, "kind": "branch", "when": "no"}],
        {"gp": "Will {candidate} beat {best_score}? YES or NO"})
    env = FakeEnv("A/one", 3)
    arm = Arm("cand1", h, LineState(-9.0, env.start_code), env, FakeLLM(), tmp_path / "a", 30, "t")
    arm.run()
    assert len(arm.steps) == 30 and arm.voided is None            # not voided during the trial
    assert arm.finalize_void() and arm.voided["node"] == "gate" and arm.voided["uses"] == 30
    assert (tmp_path / "a" / "voided.json").exists()
    # fewer than 30 uses: never voided
    a2 = Arm("cand1", h, LineState(-9.0, env.start_code), env, FakeLLM(), tmp_path / "b", 29, "t")
    a2.run()
    assert a2.finalize_void() is None
    # 30 uses with one different verdict: not voided
    a3 = Arm("cand1", h, LineState(-9.0, env.start_code), env, FakeLLM(), tmp_path / "d", 1, "t")
    a3.check_verdicts = {"gate": ["yes"] * 29 + ["no"]}
    assert a3.finalize_void() is None
    # the frozen base check replace_if_better never voids (the control)
    ctl = Arm("control", g, LineState(-9.0, env.start_code), env, FakeLLM(), tmp_path / "c", 31, "t")
    ctl.run()
    assert ctl.finalize_void() is None and len(ctl.steps) == 31


def _fake_adapter(snap_best):
    from feng.sa.adapter import FEAdapter
    from feng.sa.agent import CATEGORIES
    ad = FEAdapter.__new__(FEAdapter)
    ad.categories, ad._snap_best, ad.voided_log, ad.round_rows = list(CATEGORIES), snap_best, [], []
    return ad


class _Run:
    def __init__(self, scores, voided=None):
        from feng.sa.agent import Usage
        self.steps = [{"feasible": s is not None, "score": s, "improved": False,
                       "categories": ["feasible_worse"] if s is not None else ["constraint_violation"]}
                      for s in scores]
        self.voided, self.usage, self.errors = voided, Usage(), 0

    def finalize_void(self):
        return self.voided


def test_selection_uses_the_score_only():
    """Fix 4: no score improvement -> nothing accepted, whatever the symptom rates; a voided arm cannot win."""
    ad = _fake_adapter(1.0)
    arms = [{"label": "cand1"}, {"label": "cand2"}]
    w = {"constraint_violation": 1.0, "feasible_worse": 0.5}
    # cand1 has a much lower symptom rate but no better score: rejected (the old rule would have accepted it)
    d = ad.select({"control": _Run([None] * 10), "cand1": _Run([0.9] * 10), "cand2": _Run([None] * 10)}, arms, w)
    assert not d["accepted"] and d["measure"] == "best_score" and not any(v["win"] for v in d["per_arm"].values())
    d = ad.select({"control": _Run([1.05] * 10), "cand1": _Run([1.2] + [0.5] * 9),
                   "cand2": _Run([1.5] * 10, voided={"node": "g", "reason": "constant"})}, arms, w)
    assert d["accepted"] and d["best"] == "cand1" and d["per_arm"]["cand2"]["win"] is False
    assert d["per_arm"]["cand2"]["effect"] == -1.0 and d["voided_arms"] == {"cand2": {"node": "g",
                                                                                       "reason": "constant"}}


def test_flat_symptom_and_playbook_backfill(tmp_path):
    from feng.sa.agent import is_flat
    assert is_flat([0.0221, 0.0222, 0.02215]) and not is_flat([0.0221, 0.154]) and not is_flat([0.5])
    ad = _fake_adapter(0.0)
    sh = ad.shares([{"feasible": True, "score": 92.18, "categories": []},
                    {"feasible": True, "score": 92.2, "categories": []},
                    {"feasible": False, "score": None, "categories": ["timeout"]}])
    assert sh["flat"] == 1.0 and abs(sh["timeout"] - 1 / 3) < 1e-9
    pb = Playbook(tmp_path / "pb.json")
    sym = {"category": "feasible_worse", "description": "", "detect": ""}
    pb.record(sym, {"changes": INSERT_TRY, "prompts": {}, "aspect": "A"},
              {"task": "t1", "round": "r0", "candidate": 0.1, "control": 0.2, "measure": "weighted_symptom_rate",
               "effect": 0.5, "win": True}, "planner")
    pb.record(sym, {"changes": INSERT_TRY, "prompts": {}, "aspect": "A"},
              {"task": "t2", "round": "r0", "candidate": 2.0, "control": 1.0, "measure": "gain", "effect": 0.5,
               "win": True}, "planner")
    assert pb.backfill_score_only() == 1
    st = pb.stats(pb.entries[0]["id"])
    assert st["tries"] == 2 and st["wins"] == 1
    assert pb.entries[0]["evidence"][0]["win_symptom_rule"] is True


def test_planner_checks_paths_and_explore():
    """Fix 3 (file paths in planner prompts must exist) and fix 6 (an explore candidate is required)."""
    from feng.sa.adapter import base_graph, catalog_for
    from sagraph.planner import check_candidates
    g = base_graph()
    cat = catalog_for(FakeEnv("A/one", 3))
    reset = {"target_symptom": "stagnation", "aspect": "C", "why": "w", "changes": [
        {"op": "add_node", "node": {"id": "rs", "type": "skill", "impl": "skill", "prompt": "rp",
                                    "params": {"allowed_tools": [], "max_tool_calls": 0, "output": "candidate"}}},
        {"op": "insert", "edge": {"src": "improve", "when": None}, "path": ["rs"]}]}
    bad = {**reset, "prompts": {"rp": "Reload baseline/init.py and {tool_outputs} perturb it"}}
    good = {**reset, "prompts": {"rp": "Read Task.md, {tool_outputs}, write sol.py from a new idea"}, "explore": True,
            "start_from": "start"}
    per, set_errs = check_candidates(g, [bad, good, good], cat, ["stagnation"], ["stagnation"], explore="stagnation")
    assert any("baseline/init.py" in e for e in per[0]) and per[1] == [] and not any("explore" in e for e in set_errs)
    _, set_errs = check_candidates(g, [bad, bad, bad], cat, ["stagnation"], ["stagnation"], explore="stagnation")
    assert any("explore" in e for e in set_errs)
    per, _ = check_candidates(g, [{**good, "start_from": "elsewhere"}], cat, ["stagnation"], [])
    assert any("start_from" in e for e in per[0])


def test_accept_needs_one_percent_of_control():
    """User 2026-12-22: the best arm is accepted only if it beats the control by at least 1% of |control|."""
    ad = _fake_adapter(1.0)
    arms = [{"label": "cand1"}, {"label": "cand2"}]
    w = {"feasible_worse": 1.0}
    d = ad.select({"control": _Run([2.0] * 10), "cand1": _Run([2.015] * 10), "cand2": _Run([1.0] * 10)}, arms, w)
    assert not d["accepted"] and d["best"] == "cand1" and abs(d["accept_margin"] - 0.02) < 1e-12
    assert not d["per_arm"]["cand1"]["win"]
    d = ad.select({"control": _Run([2.0] * 10), "cand1": _Run([2.02] * 10), "cand2": _Run([1.0] * 10)}, arms, w)
    assert d["accepted"] and d["per_arm"]["cand1"]["win"]
    # negative control score: the margin uses |control|
    ad = _fake_adapter(-100.0)
    d = ad.select({"control": _Run([-50.0] * 10), "cand1": _Run([-49.6] * 10), "cand2": _Run([-49.4] * 10)}, arms, w)
    assert d["accepted"] and d["best"] == "cand2" and not d["per_arm"]["cand1"]["win"]


def test_planner_asked_up_to_three_times():
    from feng.sa.adapter import base_graph
    from sagraph.planner import derive
    g = base_graph()
    replies = iter(["not json", "{still not", json.dumps({"candidates": []})])
    calls = []

    def chat(m):
        calls.append(m)
        return {"content": next(replies), "usage": {}}
    r = derive(chat, "p", g, CAT, "c", "s", "", ["timeout"], [], max_asks=3)
    assert len(calls) == 3 and len(r["raw"]) == 3 and r["candidates"] == []
    replies = iter(["not json", "{still not", "x"])
    calls.clear()
    r = derive(chat, "p", g, CAT, "c", "s", "", ["timeout"], [])            # default: 2 asks (tau2 unchanged)
    assert len(calls) == 2


def test_lost_round_is_derived_again(tmp_path):
    """A derivation that gives no legal candidate is repeated with a new seed (adapter.repeat_lost_rounds)."""
    class Lossy(FakeAdapter):
        explore_policy, max_planner_asks, repeat_lost_rounds = "no_accept_or_flat", 3, 2

        def __init__(self):
            super().__init__()
            self.n, self.reps = 0, []

        def chat_planner(self, msgs):
            self.n += 1
            self.reps.append(self.planner_repeat)
            if self.n <= 3:                       # the whole first derivation (3 asks) is invalid
                return {"content": "garbage", "usage": {}}
            return super().chat_planner(msgs)
    ad = Lossy()
    pb = Playbook(tmp_path / "pb.json")
    _, hist = grow(ad, base(), pb, tmp_path / "r", max_rounds=1, patience=None)
    rec = hist[0]
    assert len(rec["planner"]["lost_derivations"]) == 1 and rec["candidates"]
    assert ad.reps[:3] == [0, 0, 0] and ad.reps[3] == 1


def test_exploration_needs_an_untried_node_type():
    from feng.sa.adapter import base_graph, catalog_for
    from sagraph.planner import added_types, check_candidates
    g = base_graph()
    cat = catalog_for(FakeEnv("A/one", 3))
    sk = {"target_symptom": "stagnation", "aspect": "C", "why": "w", "explore": True, "changes": [
        {"op": "add_node", "node": {"id": "rs", "type": "skill", "impl": "skill", "prompt": "rp",
                                    "params": {"allowed_tools": [], "max_tool_calls": 0, "output": "candidate"}}},
        {"op": "insert", "edge": {"src": "improve", "when": None}, "path": ["rs"]}],
        "prompts": {"rp": "Read Task.md, {tool_outputs}, write sol.py from a new idea"}}
    assert added_types(sk) == {("skill", "skill")}
    plain = {**sk, "explore": False}
    _, errs = check_candidates(g, [sk, plain, plain], cat, ["stagnation"], ["stagnation"], explore="no acceptance",
                               tried_types={"stagnation": {("skill", "skill")}})
    assert any("not yet tried" in e for e in errs)
    _, errs = check_candidates(g, [sk, plain, plain], cat, ["stagnation"], ["stagnation"], explore="no acceptance",
                               tried_types={"stagnation": {("check", "stagnating")}})
    assert not any("explore" in e or "not yet tried" in e for e in errs)
