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
