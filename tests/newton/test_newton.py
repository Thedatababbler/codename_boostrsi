"""NewtonBench adapter tests (no GPU): credential blocking, task set, splits, experiment call, deterministic evaluation,
a scripted agent run, M6 (final answer with tools disabled), symptoms."""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from newton import bench as B  # noqa: E402
from newton import splits as S  # noqa: E402
from newton.agent import (CATALOG, Run, base_graph, evaluate_law, extract_law, narrow_vars,  # noqa: E402
                          not_isolated, own_data_check)
from sagraph.graph import validate  # noqa: E402


def test_no_credentials_loaded_by_benchmark_import():
    import modules.common.evaluation  # noqa: F401  (imports utils.call_llm_api, which calls load_dotenv)
    import utils.call_llm_api as c
    for k in B.KEY_VARS:
        assert os.environ.get(k, "") == ""
    assert not any(c.keys.values())


def test_324_tasks():
    ts = B.all_tasks()
    assert len(ts) == 324 and len(set(ts)) == 324
    assert B.input_names("m0_gravity/easy/vanilla_equation/v0") == ["mass1", "mass2", "distance"]


def test_splits():
    sp = S.make()
    assert sp["n"] == {"train": 132, "heldout": 60, "test": 96, "final_test": 36}
    all_ = [t for v in sp["splits"].values() for t in v]
    assert len(all_) == 324 and len(set(all_)) == 324
    assert len(sp["unseen_domains"]) == 3 and len(sp["source_domains"]) == 9
    for d, c in sp["per_domain_counts"].items():
        assert c == {"train": 11, "heldout": 5, "test": 8, "final_test": 3}
    tr = set(sp["splits"]["train"])
    for d in B.DOMAINS:
        for f in B.DIFFICULTIES:
            for s in B.SYSTEMS:
                assert any(t.startswith(f"{d}/{f}/{s}/") for t in tr)
    pc = S.precheck_tasks(sp)
    assert len(pc) == 36 and all("/simple_system/" in t and t in tr for t in pc)
    assert S.make() == sp                                     # deterministic


def test_experiment_call_and_deterministic_evaluation():
    t = "m0_gravity/easy/vanilla_equation/v0"
    res, text = B.run_experiments(t, [{"mass1": 1, "mass2": 2, "distance": 3}, {"mass1": 2, "mass2": 2,
                                                                                    "distance": 3}])
    assert isinstance(res, list) and len(res) == 2 and "experiment" in text.lower()
    law = "def discovered_law(mass1, mass2, distance):\n   return 1e-8 * mass1 * mass2 / distance ** 2"
    a, b = evaluate_law(t, law, 123), evaluate_law(t, law, 123)
    assert 0 < a["s"] < 1 and a["rmsle"] == b["rmsle"]
    assert set(a) >= {"rmsle", "s", "symbolic_equivalent"} and "ground_truth_law" not in a
    assert evaluate_law(t, None, 1)["s"] == 0.0
    assert evaluate_law(t, "def discovered_law(mass1, mass2, distance):\n   return undefined_name", 1)["s"] == 0.0


def test_base_graph_is_legal():
    assert validate(base_graph(True), CATALOG) == [] and validate(base_graph(False), CATALOG) == []


class FakeLLM:
    """Scripted replies: a list of (content, tool_calls); records tool_choice of every call."""

    def __init__(self, script):
        self.script, self.calls = list(script), []

    def chat(self, messages, tools=None, seed=0, role="", temperature=None, reasoning_effort=None, max_tokens=None,
             tag="", tool_choice="auto"):
        self.calls.append({"tools": bool(tools), "tool_choice": tool_choice, "n_msgs": len(messages)})
        content, tcs = self.script.pop(0)
        return {"content": content, "tool_calls": tcs, "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                "finish_reason": "stop"}


def tc(name, args, i=0):
    return {"id": f"c{i}", "function": {"name": name, "arguments": json.dumps(args)}}


LAW = "<final_law>\ndef discovered_law(mass1, mass2, distance):\n   return 1e-8 * mass1 * mass2 / distance ** 2\n" \
      "</final_law>"


def test_scripted_run(tmp_path):
    exps = [{"mass1": m, "mass2": 1.0, "distance": 1.0} for m in (1, 10, 100)] + \
           [{"mass1": 1.0, "mass2": 1.0, "distance": d} for d in (1, 10)]
    llm = FakeLLM([("", [tc("run_experiment", {"experiments": exps})]),
                   ("", [tc("python", {"code": "import numpy as np\nprint(np.polyfit([1,2],[2,4],1))"}, 1)]),
                   (LAW, [])])
    r = Run(base_graph(True), "m0_gravity/easy/vanilla_equation/v0", 1, llm, tmp_path, label="t").run()
    assert r["submitted"] and 0 <= r["s"] <= 1 and r["experiments_used"] == 1 and r["python_calls"] == 1
    assert "few_experiments" in r["categories"] and "single_hypothesis" in r["categories"]
    assert "confound_not_isolated" in r["categories"]          # mass2 never varied alone
    assert r["tool_calls"]["program"] == {"task_description": 1, "submit": 1}
    assert (tmp_path / "runs.jsonl").exists()


def test_m6_final_answer_with_tools_disabled(tmp_path):
    g = base_graph(True)
    g.nodes["discover"].params["max_tool_calls"] = 1
    llm = FakeLLM([("", [tc("history", {})]),                       # uses the only tool call
                   ("", [tc("history", {}, 1)]),                    # tools disabled: still a tool call
                   (LAW, [])])                                      # retry without tool definitions
    r = Run(g, "m0_gravity/easy/vanilla_equation/v0", 1, llm, tmp_path, label="m6").run()
    assert [c["tool_choice"] for c in llm.calls] == ["auto", "none", "auto"]
    assert llm.calls[1]["tools"] and not llm.calls[2]["tools"]
    assert r["submitted"] and r["events"][0]["final_mode"] == "tools_disabled_retry"


def test_symptom_helpers():
    t = "m0_gravity/easy/vanilla_equation/v0"
    ex = [{"inputs": [{"mass1": 1, "mass2": 1, "distance": 1}, {"mass1": 2, "mass2": 1, "distance": 1}],
           "outputs": [1.0, 2.0]}]
    assert set(narrow_vars(t, ex)) == {"mass1", "mass2", "distance"}
    assert not_isolated(t, ex) == ["mass2", "distance"]
    good = "def discovered_law(mass1, mass2, distance):\n   return mass1 * 1.0"
    assert own_data_check(t, good, ex) == {"valid": True, "rmsle": 0.0}
    assert own_data_check(t, "def discovered_law(mass1, mass2, distance):\n   return 1/0", ex)["valid"] is False
    assert extract_law("x <final_law>```python\ndef f(): pass\n```</final_law>") == "def f(): pass"


def test_evaluation_makes_no_judge_or_network_call():
    """User 2026-12-24: no external model for judging; the law is scored by RMSLE only and kept for later judging."""
    from newton import agent as A
    law = "def discovered_law(mass1, mass2, distance):\n   return 1e-8 * mass1 * mass2 / distance ** 2"
    tid = "m0_gravity/easy/vanilla_equation/v0"
    r = A.evaluate_law(tid, law, 123)
    assert r["symbolic_equivalent"] is None and r["symbolic_msg"] == "not judged"
    assert r["rmsle"] is not None and r["rmsle"] == r["rmsle"]
    src = open(Path(A.__file__).with_name("evalproc.py")).read()
    assert "socket.socket.connect = _no_network" in src


def test_precheck_endpoint_file_with_newlines(tmp_path):
    from newton.precheck import parse_endpoints
    f = tmp_path / "ep.txt"
    f.write_text("http://a:1/v1\nhttp://b:2/v1\n")
    assert parse_endpoints(str(f)) == ["http://a:1/v1", "http://b:2/v1"]
    assert parse_endpoints("http://a:1/v1,http://b:2/v1") == ["http://a:1/v1", "http://b:2/v1"]


def test_empty_reply_is_nudged_then_law_taken(tmp_path):
    """Fix 2026-12-28: a final skill that stops with an empty reply is reminded (no task information added)."""
    from newton import agent as A

    class LLM:
        def __init__(self):
            self.n = 0

        def chat(self, msgs, tools=None, **k):
            self.n += 1
            if self.n == 1:
                return {"content": "", "tool_calls": [], "usage": {}, "reasoning": "thinking"}
            assert msgs[-1]["content"] == A.NUDGE_TEXT
            return {"content": LAW, "tool_calls": [], "usage": {}}
    r = Run(A.base_graph(True), "m0_gravity/easy/vanilla_equation/v0", 1, LLM(), tmp_path, label="t").run()
    assert r["submitted"] and r["empty_replies"] and r["empty_replies"][0]["content_chars"] == 0
    assert (tmp_path / "t_transcript.json").exists()


def test_not_isolated_accepts_list_values():
    from newton import agent as A
    tid = next(t for t in __import__("newton.splits", fromlist=["x"]).precheck_tasks())
    names = A.B.input_names(tid)
    e = [{"inputs": [{**{n: 1.0 for n in names}, names[0]: [1, 2]}, {**{n: 1.0 for n in names}, names[0]: 3.0}]}]
    bad = A.not_isolated(tid, e)          # must not raise TypeError on the list value
    assert names[0] not in bad


def test_invalid_tool_arguments_are_not_echoed(tmp_path):
    bad = {"id": "call_bad", "type": "function", "function": {"name": "run_experiment", "arguments": '{"experiments": [{"m": 1,}'}}

    class Rec(FakeLLM):
        def chat(self, messages, **kw):
            self.calls.append({"tools": bool(kw.get("tools")), "tool_choice": kw.get("tool_choice", "auto"),
                               "n_msgs": len(messages), "messages": json.loads(json.dumps(messages))})
            content, tcs = self.script.pop(0)
            return {"content": content, "tool_calls": tcs, "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                    "finish_reason": "stop"}
    llm = Rec([("", [bad]), (LAW, [])])
    r = Run(base_graph(True), "m0_gravity/easy/vanilla_equation/v0", 1, llm, tmp_path, label="bad").run()
    sent = llm.calls[1]["messages"]
    echoed = [m for m in sent if m.get("tool_calls")][0]["tool_calls"][0]["function"]["arguments"]
    assert json.loads(echoed) == {}                       # valid JSON sent back to the server
    assert "not valid JSON" in [m for m in sent if m["role"] == "tool"][0]["content"]
    assert r["submitted"] and r["experiments_used"] == 0
    assert any(e.get("event") == "invalid_tool_arguments" for e in r["events"])
