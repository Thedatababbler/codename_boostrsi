"""A tiny end-to-end run of stages 1-3 with fakes (scripted local model server for agent and simulator, a fake
external model for planner / classifier / grouping; no network): rounds are logged, the playbook is written, a
restart continues; the leak test covers the agent's, the planner's and the classifier's inputs."""
import json
from argparse import Namespace

import fake_server
import pytest
from fakes import FakeExternal, leaks
from tau2.registry import registry

from tau import run as tr
from tau.sa.evaluator import TauEval


def args(out, **kw):
    a = dict(out=str(out), max_tasks=2, trials=1, rounds=1, patience=2, void_rule="all", stage2_tasks=1,
             stage2_rounds=1, airline_tasks=2, airline_trials=1, airline_pb_k=2, skip_airline=False)
    a.update(kw)
    return Namespace(**a)


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    from tau.sa import run as R
    tmp = tmp_path_factory.mktemp("sa")
    srv, _ = fake_server.start()
    api = f"http://127.0.0.1:{srv.server_port}/v1"
    fake = FakeExternal()
    try:
        ev = TauEval(tmp / "out", [api], str(tmp / "c"), user_model=None, keep_prompts=True)
        ev.lc.real_completion = fake
        R.stage1(args(tmp / "out"), ev)
        n_after_1 = len([json.loads(l) for l in open(tmp / "out" / "stage1" / "rounds.jsonl")])
        pb1 = json.load(open(tmp / "out" / "stage1" / "playbook.json"))
        R.stage1(args(tmp / "out", rounds=2), ev)          # continuation: one more round
        R.stage2(args(tmp / "out"), ev)
        R.stage3(args(tmp / "out"), ev)
    finally:
        srv.shutdown()
    return {"tmp": tmp, "ev": ev, "fake": fake, "n_after_1": n_after_1, "pb1": pb1}


def test_stage1_rounds_playbook_and_continuation(run):
    d = run["tmp"] / "out" / "stage1"
    rounds = [json.loads(l) for l in open(d / "rounds.jsonl")]
    assert run["n_after_1"] == 1 and len(rounds) == 2
    assert [r["round"] for r in rounds] == ["retail_train:r0", "retail_train:r1"]
    r0 = rounds[0]
    assert [c["label"] for c in r0["candidates"]] == ["cand1", "cand2", "cand3"]
    assert sorted(c["aspect"] for c in r0["candidates"]) == ["A", "B", "C"]
    dec = r0["decision"]
    assert dec["measure"] == "weighted_train_success" and "control" in dec["arms"]
    assert set(dec["per_arm"]) == {"cand1", "cand2", "cand3"}
    assert r0["frozen_check_problems"] == []
    s = json.load(open(d / "summary.json"))
    assert s["frozen_check_ok"] and s["rounds"] == 2
    pb = json.load(open(d / "playbook.json"))
    ev_rows = [r for e in pb["entries"] for r in e["evidence"]]
    assert sum(r["round"] == "retail_train:r0" for r in ev_rows) == 3     # the restart did not duplicate round 0
    assert len(ev_rows) == 6
    assert len(run["pb1"]["entries"]) >= 1
    assert (d / "grouped.flag").exists()


def test_classifier_reads_failed_train_conversations_only(run):
    ev = run["ev"]
    d = run["tmp"] / "out" / "stage1"
    cls = [(r, m) for r, m in ev.ext.seen_inputs if r == "classifier"]
    rows = [json.loads(l) for l in open(run["tmp"] / "out" / "evals.jsonl")]
    train = tr.load_split("train")[:2]
    failed_texts = set()
    from tau.sa.evaluator import render_transcript
    for r in rows:
        # growth tasks: retail train (stages 1-2) and the airline round's tasks (stage 3); never heldout / test
        if ((r["domain"] == "retail" and r["task"] in train) or r["domain"] == "airline") and not r["success"]:
            conv = ev.conversation(r)["messages"]
            failed_texts.add(render_transcript(conv))
    assert cls, "the classifier was not called"
    for _r, m in cls:
        assert any(t in m[0]["content"] for t in failed_texts)
    ok_texts = {render_transcript(ev.conversation(r)["messages"]) for r in rows if r["success"]}
    for _r, m in cls:
        body = m[0]["content"].split("# Conversation", 1)[1]
        assert not any(t and t in body and t not in failed_texts for t in ok_texts)


def test_no_task_information_in_agent_planner_classifier_inputs(run):
    ev = run["ev"]
    tasks = {t.id: t for t in registry.get_tasks_loader("retail")(None)}
    env = registry.get_env_constructor("retail")()
    public = env.get_policy() + json.dumps([t.openai_schema for t in env.get_tools()])
    used = tr.load_split("train")[:2] + tr.load_split("heldout")[:2] + tr.load_split("test")[:2]
    ext_inputs = [m for _r, m in ev.ext.seen_inputs]
    assert any(r == "planner" for r, _ in ev.ext.seen_inputs)
    n_prompts = 0
    for p in (run["tmp"] / "out" / "convs").rglob("retail_*.json"):
        rec = json.loads(p.read_text())
        n_prompts += len(rec.get("agent_prompts", []))
        assert leaks(rec.get("agent_prompts", []), tasks[rec["task"]], public) == [], p.name
    assert n_prompts > 0
    for t in used:
        assert leaks(ext_inputs, tasks[t], public) == [], t


def test_stage2_and_stage3_outputs(run):
    out = run["tmp"] / "out"
    s2 = json.load(open(out / "stage2" / "summary.json"))
    t = s2["tasks"][0]
    assert t["rounds"] == 1 and t["n_fresh"] == 16 and 0 <= t["before_fresh"] <= 16
    s3 = json.load(open(out / "stage3" / "test_summary.json"))
    assert set(s3["success"]) == {"final_stage1", "base", "H4"}
    assert s3["paired_final_minus_base"]["n_tasks"] == 2
    a = json.load(open(out / "stage3" / "airline_summary.json"))
    assert len(a["tasks"]) == 2 and "decision" in a
    assert any(c["source"] == "planner" for c in a["candidates"])


def test_every_external_call_is_cached_and_version_checked(run):
    out = run["tmp"] / "out"
    sv = json.load(open(out / "served_versions.json"))
    assert sv["openai/gemini-2.5-flash"]["model"] == "gemini-2.5-flash"
    log = [json.loads(l) for l in open(out / "ext_calls.jsonl")]
    assert {r["role"] for r in log} >= {"planner", "classifier", "planner_group"}
    assert all(r["served"] == "gemini-2.5-flash" for r in log)
    # identical requests are answered from the cache: the fake saw fewer calls than were logged
    assert len(run["fake"].calls) < len(log)
