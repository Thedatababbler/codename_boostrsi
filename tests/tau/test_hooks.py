"""Hook workflows: edit operators keep workflows legal and deduped; every step runs and fires on the scripted fake
model; no agent-side prompt of a hook workflow contains task information; a cache-only replay is exact; the search
drivers (prep, boost, global) run end to end on a tiny split and replay exactly from their stores."""
import json
import random

import fake_server
import pytest
from test_no_leak import leaks

from tau.hooks import (EDIT_KINDS, MAX_HOOKS, canonical, legal, make_hook, propose_edit, wf_from_json, wf_key,
                       wf_to_json)
from tau.run import load_split, main

WRITES = frozenset({"cancel_pending_order", "exchange_delivered_order_items", "modify_pending_order_address",
                    "modify_pending_order_items", "modify_pending_order_payment", "modify_user_address",
                    "return_delivered_order_items"})
WF_A = (make_hook("plan", "after_first_user_message"), make_hook("request_tracker", "after_first_user_message"),
        make_hook("confirm_guard", "before_write_call", scope={"cancel_pending_order"}),
        make_hook("policy_check", "before_write_call", max_rev=1),
        make_hook("request_tracker", "before_ending"))
WF_B = (make_hook("arg_check", "before_write_call"), make_hook("vote", "before_write_call", n=3),
        make_hook("reflect", "after_tool_result"), make_hook("request_tracker", "after_tool_result"),
        make_hook("vote", "before_reply_to_user", n=3))
WF_C = (make_hook("prefetch", "after_tool_result"), make_hook("prefetch", "before_write_call"),
        make_hook("calc_first", "before_write_call"), make_hook("confirm_guard", "before_write_call"))


def test_edits_legal_and_deduped():
    assert legal(WF_A, WRITES) and legal(WF_B, WRITES)
    assert not legal(WF_A + (make_hook("reflect", "after_tool_result"),), WRITES)          # 6 hooks
    assert not legal((make_hook("plan", "before_write_call"),), WRITES)                     # wrong trigger
    assert not legal((make_hook("plan", "after_first_user_message", scope={"cancel_pending_order"}),), WRITES)
    rng = random.Random(0)
    wf, tried = (), {wf_key(())}
    for _ in range(60):
        for kind in EDIT_KINDS:
            e = propose_edit(wf, kind, rng, WRITES, tried)
            if e is None:
                continue
            desc, new = e
            assert legal(new, WRITES) and len(new) <= MAX_HOOKS and wf_key(new) not in tried, desc
            assert canonical(new) == new or kind == "swap"
            tried.add(wf_key(new))
            wf = new
    assert wf_from_json(json.loads(json.dumps(wf_to_json(WF_A)))) == WF_A


def test_hook_workflows_fire_no_leak_and_replay(tmp_path):
    from tau2.registry import registry

    tasks = {t.id: t for t in registry.get_tasks_loader("retail")(None)}
    ids = load_split("test")[:4]
    wfs = tmp_path / "wfs.json"
    wfs.write_text(json.dumps({"WF_A": wf_to_json(WF_A), "WF_B": wf_to_json(WF_B), "WF_C": wf_to_json(WF_C)}))
    common = ["--methods", "WF_A,WF_B,WF_C", "--workflows", str(wfs), "--tasks", ",".join(ids), "--trials", "1",
              "--keep-prompts", "--cache-dir", str(tmp_path / "c")]
    srv, _ = fake_server.start()
    try:
        main(common + ["--out", str(tmp_path / "r"), "--api-base", f"http://127.0.0.1:{srv.server_port}/v1"])
    finally:
        srv.shutdown()
    env = registry.get_env_constructor("retail")()
    public = env.get_policy() + json.dumps([t.openai_schema for t in env.get_tools()])
    rows = [json.loads(x) for x in open(tmp_path / "r" / "checkpoint.jsonl")]
    fired = {e["key"] for r in rows for e in r["events"] if e.get("kind") == "hook"}
    roles = {k for r in rows for k in r["calls_by_role"]}
    for m in ("WF_A", "WF_B", "WF_C"):
        for t in ids:
            p = json.loads((tmp_path / "r" / "sims" / m / f"{t}_0.prompts.json").read_text())
            assert p and leaks(p, tasks[t], public) == [], (m, t)
    # every step ran at least once on the scripted conversations
    for step in ("plan", "request_tracker", "confirm_guard", "policy_check", "arg_check", "vote", "reflect",
                 "prefetch", "calc_first"):
        assert any(k.startswith(step + "(") for k in fired), (step, fired)
    assert {"h_tracker", "h_confirm", "h_reflect", "h1_check", "h3_check", "h2_plan", "agent_vote"} <= roles, roles
    # cache-only replay without a server: identical results
    main(common + ["--out", str(tmp_path / "r2"), "--cache-only"])
    rows2 = {(r["method"], r["task"]): r for r in map(json.loads, open(tmp_path / "r2" / "checkpoint.jsonl"))}
    for r in rows:
        r2 = rows2[(r["method"], r["task"])]
        for k in ("db_reward", "agent_tokens", "agent_calls", "tool_calls", "turns", "events", "calls_by_role"):
            assert r[k] == r2[k], (r["method"], r["task"], k)


@pytest.mark.parametrize("dummy", [0])
def test_search_drivers_smoke(tmp_path, dummy):
    from tau.search import main as smain

    srv, _ = fake_server.start()
    api = f"http://127.0.0.1:{srv.server_port}/v1"
    small = ["--max-tasks", "2", "--trials", "1", "--out", str(tmp_path / "s"), "--cache-dir", str(tmp_path / "c"),
             "--api-base", api, "--workers", "8"]
    try:
        smain(["--mode", "prep"] + small)
        prep = json.load(open(tmp_path / "s" / "prep" / "prep.json"))
        assert prep["lam"] >= 0
        smain(["--mode", "boost", "--seed", "0"] + small)
        res = json.load(open(tmp_path / "s" / "boost_s0" / "result.json"))
        assert res["train_evals"] > 0 and res["rounds"]
        cands = [json.loads(x) for x in open(tmp_path / "s" / "boost_s0" / "candidates.jsonl")]
        assert len(cands) == res["train_evals"] and all(len(c["workflow"]) <= 5 for c in cands)
        smain(["--mode", "global", "--seed", "0"] + small)
        g = json.load(open(tmp_path / "s" / "global_s0" / "result.json"))
        assert g["train_evals"] <= res["train_evals"]
    finally:
        srv.shutdown()
    # replay from the stores + cache, no server: the same search path and result
    smain(["--mode", "boost", "--seed", "0", "--max-tasks", "2", "--trials", "1", "--out", str(tmp_path / "s"),
           "--cache-dir", str(tmp_path / "c")])
    res2 = json.load(open(tmp_path / "s" / "boost_s0" / "result.json"))
    assert res2["final"] == res["final"] and res2["rounds"] == res["rounds"]
