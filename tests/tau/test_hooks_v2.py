"""Library of the 2026-12-05 search: the confirm_guard fix (old failure reproduced, then fixed), the already-confirmed
pass, calc_first's condition, prefetch on the real retail database, and the search library's edits."""
import json
import random

from tau2.data_model.message import AssistantMessage, ToolCall, UserMessage
from tau2.registry import registry

import tau.hooks as H
from tau.hooks import LIBRARY, EDIT_KINDS, HookAgent, legal, make_hook, propose_edit, wf_key

WRITES = frozenset({"cancel_pending_order", "exchange_delivered_order_items", "modify_pending_order_address",
                    "modify_pending_order_items", "modify_pending_order_payment", "modify_user_address",
                    "return_delivered_order_items"})
CANCEL = {"order_id": "#W1234567", "reason": "no longer needed"}
TEXT_CALL = '<tool_call>{"name": "cancel_pending_order", "arguments": ' + json.dumps(CANCEL) + '}</tool_call>'


def agent(wf=()):
    env = registry.get_env_constructor("retail")()
    return HookAgent(tools=env.get_tools(), domain_policy=env.get_policy(), llm="openai/x", llm_args={"seed": 1},
                     domain="retail", workflow=wf)


def call(name, args, i="c1"):
    return AssistantMessage(role="assistant", tool_calls=[ToolCall(id=i, name=name, arguments=args)])


def fake_generate(model, messages, tools=None, **kw):
    """Qwen's behaviour seen in notes T14: asked to act with no tools available, it writes the call as text."""
    if tools:
        return call("cancel_pending_order", CANCEL, "c2")
    return AssistantMessage(role="assistant", content=TEXT_CALL)


def test_confirm_turn_old_failure_and_fix(monkeypatch):
    monkeypatch.setattr(H, "generate", fake_generate)
    a = agent((make_hook("confirm_guard", "before_write_call"),))
    s = a.get_init_state()
    s.messages = [UserMessage(role="user", content="Cancel my order #W1234567 please.")]
    proposed = call("cancel_pending_order", CANCEL)
    # the old confirmation turn (no tools): the call comes back as text, so the write would never run
    old = H.generate(model=a.llm, messages=a._system(s, "note") + s.messages, call_name="agent_response")
    assert not old.is_tool_call() and "<tool_call>" in old.content
    # the fixed turn keeps the tools: a real tool call, no text call
    new = a._ask_confirmation(proposed, s, "not confirmed")
    assert new.is_tool_call() and "<tool_call>" not in (new.content or "")


def test_already_confirmed_passes_without_model(monkeypatch):
    a = agent((make_hook("confirm_guard", "before_write_call"),))
    monkeypatch.setattr(a, "_confirm_reason", lambda *x: (_ for _ in ()).throw(AssertionError("model check ran")))
    s = a.get_init_state()
    s.messages = [UserMessage(role="user", content="I want to cancel an order."),
                  AssistantMessage(role="assistant", content="I will cancel order #W1234567 (reason: no longer "
                                                             "needed). Shall I proceed?"),
                  UserMessage(role="user", content="Yes, please.")]
    assert a._already_confirmed(call("cancel_pending_order", CANCEL), s)
    assert not a._already_confirmed(call("cancel_pending_order", {**CANCEL, "order_id": "#W7654321"}), s)
    s.messages[-1] = UserMessage(role="user", content="Wait, what will the refund be?")
    assert not a._already_confirmed(call("cancel_pending_order", CANCEL), s)


def test_calc_first_condition():
    a = agent()
    s = a.get_init_state()
    s.messages = [UserMessage(role="user", content="hi")]
    cancel = call("cancel_pending_order", CANCEL)
    assert a._needs_calc(cancel, s, None)
    assert not a._needs_calc(call("modify_pending_order_address", {"order_id": "#W1"}), s, None)
    assert not a._needs_calc(cancel, s, frozenset({"return_delivered_order_items"}))
    s.messages.append(call("calculate", {"expression": "10 + 5"}, "k"))
    assert not a._needs_calc(cancel, s, None)
    s.messages.append(call("return_delivered_order_items", {"order_id": "#W2"}, "w"))
    assert a._needs_calc(cancel, s, None)


def test_prefetch_reads_real_records():
    a = agent()
    env_db = registry.get_env_constructor("retail")().tools.db
    uid, user = next(iter(env_db.users.items()))
    s = a.get_init_state()
    assert a._prefetch_user(s, uid)
    keys = list(s.prefetched)
    assert keys[0].startswith("get_user_details") and sum(k.startswith("get_order_details") for k in keys) == \
        min(12, len(user.orders))
    assert not a._prefetch_user(s, uid)                                  # nothing new the second time
    oid = user.orders[0]
    item = env_db.orders[oid].items[0]
    w = call("return_delivered_order_items", {"order_id": oid, "item_ids": [item.item_id],
                                               "payment_method_id": "x"})
    s2 = a.get_init_state()
    assert a._prefetch_write(s2, w)
    assert any(k.startswith("get_product_details") and item.product_id in k for k in s2.prefetched)
    assert "<prefetched_records>" in a._system(s2, None)[0].content


def test_search_library_edits():
    rng = random.Random(0)
    wf, tried = (), {wf_key(())}
    seen = set()
    for _ in range(80):
        for kind in EDIT_KINDS:
            e = propose_edit(wf, kind, rng, WRITES, tried, library=LIBRARY)
            if e is None:
                continue
            new = e[1]
            assert legal(new, WRITES, LIBRARY)
            for h in new:
                seen.add((h.step, h.trigger))
                assert h.step not in ("plan", "reflect", "request_tracker")
                assert not (h.step == "vote" and (h.trigger != "before_write_call" or h.p("n") != 3))
            tried.add(wf_key(new))
            wf = new
    assert {s for s, _ in seen} == set(LIBRARY)
    assert not legal((make_hook("reflect", "after_tool_result"),), WRITES, LIBRARY)
    assert not legal((make_hook("vote", "before_reply_to_user"),), WRITES, LIBRARY)


def test_search2_smoke_and_replay(tmp_path):
    import fake_server

    from tau.search2 import main as smain

    srv, _ = fake_server.start()
    api = f"http://127.0.0.1:{srv.server_port}/v1"
    small = ["--max-tasks", "2", "--trials", "1", "--out", str(tmp_path / "s"), "--cache-dir", str(tmp_path / "c"),
             "--workers", "8"]
    try:
        smain(["--mode", "pair", "--seed", "0", "--api-base", api] + small)
    finally:
        srv.shutdown()
    b = json.load(open(tmp_path / "s" / "boost_s0" / "result.json"))
    g = json.load(open(tmp_path / "s" / "global_s0" / "result.json"))
    assert b["rounds"] and g["train_evals"] == b["train_evals"] == g["budget"]
    cb = [json.loads(x) for x in open(tmp_path / "s" / "boost_s0" / "candidates.jsonl")]
    cg = [json.loads(x) for x in open(tmp_path / "s" / "global_s0" / "candidates.jsonl")]
    assert len(cb) == b["train_evals"] and len({c["structure"] for c in cb}) == len(cb)
    assert [c["structure"] for c in cb if c.get("round") == 0] == [c["structure"] for c in cg if c.get("step") == 0]
    for r in b["rounds"]:
        if "candidate" in r:
            assert r["decided_at"] in (8, 16) and ("heldout_p10_16" in r) == (r["decided_at"] == 16)
    smain(["--mode", "boost", "--seed", "0"] + small)                    # replay from store + cache, no server
    b2 = json.load(open(tmp_path / "s" / "boost_s0" / "result.json"))
    assert b2["final"] == b["final"] and b2["rounds"] == b["rounds"]
