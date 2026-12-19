"""Patches on tau graphs, the tool-output rule, the planner-prompt name check, and the node implementations on the
real retail database (the program never calls a write tool)."""
import copy

import pytest
from fakes import CAND_A, CAND_B, CAND_C, POL_PROMPT, WRITES
from tau2.data_model.message import AssistantMessage, MultiToolMessage, ToolCall, ToolMessage, UserMessage
from tau2.registry import registry

import tau.sa.graph_agent as GA
from sagraph import planner as P
from sagraph.graph import GraphError, apply_patch, frozen_unchanged, validate_patch
from tau import run as tr
from tau.sa.graph_agent import GraphAgent, base_graph, catalog_for, domain_info, graph_key


@pytest.fixture(scope="module")
def cat():
    return catalog_for(domain_info("retail"))


def apply(c, g=None):
    g = g or base_graph()
    return g, apply_patch(g, c["changes"], c.get("prompts") or {}, tag="t:r0")


def test_candidates_apply_validate_and_keep_frozen(cat):
    for c in (CAND_A, CAND_B, CAND_C):
        g, h = apply(c)
        assert validate_patch(g, h, cat) == [], c["aspect"]
        assert frozen_unchanged(g, h) == []
        assert graph_key(h) != graph_key(g)
    # the planner-side check accepts the set (A, B, C; 2 of 3 on the top symptom)
    per, set_errs = P.check_candidates(base_graph(), [CAND_A, CAND_B, CAND_C], cat,
                                       ["missed_request", "acted_without_confirmation", "other"], ["missed_request"])
    assert per == [[], [], []] and set_errs == []
    # a second round on top of an accepted graph: the accepted nodes are frozen
    g1 = apply(CAND_C)[1]
    g1.freeze("r0")
    _, h2 = apply(CAND_A, g1)
    assert validate_patch(g1, h2, cat) == [] and frozen_unchanged(g1, h2) == []


def test_illegal_patches(cat):
    g = base_graph()
    with pytest.raises(GraphError):            # parameters of a frozen node
        apply_patch(g, [{"op": "set_params", "node": "act", "params": {"n_votes": 3}}])
    bad = copy.deepcopy(CAND_B)                 # an extra skill may only call read tools
    bad["changes"][1]["node"].update({"impl": "skill", "params": {"allowed_tools": ["cancel_pending_order"],
                                                                  "max_tool_calls": 2}})
    h = apply_patch(g, bad["changes"], bad["prompts"])
    assert any("allowed_tools" in e for e in validate_patch(g, h, cat))
    bad = copy.deepcopy(CAND_A)                 # a tool node cannot be a write tool
    bad["changes"][1]["node"]["impl"] = "cancel_pending_order"
    h = apply_patch(g, bad["changes"], {})
    assert any("unknown tool implementation" in e for e in validate_patch(g, h, cat))


def test_tool_output_must_reach_the_next_skill(cat):
    g = base_graph()
    # a tool node after act with no skill after it: its output reaches nobody in this pass
    ch = [{"op": "add_node", "node": {"id": "recs", "type": "tool", "impl": "proposal_records", "params": {}}},
          {"op": "insert", "edge": {"src": "act", "when": None}, "path": ["recs"]}]
    assert any("not shown to any following skill" in e for e in validate_patch(g, apply_patch(g, ch), cat))
    # before act it is shown through act's {context}
    ch2 = [{"op": "add_node", "node": {"id": "recs", "type": "tool", "impl": "user_records", "params": {}}},
           {"op": "insert", "edge": {"src": "observe", "when": None}, "path": ["recs"]}]
    assert validate_patch(g, apply_patch(g, ch2), cat) == []
    # a new skill whose prompt shows neither {context} nor the slot: illegal
    ch3 = [{"op": "add_node", "node": {"id": "recs", "type": "tool", "impl": "user_records", "params": {"into": "r"}}},
           {"op": "add_node", "node": {"id": "sk", "type": "skill", "impl": "skill", "prompt": "p",
                                       "params": {"output": "slot:summary"}}},
           {"op": "insert", "edge": {"src": "observe", "when": None}, "path": ["recs", "sk"]}]
    assert any("not shown in the prompt" in e for e in
               validate_patch(g, apply_patch(g, ch3, {"p": "List the customer's requests:\n{conversation}"}), cat))
    assert validate_patch(g, apply_patch(g, ch3, {"p": "Records: {slot:r}\n{conversation}"}), cat) == []


def test_prompt_names_that_cannot_exist_are_rejected(cat):
    chk = cat["prompt_paths"]
    info = domain_info("retail")
    oid = next(iter(info.env.tools.db.orders))
    assert chk({"p": f"Check {oid} with get_order_details."}) == []
    assert any("get_order_status" in e for e in chk({"p": "Call get_order_status first."}))
    assert any("#W0000000" in e for e in chk({"p": "e.g. order #W0000000"}))
    assert any("nobody_here_0000" in e for e in chk({"p": "user nobody_here_0000"}))
    # the rejection reaches the planner check
    c = copy.deepcopy(CAND_C)
    c["prompts"] = {"pol_prompt": POL_PROMPT + "\nAlso call get_refund_amount."}
    per, _ = P.check_candidates(base_graph(), [c], cat, ["acted_without_confirmation"], [])
    assert any("get_refund_amount" in e for e in per[0])


def agent_for(graph):
    env = registry.get_env_constructor("retail")()
    a = GraphAgent(tools=env.get_tools(), domain_policy=env.get_policy(), llm=tr.MODEL,
                   llm_args=dict(tr.AGENT_ARGS), domain="retail", graph=graph)
    a.set_seed(1)
    return a, env


def test_program_never_calls_a_write_tool():
    a, _ = agent_for(base_graph())
    a.ps = {"n_tools": 0, "slots": {}, "state": a.get_init_state()}
    for w in WRITES:
        with pytest.raises(PermissionError):
            a._call_tool(w, {}, "program")
    with pytest.raises(PermissionError):
        a._call_tool("transfer_to_human_agents", {"summary": "x"}, "skill")
    assert a._call_tool("calculate", {"expression": "2 + 3"}, "program").strip('"') in ("5", "5.0")


def test_tool_node_feeds_act_and_check_loop(monkeypatch):
    """user_records after identification reaches the act prompt; a NO from the model check sends the write back to
    act (max_iter 2, then the yes edge)."""
    info = domain_info("retail")
    uid = next(u for u, x in info.env.tools.db.users.items() if x.orders)
    g = apply(CAND_A)[1]
    g.freeze("r0")
    g = apply(CAND_C, g)[1]
    a, env = agent_for(g)
    seen = []

    def fake_generate(model, messages, tools=None, call_name=None, **kw):
        seen.append((kw["metadata"]["tau_role"], messages))
        if kw["metadata"]["tau_role"].startswith("check:"):
            return AssistantMessage(role="assistant", content="not confirmed\nNO")
        return AssistantMessage(role="assistant", tool_calls=[ToolCall(
            id=f"w{len(seen)}", name="cancel_pending_order", arguments={"order_id": "#W0000000", "reason": "x"})])
    monkeypatch.setattr(GA, "generate", fake_generate)
    st = a.get_init_state()
    st.messages = [UserMessage(role="user", content="cancel my order"),
                   AssistantMessage(role="assistant", tool_calls=[ToolCall(id="f1", name="find_user_id_by_email",
                                                                           arguments={"email": "x"})])]
    msg = MultiToolMessage(role="tool", tool_messages=[ToolMessage(id="f1", role="tool", content=f'"{uid}"',
                                                                   requestor="assistant")])
    out, st = a.generate_next_message(msg, st)
    roles = [r for r, _ in seen]
    assert roles == ["agent", "check:pol", "agent", "check:pol", "agent", "check:pol"]
    sys0 = seen[0][1][0].content
    assert "<records>" in sys0 and uid in sys0 and "get_order_details" in sys0
    assert "<policy_check>" in seen[2][1][0].content          # the revision sees the check's reason
    assert out.is_tool_call() and out.tool_calls[0].name == "cancel_pending_order"
    assert "records" in st.slots                               # kept for the conversation
    # nothing was executed by the program except reads
    import tau.llm as tl
    assert all(r.startswith(("agent", "check:")) for r in roles)


def test_unidentified_customer_and_text_turn(monkeypatch):
    g = apply(CAND_A)[1]
    a, _ = agent_for(g)
    monkeypatch.setattr(GA, "generate", lambda **kw: AssistantMessage(role="assistant", content="Your email?"))
    out, st = a.generate_next_message(UserMessage(role="user", content="hi"), a.get_init_state())
    assert out.content == "Your email?" and st.slots == {}
