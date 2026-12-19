"""The base graph is B0: the same requests to the model as tau2's llm_agent (so the same cache keys), (1) at the
litellm seam on a scripted conversation, (2) end to end: B0 run by tau/run.py first, then the base graph through
tau/sa with the same cache - no new model call, same conversations, same rewards."""
import json

import fake_server
import pytest
from tau2.agent.llm_agent import LLMAgent
from tau2.data_model.message import AssistantMessage, MultiToolMessage, ToolCall, ToolMessage, UserMessage
from tau2.registry import registry

import tau.sa.graph_agent as GA
from tau import run as tr
from tau.sa.graph_agent import GraphAgent, base_graph


def scripted_requests(agent, monkeypatch):
    """Feed a fixed conversation; record what reaches LiteLLM (messages after tau2's conversion, tools, kwargs)."""
    import tau2.utils.llm_utils as lu

    seen = []
    replies = iter([
        AssistantMessage(role="assistant", tool_calls=[ToolCall(id="c1", name="find_user_id_by_email",
                                                                arguments={"email": "a@b.com"})]),
        AssistantMessage(role="assistant", content="Which order?"),
        AssistantMessage(role="assistant", content="Done."),
    ])

    def fake_generate(model, messages, tools=None, tool_choice=None, call_name=None, **kw):
        seen.append({"messages": lu.to_litellm_messages(messages),
                     "tools": [t.openai_schema for t in tools] if tools else None, "kw": kw, "call_name": call_name})
        return next(replies)
    monkeypatch.setattr("tau2.agent.llm_agent.generate", fake_generate)
    monkeypatch.setattr(GA, "generate", fake_generate)
    st = agent.get_init_state()
    agent.set_seed(12345)
    m1 = UserMessage(role="user", content="Hi, I want to return something.")
    a1, st = agent.generate_next_message(m1, st)
    m2 = MultiToolMessage(role="tool", tool_messages=[ToolMessage(id="c1", role="tool", content='"user_1"',
                                                                   requestor="assistant")])
    a2, st = agent.generate_next_message(m2, st)
    a3, st = agent.generate_next_message(UserMessage(role="user", content="Order #W1."), st)
    return seen


def test_base_graph_sends_b0_requests(monkeypatch):
    env = registry.get_env_constructor("retail")()
    kw = dict(tools=env.get_tools(), domain_policy=env.get_policy(), llm=tr.MODEL, llm_args=dict(tr.AGENT_ARGS))
    b0 = scripted_requests(LLMAgent(**kw), monkeypatch)
    sa = scripted_requests(GraphAgent(**kw, domain="retail", graph=base_graph()), monkeypatch)
    assert len(b0) == len(sa) == 3
    assert json.dumps(b0, sort_keys=True, default=str) == json.dumps(sa, sort_keys=True, default=str)
    # and the system prompt is exactly tau2's
    assert sa[0]["messages"][0]["content"] == LLMAgent(**kw).system_prompt


def test_base_graph_replays_b0_from_cache(tmp_path):
    from tau.sa.evaluator import TauEval
    from tau.sa.graph_agent import register_graph

    ids = tr.load_split("heldout")[:3]
    srv, _ = fake_server.start()
    api = f"http://127.0.0.1:{srv.server_port}/v1"
    try:
        tr.main(["--methods", "B0", "--tasks", ",".join(ids), "--trials", "2", "--keep-prompts",
                 "--out", str(tmp_path / "b0"), "--cache-dir", str(tmp_path / "c"), "--api-base", api])
        ev = TauEval(tmp_path / "sa", [api], str(tmp_path / "c"), user_model=None, keep_prompts=True)
        agent = register_graph(base_graph(), "retail")
        seeds = tr.trial_seeds(2)
        rows = ev.run([(agent, "retail", t, s) for t in ids for s in seeds])
    finally:
        srv.shutdown()
    assert ev.lc.new_calls == 0, "the base graph sent a request B0 did not send"
    b0 = {(r["task"], r["seed"]): r for r in map(json.loads, open(tmp_path / "b0" / "checkpoint.jsonl"))}
    for (ag, _d, t, s), r in rows.items():
        assert r["db_reward"] == b0[(t, s)]["db_reward"]
        k = seeds.index(s)
        p_b0 = json.loads((tmp_path / "b0" / "sims" / "B0" / f"{t}_{k}.prompts.json").read_text())
        p_sa = json.loads(ev.conv_path(ag, "retail", t, s).read_text())["agent_prompts"]
        assert p_b0 == p_sa
        assert r["agent_side_calls"] == b0[(t, s)]["agent_calls"]
