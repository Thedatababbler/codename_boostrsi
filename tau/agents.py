"""Our agents for tau2 (half-duplex), built on the benchmark's own ``LLMAgent`` through its agent interface.

Each method is B0 (tau2's default ``llm_agent``, unchanged) plus one added structure; everything else (system prompt,
tools, model, settings, seeds) is identical to B0:

* H1 policy check: before a tool call that changes the database, a separate model step sees the policy, the
  conversation and the proposed call and answers ALLOW or REVISE: <reason>; on REVISE the agent gets the reason and
  proposes again (at most 2 revisions; the last proposal is executed).
* H2 plan first: after the first customer message, one model step writes a short plan (what to verify, which tools,
  what to confirm); the plan is added to the agent's system prompt from then on.
* H3 argument check: before a tool call that changes the database, the records it refers to are re-read with the
  read-only tools and a model step answers MATCH or MISMATCH: <reason>; on MISMATCH the agent proposes again
  (at most 2 revisions).
* H4 = H1 + H3: every proposal gets the policy check, then (if allowed) the argument check; at most 2 revisions in
  total.
* B1 vote: at every agent step the action is sampled 3 times (sample 0 with the trial seed, i.e. B0's own call) and
  the most frequent action is taken (ties: the first sample).

The factory drops the ``task`` argument tau2 passes to every agent factory: no agent sees a task's expected actions,
outputs or evaluation criteria (tests/tau/test_no_leak.py).
"""
from __future__ import annotations

import json
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Optional

from tau2.agent.llm_agent import LLMAgent, LLMAgentState
from tau2.data_model.message import AssistantMessage, MultiToolMessage, SystemMessage, ToolMessage, UserMessage
from tau2.environment.environment import Environment
from tau2.utils.llm_utils import generate

from tau.llm import CURRENT_METER

PROMPTS = Path(__file__).parent / "prompts"
MAX_REVISIONS = 2
N_VOTE = 3


def prompt(name: str) -> str:
    return (PROMPTS / f"{name}.md").read_text(encoding="utf-8").strip()


@lru_cache(maxsize=None)
def write_tools(domain: str) -> frozenset[str]:
    """Names of the domain's tools that change the database (ToolType.WRITE in the benchmark's toolkit)."""
    from tau2.environment.toolkit import ToolType, get_tool_types
    from tau2.registry import registry

    env = registry.get_env_constructor(domain)()
    return frozenset(n for n, t in get_tool_types(env.tools).items() if t == ToolType.WRITE)


def render_call(msg: AssistantMessage) -> str:
    return "\n".join(f"{tc.name}({json.dumps(tc.arguments, ensure_ascii=False)})" for tc in msg.tool_calls or [])


def render_conversation(messages) -> str:
    lines = []
    for m in messages:
        if isinstance(m, UserMessage):
            lines.append(f"customer: {m.content}")
        elif isinstance(m, AssistantMessage):
            if m.is_tool_call():
                lines.append(f"agent tool call: {render_call(m)}")
            if m.has_text_content():
                lines.append(f"agent: {m.content}")
        elif isinstance(m, ToolMessage):
            lines.append(f"tool result: {m.content}")
    return "\n".join(lines)


def action_signature(msg: AssistantMessage):
    if msg.is_tool_call():
        return ("tool", tuple((tc.name, json.dumps(tc.arguments, sort_keys=True)) for tc in msg.tool_calls))
    return ("text", " ".join((msg.content or "").split()))


def last_verdict(text: str, ok: str, bad: str) -> tuple[Optional[bool], str]:
    """(True, '') for ok, (False, reason) for bad, (None, '') if no verdict line was found (treated as ok)."""
    for line in reversed([x.strip().strip("*`").strip() for x in (text or "").splitlines() if x.strip()]):
        u = line.upper()
        if u.startswith(bad):
            return False, line[len(bad):].lstrip(" :").strip() or "no reason given"
        if u.startswith(ok):
            return True, ""
    return None, ""


def _event(kind: str, **kw):
    m = CURRENT_METER.get()
    if m is not None:
        m.events.append({"kind": kind, **kw})


class SAState(LLMAgentState):
    plan: Optional[str] = None


class StructuredAgent(LLMAgent):
    def __init__(self, tools, domain_policy, llm, llm_args=None, *, domain: str, plan=False, policy_check=False,
                 arg_check=False, vote=1, **kw):
        super().__init__(tools=tools, domain_policy=domain_policy, llm=llm, llm_args=llm_args, **kw)
        self.domain = domain
        self.plan, self.policy_check, self.arg_check, self.vote = plan, policy_check, arg_check, vote
        self.by_name = {t.name: t for t in tools}

    # ---- state -------------------------------------------------------------------------------------------------
    def get_init_state(self, message_history=None) -> SAState:
        s = super().get_init_state(message_history)
        return SAState(system_messages=s.system_messages, messages=s.messages)

    # ---- model calls -------------------------------------------------------------------------------------------
    def _args(self, role: str, seed_offset: int = 0) -> dict:
        a = dict(self.llm_args)
        a["metadata"] = {**(a.get("metadata") or {}), "tau_role": role}
        if seed_offset and a.get("seed") is not None:
            a["seed"] = (a["seed"] * 1_000_003 + seed_offset) % (2**31 - 1)
        return a

    def _step_call(self, role: str, text: str) -> AssistantMessage:
        return generate(model=self.llm, messages=[UserMessage(role="user", content=text)], call_name=role,
                        **self._args(role))

    def _system(self, state: SAState, note: Optional[str]) -> list[SystemMessage]:
        extra = ""
        if state.plan:
            extra += f"\n<plan>\n{state.plan}\n</plan>"
        if note:
            extra += "\n" + note
        if not extra:
            return state.system_messages
        return [SystemMessage(role="system", content=state.system_messages[0].content + extra)]

    def _propose(self, state: SAState, note: Optional[str] = None) -> AssistantMessage:
        msgs = self._system(state, note) + state.messages
        outs = []
        for k in range(self.vote):
            outs.append(generate(model=self.llm, tools=self.tools, messages=msgs, call_name="agent_response",
                                 **self._args("agent" if k == 0 else "agent_vote", k)))
        if self.vote == 1:
            return outs[0]
        sig = [action_signature(m) for m in outs]
        c = Counter(sig)
        best = max(c.values())
        pick = next(i for i, s in enumerate(sig) if c[s] == best)  # ties: the first sample
        _event("vote", counts=sorted(c.values(), reverse=True), pick=pick)
        return outs[pick]

    # ---- checks ------------------------------------------------------------------------------------------------
    def _writes(self, msg: AssistantMessage) -> bool:
        return msg.is_tool_call() and any(tc.name in write_tools(self.domain) for tc in msg.tool_calls)

    def _policy_reason(self, msg, state) -> Optional[str]:
        out = self._step_call("h1_check", prompt("h1_policy_check").format(
            policy=self.domain_policy, conversation=render_conversation(state.messages), action=render_call(msg)))
        ok, why = last_verdict(out.content, "ALLOW", "REVISE")
        _event("h1", verdict=ok, reason=why)
        return why if ok is False else None

    def _records(self, msg: AssistantMessage) -> str:
        seen, out = set(), []

        def read(tool, **a):
            k = (tool, json.dumps(a, sort_keys=True))
            if k in seen or tool not in self.by_name:
                return None
            seen.add(k)
            try:
                r = self.by_name[tool](**a)
                txt = Environment.to_json_str(r)
            except Exception as e:  # noqa: BLE001 - a failed read is itself information for the check
                r, txt = None, f"Error: {e}"
            out.append(f"{tool}({json.dumps(a, ensure_ascii=False)}) -> {txt}")
            return r

        for tc in msg.tool_calls or []:
            a = tc.arguments or {}
            user_ids = set()
            if isinstance(a.get("order_id"), str):
                o = read("get_order_details", order_id=a["order_id"])
                if o is not None and getattr(o, "user_id", None):
                    user_ids.add(o.user_id)
            if isinstance(a.get("user_id"), str):
                user_ids.add(a["user_id"])
            for uid in sorted(user_ids):
                read("get_user_details", user_id=uid)
            for key in ("item_ids", "new_item_ids"):
                for iid in a.get(key) or []:
                    if isinstance(iid, str):
                        read("get_item_details", item_id=iid)
        return "\n".join(out) or "(the action refers to no record that a read-only tool can fetch)"

    def _arg_reason(self, msg, state) -> Optional[str]:
        out = self._step_call("h3_check", prompt("h3_argument_check").format(
            conversation=render_conversation(state.messages), action=render_call(msg), records=self._records(msg)))
        ok, why = last_verdict(out.content, "MATCH", "MISMATCH")
        _event("h3", verdict=ok, reason=why)
        return why if ok is False else None

    def _reason(self, msg, state) -> Optional[str]:
        if self.policy_check:
            r = self._policy_reason(msg, state)
            if r:
                return r
        if self.arg_check:
            return self._arg_reason(msg, state)
        return None

    # ---- the step ----------------------------------------------------------------------------------------------
    def _generate_next_message(self, message, state: SAState) -> AssistantMessage:
        if isinstance(message, MultiToolMessage):
            state.messages.extend(message.tool_messages)
        else:
            state.messages.append(message)
        if self.plan and state.plan is None and isinstance(message, UserMessage) and message.has_text_content():
            state.plan = (self._step_call("h2_plan", prompt("h2_plan").format(
                policy=self.domain_policy, conversation=render_conversation(state.messages))).content or "").strip()
            _event("h2", chars=len(state.plan))
        msg = self._propose(state)
        if self.policy_check or self.arg_check:
            for r in range(MAX_REVISIONS):
                if not self._writes(msg):
                    break
                why = self._reason(msg, state)
                if why is None:
                    break
                _event("revise", n=r + 1)
                msg = self._propose(state, prompt("revise_note").format(action=render_call(msg), reason=why))
        return msg


METHODS = {
    "B0": None,  # tau2's own llm_agent
    "H1_policy_check": dict(policy_check=True),
    "H2_plan_first": dict(plan=True),
    "H3_arg_check": dict(arg_check=True),
    "H4_policy_arg_check": dict(policy_check=True, arg_check=True),
    "B1_vote3": dict(vote=N_VOTE),
}


def agent_name(method: str) -> str:
    return "llm_agent" if METHODS[method] is None else f"tau_{method}"


def register(domain: str = "retail"):
    from tau2.registry import registry

    for m, opts in METHODS.items():
        if opts is None or agent_name(m) in registry._agent_factories:
            continue

        def factory(tools, domain_policy, _opts=opts, **kw):
            # kw holds task=... (and voice-only fields); none of it reaches the agent.
            return StructuredAgent(tools=tools, domain_policy=domain_policy, llm=kw.get("llm"),
                                   llm_args=kw.get("llm_args"), domain=domain, **_opts)

        registry.register_agent_factory(factory, agent_name(m))
