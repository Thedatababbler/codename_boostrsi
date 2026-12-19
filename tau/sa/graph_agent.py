"""A sagraph graph run as a tau2 agent (half-duplex), node implementations and the node catalog (design doc 4.2, 7).

How a graph maps onto tau2's loop. tau2 calls the agent once per agent turn (after a customer message or after the
results of the agent's tool call). One such turn is ONE PASS of the graph (entry -> END); the outer loop of the graph
is tau2's own conversation loop, which ends when the customer stops, the agent transfers, or tau2's step limit is
reached. The pass returns the agent's action for the turn: the current "proposal" (a message to the customer or a
tool call, which tau2 then executes and evaluates exactly as for its own agent).

Base graph (behaves exactly like tau2's llm_agent = B0, tests/tau_sa/test_base_equals_b0.py):
  [tool] observe   the incoming customer message / tool results are appended to the conversation (no model call, no
                   tool call; it only marks the start of the turn so that candidates can insert nodes before act)
  [skill] act      the agent: one Qwen call with the system prompt (instructions + policy) and the conversation,
                   all 16 retail tools visible; its reply is the proposal
  observe -> act -> END
Node implementations (catalog_for / catalog_text):
  tool nodes   the program calls READ-ONLY tools (or calculate) and stores the result in a slot (params.into); the
               slot is shown to later prompts through {context} (all slots) or {slot:NAME}. The program never calls a
               tool that changes the database (_call_tool refuses; tests/tau_sa/test_nodes.py).
  skill nodes  "act": an agent call (system prompt = the node's prompt, then the conversation; params allowed_tools =
               the tools visible in this phase, n_votes = sample the action n times and take the majority,
               temperature); its reply becomes the proposal (tau2 executes it after the pass).
               "skill": an extra Qwen call (the prompt as one user message) that may call read-only tools itself
               (allowed_tools, max_tool_calls); its reply goes to a slot.
  check nodes  rules on the proposal / conversation (no model call), or "model_check" (one Qwen call, last line
               YES / NO; the reply is stored in a slot so that a revision can see the reason).
Slots are kept for the turn (params.keep "turn", default for skills and checks) or for the rest of the conversation
("conversation", default for tool nodes). Hard limit: 30 program/skill tool calls per pass (doc 2.5).
Nothing here sees the task: tau2's agent factory passes task=..., which the factory drops (as tau.agents).
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from functools import lru_cache
from typing import Optional

from tau2.agent.llm_agent import AGENT_INSTRUCTION
from tau2.data_model.message import AssistantMessage, MultiToolMessage, SystemMessage, ToolMessage, UserMessage
from tau2.environment.environment import Environment
from tau2.utils.llm_utils import generate

from sagraph.engine import run_pass
from sagraph.graph import END, MAX_TOOL_CALLS_HARD, PLACEHOLDER, Edge, Graph, Node
from tau.agents import SAState, StructuredAgent, _event, action_signature, render_call, render_conversation
from tau.hooks import AFFIRM, CLOSING, HookAgent

BASE_ACT = "act"
ACT_PROMPT = ("<instructions>\n" + AGENT_INSTRUCTION + "\n</instructions>\n<policy>\n{policy}\n</policy>{context}")
SLOT_MAX = 6000


# ---- domain facts ---------------------------------------------------------------------------------------------------
class DomainInfo:
    """Tool names and types of a tau2 domain, the read tool for each id argument, record-id patterns (for the planner
    prompt check)."""

    def __init__(self, domain: str):
        from tau2.environment.toolkit import ToolType, get_tool_types
        from tau2.registry import registry

        self.domain = domain
        env = registry.get_env_constructor(domain)()
        self.env = env
        self.policy = env.get_policy()
        tools = env.get_tools()
        self.names = [t.name for t in tools]
        self.desc = {t.name: (t.openai_schema["function"].get("description") or "").strip() for t in tools}
        self.params = {t.name: t.openai_schema["function"].get("parameters") or {} for t in tools}
        types = get_tool_types(env.tools)
        self.writes = frozenset(n for n, t in types.items() if t == ToolType.WRITE)
        self.reads = frozenset(n for n, t in types.items() if t == ToolType.READ)
        self.program_tools = frozenset(self.reads | ({"calculate"} & set(self.names)))
        self.arg_tool = {}
        for n in sorted(self.reads):
            req = self.params[n].get("required") or []
            if len(req) == 1 and req[0].endswith("_id"):
                self.arg_tool[req[0]] = n
        self.list_tool = next((n for n in sorted(self.reads) if not (self.params[n].get("required") or [])), None)
        self.id_tools = [n for n in self.names if n.startswith("find_user_id")]
        db = env.tools.db
        self._db = db
        if domain == "retail":
            self.mention_rx = re.compile(r"#?W\d{7}")
            self.calc_writes = frozenset({"cancel_pending_order", "return_delivered_order_items",
                                          "exchange_delivered_order_items", "modify_pending_order_items"})
        else:
            self.mention_rx = re.compile(r"\b(?=[A-Z0-9]*\d)(?=[A-Z0-9]*[A-Z])[A-Z0-9]{6}\b")
            self.calc_writes = frozenset(self.writes)

    def tool_type(self, n):
        return "WRITE" if n in self.writes else "READ" if n in self.reads else "GENERIC"

    # record ids that can be checked cheaply against the domain's database
    def id_problems(self, text: str) -> list[str]:
        db, out = self._db, []
        users = getattr(db, "users", {}) or {}
        pay = {p for u in users.values() for p in (getattr(u, "payment_methods", {}) or {})}
        for m in re.finditer(r"\b[a-z]+_[a-z]+_\d{4}\b", text):
            if m.group(0) not in users:
                out.append(f"user id {m.group(0)!r}")
        for m in re.finditer(r"\b(?:credit_card|paypal|gift_card|certificate)_\d{4,8}\b", text):
            if m.group(0) not in pay:
                out.append(f"payment method id {m.group(0)!r}")
        if self.domain == "retail":
            items = {i for p in db.products.values() for i in p.variants}
            for m in re.finditer(r"#?W\d{7}\b", text):
                oid = m.group(0) if m.group(0).startswith("#") else "#" + m.group(0)
                if oid not in db.orders:
                    out.append(f"order id {m.group(0)!r}")
            for m in re.finditer(r"\b\d{10}\b", text):
                if m.group(0) not in items and m.group(0) not in db.products:
                    out.append(f"item / product id {m.group(0)!r}")
        elif hasattr(db, "reservations"):
            for m in self.mention_rx.finditer(text):
                if m.group(0) not in db.reservations and not re.fullmatch(r"HAT\d{3}", m.group(0)):
                    out.append(f"reservation id {m.group(0)!r}")
            for m in re.finditer(r"\bHAT\d{3}\b", text):
                if m.group(0) not in db.flights:
                    out.append(f"flight number {m.group(0)!r}")
        return out


@lru_cache(maxsize=None)
def domain_info(domain: str) -> DomainInfo:
    return DomainInfo(domain)


# ---- graphs ---------------------------------------------------------------------------------------------------------
def base_graph() -> Graph:
    g = Graph("tau_base", "observe",
              [Node("observe", "tool", "observe", {}, None,
                    "turn start: the incoming customer message / tool results are added to the conversation (no model "
                    "call, no tool call)"),
               Node(BASE_ACT, "skill", "act", {}, "act",
                    "the agent: sees the conversation and the policy, calls one of the domain tools or replies to the "
                    "customer (tau2 executes the action after the pass)")],
              [Edge("observe", BASE_ACT, "seq"), Edge(BASE_ACT, END, "seq")],
              {"act": ACT_PROMPT})
    g.freeze("base")
    return g


def behaviour_json(g: Graph) -> dict:
    """What determines a graph's behaviour (not its name, notes, frozen set or history)."""
    used = sorted({n.prompt for n in g.nodes.values() if n.prompt})
    return {"entry": g.entry,
            "nodes": sorted([[n.id, n.type, n.impl, json.dumps(n.params, sort_keys=True), n.prompt]
                             for n in g.nodes.values()]),
            "edges": sorted([[e.src, e.dst, e.kind, e.when or "", e.max_iter or 0] for e in g.edges]),
            "prompts": {p: g.prompts[p] for p in used}}


def graph_key(g: Graph) -> str:
    return "sa_" + hashlib.sha256(json.dumps(behaviour_json(g), sort_keys=True).encode()).hexdigest()[:12]


# ---- catalog --------------------------------------------------------------------------------------------------------
SLOT_RX = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,30}")
TOOL_IMPLS = ("identified_user", "user_records", "proposal_records", "mentioned_records", "list_catalog")
RETAIL_TOOL_IMPLS = ("proposal_products", "proposal_amounts")
PLACEHOLDERS = {"policy", "context", "conversation", "proposal", "last_customer_message", "tool_list", "write_tools",
                "slot"}


def _num(lo, hi, integer=False):
    return lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and lo <= v <= hi and \
        (not integer or float(v).is_integer())


def _slot(v):
    return isinstance(v, str) and SLOT_RX.fullmatch(v) is not None


def _tools_in(allowed):
    return lambda v: isinstance(v, list) and all(isinstance(x, str) for x in v) and set(v) <= set(allowed)


def _one_of(*vals):
    return lambda v: isinstance(v, (str, int, float)) and not isinstance(v, bool) and v in vals


def catalog_for(info: DomainInfo) -> dict:
    keep = _one_of("turn", "conversation")
    base = {"into": _slot, "keep": keep}
    tool = {"observe": {}, **{t: dict(base) for t in TOOL_IMPLS}}
    tool["user_records"]["max_records"] = _num(1, 20, True)
    if info.domain == "retail":
        tool.update({t: dict(base) for t in RETAIL_TOOL_IMPLS})
    nonempty_tools = lambda v: _tools_in(info.names)(v) and len(v) > 0  # noqa: E731
    return {
        "tool": tool,
        "skill": {"act": {"allowed_tools": _tools_in(info.names), "n_votes": _one_of(1, 3, 5),
                          "temperature": _num(0.0, 1.5)},
                  "skill": {"allowed_tools": _tools_in(info.program_tools), "max_tool_calls": _num(0, 30, True),
                            "output": lambda v: isinstance(v, str) and v.startswith("slot:") and _slot(v[5:]),
                            "keep": keep, "temperature": _num(0.0, 1.5)}},
        "check": {"proposal_calls": {"tools": nonempty_tools}, "proposal_is_text": {}, "proposal_ends": {},
                  "first_customer_turn": {}, "incoming_results": {"tools": nonempty_tools,
                                                                  "outcome": _one_of("any", "error", "success")},
                  "user_identified": {}, "customer_affirmed": {}, "already_confirmed": {},
                  "no_calc_since_write": {"tools": lambda v: _tools_in(info.writes)(v) and len(v) > 0},
                  "turn_at_least": {"n": _num(1, 100, True)},
                  "slot_verdict": {"slot": _slot, "word": lambda v: isinstance(v, str) and 0 < len(v) <= 30},
                  "model_check": {"temperature": _num(0.0, 1.5), "into": _slot, "keep": keep}},
        "agent_tools": set(info.names), "placeholders": set(PLACEHOLDERS),
        # user fix 1 (2026-12-08): a tool node's output must be shown in the following skill's prompt
        "tool_outputs": {t: set() for t in tool if t != "observe"},
        "generic_output_placeholder": "context",
        "prompt_paths": prompt_problems(info),
    }


TOOLISH = re.compile(r"\b((?:get|find|list|modify|cancel|return|exchange|transfer|calculate|update|book|search|send)"
                     r"_[a-z_]+)\b")


def prompt_problems(info: DomainInfo):
    """User fix 3 (2026-12-08), tau version: names in planner-written prompts that cannot exist are rejected - tool
    names that are not tools of the domain, and record ids (user / order / item / product / payment method /
    reservation / flight) that are not in the domain's database."""
    argnames = {k for p in info.params.values() for k in (p.get("properties") or {})}

    def check(prompts: dict) -> list:
        out = []
        for name, text in (prompts or {}).items():
            text = str(text)
            for m in TOOLISH.finditer(text):
                w = m.group(1)
                if w not in info.names and w not in argnames:
                    out.append(f"prompt {name!r} names the tool {w!r}, which is not a tool of this domain (tools: "
                               f"{info.names})")
            for p in info.id_problems(text):
                out.append(f"prompt {name!r} names the {p}, which does not exist in the database (do not invent "
                           "record ids; prompts must work for any customer)")
        return out
    return check


def catalog_text(info: DomainInfo) -> str:
    tl = "\n".join(f"  {n} [{info.tool_type(n)}]: {info.desc[n][:300]}" for n in info.names)
    retail = info.domain == "retail"
    return f"""Domain: tau2 {info.domain} customer service. Each graph pass is ONE agent turn: it starts when a customer
message or the results of the agent's last tool call arrive, and must end with a proposal (a message to the customer
or one tool call) that tau2 then executes. The outer loop (next pass) is tau2's conversation loop; the conversation
ends when the customer stops, the agent transfers, or the step limit is reached. A database-changing (WRITE) call is
executed by tau2 only when an "act" node proposes it; the program itself never calls a WRITE tool.

Domain tools ({len(info.names)}; READ = read-only, WRITE = changes the database):
{tl}

Tool node implementations (no model call; the program calls READ tools / calculate; the result goes to slot
params.into, default the node id, kept for params.keep = "conversation" (default) or "turn"):
  identified_user {{into, keep}}           get_user_details of the customer once identified (a successful
                                         {'/'.join(info.id_tools) or 'get_user_details'} result in the conversation)
  user_records {{into, keep, max_records (1..20, default 12)}}   the identified customer's details and the details
                                         of each of their {'orders' if retail else 'reservations'}
  proposal_records {{into, keep}}          the records the current proposal refers to (every *_id argument read with
                                         {sorted(info.arg_tool.values())}; the user of an order / reservation too)
  mentioned_records {{into, keep}}         the {'orders' if retail else 'reservations'} whose ids appear in the conversation
  list_catalog {{into, keep}}              {info.list_tool or '(none)'}()""" + ("""
  proposal_products {into, keep}         get_product_details of the products of the items the proposal names (all
                                         variants with price and availability)
  proposal_amounts {into, keep}          for a proposed cancel / return / exchange / item modification: the prices of
                                         the items involved and the refund or price difference computed with calculate"""
                                         if retail else "") + f"""
Skill node implementations (one model call each, the local agent model):
  act    {{allowed_tools (list; default all domain tools), n_votes (1|3|5; >1 = sample the action n times, majority,
         ties -> first), temperature (0..1.5; default 0.7)}}: the agent acting. The node's prompt is the SYSTEM prompt;
         the conversation follows. Its reply (a tool call or a message) becomes the proposal. A later act node
         replaces the proposal. A new act prompt should contain {{policy}} and {{context}}.
  skill  {{allowed_tools (READ tools / calculate only), max_tool_calls (0..30), output ("slot:NAME"; default the
         node id), keep ("turn" default | "conversation"), temperature}}: an extra model call (the prompt as one user
         message); it may call the allowed read-only tools itself; its final reply text goes to the slot.
Check node implementations (outcome yes / no):
  proposal_calls {{tools: list}}           the proposal calls one of these tools (e.g. the WRITE tools)
  proposal_is_text                       the proposal is a message to the customer
  proposal_ends                          the proposal transfers to a human or says goodbye
  first_customer_turn                    this turn starts with the customer's first message
  incoming_results {{tools, outcome any|error|success}}   this turn starts with results of one of these tools
  user_identified                        the customer has been identified (successful lookup in the conversation)
  customer_affirmed                      the customer's latest message is a plain yes / confirmation
  already_confirmed                      the customer just confirmed and the agent's message before named every id of
                                         the proposed call (rule from tau.hooks confirm_guard)
  no_calc_since_write {{tools: WRITE tools}}  the proposal is one of these writes and no calculate call happened
                                         since the last write (or the start)
  turn_at_least {{n}}                      this is the agent's n-th turn or later
  slot_verdict {{slot, word}}              the last line of the slot starts with `word` (case-insensitive)
  model_check {{temperature, into, keep}}  one model call with the node's prompt; YES / NO on the reply's last line;
                                         the reply (with the proposal) is stored in slot `into` (default node id) so
                                         that a following act node sees the reason through {{context}}
Prompt placeholders: {{policy}} (the domain policy), {{context}} (every slot of this turn and conversation, as
  <name>...</name> blocks; empty if none), {{conversation}} (the conversation so far as text), {{proposal}} (the
  current proposal), {{last_customer_message}}, {{tool_list}} (tool names and descriptions), {{write_tools}},
  {{slot:NAME}}.
Rules specific to this domain:
- The base act node is frozen and its prompt shows {{context}}: a node inserted before it (on the edge
  observe -> act) can feed it; a check after it (on the edge act -> END) can send the turn back to it with a loop
  edge (max_iter 1..5) so that the agent proposes again with the check's reason in {{context}}.
- Every new tool node's output must be shown to the skill node that follows it ({{context}} or {{slot:NAME}}).
- Prompts must work for any customer: do not put record ids (orders, users, items, reservations) or tool names that
  do not exist into prompts; such candidates are rejected.
- Nothing in the graph may know a task's expected outcome; checks can only use the conversation, the policy and the
  database through READ tools.
- The two examples in the rules below come from another dataset (improve -> evaluate -> replace_if_better); here the
  base graph is observe -> act -> END. Two legal examples here:
  (1) before every write, a model check against the policy; on NO the agent proposes again (at most twice):
    {{"op": "add_node", "node": {{"id": "is_write", "type": "check", "impl": "proposal_calls",
      "params": {{"tools": {sorted(info.writes)}}}}}}},
    {{"op": "add_node", "node": {{"id": "pol", "type": "check", "impl": "model_check", "prompt": "pol_prompt",
      "params": {{"into": "policy_check"}}}}}},
    {{"op": "insert", "edge": {{"src": "act", "when": null}}, "path": ["is_write", "pol"], "on": "yes"}},
    {{"op": "add_edge", "src": "is_write", "dst": "END", "kind": "branch", "when": "no"}},
    {{"op": "add_edge", "src": "pol", "dst": "act", "kind": "loop", "when": "no", "max_iter": 2}}
    (pol "yes" -> END is created by the insert; pol_prompt shows {{policy}}, {{conversation}}, {{proposal}} and ends
    with "answer YES if the action is allowed, otherwise NO".)
  (2) once the customer is identified, put their records into the context before the agent acts:
    {{"op": "add_node", "node": {{"id": "ident", "type": "check", "impl": "user_identified", "params": {{}}}}}},
    {{"op": "add_node", "node": {{"id": "recs", "type": "tool", "impl": "user_records", "params": {{"into": "records"}}}}}},
    {{"op": "insert", "edge": {{"src": "observe", "when": null}}, "path": ["ident", "recs"], "on": "yes"}},
    {{"op": "add_edge", "src": "ident", "dst": "act", "kind": "branch", "when": "no"}}

# Domain policy (the agent's system prompt shows it through {{policy}})
{info.policy}"""


def purpose(domain: str) -> str:
    return (f"The graph describes how one customer-service agent (a local Qwen3-14B model) handles a tau2 {domain} "
            "conversation with a simulated customer: it reads the customer's messages, looks up records with read-only "
            "tools, changes the database with write tools, and replies. A conversation succeeds if, at its end, the "
            "database is in the state the customer's request required (the expected state is never shown to the "
            "graph, the planner or the classifier). The search grows the graph so that more conversations succeed, "
            "weighting the tasks the current graph fails most.")


# ---- the agent ------------------------------------------------------------------------------------------------------
class GState(SAState):
    slots: dict = {}          # conversation-kept slots (name -> text), in insertion order
    n_turns: int = 0


def render_proposal(msg: Optional[AssistantMessage]) -> str:
    if msg is None:
        return "(no action proposed yet in this turn)"
    if msg.is_tool_call():
        return "tool call: " + render_call(msg)
    return "message to the customer: " + (msg.content or "")


class GraphAgent(StructuredAgent):
    def __init__(self, tools, domain_policy, llm, llm_args=None, *, domain: str, graph: Graph, **kw):
        super().__init__(tools=tools, domain_policy=domain_policy, llm=llm, llm_args=llm_args, domain=domain, **kw)
        self.g = graph
        self.info = domain_info(domain)
        self.ps: dict = {}

    def get_init_state(self, message_history=None) -> GState:
        s = super().get_init_state(message_history)
        return GState(system_messages=s.system_messages, messages=s.messages)

    # ---- the turn = one pass --------------------------------------------------------------------------------------
    def _generate_next_message(self, message, state: GState) -> AssistantMessage:
        new = list(message.tool_messages) if isinstance(message, MultiToolMessage) else [message]
        state.messages.extend(new)                     # what tau2's LLMAgent does first (the observe node)
        state.n_turns += 1
        self.ps = {"incoming": new, "proposal": None, "slots": {}, "n_tools": 0, "state": state}
        trace: list = []
        end = run_pass(self.g, state, self._impl, trace)
        _event("pass", trace=[[n, o] for n, o in trace], end=end)
        msg = self.ps["proposal"]
        if msg is None:          # a pass that bypassed every act node: the frozen base act answers (logged)
            _event("fallback_act")
            msg = self._act(self.g.nodes[BASE_ACT])
        return msg

    def _impl(self, node: Node, state: GState):
        if node.type == "tool":
            if node.impl != "observe":
                self._tool_node(node, state)
            return None
        if node.type == "skill":
            if node.impl == "act":
                self.ps["proposal"] = self._act(node)
            else:
                self._skill(node, state)
            return None
        v = self._check(node, state)
        _event("check", node=node.id, verdict=v)
        return v

    # ---- slots and prompts ------------------------------------------------------------------------------------------
    def _store(self, name: str, text: str, keep: str):
        state = self.ps["state"]
        text = str(text)[:SLOT_MAX]
        if keep == "conversation":
            state.slots = {**{k: v for k, v in state.slots.items() if k != name}, name: text}
            self.ps["slots"].pop(name, None)
        else:
            self.ps["slots"][name] = text

    def _all_slots(self) -> dict:
        state = self.ps["state"]
        return {**state.slots, **self.ps["slots"]}

    def _context(self) -> str:
        s = self._all_slots()
        if not s:
            return ""
        return "\n" + "\n".join(f"<{k}>\n{v}\n</{k}>" for k, v in s.items())

    def _render(self, template: str) -> str:
        state = self.ps["state"]
        slots = self._all_slots()

        def last_customer():
            m = next((m for m in reversed(state.messages) if isinstance(m, UserMessage) and m.has_text_content()),
                     None)
            return m.content if m else "(none)"
        vals = {"policy": lambda: self.domain_policy, "context": self._context,
                "conversation": lambda: render_conversation(state.messages),
                "proposal": lambda: render_proposal(self.ps.get("proposal")),
                "last_customer_message": last_customer,
                "tool_list": lambda: "\n".join(f"- {n}: {self.info.desc[n][:200]}" for n in self.info.names),
                "write_tools": lambda: ", ".join(sorted(self.info.writes))}

        def sub(m):
            k = m.group(1)
            if k.startswith("slot:"):
                return str(slots.get(k[5:], "(empty)"))
            f = vals.get(k)
            return str(f()) if f else m.group(0)
        return PLACEHOLDER.sub(sub, template)

    # ---- model calls ----------------------------------------------------------------------------------------------
    def _llm_args(self, role: str, p: dict, k: int = 0) -> dict:
        a = self._args(role, k)
        if p.get("temperature") is not None:
            a["temperature"] = float(p["temperature"])
        return a

    def _act(self, node: Node) -> AssistantMessage:
        state = self.ps["state"]
        p = node.params
        allowed = p.get("allowed_tools")
        tools = self.tools if allowed is None else [t for t in self.tools if t.name in set(allowed)]
        text = self._render(self.g.prompts[node.prompt])
        sysm = (state.system_messages if len(state.system_messages) == 1 and state.system_messages[0].content == text
                else [SystemMessage(role="system", content=text)])
        msgs = sysm + state.messages
        role = "agent" if node.id == BASE_ACT else f"act:{node.id}"
        first = generate(model=self.llm, tools=tools or None, messages=msgs, call_name="agent_response",
                         **self._llm_args(role, p))
        n = int(p.get("n_votes", 1) or 1)
        if n <= 1:
            return first
        outs = [first] + [generate(model=self.llm, tools=tools or None, messages=msgs, call_name="agent_response",
                                   **self._llm_args("agent_vote", p, k)) for k in range(1, n)]
        sig = [action_signature(m) for m in outs]
        c = Counter(sig)
        best = max(c.values())
        pick = next(i for i, s in enumerate(sig) if c[s] == best)
        _event("vote", node=node.id, counts=sorted(c.values(), reverse=True), pick=pick)
        return outs[pick]

    def _call_tool(self, name: str, args: dict, who: str) -> str:
        """Program / skill tool call: read-only tools and calculate only (never a database-changing tool)."""
        if name in self.info.writes or name not in self.info.program_tools:
            raise PermissionError(f"the program may not call {name!r}")
        if self.ps["n_tools"] >= MAX_TOOL_CALLS_HARD:
            return "Error: 30 tool calls in this turn (hard limit)"
        self.ps["n_tools"] += 1
        _event("tool", who=who, tool=name)
        try:
            return Environment.to_json_str(self.by_name[name](**(args or {})))[:SLOT_MAX]
        except Exception as e:  # noqa: BLE001 - a failed read is information
            return f"Error: {e}"

    def _obj(self, name, **a):
        """A read for the program's own use (counted as a program tool call); None on error."""
        if name not in self.by_name or self.ps["n_tools"] >= MAX_TOOL_CALLS_HARD:
            return None
        if name in self.info.writes:
            raise PermissionError(name)
        self.ps["n_tools"] += 1
        _event("tool", who="program", tool=name)
        try:
            return self.by_name[name](**a)
        except Exception:  # noqa: BLE001
            return None

    def _skill(self, node: Node, state: GState):
        p = node.params
        allowed = [t for t in p.get("allowed_tools", []) if t in self.info.program_tools]
        max_calls = min(int(p.get("max_tool_calls", 0) or 0), MAX_TOOL_CALLS_HARD - self.ps["n_tools"])
        msgs: list = [UserMessage(role="user", content=self._render(self.g.prompts[node.prompt]))]
        tools = [t for t in self.tools if t.name in allowed] if allowed and max_calls > 0 else None
        role = f"skill:{node.id}"
        used, final = 0, ""
        for _ in range(MAX_TOOL_CALLS_HARD + 2):
            r = generate(model=self.llm, tools=tools, messages=msgs, call_name=role, **self._llm_args(role, p))
            if not r.is_tool_call() or tools is None:
                final = r.content or ""
                break
            msgs.append(r)
            for tc in r.tool_calls:
                if used >= max_calls:
                    res = "Tool-call budget of this step is used up. Give your final answer now."
                elif tc.name not in allowed:
                    res = f"Error: tool {tc.name!r} is not available here."
                else:
                    used += 1
                    res = self._call_tool(tc.name, tc.arguments or {}, "skill")
                msgs.append(ToolMessage(id=tc.id, role="tool", content=res, requestor="assistant"))
            if used >= max_calls:
                tools = None
        out = p.get("output") or f"slot:{node.id}"
        self._store(out[5:], final.strip(), p.get("keep", "turn"))

    # ---- tool nodes -----------------------------------------------------------------------------------------------
    def _calls_by_id(self, state) -> dict:
        out = {}
        for m in state.messages:
            if isinstance(m, AssistantMessage) and m.is_tool_call():
                for tc in m.tool_calls:
                    out[tc.id] = tc
        return out

    def _user_id(self, state) -> Optional[str]:
        calls = self._calls_by_id(state)
        uid = None
        for m in state.messages:
            if not isinstance(m, ToolMessage) or m.error or (m.content or "").startswith("Error"):
                continue
            tc = calls.get(m.id)
            if tc is None:
                continue
            if tc.name.startswith("find_user_id"):
                uid = (m.content or "").strip().strip('"') or uid
            elif tc.name == "get_user_details" and isinstance((tc.arguments or {}).get("user_id"), str):
                uid = tc.arguments["user_id"]
        return uid

    def _records_text(self, reads) -> str:
        out, seen = [], set()
        for tool, a in reads:
            k = f"{tool}({json.dumps(a, sort_keys=True, ensure_ascii=False)})"
            if k in seen or tool not in self.by_name:
                continue
            seen.add(k)
            out.append(f"{k} -> {self._call_tool(tool, a, 'program')}")
        return "\n".join(out)

    def _tool_node(self, node: Node, state: GState):
        p, impl, info = node.params, node.impl, self.info
        into, keep = p.get("into") or node.id, p.get("keep", "conversation")
        msg = self.ps.get("proposal")
        txt = ""
        if impl in ("identified_user", "user_records"):
            uid = self._user_id(state)
            if uid is None:
                txt = "(the customer is not identified yet)"
            elif impl == "identified_user":
                txt = self._records_text([("get_user_details", {"user_id": uid})])
            else:
                u = self._obj("get_user_details", user_id=uid)
                ids = list(getattr(u, "orders", None) or getattr(u, "reservations", None) or [])
                key = "order_id" if getattr(u, "orders", None) is not None else "reservation_id"
                reads = [("get_user_details", {"user_id": uid})] + [
                    (info.arg_tool[key], {key: x}) for x in ids[:int(p.get("max_records", 12))] if key in info.arg_tool]
                txt = self._records_text(reads)
        elif impl == "proposal_records":
            reads = []
            for tc in (msg.tool_calls if msg is not None and msg.is_tool_call() else []):
                for k, v in (tc.arguments or {}).items():
                    tool = info.arg_tool.get("item_id") if k in ("item_ids", "new_item_ids") else info.arg_tool.get(k)
                    for x in (v if isinstance(v, list) else [v]):
                        if tool and isinstance(x, str):
                            reads.append((tool, {tool_param(info, tool): x}))
                    if k in ("order_id", "reservation_id") and isinstance(v, str) and tool:
                        rec = self._obj(tool, **{k: v})
                        if getattr(rec, "user_id", None):
                            reads.append(("get_user_details", {"user_id": rec.user_id}))
            txt = self._records_text(reads) or "(the current proposal refers to no record)"
        elif impl == "mentioned_records":
            key = "order_id" if info.domain == "retail" else "reservation_id"
            ids = []
            for m in state.messages:
                if isinstance(m, (UserMessage, AssistantMessage)) and m.content:
                    for x in info.mention_rx.findall(m.content):
                        x = ("#" + x if info.domain == "retail" and not x.startswith("#") else x)
                        if x not in ids:
                            ids.append(x)
            tool = info.arg_tool.get(key)
            txt = self._records_text([(tool, {key: x}) for x in ids[:12]]) if tool else ""
            txt = txt or "(no record id mentioned in the conversation)"
        elif impl == "list_catalog":
            txt = self._records_text([(info.list_tool, {})]) if info.list_tool else "(none)"
        elif impl == "proposal_products":
            txt = self._proposal_products(msg) or "(the current proposal names no item)"
        elif impl == "proposal_amounts":
            txt = self._proposal_amounts(msg) or "(the current proposal involves no refund or price difference)"
        self._store(into, txt, keep)

    def _proposal_products(self, msg) -> str:
        products, reads = [], []
        for tc in (msg.tool_calls if msg is not None and msg.is_tool_call() else []):
            a = tc.arguments or {}
            wanted = {x for k in ("item_ids", "new_item_ids") for x in (a.get(k) or []) if isinstance(x, str)}
            if isinstance(a.get("order_id"), str):
                o = self._obj("get_order_details", order_id=a["order_id"])
                for it in (getattr(o, "items", None) or []):
                    if getattr(it, "item_id", None) in wanted or not wanted:
                        if it.product_id not in products:
                            products.append(it.product_id)
            for iid in sorted(wanted):
                it = self._obj("get_item_details", item_id=iid)
                pid = getattr(it, "product_id", None)
                if pid and pid not in products:
                    products.append(pid)
        reads = [("get_product_details", {"product_id": x}) for x in products]
        return self._records_text(reads)

    def _proposal_amounts(self, msg) -> str:
        out = []
        for tc in (msg.tool_calls if msg is not None and msg.is_tool_call() else []):
            if tc.name not in self.info.calc_writes:
                continue
            a = tc.arguments or {}
            o = self._obj("get_order_details", order_id=a.get("order_id")) if isinstance(a.get("order_id"), str) \
                else None
            if o is None:
                out.append(f"{tc.name}: order {a.get('order_id')!r} not found")
                continue
            price = {}
            for it in o.items:
                price.setdefault(it.item_id, it.price)
            if tc.name == "cancel_pending_order":
                old = [it.price for it in o.items]
                expr = " + ".join(f"{x:.2f}" for x in old) or "0"
                out.append(f"{tc.name} on {o.order_id}: refund of all items = {expr} = "
                           f"{self._call_tool('calculate', {'expression': expr}, 'program')}")
                continue
            old_ids = [x for x in (a.get("item_ids") or []) if isinstance(x, str)]
            old = [price.get(x) for x in old_ids]
            line = f"{tc.name} on {o.order_id}: items {old_ids} cost {old}"
            if tc.name == "return_delivered_order_items":
                expr = " + ".join(f"{x:.2f}" for x in old if x is not None) or "0"
                line += f"; refund = {expr} = {self._call_tool('calculate', {'expression': expr}, 'program')}"
            else:
                new_ids = [x for x in (a.get("new_item_ids") or []) if isinstance(x, str)]
                new = [getattr(self._obj("get_item_details", item_id=x), "price", None) for x in new_ids]
                line += f"; new items {new_ids} cost {new}"
                if all(x is not None for x in old + new) and old:
                    expr = f"({' + '.join(f'{x:.2f}' for x in new) or '0'}) - ({' + '.join(f'{x:.2f}' for x in old)})"
                    line += (f"; price difference new - old = {expr} = "
                             f"{self._call_tool('calculate', {'expression': expr}, 'program')} (positive: the "
                             "customer pays, negative: the customer is refunded)")
            out.append(line)
        return "\n".join(out)

    # ---- checks ---------------------------------------------------------------------------------------------------
    def _check(self, node: Node, state: GState) -> str:
        p, r = node.params, node.impl
        msg = self.ps.get("proposal")
        info = self.info

        def yn(b):
            return "yes" if b else "no"
        names = {tc.name for tc in (msg.tool_calls or [])} if msg is not None and msg.is_tool_call() else set()
        if r == "proposal_calls":
            return yn(bool(names & set(p.get("tools") or info.writes)))
        if r == "proposal_is_text":
            return yn(msg is not None and not msg.is_tool_call())
        if r == "proposal_ends":
            return yn("transfer_to_human_agents" in names or (msg is not None and not msg.is_tool_call()
                                                              and bool(CLOSING.search(msg.content or ""))))
        if r == "first_customer_turn":
            users = [m for m in state.messages if isinstance(m, UserMessage) and m.has_text_content()]
            inc = self.ps["incoming"]
            return yn(len(users) == 1 and any(m is users[0] for m in inc))
        if r == "incoming_results":
            calls = self._calls_by_id(state)
            want, oc = set(p.get("tools") or []), p.get("outcome", "any")
            for m in self.ps["incoming"]:
                if isinstance(m, ToolMessage) and getattr(calls.get(m.id), "name", None) in want:
                    err = bool(m.error or (m.content or "").startswith("Error"))
                    if oc == "any" or (oc == "error") == err:
                        return "yes"
            return "no"
        if r == "user_identified":
            return yn(self._user_id(state) is not None)
        if r == "customer_affirmed":
            m = next((m for m in reversed(state.messages) if isinstance(m, UserMessage) and m.has_text_content()), None)
            return yn(m is not None and bool(AFFIRM.search(m.content or "")))
        if r == "already_confirmed":
            return yn(msg is not None and msg.is_tool_call() and self._already_confirmed(msg, state))
        if r == "no_calc_since_write":
            rel = names & set(p.get("tools") or info.calc_writes)
            if not rel:
                return "no"
            for m in reversed(state.messages):
                if isinstance(m, AssistantMessage) and m.is_tool_call():
                    ns = {tc.name for tc in m.tool_calls}
                    if "calculate" in ns:
                        return "no"
                    if ns & info.writes:
                        return "yes"
            return "yes"
        if r == "turn_at_least":
            return yn(state.n_turns >= int(p.get("n", 1)))
        if r == "slot_verdict":
            v = str(self._all_slots().get(p.get("slot"), ""))
            last = [x.strip().strip("*`").strip() for x in v.splitlines() if x.strip()]
            return yn(bool(last) and last[-1].upper().startswith(str(p.get("word", "")).upper()))
        if r == "model_check":
            role = f"check:{node.id}"
            out = generate(model=self.llm, messages=[UserMessage(role="user", content=self._render(
                self.g.prompts[node.prompt]))], call_name=role, **self._llm_args(role, p))
            content = (out.content or "").strip()
            last = [x.strip().strip("*`").strip().upper() for x in content.splitlines() if x.strip()]
            v = yn(bool(last) and last[-1].startswith("YES"))
            self._store(p.get("into") or node.id, f"check {node.id} on the proposal ({render_proposal(msg)}): "
                        f"{content[-1500:]}", p.get("keep", "turn"))
            return v
        return "no"

    def _already_confirmed(self, msg, state) -> bool:
        """tau.hooks HookAgent._already_confirmed (confirm_guard's code-only pass)."""
        users = [i for i, m in enumerate(state.messages) if isinstance(m, UserMessage) and m.has_text_content()]
        if not users:
            return False
        u = users[-1]
        if not AFFIRM.search(state.messages[u].content or ""):
            return False
        prev = next((m for m in reversed(state.messages[:u]) if isinstance(m, AssistantMessage)
                     and m.has_text_content()), None)
        if prev is None:
            return False
        text = (prev.content or "").replace("#", "")
        return all(x.replace("#", "") in text for x in HookAgent._ids(msg))


def tool_param(info: DomainInfo, tool: str) -> str:
    return (info.params[tool].get("required") or ["id"])[0]


def register_graph(graph: Graph, domain: str) -> str:
    """Register a tau2 agent factory for this graph (idempotent); returns the agent name (graph_key)."""
    from tau2.registry import registry

    name = graph_key(graph) + ("" if domain == "retail" else f"_{domain}")
    if name in registry._agent_factories:
        return name
    g = graph.copy()

    def factory(tools, domain_policy, _g=g, **kw):
        # kw holds task=... ; it never reaches the agent (no node sees the task)
        return GraphAgent(tools=tools, domain_policy=domain_policy, llm=kw.get("llm"), llm_args=kw.get("llm_args"),
                          domain=domain, graph=_g)

    registry.register_agent_factory(factory, name)
    return name
