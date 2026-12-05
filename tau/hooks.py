"""Hook workflows for tau2 (user plan 2026-11-29): a workflow is B0 (tau2's llm_agent) plus an ordered list of hooks.

A hook is (trigger, step, params, scope). Triggers and the steps legal at each:

  after_first_user_message : plan, request_tracker
  before_write_call        : policy_check, arg_check, confirm_guard, vote
  after_tool_result        : reflect, request_tracker
  before_reply_to_user     : vote, request_tracker
  before_ending            : request_tracker

Steps (each prompt written once, in tau/prompts; policy_check and arg_check reuse H1 / H3 unchanged):
  policy_check (H1)   ALLOW / REVISE on a proposed write call; REVISE -> the agent proposes again (max_rev times).
  arg_check (H3)      records re-read by code, MATCH / MISMATCH; MISMATCH -> propose again (max_rev times).
  plan (H2)           a short plan after the first customer message, shown in the system prompt from then on.
  request_tracker     a JSON list of the customer's requests and whether each is done, updated when it fires and
                      shown in the system prompt; at before_ending it blocks ending while an item is open (max_rev).
  confirm_guard       before a write call, has the customer explicitly confirmed this exact action? If not, the
                      write is replaced by a message (tools disabled) asking the customer to confirm (max_rev).
  vote(n)             the action is sampled n times (sample 0 = the current proposal), majority, ties -> first.
  reflect             after a tool result that is an error, one step states what went wrong; shown in the system
                      prompt for the next proposal only.
  prefetch            (tool step, no model call) after_tool_result: once the customer is identified (a successful
                      find_user_id_* result), the program calls get_user_details and get_order_details for each of
                      the user's orders; before_write_call: get_order_details for the order the call refers to and
                      get_product_details for the products of the items it names. Results go into a
                      <prefetched_records> block of the system prompt; at before_write_call the agent then proposes
                      again (once per turn) if anything new was fetched.
  calc_first          before a write involving a refund or a price difference (CALC_WRITES), if no calculate call was
                      made since the last write call (or the start), the write is replaced by a new proposal with a
                      note asking for a calculate call whose result is shown to the customer first (max_rev).

Library for the search of 2026-12-05 (LIBRARY, LIB_PARAM_VALUES): policy_check, arg_check, confirm_guard,
calc_first (before_write_call), vote with n = 3 at before_write_call only, prefetch (after_tool_result,
before_write_call); plan, reflect and request_tracker are kept in the code for the earlier results but are not in it.
confirm_guard (fixed 2026-12-05): the confirmation turn keeps the tools enabled (the old turn had none, and Qwen then
wrote the call as text, notes T14), and the hook passes without the model check when the customer's latest message
is a plain confirmation and the agent's message right before it named every identifier of the proposed call.

Scope (optional, before_write_call steps and reflect): a subset of the 7 write tools; the hook fires only when the
proposed call (or, for reflect, the failed call) uses one of them. "Ending" = a transfer_to_human_agents call, or a
text reply with a closing phrase (CLOSING below) - the agent cannot end a tau2 conversation in any other way.

No step sees the task, its expected actions or its evaluation criteria: the agent only has the policy, the tools and
the conversation (tests/tau/test_no_leak.py covers hook workflows too).
"""
from __future__ import annotations

import hashlib
import json
import random
import re
from dataclasses import dataclass, field
from typing import Optional

from tau2.data_model.message import AssistantMessage, MultiToolMessage, ToolMessage, UserMessage
from tau2.environment.environment import Environment
from tau2.utils.llm_utils import generate

from tau.agents import (SAState, StructuredAgent, _event, action_signature, last_verdict, prompt, render_call,
                        render_conversation, write_tools)

TRIGGERS = ("after_first_user_message", "before_write_call", "after_tool_result", "before_reply_to_user",
            "before_ending")
STEP_TRIGGERS = {
    "plan": ("after_first_user_message",),
    "request_tracker": ("after_first_user_message", "after_tool_result", "before_reply_to_user", "before_ending"),
    "policy_check": ("before_write_call",),
    "arg_check": ("before_write_call",),
    "confirm_guard": ("before_write_call",),
    "vote": ("before_write_call", "before_reply_to_user"),
    "reflect": ("after_tool_result",),
    "prefetch": ("after_tool_result", "before_write_call"),
    "calc_first": ("before_write_call",),
}
LIBRARY = {"policy_check": ("before_write_call",), "arg_check": ("before_write_call",),
           "confirm_guard": ("before_write_call",), "calc_first": ("before_write_call",),
           "vote": ("before_write_call",), "prefetch": ("after_tool_result", "before_write_call")}
LIB_PARAM_VALUES = {"max_rev": (1, 2, 3), "n": (3,)}
CALC_WRITES = frozenset({"cancel_pending_order", "return_delivered_order_items", "exchange_delivered_order_items",
                         "modify_pending_order_items"})
AFFIRM = re.compile(r"^\W*(yes|yeah|yep|yup|sure|correct|confirm(ed)?|i confirm|please (do|proceed|go ahead)|"
                    r"go ahead|proceed|process it|do it|that'?s (right|correct)|ok(ay)?|sounds good|right)\b", re.I)
STEPS = tuple(STEP_TRIGGERS)
DEFAULT_PARAMS = {"policy_check": {"max_rev": 2}, "arg_check": {"max_rev": 2}, "confirm_guard": {"max_rev": 1},
                  "request_tracker": {"max_rev": 1}, "vote": {"n": 3}, "plan": {}, "reflect": {}, "prefetch": {},
                  "calc_first": {"max_rev": 1}}
PARAM_VALUES = {"max_rev": (1, 2, 3), "n": (3, 5)}
SCOPED_STEPS = {"policy_check", "arg_check", "confirm_guard", "vote", "reflect", "prefetch", "calc_first"}
MAX_HOOKS = 5
EDIT_KINDS = ("add", "remove", "params", "scope", "swap")
CLOSING = re.compile(r"(anything else|have a (great|good|wonderful|nice|lovely) (day|one)|glad (i|to|we) (could )?"
                     r"help|you'?re (very |most )?welcome|take care|goodbye|feel free to reach out)", re.I)
MAX_PASSES = 8          # bound on hook passes per agent turn (each revision restarts the pass)


# ---- representation ---------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Hook:
    trigger: str
    step: str
    params: tuple = ()                       # sorted (name, value) pairs
    scope: Optional[frozenset] = None        # None = all write tools

    def p(self, name):
        return dict(self.params).get(name)

    def key(self) -> str:
        ps = ",".join(f"{k}={v}" for k, v in self.params)
        sc = "" if self.scope is None else "[" + ",".join(sorted(self.scope)) + "]"
        return f"{self.step}({ps})@{self.trigger}{sc}"

    def to_json(self):
        return {"trigger": self.trigger, "step": self.step, "params": dict(self.params),
                "scope": None if self.scope is None else sorted(self.scope)}

    @staticmethod
    def from_json(d):
        return Hook(d["trigger"], d["step"], tuple(sorted((d.get("params") or {}).items())),
                    None if d.get("scope") is None else frozenset(d["scope"]))


def make_hook(step: str, trigger: str, scope=None, **params) -> Hook:
    p = {**DEFAULT_PARAMS[step], **params}
    return Hook(trigger, step, tuple(sorted(p.items())), None if scope is None else frozenset(scope))


Workflow = tuple  # of Hook, in order


def wf_key(wf: Workflow) -> str:
    return "B0" if not wf else " ; ".join(h.key() for h in wf)


def wf_id(wf: Workflow) -> str:
    return "B0" if not wf else "wf_" + hashlib.sha256(wf_key(wf).encode()).hexdigest()[:12]


def wf_to_json(wf: Workflow) -> list:
    return [h.to_json() for h in wf]


def wf_from_json(xs) -> Workflow:
    return tuple(Hook.from_json(x) for x in xs)


def canonical(wf: Workflow) -> Workflow:
    """Order only matters among hooks of the same trigger: sort by trigger, keep the relative order within one."""
    return tuple(sorted(wf, key=lambda h: TRIGGERS.index(h.trigger)))


def legal(wf: Workflow, all_writes: frozenset, library: dict | None = None) -> bool:
    """library: None = every step at every legal trigger (the 2026-11-29 search); LIBRARY = the 2026-12-05 search."""
    trig_of = STEP_TRIGGERS if library is None else library
    pvals = PARAM_VALUES if library is None else LIB_PARAM_VALUES
    if len(wf) > MAX_HOOKS:
        return False
    pairs = [(h.step, h.trigger) for h in wf]
    if len(set(pairs)) != len(pairs):
        return False
    for h in wf:
        if h.trigger not in trig_of.get(h.step, ()):
            return False
        if h.scope is not None and (h.step not in SCOPED_STEPS or not h.scope or not h.scope < all_writes):
            return False
        if h.step == "prefetch" and h.scope is not None and h.trigger != "before_write_call":
            return False
        for k, v in h.params:
            if v not in pvals.get(k, (v,)):
                return False
    return True


# ---- edits --------------------------------------------------------------------------------------------------------
def propose_edit(wf: Workflow, kind: str, rng: random.Random, all_writes: frozenset, tried: set,
                 tries: int = 200, library: dict | None = None):
    """One random legal edit of `kind` whose result is a structure not in `tried` -> (edit description, new wf), or
    None if there is none."""
    writes = sorted(all_writes)
    trig_of = STEP_TRIGGERS if library is None else library
    pvals = PARAM_VALUES if library is None else LIB_PARAM_VALUES
    steps = tuple(trig_of)
    for _ in range(tries):
        new, desc = None, None
        if kind == "add" and len(wf) < MAX_HOOKS:
            step = rng.choice(steps)
            trig = rng.choice(trig_of[step])
            h = make_hook(step, trig)
            new, desc = canonical(wf + (h,)), f"add {h.key()}"
        elif kind == "remove" and wf:
            i = rng.randrange(len(wf))
            new, desc = wf[:i] + wf[i + 1:], f"remove {wf[i].key()}"
        elif kind == "params":
            idx = [i for i, h in enumerate(wf) if h.params]
            if idx:
                i = rng.choice(idx)
                h = wf[i]
                name = rng.choice([k for k, _ in h.params])
                vals = [v for v in pvals[name] if v != h.p(name)]
                if not vals:
                    continue
                v = rng.choice(vals)
                h2 = Hook(h.trigger, h.step, tuple(sorted({**dict(h.params), name: v}.items())), h.scope)
                new, desc = wf[:i] + (h2,) + wf[i + 1:], f"params {h.key()} {name}->{v}"
        elif kind == "scope":
            idx = [i for i, h in enumerate(wf) if h.step in SCOPED_STEPS
                   and not (h.step == "prefetch" and h.trigger != "before_write_call")]
            if idx:
                i = rng.choice(idx)
                h = wf[i]
                cur = set(h.scope) if h.scope is not None else set(writes)
                if h.scope is not None and rng.random() < 0.5:      # widen: a random strict superset (or all)
                    extra = [w for w in writes if w not in cur]
                    add = rng.sample(extra, rng.randint(1, len(extra)))
                    sc = cur | set(add)
                    sc = None if sc == set(writes) else frozenset(sc)
                    d = "widen"
                else:                                                 # narrow: a random non-empty strict subset
                    if len(cur) < 2:
                        continue
                    sc = frozenset(rng.sample(sorted(cur), rng.randint(1, len(cur) - 1)))
                    d = "narrow"
                h2 = Hook(h.trigger, h.step, h.params, sc)
                new, desc = wf[:i] + (h2,) + wf[i + 1:], f"scope {d} {h.key()} -> {h2.key()}"
        elif kind == "swap":
            pairs = [(i, j) for i in range(len(wf)) for j in range(i + 1, len(wf)) if wf[i].trigger == wf[j].trigger]
            if pairs:
                i, j = rng.choice(pairs)
                lst = list(wf)
                lst[i], lst[j] = lst[j], lst[i]
                new, desc = tuple(lst), f"swap {wf[i].key()} <-> {wf[j].key()}"
        if new is None:
            return None
        if legal(new, all_writes, library) and wf_key(new) not in tried:
            return desc, new
    return None


# ---- the agent ----------------------------------------------------------------------------------------------------
class HookState(SAState):
    tracker: list = []
    reflection: Optional[str] = None
    seen_user_text: bool = False
    prefetched: dict = {}


class HookAgent(StructuredAgent):
    def __init__(self, tools, domain_policy, llm, llm_args=None, *, domain: str, workflow: Workflow, **kw):
        super().__init__(tools=tools, domain_policy=domain_policy, llm=llm, llm_args=llm_args, domain=domain, **kw)
        self.wf = tuple(workflow)
        self.writes = write_tools(domain)

    def get_init_state(self, message_history=None) -> HookState:
        s = super().get_init_state(message_history)
        return HookState(system_messages=s.system_messages, messages=s.messages)

    def _system(self, state: HookState, note):
        extra = ""
        if state.tracker:
            extra += "\n<request_tracker>\n" + "\n".join(
                f"- [{'done' if it.get('done') else 'open'}] {it.get('request', '')}" for it in state.tracker) + \
                "\n</request_tracker>"
        if state.reflection:
            extra += f"\n<reflection>\n{state.reflection}\n</reflection>"
        if state.prefetched:
            extra += "\n<prefetched_records>\nRecords read with the read-only tools by the system (current as of " \
                     "when they were read):\n" + "\n".join(state.prefetched.values()) + "\n</prefetched_records>"
        combined = "\n".join(x for x in (extra.strip(), note or "") if x)
        return super()._system(state, combined or None)

    def _hooks(self, trigger: str, tools_used=None):
        for i, h in enumerate(self.wf):
            if h.trigger != trigger:
                continue
            if h.scope is not None and tools_used is not None and not (set(tools_used) & h.scope):
                continue
            yield i, h

    def _log(self, i, h, changed):
        _event("hook", hook=i, key=h.key(), changed=changed)

    # -- steps ----------------------------------------------------------------------------------------------------
    def _tracker_update(self, state: HookState):
        out = self._step_call("h_tracker", prompt("request_tracker").format(
            conversation=render_conversation(state.messages),
            tracker=json.dumps({"items": state.tracker}, ensure_ascii=False)))
        txt = (out.content or "").strip()
        m = re.search(r"\{.*\}", txt, re.S)
        try:
            items = json.loads(m.group(0))["items"] if m else None
            if isinstance(items, list):
                state.tracker = [{"request": str(x.get("request", ""))[:200], "done": bool(x.get("done"))}
                                 for x in items if isinstance(x, dict)][:12]
        except (json.JSONDecodeError, KeyError, TypeError, AttributeError):
            pass                                          # unparsable -> keep the old list

    def _confirm_reason(self, msg, state) -> Optional[str]:
        out = self._step_call("h_confirm", prompt("confirm_guard").format(
            conversation=render_conversation(state.messages), action=render_call(msg)))
        ok, why = last_verdict(out.content, "CONFIRMED", "NOT_CONFIRMED")
        return why if ok is False else None

    def _ask_confirmation(self, msg, state, why) -> AssistantMessage:
        # tools stay enabled (fix 2026-12-05): without them Qwen wrote the call as text (notes T14)
        msgs = self._system(state, prompt("confirm_note").format(action=render_call(msg), reason=why)) + state.messages
        return generate(model=self.llm, tools=self.tools, messages=msgs, call_name="agent_response",
                        **self._args("agent"))

    @staticmethod
    def _ids(msg: AssistantMessage) -> list:
        """Identifier-like argument values of the call (order / item / payment ids, address lines with digits)."""
        out = []
        for tc in msg.tool_calls or []:
            for v in (tc.arguments or {}).values():
                for x in (v if isinstance(v, list) else [v]):
                    if isinstance(x, str) and len(x) >= 3 and (re.search(r"\d", x) or "_" in x):
                        out.append(x)
        return out

    def _already_confirmed(self, msg, state) -> bool:
        """The customer's latest message is a plain confirmation and the agent's message right before it named every
        identifier of the proposed call (code only, no model call)."""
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
        ids = self._ids(msg)
        return all(x.replace("#", "") in text for x in ids)

    def _prefetch(self, state, reads) -> bool:
        """reads: list of (tool, args); returns True if a new record was added to the context."""
        added = False
        for tool, a in reads:
            k = f"{tool}({json.dumps(a, sort_keys=True, ensure_ascii=False)})"
            if k in state.prefetched or tool not in self.by_name:
                continue
            try:
                txt = Environment.to_json_str(self.by_name[tool](**a))
            except Exception as e:  # noqa: BLE001 - a failed read is recorded as such
                txt = f"Error: {e}"
            state.prefetched = {**state.prefetched, k: f"{k} -> {txt}"}
            added = True
        return added

    def _prefetch_user(self, state, user_id: str) -> bool:
        added = self._prefetch(state, [("get_user_details", {"user_id": user_id})])
        try:
            orders = list(getattr(self.by_name["get_user_details"](user_id=user_id), "orders", []) or [])
        except Exception:  # noqa: BLE001
            orders = []
        return self._prefetch(state, [("get_order_details", {"order_id": o}) for o in orders[:12]]) or added

    def _prefetch_write(self, state, msg) -> bool:
        reads, products = [], []
        for tc in msg.tool_calls or []:
            a = tc.arguments or {}
            oid = a.get("order_id")
            if not isinstance(oid, str):
                continue
            reads.append(("get_order_details", {"order_id": oid}))
            wanted = {x for k in ("item_ids", "new_item_ids") for x in (a.get(k) or []) if isinstance(x, str)}
            try:
                items = getattr(self.by_name["get_order_details"](order_id=oid), "items", []) or []
            except Exception:  # noqa: BLE001
                items = []
            for it in items:
                if getattr(it, "item_id", None) in wanted or not wanted:
                    pid = getattr(it, "product_id", None)
                    if pid and pid not in products:
                        products.append(pid)
            for iid in sorted(wanted):
                try:
                    pid = getattr(self.by_name["get_item_details"](item_id=iid), "product_id", None)
                except Exception:  # noqa: BLE001
                    pid = None
                if pid and pid not in products:
                    products.append(pid)
        reads += [("get_product_details", {"product_id": p}) for p in products]
        return self._prefetch(state, reads)

    def _needs_calc(self, msg, state, scope) -> bool:
        names = {tc.name for tc in msg.tool_calls or []}
        relevant = names & CALC_WRITES
        if scope is not None:
            relevant &= scope
        if not relevant:
            return False
        for m in reversed(state.messages):
            if isinstance(m, AssistantMessage) and m.is_tool_call():
                ns = {tc.name for tc in m.tool_calls}
                if "calculate" in ns:
                    return False
                if ns & self.writes:
                    return True
        return True

    def _vote(self, state, note, first: AssistantMessage, n: int) -> AssistantMessage:
        msgs = self._system(state, note) + state.messages
        outs = [first] + [generate(model=self.llm, tools=self.tools, messages=msgs, call_name="agent_response",
                                   **self._args("agent_vote", k)) for k in range(1, n)]
        sig = [action_signature(m) for m in outs]
        best = max(sig.count(s) for s in sig)
        return outs[next(i for i, s in enumerate(sig) if sig.count(s) == best)]

    # -- the turn ---------------------------------------------------------------------------------------------------
    @staticmethod
    def _kind(msg: AssistantMessage, writes) -> str:
        if msg.is_tool_call():
            names = [tc.name for tc in msg.tool_calls]
            if "transfer_to_human_agents" in names:
                return "ending"
            return "write" if any(n in writes for n in names) else "read"
        return "ending_text" if CLOSING.search(msg.content or "") else "text"

    def _generate_next_message(self, message, state: HookState) -> AssistantMessage:
        if isinstance(message, MultiToolMessage):
            new = list(message.tool_messages)
        else:
            new = [message]
        state.messages.extend(new)
        state.reflection = None
        first_user = (not state.seen_user_text and isinstance(message, UserMessage) and message.has_text_content())
        if first_user:
            state.seen_user_text = True
            for i, h in self._hooks("after_first_user_message"):
                if h.step == "plan":
                    state.plan = (self._step_call("h2_plan", prompt("h2_plan").format(
                        policy=self.domain_policy, conversation=render_conversation(state.messages))).content
                        or "").strip()
                elif h.step == "request_tracker":
                    self._tracker_update(state)
                self._log(i, h, None)
        tool_msgs = [m for m in new if isinstance(m, ToolMessage)]
        if tool_msgs:
            calls = {}
            for m in reversed(state.messages[:-len(tool_msgs)]):
                if isinstance(m, AssistantMessage) and m.is_tool_call():
                    calls = {tc.id: tc.name for tc in m.tool_calls}
                    break
            failed = [calls.get(m.id, "") for m in tool_msgs if m.error or (m.content or "").startswith("Error")]
            found = [(m.content or "").strip().strip('"') for m in tool_msgs
                     if calls.get(m.id, "").startswith("find_user_id") and not m.error
                     and not (m.content or "").startswith("Error")]
            for i, h in self._hooks("after_tool_result"):
                if h.step == "prefetch":
                    if found:
                        added = False
                        for uid in found:
                            added = self._prefetch_user(state, uid) or added
                        self._log(i, h, added)
                    continue
                if h.step == "reflect":
                    if not failed or (h.scope is not None and not (set(failed) & h.scope)):
                        continue
                    state.reflection = (self._step_call("h_reflect", prompt("reflect").format(
                        conversation=render_conversation(state.messages))).content or "").strip()[:800]
                    self._log(i, h, None)
                elif h.step == "request_tracker":
                    self._tracker_update(state)
                    self._log(i, h, None)

        note = None
        msg = self._propose(state, note)
        revs: dict = {}
        voted: set = set()
        fetched: set = set()
        for _pass in range(MAX_PASSES):
            kind = self._kind(msg, self.writes)
            if kind == "write":
                trig_list = [("before_write_call", [tc.name for tc in msg.tool_calls])]
            elif kind in ("text", "ending_text"):
                trig_list = [("before_reply_to_user", None)] + ([("before_ending", None)] if kind == "ending_text"
                                                                 else [])
            elif kind == "ending":
                trig_list = [("before_ending", None)]
            else:
                trig_list = []
            restarted = False
            for trig, used in trig_list:
                for i, h in self._hooks(trig, used):
                    if h.step == "vote":
                        if i in voted:
                            continue
                        voted.add(i)
                        new_msg = self._vote(state, note, msg, h.p("n"))
                        changed = action_signature(new_msg) != action_signature(msg)
                        self._log(i, h, changed)
                        msg = new_msg
                        if changed:
                            restarted = True
                            break
                        continue
                    if h.step == "prefetch":
                        if i in fetched:
                            continue
                        fetched.add(i)
                        if not self._prefetch_write(state, msg):
                            self._log(i, h, False)
                            continue
                        new_msg = self._propose(state, note)
                        changed = action_signature(new_msg) != action_signature(msg)
                        self._log(i, h, changed)
                        msg = new_msg
                        if changed:
                            restarted = True
                            break
                        continue
                    if h.step == "request_tracker":
                        self._tracker_update(state)
                        if trig != "before_ending":
                            self._log(i, h, None)
                            continue
                        open_items = [it["request"] for it in state.tracker if not it.get("done")]
                        if open_items and revs.get(i, 0) < h.p("max_rev"):
                            revs[i] = revs.get(i, 0) + 1
                            self._log(i, h, True)
                            note = prompt("tracker_block_note").format(
                                open_items="\n".join(f"- {x}" for x in open_items))
                            msg = self._propose(state, note)
                            restarted = True
                            break
                        self._log(i, h, False)
                        continue
                    if revs.get(i, 0) >= (h.p("max_rev") or 0):
                        continue
                    if h.step == "policy_check":
                        why = self._policy_reason(msg, state)
                    elif h.step == "arg_check":
                        why = self._arg_reason(msg, state)
                    elif h.step == "confirm_guard":
                        if self._already_confirmed(msg, state):
                            _event("confirm_precheck", passed=True)
                            why = None
                        else:
                            why = self._confirm_reason(msg, state)
                    elif h.step == "calc_first":
                        why = "no calculate call yet" if self._needs_calc(msg, state, h.scope) else None
                    else:
                        continue
                    if why is None:
                        self._log(i, h, False)
                        continue
                    revs[i] = revs.get(i, 0) + 1
                    self._log(i, h, True)
                    if h.step == "confirm_guard":
                        msg = self._ask_confirmation(msg, state, why)
                    elif h.step == "calc_first":
                        note = prompt("calc_first_note").format(action=render_call(msg))
                        msg = self._propose(state, note)
                    else:
                        note = prompt("revise_note").format(action=render_call(msg), reason=why)
                        msg = self._propose(state, note)
                    restarted = True
                    break
                if restarted:
                    break
            if not restarted:
                break
        return msg


def register_workflow(wf: Workflow, domain: str = "retail") -> str:
    """Register a factory for this workflow with tau2's registry (idempotent); returns the agent name."""
    from tau2.registry import registry

    wf = tuple(wf)
    if not wf:
        return "llm_agent"
    name = wf_id(wf)
    if name in registry._agent_factories:
        return name

    def factory(tools, domain_policy, _wf=wf, **kw):
        # kw holds task=... ; it never reaches the agent.
        return HookAgent(tools=tools, domain_policy=domain_policy, llm=kw.get("llm"), llm_args=kw.get("llm_args"),
                         domain=domain, workflow=_wf)

    registry.register_agent_factory(factory, name)
    return name
