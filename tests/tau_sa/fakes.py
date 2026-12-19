"""Fakes for the tau/sa tests: an external model (planner, classifier, grouping) answered from the prompt text, the
leak detector of tests/tau/test_no_leak.py, three legal candidates on the base graph."""
import json

from litellm import ModelResponse

WRITES = ["cancel_pending_order", "exchange_delivered_order_items", "modify_pending_order_address",
          "modify_pending_order_items", "modify_pending_order_payment", "modify_user_address",
          "return_delivered_order_items"]
POL_PROMPT = ("Policy:\n{policy}\n\nConversation:\n{conversation}\n\nProposed action: {proposal}\n\nIs the proposed "
              "action allowed by the policy and explicitly confirmed by the customer? Answer YES or NO on the last line.")
ACT2_PROMPT = ("<instructions>\nYou are a customer service agent. Before any write, re-check the request.\n"
               "</instructions>\n<policy>\n{policy}\n</policy>{context}")

CAND_A = {"target_symptom": "missed_request", "aspect": "A", "why": "records in context",
          "changes": [
              {"op": "add_node", "node": {"id": "ident", "type": "check", "impl": "user_identified", "params": {}}},
              {"op": "add_node", "node": {"id": "recs", "type": "tool", "impl": "user_records",
                                          "params": {"into": "records"}}},
              {"op": "insert", "edge": {"src": "observe", "when": None}, "path": ["ident", "recs"], "on": "yes"},
              {"op": "add_edge", "src": "ident", "dst": "act", "kind": "branch", "when": "no"}],
          "prompts": {}}
CAND_B = {"target_symptom": "missed_request", "aspect": "B", "why": "vote on writes",
          "changes": [
              {"op": "add_node", "node": {"id": "is_w", "type": "check", "impl": "proposal_calls",
                                          "params": {"tools": WRITES}}},
              {"op": "add_node", "node": {"id": "act_vote", "type": "skill", "impl": "act", "prompt": "act2",
                                          "params": {"n_votes": 3}}},
              {"op": "insert", "edge": {"src": "act", "when": None}, "path": ["is_w", "act_vote"], "on": "yes"},
              {"op": "add_edge", "src": "is_w", "dst": "END", "kind": "branch", "when": "no"}],
          "prompts": {"act2": ACT2_PROMPT}}
CAND_C = {"target_symptom": "acted_without_confirmation", "aspect": "C", "why": "policy check before writes",
          "changes": [
              {"op": "add_node", "node": {"id": "is_write", "type": "check", "impl": "proposal_calls",
                                          "params": {"tools": WRITES}}},
              {"op": "add_node", "node": {"id": "pol", "type": "check", "impl": "model_check", "prompt": "pol_prompt",
                                          "params": {"into": "policy_check"}}},
              {"op": "insert", "edge": {"src": "act", "when": None}, "path": ["is_write", "pol"], "on": "yes"},
              {"op": "add_edge", "src": "is_write", "dst": "END", "kind": "branch", "when": "no"},
              {"op": "add_edge", "src": "pol", "dst": "act", "kind": "loop", "when": "no", "max_iter": 2}],
          "prompts": {"pol_prompt": POL_PROMPT}}


class FakeExternal:
    """Stands in for LiteLLM's completion behind LocalCompletion._external (no network)."""

    def __init__(self, served="gemini-2.5-flash"):
        self.calls = []
        self.served = served

    def __call__(self, model, messages, tools=None, tool_choice=None, **kw):
        self.calls.append({"model": model, "messages": messages, "kw": kw})
        text = messages[-1]["content"] if messages else ""
        first = messages[0]["content"] if messages else ""
        if "Rules for your candidates" in first or "Rules for your candidates" in text:
            content = json.dumps({"new_categories": [], "candidates": [CAND_A, CAND_B, CAND_C]})
        elif "Group the entries" in text:
            content = json.dumps({"groups": []})
        elif '"categories"' in text:
            content = json.dumps({"categories": ["missed_request"], "reason": "fake"})
        else:
            content = "NO"
        return ModelResponse(**{"id": "x", "object": "chat.completion", "created": 0, "model": self.served,
                                "choices": [{"index": 0, "message": {"role": "assistant", "content": content},
                                             "finish_reason": "stop"}],
                                "usage": {"prompt_tokens": 11, "completion_tokens": 5, "total_tokens": 16}})


def secrets(task) -> list:
    """What no agent / planner / classifier input may contain (as tests/tau/test_no_leak.py)."""
    ec, out = task.evaluation_criteria, []
    for a in ec.actions or []:
        out.append(a.action_id)
        out.append(json.dumps(a.arguments))
        out.append(f"{a.name}({json.dumps(a.arguments)})")
        for v in (a.arguments or {}).values():
            for x in (v if isinstance(v, list) else [v]):
                if isinstance(x, str) and len(x) >= 6:
                    out.append(x)
    out += list(ec.nl_assertions or []) + list(ec.communicate_info or [])
    ins = task.user_scenario.instructions
    out += [s for s in (ins.reason_for_call, ins.known_info, ins.unknown_info, ins.task_instructions) if s]
    return out


def leaks(blob, task, public: str) -> list:
    text = json.dumps(blob, ensure_ascii=False, default=str)
    return [s for s in secrets(task) if s and s not in public and s in text]
