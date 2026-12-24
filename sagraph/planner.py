"""The planner agent (design doc 2.4; R2c): one model call that derives 3 candidates for the current situation.

Input: what the graph is for, the current graph (text and JSON), the node / tool catalog, the symptoms sorted by
weight with examples, matching playbook entries (winners and losers). Output: JSON with up to 3 candidates (and
optionally new symptom categories with a detection rule or prompt). Each candidate: target_symptom, aspect (A / B /
C), why, changes (patch operations, sagraph.graph), prompts (full text of every new prompt), and
aspect_replacement_reason when it repeats an aspect.

Checks: every candidate must apply and pass validate_patch (legal graph, frozen parts untouched); the set must take
A, B and C once each (one aspect may be replaced if the planner explains why, never three of the same); at least 2
of the 3 must target one of the two highest-weight symptoms. If anything fails, the planner is asked once to fix it
(with the list of problems); after that, illegal candidates are dropped and logged, and remaining set-rule
violations are logged.
"""
from __future__ import annotations

import json
import re
from typing import Callable

from sagraph.graph import Graph, GraphError, apply_patch, n_changes, validate_patch

PLANNER_SYSTEM = (
    "You are the planner of a search over agent workflows. A workflow is a graph of tool nodes, skill nodes and check "
    "nodes. You look at where the current graph fails and propose changes that add branches around the parts that "
    "are already accepted. Reply with one JSON object only.")

RULES = """Rules for your candidates:
- Propose exactly 3 candidates, decided by you for this situation.
- Each has a main aspect: A = which tools or which tool chain (which tools are called, by the program or by a skill,
  and in what order); B = tool-call budget and allocation (calls per step, trial time limits, when to stop or switch);
  C = other details (skill prompts, added checks, order of steps, sampling). The three candidates take A, B and C, one
  each. You may replace one aspect with another if you explain why in "aspect_replacement_reason", but never give all
  three the same aspect.
- A candidate need not be a single edit: it may change several things at once or add a whole different tool chain.
  Its main aspect is the one it changes most.
- At least 2 of the 3 candidates must target one of the two highest-weight symptoms: {top2}.
- Only add around the accepted parts: insert new nodes on existing edges, add conditional branches, add loops, set
  parameters of NEW nodes. Frozen nodes may not be deleted or changed (not their parameters, not their prompts); to
  bypass a frozen node, insert a check node before it whose branch takes another path for a symptom.
- Every new skill or model_check node needs a prompt; give its full text under "prompts" with a new name.
- Matching playbook entries (including failed ones) are shown; avoid what has already failed unless you change it
  in a way that addresses why it failed.
- An error message says what was not met, not which direction to move.
- The output of every tool node you add must appear in the prompt of the skill node that follows it (see the
  placeholders); a candidate where it does not is illegal.
- File paths you name in a prompt must be files of this task (see the file list); do not invent paths.
- A check node that gives the same verdict on every use in the trial voids its candidate for the round (it filtered
  nothing); make checks that can actually go both ways.{explore_rule}

Patch operations ("changes", applied in order):
  {{"op": "add_node", "node": {{"id": "<new id>", "type": "tool|skill|check", "impl": "<implementation>",
      "params": {{...}}, "prompt": "<prompt name or null>", "note": "<one line>"}}}}
  {{"op": "insert", "edge": {{"src": "<node id>", "when": "yes|no|null"}}, "path": ["<new id>", ...], "on": "yes|no"}}
      replaces the edge leaving src (for that outcome; null for tool/skill nodes) by src -> path... -> old target;
      a check node in the path continues on outcome "on" (default "yes"); give its other outcome with add_edge.
      (insert creates these path edges itself; if you also add_edge from a path node with the same outcome, your
      add_edge replaces the one insert created.)
  {{"op": "add_edge", "src": "<new id>", "dst": "<node id or END>", "kind": "seq|branch|loop",
      "when": "yes|no (check nodes)", "max_iter": 1-5 (loop edges only)}}
  {{"op": "set_params", "node": "<new id>", "params": {{...}}}}
Graph rules: a tool or skill node has exactly one outgoing edge ("seq", or "loop" with max_iter); a check node has exactly one "yes" and one
"no" edge (kind "branch", or "loop" for an edge that goes back upstream, with max_iter); no cycles except loop
edges; every node reachable from the entry and able to reach END.
The outer loop is implicit: a pass runs from the entry to END and the next pass starts again at the entry (for a new
step). So to "start over" go to END, not back to the entry. Any edge that goes back to an earlier node inside a pass
must be kind "loop" with max_iter (1-5); after max_iter the check's other outcome is taken.

Two legal examples on the base graph improve -> evaluate -> replace_if_better (ids and prompt names are free):
(1) trial-run the draft first; if it does not finish in time, a repair skill rewrites it, then it goes to evaluate:
  "changes": [
    {{"op": "add_node", "node": {{"id": "trial", "type": "tool", "impl": "try_run", "params": {{"time_limit": 60}}}}}},
    {{"op": "add_node", "node": {{"id": "trial_ok", "type": "check", "impl": "try_run_finished", "params": {{}}}}}},
    {{"op": "add_node", "node": {{"id": "repair", "type": "skill", "impl": "skill", "prompt": "repair_prompt",
      "params": {{"allowed_tools": ["read_task_file", "try_run"], "max_tool_calls": 5, "output": "candidate"}}}}}},
    {{"op": "insert", "edge": {{"src": "improve", "when": null}}, "path": ["trial", "trial_ok"], "on": "yes"}},
    {{"op": "add_edge", "src": "trial_ok", "dst": "repair", "kind": "branch", "when": "no"}},
    {{"op": "add_edge", "src": "repair", "dst": "evaluate", "kind": "seq"}}]
  (trial_ok "yes" -> evaluate is created by the insert.)
(2) after an infeasible evaluation, go back to improve at most twice within the same pass:
  "changes": [
    {{"op": "add_node", "node": {{"id": "feas", "type": "check", "impl": "last_feasible", "params": {{}}}}}},
    {{"op": "insert", "edge": {{"src": "evaluate", "when": null}}, "path": ["feas"], "on": "yes"}},
    {{"op": "add_edge", "src": "feas", "dst": "improve", "kind": "loop", "when": "no", "max_iter": 2}}]
  (a loop edge points to an earlier node; from a check node, after max_iter the check's other outcome is taken.)
A tool or skill node may also have a single loop edge instead of its seq edge, e.g. after a repair skill go back to
improve: {{"op": "add_edge", "src": "repair", "dst": "improve", "kind": "loop", "max_iter": 2}}; after max_iter
the pass ends there (the next pass, i.e. the next step, starts at the entry).
Only check nodes branch; a tool or skill node has exactly one edge ("seq", or "loop" with max_iter). Frozen nodes cannot be modified
(no set_params on them); add new nodes instead.

Reply format (JSON only):
{{"new_categories": [{{"name": "...", "description": "...", "detect": {{"rule": "<python regex over the step
   record text>"}} or {{"prompt": "<classification prompt ending with: answer YES or NO>"}}}}],
 "candidates": [{{"target_symptom": "<category>", "aspect": "A|B|C", "aspect_replacement_reason": "",
   "why": "...", "changes": [...], "prompts": {{"<name>": "<full text>"}},
   "explore": false, "start_from": "best"}}, ...]}}
"new_categories" may be empty; "explore" and "start_from" are optional (defaults false and "best")."""

EXPLORE_RULE = """
- REQUIRED THIS ROUND ({why}): at least one of the 3 candidates must deliberately move FAR from the current best -
  a different region or a different kind of solution, not a refinement of it. Mark it "explore": true and say in
  "why" how it moves far. You decide how (e.g. a skill that rewrites the solution from a different idea, a prompt
  that forbids staying near the current best). It may also start from a state other than the current best via
  "start_from" ({start_options})."""


def tried_text(tried_types: dict | None) -> str:
    if not tried_types:
        return ""
    rows = [f"  {sym}: " + ", ".join(sorted(f"{t}/{i}" for t, i in ts)) for sym, ts in sorted(tried_types.items()) if ts]
    return ("\n  Node types (type/impl) already tried by earlier candidates on this task, per target symptom - the "
            "exploration candidate must add a node of a type/impl NOT in the list for its symptom:\n"
            + "\n".join(rows)) if rows else ""


SLOT_HEAD_END = "- Only add around the accepted parts"


def build_prompt(purpose: str, graph: Graph, catalog_text: str, symptoms_text: str, playbook_text: str,
                 top2: list[str], explore: str = "", start_options: str = "", tried_types: dict | None = None,
                 slots: list | None = None, memory: str | None = None) -> list[dict]:
    rules = RULES.format(top2=", ".join(top2) or "(none)",
                         explore_rule=(EXPLORE_RULE.format(why=explore, start_options=start_options)
                                       + (tried_text(tried_types) if tried_types is not None else ""))
                         if explore else "")
    if slots is not None:            # M1 (2026-12-24): aspects and target symptoms are assigned by the code
        from sagraph.design import slot_rules
        head, tail = rules.split(SLOT_HEAD_END, 1)
        rules = ("Rules for your candidates:\n" + slot_rules(slots, tried_types or {}) + "\n" + SLOT_HEAD_END + tail)
        rules = rules.replace('"candidates": [{"target_symptom"', '"candidates": [{"slot": 1, "target_symptom"')
    parts = [f"# What the graph is for\n{purpose}",
             f"# Current graph (readable)\n{graph.text()}",
             f"# Current graph (JSON)\n{json.dumps(graph.to_json(), ensure_ascii=False)}",
             f"# Node implementations, parameters, tools and prompt placeholders\n{catalog_text}",
             f"# Symptoms of the latest window, sorted by weight (weight = share * 2^unresolved_rounds)\n{symptoms_text}",
             f"# Matching playbook entries\n{playbook_text or '(none)'}"]
    if memory is not None:           # M4
        parts.append("# Candidates tried so far on this task (accepted, rejected, voided; score against the "
                     f"no-change control of their round)\n{memory}")
    user = "\n\n".join(parts + [rules])
    return [{"role": "system", "content": PLANNER_SYSTEM}, {"role": "user", "content": user}]


def parse_json(text: str):
    t = (text or "").strip()
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", t, re.S)
    if m:
        t = m.group(1)
    else:
        i, j = t.find("{"), t.rfind("}")
        t = t[i:j + 1] if i >= 0 and j > i else t
    return json.loads(t)


def added_types(c: dict) -> set:
    """(type, impl) of every node a candidate adds."""
    return {(ch["node"].get("type"), ch["node"].get("impl")) for ch in (c.get("changes") or [])
            if isinstance(ch, dict) and ch.get("op") == "add_node" and isinstance(ch.get("node"), dict)}


def check_candidates(graph: Graph, cands: list, catalog: dict, categories: list, top2: list,
                     explore: str = "", tried_types: dict | None = None) -> tuple[list, list]:
    """Returns (per-candidate problems, set-level problems). Dataset hooks in the catalog: "prompt_paths"(prompts) ->
    problems (file paths named in new prompts must exist; user fix 3), "start_from"(value) -> problem or None."""
    per = []
    for i, c in enumerate(cands):
        errs = []
        if not isinstance(c, dict):
            per.append([f"candidate is not a JSON object: {str(c)[:100]}"])
            continue
        for k in ("target_symptom", "aspect", "why", "changes"):
            if k not in c:
                errs.append(f"missing field {k!r}")
        if c.get("aspect") not in ("A", "B", "C"):
            errs.append("aspect must be A, B or C")
        if c.get("target_symptom") not in categories:
            errs.append(f"target_symptom {c.get('target_symptom')!r} is not a known category ({categories})")
        if not errs:
            try:
                h = apply_patch(graph, c["changes"], c.get("prompts") or {})
                errs += validate_patch(graph, h, catalog)
            except GraphError as e:
                errs.append(str(e))
            except (TypeError, AttributeError) as e:
                errs.append(f"malformed changes: {e}")
        if not errs and catalog.get("prompt_paths"):
            errs += catalog["prompt_paths"](c.get("prompts") or {})
        if c.get("start_from") not in (None, "", "best"):
            chk = catalog.get("start_from")
            bad = chk(c["start_from"]) if chk else "start_from is not supported here"
            if bad:
                errs.append(f"start_from {c['start_from']!r}: {bad}")
        if c.get("explore") not in (None, True, False):
            errs.append("explore must be true or false")
        per.append(errs)
    set_errs = []
    if len(cands) != 3:
        set_errs.append(f"expected 3 candidates, got {len(cands)}")
    cands = [c for c in cands if isinstance(c, dict)]
    aspects = [c.get("aspect") for c in cands]
    if len(cands) >= 3 and len(set(aspects)) == 1:
        set_errs.append("all candidates have the same aspect")
    elif sorted(aspects) != ["A", "B", "C"] and not any(c.get("aspect_replacement_reason") for c in cands):
        set_errs.append(f"aspects are {aspects}; take A, B and C once each or explain the replacement in "
                        "aspect_replacement_reason")
    if top2 and sum(c.get("target_symptom") in top2 for c in cands) < min(2, len(cands)):
        set_errs.append(f"at least 2 candidates must target one of {top2}")
    if explore and not any(c.get("explore") is True for c in cands):
        set_errs.append(f"required this round ({explore}): at least one candidate must move far from the current "
                        "best and be marked \"explore\": true")
    elif explore and tried_types is not None:
        # user 2026-12-22: the exploration candidate must add a node type (type/impl) not yet tried for its symptom
        if not any(c.get("explore") is True and added_types(c) - set(tried_types.get(c.get("target_symptom"), ()))
                   for c in cands):
            set_errs.append("the candidate marked \"explore\": true must add at least one node of a type/impl not yet "
                            "tried for its target symptom on this task (see the list of node types already tried)")
    return per, set_errs


def derive(chat: Callable, purpose: str, graph: Graph, catalog: dict, catalog_text: str, symptoms_text: str,
           playbook_text: str, categories: list, top2: list, log: Callable = lambda rec: None,
           explore: str = "", start_options: str = "", max_asks: int = 2, tried_types: dict | None = None,
           slots: list | None = None, rejected: list | None = None, memory: str | None = None,
           repeat_threshold: float = 0.9) -> dict:
    """chat(messages) -> {"content", "usage"}. max_asks: the planner is asked up to this many times while its reply has
    problems (user 2026-12-22: up to 3 for Frontier-Eng). Returns {"candidates": [valid ones with their n_changes],
    "dropped": [...], "set_violations": [...], "new_categories": [...], "raw": [replies], "usage": [...]}."""
    msgs = build_prompt(purpose, graph, catalog_text, symptoms_text, playbook_text, top2, explore, start_options,
                        tried_types, slots=slots, memory=memory)
    raws, usages, attempts = [], [], []
    for attempt in range(max_asks):
        r = chat(msgs)
        raws.append(r["content"])
        usages.append(r.get("usage", {}))
        try:
            out = parse_json(r["content"])
            cands = list(out.get("candidates") or [])
            new_cats = [c for c in (out.get("new_categories") or []) if isinstance(c, dict)]
        except (json.JSONDecodeError, AttributeError, TypeError) as e:
            attempts.append({"parsed": False, "cands": [], "new_cats": [], "per": [],
                             "set_errs": [f"reply is not valid JSON: {e}"]})
        else:
            cats = categories + [c.get("name") for c in new_cats if c.get("name")]
            if slots is not None:
                from sagraph.design import check_slot_candidates
                per, set_errs = check_slot_candidates(graph, cands, catalog, cats, slots, tried_types or {},
                                                      rejected or [], repeat_threshold)
            else:
                per, set_errs = check_candidates(graph, cands, catalog, cats, top2, explore, tried_types)
            attempts.append({"parsed": True, "cands": cands, "new_cats": new_cats, "per": per, "set_errs": set_errs})
        a = attempts[-1]
        problems = [f"candidate {i + 1}: {e}" for i, es in enumerate(a["per"]) for e in es] + a["set_errs"]
        log({"attempt": attempt, "problems": problems})
        if not problems or attempt == max_asks - 1:
            break
        msgs = msgs + [{"role": "assistant", "content": r["content"]},
                       {"role": "user", "content": "Your reply has these problems:\n- " + "\n- ".join(problems)
                        + f"\nReturn the corrected complete JSON object (all {len(slots) if slots else 3} "
                          "candidates)."}]
    # the latest reply that parsed is used (with 2 asks: the fix reply replaces the first one only if it parsed)
    parsed = [a for a in attempts if a["parsed"]]
    use = parsed[-1] if parsed else attempts[0]
    valid, dropped = [], []
    for idx, (c, errs) in enumerate(zip(use["cands"], use["per"])):
        if slots is not None and isinstance(c, dict) and idx < len(slots):
            c = {**c, "slot": slots[idx]["slot"], "slot_spec": slots[idx]}
        if errs:
            dropped.append({"candidate": c, "problems": errs})
        else:
            valid.append({**c, "n_changes": n_changes(c["changes"])})
    return {"candidates": valid, "dropped": dropped, "set_violations": use["set_errs"],
            "new_categories": use["new_cats"], "raw": raws, "usage": usages, "fix_requested": len(raws) > 1,
            "used_attempt": attempts.index(use)}


GROUP_PROMPT = """Below are playbook entries: each is a branch that was tried against a symptom, with its evidence.
Group the entries that are the same idea written differently (same symptom and the same kind of change, even if the
prompt wording or node names differ). Entries that are different ideas stay in their own group.
Reply with JSON only: {{"groups": [{{"members": ["pb000", ...], "reason": "..."}}, ...]}}

{entries}"""


def group_entries(chat: Callable, entries: list[dict]) -> tuple[list, str]:
    if not entries:
        return [], ""
    txt = "\n\n".join(f"{e['id']}: symptom {e['symptom']['category']}; aspect {e['branch'].get('aspect')}; "
                      f"changes {json.dumps(e['branch']['changes'], ensure_ascii=False)}; prompts "
                      f"{json.dumps(e['branch'].get('prompts') or {}, ensure_ascii=False)[:3000]}; evidence "
                      f"{json.dumps(e['evidence'])}" for e in entries)
    r = chat([{"role": "user", "content": GROUP_PROMPT.format(entries=txt)}])
    try:
        return list(parse_json(r["content"]).get("groups") or []), r["content"]
    except (json.JSONDecodeError, AttributeError):
        return [], r["content"]
