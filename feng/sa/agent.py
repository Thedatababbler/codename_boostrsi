"""Frontier-Eng node implementations, arm state, step records and symptoms (design doc section 5, section 8).

State of a line (main line or a trial arm): best program and score, history of attempts, notes, the current draft
candidate, the last formal evaluation and trial run, named slots written by nodes, counters, usage.
A step = one candidate program produced and formally evaluated (by the evaluate tool node, or by the agent's
evaluate tool inside a skill). A pass that reaches the evaluate node without a candidate records a no_candidate step
(it uses the step: a branch that never produces code would otherwise never end).
Best tracking is global: every formal evaluation that beats the best replaces it (a good answer is never thrown
away); the base check node replace_if_better reports whether the last evaluation did.

Symptom categories per step (design doc 5.4): timeout; constraint_violation (sub-typed by the evaluator's message);
crash; feasible_worse; stagnation (this step and the 9 before it on this line without improvement); duplicate (the
candidate is nearly identical, similarity >= 0.98, to an earlier candidate of this line or its best); and, added by
me, no_candidate (no program produced; not in the doc's list). A step can show several.
"""
from __future__ import annotations

import copy
import difflib
import hashlib
import json
import random
import re
import threading
import time
from dataclasses import dataclass, field

from sagraph.engine import run_pass
from sagraph.graph import MAX_TOOL_CALLS_HARD, PLACEHOLDER, Graph

CATEGORIES = ["timeout", "constraint_violation", "crash", "feasible_worse", "stagnation", "duplicate",
              "no_candidate", "flat"]
CATEGORY_DESC = {
    "timeout": "the formal evaluation timed out",
    "constraint_violation": "the evaluator ran and marked the candidate invalid (sub-type: its message)",
    "crash": "the evaluation command failed (non-zero exit / no metrics)",
    "feasible_worse": "feasible but not better than the best so far",
    "stagnation": "this step and the 9 before it on the line brought no improvement",
    "duplicate": "the candidate is nearly identical (similarity >= 0.98) to an earlier candidate of the line",
    "no_candidate": "the step produced no candidate program (no code block / model failure)",
    "flat": "window-level: the feasible candidates of the window (at least 2) have scores within 1% of each other",
}
FLAT_REL = 0.01
VOID_USES = 30       # user 2026-12-22: a new check node voids its candidate only if it gave the same verdict on every
                     # use across the whole trial, with at least 30 uses (was: the same verdict in its first 10 uses)


def is_flat(scores) -> bool:
    """User fix 5 (2026-12-08): feasible scores (at least 2) within 1% of each other (relative to the largest |score|)."""
    xs = [x for x in scores if x is not None]
    if len(xs) < 2:
        return False
    return max(xs) - min(xs) <= FLAT_REL * max(abs(max(xs)), abs(min(xs)), 1e-12)
STAGNATION_K = 10
IDLE_PASSES = 10     # safety stop: passes in a row that end without a formal evaluation (not a budget)
DUP_SIM = 0.98
AGENT_TOOLS = ("list_task_files", "read_task_file", "try_run", "evaluate", "history", "notes_read", "notes_write")
SKILL_SYSTEM = ("You are an expert engineer working on an engineering optimization benchmark task. You can call the "
                "tools you are given. Follow the instructions of the user message.")


def code_hash(code: str) -> str:
    return hashlib.sha1((code or "").encode()).hexdigest()[:12]


def norm_code(code: str) -> str:
    return "\n".join(ln.rstrip() for ln in (code or "").strip().splitlines() if ln.strip())


def similarity(a: str, b: str) -> float:
    a, b = norm_code(a), norm_code(b)
    if a == b:
        return 1.0
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    if sm.real_quick_ratio() < DUP_SIM or sm.quick_ratio() < DUP_SIM:
        return sm.quick_ratio()
    return sm.ratio()


def diff_text(a: str, b: str, limit: int = 3000) -> str:
    d = "\n".join(difflib.unified_diff((a or "").splitlines(), (b or "").splitlines(), "best", "candidate",
                                       lineterm="", n=1))
    return d if len(d) <= limit else d[:limit] + "\n...[diff truncated]"


def extract_code(text: str):
    blocks = re.findall(r"```[^\n`]*\n(.*?)```", text or "", flags=re.S)
    return blocks[-1] if blocks else None


def subtype(r: dict) -> str:
    a = r.get("artifacts") or {}
    msg = a.get("error_message") or a.get("failure_summary") or a.get("user_artifact::error_message") or ""
    msg = re.sub(r"/[\w./-]+", "<path>", str(msg))
    msg = re.sub(r"[-+]?\d+(\.\d+)?(e[-+]?\d+)?", "#", msg)
    return re.sub(r"\s+", " ", msg).strip()[:80] or "(no message)"


@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    model_calls: dict = field(default_factory=dict)      # role -> calls
    tool_calls_agent: dict = field(default_factory=dict)  # tool -> calls made by the model inside skills
    tool_calls_program: dict = field(default_factory=dict)  # tool -> calls made by tool nodes
    wall_s: float = 0.0

    def add_model(self, role, usage):
        self.prompt_tokens += int(usage.get("prompt_tokens", 0) or 0)
        self.completion_tokens += int(usage.get("completion_tokens", 0) or 0)
        self.model_calls[role] = self.model_calls.get(role, 0) + 1

    def add_tool(self, who, name):
        d = self.tool_calls_agent if who == "agent" else self.tool_calls_program
        d[name] = d.get(name, 0) + 1

    def to_json(self):
        return {"prompt_tokens": self.prompt_tokens, "completion_tokens": self.completion_tokens,
                "tokens": self.prompt_tokens + self.completion_tokens, "model_calls": dict(self.model_calls),
                "n_model_calls": sum(self.model_calls.values()), "tool_calls_agent": dict(self.tool_calls_agent),
                "tool_calls_program": dict(self.tool_calls_program),
                "n_tool_calls": sum(self.tool_calls_agent.values()) + sum(self.tool_calls_program.values()),
                "wall_s": round(self.wall_s, 1)}


class LineState:
    """Everything a line carries from step to step; snapshot() gives an independent copy for an arm."""

    def __init__(self, start_score, start_code):
        self.best = {"score": start_score, "code": start_code, "source": "start"}
        self.history: list[dict] = []     # attempts (steps) of this line, plus adoption notes
        self.notes = ""
        self.steps_since_improve = 0
        self.seen_codes: list[str] = [start_code]
        self.eval_cache: dict = {}        # code hash -> step record (an identical program is not evaluated twice)

    def snapshot(self) -> "LineState":
        s = LineState(self.best["score"], self.best["code"])
        s.best = dict(self.best)
        s.history = copy.deepcopy(self.history)
        s.notes = self.notes
        s.steps_since_improve = self.steps_since_improve
        s.seen_codes = list(self.seen_codes)
        s.eval_cache = dict(self.eval_cache)
        return s


class Arm:
    """Runs a graph on a line state for a number of steps (one trial arm, or the main line's base steps)."""

    def __init__(self, label, graph: Graph, line: LineState, env, llm, out_dir, n_steps, seed_tag, extra_cats=None,
                 classify_model=None):
        self.label, self.g, self.line, self.env, self.llm = label, graph, line, env, llm
        self.out = out_dir
        self.out.mkdir(parents=True, exist_ok=True)
        self.n_steps = n_steps
        self.seed_tag = seed_tag
        self.steps: list[dict] = []
        self.usage = Usage()
        self.lock = threading.Lock()
        self.pass_state: dict = {}
        self.ncall = 0
        self.extra_cats = extra_cats or {}
        self.traces = []
        self.start_best = line.best["score"]
        self.check_verdicts: dict = {}       # new (non-frozen) check node -> its verdicts in order
        self.voided = None

    # ---- helpers ------------------------------------------------------------------------------------------------
    def seed(self) -> int:
        self.ncall += 1
        return random.Random(f"{self.seed_tag}:{self.label}:{self.ncall}").randrange(2 ** 31)

    def done(self) -> bool:
        return len(self.steps) >= self.n_steps or self.voided is not None

    def finalize_void(self):
        """Decided once the arm's trial is over (user 2026-12-22): a new check node that gave the same verdict on
        every one of its uses in the whole trial, with at least VOID_USES uses, voids the candidate."""
        if self.voided is not None:
            return self.voided
        for nid, vs in sorted(self.check_verdicts.items()):
            if len(vs) >= VOID_USES and len(set(vs)) == 1:
                nd = self.g.nodes[nid]
                self.voided = {"node": nid, "impl": nd.impl, "verdict": vs[0], "uses": len(vs),
                               "reason": f"check node {nid} ({nd.impl}) answered {vs[0]!r} in all {len(vs)} of its "
                                         f"uses in this trial (at least {VOID_USES}): it filtered nothing",
                               "after_steps": len(self.steps)}
                with open(self.out / "voided.json", "w") as f:
                    json.dump(self.voided, f)
                break
        return self.voided

    def placeholders(self) -> dict:
        st = self.pass_state
        b = self.line.best
        return {
            "task_header": self.task_header(), "candidate_file": self.env.rel,
            "best_program": fence(b["code"], self.env.suffix), "best_score": repr(b["score"]),
            "last_attempts": self.attempts_text(3), "candidate": fence(st.get("candidate") or "(none)",
                                                                       self.env.suffix),
            "last_eval": st.get("last_eval_text") or "(no evaluation in this pass yet)",
            "last_try_run": json.dumps(st.get("last_try") or "(no trial run in this pass yet)", default=str),
            "notes": self.line.notes or "(empty)", "history": self.history_text(10),
            "step": str(len(self.steps)), "steps_since_improve": str(self.line.steps_since_improve),
            "tool_outputs": self.tool_outputs_text()}

    def tool_outputs_text(self) -> str:
        """Every tool result produced earlier in this pass (tool nodes' slots and the last trial run)."""
        st = self.pass_state
        parts = [f"## {k}\n{v}" for k, v in (st.get("slots") or {}).items()]
        if st.get("last_try") is not None:
            parts.append("## last trial run\n" + json.dumps(st["last_try"], default=str))
        return "\n\n".join(parts) if parts else "(no tool results in this step yet)"

    def task_header(self) -> str:
        return (f"Task {self.env.t['id']}. The candidate is the single file `{self.env.rel}`; the task's evaluator "
                f"runs it and scores it; higher score is better; only feasible candidates count.\n\n"
                f"## Task statement\n{self.env.statement()}\n\n## Constraints\n{self.env.constraints}\n\n"
                f"## Task files you can read with read_task_file\n{self.env.list_task_files()}")

    def attempts_text(self, n) -> str:
        att = [h for h in self.line.history if h.get("kind") == "step"][-n:]
        if not att:
            return "(no attempts yet)"
        out = []
        for i, h in enumerate(att):
            res = f"feasible, score {h['score']!r}" if h["feasible"] else f"infeasible ({h['reason']})"
            out.append(f"## Attempt {i + 1} (step {h['line_step']}): {res}\n"
                       f"Evaluator output:\n{h['eval_excerpt']}\nChange against the best program at that time:\n"
                       f"```diff\n{h['diff']}\n```")
        return "\n\n".join(out)

    def history_text(self, n) -> str:
        hs = self.line.history[-n:]
        if not hs:
            return "(no history yet)"
        out = []
        for h in hs:
            if h.get("kind") == "adopted":
                out.append(f"- {h['text']}")
            else:
                res = f"feasible {h['score']!r}" if h["feasible"] else f"infeasible: {h['reason']} {h['subtype']}"
                out.append(f"- step {h['line_step']}: {res}; {h['summary']}")
        return "\n".join(out)

    # ---- tools (shared by tool nodes and the agent's tool calls) -----------------------------------------------
    def tool(self, name: str, args: dict, who: str) -> str:
        self.usage.add_tool(who, name)
        self.pass_state["n_tools"] = self.pass_state.get("n_tools", 0) + 1
        st = self.pass_state
        if name == "list_task_files":
            return self.env.list_task_files()
        if name == "read_task_file":
            return self.env.read_task_file(args.get("path", ""), args.get("offset", 0), args.get("max_chars", 20000))
        if name == "try_run":
            code = args.get("code") or st.get("candidate")
            if not code:
                return "Error: no candidate to run (pass `code`)."
            r = self.env.try_run(code, args.get("time_limit", 60), f"{self.label}_try")
            st["last_try"] = {k: r.get(k) for k in ("finished", "exit_code", "crashed", "time_limit_s", "wall_s",
                                                "stdout_tail", "stderr_tail")}
            return json.dumps(st["last_try"])
        if name == "evaluate":
            code = args.get("code") or st.get("candidate")
            if self.done():
                return "The step budget of this run is used up; no more formal evaluations."
            rec = self.formal_eval(code, via=who)
            return rec["eval_text"]
        if name == "history":
            return self.history_text(int(args.get("n", 5) or 5))
        if name == "notes_read":
            return self.line.notes or "(empty)"
        if name == "notes_write":
            txt = str(args.get("text", ""))[:4000]
            self.line.notes = txt if args.get("mode") == "replace" else (self.line.notes + "\n" + txt).strip()
            self.line.notes = self.line.notes[-8000:]
            return "ok"
        return f"Error: unknown tool {name!r}"

    def formal_eval(self, code, via="program") -> dict:
        """One step: formally evaluate `code` (None -> a no_candidate step)."""
        st = self.pass_state
        prev_best = self.line.best["score"]
        prev_best_code = self.line.best["code"]
        k = len(self.steps)
        line_step = len([h for h in self.line.history if h.get("kind") == "step"])
        t0 = time.time()
        dup_sim = max((similarity(code, c) for c in self.line.seen_codes), default=0.0) if code else 0.0
        if code is None:
            r = {"feasible": False, "score": None, "reason": "no_candidate", "artifacts": {}, "metrics": {},
                 "seconds": 0.0, "file": None, "candidate_file": None}
            reused = False
        elif code_hash(code) in self.line.eval_cache:
            r = self.line.eval_cache[code_hash(code)]
            reused = True
        else:
            r = self.env.evaluate(code, f"{self.label}_s{k:02d}")
            self.line.eval_cache[code_hash(code)] = {kk: r[kk] for kk in ("feasible", "score", "reason", "artifacts",
                                                                         "metrics", "seconds", "file",
                                                                         "candidate_file")}
            reused = False
        text = self.env.eval_report(r) if code is not None else "No candidate program was produced."
        improved = bool(r["feasible"] and r["score"] is not None and r["score"] > prev_best)
        if improved:
            self.line.best = {"score": r["score"], "code": code, "source": f"{self.label} step {k}"}
            self.line.steps_since_improve = 0
        else:
            self.line.steps_since_improve += 1
        if code:
            self.line.seen_codes.append(code)
        cats = []
        if r["reason"] == "timeout":
            cats.append("timeout")
        elif r["reason"] in ("constraint_violated", "readonly_violation"):
            cats.append("constraint_violation")
        elif r["reason"] in ("crash", "llm_error"):
            cats.append("crash")
        elif r["reason"] in ("no_candidate", "no_code"):
            cats.append("no_candidate")
        elif r["feasible"] and not improved:
            cats.append("feasible_worse")
        if not improved and self.line.steps_since_improve >= STAGNATION_K:
            cats.append("stagnation")
        if code and dup_sim >= DUP_SIM:
            cats.append("duplicate")
        sub = subtype(r) if "constraint_violation" in cats else None
        rec = {"arm": self.label, "arm_step": k, "line_step": line_step, "via": via, "feasible": r["feasible"],
               "score": r["score"], "reason": r["reason"], "subtype": sub, "improved": improved,
               "best_before": prev_best, "best_after": self.line.best["score"], "categories": cats,
               "dup_similarity": round(dup_sim, 4), "reused_eval": reused, "eval_s": round(r.get("seconds", 0), 1),
               "eval_file": r.get("file"), "candidate_file": r.get("candidate_file"),
               "code_hash": code_hash(code) if code else None, "eval_text": text,
               "t": time.time() - t0}
        for name, det in self.extra_cats.items():
            if det(rec):
                rec["categories"].append(name)
        hist = {"kind": "step", "line_step": line_step, "feasible": r["feasible"], "score": r["score"],
                "reason": r["reason"], "subtype": sub, "eval_excerpt": text[:1500],
                "diff": diff_text(prev_best_code, code or ""),
                "summary": summarize_change(code, prev_best_code)}
        self.line.history.append(hist)
        st["last_eval"] = r
        st["last_eval_text"] = text
        st["last_improved"] = improved
        with self.lock:
            self.steps.append(rec)
            with open(self.out / "steps.jsonl", "a") as f:
                f.write(json.dumps(rec, default=str) + "\n")
        return rec

    # ---- node implementations -----------------------------------------------------------------------------------
    def impl(self, node, _state) -> str | None:
        p = node.params
        st = self.pass_state
        if node.type == "tool":
            if node.impl == "evaluate":
                self.usage.add_tool("program", "evaluate")
                if self.done():
                    return None
                self.formal_eval(st.get("candidate"), via="program")
                return None
            if self.pass_state.get("n_tools", 0) >= MAX_TOOL_CALLS_HARD:
                st.setdefault("slots", {})[p.get("into") or node.impl] = "skipped: 30 tool calls in this step"
                return None
            args = {k: v for k, v in p.items() if k not in ("into",)}
            if node.impl == "notes_write":
                args["text"] = str(st.get("slots", {}).get(p.get("from_slot", ""), ""))
            res = self.tool(node.impl, args, "program")
            st.setdefault("slots", {})[p.get("into") or node.impl] = res
            return None
        if node.type == "skill":
            return self.run_skill(node)
        if node.type == "check":
            v = self.run_check(node)
            if node.id not in self.g.frozen_nodes:
                self.check_verdicts.setdefault(node.id, []).append(v)
            return v
        return None

    def render(self, template: str) -> str:
        ph = self.placeholders()
        slots = self.pass_state.get("slots", {})

        def sub(m):
            k = m.group(1)
            if k.startswith("slot:"):
                return str(slots.get(k[5:], "(empty)"))
            return str(ph.get(k, m.group(0)))
        return PLACEHOLDER.sub(sub, template)

    def run_skill(self, node):
        p = node.params
        allowed = [t for t in p.get("allowed_tools", []) if t in AGENT_TOOLS]
        # the only hard limit (doc 2.5): 30 tool calls in one step, counted over the whole pass (all nodes)
        max_calls = min(int(p.get("max_tool_calls", 0) or 0),
                        MAX_TOOL_CALLS_HARD - self.pass_state.get("n_tools", 0))
        msgs = [{"role": "system", "content": SKILL_SYSTEM},
                {"role": "user", "content": self.render(self.g.prompts[node.prompt])}]
        tools = [TOOL_SPECS[t] for t in allowed] if allowed and max_calls > 0 else None
        used = 0
        final = ""
        for _ in range(MAX_TOOL_CALLS_HARD + 2):
            try:
                r = self.llm.chat(msgs, tools=tools, seed=self.seed(), role=f"skill:{node.id}",
                                  temperature=p.get("temperature"), reasoning_effort=p.get("reasoning_effort"),
                                  tag=f"{self.seed_tag}:{self.label}")
            except RuntimeError as e:
                # context too long after many tool results: blank the older tool results once, ask for the answer
                if "(400)" not in str(e) or not any(m.get("role") == "tool" for m in msgs[:-1]):
                    raise
                for m in msgs[:-1]:
                    if m.get("role") == "tool":
                        m["content"] = "[tool result removed to fit the context window]"
                msgs.append({"role": "user", "content": "The context is full. Give your final answer now."})
                tools = None
                r = self.llm.chat(msgs, seed=self.seed(), role=f"skill:{node.id}",
                                  temperature=p.get("temperature"), reasoning_effort=p.get("reasoning_effort"),
                                  tag=f"{self.seed_tag}:{self.label}")
            self.usage.add_model(f"skill:{node.id}", r["usage"])
            if not r["tool_calls"] or tools is None:
                final = r["content"]
                break
            am = {"role": "assistant", "content": r["content"] or None, "tool_calls": r["tool_calls"]}
            msgs.append(am)
            for tc in r["tool_calls"]:
                name = tc.get("function", {}).get("name", "")
                try:
                    args = json.loads(tc.get("function", {}).get("arguments") or "{}")
                except json.JSONDecodeError:
                    args = {}
                if used >= max_calls:
                    res = "Tool-call budget of this step is used up. Give your final answer now."
                elif name not in allowed:
                    res = f"Error: tool {name!r} is not available here."
                else:
                    used += 1
                    res = self.tool(name, args, "agent")
                msgs.append({"role": "tool", "tool_call_id": tc.get("id", ""), "content": str(res)[:20000]})
            if used >= max_calls:
                tools = None      # one more call without tools for the final answer
        out = p.get("output", "candidate")
        if out == "candidate":
            self.pass_state["candidate"] = extract_code(final)
        else:
            self.pass_state.setdefault("slots", {})[out.split(":", 1)[-1]] = final.strip()
        return None

    def run_check(self, node):
        p = node.params
        st = self.pass_state
        rule = node.impl
        if rule == "replace_if_better":
            return "yes" if st.get("last_improved") else "no"
        if rule == "has_candidate":
            return "yes" if st.get("candidate") else "no"
        if rule == "try_run_finished":
            lt = st.get("last_try") or {}
            return "yes" if lt.get("finished") and not lt.get("crashed") else "no"
        if rule == "try_run_fast":
            lt = st.get("last_try") or {}
            return "yes" if lt.get("finished") and lt.get("wall_s", 1e9) <= float(p.get("max_fraction", 0.5)) * \
                float(self.env.t["timeout"]) else "no"
        if rule == "last_feasible":
            return "yes" if (st.get("last_eval") or {}).get("feasible") else "no"
        if rule == "last_reason":
            want = p.get("reason")
            got = (st.get("last_eval") or {}).get("reason")
            got = {"constraint_violated": "constraint_violation", "readonly_violation": "constraint_violation"}.get(
                got, got)
            return "yes" if got == want else "no"
        if rule == "stagnating":
            return "yes" if self.line.steps_since_improve >= int(p.get("k", 5)) else "no"
        if rule == "duplicate_candidate":
            c = st.get("candidate")
            thr = float(p.get("threshold", DUP_SIM))
            return "yes" if c and max((similarity(c, x) for x in self.line.seen_codes), default=0) >= thr else "no"
        if rule == "every_n_steps":
            n_done = len([h for h in self.line.history if h.get("kind") == "step"])
            return "yes" if n_done > 0 and n_done % int(p.get("n", 5)) == 0 else "no"
        if rule == "model_check":
            r = self.llm.chat([{"role": "user", "content": self.render(self.g.prompts[node.prompt])}],
                              seed=self.seed(), role=f"check:{node.id}", temperature=p.get("temperature"),
                              reasoning_effort=p.get("reasoning_effort"), tag=f"{self.seed_tag}:{self.label}")
            self.usage.add_model(f"check:{node.id}", r["usage"])
            last = [ln.strip().strip("*`").upper() for ln in (r["content"] or "").splitlines() if ln.strip()]
            return "yes" if last and last[-1].startswith("YES") else "no"
        return "no"

    # ---- run ----------------------------------------------------------------------------------------------------
    def run(self):
        t0 = time.time()
        idle = 0
        while not self.done():
            self.pass_state = {"slots": {}}
            before = len(self.steps)
            trace = []
            try:
                res = run_pass(self.g, None, self.impl, trace, stop=lambda _s: self.done())
            except Exception as e:  # noqa: BLE001 - one failed pass must not end a multi-hour run; logged
                res = f"error: {type(e).__name__}: {str(e)[:500]}"
                self.errors = getattr(self, "errors", 0) + 1
            self.traces.append({"steps_before": before, "trace": trace, "end": res})
            with open(self.out / "traces.jsonl", "a") as f:
                f.write(json.dumps(self.traces[-1]) + "\n")
            idle = idle + 1 if len(self.steps) == before else 0
            if idle >= IDLE_PASSES:
                with open(self.out / "traces.jsonl", "a") as f:
                    f.write(json.dumps({"stopped": f"{IDLE_PASSES} passes in a row without a formal evaluation"}) + "\n")
                break
        self.usage.wall_s += time.time() - t0
        return self


def summarize_change(code, best_code) -> str:
    if not code:
        return "no program"
    a, b = len(norm_code(best_code).splitlines()), len(norm_code(code).splitlines())
    return f"{b} lines (best had {a})"


def fence(code, suffix) -> str:
    lang = {".py": "python", ".cpp": "cpp", ".c": "c", ".m": "matlab", ".json": "json"}.get(suffix, "")
    return f"```{lang}\n{(code or '').rstrip()}\n```"


TOOL_SPECS = {
    "list_task_files": {"type": "function", "function": {
        "name": "list_task_files", "description": "List the task files you can read (statement, constraints, "
        "reference data, the baseline program).", "parameters": {"type": "object", "properties": {}}}},
    "read_task_file": {"type": "function", "function": {
        "name": "read_task_file", "description": "Read a task file (in chunks of up to 20000 characters).",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string", "description": "a path from list_task_files"},
            "offset": {"type": "integer", "description": "character offset, default 0"}}, "required": ["path"]}}},
    "try_run": {"type": "function", "function": {
        "name": "try_run", "description": "Run a candidate program locally with a short time limit. Returns whether "
        "it finished within the limit, the wall time and the tails of its output (no score).",
        "parameters": {"type": "object", "properties": {
            "code": {"type": "string", "description": "the complete candidate file; default: the current draft"},
            "time_limit": {"type": "number", "description": "seconds (at most the task's time limit)"}},
            "required": ["time_limit"]}}},
    "evaluate": {"type": "function", "function": {
        "name": "evaluate", "description": "Formally evaluate a candidate program (this uses one step of the "
        "budget). Returns feasible or not, the score, the evaluator's full output and the wall time.",
        "parameters": {"type": "object", "properties": {
            "code": {"type": "string", "description": "the complete candidate file"}}, "required": ["code"]}}},
    "history": {"type": "function", "function": {
        "name": "history", "description": "Summaries of earlier attempts on this task: result and failure reason.",
        "parameters": {"type": "object", "properties": {"n": {"type": "integer"}}}}},
    "notes_read": {"type": "function", "function": {
        "name": "notes_read", "description": "Read your notebook (kept across steps).",
        "parameters": {"type": "object", "properties": {}}}},
    "notes_write": {"type": "function", "function": {
        "name": "notes_write", "description": "Write to your notebook (kept across steps): ideas tried, conclusions.",
        "parameters": {"type": "object", "properties": {
            "text": {"type": "string"}, "mode": {"type": "string", "enum": ["append", "replace"]}},
            "required": ["text"]}}},
}
