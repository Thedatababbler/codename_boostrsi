"""Frontier-Eng adapter for the shared round loop (sagraph.rounds.grow), one task, one main line.

Base graph (design doc 5.3 / section 8): loop of [skill "improve the current best": sees the task, the current best
program and score, the last 3 attempts with their failure reasons; may read task files; returns a full candidate]
-> [tool evaluate] -> [check replace_if_better].

A round's trial: the no-change control and every candidate start from the same snapshot of the main line (best
program, history, notes) and run STEPS_PER_ARM steps each, all arms in parallel.
Selection (section 8 stage 1 step 5): by the gain in best score within the arm's steps; if no arm improved the best
score, by the weighted symptom rate (sum over categories of weight * share), lower is better; the best candidate is
accepted only if it beats the control on the deciding measure (strictly).
Playbook effect of a trial, unit-free in [-1, 1] so rows from different tasks and measures can be averaged:
gain measure -> (cand gain - control gain) / max(cand gain, control gain); rate measure -> (control rate - cand rate)
/ max(cand rate, control rate). Win = beats the control on the deciding measure.
The main line continues from the accepted arm (or the control) with the best program found in ANY arm adopted.
"""
from __future__ import annotations

import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from feng.sa.agent import AGENT_TOOLS, CATEGORIES, CATEGORY_DESC, Arm, LineState
from feng.sa.taskenv import TaskEnv
from sagraph.graph import END, Edge, Graph, Node
from sagraph.weights import weighted_rate

import os

STEPS_PER_ARM = int(os.environ.get("FENG_SA_STEPS", "10"))     # smoke tests only change this; the design value is 10
BASE_STEPS = int(os.environ.get("FENG_SA_STEPS", "10"))

IMPROVE_PROMPT = """You are improving a candidate solution for an engineering optimization task.

# Task
{task_header}

# Current best candidate (score {best_score})
{best_program}

# Last 3 attempts, with the evaluator's output and their failure reasons
{last_attempts}

Read any task file you need with read_task_file. Then write a complete new version of `{candidate_file}` that scores
higher than the current best while staying feasible. Return the full file in one fenced code block."""


def base_graph() -> Graph:
    g = Graph("feng_base", "improve",
              [Node("improve", "skill", "skill", {"allowed_tools": ["list_task_files", "read_task_file"],
                                                  "max_tool_calls": 30, "output": "candidate"}, "improve",
                    "improve the current best: returns a full candidate"),
               Node("evaluate", "tool", "evaluate", {}, None, "formal evaluation of the candidate (one step)"),
               Node("replace_if_better", "check", "replace_if_better", {}, None,
                    "yes if the last evaluation beat the best (the best is replaced)")],
              [Edge("improve", "evaluate", "seq"), Edge("evaluate", "replace_if_better", "seq"),
               Edge("replace_if_better", END, "branch", "yes"), Edge("replace_if_better", END, "branch", "no")],
              {"improve": IMPROVE_PROMPT})
    g.freeze("base")
    return g


def _num(lo, hi, integer=False):
    return lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and lo <= v <= hi and \
        (not integer or float(v).is_integer())


SLOT = lambda v: isinstance(v, str) and re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,30}", v) is not None  # noqa: E731
PLACEHOLDERS = {"task_header", "candidate_file", "best_program", "best_score", "last_attempts", "candidate",
                "last_eval", "last_try_run", "notes", "history", "step", "steps_since_improve", "slot"}


def catalog_for(env: TaskEnv) -> dict:
    return {
        "tool": {"evaluate": {},
                 "try_run": {"time_limit": _num(5, float(env.t["timeout"])), "into": SLOT},
                 "history": {"n": _num(1, 30, True), "into": SLOT},
                 "notes_read": {"into": SLOT},
                 "notes_write": {"from_slot": SLOT, "mode": {"append", "replace"}},
                 "list_task_files": {"into": SLOT},
                 "read_task_file": {"path": lambda v: v in env.files, "into": SLOT}},
        "skill": {"skill": {"allowed_tools": lambda v: isinstance(v, list) and set(v) <= set(AGENT_TOOLS),
                            "max_tool_calls": _num(0, 30, True),
                            "output": lambda v: v == "candidate" or (isinstance(v, str) and v.startswith("slot:")
                                                                     and SLOT(v[5:])),
                            "temperature": _num(0.0, 2.0), "reasoning_effort": {"low", "medium", "high"}}},
        "check": {"replace_if_better": {}, "has_candidate": {}, "try_run_finished": {},
                  "try_run_fast": {"max_fraction": _num(0.01, 1.0)}, "last_feasible": {},
                  "last_reason": {"reason": {"timeout", "constraint_violation", "crash", "no_candidate"}},
                  "stagnating": {"k": _num(1, 50, True)}, "duplicate_candidate": {"threshold": _num(0.5, 1.0)},
                  "every_n_steps": {"n": _num(2, 50, True)},
                  "model_check": {"temperature": _num(0.0, 2.0), "reasoning_effort": {"low", "medium", "high"}}},
        "agent_tools": set(AGENT_TOOLS), "placeholders": PLACEHOLDERS}


def catalog_text(env: TaskEnv) -> str:
    return f"""Agent tools (a skill node may allow any of them via params.allowed_tools; each call counts against
params.max_tool_calls, hard limit 30 per step):
  list_task_files()                      the task files: {env.files}
  read_task_file(path, offset)           read a task file (English versions only), 20000 characters per call
  try_run(code, time_limit)              run a candidate with a short time limit: finished or not, wall time,
                                         stdout/stderr tails; no score (task time limit: {env.t['timeout']} s)
  evaluate(code)                         formal evaluation (USES ONE STEP of the budget): feasible, score, the
                                         evaluator's full output, wall time
  history(n)                             summaries of earlier attempts: result and failure reason
  notes_read(), notes_write(text, mode)  a notebook kept across steps
Tool node implementations (the program calls the tool; the result goes to slot params.into, default the tool name,
which prompts can show with the placeholder {{slot:NAME}}):
  evaluate {{}}                            formal evaluation of the current draft candidate (one step); a pass that
                                         reaches it without a candidate records a no_candidate step
  try_run {{time_limit (5..{env.t['timeout']}), into}}   trial run of the draft (result also in {{last_try_run}})
  history {{n (1..30), into}}; notes_read {{into}}; notes_write {{from_slot, mode append|replace}};
  list_task_files {{into}}; read_task_file {{path, into}}
Skill node: impl "skill", a prompt (full text, placeholders below), params allowed_tools (list), max_tool_calls
  (0..30), output ("candidate": the last fenced code block of the reply becomes the draft candidate; or "slot:NAME":
  the reply text is stored in that slot for later prompts), temperature (0..2; default 1.0), reasoning_effort
  (low|medium|high; default medium).
Check node implementations (rule checks, no model call; outcome yes/no):
  replace_if_better (yes if the last formal evaluation beat the best - the best is always replaced when beaten),
  has_candidate, try_run_finished, try_run_fast {{max_fraction}} (finished within max_fraction x task time limit),
  last_feasible, last_reason {{reason: timeout|constraint_violation|crash|no_candidate}}, stagnating {{k}} (k or more
  steps in a row on this line without improvement), duplicate_candidate {{threshold}} (draft similar to an earlier
  candidate), every_n_steps {{n}};
  model_check (one model call with a prompt; the reply's last line YES or NO), params temperature, reasoning_effort.
Prompt placeholders: {{task_header}} (task statement in English, constraints, file list), {{candidate_file}},
  {{best_program}}, {{best_score}}, {{last_attempts}} (last 3 steps: evaluator output, failure reason, diff),
  {{candidate}} (the current draft), {{last_eval}} (the last formal evaluation's report in this pass), {{last_try_run}},
  {{notes}}, {{history}} (last 10 entries), {{step}}, {{steps_since_improve}}, {{slot:NAME}}.
A pass runs from the entry to END; then the next pass starts (outer loop) until the trial's step budget is used.
Every graph must keep producing formal evaluations: an arm stops after 5 passes in a row without one."""


PURPOSE = ("The graph describes how one agent works on a Frontier-Eng task: an engineering / science optimization "
           "problem where the agent edits a single candidate program; each formal evaluation (a step) runs the "
           "benchmark's evaluator and returns feasibility, a score (higher is better) and the evaluator's output. "
           "The search grows the graph so that the agent improves the best score faster and wastes fewer steps.")


class FEAdapter:
    def __init__(self, task: dict, out: Path, llm, seed_tag: str, max_window: int = 10, resume: bool = False):
        self.t = task
        self.task_id = task["id"]
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.env = TaskEnv(task, self.out / "work")
        self.llm = llm
        self.seed_tag = seed_tag
        self.max_window = max_window
        self.categories = list(CATEGORIES)
        self.cat_desc = dict(CATEGORY_DESC)
        self.cat_detect = {c: "rule (feng/sa/agent.py formal_eval)" for c in CATEGORIES}
        self.extra = {}                      # name -> detector(rec)
        self.catalog = catalog_for(self.env)
        self.catalog_text = catalog_text(self.env)
        self.purpose = PURPOSE
        self.main_steps: list[dict] = []
        self.curve: list[float] = []         # main-line best after each main-line step
        self.round_rows: list[dict] = []
        self.usage_rounds: list[dict] = []
        self.planner_usage = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0}
        self.lock = threading.Lock()
        if resume:
            st0 = json.load(open(self.out / "start.json"))
            self.start_score = st0["start_score"]
            self.line = LineState(self.start_score, self.env.start_code)
            self.line.eval_cache = {}
            return
        r = self.env.evaluate(self.env.start_code, "start")
        assert r["feasible"], f"starting solution infeasible: {r['reason']}"
        self.start_score = r["score"]
        self.line = LineState(self.start_score, self.env.start_code)
        self.line.eval_cache = {}
        json.dump({"task": self.task_id, "start_score": self.start_score, "start_eval_s": r["seconds"],
                   "files": self.env.files}, open(self.out / "start.json", "w"), indent=1)

    # ---- main line ----------------------------------------------------------------------------------------------
    def base_steps(self, graph: Graph, n: int = BASE_STEPS):
        arm = Arm("base", graph, self.line, self.env, self.llm, self.out / "base", n, self.seed_tag,
                  extra_cats=self.extra)
        arm.run()
        self._append_main(arm, "base")
        self.base_usage = arm.usage.to_json()
        return arm

    def _append_main(self, arm, source):
        for s in arm.steps:
            self.main_steps.append({**s, "main_step": len(self.main_steps), "source": source})
            self.curve.append(s["best_after"])
        with open(self.out / "main_steps.jsonl", "a") as f:
            for s in self.main_steps[-len(arm.steps):] if arm.steps else []:
                f.write(json.dumps(s, default=str) + "\n")

    def window(self):
        return self.main_steps[-self.max_window:]

    def shares(self, recs) -> dict:
        n = max(1, len(recs))
        return {c: sum(c in r["categories"] for r in recs) / n for c in self.categories}

    # ---- planner inputs -----------------------------------------------------------------------------------------
    def symptoms_text(self, table, window) -> str:
        lines = ["category | share | unresolved rounds | weight | description"]
        for r in table:
            lines.append(f"{r['category']} | {r['share']:.2f} | {r['unresolved_rounds']} | {r['weight']:.3f} | "
                         f"{self.cat_desc.get(r['category'], '')}")
        subs = {}
        for s in window:
            if s.get("subtype"):
                subs[s["subtype"]] = subs.get(s["subtype"], 0) + 1
        if subs:
            lines.append("constraint_violation sub-types in the window: " + json.dumps(subs))
        lines.append(f"Window: the latest {len(window)} steps of the main line; best score now {self.line.best['score']!r}"
                     f" (start {self.start_score!r}); steps since the last improvement: "
                     f"{self.line.steps_since_improve}.")
        for r in [x for x in table if x["weight"] > 0][:4]:
            ex = [s for s in window if r["category"] in s["categories"]][:3]
            for s in ex:
                h = next((x for x in self.line.history if x.get("kind") == "step"
                          and x["line_step"] == s["line_step"]), None)
                lines.append(f"\n## Example of {r['category']}: main-line step {s['main_step']} ({s['source']}), "
                             f"categories {s['categories']}\nEvaluator output:\n{s['eval_text'][:1500]}")
                if h:
                    lines.append(f"Change against the best program at that time:\n```diff\n{h['diff'][:2000]}\n```")
        return "\n".join(lines)

    def playbook_text(self, matches) -> str:
        out = []
        for e in matches[:8]:
            st = e["stats"]
            ev = "; ".join(f"{r['task']} {r['round']}: {r['measure']} cand {r['candidate']} vs ctrl {r['control']} "
                           f"({'win' if r['win'] else 'loss'})" for r in e["evidence"][-5:])
            out.append(f"{e['id']} [{st['status']}] symptom {e['symptom']['category']}, aspect "
                       f"{e['branch'].get('aspect')}, {st['wins']}/{st['tries']} wins on {st['tasks']} tasks, mean "
                       f"effect {st['mean_effect']:+.4f}, rank score {st['score']:+.4f}\n  changes: "
                       f"{json.dumps(e['branch']['changes'], ensure_ascii=False)}\n  prompts: "
                       f"{json.dumps(e['branch'].get('prompts') or {}, ensure_ascii=False)[:2000]}\n  evidence: {ev}")
        return "\n\n".join(out)

    def chat_planner(self, msgs) -> dict:
        r = self.llm.chat(msgs, seed=hash_seed(f"{self.seed_tag}:planner:{len(self.round_rows)}:{len(msgs)}"),
                          role="planner", tag=self.seed_tag)
        with self.lock:
            self.planner_usage["calls"] += 1
            self.planner_usage["prompt_tokens"] += int(r["usage"].get("prompt_tokens", 0) or 0)
            self.planner_usage["completion_tokens"] += int(r["usage"].get("completion_tokens", 0) or 0)
        return {"content": r["content"], "usage": r["usage"]}

    # ---- categories ---------------------------------------------------------------------------------------------
    def add_category(self, nc: dict) -> bool:
        name, det = str(nc.get("name", "")).strip(), nc.get("detect") or {}
        if not re.fullmatch(r"[a-z][a-z0-9_]{1,40}", name) or name in self.categories:
            return False
        if det.get("rule"):
            try:
                rx = re.compile(det["rule"], re.I)
            except re.error:
                return False
            self.extra[name] = lambda rec, _rx=rx: bool(_rx.search(
                f"reason: {rec['reason']}\nsubtype: {rec.get('subtype')}\n{rec['eval_text']}"))
            self.cat_detect[name] = f"rule: {det['rule']}"
        elif det.get("prompt"):
            prompt = str(det["prompt"])

            def model_det(rec, _p=prompt, _n=name):
                r = self.llm.chat([{"role": "user", "content": _p + "\n\nStep record:\n" + rec["eval_text"][:4000]}],
                                  seed=hash_seed(f"{_n}:{rec.get('code_hash')}"), role=f"classify:{_n}",
                                  tag=self.seed_tag)
                last = [x.strip().upper() for x in (r["content"] or "").splitlines() if x.strip()]
                return bool(last) and last[-1].startswith("YES")
            self.extra[name] = model_det
            self.cat_detect[name] = f"prompt: {prompt}"
        else:
            return False
        self.categories.append(name)
        self.cat_desc[name] = str(nc.get("description", ""))
        for s in self.main_steps[-self.max_window:]:        # re-classify the current window
            if self.extra[name](s):
                s["categories"].append(name)
        return True

    def category_description(self, c):
        return self.cat_desc.get(c, "")

    def category_detect(self, c):
        return self.cat_detect.get(c, "")

    # ---- trial, selection, continuation --------------------------------------------------------------------------
    def trial(self, graph: Graph, arms: list, rnd: int) -> dict:
        snap_best = self.line.best["score"]
        jobs = [("control", graph)] + [(a["label"], a["graph"]) for a in arms]
        rdir = self.out / f"round{rnd}"
        rdir.mkdir(parents=True, exist_ok=True)
        for lab, g in jobs:
            g.save(rdir / f"graph_{lab}.json")
        runs = {lab: Arm(lab, g, self.line.snapshot(), self.env, self.llm, rdir / lab, STEPS_PER_ARM,
                         f"{self.seed_tag}:r{rnd}", extra_cats=self.extra) for lab, g in jobs}
        with ThreadPoolExecutor(len(runs)) as ex:
            list(ex.map(lambda a: a.run(), runs.values()))
        self._snap_best = snap_best
        return runs

    def arm_summary(self, a, weights) -> dict:
        # an arm that stopped early (5 passes in a row without a formal evaluation, see Arm.run) is scored over the
        # full STEPS_PER_ARM: its missing steps count as no_candidate, so a graph that never evaluates cannot win
        n = max(STEPS_PER_ARM, len(a.steps))
        missing = n - len(a.steps)
        shares = {c: (sum(c in s["categories"] for s in a.steps) + (missing if c == "no_candidate" else 0)) / n
                  for c in self.categories}
        best_after = max([self._snap_best] + [s["score"] for s in a.steps if s["feasible"] and s["score"] is not None])
        return {"best_before": self._snap_best, "best_after": best_after, "gain": max(0.0, best_after - self._snap_best),
                "shares": shares, "weighted_rate": weighted_rate(shares, weights), "steps": len(a.steps),
                "missing_steps": missing, "pass_errors": getattr(a, "errors", 0),
                "improving_steps": sum(s["improved"] for s in a.steps),
                "first_improvement_step": next((i for i, s in enumerate(a.steps) if s["improved"]), None),
                "usage": a.usage.to_json()}

    def select(self, runs: dict, arms: list, weights: dict) -> dict:
        summ = {lab: self.arm_summary(a, weights) for lab, a in runs.items()}
        labels = [a["label"] for a in arms]
        # "run for the same length": an arm that did not complete its STEPS_PER_ARM formal evaluations (it stopped
        # after passes without one) cannot be selected or win; its best program is still adopted by commit()
        ok = [k for k in labels if summ[k]["missing_steps"] == 0]
        any_imp = any(summ[k]["gain"] > 0 for k in summ)
        ctrl = summ["control"]

        def rel(cand, ctl):
            # playbook effect, unit-free in [-1, 1] for both measures: (candidate - control) / max(candidate, control)
            m = max(cand, ctl)
            return 0.0 if m <= 0 else (cand - ctl) / m
        if any_imp:
            measure = "gain"
            key = lambda k: (summ[k]["gain"], -summ[k]["weighted_rate"])  # noqa: E731
            best = max(ok, key=key) if ok else None
            accepted = best is not None and summ[best]["gain"] > ctrl["gain"]
            eff = {k: rel(summ[k]["gain"], ctrl["gain"]) for k in labels}
            win = {k: k in ok and summ[k]["gain"] > ctrl["gain"] for k in labels}
            res = {k: summ[k]["gain"] for k in labels}
            cres = ctrl["gain"]
        else:
            measure = "weighted_symptom_rate"
            best = min(ok, key=lambda k: summ[k]["weighted_rate"]) if ok else None
            accepted = best is not None and summ[best]["weighted_rate"] < ctrl["weighted_rate"]
            eff = {k: -rel(summ[k]["weighted_rate"], ctrl["weighted_rate"]) for k in labels}
            win = {k: k in ok and summ[k]["weighted_rate"] < ctrl["weighted_rate"] for k in labels}
            res = {k: summ[k]["weighted_rate"] for k in labels}
            cres = ctrl["weighted_rate"]
        return {"measure": measure, "best": best, "accepted": bool(accepted), "control_result": cres,
                "incomplete_arms": [k for k in labels if k not in ok],
                "arms": summ, "per_arm": {k: {"result": res[k], "effect": eff[k], "win": win[k]} for k in labels}}

    def commit(self, runs: dict, dec: dict, graph: Graph):
        cont = dec["best"] if dec["accepted"] else "control"
        arm = runs[cont]
        self.line = arm.line
        # adopt the best program of any arm
        best_lab = max(runs, key=lambda k: runs[k].line.best["score"])
        if runs[best_lab].line.best["score"] > self.line.best["score"]:
            b = runs[best_lab].line.best
            self.line.best = dict(b)
            self.line.steps_since_improve = 0
            self.line.history.append({"kind": "adopted", "text": f"best program (score {b['score']!r}) adopted from "
                                      f"the parallel trial arm {best_lab} ({b['source']})"})
            self.line.seen_codes.append(b["code"])
        self._append_main(arm, f"r{len(self.round_rows)}:{cont}")
        if self.curve:
            self.curve[-1] = max(self.curve[-1], self.line.best["score"])
        self.round_rows.append({"continued_from": cont, "adopted_best_from": best_lab,
                                "best_after_round": self.line.best["score"],
                                "usage": {k: a.usage.to_json() for k, a in runs.items()}})
        # persisted so that a later continuation restores the notes exactly (2026-12-05)
        json.dump({"round": len(self.round_rows) - 1, "best": self.line.best, "notes": self.line.notes,
                   "steps_since_improve": self.line.steps_since_improve},
                  open(self.out / "line_state.json", "w"), default=str)

    # ---- continuation from saved files (user, 2026-12-05: single tasks never stop early) ------------------------
    def restore(self, rounds: list[dict]):
        """Rebuild the main line after the completed `rounds` (rounds.jsonl records) from the saved step records,
        evaluation files and candidate files: main steps, best program (adoptions from any arm included), history,
        seen candidates, evaluation cache, steps since the last improvement, curve and per-round rows. Notes are
        restored from line_state.json when it exists (it is written after every round from 2026-12-05 on); before
        that no accepted graph could write notes (no accepted node allowed notes_write), so they were empty."""
        from feng.sa.agent import diff_text, summarize_change
        recs = [json.loads(l) for l in open(self.out / "main_steps.jsonl")]
        n_main = BASE_STEPS + STEPS_PER_ARM * len(rounds)
        recs = recs[:n_main]
        code_of = lambda rec: open(rec["candidate_file"]).read() if rec.get("candidate_file") else None  # noqa: E731
        line = self.line
        k = 0

        def add_step(rec):
            code = code_of(rec)
            prev_code = line.best["code"]
            if rec["improved"]:
                line.best = {"score": rec["score"], "code": code, "source": f"{rec['arm']} step {rec['arm_step']}"}
                line.steps_since_improve = 0
            else:
                line.steps_since_improve += 1
            if code:
                line.seen_codes.append(code)
                if rec.get("eval_file") and rec.get("code_hash") and rec["code_hash"] not in line.eval_cache:
                    try:
                        e = json.load(open(rec["eval_file"]))
                        line.eval_cache[rec["code_hash"]] = {
                            "feasible": rec["feasible"], "score": rec["score"], "reason": rec["reason"],
                            "artifacts": e["artifacts"], "metrics": e["metrics"], "seconds": e["seconds"],
                            "file": rec["eval_file"], "candidate_file": rec["candidate_file"]}
                    except (OSError, ValueError, KeyError):
                        pass
            line.history.append({"kind": "step", "line_step": len([h for h in line.history if h.get("kind") ==
                                                                   "step"]),
                                 "feasible": rec["feasible"], "score": rec["score"], "reason": rec["reason"],
                                 "subtype": rec.get("subtype"), "eval_excerpt": rec["eval_text"][:1500],
                                 "diff": diff_text(prev_code, code or ""), "summary": summarize_change(code, prev_code)})
            self.main_steps.append(rec)
            self.curve.append(rec["best_after"])

        for rec in recs[:BASE_STEPS]:
            add_step(rec)
        for i, r in enumerate(rounds):
            for rec in recs[BASE_STEPS + STEPS_PER_ARM * i: BASE_STEPS + STEPS_PER_ARM * (i + 1)]:
                add_step(rec)
            # adoption: the best program of any arm of round i (same rule as commit())
            rdir = self.out / f"round{i}"
            best = None
            for f in rdir.glob("*/steps.jsonl"):
                for l in open(f):
                    x = json.loads(l)
                    if x["feasible"] and x["score"] is not None and (best is None or x["score"] > best["score"]):
                        best = x
            if best is not None and best["score"] > line.best["score"]:
                code = code_of(best)
                line.best = {"score": best["score"], "code": code, "source": f"{best['arm']} step {best['arm_step']}"}
                line.steps_since_improve = 0
                line.history.append({"kind": "adopted", "text": f"best program (score {best['score']!r}) adopted "
                                     f"from the parallel trial arm {best['arm']} ({line.best['source']})"})
                line.seen_codes.append(code)
            if self.curve:
                self.curve[-1] = max(self.curve[-1], line.best["score"])
            d = r["decision"]
            self.round_rows.append({"continued_from": d.get("best") if d.get("accepted") else "control",
                                    "best_after_round": line.best["score"], "restored": True,
                                    "usage": {k2: a.get("usage") for k2, a in (d.get("arms") or {}).items()}})
            for u in r["planner"].get("usage") or []:
                self.planner_usage["calls"] += 1
                self.planner_usage["prompt_tokens"] += int((u or {}).get("prompt_tokens", 0) or 0)
                self.planner_usage["completion_tokens"] += int((u or {}).get("completion_tokens", 0) or 0)
        ls = self.out / "line_state.json"
        if ls.exists():
            line.notes = json.load(open(ls)).get("notes", "")
        for r in rounds:                     # planner-proposed categories are added again (same rule / prompt)
            for nc in r["planner"].get("new_categories") or []:
                try:
                    self.add_category(nc)
                except Exception:  # noqa: BLE001
                    pass
        self.base_usage = {"restored": True}


def hash_seed(s: str) -> int:
    import hashlib
    return int(hashlib.sha1(s.encode()).hexdigest()[:8], 16)
