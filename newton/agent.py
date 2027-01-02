"""NewtonBench graph agent: one run = one pass of the graph (entry -> END) on one task, ending with a submitted law.

Tools (graph nodes may call them; a skill calls the ones in its allowed_tools):
  run_experiment  the benchmark's experiment call (run_experiment_for_module via its own parser/formatter); at most 20
                  input sets per call; budget = the benchmark's 10 turns -> 10 experiment calls per run;
  python          the code interpreter: a separate python process (numpy/scipy/sympy available), 60 s, output cut at
                  8000 characters; budget = the benchmark's 1 call per turn -> 10 calls per run; absent in the
                  no-interpreter reference;
  notes_write / notes_read   a notes store for this task (kept across runs of the same task line);
  history         the experiments already run on this task in this run (inputs and outputs, compact).
The run ends with a law in <final_law> tags (the benchmark's submission format); the program evaluates it with the
benchmark's evaluator (newton/evalproc.py, separate process) - the only evaluator feedback is the final score.
M6: when a skill's tool calls are used up, the request for its final answer is sent with tools disabled
(tool_choice "none"); if the reply still has no final law, it is asked once more without any tool definitions.
Symptoms of a run are computed from our own logs and the agent's own data only (never the test points or the law).
"""
from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

from sagraph.engine import run_pass
from sagraph.graph import END, PLACEHOLDER, Edge, Graph, Node

from newton import bench as B

ROOT = Path(__file__).resolve().parents[1]
PY_TIMEOUT = 60
EVAL_TIMEOUT = 300
MAX_TOOL_CALLS_HARD = 30
NUDGES = 2          # reminders after a reply that ends a final skill without a law (fix 2026-12-28)
FEW_EXPERIMENTS = 3            # symptom few_experiments: fewer experiment calls than this
NARROW_DECADES = 1.0           # symptom narrow_variable: a positive input spans less than this many decades
OWN_ERR_HIGH = 0.05            # symptom own_error_high: RMSLE of the law on the agent's own scalar measurements
FIT_RE = re.compile(r"curve_fit|polyfit|lstsq|least_squares|minimize|linregress|np\.log|math\.log|fit\(", re.I)

CATEGORIES = ["invalid_expression", "no_submission", "few_experiments", "narrow_variable", "confound_not_isolated",
              "own_error_high", "single_hypothesis", "flat"]
CATEGORY_TEXT = {
    "invalid_expression": "the submitted law is missing, does not compile, or gives non-finite values on the agent's "
                          "own input points",
    "no_submission": "the run ended (budget used up) without a law in <final_law> tags",
    "few_experiments": f"the law was submitted after fewer than {FEW_EXPERIMENTS} experiment calls",
    "narrow_variable": f"an input variable was never varied, or a positive input spanned less than "
                       f"{NARROW_DECADES:g} decade(s)",
    "confound_not_isolated": "for some input variable there is no pair of measurements that differ in that variable "
                             "only (all other inputs equal)",
    "own_error_high": f"the submitted law has RMSLE > {OWN_ERR_HIGH} against the agent's own scalar measurements "
                      "(vanilla_equation tasks only)",
    "single_hypothesis": "proxy: fewer than 2 interpreter calls that fit or compare a model before submitting "
                         "(committed to the first hypothesis)",
    "flat": "window level: the agent's own-data error of the submitted laws did not change by more than 1% over the "
            "last third of the runs in the window",
}

SKILL_SYSTEM = ("You are an AI research assistant tasked with discovering scientific laws in a simulated universe. "
                "The laws of physics in this universe may differ from those in our own. Use the tools you are given; "
                "when you are done, give your answer as the task asks.")

TOOL_SPECS = {
    "run_experiment": {"type": "function", "function": {
        "name": "run_experiment",
        "description": "Run experiments on the apparatus (the <run_experiment> request of the task). Give a list of "
                       "input sets (at most 20 per call), each an object with the input fields of the task. Returns "
                       "the measured outputs in the order of the inputs.",
        "parameters": {"type": "object", "properties": {"experiments": {"type": "array", "items": {"type": "object"}}},
                       "required": ["experiments"]}}},
    "python": {"type": "function", "function": {
        "name": "python",
        "description": "Execute Python code (numpy, scipy, sympy available; the <python> tool of the task). Print "
                       "what you want to see. Each call is a fresh process: re-create your data in the code.",
        "parameters": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]}}},
    "notes_write": {"type": "function", "function": {
        "name": "notes_write", "description": "Append a note to the notes of this task (mode 'replace' to overwrite).",
        "parameters": {"type": "object", "properties": {"text": {"type": "string"}, "mode": {"type": "string"}},
                       "required": ["text"]}}},
    "notes_read": {"type": "function", "function": {
        "name": "notes_read", "description": "Read the notes of this task.",
        "parameters": {"type": "object", "properties": {}}}},
    "history": {"type": "function", "function": {
        "name": "history", "description": "List the experiments already run in this run (inputs and outputs).",
        "parameters": {"type": "object", "properties": {"last": {"type": "integer"}}}}},
}
AGENT_TOOLS = set(TOOL_SPECS)

NUDGE_TEXT = ("Your last reply contained no <final_law> block. If you need more data, continue with the tools; "
              "otherwise give your final law now, inside <final_law> ... </final_law>.")
FINAL_PROMPT = ("**IMPORTANT:**\nYou have used all your experiment turns. Please submit your final law now using the "
                "<final_law> tag. Besides, remember that the function signature should be {sig}. All other variables "
                "needed to be defined inside the function. No comments are allowed inside the function.")

TOOL_NOTE = ("\n\n**Tools in this session:** the actions above are available as function tools: <run_experiment> is "
             "the tool run_experiment (argument \"experiments\": the same list of input objects){py}. Budget: at most "
             "{exp} experiment calls ({pts} input sets each){pyb}. Submit the law in your final answer inside "
             "<final_law> tags.")


# ---- graph catalog ----------------------------------------------------------------------------------------------
def _pos_int(lo, hi):
    return lambda v: isinstance(v, int) and lo <= v <= hi


CATALOG = {
    "tool": {"task_description": {}, "submit": {},
             "run_experiment": {"from_slot": lambda v: isinstance(v, str), "into": lambda v: isinstance(v, str)},
             "python": {"from_slot": lambda v: isinstance(v, str), "into": lambda v: isinstance(v, str)},
             "notes_read": {"into": lambda v: isinstance(v, str)},
             "notes_write": {"from_slot": lambda v: isinstance(v, str)},
             "history": {"last": _pos_int(1, 50), "into": lambda v: isinstance(v, str)}},
    "skill": {"skill": {"allowed_tools": lambda v: isinstance(v, list) and set(v) <= AGENT_TOOLS,
                        "max_tool_calls": _pos_int(0, MAX_TOOL_CALLS_HARD),
                        "max_experiments": _pos_int(0, B.MAX_TURNS), "max_python": _pos_int(0, B.MAX_TURNS),
                        "output": lambda v: v == "final" or (isinstance(v, str) and v.startswith("slot:")),
                        "temperature": lambda v: isinstance(v, (int, float)) and 0 <= v <= 1.5,
                        "reasoning_effort": lambda v: v in ("low", "medium", "high")}},
    "check": {"has_law": {}, "law_valid": {}, "enough_experiments": {"k": _pos_int(1, B.MAX_TURNS)},
              "all_varied": {"decades": lambda v: isinstance(v, (int, float)) and 0 < v <= 6},
              "own_error_ok": {"max_rmsle": lambda v: isinstance(v, (int, float)) and 0 < v <= 2},
              "budget_left": {"min_experiments": _pos_int(1, B.MAX_TURNS)},
              "model_check": {}},
    "agent_tools": AGENT_TOOLS,
    "placeholders": {"function_signature", "experiments_used", "experiments_left", "history", "notes", "law", "slot"},
    "tool_outputs": {"task_description": ["slot:task"], "run_experiment": ["history"], "python": [],
                     "notes_read": ["notes"], "history": ["history"]},
}

PURPOSE = ("A NewtonBench run: discover a scientific law of a simulated universe by running experiments on an "
           "apparatus (a budget of 10 experiment calls of at most 20 input sets, the benchmark's own budget), "
           "analysing the data, and submitting the law as a Python function in <final_law> tags. The run's score is "
           "s = 1/(1 + RMSLE) of the submitted law on the benchmark's hidden test points (0 if invalid or missing); "
           "it is the only feedback from the evaluator, given after the run.")

BASE_PROMPT = "{slot:task}"


def base_graph(code_assisted: bool = True) -> Graph:
    tools = ["run_experiment", "python", "notes_write", "notes_read", "history"] if code_assisted else \
        ["run_experiment", "notes_write", "notes_read", "history"]
    return Graph("newton_base" + ("" if code_assisted else "_nointerp"), "task",
                 [Node("task", "tool", "task_description", {}),
                  Node("discover", "skill", "skill", {"allowed_tools": tools, "max_tool_calls": MAX_TOOL_CALLS_HARD,
                                                      "output": "final"}, "discover_prompt"),
                  Node("submit", "tool", "submit", {})],
                 [Edge("task", "discover"), Edge("discover", "submit"), Edge("submit", END)],
                 {"discover_prompt": BASE_PROMPT})


def extract_law(text: str):
    if not text:
        return None
    i = text.rfind("<final_law>")
    if i < 0:
        return None
    j = text.find("</final_law>", i)
    if j < 0:
        return None
    law = text[i + len("<final_law>"):j].strip()
    law = re.sub(r"^```(?:python)?\s*|\s*```$", "", law).strip()
    return law or None


def run_python(code: str, timeout: int = PY_TIMEOUT) -> str:
    """A fresh python process (the NewtonBench venv), no network variables, in a temporary directory."""
    env = {k: v for k, v in os.environ.items() if k not in B.KEY_VARS + B.RELAY_VARS}
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "code.py"
        f.write_text(code)
        try:
            r = subprocess.run([sys.executable, "-I", str(f)], capture_output=True, text=True, timeout=timeout,
                               cwd=d, env=env)
            out = (r.stdout or "") + (("\n[stderr]\n" + r.stderr[-3000:]) if r.stderr else "")
        except subprocess.TimeoutExpired:
            out = f"[timeout after {timeout} s]"
    out = out.strip() or "(no output)"
    return out if len(out) <= 8000 else out[:8000] + "\n[... output cut at 8000 characters]"


def evaluate_law(tid: str, law: str | None, eval_seed: int) -> dict:
    if not law:
        return {"rmsle": None, "s": 0.0, "symbolic_equivalent": False, "error": "no law submitted", "seconds": 0.0}
    t0 = time.time()
    env = {k: v for k, v in os.environ.items() if k not in B.KEY_VARS + B.RELAY_VARS}
    try:
        r = subprocess.run([sys.executable, str(ROOT / "newton" / "evalproc.py")], input=json.dumps(
            {"task": tid, "law": law, "seed": eval_seed}), capture_output=True, text=True, timeout=EVAL_TIMEOUT,
            env=env, cwd=str(ROOT))
        line = [x for x in r.stdout.splitlines() if x.startswith("{")][-1]
        out = json.loads(line)
    except (subprocess.TimeoutExpired, IndexError, json.JSONDecodeError) as e:
        out = {"rmsle": None, "symbolic_equivalent": False, "error": f"evaluation failed: {type(e).__name__}"}
    rm = out.get("rmsle")
    ok = rm is not None and isinstance(rm, (int, float)) and math.isfinite(rm)
    out["s"] = 1.0 / (1.0 + rm) if ok else 0.0
    out["seconds"] = round(time.time() - t0, 2)
    return out


def noise_seed(tid: str, seed: int, call: int) -> int:
    """Noise seed of one experiment call: depends only on the task, the run's seed and the call's index."""
    import hashlib
    return int(hashlib.sha256(f"newton-noise:{tid}:{seed}:{call}".encode()).hexdigest()[:8], 16)


def task_eval_seed(tid: str) -> int:
    import hashlib
    return int(hashlib.sha256(f"newton-test-points:{tid}".encode()).hexdigest()[:8], 16)


class Run:
    def __init__(self, graph: Graph, tid: str, seed: int, llm, out_dir: Path, code_assisted: bool = True,
                 noise: float = 0.0, notes: str = "", label: str = "run", final_without_tools: bool = True,
                 tag: str = ""):
        self.g, self.tid, self.seed, self.llm = graph, tid, seed, llm
        self.out = Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.code_assisted, self.noise, self.notes, self.label = code_assisted, noise, notes, label
        self.final_without_tools, self.tag = final_without_tools, tag
        self.state = {"slots": {}}
        self.experiments: list[dict] = []      # {inputs: [...], outputs: [...]}
        self.python_calls: list[str] = []
        self.counts = {"run_experiment": 0, "python": 0, "notes_write": 0, "notes_read": 0, "history": 0}
        self.tool_calls = {"agent": {}, "program": {}}
        self.events: list[dict] = []
        self.empty_replies: list[dict] = []
        self.transcripts: list[dict] = []   # the skill conversations (task text, tool results, replies) for reading failures
        self.model_calls = 0
        self.check_verdicts: dict = {}
        self.tokens = {"prompt": 0, "completion": 0}
        self.lock = threading.Lock()
        self.n_tools = 0

    # ---- tools ----------------------------------------------------------------------------------------------------
    def _count(self, who, name):
        self.tool_calls[who][name] = self.tool_calls[who].get(name, 0) + 1

    def tool(self, name: str, args: dict, who: str) -> str:
        self._count(who, name)
        self.n_tools += 1
        if name == "run_experiment":
            if self.counts["run_experiment"] >= B.MAX_TURNS:
                return f"Experiment budget used up ({B.MAX_TURNS} of {B.MAX_TURNS} calls)."
            exps = args.get("experiments")
            if isinstance(exps, dict):
                exps = [exps]
            if not isinstance(exps, list) or not exps:
                return "Error: give \"experiments\" as a non-empty list of input objects."
            note = ""
            if len(exps) > B.MAX_POINTS:
                exps, note = exps[:B.MAX_POINTS], f"\n(only the first {B.MAX_POINTS} input sets were run)"
            self.counts["run_experiment"] += 1
            try:
                res, text = B.run_experiments(self.tid, exps, self.noise,
                                              noise_seed=noise_seed(self.tid, self.seed, self.counts["run_experiment"]))
            except Exception as e:  # noqa: BLE001 - a malformed request is the agent's error, reported back
                res, text = None, f"[Experiment Results - Error]\n{type(e).__name__}: {str(e)[:300]}"
            self.experiments.append({"inputs": exps, "outputs": res})
            return text + note + f"\n(experiment calls used: {self.counts['run_experiment']} of {B.MAX_TURNS})"
        if name == "python":
            if not self.code_assisted:
                return "Error: the code interpreter is not available in this setting."
            if self.counts["python"] >= B.MAX_TURNS * B.PY_PER_TURN:
                return f"Python budget used up ({B.MAX_TURNS} of {B.MAX_TURNS} calls)."
            code = str(args.get("code", ""))
            self.counts["python"] += 1
            self.python_calls.append(code)
            return run_python(code)
        if name == "notes_write":
            self.counts["notes_write"] += 1
            txt = str(args.get("text", ""))[:4000]
            self.notes = txt if args.get("mode") == "replace" else (self.notes + "\n" + txt).strip()
            self.notes = self.notes[-8000:]
            return "ok"
        if name == "notes_read":
            self.counts["notes_read"] += 1
            return self.notes or "(empty)"
        if name == "history":
            self.counts["history"] += 1
            return self.history_text(int(args.get("last", 50) or 50))
        return f"Error: unknown tool {name!r}"

    def history_text(self, last: int = 50) -> str:
        if not self.experiments:
            return "(no experiments yet)"
        rows = []
        for i, e in enumerate(self.experiments[-last:]):
            rows.append(f"experiment {i + 1}: inputs {json.dumps(e['inputs'])} -> outputs "
                        f"{json.dumps(e['outputs'], default=str)[:3000]}")
        return "\n".join(rows)

    # ---- placeholders, nodes --------------------------------------------------------------------------------------
    def render(self, template: str) -> str:
        ph = {"function_signature": B.function_signature(self.tid), "experiments_used": self.counts["run_experiment"],
              "experiments_left": B.MAX_TURNS - self.counts["run_experiment"], "history": self.history_text(),
              "notes": self.notes or "(empty)", "law": self.state.get("law") or "(none yet)"}
        slots = self.state["slots"]

        def sub(m):
            k = m.group(1)
            if k.startswith("slot:"):
                return str(slots.get(k[5:], "(empty)"))
            return str(ph.get(k, m.group(0)))
        return PLACEHOLDER.sub(sub, template)

    def task_text(self) -> str:
        sig = B.function_signature(self.tid)
        py = ("; <python> is the tool python (argument \"code\")" if self.code_assisted else "")
        pyb = (f" and at most {B.MAX_TURNS} python calls" if self.code_assisted else "")
        return B.task_prompt(self.tid, code_assisted=self.code_assisted, noise=self.noise) + TOOL_NOTE.format(
            py=py, exp=B.MAX_TURNS, pts=B.MAX_POINTS, pyb=pyb) + f"\nFunction signature: {sig}"

    def impl(self, node, _state):
        p = node.params
        if node.type == "tool":
            if node.impl == "task_description":
                self._count("program", "task_description")
                self.state["slots"]["task"] = self.task_text()
                return None
            if node.impl == "submit":
                self._count("program", "submit")
                return None                          # evaluated after the pass (run())
            if self.n_tools >= MAX_TOOL_CALLS_HARD:
                self.state["slots"][p.get("into") or node.impl] = "skipped: tool-call limit of the run reached"
                return None
            args = {k: v for k, v in p.items() if k not in ("into", "from_slot")}
            if p.get("from_slot"):
                raw = self.state["slots"].get(p["from_slot"], "")
                if node.impl == "run_experiment":
                    try:
                        args["experiments"] = json.loads(re.search(r"\[.*\]", raw, re.S).group(0))
                    except (AttributeError, json.JSONDecodeError):
                        args["experiments"] = []
                elif node.impl == "python":
                    m = re.search(r"```(?:python)?\s*(.*?)```", raw, re.S)
                    args["code"] = m.group(1) if m else raw
                else:
                    args["text"] = raw
            self.state["slots"][p.get("into") or node.impl] = self.tool(node.impl, args, "program")
            return None
        if node.type == "skill":
            return self.run_skill(node)
        if node.type == "check":
            v = self.run_check(node)
            if node.id not in self.g.frozen_nodes:
                self.check_verdicts.setdefault(node.id, []).append(v)
            return v
        return None

    def _chat(self, node, msgs, tools, tool_choice="auto"):
        p = node.params
        r = self.llm.chat(msgs, tools=tools, seed=self.seed + 7919 * self.model_calls, role=f"skill:{node.id}",
                          temperature=p.get("temperature"), reasoning_effort=p.get("reasoning_effort"),
                          tag=f"{self.tag}:{self.label}", tool_choice=tool_choice)
        self.model_calls += 1
        u = r.get("usage") or {}
        self.tokens["prompt"] += u.get("prompt_tokens") or 0
        self.tokens["completion"] += u.get("completion_tokens") or 0
        return r

    def run_skill(self, node):
        p = node.params
        allowed = [t for t in p.get("allowed_tools", []) if t in AGENT_TOOLS and (t != "python" or self.code_assisted)]
        max_calls = min(int(p.get("max_tool_calls", 0) or 0), MAX_TOOL_CALLS_HARD - self.n_tools)
        max_exp = int(p.get("max_experiments", B.MAX_TURNS))
        max_py = int(p.get("max_python", B.MAX_TURNS))
        msgs = [{"role": "system", "content": SKILL_SYSTEM},
                {"role": "user", "content": self.render(self.g.prompts[node.prompt])}]
        specs = [TOOL_SPECS[t] for t in allowed]
        tools = specs if specs and max_calls > 0 else None
        used, exp0, py0 = 0, self.counts["run_experiment"], self.counts["python"]
        final, final_mode = "", "no_tools_needed"
        nudges = 0
        for _ in range(MAX_TOOL_CALLS_HARD + 2 + NUDGES):
            try:
                r = self._chat(node, msgs, tools)
            except RuntimeError as e:
                if "(400)" not in str(e):
                    raise
                for m in msgs[:-1]:
                    if m.get("role") == "tool":
                        m["content"] = "[tool result removed to fit the context window]"
                tools = None
                break
            if not r["tool_calls"] or tools is None:
                final, final_mode = r["content"], "answered"
                # Fix 2026-12-28: in the first pre-check 139 of 143 runs ended with an EMPTY reply (no tool call, no
                # text) and so no law. A reply without a law ends a "final" skill only after NUDGES reminders; then
                # the M6 final request follows. The reminder adds no information about the task.
                if p.get("output", "final") == "final" and not extract_law(final) and tools is not None:
                    self.empty_replies.append({"node": node.id, "content_chars": len(final or ""),
                                               "reasoning_tail": (r.get("reasoning") or "")[-400:]})
                    if nudges < NUDGES:
                        nudges += 1
                        msgs.append({"role": "assistant", "content": final or ""})
                        msgs.append({"role": "user", "content": NUDGE_TEXT})
                        continue
                    final_mode = "no_law_after_nudges"
                break
            # Fix 2027-01-02: a tool call whose arguments are not valid JSON was echoed back verbatim, and SGLang then
            # rejected the whole next request (HTTP 400), which ended the run. The echo now carries the arguments
            # re-serialised ("{}" if they could not be parsed) and the tool result tells the model what went wrong.
            parsed, echo = [], []
            for tc in r["tool_calls"]:
                raw_args = tc.get("function", {}).get("arguments") or "{}"
                try:
                    a = json.loads(raw_args)
                    bad = None
                except json.JSONDecodeError as e:
                    a, bad = {}, str(e)
                parsed.append((tc, a, bad))
                echo.append({**tc, "function": {**tc.get("function", {}), "arguments": json.dumps(a)}})
            msgs.append({"role": "assistant", "content": r["content"] or None, "tool_calls": echo})
            for tc, args, bad in parsed:
                name = tc.get("function", {}).get("name", "")
                if bad is not None:
                    self.events.append({"node": node.id, "event": "invalid_tool_arguments", "tool": name})
                    msgs.append({"role": "tool", "tool_call_id": tc.get("id", ""),
                                 "content": f"Error: the arguments of this {name} call were not valid JSON ({bad}); "
                                            "the call was not run."})
                    continue
                if isinstance(args, list) and name == "run_experiment":   # the model passed the list itself
                    args = {"experiments": args}
                elif not isinstance(args, dict):
                    args = {}
                if used >= max_calls:
                    res = "Tool-call budget of this step is used up. Give your final answer now."
                elif name not in allowed:
                    res = f"Error: tool {name!r} is not available here."
                elif name == "run_experiment" and self.counts["run_experiment"] - exp0 >= max_exp:
                    res = f"Experiment budget of this step is used up ({max_exp})."
                elif name == "python" and self.counts["python"] - py0 >= max_py:
                    res = f"Python budget of this step is used up ({max_py})."
                else:
                    used += 1
                    res = self.tool(name, args, "agent")
                msgs.append({"role": "tool", "tool_call_id": tc.get("id", ""), "content": str(res)[:20000]})
            exp_out = self.counts["run_experiment"] >= B.MAX_TURNS or self.counts["run_experiment"] - exp0 >= max_exp
            if used >= max_calls or exp_out:
                tools = None
                break
        if final_mode != "answered":
            # M6: the final answer is requested with tools disabled
            out = p.get("output", "final")
            ask = (FINAL_PROMPT.format(sig=B.function_signature(self.tid)) if out == "final"
                   else "Your tool budget for this step is used up. Give your final answer now.")
            msgs.append({"role": "user", "content": ask})
            if self.final_without_tools and specs:
                r = self._chat(node, msgs, specs, tool_choice="none")
                final, final_mode = r["content"], "tools_disabled"
                if out == "final" and not extract_law(final):
                    msgs.append({"role": "assistant", "content": r["content"] or ""})
                    msgs.append({"role": "user", "content": "Answer now in text with the <final_law> block; no tool "
                                                            "calls are possible."})
                    r = self._chat(node, msgs, None)
                    final, final_mode = r["content"], "tools_disabled_retry"
            else:
                r = self._chat(node, msgs, None)
                final, final_mode = r["content"], "no_tools"
        self.events.append({"node": node.id, "tool_calls": used, "final_mode": final_mode})
        self.transcripts.append({"node": node.id, "messages": msgs, "final": final})
        out = p.get("output", "final")
        if out == "final":
            self.state["final_text"] = final
            self.state["law"] = extract_law(final)
        else:
            self.state["slots"][out.split(":", 1)[-1]] = (final or "").strip()
        return None

    def run_check(self, node) -> str:
        p, st = node.params, self.state
        if node.impl == "has_law":
            return "yes" if st.get("law") else "no"
        if node.impl == "law_valid":
            return "yes" if own_data_check(self.tid, st.get("law"), self.experiments)["valid"] else "no"
        if node.impl == "enough_experiments":
            return "yes" if self.counts["run_experiment"] >= int(p.get("k", FEW_EXPERIMENTS)) else "no"
        if node.impl == "all_varied":
            return "no" if narrow_vars(self.tid, self.experiments, float(p.get("decades", NARROW_DECADES))) else "yes"
        if node.impl == "own_error_ok":
            e = own_data_check(self.tid, st.get("law"), self.experiments)["rmsle"]
            return "yes" if e is not None and e <= float(p.get("max_rmsle", OWN_ERR_HIGH)) else "no"
        if node.impl == "budget_left":
            return "yes" if B.MAX_TURNS - self.counts["run_experiment"] >= int(p.get("min_experiments", 1)) else "no"
        if node.impl == "model_check":
            msgs = [{"role": "user", "content": self.render(self.g.prompts[node.prompt])
                     + "\n\nAnswer YES or NO on the last line."}]
            r = self._chat(node, msgs, None)
            last = (r["content"] or "").strip().upper().split("\n")[-1]
            return "yes" if "YES" in last else "no"
        return "no"

    # ---- run --------------------------------------------------------------------------------------------------------
    def run(self, eval_seed: int | None = None) -> dict:
        t0 = time.time()
        trace = []
        end = run_pass(self.g, self.state, self.impl, trace=trace)
        law = self.state.get("law")
        ev = evaluate_law(self.tid, law, task_eval_seed(self.tid) if eval_seed is None else eval_seed)
        own = own_data_check(self.tid, law, self.experiments)
        cats = run_symptoms(self)
        rec = {"task": self.tid, "label": self.label, "seed": self.seed, "code_assisted": self.code_assisted,
               "s": ev["s"], "rmsle": ev.get("rmsle"), "symbolic_equivalent": ev.get("symbolic_equivalent"),
               "symbolic_msg": ev.get("symbolic_msg"), "eval_error": ev.get("error"), "law": law,
               "submitted": law is not None, "own_rmsle": own["rmsle"], "own_valid": own["valid"],
               "categories": cats, "experiments_used": self.counts["run_experiment"],
               "input_sets": sum(len(e["inputs"]) for e in self.experiments), "python_calls": self.counts["python"],
               "tool_calls": self.tool_calls, "tokens": dict(self.tokens), "model_calls": self.model_calls,
               "events": self.events, "empty_replies": self.empty_replies, "pass_end": end, "trace": trace, "wall_s": round(time.time() - t0, 1),
               "eval_s": ev.get("seconds"), "check_verdicts": self.check_verdicts}
        with self.lock, open(self.out / "runs.jsonl", "a") as f:
            f.write(json.dumps(rec, default=str) + "\n")
        with open(self.out / f"{self.label}_final.txt", "w") as f:
            f.write(self.state.get("final_text") or "")
        with open(self.out / f"{self.label}_experiments.json", "w") as f:
            json.dump({"experiments": self.experiments, "python": self.python_calls}, f, default=str)
        with open(self.out / f"{self.label}_transcript.json", "w") as f:
            json.dump(self.transcripts, f, default=str)
        return rec


# ---- symptoms (own logs and own data only) -------------------------------------------------------------------------
def _num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def own_points(tid: str, experiments: list) -> list[tuple]:
    """(inputs dict, scalar output) for every measured point whose output is a single number."""
    names = B.input_names(tid)
    pts = []
    for e in experiments:
        outs = e.get("outputs")
        if not isinstance(outs, list):
            continue
        for inp, out in zip(e["inputs"], outs):
            if isinstance(inp, dict) and _num(out) and all(_num(inp.get(n)) for n in names):
                pts.append(({n: float(inp[n]) for n in names}, float(out)))
    return pts


def own_data_check(tid: str, law: str | None, experiments: list) -> dict:
    """Run the submitted law on the agent's own input points (never the test points). valid: compiles and gives finite
    numbers on all own inputs (or on a probe input if there are none); rmsle: against the agent's own scalar
    measurements (None if there are none)."""
    if not law:
        return {"valid": False, "rmsle": None}
    names = B.input_names(tid)
    code = ("import json, math, sys\nimport numpy as np\n" + law +
            "\npts = json.loads(sys.stdin.read())\nout = []\nfor p in pts:\n    try:\n"
            "        v = float(discovered_law(*[p[n] for n in " + json.dumps(names) + "]))\n"
            "    except Exception:\n        v = None\n    out.append(v)\nprint(json.dumps(out))\n")
    pts = own_points(tid, experiments)
    inputs = [p for p, _ in pts]
    if not inputs:
        inputs = [dict(e) for ex in experiments for e in ex.get("inputs", []) if isinstance(e, dict)
                  and all(_num(e.get(n)) for n in names)][:50] or [{n: 1.0 for n in names}]
    env = {k: v for k, v in os.environ.items() if k not in B.KEY_VARS + B.RELAY_VARS}
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "law.py"
        f.write_text(code)
        try:
            r = subprocess.run([sys.executable, "-I", str(f)], input=json.dumps(inputs), capture_output=True,
                               text=True, timeout=60, cwd=d, env=env)
            vals = json.loads(r.stdout.strip().splitlines()[-1])
        except (subprocess.TimeoutExpired, IndexError, json.JSONDecodeError):
            return {"valid": False, "rmsle": None}
    valid = bool(vals) and all(v is not None and math.isfinite(v) for v in vals)
    rm = None
    if pts and valid:
        ys = [y for _, y in pts]
        rm = math.sqrt(sum((math.log1p(abs(p)) - math.log1p(abs(y))) ** 2 for p, y in zip(vals, ys)) / len(ys))
    return {"valid": valid, "rmsle": rm}


def narrow_vars(tid: str, experiments: list, decades: float = NARROW_DECADES) -> list[str]:
    names = B.input_names(tid)
    vals = {n: [float(i[n]) for e in experiments for i in e.get("inputs", []) if isinstance(i, dict) and _num(i.get(n))]
            for n in names}
    bad = []
    for n, v in vals.items():
        if len(set(v)) <= 1:
            bad.append(n)
        elif min(v) > 0 and math.log10(max(v) / min(v)) < decades:
            bad.append(n)
    return bad


def not_isolated(tid: str, experiments: list) -> list[str]:
    names = B.input_names(tid)
    inputs = [i for e in experiments for i in e.get("inputs", []) if isinstance(i, dict)]
    bad = []
    for n in names:
        others = [m for m in names if m != n]
        seen = {}
        ok = False
        for i in inputs:
            # values compared as text: an input value may be a list (fix 2026-12-31: 3 pre-check runs crashed here)
            key = tuple(repr(i.get(m)) for m in others) + tuple(sorted((k, repr(v)) for k, v in i.items()
                                                                       if k not in names))
            seen.setdefault(key, set()).add(repr(i.get(n)))
            if len(seen[key]) >= 2:
                ok = True
                break
        if not ok:
            bad.append(n)
    return bad


def run_symptoms(run: Run) -> list[str]:
    law = run.state.get("law")
    cats = []
    own = own_data_check(run.tid, law, run.experiments)
    if law is None:
        cats.append("no_submission")
    if law is not None and not own["valid"]:
        cats.append("invalid_expression")
    if run.counts["run_experiment"] < FEW_EXPERIMENTS:
        cats.append("few_experiments")
    if run.experiments and narrow_vars(run.tid, run.experiments):
        cats.append("narrow_variable")
    if run.experiments and len(B.input_names(run.tid)) > 1 and not_isolated(run.tid, run.experiments):
        cats.append("confound_not_isolated")
    if own["rmsle"] is not None and own["rmsle"] > OWN_ERR_HIGH:
        cats.append("own_error_high")
    if run.code_assisted and sum(bool(FIT_RE.search(c)) for c in run.python_calls) < 2:
        cats.append("single_hypothesis")
    return cats


def is_flat(values: list) -> bool:
    v = [x for x in values if x is not None]
    if len(v) < 3:
        return False
    k = max(2, len(v) // 3)
    tail = v[-k:]
    lo, hi = min(tail), max(tail)
    return hi - lo <= 0.01 * max(abs(hi), abs(lo), 1e-12)
