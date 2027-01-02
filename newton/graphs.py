"""Hand-written reference graph H for NewtonBench (user instruction 2027-01-01), written and frozen before any growth
result exists:

  task description -> plan (no tools: one law variable at a time, repeated measurements) -> measure (run the plan,
  repeats; at most 7 experiment calls) -> fit (python only: at least two functional forms, compare on own data)
  -> verify (fresh experiments at new points, at most 3 calls; keep or revise the law) -> submit.

Budget stays the benchmark's: 7 + 3 = 10 experiment calls, at most 2 + 5 + 3 = 10 python calls.
"""
from __future__ import annotations

from sagraph.graph import END, Edge, Graph, Node

PLAN = """{slot:task}

Step 1 of 4 (planning only; you cannot run anything in this step).
Write an experiment plan for discovering the law {function_signature}:
- Vary ONE input at a time over a wide range (at least 5 values, spanning orders of magnitude where the variable is
  positive), holding all other inputs fixed at a reference setting; do this for every input.
- Repeat every setting at least twice so that the measurement noise can be estimated.
- Fit the budget: at most 7 experiment calls of at most 20 input sets each in the next step; keep 3 calls for a
  later check on fresh points.
Reply with the plan as a numbered list of experiment calls, each with its input sets."""

MEASURE = """{slot:task}

Step 2 of 4 (measurement). Your plan:
{slot:plan}

Run the plan with run_experiment (at most 7 calls in this step). Repeat each setting at least twice. You may use
python to look at the data. When done, reply with a short summary of the data: for every input, how the output
changed when only that input was varied, and the size of the noise from the repeats."""

FIT = """{slot:task}

Step 3 of 4 (fitting; no new experiments in this step). Your data summary:
{slot:data}

All experiments so far:
{history}

With python, fit at least TWO different functional forms for {function_signature} (for example different power laws,
an exponential, a product with an extra factor) and compare their error on the data above. Reply with the two or more
forms tried, their errors, and the form you choose with its fitted constants."""

VERIFY = """{slot:task}

Step 4 of 4 (verification). Your fits:
{slot:fits}

All experiments so far:
{history}

Test the chosen law on FRESH input settings not measured before (at most 3 experiment calls; {experiments_left}
left in total): predict the outputs first, then run the experiments and compare. If the law fails, revise it with
python on all the data. Then submit the final law as a Python function {function_signature} inside
<final_law> ... </final_law>."""


def hand_graph() -> Graph:
    tools_m = ["run_experiment", "python", "notes_write"]
    return Graph("newton_H", "task", [
        Node("task", "tool", "task_description", {}, note="task text"),
        Node("plan", "skill", "skill", {"allowed_tools": [], "max_tool_calls": 0, "output": "slot:plan"}, "plan_prompt",
             note="plan one-variable-at-a-time sweeps with repeats"),
        Node("measure", "skill", "skill", {"allowed_tools": tools_m, "max_tool_calls": 12, "max_experiments": 7,
                                           "max_python": 2, "output": "slot:data"}, "measure_prompt",
             note="run the plan, repeated measurements"),
        Node("fit", "skill", "skill", {"allowed_tools": ["python"], "max_tool_calls": 5, "max_experiments": 0,
                                       "max_python": 5, "output": "slot:fits"}, "fit_prompt",
             note="fit at least two functional forms"),
        Node("verify", "skill", "skill", {"allowed_tools": ["run_experiment", "python"], "max_tool_calls": 8,
                                          "max_experiments": 3, "max_python": 3, "output": "final"}, "verify_prompt",
             note="check the chosen law on fresh experiments, then submit"),
        Node("submit", "tool", "submit", {}),
    ], [Edge("task", "plan"), Edge("plan", "measure"), Edge("measure", "fit"), Edge("fit", "verify"),
        Edge("verify", "submit"), Edge("submit", END)],
        {"plan_prompt": PLAN, "measure_prompt": MEASURE, "fit_prompt": FIT, "verify_prompt": VERIFY})
