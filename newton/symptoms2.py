"""Symptom definitions for the complex system with noise (H2), proposed after pre-check 2 (2027-01-01).

Computed only from our own logs of a run: the ordered tool calls in the transcript, the agent's experiments (inputs
and outputs) and its python code, and the submitted law checked on the agent's OWN measurements. Nothing here sees
the ground-truth law or the benchmark's test points.

Candidates (each returns True when the symptom is present):
  no_submission, invalid_expression, own_error_high      kept from pre-check 1/2 (newton.agent.run_symptoms)
  no_fresh_check      no run_experiment call after the last fitting python call (the chosen law was never tested on
                      new measurements)
  no_repeats          no input set was measured twice in the run (noise never estimated)
  few_forms           fewer than 2 distinct functional forms fitted: distinct model definitions (def / lambda with a
                      fitting call, or expressions passed to curve_fit) across all python code
  no_one_at_a_time    some apparatus input never took >= 3 distinct values while all other inputs were held fixed
  early_submit        submitted with 5 or more experiment calls of the budget unused
  few_points          fewer than 10 input sets measured in total
"""
from __future__ import annotations

import json
import re
from pathlib import Path

FIT_RE = re.compile(r"curve_fit|polyfit|lstsq|least_squares|minimize|linregress|fit\(", re.I)
DEF_RE = re.compile(r"def\s+(\w+)\s*\(([^)]*)\)\s*:\s*\n((?:[ \t]+.*\n?){1,6})")
LAMBDA_RE = re.compile(r"lambda\s+[^:]+:\s*([^\n,)]+(?:\([^)]*\))?[^\n,]*)")
BUDGET = 10


def _norm_expr(s: str) -> str:
    s = re.sub(r"\s+", "", s)
    s = re.sub(r"\b[a-zA-Z_]\w*\b", lambda m: m.group(0) if m.group(0) in ("np", "math", "exp", "log", "sqrt", "sin",
                                                                              "cos", "tan", "pi") else "v", s)
    return re.sub(r"\d+(\.\d+)?(e-?\d+)?", "c", s)


def tool_sequence(transcript: list) -> list[tuple[str, str]]:
    """(tool name, arguments json) in call order, over all nodes of the run."""
    seq = []
    for node in transcript:
        for m in node.get("messages", []):
            for c in m.get("tool_calls") or []:
                f = c.get("function") or {}
                seq.append((f.get("name"), f.get("arguments") or ""))
    return seq


def fitted_forms(codes: list[str]) -> set:
    forms = set()
    for code in codes:
        if not FIT_RE.search(code):
            continue
        for _, _, body in DEF_RE.findall(code + "\n"):
            ret = re.findall(r"return\s+(.+)", body)
            if ret:
                forms.add(_norm_expr(ret[0]))
        for ex in LAMBDA_RE.findall(code):
            forms.add(_norm_expr(ex))
    return forms


def one_at_a_time_missing(experiments: list, min_values: int = 3) -> list[str]:
    inputs = [i for e in experiments for i in e.get("inputs", []) if isinstance(i, dict)]
    if not inputs:
        return []
    names = sorted({k for i in inputs for k in i})
    missing = []
    for n in names:
        groups = {}
        for i in inputs:
            key = tuple(repr(i.get(m)) for m in names if m != n)
            groups.setdefault(key, set()).add(repr(i.get(n)))
        if max(len(v) for v in groups.values()) < min_values:
            missing.append(n)
    return missing


def symptoms(rec: dict, transcript: list, experiments: list, python_codes: list[str]) -> dict:
    seq = tool_sequence(transcript)
    fit_idx = [k for k, (name, args) in enumerate(seq) if name == "python" and FIT_RE.search(args)]
    exp_idx = [k for k, (name, _) in enumerate(seq) if name == "run_experiment"]
    inputs = [json.dumps(i, sort_keys=True) for e in experiments for i in e.get("inputs", []) if isinstance(i, dict)]
    cats = set(rec.get("categories") or [])
    submitted = rec.get("submitted")
    return {
        "no_submission": not submitted,
        "invalid_expression": "invalid_expression" in cats,
        "own_error_high": "own_error_high" in cats,
        "no_fresh_check": bool(fit_idx) and not any(k > fit_idx[-1] for k in exp_idx),
        "no_repeats": len(inputs) == len(set(inputs)),
        "few_forms": len(fitted_forms(python_codes)) < 2,
        "no_one_at_a_time": bool(one_at_a_time_missing(experiments)),
        "early_submit": bool(submitted) and rec.get("experiments_used", 0) <= BUDGET - 5,
        "few_points": len(inputs) < 10,
    }


def run_dir_symptoms(d: Path) -> list[dict]:
    out = []
    for line in open(d / "runs.jsonl"):
        rec = json.loads(line)
        lab = rec["label"]
        tr = json.load(open(d / f"{lab}_transcript.json"))
        ex = json.load(open(d / f"{lab}_experiments.json"))
        out.append({"label": lab, "task": rec["task"], "s": rec["s"],
                    "symptoms": symptoms(rec, tr, ex.get("experiments", []), ex.get("python", []))})
    return out
