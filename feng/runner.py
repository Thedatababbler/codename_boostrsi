"""Frontier-Eng search runs (user plan 2026-12-03, Parts 2 and 3): B_chain, B_indep, H_share with gpt-oss-120b.

Budget: 100 evaluator calls per run (the starting solution's evaluation at the run start is not counted, as in the
benchmark's OpenEvolve integration, where `iterations` excludes the initial program).

What the model sees (only what the benchmark's protocol gives an agent, as the user specified for each method):
- the task: the benchmark's agent context (constraints + agent_files, from the evaluator's own artifacts);
- the current best candidate (full file) with its score;
- the last 3 attempts of this chain: full file, feasible yes/no, score (infeasible: "infeasible", no score);
- H_share only, at the first step of every 5-evaluation block after the first: the best candidate and score of the
  other chains (the single best of the other three), with the choice to continue from it or from the chain's own best;
  chains 0-1 are told to make bold structural changes, chains 2-3 to refine.
No evaluator logs, error messages or reference solutions are shown.
The model returns a full new candidate in a fenced code block; the last fenced block is taken. A reply without a code
block uses one step of the budget and counts as an infeasible candidate (no evaluator call is made for it).

Methods
- B_chain: one chain of 100 steps.
- B_indep: 4 independent chains x 25 steps; the run's best is the best over the chains.
- H_share: 4 chains x 25 steps in lockstep blocks of 5 evaluations; sharing as above.

Per run: steps.jsonl (one line per step: chain, step, feasible, score, tokens, seconds, candidate hash), result.json
(start, best feasible score, curve of best-so-far at every evaluation, tokens, wall time). Candidates are saved.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import threading
import time
from pathlib import Path

from feng import bench
from feng.llm import LLM, SAMPLING

LANG = {".py": "python", ".c": "c", ".cpp": "cpp", ".cc": "cpp", ".h": "c", ".m": "matlab", ".txt": "text",
        ".json": "json", ".yaml": "yaml"}
SYSTEM = ("You are an expert engineer improving a candidate solution for an engineering optimization benchmark task. "
          "The candidate is a single file that the task's evaluator runs and scores; higher score is better and only "
          "feasible candidates count. Reply with the complete new file in one fenced code block.")
STYLE = {"bold": "Your role in this search: make bold structural changes (a different algorithm or formulation), "
                 "not small parameter tweaks.",
         "refine": "Your role in this search: refine - make careful incremental improvements to the best candidate."}


def fence(code: str, lang: str) -> str:
    return f"```{lang}\n{code}\n```"


def extract_code(text: str) -> str | None:
    blocks = re.findall(r"```[^\n`]*\n(.*?)```", text, flags=re.S)
    return blocks[-1] if blocks else None


class Run:
    def __init__(self, task: dict, method: str, seed: int, out: Path, llm: LLM, eval_sem: threading.Semaphore,
                 budget: int = 100):
        self.t, self.method, self.seed, self.out, self.llm, self.sem, self.budget = task, method, seed, out, llm, \
            eval_sem, budget
        self.out.mkdir(parents=True, exist_ok=True)
        (self.out / "cands").mkdir(exist_ok=True)
        self.lock = threading.Lock()
        self.n_eval = 0               # budget steps used (evaluations + replies without code)
        self.curve = []               # best feasible score so far after each budget step
        self.best = None              # (score, code) over the run
        self.tokens = [0, 0]
        self.infeasible = 0
        self.reasons = {}
        self.log = open(self.out / "steps.jsonl", "a")

    # -- evaluation -------------------------------------------------------------------------------------------------
    def evaluate(self, code: str, tag: str) -> dict:
        p = self.out / "cands" / f"{tag}{self.suffix}"
        p.write_text(code)
        with self.sem:
            r = bench.evaluate(self.t, p)
        return r

    def start(self):
        spec = bench.spec_of(self.t)
        self.suffix = Path(spec.initial_program_rel).suffix or ".txt"
        self.lang = LANG.get(self.suffix, "")
        self.rel = spec.candidate_destination_rel or spec.initial_program_rel
        code = spec.initial_program_path.read_text()
        r = self.evaluate(code, "start")
        self.context = bench.agent_context(r["artifacts"])
        m = r["metrics"]
        assert bench.feasible(m), f"starting solution infeasible: {self.t['id']}"
        self.start_score = bench.score(m)
        self.start_code = code
        self.start_seconds = r["seconds"]

    def record(self, chain: int, step: int, code: str | None, r: dict | None, usage: dict, llm_s: float, note=""):
        feas = bool(r and bench.feasible(r["metrics"]))
        sc = bench.score(r["metrics"]) if feas else None
        with self.lock:
            self.n_eval += 1
            self.tokens[0] += usage.get("prompt_tokens", 0)
            self.tokens[1] += usage.get("completion_tokens", 0)
            if not feas:
                self.infeasible += 1
            if feas and (self.best is None or sc > self.best[0]):
                self.best = (sc, code)
            self.curve.append(self.best[0] if self.best else None)
            m = r["metrics"] if r else None
            reason = bench.infeasible_reason(m, note)
            self.reasons[reason or "feasible"] = self.reasons.get(reason or "feasible", 0) + 1
            err = str((r or {}).get("artifacts", {}).get("error_message") or "")[:300]
            self.log.write(json.dumps({"chain": chain, "step": step, "n_eval": self.n_eval, "feasible": feas,
                                       "score": sc, "reason": reason, "error": err,
                                       "valid": m.get("valid") if m else None,
                                       "timeout": m.get("timeout") if m else None,
                                       "returncode": m.get("benchmark_returncode") if m else None,
                                       "usage": usage, "llm_s": round(llm_s, 1),
                                       "eval_s": round(r["seconds"], 1) if r else None,
                                       "hash": hashlib.sha1((code or "").encode()).hexdigest()[:12],
                                       "note": note}) + "\n")
            self.log.flush()
        return feas, sc

    # -- one chain step -----------------------------------------------------------------------------------------------
    def prompt(self, own_best, attempts, role=None, shared=None) -> list[dict]:
        u = [f"# Task\n{self.context}",
             f"# Candidate file\nThe candidate is the file `{self.rel}`.",
             f"# Current best candidate (score {own_best[0]!r})\n{fence(own_best[1], self.lang)}"]
        if shared is not None:
            u.append(f"# Best candidate of the other search chains (score {shared[0]!r})\n{fence(shared[1], self.lang)}\n"
                     "You may continue from this candidate or from your own current best.")
        if attempts:
            lines = ["# Last attempts (oldest first)"]
            for i, (code, feas, sc) in enumerate(attempts):
                s = f"feasible, score {sc!r}" if feas else "infeasible"
                lines.append(f"## Attempt {i + 1}: {s}\n{fence(code or '(no code returned)', self.lang)}")
            u.append("\n\n".join(lines))
        if role:
            u.append(STYLE[role])
        u.append(f"Propose a complete new version of `{self.rel}` that scores higher. "
                 f"Return the full file in one fenced code block.")
        return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "\n\n".join(u)}]

    def step(self, chain: int, k: int, state: dict, role=None, shared=None):
        rnd = random.Random(f"{self.seed}-{chain}-{k}")
        msgs = self.prompt(state["best"], state["attempts"][-3:], role, shared)
        t0 = time.time()
        try:
            resp = self.llm.chat(msgs, seed=rnd.randrange(2**31))
        except Exception as e:  # noqa: BLE001 - recorded, uses the step
            self.record(chain, k, None, None, {}, time.time() - t0, note=f"llm_error {e}")
            state["attempts"].append((None, False, None))
            return
        code = extract_code(resp["content"])
        if code is None:
            self.record(chain, k, None, None, resp["usage"], resp["seconds"], note=f"no_code:{resp['finish_reason']}")
            state["attempts"].append((None, False, None))
            return
        r = self.evaluate(code, f"c{chain}_s{k:03d}")
        feas, sc = self.record(chain, k, code, r, resp["usage"], resp["seconds"])
        state["attempts"].append((code, feas, sc))
        if feas and sc > state["best"][0]:
            state["best"] = (sc, code)

    # -- methods ----------------------------------------------------------------------------------------------------
    def run(self):
        t0 = time.time()
        self.start()
        n_chains = 1 if self.method == "B_chain" else 4
        per = self.budget // n_chains
        states = [{"best": (self.start_score, self.start_code), "attempts": []} for _ in range(n_chains)]
        if self.method in ("B_chain", "B_indep"):
            ths = [threading.Thread(target=lambda c=c: [self.step(c, k, states[c]) for k in range(per)])
                   for c in range(n_chains)]
            [th.start() for th in ths]
            [th.join() for th in ths]
        elif self.method == "H_share":
            roles = ["bold", "bold", "refine", "refine"]
            for block in range(per // 5):
                snap = [s["best"] for s in states]
                ths = []
                for c in range(4):
                    shared = None
                    if block > 0:
                        others = [snap[o] for o in range(4) if o != c]
                        shared = max(others, key=lambda x: x[0])

                    def go(c=c, shared=shared, block=block):
                        for j in range(5):
                            self.step(c, block * 5 + j, states[c], roles[c], shared if j == 0 else None)
                    ths.append(threading.Thread(target=go))
                [th.start() for th in ths]
                [th.join() for th in ths]
        else:
            raise ValueError(self.method)
        res = {"task": self.t["id"], "method": self.method, "seed": self.seed, "start": self.start_score,
               "best": self.best[0] if self.best else None, "n_eval": self.n_eval, "infeasible": self.infeasible,
               "tokens": {"prompt": self.tokens[0], "completion": self.tokens[1]},
               "wall_s": time.time() - t0, "curve": self.curve, "sampling": SAMPLING, "reasons": self.reasons,
               "start_eval_s": self.start_seconds}
        (self.out / "result.json").write_text(json.dumps(res, indent=1))
        if self.best:
            (self.out / f"best{self.suffix}").write_text(self.best[1])
        return res
