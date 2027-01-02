"""NewtonBench adapter for the shared round loop (sagraph.rounds.grow), user instruction 2027-01-01 (stages 1 and 2).

Condition H2: complex_system, noise 1e-4, medium + hard laws, code interpreter, the benchmark's budget. Agent:
Qwen3.5-27B (newton.llm_config); planner and failure classifier: gpt-6-luna through the relay (newton.relay).

Runs: every run is one graph run FROM SCRATCH on one task with one seed (the comparison rule N11). Runs are stored by
(graph hash, task, seed): an unchanged graph on the same task and seed is taken from the store, never run twice.

Diagnosis (per round): symptoms of the current graph's runs on the growth tasks, computed by code from our own logs
(newton.symptoms2: the ones usable after the pre-check-2 test) plus categories the planner proposes (detected by the
classifier, gpt-6-luna, from the run's own log - never the test points or the law). A symptom's share = sum over tasks
of (task weight x fraction of the task's runs showing it). Task weight w = 1/(0.1 + s_task) capped at 5x the mean
(sagraph.weights.task_weights); single-task problems weight 1.

Selection, stage 1 (task set): the eligible candidate (not voided) with the highest weighted mean s on train,
provided it exceeds the control's weighted mean by at least 1% of the control's; then the heldout gate: that
candidate and the control on all heldout tasks x the same seeds; accepted iff the unweighted mean difference is > 0
and its one-sided p20 (task bootstrap, 20,000 resamples) is > 0.
Selection, stage 2 (one task): the eligible candidate with the highest mean s, provided it exceeds the control's mean
by at least 1%; then it must also beat the control on 3 NEW seeds (confirmation) to be accepted.
Voiding: a NEW check node (not frozen) that gave the same verdict on every use across the arm's whole trial, with at
least 30 uses, voids its candidate for the round.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import statistics as stt
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from sagraph.graph import Graph
from sagraph.weights import task_weights

from newton import agent as A
from newton import bench as B
from newton import symptoms2 as S2

NOISE = 0.0001
VOID_USES = 30
FAIL_S = 0.5                       # a run "failed" (for examples and the classifier) if s < 0.5

# usable symptoms after the pre-check-2 test (failed vs successful runs, docs/newton_results/symptoms2_table.md)
CATEGORIES = ["own_error_high", "no_fresh_check", "no_submission", "invalid_expression", "few_points"]
CATEGORY_DESC = {
    "own_error_high": "the submitted law has a high error (RMSLE > 0.05) on the agent's own scalar measurements",
    "no_fresh_check": "the chosen law was never tested on new measurements: no experiment after the last fitting "
                      "python call",
    "no_submission": "the run ended without a law in <final_law> tags",
    "invalid_expression": "the submitted law does not run or gives non-finite values on the agent's own inputs",
    "few_points": "fewer than 10 input sets were measured in the whole run",
}

CATALOG_TEXT = """Agent tools (a skill node may allow any of them via params.allowed_tools; each call counts against
params.max_tool_calls, hard limit 30 per run):
  run_experiment(experiments)   the benchmark's apparatus: a list of at most 20 input objects; at most 10 calls per
                                run in total (the benchmark's budget); with noise, outputs vary between repeats
  python(code)                  a python interpreter (numpy, scipy, sympy), 60 s; at most 10 calls per run in total
  notes_write(text, mode), notes_read()   a notebook for this run
  history(last)                 the experiments already run in this run (inputs and outputs)
Tool node implementations (the program calls the tool): task_description (writes {slot:task}), submit (evaluates the
  law; must stay last), run_experiment {from_slot, into} (runs the JSON list found in a slot), python {from_slot, into}
  (runs the code block found in a slot), notes_read {into}, notes_write {from_slot}, history {last, into}.
Skill node: impl "skill", a prompt (full text, placeholders below), params allowed_tools (list), max_tool_calls
  (0..30), max_experiments (0..10, this step's share), max_python (0..10), output ("final": the reply must contain
  the law in <final_law> tags; or "slot:NAME": the reply is stored for later prompts), temperature (0..1.5).
  Budgets are per run: all steps together never exceed 10 experiment calls and 10 python calls.
Check node implementations (outcome yes/no): has_law, law_valid, enough_experiments {k}, all_varied {decades},
  own_error_ok {max_rmsle}, budget_left {min_experiments}; model_check (one model call with a prompt; the reply's
  last line YES or NO).
Prompt placeholders: {slot:task} (the benchmark's task text, tool note and function signature), {function_signature},
  {experiments_used}, {experiments_left}, {history} (all experiments so far), {notes}, {law} (current law or "(none
  yet)"), {slot:NAME}. A tool node's result must be shown in the prompt of the skill node that follows it.
A run passes the graph once from the entry to END; the law in the final answer is submitted and scored."""

PURPOSE = ("The graph describes how one agent works on one NewtonBench task: discover a law of a simulated universe "
           "(complex system, measurement noise) by running experiments on an apparatus (budget: 10 experiment calls "
           "of at most 20 input sets), analysing the data with python, and submitting the law as a Python function. "
           "The score of a run is s = 1/(1 + RMSLE) of the law on hidden test points (0 if invalid or missing), known "
           "only after the run. The search grows the graph so that runs score higher on average over tasks and seeds.")

CLASSIFIER_PROMPT = """You review the log of one run of an AI agent that tried to discover a physical law of a \
simulated universe with experiments (NewtonBench, complex system with measurement noise). The run scored low. You \
are not told the true law; judge from the log only.

{prompt}

# Run log (the agent's steps, tool calls and tool results, cut)
{log}

Answer with YES or NO on the last line."""


def sha(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def graph_hash(g: Graph) -> str:
    return sha(json.dumps(g.to_json(), sort_keys=True))[:16]


def boot_quantile(diffs: list[float], q: float, n: int = 20000, seed: int = 0) -> float:
    rng = random.Random(seed)
    k = len(diffs)
    means = sorted(stt.fmean(diffs[rng.randrange(k)] for _ in range(k)) for _ in range(n))
    return means[min(n - 1, max(0, int(q * n)))]


def render_log(transcript: list, limit: int = 30000) -> str:
    out = []
    for node in transcript:
        out.append(f"== step {node.get('node')}")
        for m in node.get("messages", [])[1:]:
            c = m.get("content")
            if m.get("tool_calls"):
                for tc in m["tool_calls"]:
                    f = tc.get("function") or {}
                    out.append(f"[{m['role']} calls {f.get('name')}] {str(f.get('arguments'))[:1500]}")
            if c:
                out.append(f"[{m['role']}] {str(c)[:1500]}")
        out.append(f"[final answer] {str(node.get('final'))[:1500]}")
    s = "\n".join(out)
    return s if len(s) <= limit else s[:limit // 2] + "\n[... cut ...]\n" + s[-limit // 2:]


class RunStore:
    """Graph runs by (graph hash, task, seed); files in out/<graph hash>/."""

    def __init__(self, out: Path, llm, workers: int = 16, noise: float = NOISE):
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.llm, self.noise = llm, noise
        self.pool = ThreadPoolExecutor(workers)
        self.lock = threading.Lock()
        self.rows: dict = {}
        self.graphs: dict = {}
        p = self.out / "runs.jsonl"
        if p.exists():
            for line in open(p):
                try:
                    r = json.loads(line)
                    if r.get("error"):        # a harness error (not the agent's): the run is redone after a restart
                        continue
                    self.rows[(r["graph"], r["task"], r["seed"])] = r
                except (json.JSONDecodeError, KeyError):
                    pass
        self.n_new = 0

    def register(self, g: Graph) -> str:
        h = graph_hash(g)
        if h not in self.graphs:
            self.graphs[h] = g
            d = self.out / "graphs"
            d.mkdir(exist_ok=True)
            g.save(d / f"{h}.json")
        return h

    def _one(self, h: str, task: str, seed: int) -> dict:
        k = (h, task, seed)
        if k in self.rows:
            return self.rows[k]
        g = self.graphs[h]
        lab = f"{task.replace('/', '__')}__s{seed}"
        d = self.out / h
        r = None
        for attempt in range(2):      # a harness error (e.g. a rejected model request) is retried once
            try:
                r = A.Run(g, task, seed, self.llm, d, code_assisted=True, noise=self.noise, label=lab,
                          tag=f"{h}").run()
                r = {k2: v for k2, v in r.items() if k2 not in ("trace",)}
                r["error"] = None
                break
            except Exception as e:  # noqa: BLE001
                err = f"{type(e).__name__}: {str(e)[:300]}"
                with open(self.out / "errors.jsonl", "a") as f:
                    f.write(json.dumps({"graph": h, "task": task, "seed": seed, "attempt": attempt, "error": err})
                            + "\n")
        if r is None:                 # still failing: scores 0, logged; redone after a restart
            e_msg = err
            r = {"task": task, "seed": seed, "label": lab, "s": 0.0, "submitted": False, "categories": [],
                 "error": e_msg, "tokens": {"prompt": 0, "completion": 0},
                 "experiments_used": 0, "python_calls": 0, "check_verdicts": {}, "own_rmsle": None}
        r["graph"] = h
        r["dir"] = str(d)
        with self.lock:
            self.rows[k] = r
            self.n_new += 1
            with open(self.out / "runs.jsonl", "a") as f:
                f.write(json.dumps(r, default=str) + "\n")
        return r

    def run(self, g: Graph, tasks: list, seeds: list) -> list:
        h = self.register(g)
        units = [(h, t, s) for s in seeds for t in tasks]
        futs = [self.pool.submit(self._one, *u) for u in units]
        return [f.result() for f in futs]

    def run_many(self, jobs: list) -> dict:
        """jobs: [(label, graph, tasks, seeds)] -> {label: rows}; all submitted at once (fills the servers)."""
        sub = {}
        for lab, g, tasks, seeds in jobs:
            h = self.register(g)
            sub[lab] = [self.pool.submit(self._one, h, t, s) for s in seeds for t in tasks]
        return {lab: [f.result() for f in fs] for lab, fs in sub.items()}


def transcript_of(r: dict) -> list:
    try:
        return json.load(open(Path(r["dir"]) / f"{r['label']}_transcript.json"))
    except (OSError, json.JSONDecodeError, KeyError):
        return []


def experiments_of(r: dict) -> dict:
    try:
        return json.load(open(Path(r["dir"]) / f"{r['label']}_experiments.json"))
    except (OSError, json.JSONDecodeError, KeyError):
        return {"experiments": [], "python": []}


def code_symptoms(r: dict) -> list:
    if r.get("error"):
        return ["no_submission"]
    ex = experiments_of(r)
    s = S2.symptoms(r, transcript_of(r), ex.get("experiments", []), ex.get("python", []))
    return [c for c in CATEGORIES if s.get(c)]


def void_check(rows: list, graph: Graph, n: int = VOID_USES):
    new = sorted(k for k, nd in graph.nodes.items() if nd.type == "check" and k not in graph.frozen_nodes)
    for k in new:
        seq = [v for r in rows for v in (r.get("check_verdicts") or {}).get(k, [])]
        if len(seq) >= n and len(set(seq)) == 1:
            return {"node": k, "impl": graph.nodes[k].impl, "verdict": seq[0], "uses": len(seq),
                    "reason": f"check node {k} ({graph.nodes[k].impl}) answered {seq[0]!r} in all {len(seq)} of its "
                              "uses in this trial (it filtered nothing)"}
    return None


def per_task(rows) -> dict:
    d: dict = {}
    for r in rows:
        d.setdefault(r["task"], []).append(float(r["s"]))
    return {t: stt.fmean(v) for t, v in d.items()}


def summary(rows, w=None) -> dict:
    n = max(1, len(rows))
    p = per_task(rows)
    return {"mean_s": stt.fmean(float(r["s"]) for r in rows) if rows else 0.0,
            "weighted_s": sum(w[t] * p.get(t, 0.0) for t in w) if w else None,
            "share_s_ge_0999": sum(float(r["s"]) >= 0.999 for r in rows) / n,
            "share_s_0": sum(float(r["s"]) == 0.0 for r in rows) / n,
            "tokens_per_run": sum((r.get("tokens") or {}).get("prompt", 0) + (r.get("tokens") or {}).get("completion", 0)
                                  for r in rows) / n,
            "experiments_per_run": sum(r.get("experiments_used", 0) for r in rows) / n,
            "python_per_run": sum(r.get("python_calls", 0) for r in rows) / n,
            "errors": sum(1 for r in rows if r.get("error")), "n": len(rows), "per_task": p}


class NewtonAdapter:
    def __init__(self, store: RunStore, relay, task_id: str, train: list, seeds: list, out: Path, playbook,
                 heldout: list | None = None, growth_options=None, confirm_seeds=None, round_seeds=None):
        """round_seeds(rnd) -> seeds of that round (stage 2: fresh seeds every round); confirm_seeds(rnd) -> the 3
        new seeds for the stage-2 confirmation. Stage 1: fixed seeds, heldout gate."""
        self.store, self.relay = store, relay
        self.task_id, self.domain = task_id, "newtonbench"
        self.train, self.seeds, self.heldout = list(train), list(seeds), list(heldout or [])
        self.round_seeds, self.confirm_seeds = round_seeds, confirm_seeds
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.playbook = playbook
        self.growth_options = growth_options
        self.weighted = len(self.train) > 1 and (growth_options is None or growth_options.weighted_selection)
        self.catalog, self.catalog_text, self.purpose = A.CATALOG, CATALOG_TEXT, PURPOSE
        self.categories = list(CATEGORIES)
        self.cat_desc = dict(CATEGORY_DESC)
        self.cat_detect = {c: "code (newton/symptoms2.py)" for c in CATEGORIES}
        self.extra: dict = {}
        self.memo: dict = {}
        self.lock = threading.Lock()
        self.round_idx, self.next_round = 0, 0
        self.cur, self.cur_train, self.cur_heldout = None, [], []
        self.planner_repeat = 0
        self.log: list = []

    # ---- current graph ------------------------------------------------------------------------------------------
    def seeds_for(self, rnd: int) -> list:
        return self.round_seeds(rnd) if self.round_seeds else self.seeds

    def set_graph(self, g: Graph):
        self.cur = g
        self.cur_train = self.store.run(g, self.train, self.seeds_for(self.next_round))
        if self.heldout:
            self.cur_heldout = self.store.run(g, self.heldout, self.seeds)

    def task_weights(self, rows=None) -> dict:
        p = per_task(rows if rows is not None else self.cur_train)
        if not self.weighted:
            return {t: 1.0 / len(p) for t in p}
        return task_weights(p)

    # ---- diagnosis ----------------------------------------------------------------------------------------------
    def categories_of(self, r) -> list:
        k = (r["graph"], r["task"], r["seed"])
        with self.lock:
            base = self.memo.get(("code",) + k)
        if base is None:
            base = code_symptoms(r)
            with self.lock:
                self.memo[("code",) + k] = base
        cats = list(base)
        if float(r["s"]) < FAIL_S:
            for name, det in self.extra.items():
                mk = (name,) + k
                if mk not in self.memo:
                    self.memo[mk] = bool(det(r))
                if self.memo[mk]:
                    cats.append(name)
        return cats

    def window(self):
        self.round_idx = self.next_round
        self.next_round += 1
        if self.round_seeds and self.round_idx > 0:
            self.cur_train = self.store.run(self.cur, self.train, self.seeds_for(self.round_idx))
        snap = self.out / f"playbook_before_r{self.round_idx}.json"
        if self.playbook is not None and self.playbook.path and not snap.exists():
            self.playbook.save()
            snap.write_text(self.playbook.path.read_text() if self.playbook.path.exists() else
                            json.dumps({"entries": [], "groupings": []}))
        self._w = self.task_weights()
        with ThreadPoolExecutor(16) as ex:
            cats = list(ex.map(self.categories_of, self.cur_train))
        return [{"task": r["task"], "seed": r["seed"], "s": float(r["s"]), "categories": c, "row": r}
                for r, c in zip(self.cur_train, cats)]

    def shares(self, window) -> dict:
        w = self._w
        n, cnt = {}, {}
        for x in window:
            n[x["task"]] = n.get(x["task"], 0) + 1
            for c in set(x["categories"]):
                cnt[(x["task"], c)] = cnt.get((x["task"], c), 0) + 1
        return {c: sum(w.get(t, 0.0) * cnt.get((t, c), 0) / n[t] for t in n) for c in self.categories}

    def symptoms_text(self, table, window) -> str:
        w = self._w
        p = per_task(self.cur_train)
        lines = ["symptom | share (task-weighted) | unresolved rounds | weight | description"]
        for r in table:
            lines.append(f"{r['category']} | {r['share']:.3f} | {r['unresolved_rounds']} | {r['weight']:.3f} | "
                         f"{self.cat_desc.get(r['category'], '')}")
        seeds = sorted({x["seed"] for x in window})
        lines.append(f"\nWindow: the current graph on {len(self.train)} task(s) x {len(seeds)} seeds = {len(window)} "
                     f"runs. Mean s: unweighted {stt.fmean(p.values()):.3f}, task-weighted "
                     f"{sum(w[t] * p[t] for t in w):.3f}.")
        lines.append("Per task (id: mean s over seeds, task weight): " + "; ".join(
            f"{t}: {p[t]:.3f} (w {w[t]:.3f})" for t in sorted(p, key=lambda t: -w[t])))
        for r in [x for x in table if x["weight"] > 0][:3]:
            c = r["category"]
            pool = sorted([x for x in window if c in x["categories"]], key=lambda x: (x["s"], x["task"], x["seed"]))
            ex, used = [], set()
            for x in pool:
                if x["task"] not in used:
                    ex.append(x)
                    used.add(x["task"])
                if len(ex) == 3:
                    break
            for x in ex:
                row = x["row"]
                lines.append(f"\n## Example of {c}: task {x['task']} (weight {w[x['task']]:.3f}), seed {x['seed']}: "
                             f"s {x['s']:.3f}; experiments {row.get('experiments_used')}, python calls "
                             f"{row.get('python_calls')}; symptoms {x['categories']}")
                lines.append(render_log(transcript_of(row), 6000))
        return "\n".join(lines)

    def playbook_text(self, matches) -> str:
        out = []
        for e in matches[:8]:
            st = e["stats"]
            ev = "; ".join(f"{r['task']} {r['round']}: cand {r['candidate']:.3f} vs ctrl {r['control']:.3f} "
                           f"({'win' if r['win'] else 'loss'}{', voided' if r.get('voided') else ''})"
                           for r in e["evidence"][-5:])
            out.append(f"{e['id']} [{st['status']}] symptom {e['symptom']['category']}, aspect "
                       f"{e['branch'].get('aspect')}, {st['wins']}/{st['tries']} wins, mean effect "
                       f"{st['mean_effect']:+.4f}\n  changes: {json.dumps(e['branch']['changes'], ensure_ascii=False)}"
                       f"\n  prompts: {json.dumps(e['branch'].get('prompts') or {}, ensure_ascii=False)[:2000]}"
                       f"\n  evidence: {ev}")
        return "\n\n".join(out)

    def chat_planner(self, msgs) -> dict:
        seed = int(sha(f"{self.task_id}:planner:{self.round_idx}:{self.planner_repeat}:{len(msgs)}")[:8], 16) \
            & 0x7FFFFFFF
        r = self.relay.chat(msgs, "planner", seed)
        return {"content": r["content"], "usage": r["usage"]}

    def add_category(self, nc: dict) -> bool:
        name, det = str(nc.get("name", "")).strip(), nc.get("detect") or {}
        if not re.fullmatch(r"[a-z][a-z0-9_]{1,40}", name) or name in self.categories:
            return False
        if det.get("rule"):
            try:
                rx = re.compile(det["rule"], re.I)
            except re.error:
                return False
            self.extra[name] = lambda r, _rx=rx: bool(_rx.search(render_log(transcript_of(r))))
            self.cat_detect[name] = f"rule: {det['rule']}"
        elif det.get("prompt"):
            prompt = str(det["prompt"])

            def model_det(r, _p=prompt, _n=name):
                log = render_log(transcript_of(r))
                seed = int(sha(f"{_n}:{r['graph']}:{r['task']}:{r['seed']}")[:8], 16) & 0x7FFFFFFF
                out = self.relay.chat([{"role": "user", "content": CLASSIFIER_PROMPT.format(prompt=_p, log=log)}],
                                      f"classify:{_n}", seed)
                last = [x.strip().strip("*`").upper() for x in (out["content"] or "").splitlines() if x.strip()]
                return bool(last) and last[-1].startswith("YES")
            self.extra[name] = model_det
            self.cat_detect[name] = f"classifier prompt (gpt-6-luna): {prompt}"
        else:
            return False
        self.categories.append(name)
        self.cat_desc[name] = str(nc.get("description", ""))
        with ThreadPoolExecutor(16) as ex:
            list(ex.map(self.categories_of, self.cur_train))
        return True

    def category_description(self, c):
        return self.cat_desc.get(c, "")

    def category_detect(self, c):
        return self.cat_detect.get(c, "")

    # ---- trial, selection, continuation -------------------------------------------------------------------------
    def trial(self, graph: Graph, arms: list, rnd: int) -> dict:
        rdir = self.out / f"round{rnd}"
        rdir.mkdir(parents=True, exist_ok=True)
        graph.save(rdir / "graph_control.json")
        self._arm_graph = {"control": graph}
        seeds = self.seeds_for(rnd)
        jobs = [("control", graph, self.train, seeds)]
        for a in arms:
            a["graph"].save(rdir / f"graph_{a['label']}.json")
            self._arm_graph[a["label"]] = a["graph"]
            jobs.append((a["label"], a["graph"], self.train, seeds))
        return self.store.run_many(jobs)

    def select(self, results: dict, arms: list, weights: dict) -> dict:
        w = self._w
        labels = [a["label"] for a in arms]
        summ = {lab: summary(rows, w) for lab, rows in results.items()}
        voided = {lab: void_check(results[lab], self._arm_graph[lab]) for lab in labels}
        key = "weighted_s" if self.weighted else "mean_s"
        ctrl = summ["control"][key]
        elig = [k for k in labels if not voided[k]]
        best = max(elig, key=lambda k: (summ[k][key], -labels.index(k))) if elig else None
        margin = 0.01 * abs(ctrl)
        beats = best is not None and summ[best][key] >= ctrl + margin and summ[best][key] > ctrl
        gate, self._held_rows = None, None
        if beats and self.heldout:                     # stage 1: heldout gate (p20 of the paired task difference)
            out = self.store.run_many([("cand", self._arm_graph[best], self.heldout, self.seeds),
                                       ("control", self.cur, self.heldout, self.seeds)])
            pc, pk = per_task(out["cand"]), per_task(out["control"])
            diffs = [pc[t] - pk[t] for t in self.heldout]
            p20 = boot_quantile(diffs, 0.20, seed=self.round_idx)
            gate = {"kind": "heldout", "candidate": best, "mean_diff": stt.fmean(diffs), "p20": p20,
                    "ok": stt.fmean(diffs) > 0 and p20 > 0, "candidate_mean": stt.fmean(pc.values()),
                    "control_mean": stt.fmean(pk.values()), "n_tasks": len(diffs),
                    "candidate_summary": summary(out["cand"]), "control_summary": summary(out["control"])}
            self._held_rows = out["cand"]
        elif beats and self.confirm_seeds:             # stage 2: confirmation on 3 new seeds
            cs = self.confirm_seeds(self.round_idx)
            out = self.store.run_many([("cand", self._arm_graph[best], self.train, cs),
                                       ("control", self.cur, self.train, cs)])
            mc, mk = summary(out["cand"])["mean_s"], summary(out["control"])["mean_s"]
            gate = {"kind": "confirm", "candidate": best, "seeds": cs, "candidate_mean": mc, "control_mean": mk,
                    "ok": mc > mk, "candidate_s": [r["s"] for r in out["cand"]],
                    "control_s": [r["s"] for r in out["control"]]}
        accepted = bool(beats and (gate is None or gate["ok"]))
        per = {}
        for k in labels:
            eff = summ[k][key] - ctrl
            win = (not voided[k]) and summ[k][key] >= ctrl + margin and summ[k][key] > ctrl and not (
                gate and gate["candidate"] == k and not gate["ok"])
            per[k] = {"result": summ[k][key], "effect": -1.0 if voided[k] else eff, "measured_effect": eff,
                      "win": bool(win), "voided": (voided[k] or {}).get("reason")}
        return {"measure": key, "best": best, "accepted": accepted, "control_result": ctrl,
                "beats_control_on_train": bool(beats), "margin": margin, "gate": gate,
                "voided_arms": {k: v for k, v in voided.items() if v}, "task_weights": w,
                "arms": {k: {kk: vv for kk, vv in v.items() if kk != "per_task"} | {"per_task": v["per_task"]}
                         for k, v in summ.items()}, "per_arm": per,
                "graphs": {k: graph_hash(g) for k, g in self._arm_graph.items()}}

    def commit(self, results: dict, dec: dict, graph: Graph):
        if dec["accepted"]:
            self.cur = graph
            self.cur_train = results[dec["best"]]
            if self.heldout and self._held_rows is not None:
                self.cur_heldout = self._held_rows
        json.dump({"round_done": self.round_idx, "current_graph": self.cur.to_json(),
                   "current_hash": graph_hash(self.cur)}, open(self.out / "state.json", "w"), indent=1)
