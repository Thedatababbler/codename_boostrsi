"""tau2 adapter for the shared round loop (sagraph.rounds.grow): observation, failure classification, weights,
planner inputs, trials, selection and continuation (design doc 4.4 / section 7, user overrides 2026-12-08).

One adapter = one growth problem: a set of tasks x trial seeds (stage 1: 30 train tasks x 8, task-weighted, with a
heldout gate; stage 2: one train task x 16; airline: 20 tasks x 4). The current graph is the control: its results on
the same tasks and seeds are the round's control results (conversations are stored by (agent, domain, task, seed),
so nothing is run twice).

Diagnosis: every FAILED conversation of the current graph on the growth tasks is classified by the external
classifier (gemini-2.5-flash; it sees the policy and the conversation, nothing about the task's expected outcome) into
one or two of the symptom categories. Share of category c = sum over tasks of (task weight x fraction of the task's
conversations showing c); task weight = 1 / (0.1 + success) capped at 5x the mean, normalised
(sagraph.weights.task_weights); single-task problems weight 1. Category weights f * 2^m (sagraph.weights).

Selection (stage 1, section 7 step 5): the eligible candidate (not voided) with the largest task-weighted train
success; accepted iff its weighted train success is above the control's AND its mean heldout success (heldout tasks x
the same seeds) is not below the current graph's. Heldout is run only for that candidate (and once per accepted
graph). Stage 2 / airline: the eligible candidate with the largest success, accepted iff above the control.
Voiding (user fix 3, 2026-12-08): see void_check(). Playbook: result = the deciding success measure; effect =
candidate - control (a voided candidate: -1, its measured effect is kept as measured_effect); win = not voided and
above the control on the deciding success measure (and, where the heldout gate ran for it, not below on heldout) -
only a success improvement is a win (user fix 4).
"""
from __future__ import annotations

import hashlib
import json
import re
import statistics as stt
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from sagraph.graph import Graph
from sagraph.planner import parse_json
from sagraph.weights import task_weights
from tau.sa.evaluator import CLASSIFIER_ARGS, PLANNER_ARGS, TauEval, render_transcript
from tau.sa.graph_agent import catalog_for, catalog_text, domain_info, purpose, register_graph

CATEGORIES = ["missed_request", "acted_without_confirmation", "wrong_item_or_variant", "wrong_tool_or_target",
              "gave_up_or_transferred", "policy_violation", "other"]
CATEGORY_DESC = {
    "missed_request": "missed part of the request: the agent did not do, or did not finish, one of the things the "
                      "customer asked for",
    "acted_without_confirmation": "acted without confirmation: a database-changing action was taken before the "
                                  "customer explicitly confirmed exactly that action",
    "wrong_item_or_variant": "wrong item or variant: the right kind of action, but on the wrong item, product "
                             "variant, option, quantity or amount",
    "wrong_tool_or_target": "wrong tool or target: a wrong tool was used, or the right tool on the wrong order / "
                            "user / reservation / payment method / address",
    "gave_up_or_transferred": "gave up or transferred: the agent stopped, refused, or transferred to a human although "
                              "the request could have been handled",
    "policy_violation": "policy violation: the agent did something the policy forbids, or refused something the "
                        "policy allows",
    "other": "other: none of the above (e.g. the conversation broke off, repeated tool errors, the customer changed "
             "their mind and the agent followed the wrong version)",
}
VOID_USES = 10

CLASSIFIER_PROMPT = """You review one conversation between an AI customer-service agent ({domain} domain) and a \
customer. The agent must follow the policy below and use the domain tools. This conversation FAILED: at its end the \
database was not in the state the customer's request required. You are not told what that state should have been; \
judge from the conversation and the policy only.

Assign the failure to one category, or to two if two clearly apply:
{categories}

# Policy
{policy}

# Conversation (customer messages, the agent's messages and tool calls, tool results)
{conversation}

Reply with JSON only: {{"categories": ["<category>", ...], "reason": "<one or two sentences>"}}"""

EXTRA_DETECT_PROMPT = """{prompt}

# Policy
{policy}

# Conversation (it failed)
{conversation}

Answer with YES or NO on the last line."""


def hash_seed(s: str) -> int:
    # 31 bits: the relay rejects seeds >= 2**31 with BadRequest (stage 1, 2026-12-10); seeds below are unchanged
    return int(hashlib.sha1(s.encode()).hexdigest()[:8], 16) & 0x7FFFFFFF


def void_check(rows: list, graph: Graph, rule: str = "all", n: int = VOID_USES):
    """User fix 3 (2026-12-08): a NEW check node (not frozen in `graph`) that gives the same verdict in its first n
    uses voids its candidate for the round. Uses are counted over the arm's conversations in a fixed order (trial seed,
    then task in split order; within a conversation in turn order). rule "first10": the literal rule. rule "all"
    (default; T17): the same verdict in every use of the arm, with at least n uses - the literal rule would void any
    trigger such as "the proposal is a write", which is "no" in the first turns of every conversation."""
    new = sorted(k for k, nd in graph.nodes.items() if nd.type == "check" and k not in graph.frozen_nodes)
    for k in new:
        seq = "".join(r.get("check_verdicts", {}).get(k, "") for r in rows)
        if len(seq) < n:
            continue
        span = seq[:n] if rule == "first10" else seq
        if len(set(span)) == 1:
            v = "yes" if span[0] == "y" else "no"
            return {"node": k, "impl": graph.nodes[k].impl, "verdict": v, "uses": len(seq),
                    "reason": f"check node {k} ({graph.nodes[k].impl}) answered {v!r} in "
                              + (f"its first {n} uses" if rule == "first10" else f"all {len(seq)} of its uses")
                              + " in this trial (it filtered nothing)"}
    return None


class TauAdapter:
    def __init__(self, ev: TauEval, domain: str, task_id: str, train: list, seeds: list, out: Path, playbook,
                 heldout: list | None = None, weighted: bool = True, void_rule: str = "all", trial_label: str = ""):
        self.ev, self.domain, self.task_id = ev, domain, task_id
        self.train, self.seeds, self.heldout = list(train), list(seeds), list(heldout or [])
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.playbook = playbook
        self.weighted = weighted and len(self.train) > 1
        self.void_rule = void_rule
        self.info = domain_info(domain)
        self.catalog = catalog_for(self.info)
        self.catalog_text = catalog_text(self.info)
        self.purpose = purpose(domain)
        self.categories = list(CATEGORIES)
        self.cat_desc = dict(CATEGORY_DESC)
        self.cat_detect = {c: "classifier prompt (tau/sa/adapter.py CLASSIFIER_PROMPT, gemini-2.5-flash)"
                           for c in CATEGORIES}
        self.extra: dict = {}                 # name -> detector(row, transcript) -> bool
        self.extra_memo: dict = {}
        self.classified: dict = {}
        self.lock = threading.Lock()
        self.cls_path = self.out / "classified.jsonl"
        if self.cls_path.exists():
            for line in open(self.cls_path):
                try:
                    r = json.loads(line)
                    self.classified[r["key"]] = r
                except (json.JSONDecodeError, KeyError):
                    pass
        self.round_idx = 0
        self.next_round = 0                   # the driver sets it to the first round of this run (continuation)
        self.cur = None
        self.cur_agent = None
        self.cur_train: list = []
        self.cur_heldout: list = []
        self.round_rows: list = []

    # ---- running ------------------------------------------------------------------------------------------------
    def ordered_units(self, agent, tasks, seeds):
        return [(agent, self.domain, t, s) for s in seeds for t in tasks]

    def run_graph(self, g: Graph, tasks, seeds) -> tuple[str, list]:
        agent = register_graph(g, self.domain)
        us = self.ordered_units(agent, tasks, seeds)
        res = self.ev.run(us)
        return agent, [res[u] for u in us]

    def set_graph(self, g: Graph, heldout_rows: list | None = None):
        """Make g the current graph: its results on the growth tasks (and heldout) are run or taken from the store."""
        self.cur = g
        self.cur_agent, self.cur_train = self.run_graph(g, self.train, self.seeds)
        if self.heldout:
            self.cur_heldout = heldout_rows if heldout_rows is not None else \
                self.run_graph(g, self.heldout, self.seeds)[1]

    @staticmethod
    def per_task(rows) -> dict:
        d: dict = {}
        for r in rows:
            d.setdefault(r["task"], []).append(1.0 if r["success"] else 0.0)
        return {t: stt.fmean(v) for t, v in d.items()}

    def task_weights(self) -> dict:
        p = self.per_task(self.cur_train)
        if not self.weighted:
            return {t: 1.0 / len(p) for t in p}
        return task_weights(p)

    @staticmethod
    def wsucc(rows, w) -> float:
        p = TauAdapter.per_task(rows)
        return sum(w[t] * p[t] for t in w)

    # ---- diagnosis ----------------------------------------------------------------------------------------------
    @staticmethod
    def key(r) -> str:
        return f"{r['agent']}|{r['domain']}|{r['task']}|{r['seed']}"

    def transcript(self, r) -> str:
        return render_transcript(self.ev.conversation(r).get("messages", []))

    def classify(self, r) -> dict:
        """The failure classifier (failed conversations only; it sees the policy and the conversation)."""
        if r["success"]:
            return {"categories": [], "reason": ""}
        k = self.key(r)
        if k in self.classified:
            return self.classified[k]
        conv = self.transcript(r)
        cats = "\n".join(f"- {c}: {self.cat_desc[c]}" for c in CATEGORIES)
        msgs = [{"role": "user", "content": CLASSIFIER_PROMPT.format(domain=self.domain, categories=cats,
                                                                    policy=self.info.policy, conversation=conv)}]
        out = self.ev.ext.chat(msgs, "classifier", hash_seed("classify:" + conv), CLASSIFIER_ARGS)
        try:
            d = parse_json(out["content"])
            got = [c for c in (d.get("categories") or []) if c in CATEGORIES][:2]
            reason = str(d.get("reason", ""))[:500]
        except (ValueError, AttributeError, TypeError):
            got, reason = [], "unparsable classifier reply"
        rec = {"key": k, "categories": got or ["other"], "reason": reason, "served": out.get("served")}
        with self.lock:
            self.classified[k] = rec
            with open(self.cls_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
        return rec

    def categories_of(self, r) -> list:
        if r["success"]:
            return []
        cats = list(self.classify(r)["categories"])
        for name, det in self.extra.items():
            mk = (name, self.key(r))
            if mk not in self.extra_memo:
                self.extra_memo[mk] = bool(det(r))
            if self.extra_memo[mk]:
                cats.append(name)
        return cats

    def window(self):
        """The current graph's conversations on the growth tasks, each with its symptom categories. grow() calls this
        once at the start of every round (also of a round without legal candidates), so it counts the rounds."""
        self.round_idx = self.next_round
        self.next_round += 1
        snap = self.out / f"playbook_before_r{self.round_idx}.json"
        if self.playbook is not None and self.playbook.path and not snap.exists():
            self.playbook.save()
            snap.write_text(self.playbook.path.read_text() if self.playbook.path.exists() else
                            json.dumps({"entries": [], "groupings": []}))
        self._w = self.task_weights()
        fails = [r for r in self.cur_train if not r["success"]]
        with ThreadPoolExecutor(16) as ex:
            list(ex.map(self.categories_of, fails))
        return [{"task": r["task"], "seed": r["seed"], "success": r["success"], "categories": self.categories_of(r),
                 "row": r} for r in self.cur_train]

    def shares(self, window) -> dict:
        w = self._w
        n, cnt = {}, {}
        for x in window:
            n[x["task"]] = n.get(x["task"], 0) + 1
            for c in set(x["categories"]):
                cnt[(x["task"], c)] = cnt.get((x["task"], c), 0) + 1
        return {c: sum(w.get(t, 0.0) * cnt.get((t, c), 0) / n[t] for t in n) for c in self.categories}

    # ---- planner inputs -----------------------------------------------------------------------------------------
    def symptoms_text(self, table, window) -> str:
        w = self._w
        p = self.per_task(self.cur_train)
        lines = ["category | share (task-weighted) | unresolved rounds | weight | description"]
        for r in table:
            lines.append(f"{r['category']} | {r['share']:.3f} | {r['unresolved_rounds']} | {r['weight']:.3f} | "
                         f"{self.cat_desc.get(r['category'], '')}")
        nf = sum(not x["success"] for x in window)
        lines.append(f"\nWindow: the current graph on {len(self.train)} task(s) x {len(self.seeds)} trials = "
                     f"{len(window)} conversations, {nf} failed. Success: unweighted "
                     f"{stt.fmean(p.values()):.3f}, task-weighted {self.wsucc(self.cur_train, w):.3f}.")
        lines.append("Per task (id: successes / trials, task weight): " + "; ".join(
            f"{t}: {round(p[t] * len(self.seeds))}/{len(self.seeds)} (w {w[t]:.3f})"
            for t in sorted(p, key=lambda t: (-w[t], self.train.index(t)))))
        order = {t: i for i, t in enumerate(self.train)}
        for r in [x for x in table if x["weight"] > 0][:3]:
            c = r["category"]
            pool = sorted([x for x in window if c in x["categories"]],
                          key=lambda x: (-w[x["task"]], order[x["task"]], self.seeds.index(x["seed"])))
            ex, used = [], set()
            for x in pool:                    # 3 examples, from different tasks where possible
                if x["task"] not in used:
                    ex.append(x)
                    used.add(x["task"])
                if len(ex) == 3:
                    break
            ex += [x for x in pool if x not in ex][: 3 - len(ex)]
            for x in ex:
                row = x["row"]
                cl = self.classify(row)
                execs = ", ".join(f"{k} x{v}" for k, v in sorted(row.get("node_execs", {}).items()))
                lines.append(f"\n## Example of {c}: task {x['task']} (weight {w[x['task']]:.3f}, success "
                             f"{p[x['task']]:.2f}), trial seed {x['seed']}: FAILED; termination "
                             f"{row['termination']}; categories {x['categories']}; classifier's reason: "
                             f"{cl.get('reason', '')}\nnode executions in this conversation: {execs or '(none)'}")
                lines.append(self.transcript(row))
        return "\n".join(lines)

    def playbook_text(self, matches) -> str:
        out = []
        for e in matches[:8]:
            st = e["stats"]
            ev = "; ".join(f"{r['task']} {r['round']}: {r['measure']} cand {r['candidate']:.3f} vs ctrl "
                           f"{r['control']:.3f} ({'win' if r['win'] else 'loss'}"
                           f"{', voided' if r.get('voided') else ''})" for r in e["evidence"][-5:])
            out.append(f"{e['id']} [{st['status']}] symptom {e['symptom']['category']}, aspect "
                       f"{e['branch'].get('aspect')}, {st['wins']}/{st['tries']} wins on {st['tasks']} tasks, mean "
                       f"effect {st['mean_effect']:+.4f}, rank score {st['score']:+.4f}\n  changes: "
                       f"{json.dumps(e['branch']['changes'], ensure_ascii=False)}\n  prompts: "
                       f"{json.dumps(e['branch'].get('prompts') or {}, ensure_ascii=False)[:2000]}\n  evidence: {ev}")
        return "\n\n".join(out)

    def chat_planner(self, msgs) -> dict:
        r = self.ev.ext.chat(msgs, "planner", hash_seed(f"{self.task_id}:planner:{self.round_idx}:{len(msgs)}"),
                             PLANNER_ARGS)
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
            self.extra[name] = lambda r, _rx=rx: bool(_rx.search(self.transcript(r)))
            self.cat_detect[name] = f"rule: {det['rule']}"
        elif det.get("prompt"):
            prompt = str(det["prompt"])

            def model_det(r, _p=prompt, _n=name):
                conv = self.transcript(r)
                out = self.ev.ext.chat([{"role": "user", "content": EXTRA_DETECT_PROMPT.format(
                    prompt=_p, policy=self.info.policy, conversation=conv)}], f"classify:{_n}",
                    hash_seed(f"{_n}:{conv}"), CLASSIFIER_ARGS)
                last = [x.strip().strip("*`").upper() for x in (out["content"] or "").splitlines() if x.strip()]
                return bool(last) and last[-1].startswith("YES")
            self.extra[name] = model_det
            self.cat_detect[name] = f"prompt: {prompt}"
        else:
            return False
        self.categories.append(name)
        self.cat_desc[name] = str(nc.get("description", ""))
        fails = [r for r in self.cur_train if not r["success"]]
        with ThreadPoolExecutor(16) as ex:      # classify the current window for the new category
            list(ex.map(self.categories_of, fails))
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
        agents = {"control": self.cur_agent}
        self._arm_graph = {"control": graph}
        for a in arms:
            a["graph"].save(rdir / f"graph_{a['label']}.json")
            agents[a["label"]] = register_graph(a["graph"], self.domain)
            self._arm_graph[a["label"]] = a["graph"]
        units = {lab: self.ordered_units(ag, self.train, self.seeds) for lab, ag in agents.items()}
        res = self.ev.run([u for us in units.values() for u in us])
        out = {lab: [res[u] for u in us] for lab, us in units.items()}
        self._agents = agents
        json.dump(agents, open(rdir / "agents.json", "w"), indent=1)
        return out

    def summary(self, rows, w, graph: Graph | None = None) -> dict:
        n = max(1, len(rows))

        def per_conv(field):
            tot: dict = {}
            for r in rows:
                for k, v in (r.get(field) or {}).items():
                    tot[k] = tot.get(k, 0) + v
            return {k: round(v / n, 4) for k, v in sorted(tot.items())}
        checks = {}
        if graph is not None:
            for k, nd in graph.nodes.items():
                if nd.type == "check":
                    seq = "".join(r.get("check_verdicts", {}).get(k, "") for r in rows)
                    checks[k] = {"uses": len(seq), "yes_share": round(seq.count("y") / len(seq), 4) if seq else None,
                                 "frozen": k in graph.frozen_nodes}
        return {"weighted": self.wsucc(rows, w), "success": stt.fmean(1.0 if r["success"] else 0.0 for r in rows),
                "per_task": self.per_task(rows), "n": len(rows),
                "agent_side_tokens_per_conv": sum(r["agent_side_tokens"] for r in rows) / n,
                "agent_side_calls_per_conv": sum(r["agent_side_calls"] for r in rows) / n,
                "user_tokens_per_conv": sum(r["user_tokens"] for r in rows) / n,
                "user_calls_per_conv": sum(r["user_calls"] for r in rows) / n,
                "calls_by_role_per_conv": per_conv("calls_by_role"),
                "tool_calls_agent_per_conv": per_conv("tool_calls_agent"),
                "tool_calls_program_per_conv": per_conv("tool_calls_program"),
                "tool_calls_skill_per_conv": per_conv("tool_calls_skill"),
                "node_execs_per_conv": per_conv("node_execs"), "checks": checks,
                "errors": sum(1 for r in rows if r.get("error")),
                "served_user_models": sorted({m for r in rows for m in r.get("served_user_models", [])}),
                "seconds_per_conv": sum(r.get("seconds", 0) for r in rows) / n}

    def select(self, results: dict, arms: list, weights: dict) -> dict:
        w = self._w
        labels = [a["label"] for a in arms]
        summ = {lab: self.summary(rows, w, self._arm_graph.get(lab)) for lab, rows in results.items()}
        voided = {lab: void_check(results[lab], self._arm_graph[lab], self.void_rule) for lab in labels}
        for lab in labels:
            summ[lab]["voided"] = voided[lab]
        ctrl = summ["control"]
        key = "weighted" if self.weighted else "success"
        measure = "weighted_train_success" if self.weighted else "success"
        elig = [k for k in labels if not voided[k]]
        best = max(elig, key=lambda k: (summ[k][key], summ[k]["success"], -labels.index(k))) if elig else None
        beats = best is not None and summ[best][key] > ctrl[key] + 1e-12
        held, self._held_rows = None, None
        if beats and self.heldout:
            _, hrows = self.run_graph(self._arm_graph[best], self.heldout, self.seeds)
            self._held_rows = hrows
            cand = stt.fmean(1.0 if r["success"] else 0.0 for r in hrows)
            cur = stt.fmean(1.0 if r["success"] else 0.0 for r in self.cur_heldout)
            held = {"candidate": best, "candidate_mean": cand, "current_mean": cur, "ok": cand >= cur - 1e-12,
                    "n": len(hrows), "candidate_summary": self.summary(hrows, {t: 1 / len(self.heldout)
                                                                             for t in self.heldout})}
        accepted = bool(beats and (held is None or held["ok"]))
        per = {}
        for k in labels:
            eff = summ[k][key] - ctrl[key]
            win = (not voided[k]) and summ[k][key] > ctrl[key] + 1e-12 and not (held and held["candidate"] == k
                                                                                and not held["ok"])
            per[k] = {"result": summ[k][key], "effect": -1.0 if voided[k] else eff, "measured_effect": eff,
                      "win": bool(win), "voided": (voided[k] or {}).get("reason")}
        dec = {"measure": measure, "best": best, "accepted": accepted, "control_result": ctrl[key],
               "beats_control_on_train": bool(beats), "heldout": held, "voided_arms": {k: v for k, v in voided.items()
                                                                                       if v},
               "task_weights": w, "arms": summ, "per_arm": per, "agents": dict(self._agents)}
        return dec

    def commit(self, results: dict, dec: dict, graph: Graph):
        if dec["accepted"]:
            self.cur = graph
            self.cur_agent = register_graph(graph, self.domain)
            self.cur_train = results[dec["best"]]
            if self.heldout:
                self.cur_heldout = self._held_rows
        self.round_rows.append({"round": self.round_idx, "accepted": dec["accepted"], "best": dec["best"],
                                "current_agent": self.cur_agent})
        json.dump({"round_done": self.round_idx, "current_agent": self.cur_agent,
                   "current_graph": self.cur.to_json()}, open(self.out / "state.json", "w"), indent=1)
