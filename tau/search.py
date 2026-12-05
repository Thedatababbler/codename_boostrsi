"""Boosting search over hook workflows on tau2 retail (user plan 2026-11-29; docs/IMPLEMENTATION_NOTES_tau.md T12).

Modes (each a resumable driver; every conversation result is stored in <out>/evals.jsonl and reused on restart, and
every model call is cached, so a restarted search replays exactly):

  prep     B0 on train and heldout (base trial seeds, transcripts saved), H4 on the first 8 train tasks (lam
           calibration), B0 on train with a second seed set (train-fitness noise). Writes prep.json.
  boost    serial boosting, search seed s: rounds of at most 2 edits, one candidate per edit kind per step, fitness =
           weighted train DB success - lam * agent tokens / 1000 with residual weights 1/(0.1 + success) capped at
           5x the mean; accept a round iff the one-sided 10th percentile of the paired per-task heldout gain > 0;
           after acceptance re-evaluate on heldout with fresh trial seeds (carried number); after a rejection draw
           fresh train and heldout seeds; up to 5 rounds, patience 2.
  global   the no-stage ablation: the same edit kinds and candidate generator, greedy over the whole hook list from
           B0, unweighted train fitness, base trial seeds, no rounds / heldout gate / reweighting; the same number of
           train candidate evaluations as boost with the same seed (doc §8.3 "去掉分阶段").

Fitness and acceptance use the DB check only (EvaluationType.ENV); nothing here calls the judge or reads a task's
expected end state - the agent side never sees the task (tau.hooks).

    python -m tau.search --mode boost --seed 0 --out runs/tau_retail/search --api-base ...
"""
from __future__ import annotations

import argparse
import json
import random
import statistics as st
import sys
import threading
import time
import traceback
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tau import run as tr
from tau import llm as tl

EPS, CAP = 0.1, 5.0                 # boost/common.py residual_weights
MIN_GAIN = 0.005                    # boost/common.py BoostCfg.grow.min_gain
ROUNDS, PATIENCE, STEPS_PER_ROUND = 5, 2, 2
N_BOOT, BOOT_SEED, ALPHA = 2000, 0, 0.10


N_TRIALS = 4                        # trials per task (smoke tests use fewer: --trials)
MAX_TASKS = None                    # smoke tests only (--max-tasks)


def fresh_seeds(tag: str) -> list[int]:
    r = random.Random(tag)
    return [r.randint(0, 10**6) for _ in range(4)][:N_TRIALS]


def base_seeds() -> list[int]:
    return list(tr.trial_seeds(4))[:N_TRIALS]


def load_splits() -> dict:
    sp = json.load(open(tr.ROOT / "configs" / "tau_retail_splits.json"))["splits"]
    return {k: v[:MAX_TASKS] for k, v in sp.items()}


def residual_weights(g: dict) -> dict:
    w = {k: 1.0 / (EPS + max(0.0, v)) for k, v in g.items()}
    m = st.fmean(w.values())
    w = {k: min(v, CAP * m) for k, v in w.items()}
    s = sum(w.values())
    return {k: v / s for k, v in w.items()}


def p10(diffs: list) -> float:
    rng = random.Random(BOOT_SEED)
    n = len(diffs)
    ms = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(N_BOOT))
    return ms[int(ALPHA * N_BOOT)]


class Store:
    """Append-only JSONL of conversation results keyed by (agent, task, seed); first write wins."""

    def __init__(self, path: Path):
        self.path, self.rows, self.lock = path, {}, threading.Lock()
        if path.exists():
            for line in open(path):
                try:
                    r = json.loads(line)
                    self.rows.setdefault((r["agent"], r["task"], r["seed"]), r)
                except (json.JSONDecodeError, KeyError):
                    pass

    def get(self, k):
        return self.rows.get(k)

    def put(self, r):
        k = (r["agent"], r["task"], r["seed"])
        with self.lock:
            if k in self.rows:
                return self.rows[k]
            self.rows[k] = r
            with open(self.path, "a") as f:
                f.write(json.dumps(r) + "\n")
            return r


class Evaluator:
    def __init__(self, out: Path, bases, workers: int, cache_dir: str, tag: str = "kvfp8-h200",
                 user_model: str | None = None, extra_tasks=()):
        """user_model: external user simulator (LiteLLM id; the T14 code path: key read by LiteLLM from the
        environment only). None = the local simulator (the 2026-11-29 search)."""
        import os

        from tau2.registry import registry

        from tau.agents import register

        self.out = out
        out.mkdir(parents=True, exist_ok=True)
        self.lc = tl.install(tl.LocalCompletion(cache_dir, bases, tag, call_log=str(out / "calls.jsonl"),
                                                retry_log=str(out / "sim_retries.jsonl"),
                                                external_models=frozenset({user_model} if user_model else ())))
        self.user_model, self.user_args = tr.MODEL, tr.USER_ARGS
        if user_model:
            base = os.environ["OPENAI_BASE_URL"].rstrip("/")
            self.lc.external_kwargs = {"api_base": base if base.endswith("/v1") else base + "/v1"}
            self.user_model, self.user_args = user_model, tr.EXT_USER_ARGS
        register("retail")
        self.tasks = {t.id: t for t in registry.get_tasks_loader("retail")(None)}
        splits = load_splits()
        self.lc.assign(splits["train"] + splits["heldout"] + list(extra_tasks))
        self.store = Store(out / "evals.jsonl")
        self.pool = ThreadPoolExecutor(max_workers=workers)
        self.n_new = 0

    def _one(self, agent: str, tid: str, seed: int, save_sim: bool):
        from tau2.data_model.simulation import TextRunConfig
        from tau2.evaluator.evaluator import EvaluationType
        from tau2.runner.build import build_text_orchestrator
        from tau2.runner.simulation import run_simulation

        task = self.tasks[tid]
        cfg = TextRunConfig(domain="retail", agent=agent, llm_agent=tr.MODEL, llm_args_agent=tr.AGENT_ARGS,
                            user="user_simulator", llm_user=self.user_model, llm_args_user=self.user_args, max_steps=200,
                            max_errors=10, seed=seed, num_trials=1)
        with tl.conversation(tid) as meter:
            sim, exc = None, None
            try:
                sim = run_simulation(build_text_orchestrator(cfg, task, seed=seed), evaluation_type=EvaluationType.ENV)
            except (tl.ExternalModelRefused, LookupError):
                raise
            except RuntimeError as e:
                if str(e).startswith(("server ", "HTTP 5")):
                    raise
                exc = e
            except Exception as e:  # noqa: BLE001 - a crashed conversation is a failed conversation
                exc = e
            s = tr.summarize(sim, meter, exc, task)
        hs = defaultdict(lambda: [0, 0])               # hook key -> [fired, changed]
        for e in s.pop("events"):
            if isinstance(e, dict) and e.get("kind") == "hook":
                hs[e["key"]][0] += 1
                hs[e["key"]][1] += bool(e.get("changed"))
        if save_sim and sim is not None:
            d = self.out / "sims" / agent
            d.mkdir(parents=True, exist_ok=True)
            (d / f"{tid}_{seed}.json").write_text(sim.model_dump_json())
        row = {"agent": agent, "task": tid, "seed": seed, **{k: s[k] for k in (
            "db_reward", "termination", "agent_tokens", "agent_calls", "user_tokens", "tool_calls", "turns",
            "malformed_any", "error", "sim_retries")}, "hooks": dict(hs)}
        if exc is not None:
            row["traceback"] = traceback.format_exception(exc)[-2:]
        self.n_new += 1
        return self.store.put(row)

    def run(self, jobs, save_sim=False) -> dict:
        """jobs: iterable of (agent, task, seed). Returns {(agent, task, seed): row}; finished ones come from the
        store."""
        jobs = list(dict.fromkeys(jobs))
        out, futs = {}, {}
        for j in jobs:
            r = self.store.get(j)
            if r is not None:
                out[j] = r
            else:
                futs[j] = self.pool.submit(self._one, *j, save_sim)
        for j, f in futs.items():
            out[j] = f.result()
        return out


# ---- helpers on results ---------------------------------------------------------------------------------------------
def per_task(rows: dict, agent: str, tasks, seeds) -> dict:
    return {t: st.fmean(rows[(agent, t, s)]["db_reward"] for s in seeds) for t in tasks}


def mean_of(rows, agent, tasks, seeds, f):
    return st.fmean(rows[(agent, t, s)][f] for t in tasks for s in seeds)


def hook_rates(rows, agent, tasks, seeds) -> dict:
    agg = defaultdict(lambda: [0, 0, 0])            # fired, changed, conversations where it fired
    n = 0
    for t in tasks:
        for s in seeds:
            n += 1
            for k, (fi, ch) in rows[(agent, t, s)]["hooks"].items():
                agg[k][0] += fi
                agg[k][1] += ch
                agg[k][2] += fi > 0
    return {k: {"fired_per_conv": v[0] / n, "share_convs_fired": v[2] / n,
                "changed_share_of_firings": (v[1] / v[0]) if v[0] else None} for k, v in agg.items()}


class Search:
    def __init__(self, ev: Evaluator, mode: str, seed: int, lam: float, log_dir: Path):
        from tau.agents import write_tools

        self.ev, self.mode, self.seed, self.lam = ev, mode, seed, lam
        self.writes = write_tools("retail")
        self.rng = random.Random(f"tau-search:{mode}:{seed}")
        self.log_dir = log_dir
        log_dir.mkdir(parents=True, exist_ok=True)
        for f in ("candidates.jsonl", "rounds.jsonl"):
            (log_dir / f).write_text("")             # rewritten on every (deterministic) replay
        self.tried: set = set()
        self.train_evals = 0
        self.draws = 0
        splits = load_splits()
        self.train, self.heldout = splits["train"], splits["heldout"]

    def log(self, f, rec):
        with open(self.log_dir / f, "a") as fh:
            fh.write(json.dumps(rec) + "\n")

    def evaluate(self, wfs, tasks, seeds) -> dict:
        from tau.hooks import register_workflow

        names = {}
        for wf in wfs:
            names[wf] = register_workflow(wf)
        rows = self.ev.run([(names[wf], t, s) for wf in wfs for t in tasks for s in seeds])
        return rows, names

    def stats(self, rows, name, tasks, seeds, weights=None):
        g = per_task(rows, name, tasks, seeds)
        succ = st.fmean(g.values())
        wsucc = sum(weights[t] * g[t] for t in tasks) if weights else succ
        tok = mean_of(rows, name, tasks, seeds, "agent_tokens")
        return {"g": g, "succ": succ, "wsucc": wsucc, "tokens": tok, "fit": wsucc - self.lam * tok / 1000.0,
                "calls": mean_of(rows, name, tasks, seeds, "agent_calls"),
                "hooks": hook_rates(rows, name, tasks, seeds)}

    def candidates(self, wf):
        from tau.hooks import EDIT_KINDS, propose_edit, wf_key

        out = []
        for kind in EDIT_KINDS:
            e = propose_edit(wf, kind, self.rng, self.writes, self.tried)
            if e is not None:
                self.tried.add(wf_key(e[1]))
                out.append((kind, e[0], e[1]))
        return out

    def step(self, wf, base_fit, seeds, weights, rnd, step_i, budget=None):
        """One greedy step: one candidate per edit kind, all evaluated on train; returns (best wf, best fit) or
        (None, base_fit) if none improves by more than MIN_GAIN."""
        from tau.hooks import wf_key, wf_to_json

        cands = self.candidates(wf)
        if budget is not None:
            cands = cands[: max(0, budget - self.train_evals)]
        if not cands:
            return None, base_fit, 0
        rows, names = self.evaluate([c[2] for c in cands], self.train, seeds)
        self.train_evals += len(cands)
        best = (None, base_fit)
        for kind, desc, c in cands:
            s = self.stats(rows, names[c], self.train, seeds, weights)
            self.log("candidates.jsonl", {"mode": self.mode, "seed": self.seed, "round": rnd, "step": step_i,
                                          "edit_kind": kind, "edit": desc, "structure": wf_key(c),
                                          "workflow": wf_to_json(c), "train_seeds": seeds, "train_fit": s["fit"],
                                          "weighted_success": s["wsucc"], "success": s["succ"],
                                          "agent_tokens": s["tokens"], "agent_calls": s["calls"],
                                          "hooks": s["hooks"], "base_fit": base_fit})
            if s["fit"] > best[1] + MIN_GAIN and (best[0] is None or s["fit"] > best[1]):
                best = (c, s["fit"])
        return best[0], best[1], len(cands)

    # ---- staged boosting ----------------------------------------------------------------------------------------
    def boost(self):
        from tau.hooks import wf_key, wf_to_json

        base = base_seeds()
        st_seeds, sh_seeds = base, base
        cur: tuple = ()
        self.tried.add(wf_key(cur))
        stall, history = 0, []
        carried = None
        for rnd in range(ROUNDS):
            rows, names = self.evaluate([cur], self.train, st_seeds)
            self.evaluate([cur], self.heldout, sh_seeds)
            cur_tr = self.stats(rows, names[cur], self.train, st_seeds)
            w = residual_weights(cur_tr["g"])
            cur_fit = sum(w[t] * cur_tr["g"][t] for t in self.train) - self.lam * cur_tr["tokens"] / 1000.0
            wf, fit, n_c = cur, cur_fit, 0
            for step_i in range(STEPS_PER_ROUND):
                nxt, f, n = self.step(wf, fit, st_seeds, w, rnd, step_i)
                n_c += n
                if nxt is None:
                    break
                wf, fit = nxt, f
            rec = {"round": rnd, "current": wf_key(cur), "candidate": wf_key(wf), "candidate_wf": wf_to_json(wf),
                   "train_seeds": st_seeds, "heldout_seeds": sh_seeds, "weights": w, "current_fit": cur_fit,
                   "candidate_fit": fit, "n_candidates": n_c}
            if wf == cur:
                rec.update(accepted=False, reason="no candidate improved train fitness by > MIN_GAIN")
            else:
                rows, names = self.evaluate([cur, wf], self.heldout, sh_seeds)
                gc = per_task(rows, names[cur], self.heldout, sh_seeds)
                gw = per_task(rows, names[wf], self.heldout, sh_seeds)
                diffs = [gw[t] - gc[t] for t in self.heldout]
                lo = p10(diffs)
                rec.update(heldout_gain=st.fmean(diffs), heldout_p10=lo, heldout_cur=st.fmean(gc.values()),
                           heldout_cand=st.fmean(gw.values()),
                           wtl=[sum(d > 1e-12 for d in diffs), sum(abs(d) <= 1e-12 for d in diffs),
                                sum(d < -1e-12 for d in diffs)], accepted=lo > 0)
            if rec["accepted"]:
                cur, stall = wf, 0
                self.draws += 1
                sh_seeds = fresh_seeds(f"tau-search:{self.mode}:{self.seed}:heldout:{self.draws}")
                rows, names = self.evaluate([cur], self.heldout, sh_seeds)
                carried = st.fmean(per_task(rows, names[cur], self.heldout, sh_seeds).values())
                rec.update(fresh_heldout_seeds=sh_seeds, carried_heldout=carried)
            else:
                stall += 1
                self.draws += 1
                st_seeds = fresh_seeds(f"tau-search:{self.mode}:{self.seed}:train:{self.draws}")
                sh_seeds = fresh_seeds(f"tau-search:{self.mode}:{self.seed}:heldout:{self.draws}")
                rec.update(new_train_seeds=st_seeds, new_heldout_seeds=sh_seeds)
            rec["train_evals_so_far"] = self.train_evals
            self.log("rounds.jsonl", rec)
            history.append(rec)
            if stall >= PATIENCE:
                break
        return cur, {"mode": "boost", "seed": self.seed, "rounds": history, "train_evals": self.train_evals,
                     "carried_heldout": carried, "lam": self.lam}

    # ---- no-stage ablation ----------------------------------------------------------------------------------------
    def global_search(self, budget: int):
        from tau.hooks import wf_key

        seeds = base_seeds()
        cur: tuple = ()
        self.tried.add(wf_key(cur))
        rows, names = self.evaluate([cur], self.train, seeds)
        fit = self.stats(rows, names[cur], self.train, seeds)["fit"]
        steps = []
        i = 0
        while self.train_evals < budget:
            nxt, f, n = self.step(cur, fit, seeds, None, "global", i, budget=budget)
            steps.append({"step": i, "from": wf_key(cur), "to": None if nxt is None else wf_key(nxt), "fit": f,
                          "n_candidates": n, "train_evals_so_far": self.train_evals})
            self.log("rounds.jsonl", steps[-1])
            i += 1
            if nxt is None:                             # no improving candidate (or budget spent): stop (fit_global)
                break
            cur, fit = nxt, f
        return cur, {"mode": "global", "seed": self.seed, "steps": steps, "train_evals": self.train_evals,
                     "budget": budget, "lam": self.lam}


def prep(ev: Evaluator, out: Path):
    splits = load_splits()
    base = base_seeds()
    noise = fresh_seeds("tau-search:prep:noise")
    first8 = splits["train"][:8]
    jobs = [("llm_agent", t, s) for t in splits["train"] + splits["heldout"] for s in base]
    jobs += [("tau_H4_policy_arg_check", t, s) for t in first8 for s in base]
    jobs += [("llm_agent", t, s) for t in splits["train"] for s in noise]
    rows = ev.run(jobs, save_sim=True)
    b0 = mean_of(rows, "llm_agent", first8, base, "agent_tokens")
    h4 = mean_of(rows, "tau_H4_policy_arg_check", first8, base, "agent_tokens")
    lam = 0.02 * 1000.0 / (h4 - b0) if h4 > b0 else 0.0
    tr_a = per_task(rows, "llm_agent", splits["train"], base)
    tr_b = per_task(rows, "llm_agent", splits["train"], noise)
    diffs = [tr_b[t] - tr_a[t] for t in splits["train"]]
    res = {"base_seeds": base, "noise_seeds": noise, "lam": lam, "lam_rule": "0.02*1000/(H4 - B0 agent tokens per "
           "conversation, first 8 train tasks x 4 base seeds) (boost/common.py calibrate_lam with H4 as the hand "
           "workflow)", "h4_tokens_first8": h4, "b0_tokens_first8": b0,
           "b0_train": st.fmean(tr_a.values()),
           "b0_heldout": st.fmean(per_task(rows, "llm_agent", splits["heldout"], base).values()),
           "noise": {"b0_train_seedsA": st.fmean(tr_a.values()), "b0_train_seedsB": st.fmean(tr_b.values()),
                     "mean_diff": st.fmean(diffs), "sd_task_diff": st.pstdev(diffs), "p10": p10(diffs),
                     "abs_task_diff_mean": st.fmean(abs(d) for d in diffs),
                     "wtl": [sum(d > 0 for d in diffs), sum(d == 0 for d in diffs), sum(d < 0 for d in diffs)]}}
    json.dump(res, open(out / "prep.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["prep", "boost", "global", "pair"], required=True,
                    help="pair = boost then global with the same seed, in one job")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(tr.ROOT / "runs" / "tau_retail" / "search"))
    ap.add_argument("--api-base", default="")
    ap.add_argument("--cache-dir", default=str(tr.ROOT / "cache" / "tau"))
    ap.add_argument("--workers", type=int, default=None, help="concurrent conversations (default 48 per server)")
    ap.add_argument("--budget", type=int, default=None, help="global: train candidate evaluations (default: the "
                    "boost run with the same seed)")
    ap.add_argument("--max-tasks", type=int, default=None, help="smoke tests only")
    ap.add_argument("--trials", type=int, default=4, help="smoke tests only")
    args = ap.parse_args(argv)
    global N_TRIALS, MAX_TASKS
    N_TRIALS, MAX_TASKS = args.trials, args.max_tasks
    from loguru import logger

    logger.remove()
    logger.add(sys.stderr, level="ERROR")
    out = Path(args.out)
    bases = [b for b in args.api_base.split(",") if b]
    modes = ["boost", "global"] if args.mode == "pair" else [args.mode]
    for mode in modes:
        sub = out / ("prep" if mode == "prep" else f"{mode}_s{args.seed}")
        ev = Evaluator(sub, bases, args.workers or max(1, len(bases)) * 48, args.cache_dir)
        t0 = time.time()
        if mode == "prep":
            prep(ev, sub)
        else:
            lam = json.load(open(out / "prep" / "prep.json"))["lam"]
            s = Search(ev, mode, args.seed, lam, sub)
            if mode == "boost":
                wf, info = s.boost()
            else:
                budget = args.budget or json.load(open(out / f"boost_s{args.seed}" / "result.json"))["train_evals"]
                wf, info = s.global_search(budget)
            from tau.hooks import wf_key, wf_to_json
            info.update(final=wf_key(wf), final_wf=wf_to_json(wf), new_conversations=ev.n_new,
                        seconds=round(time.time() - t0))
            json.dump(info, open(sub / "result.json", "w"), indent=1)
            print(json.dumps({k: info[k] for k in ("final", "train_evals", "new_conversations", "seconds")}),
                  flush=True)
        print(f"{mode} done in {time.time() - t0:.0f}s, new conversations {ev.n_new}, new calls {ev.lc.new_calls}",
              flush=True)
        ev.pool.shutdown()


if __name__ == "__main__":
    main()
