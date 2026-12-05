"""Second boosting search over hook workflows on tau2 retail (user plan 2026-12-05; docs/IMPLEMENTATION_NOTES_tau.md
T16).

Fixed: agent local Qwen3-14B (tau/run.py AGENT_ARGS), user simulator deepseek-v4-flash (the T14 code path; the key is
read by LiteLLM from the environment only), DB-only reward (EvaluationType.ENV), no judge. Library: tau.hooks.LIBRARY
(policy_check, arg_check, confirm_guard (fixed), calc_first, vote(3) at before_write_call, prefetch); edits, write-tool
scope and the 5-hook limit as before (tau.hooks.propose_edit).

Trial seeds: tau.run.trial_seeds(8) for every workflow on train and heldout (the T15 seeds, so B0 / arg_check / H1 /
H4 conversations come from the cache); the 8 extension seeds are trial_seeds(16)[8:].

boost (serial boosting), search seed s, up to ROUNDS rounds, patience PATIENCE:
  1. the current workflow on train (8 trials): per-task success g, residual weights w = 1/(0.1 + g) capped at 5x the
     mean, normalised (as T12);
  2. up to N_CANDS structurally distinct candidates, each one random legal edit of the current workflow (edit kind
     drawn uniformly, retried until N_CANDS new structures or TRIES draws; no structure is evaluated twice in a
     search), scored on train: fitness = sum_i w_i * success_i (DB-only, no token term);
  3. the best candidate (highest fitness, ties: first drawn) goes to heldout against the current workflow, paired per
     task over the same 8 trial seeds; p10 = one-sided 10th percentile of the mean paired gain (percentile bootstrap
     over tasks, 2000 resamples, seed 0):
       p10 > +0.02 -> accept;  p10 < -0.02 -> reject;  otherwise 8 more trials for both once, decide at 16: accept iff
       p10 > 0.
     (The user's rule: accept if p10 > 0 at 8; if p10 is between -0.02 and +0.02, add 8 trials once and decide at 16.
     Read so that every p10 in [-0.02, +0.02], small positive ones included, is decided at 16.)
  4. accepted -> the candidate becomes the current workflow; rejected -> one more stall.
global (the no-stage ablation), same seed: the same library, candidate generator and rng (so its first candidate set
  is the boost run's first set), unweighted train success as fitness, no rounds or heldout until the end: each step
  draws up to N_CANDS new candidates from the current workflow and moves to the best if it beats the current train
  success; it stops when it has used exactly as many train candidate evaluations as boost with the same seed. Its final
  workflow then has to pass the same heldout gate against B0 (step 3); if it fails, the ablation's result is B0.
Every candidate and every decision is logged (candidates.jsonl, rounds.jsonl); every conversation result is stored
(evals.jsonl) and every model call cached, so a restarted job replays exactly.

    python -m tau.search2 --mode pair --seed 0 --out runs/tau_retail/search2 --user-model openai/deepseek-v4-flash \
        --allow-external-user --api-base ...
"""
from __future__ import annotations

import argparse
import json
import os
import random
import statistics as st
import sys
import time
from pathlib import Path

from tau import run as tr
from tau.search import Evaluator, hook_rates, load_splits, mean_of, p10, per_task, residual_weights

ROUNDS, PATIENCE, N_CANDS, TRIES = 4, 2, 4, 400
BAND = 0.02
SEEDS8 = tr.trial_seeds(16)[:8]
SEEDS_EXT = tr.trial_seeds(16)[8:]
assert SEEDS8 == tr.trial_seeds(8)


class Search2:
    def __init__(self, ev: Evaluator, mode: str, seed: int, log_dir: Path, max_tasks=None, trials=8):
        from tau.agents import write_tools

        self.ev, self.mode, self.seed = ev, mode, seed
        self.writes = write_tools("retail")
        self.rng = random.Random(f"tau-search2:{seed}")         # same for boost and global: same first candidates
        self.log_dir = log_dir
        log_dir.mkdir(parents=True, exist_ok=True)
        for f in ("candidates.jsonl", "rounds.jsonl"):
            (log_dir / f).write_text("")
        self.tried: set = set()
        self.train_evals = 0
        sp = load_splits()
        self.train, self.heldout = sp["train"][:max_tasks], sp["heldout"][:max_tasks]
        self.s8, self.sext = SEEDS8[:trials], SEEDS_EXT[:trials]

    def log(self, f, rec):
        with open(self.log_dir / f, "a") as fh:
            fh.write(json.dumps(rec) + "\n")

    def evaluate(self, wfs, tasks, seeds):
        from tau.hooks import register_workflow

        names = {wf: register_workflow(wf) for wf in wfs}
        return self.ev.run([(names[wf], t, s) for wf in wfs for t in tasks for s in seeds]), names

    def candidates(self, wf):
        from tau.hooks import EDIT_KINDS, LIBRARY, propose_edit, wf_key

        out = []
        for _ in range(TRIES):
            if len(out) >= N_CANDS:
                break
            kind = self.rng.choice(EDIT_KINDS)
            e = propose_edit(wf, kind, self.rng, self.writes, self.tried, library=LIBRARY)
            if e is None:
                continue
            self.tried.add(wf_key(e[1]))
            out.append((kind, e[0], e[1]))
        return out

    def score_candidates(self, cur, weights, tag):
        """Draw and score up to N_CANDS candidates on train; returns (list of (kind, desc, wf, stats), best index)."""
        from tau.hooks import wf_key, wf_to_json

        cands = self.candidates(cur)
        if self.mode == "global":
            cands = cands[: max(0, self.budget - self.train_evals)]
        if not cands:
            return [], None
        rows, names = self.evaluate([c[2] for c in cands], self.train, self.s8)
        self.train_evals += len(cands)
        out = []
        for kind, desc, c in cands:
            g = per_task(rows, names[c], self.train, self.s8)
            succ = st.fmean(g.values())
            fit = sum(weights[t] * g[t] for t in self.train) if weights else succ
            s = {"success": succ, "fit": fit, "tokens": mean_of(rows, names[c], self.train, self.s8, "agent_tokens"),
                 "calls": mean_of(rows, names[c], self.train, self.s8, "agent_calls"),
                 "hooks": hook_rates(rows, names[c], self.train, self.s8)}
            self.log("candidates.jsonl", {"mode": self.mode, "seed": self.seed, **tag, "edit_kind": kind, "edit": desc,
                                          "from": wf_key(cur), "structure": wf_key(c), "workflow": wf_to_json(c),
                                          "train_fit": fit, "train_success": succ, "agent_tokens": s["tokens"],
                                          "agent_calls": s["calls"], "hooks": s["hooks"],
                                          "train_evals_so_far": self.train_evals})
            out.append((kind, desc, c, s))
        best = max(range(len(out)), key=lambda i: (out[i][3]["fit"], -i))
        return out, best

    def gate(self, cur, cand):
        """Paired per-task heldout gain of cand over cur: 8 trials, the +-BAND extension to 16 once."""
        rows, names = self.evaluate([cur, cand], self.heldout, self.s8)
        gc, gw = per_task(rows, names[cur], self.heldout, self.s8), per_task(rows, names[cand], self.heldout, self.s8)
        d8 = [gw[t] - gc[t] for t in self.heldout]
        lo8 = p10(d8)
        rec = {"heldout_gain_8": st.fmean(d8), "heldout_p10_8": lo8, "heldout_cur_8": st.fmean(gc.values()),
               "heldout_cand_8": st.fmean(gw.values()), "wtl_8": wtl(d8)}
        if lo8 > BAND:
            rec.update(accepted=True, decided_at=8)
        elif lo8 < -BAND:
            rec.update(accepted=False, decided_at=8)
        else:
            seeds = self.s8 + self.sext
            rows, names = self.evaluate([cur, cand], self.heldout, seeds)
            gc, gw = per_task(rows, names[cur], self.heldout, seeds), per_task(rows, names[cand], self.heldout, seeds)
            d16 = [gw[t] - gc[t] for t in self.heldout]
            lo16 = p10(d16)
            rec.update(heldout_gain_16=st.fmean(d16), heldout_p10_16=lo16, heldout_cur_16=st.fmean(gc.values()),
                       heldout_cand_16=st.fmean(gw.values()), wtl_16=wtl(d16), accepted=lo16 > 0, decided_at=16)
        return rec

    # ---- staged boosting -------------------------------------------------------------------------------------------
    def boost(self):
        from tau.hooks import wf_key, wf_to_json

        cur, stall, hist = (), 0, []
        self.tried.add(wf_key(cur))
        for rnd in range(ROUNDS):
            rows, names = self.evaluate([cur], self.train, self.s8)
            g = per_task(rows, names[cur], self.train, self.s8)
            w = residual_weights(g)
            cur_fit = sum(w[t] * g[t] for t in self.train)
            cands, bi = self.score_candidates(cur, w, {"round": rnd})
            rec = {"round": rnd, "current": wf_key(cur), "current_train_success": st.fmean(g.values()),
                   "current_fit": cur_fit, "weights": w, "n_candidates": len(cands)}
            if bi is None:
                rec.update(accepted=False, reason="no new candidate structure")
                stall = PATIENCE
            else:
                kind, desc, cand, s = cands[bi]
                rec.update(candidate=wf_key(cand), candidate_wf=wf_to_json(cand), edit=desc, candidate_fit=s["fit"],
                           candidate_train_success=s["success"], **self.gate(cur, cand))
                if rec["accepted"]:
                    cur, stall = cand, 0
                else:
                    stall += 1
            rec["train_evals_so_far"] = self.train_evals
            self.log("rounds.jsonl", rec)
            hist.append(rec)
            if stall >= PATIENCE:
                break
        return cur, {"rounds": hist}

    # ---- no-stage ablation -----------------------------------------------------------------------------------------
    def global_search(self, budget: int):
        from tau.hooks import wf_key, wf_to_json

        self.budget = budget
        cur = ()
        self.tried.add(wf_key(cur))
        rows, names = self.evaluate([cur], self.train, self.s8)
        fit = st.fmean(per_task(rows, names[cur], self.train, self.s8).values())
        steps, i = [], 0
        while self.train_evals < budget:
            cands, bi = self.score_candidates(cur, None, {"step": i})
            if bi is None:
                steps.append({"step": i, "stop": "no new candidate structure"})
                break
            moved = cands[bi][3]["fit"] > fit
            rec = {"step": i, "from": wf_key(cur), "best": wf_key(cands[bi][2]), "best_fit": cands[bi][3]["fit"],
                   "current_fit": fit, "moved": moved, "train_evals_so_far": self.train_evals}
            if moved:
                cur, fit = cands[bi][2], cands[bi][3]["fit"]
            self.log("rounds.jsonl", rec)
            steps.append(rec)
            i += 1
        final = {"final_before_gate": wf_key(cur), "final_before_gate_wf": wf_to_json(cur)}
        if cur:
            g = self.gate((), cur)
            final.update(gate=g)
            if not g["accepted"]:
                cur = ()
        self.log("rounds.jsonl", {"final": final})
        return cur, {"steps": steps, **final}


def wtl(d):
    return [sum(x > 1e-12 for x in d), sum(abs(x) <= 1e-12 for x in d), sum(x < -1e-12 for x in d)]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["boost", "global", "pair"], required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(tr.ROOT / "runs" / "tau_retail" / "search2"))
    ap.add_argument("--api-base", default="")
    ap.add_argument("--cache-dir", default=str(tr.ROOT / "cache" / "tau"))
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--user-model", default=None)
    ap.add_argument("--allow-external-user", action="store_true")
    ap.add_argument("--max-tasks", type=int, default=None, help="smoke tests only")
    ap.add_argument("--trials", type=int, default=8, help="smoke tests only")
    args = ap.parse_args(argv)
    if args.user_model and not (args.allow_external_user and os.environ.get("OPENAI_API_KEY")
                                and os.environ.get("OPENAI_BASE_URL")):
        sys.exit("external user simulator needs --allow-external-user and OPENAI_API_KEY / OPENAI_BASE_URL in the "
                 "environment; stopping (no key is looked for elsewhere).")
    from loguru import logger

    logger.remove()
    logger.add(sys.stderr, level="ERROR")
    out = Path(args.out)
    bases = [b for b in args.api_base.split(",") if b]
    for mode in (["boost", "global"] if args.mode == "pair" else [args.mode]):
        sub = out / f"{mode}_s{args.seed}"
        ev = Evaluator(sub, bases, args.workers or max(1, len(bases)) * 48, args.cache_dir,
                       user_model=args.user_model)
        t0 = time.time()
        s = Search2(ev, mode, args.seed, sub, args.max_tasks, args.trials)
        if mode == "boost":
            wf, info = s.boost()
        else:
            budget = json.load(open(out / f"boost_s{args.seed}" / "result.json"))["train_evals"]
            wf, info = s.global_search(budget)
            info["budget"] = budget
        from tau.hooks import wf_key, wf_to_json

        info.update(mode=mode, seed=args.seed, final=wf_key(wf), final_wf=wf_to_json(wf), train_evals=s.train_evals,
                    new_conversations=ev.n_new, new_calls=ev.lc.new_calls, sim_calls=ev.lc.external_calls,
                    sim_new_calls=ev.lc.external_new, sim_tokens=ev.lc.external_tokens,
                    seconds=round(time.time() - t0))
        json.dump(info, open(sub / "result.json", "w"), indent=1)
        print(json.dumps({k: info[k] for k in ("mode", "final", "train_evals", "new_conversations", "seconds")}),
              flush=True)
        ev.pool.shutdown()


if __name__ == "__main__":
    main()
