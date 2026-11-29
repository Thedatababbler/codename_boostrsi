"""Official scoring of saved conversations: tau2's own ``evaluate_simulation`` with EvaluationType.ALL (reward =
product over the task's reward_basis: DB check x NL assertions for retail), run on the SimulationRun JSONs that
tau.run saved. The NL assertions are graded by the benchmark's default judge (tau2.config.DEFAULT_LLM_NL_ASSERTIONS,
an OpenAI model): this is the only model call allowed to leave the cluster, and only with --allow-official-judge,
after the user has set the key in the environment (never read here). Judge calls are cached like all others.
Without the flag, tasks that need NL assertions get reward=None ('nl_pending') and only the DB reward is known.

    python -m tau.score --run runs/tau_retail/b0 [--allow-official-judge]

Judge model (user decision 2026-11-29): tau2's default gpt-5.4-mini is not served by the user's OpenAI-compatible
endpoint, so --judge-model replaces it at run time (module attribute of tau2's NL evaluator; tau2's files, prompt
and judge arguments - reasoning_effort low - unchanged). The endpoint comes from OPENAI_BASE_URL (+ /v1) and the
key from OPENAI_API_KEY, both from the environment of the calling shell. With a non-default judge the reward is
"DB x NL (<judge> judge)", not tau2's official reward; every score row records the judge.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

from tau import run as tr  # noqa: F401  (sets env + sys.path)
from tau import llm as tl


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--cache-dir", default=str(tr.ROOT / "cache" / "tau"))
    ap.add_argument("--allow-official-judge", action="store_true", help="allow the NL judge's external calls")
    ap.add_argument("--judge-model", default=None, help="LiteLLM model id, e.g. openai/deepseek-v4-flash "
                    "(default: tau2's DEFAULT_LLM_NL_ASSERTIONS)")
    args = ap.parse_args(argv)
    from loguru import logger

    logger.remove()
    logger.add(sys.stderr, level="ERROR")
    from tau2.config import DEFAULT_LLM_NL_ASSERTIONS
    from tau2.data_model.semantic_communication import CommunicateScoring
    from tau2.data_model.simulation import SimulationRun
    from tau2.evaluator.evaluator import EvaluationType, evaluate_simulation
    from tau2.registry import registry

    if args.allow_official_judge and not os.environ.get("OPENAI_API_KEY"):
        sys.exit("OPENAI_API_KEY is not set in this shell's environment; stopping (no key is looked for elsewhere).")
    import tau2.evaluator.evaluator_nl_assertions as nlmod

    judge = args.judge_model or DEFAULT_LLM_NL_ASSERTIONS
    nlmod.DEFAULT_LLM_NL_ASSERTIONS = judge
    bare = judge.split("/")[-1]
    ext = (frozenset({judge, f"openai/responses/{bare}", f"openai/{bare}"}) if args.allow_official_judge
           else frozenset())
    lc = tl.install(tl.LocalCompletion(args.cache_dir, [], "kvfp8-h200", cache_only=not args.allow_official_judge,
                                       external_models=ext))
    base = os.environ.get("OPENAI_BASE_URL")
    if base:
        lc.external_kwargs = {"api_base": base.rstrip("/") + ("" if base.rstrip("/").endswith("/v1") else "/v1")}
    tasks = {t.id: t for t in registry.get_tasks_loader("retail")(None)}
    run = Path(args.run)
    rows = [json.loads(x) for x in open(run / "checkpoint.jsonl")]
    out = []
    for r in rows:
        task = tasks[r["task"]]
        p = run / "sims" / r["method"] / f"{r['task']}_{r['trial']}.json"
        rec = {k: r[k] for k in ("method", "task", "trial")}
        if not p.exists():                                        # the conversation crashed: reward 0
            rec.update(reward=0.0, nl_reward=None, source="no_simulation")
        elif not r["needs_nl"]:
            rec.update(reward=r["db_reward"], nl_reward=None, source="db_only_basis")
        elif not args.allow_official_judge:
            rec.update(reward=None, nl_reward=None, source="nl_pending")
        else:
            sim = SimulationRun.model_validate_json(p.read_text())
            traj = "\n".join(f"{m.role}: {m.content}" for m in sim.messages)   # what the judge reads
            rec["trajectory_sha256"] = hashlib.sha256(traj.encode()).hexdigest()
            n0 = lc.external_calls
            ri = evaluate_simulation(sim, task, EvaluationType.ALL, solo_mode=False, domain="retail",
                                     communicate_scoring=CommunicateScoring())
            nl = ri.reward_breakdown.get("NL_ASSERTION") if ri.reward_breakdown else None
            rec.update(reward=ri.reward, nl_reward=nl, db_reward=r["db_reward"], source="official_all",
                       judge=judge, judge_calls=lc.external_calls - n0)
        out.append(rec)
    with open(run / "scores.jsonl", "w") as f:
        for x in out:
            f.write(json.dumps(x) + "\n")
    pend = sum(x["source"] == "nl_pending" for x in out)
    j = {"judge": judge, "judge_api_base": lc.external_kwargs.get("api_base"), "judge_calls_total": lc.external_calls, "judge_calls_new": lc.external_new,
         "judge_prompt_tokens": lc.external_tokens[0], "judge_completion_tokens": lc.external_tokens[1]}
    json.dump(j, open(run / "judge_usage.json", "w"), indent=1)
    print(f"scored {len(out)} conversations; nl_pending {pend}; {j}")


if __name__ == "__main__":
    main()
