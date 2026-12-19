"""Run tau2 conversations for one or more methods on a split, several trials per task, with checkpoint/resume.

Unit = (method, task, trial). Each unit builds tau2's own text orchestrator (environment, agent, user simulator) and
runs ``tau2.runner.simulation.run_simulation`` - the benchmark's loop and evaluator, unmodified. Every model call
goes through tau.llm (local model only, cached, routed by task). Per unit we save the SimulationRun JSON and one
summary line in <out>/checkpoint.jsonl; a restarted run skips finished units and replays the cached calls of the
unfinished ones.

Scoring: the conversation is scored with EvaluationType.ENV (the DB check; retail has no env assertions), which
needs no judge model. The NL-assertion part of the official reward (reward_basis DB + NL_ASSERTION) is scored
afterwards from the saved trajectories by ``tau.score`` once the judge is decided (it is the only part that needs
a model other than the agent/user).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TAU2 = ROOT / "third_party" / "tau2-bench"
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")   # no download of LiteLLM's price list
os.environ["LITELLM_MODE"] = "PRODUCTION"                       # LiteLLM must not load any .env file (credentials)
_DATA = TAU2 / "data"
if not _DATA.exists():
    # a git worktree has no third_party/ (the tau2 clone is untracked): use the data of the installed (editable) tau2
    import importlib.util as _ilu
    _spec = _ilu.find_spec("tau2")
    if _spec is not None and _spec.origin:
        _DATA = Path(_spec.origin).resolve().parents[2] / "data"
os.environ.setdefault("TAU2_DATA_DIR", str(_DATA))
sys.path[:0] = [str(ROOT)]

from tau import llm as tl  # noqa: E402

MODEL = f"openai/{tl.MODEL_ALIAS}"
# Agent: thinking on, temperature 0.7 (user plan). User simulator: its own fixed settings, never changed between
# methods (user decision 2026-11-29, third setting; docs/IMPLEMENTATION_NOTES_tau.md T8): thinking on,
# temperature 0.6, top_p 0.95, top_k 20 (Qwen's recommended thinking-mode sampling), max_tokens 16384, seeded with
# the trial seed; empty / cut-off replies are retried with the next seed by tau.llm (at most 2). Only the reply text
# (not the thinking) enters tau2's conversation (vLLM's qwen3 reasoning parser).
AGENT_ARGS = {"temperature": 0.7, "max_tokens": 16384,
              "extra_body": {"chat_template_kwargs": {"enable_thinking": True}}, "metadata": {"tau_role": "agent"}}
USER_ARGS = {"temperature": 0.6, "top_p": 0.95, "max_tokens": 16384,
             "extra_body": {"top_k": 20, "chat_template_kwargs": {"enable_thinking": True}},
             "metadata": {"tau_role": "user"}}
# External simulator pilot (user plan 2026-12-03, Part A): the same sampling where the API takes it (temperature 0.6,
# top_p 0.95, max_tokens 16384, trial seed); top_k and the Qwen thinking switch do not apply.
EXT_USER_ARGS = {"temperature": 0.6, "top_p": 0.95, "max_tokens": 16384, "metadata": {"tau_role": "user"}}
# Local gpt-oss-120b user simulator pilot (user plan 2026-12-05): OpenAI's recommended sampling for gpt-oss
# (temperature 1.0, top_p 1.0), reasoning effort medium (its default), max_tokens 16384, seeded with the trial seed
# (retries move the seed as for the other simulators); served by our own vLLM (no key; "EMPTY" placeholder).
GPTOSS_USER_ARGS = {"temperature": 1.0, "top_p": 1.0, "max_tokens": 16384,
                    "extra_body": {"reasoning_effort": "medium"}, "metadata": {"tau_role": "user"}}
# gemini-2.5-flash user simulator through the relay (user plan 2026-12-08): Google's default sampling for the model
# (temperature 1.0, top_p 0.95), max_tokens 16384, seeded with the trial seed where the API honours it; fixed for
# the whole project. Calls are cached; the returned model name of every call is checked (LocalCompletion.version_file).
GEMINI_USER_ARGS = {"temperature": 1.0, "top_p": 0.95, "max_tokens": 16384, "metadata": {"tau_role": "user"}}
AGENT_ROLES = {"agent", "agent_vote", "h1_check", "h2_plan", "h3_check", "h_tracker", "h_confirm", "h_reflect"}
LIMIT_REASONS = {"max_steps", "too_many_errors", "timeout", "context_window_exceeded"}


def trial_seeds(n: int, base: int = 300) -> list[int]:
    """The seeds `tau2 run --num-trials n` uses with its default --seed 300 (runner/batch.py)."""
    random.seed(base)
    return [random.randint(0, 1000000) for _ in range(n)]


def load_split(name: str) -> list[str]:
    return json.load(open(ROOT / "configs" / "tau_retail_splits.json"))["splits"][name]


def is_malformed_tool_msg(content: str) -> bool:
    c = content or ""
    return c.startswith("Error: ") and ("not found" in c.lower() and "tool" in c.lower()
                                        or "validation error" in c.lower() or "unexpected keyword" in c.lower()
                                        or "missing" in c.lower() and "argument" in c.lower())


def summarize(sim, meter, exc: Exception | None, task) -> dict:
    from tau2.data_model.message import AssistantMessage, ToolMessage, UserMessage

    msgs = sim.messages if sim is not None else []
    agent_msgs = [m for m in msgs if isinstance(m, AssistantMessage)]
    tool_calls = sum(len(m.tool_calls or []) for m in agent_msgs)
    text_tool = sum(1 for m in agent_msgs if "<tool_call>" in (m.content or ""))
    bad_tool = sum(1 for m in msgs if isinstance(m, ToolMessage) and m.requestor == "assistant" and m.error
                   and is_malformed_tool_msg(m.content))
    exc_kind = None
    if exc is not None:
        exc_kind = ("limit" if isinstance(exc, tl.ContextLimit) else
                    "malformed" if isinstance(exc, json.JSONDecodeError) else "other")
    term = sim.termination_reason.value if sim is not None and hasattr(sim.termination_reason, "value") else (
        sim.termination_reason if sim is not None else None)
    ri = sim.reward_info if sim is not None else None
    db = (ri.db_check.db_match if ri is not None and ri.db_check is not None else None)
    db_reward = ri.reward if ri is not None else 0.0
    if exc is not None:
        db_reward = 0.0
    nl = list(task.evaluation_criteria.nl_assertions or []) if task.evaluation_criteria else []
    out = {"termination": term if exc is None else f"exception:{exc_kind}", "db_reward": db_reward, "db_match": db,
           "needs_nl": bool(nl) and "NL_ASSERTION" in [str(getattr(b, "value", b)) for b in
                                                       task.evaluation_criteria.reward_basis],
           "agent_tokens": meter.tokens(AGENT_ROLES), "user_tokens": meter.tokens({"user"}),
           "agent_completion_tokens": sum(c["completion_tokens"] for c in meter.calls if c["role"] in AGENT_ROLES),
           "agent_calls": meter.n(AGENT_ROLES), "user_calls": meter.n({"user"}),
           "calls_by_role": {r: meter.n({r}) for r in sorted({c["role"] for c in meter.calls})},
           "truncated": sum(c["finish_reason"] == "length" for c in meter.calls),
           "tool_calls": tool_calls, "turns": sum(1 for m in msgs if isinstance(m, UserMessage) and not
                                                  m.is_tool_call()),
           "messages": len(msgs), "malformed_text_tool_calls": text_tool, "malformed_tool_errors": bad_tool,
           "sim_retries": sum(1 for e in meter.events if isinstance(e, dict) and e.get("kind") == "sim_retry"),
           "events": meter.events, "error": None if exc is None else f"{type(exc).__name__}: {str(exc)[:300]}"}
    out["malformed_any"] = bool(text_tool or bad_tool or exc_kind == "malformed")
    return out


def category(s: dict, reward: float) -> str:
    """How a conversation ends (fixed before looking at results; docs/IMPLEMENTATION_NOTES_tau.md T3)."""
    if reward >= 1.0:
        return "success"
    if s["termination"] in LIMIT_REASONS or s["termination"] == "exception:limit":
        return "limit_reached"
    if s["malformed_any"]:
        return "malformed_tool_call"
    if s["db_match"] is False:
        return "wrong_final_db"
    return "other"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", default="B0")
    ap.add_argument("--split", default="test")
    ap.add_argument("--trials", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None, help="first N tasks of the split")
    ap.add_argument("--tasks", default=None, help="comma list of task ids (overrides --split/--limit)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--api-base", default="", help="comma list of OpenAI-compatible endpoints (…/v1)")
    ap.add_argument("--cache-dir", default=str(ROOT / "cache" / "tau"))
    ap.add_argument("--tag", default="kvfp8-h200")
    ap.add_argument("--workers", type=int, default=None, help="concurrent conversations (default 32 per server)")
    ap.add_argument("--cache-only", action="store_true")
    ap.add_argument("--max-steps", type=int, default=200)
    ap.add_argument("--max-errors", type=int, default=10)
    ap.add_argument("--keep-prompts", action="store_true", help="save every agent-side prompt (leak test)")
    ap.add_argument("--workflows", default=None, help="JSON file {name: hook list} (tau.hooks); these names can "
                    "be used in --methods")
    ap.add_argument("--user-model", default=None, help="external user simulator (LiteLLM id, e.g. "
                    "openai/deepseek-v4-flash); needs --allow-external-user and OPENAI_API_KEY / OPENAI_BASE_URL in "
                    "the environment (never read or written here; LiteLLM reads the key). Agent stays local.")
    ap.add_argument("--allow-external-user", action="store_true")
    ap.add_argument("--user-local-base", default=None, help="local gpt-oss-120b user simulator: base URL of our own "
                    "vLLM server (no key, no external service)")
    ap.add_argument("--seeds", default=None, help="comma list of trial seeds (overrides --trials; cache-only replays "
                    "of search evaluations)")
    args = ap.parse_args(argv)
    if args.user_model and not args.user_local_base:
        if not (args.allow_external_user and os.environ.get("OPENAI_API_KEY") and os.environ.get("OPENAI_BASE_URL")):
            sys.exit("external user simulator needs --allow-external-user and OPENAI_API_KEY / OPENAI_BASE_URL in "
                     "the environment; stopping (no key is looked for elsewhere).")

    from loguru import logger

    logger.remove()
    logger.add(sys.stderr, level="WARNING")
    from tau2.data_model.simulation import TextRunConfig
    from tau2.evaluator.evaluator import EvaluationType
    from tau2.registry import registry
    from tau2.runner.build import build_text_orchestrator
    from tau2.runner.simulation import run_simulation

    from tau.agents import METHODS, agent_name, register

    out = Path(args.out)
    (out / "sims").mkdir(parents=True, exist_ok=True)
    bases = [b for b in args.api_base.split(",") if b]
    if args.user_local_base:
        args.user_model = "openai/gpt-oss-120b"
    lc = tl.install(tl.LocalCompletion(args.cache_dir, bases, args.tag, call_log=str(out / "calls.jsonl"),
                                       cache_only=args.cache_only, retry_log=str(out / "sim_retries.jsonl"),
                                       external_models=frozenset({args.user_model} if args.user_model else ())))
    user_model, user_args = MODEL, USER_ARGS
    if args.user_local_base:
        base = args.user_local_base.rstrip("/")
        lc.external_kwargs = {"api_base": base if base.endswith("/v1") else base + "/v1", "api_key": "EMPTY"}
        user_model, user_args = args.user_model, GPTOSS_USER_ARGS
    elif args.user_model:
        base = os.environ["OPENAI_BASE_URL"].rstrip("/")
        lc.external_kwargs = {"api_base": base if base.endswith("/v1") else base + "/v1"}
        user_model, user_args = args.user_model, (GEMINI_USER_ARGS if "gemini" in args.user_model else EXT_USER_ARGS)
        lc.version_file = str(Path(args.out) / "served_versions.json")
    register("retail")
    tasks = {t.id: t for t in registry.get_tasks_loader("retail")(None)}
    ids = args.tasks.split(",") if args.tasks else load_split(args.split)[: args.limit]
    lc.assign(ids)
    methods = args.methods.split(",")
    from tau.hooks import register_workflow, wf_from_json
    hook_wfs = json.load(open(args.workflows)) if args.workflows else {}
    agent_of = {}
    for m in methods:
        if m in hook_wfs:
            agent_of[m] = register_workflow(wf_from_json(hook_wfs[m]))
        else:
            assert m in METHODS, m
            agent_of[m] = agent_name(m)
    seeds = [int(x) for x in args.seeds.split(",")] if args.seeds else trial_seeds(args.trials)
    args.trials = len(seeds)
    ck = out / "checkpoint.jsonl"
    done = set()
    if ck.exists():
        for line in open(ck):
            try:
                r = json.loads(line)
                done.add((r["method"], r["task"], r["trial"]))
            except (json.JSONDecodeError, KeyError):
                pass
    units = [(m, t, k) for m in methods for k in range(args.trials) for t in ids if (m, t, k) not in done]
    json.dump({"methods": methods, "tasks": ids, "trials": args.trials, "seeds": seeds, "agent_args": AGENT_ARGS,
               "user_args": user_args, "user_model": user_model, "model": MODEL, "api_base": bases, "tag": args.tag,
               "max_steps": args.max_steps, "max_errors": args.max_errors, "workflows": hook_wfs},
              open(out / "run_config.json", "w"), indent=1)
    print(f"{len(units)} units to run ({len(done)} done) on {len(bases)} servers", flush=True)

    def cfg_for(m: str, seed: int) -> TextRunConfig:
        return TextRunConfig(domain="retail", agent=agent_of[m], llm_agent=MODEL, llm_args_agent=AGENT_ARGS,
                             user="user_simulator", llm_user=user_model, llm_args_user=user_args,
                             max_steps=args.max_steps, max_errors=args.max_errors, seed=seed, num_trials=1)

    def one(u):
        m, tid, k = u
        task = tasks[tid]
        with tl.conversation(tid, keep_prompts=args.keep_prompts) as meter:
            sim, exc = None, None
            t0 = time.time()
            try:
                orch = build_text_orchestrator(cfg_for(m, seeds[k]), task, seed=seeds[k])
                sim = run_simulation(orch, evaluation_type=EvaluationType.ENV)
            except (tl.ExternalModelRefused, LookupError):
                raise
            except RuntimeError as e:
                if str(e).startswith("server ") or str(e).startswith("HTTP 5"):
                    raise
                exc = e
            except Exception as e:  # noqa: BLE001 - a conversation that crashes is a failed conversation
                exc = e
            s = summarize(sim, meter, exc, task)
            s["seconds"] = round(time.time() - t0, 1)
            if exc is not None:
                s["traceback"] = traceback.format_exception(exc)[-3:]
        if sim is not None:
            (out / "sims" / m).mkdir(exist_ok=True)
            (out / "sims" / m / f"{tid}_{k}.json").write_text(sim.model_dump_json())
        if args.keep_prompts:
            (out / "sims" / m).mkdir(exist_ok=True)
            (out / "sims" / m / f"{tid}_{k}.prompts.json").write_text(json.dumps(
                [(r, p) for r, p in meter.prompts if r in AGENT_ROLES], ensure_ascii=False))
        return {"method": m, "task": tid, "trial": k, "seed": seeds[k], **s}

    lock = threading.Lock()
    workers = args.workers or max(1, len(bases)) * 32
    t0 = time.time()
    n = 0
    with ThreadPoolExecutor(max_workers=workers) as ex, open(ck, "a") as f:
        futs = [ex.submit(one, u) for u in units]
        for fu in as_completed(futs):
            r = fu.result()
            with lock:
                f.write(json.dumps(r) + "\n")
                f.flush()
            n += 1
            if n % 20 == 0 or n == len(futs):
                print(f"  {n}/{len(futs)} units, new calls {lc.new_calls}, {(time.time() - t0) / 60:.1f} min",
                      flush=True)
    print(f"done: {n} units, new calls {lc.new_calls}, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
