"""Running conversations (graph agents and the hand-written tau agents) and the external model calls of the method.

TauEval: one LocalCompletion for the whole driver (tau.llm: local Qwen routed by task, disk cache, external simulator
through LiteLLM with the relay endpoint OPENAI_BASE_URL - LiteLLM reads the key from the environment; this code
never reads it), the served-version guard (<out>/served_versions.json; the process aborts if the served model name
of the external model changes), and a store of conversation results keyed by (agent, domain, task, seed): a result
is computed once and reused (resume after a time limit; the control of a round is the current graph's own result).
Simulator settings are those of tau/run.py (GEMINI_USER_ARGS for gemini; trial seed), so the base graph's
conversations are the B0 pre-check's conversations (same cache keys) where seeds overlap.

ExtLLM: planner and failure-classifier calls through LocalCompletion._external (cached, version-checked), fixed
settings, a deterministic seed per call; every call is logged with role, tokens, served model and cache hit.
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
import traceback
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tau import run as tr  # noqa: F401 - sets TAU2_DATA_DIR / LiteLLM env before tau2 is imported
from tau import llm as tl

GEMINI = "openai/gemini-2.5-flash"
DEEPSEEK = "openai/deepseek-v4-flash"     # user 2026-12-10: back to deepseek for simulator, planner, classifier
# planner: one call per round (plus one fix); sampling as the deepseek simulator (temperature 0.6, top_p 0.95), seeded
PLANNER_ARGS = {"temperature": 0.6, "top_p": 0.95, "max_tokens": 32768}
# classifier: greedy (temperature 0), seeded; short JSON output (thinking tokens count against max_tokens)
CLASSIFIER_ARGS = {"temperature": 0.0, "max_tokens": 32768}   # 8192 truncated 2/23 deepseek replies (thinking)


def refuse(model: str):
    """deepseek was barred 2026-12-05..10; the user lifted the bar on 2026-12-10 (back to deepseek)."""
    return None


class ExtLLM:
    def __init__(self, lc: tl.LocalCompletion, model: str, log_path: Path):
        refuse(model)
        self.lc, self.model, self.log_path = lc, model, Path(log_path)
        self.lock = threading.Lock()
        self.usage: dict = {}                 # role -> {"calls", "prompt_tokens", "completion_tokens", "new"}
        self.seen_inputs: list = []           # (role, messages) of every call in this process (leak test)

    def chat(self, messages: list[dict], role: str, seed: int, settings: dict) -> dict:
        kw = {**settings, "seed": int(seed)}
        key = tl.request_key(self.model, messages, None, None, dict(kw), "external")
        hit = self.lc.cache.get(key) is not None
        t0 = time.time()
        resp = self.lc._external(self.model, messages, None, None, raw=True, **kw)
        u = resp.get("usage") or {}
        content = resp["choices"][0]["message"].get("content") or ""
        rec = {"t": time.time(), "role": role, "seed": int(seed), "hit": hit, "seconds": round(time.time() - t0, 2),
               "prompt_tokens": u.get("prompt_tokens") or 0, "completion_tokens": u.get("completion_tokens") or 0,
               "served": resp.get("model"), "finish": resp["choices"][0].get("finish_reason")}
        with self.lock:
            self.seen_inputs.append((role, messages))
            r = self.usage.setdefault(role.split(":")[0], {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0,
                                                            "new": 0})
            r["calls"] += 1
            r["new"] += not hit
            r["prompt_tokens"] += rec["prompt_tokens"]
            r["completion_tokens"] += rec["completion_tokens"]
            with open(self.log_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
        return {"content": content, "usage": {"prompt_tokens": rec["prompt_tokens"],
                                              "completion_tokens": rec["completion_tokens"]}, "served": rec["served"]}


class Store:
    """Append-only JSONL of conversation results keyed by (agent, domain, task, seed); first write wins."""

    def __init__(self, path: Path):
        self.path, self.rows, self.lock = Path(path), {}, threading.Lock()
        if self.path.exists():
            for line in open(self.path):
                try:
                    r = json.loads(line)
                    self.rows.setdefault((r["agent"], r["domain"], r["task"], r["seed"]), r)
                except (json.JSONDecodeError, KeyError):
                    pass

    def get(self, k):
        return self.rows.get(k)

    def put(self, r):
        k = (r["agent"], r["domain"], r["task"], r["seed"])
        with self.lock:
            if k in self.rows:
                return self.rows[k]
            self.rows[k] = r
            with open(self.path, "a") as f:
                f.write(json.dumps(r) + "\n")
            return r


def compact_messages(msgs) -> list[dict]:
    from tau2.data_model.message import AssistantMessage, ToolMessage, UserMessage

    out = []
    for m in msgs:
        if isinstance(m, UserMessage):
            out.append({"role": "customer", "content": m.content})
        elif isinstance(m, AssistantMessage):
            out.append({"role": "agent", "content": m.content,
                        "tool_calls": [{"id": tc.id, "name": tc.name, "arguments": tc.arguments}
                                       for tc in (m.tool_calls or [])]})
        elif isinstance(m, ToolMessage):
            out.append({"role": "tool", "id": m.id, "content": m.content, "error": bool(m.error)})
    return out


def render_transcript(conv: list[dict], max_tool_chars: int = 1200, max_chars: int = 9000) -> str:
    """Customer / agent / tool lines of a saved conversation (the same view the agent had; no task information)."""
    lines = []
    for m in conv:
        if m["role"] == "customer":
            lines.append(f"customer: {m['content']}")
        elif m["role"] == "agent":
            for tc in m.get("tool_calls") or []:
                lines.append(f"agent tool call: {tc['name']}({json.dumps(tc['arguments'], ensure_ascii=False)})")
            if m.get("content"):
                lines.append(f"agent: {m['content']}")
        else:
            c = m.get("content") or ""
            lines.append(f"tool result{' (error)' if m.get('error') else ''}: "
                         + (c if len(c) <= max_tool_chars else c[:max_tool_chars] + " ...[cut]"))
    txt = "\n".join(lines)
    if len(txt) > max_chars:
        txt = txt[: max_chars // 2] + "\n...[middle of the conversation cut]...\n" + txt[-max_chars // 2:]
    return txt


class TauEval:
    def __init__(self, out: Path, bases: list[str], cache_dir: str, tag: str = "kvfp8-h200",
                 user_model: str | None = GEMINI, planner_model: str = GEMINI, workers: int | None = None,
                 cache_only: bool = False, keep_prompts: bool = False, max_steps: int = 200, max_errors: int = 10):
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        refuse(user_model or "")
        refuse(planner_model)
        self.lc = tl.install(tl.LocalCompletion(cache_dir, bases, tag, call_log=str(self.out / "calls.jsonl"),
                                                cache_only=cache_only, retry_log=str(self.out / "sim_retries.jsonl"),
                                                external_models=frozenset({user_model} if user_model else ())))
        # every external call (simulator, planner, classifier) is version-checked against the first one seen
        self.lc.version_file = str(self.out / "served_versions.json")
        base = os.environ.get("OPENAI_BASE_URL", "").rstrip("/")
        if base:
            self.lc.external_kwargs = {"api_base": base if base.endswith("/v1") else base + "/v1"}
        if user_model:
            self.user_model = user_model
            self.user_args = tr.GEMINI_USER_ARGS if "gemini" in user_model else tr.EXT_USER_ARGS
        else:                                  # tests only: the local simulator (tau/run.py USER_ARGS)
            self.user_model, self.user_args = tr.MODEL, tr.USER_ARGS
        self.ext = ExtLLM(self.lc, planner_model, self.out / "ext_calls.jsonl")
        self.max_steps, self.max_errors = max_steps, max_errors
        self.keep_prompts = keep_prompts
        self.store = Store(self.out / "evals.jsonl")
        self.workers = workers or max(1, len(bases)) * 32
        self.pool = ThreadPoolExecutor(max_workers=self.workers)
        self.tasks: dict = {}
        self.n_new = 0
        self.sim_lock = threading.Lock()
        from tau.agents import register
        register("retail")

    def need_endpoint(self):
        """The relay endpoint is required for any real external call (not for cache-only replays / tests)."""
        if not self.lc.external_kwargs and not self.lc.cache_only:
            sys.exit("OPENAI_BASE_URL is not set: the simulator / planner / classifier endpoint is needed; stopping "
                     "(no key or endpoint is looked for elsewhere).")

    def domain_tasks(self, domain: str) -> dict:
        if domain not in self.tasks:
            from tau2.registry import registry
            self.tasks[domain] = {t.id: t for t in registry.get_tasks_loader(domain)(None)}
        return self.tasks[domain]

    def assign(self, ids_by_domain: dict):
        self.lc.assign([self.route(d, t) for d, ids in ids_by_domain.items() for t in ids])

    @staticmethod
    def route(domain, tid):
        return tid if domain == "retail" else f"{domain}:{tid}"

    def conv_path(self, agent, domain, tid, seed) -> Path:
        return self.out / "convs" / agent / f"{domain}_{tid}_{seed}.json"

    def _one(self, agent: str, domain: str, tid: str, seed: int):
        from tau2.data_model.message import AssistantMessage
        from tau2.data_model.simulation import TextRunConfig
        from tau2.evaluator.evaluator import EvaluationType
        from tau2.runner.build import build_text_orchestrator
        from tau2.runner.simulation import run_simulation

        task = self.domain_tasks(domain)[tid]
        cfg = TextRunConfig(domain=domain, agent=agent, llm_agent=tr.MODEL, llm_args_agent=tr.AGENT_ARGS,
                            user="user_simulator", llm_user=self.user_model, llm_args_user=self.user_args,
                            max_steps=self.max_steps, max_errors=self.max_errors, seed=seed, num_trials=1)
        t0 = time.time()
        with tl.conversation(self.route(domain, tid), keep_prompts=self.keep_prompts) as meter:
            sim, exc = None, None
            try:
                sim = run_simulation(build_text_orchestrator(cfg, task, seed=seed), evaluation_type=EvaluationType.ENV)
            except (tl.ExternalModelRefused, LookupError):
                raise
            except RuntimeError as e:
                if str(e).startswith(("server ", "HTTP 5")):
                    raise                       # infrastructure failure: the job stops (resumable), not a failure
                exc = e
            except Exception as e:  # noqa: BLE001 - a crashed conversation is a failed conversation
                exc = e
            s = tr.summarize(sim, meter, exc, task)
        events = s.pop("events")
        tok, calls = Counter(), Counter()
        for c in meter.calls:
            tok[c["role"]] += (c["prompt_tokens"] or 0) + (c["completion_tokens"] or 0)
            calls[c["role"]] += 1
        served = sorted({c.get("served") for c in meter.calls if c["role"] == "user" and c.get("served")})
        sim_calls = [{"agent": agent, "domain": domain, "task": tid, "seed": seed, "role": "simulator",
                      "prompt_tokens": c["prompt_tokens"], "completion_tokens": c["completion_tokens"],
                      "served": c.get("served"), "hit": c["hit"]} for c in meter.calls if c["role"] == "user"]
        with self.sim_lock, open(self.out / "sim_calls.jsonl", "a") as f:   # one line per simulator call
            for c in sim_calls:
                f.write(json.dumps(c) + "\n")
        prog, skill, verdicts, execs, votes, fallback = Counter(), Counter(), {}, Counter(), 0, 0
        for e in events:
            if not isinstance(e, dict):
                continue
            k = e.get("kind")
            if k == "tool":
                (prog if e["who"] == "program" else skill)[e["tool"]] += 1
            elif k == "check":
                verdicts[e["node"]] = verdicts.get(e["node"], "") + ("y" if e["verdict"] == "yes" else "n")
            elif k == "pass":
                for nid, _o in e["trace"]:
                    execs[nid] += 1
            elif k == "vote":
                votes += 1
            elif k == "fallback_act":
                fallback += 1
        msgs = sim.messages if sim is not None else []
        agent_tools = Counter(tc.name for m in msgs if isinstance(m, AssistantMessage) for tc in (m.tool_calls or []))
        row = {"agent": agent, "domain": domain, "task": tid, "seed": seed, "db_reward": s["db_reward"],
               "success": bool(s["db_reward"] >= 1.0 - 1e-9), "termination": s["termination"], "error": s["error"],
               "tokens_by_role": dict(tok), "calls_by_role": dict(calls),
               "agent_side_tokens": sum(v for r, v in tok.items() if r != "user"),
               "agent_side_calls": sum(v for r, v in calls.items() if r != "user"),
               "user_tokens": tok.get("user", 0), "user_calls": calls.get("user", 0), "served_user_models": served,
               "tool_calls_agent": dict(agent_tools), "tool_calls_program": dict(prog),
               "tool_calls_skill": dict(skill), "check_verdicts": verdicts, "node_execs": dict(execs),
               "votes": votes, "fallback_act": fallback, "turns": s["turns"], "messages": s["messages"],
               "malformed_any": s["malformed_any"], "sim_retries": s["sim_retries"],
               "seconds": round(time.time() - t0, 1)}
        if exc is not None:
            row["traceback"] = traceback.format_exception(exc)[-2:]
        p = self.conv_path(agent, domain, tid, seed)
        p.parent.mkdir(parents=True, exist_ok=True)
        rec = {"agent": agent, "domain": domain, "task": tid, "seed": seed, "success": row["success"],
               "termination": row["termination"], "messages": compact_messages(msgs)}
        if self.keep_prompts:
            rec["agent_prompts"] = [(r, pm) for r, pm in meter.prompts if r != "user"]
        p.write_text(json.dumps(rec, ensure_ascii=False, default=str))
        self.n_new += 1
        return self.store.put(row)

    def run(self, units) -> dict:
        """units: iterable of (agent, domain, task, seed). Returns {unit: row}; finished units come from the store."""
        units = list(dict.fromkeys(units))
        out, futs = {}, {}
        for u in units:
            r = self.store.get(u)
            if r is not None:
                out[u] = r
            else:
                futs[u] = self.pool.submit(self._one, *u)
        n0 = len(futs)
        t0 = time.time()
        for i, (u, f) in enumerate(futs.items()):
            try:
                out[u] = f.result()
            except BaseException:
                for g in futs.values():         # stop the queue: the job ends and is resumed from the store
                    g.cancel()
                raise
            if (i + 1) % 50 == 0 or i + 1 == n0:
                print(f"    {i + 1}/{n0} new conversations ({len(units) - n0} from the store), "
                      f"{(time.time() - t0) / 60:.1f} min", flush=True)
        return out

    def conversation(self, row) -> dict:
        p = self.conv_path(row["agent"], row["domain"], row["task"], row["seed"])
        return json.loads(p.read_text()) if p.exists() else {"messages": []}
