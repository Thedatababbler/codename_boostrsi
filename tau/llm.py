"""Every model call of a tau2 run goes through one seam: ``tau2.utils.llm_utils.completion`` (the LiteLLM function that
tau2's ``generate`` calls for the agent, the user simulator and the evaluator's NL-assertion judge). ``install()``
replaces that module attribute at run time with ``LocalCompletion`` (no file of the benchmark is changed):

* only the local model is served; any other model name raises ``ExternalModelRefused`` (no external API, no key);
* a call is answered from a disk cache keyed on (model, settings, full message list, tools, tool_choice, seed, tag).
  The record is the raw OpenAI-compatible response, so a cached replay rebuilds the same ``AssistantMessage``.
  Writes are safe across processes and nodes (lockf shard lock + link(), first write wins - same scheme as
  ``boosttopo.llm.CachedLLM._write_first``);
* a miss is sent over HTTP to one of several identical vLLM servers, chosen by the conversation's task (round robin
  over the sorted task ids), so a task's requests always go to one server; the server never enters the key;
* the caller's role (agent / user / one of our extra steps) travels in ``metadata={"tau_role": ...}``, which LiteLLM
  treats as a non-provider parameter; it is not sent and not in the key. Every call (hit or miss) is recorded in the
  current conversation's ``Meter`` (tokens per role), every real call in ``calls.jsonl``.
"""
from __future__ import annotations

import contextlib
import contextvars
import fcntl
import hashlib
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

MODEL_ALIAS = "qwen3-14b"                 # vLLM --served-model-name
LOCAL_MODELS = {f"openai/{MODEL_ALIAS}", MODEL_ALIAS}
MAX_MODEL_LEN = 40960                     # vLLM --max-model-len (same on every server)
KEY_FIELDS = ("temperature", "top_p", "max_tokens", "max_completion_tokens", "extra_body", "stop", "seed",
              "presence_penalty", "frequency_penalty", "response_format")


SIM_RETRIES = 2


def _bad_sim_reply(resp: dict) -> str | None:
    """'empty' (no reply text, no tool call) or 'cut_in_thinking' (stopped by max_tokens inside <think>)."""
    m = resp["choices"][0]["message"]
    content = m.get("content") or ""
    if m.get("tool_calls"):
        return None
    if "<think>" in content and "</think>" not in content:
        return "cut_in_thinking"
    if not content.strip():
        return "cut_in_thinking" if resp["choices"][0].get("finish_reason") == "length" else "empty"
    return None


class ExternalModelRefused(RuntimeError):
    """A model other than the local one was requested (e.g. the benchmark's default NL-assertion judge)."""


class ContextLimit(RuntimeError):
    """The prompt leaves too little room for an answer under --max-model-len."""


# --- per-conversation context -------------------------------------------------------------------------------------
@dataclass
class Meter:
    calls: list = field(default_factory=list)   # dicts: role, prompt/completion tokens, hit, finish_reason, malformed
    prompts: list = field(default_factory=list)  # (role, messages) of every call, kept only when keep_prompts is set
    events: list = field(default_factory=list)   # checks, revisions, votes (tau.agents)
    keep_prompts: bool = False

    def tokens(self, roles=None) -> int:
        return sum(c["prompt_tokens"] + c["completion_tokens"] for c in self.calls
                   if roles is None or c["role"] in roles)

    def n(self, roles=None) -> int:
        return sum(1 for c in self.calls if roles is None or c["role"] in roles)


CURRENT_TASK: contextvars.ContextVar[str | None] = contextvars.ContextVar("tau_task", default=None)
CURRENT_METER: contextvars.ContextVar[Meter | None] = contextvars.ContextVar("tau_meter", default=None)


@contextlib.contextmanager
def conversation(task_id: str, keep_prompts: bool = False):
    m = Meter(keep_prompts=keep_prompts)
    t1, t2 = CURRENT_TASK.set(task_id), CURRENT_METER.set(m)
    try:
        yield m
    finally:
        CURRENT_TASK.reset(t1)
        CURRENT_METER.reset(t2)


# --- cache ----------------------------------------------------------------------------------------------------------
@contextlib.contextmanager
def _shard_lock(d: Path):
    with open(d / ".lock", "a+") as f:
        fcntl.lockf(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.lockf(f, fcntl.LOCK_UN)


class DiskCache:
    def __init__(self, root: str | Path):
        self.root = Path(root)

    def path(self, key: str) -> Path:
        return self.root / key[:2] / f"{key}.json"

    @staticmethod
    def read(path: Path):
        if not path.exists():
            return None
        try:
            rec = json.loads(path.read_text(encoding="utf-8"))
            rec["response"]["choices"]
            return rec
        except (json.JSONDecodeError, KeyError, TypeError):
            return None

    def get(self, key: str):
        return self.read(self.path(key))

    def put_first(self, key: str, rec: dict) -> dict:
        """Store rec unless a valid record exists (then return that one): lockf on the shard + atomic link()."""
        path = self.path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.{os.uname().nodename}.{os.getpid()}.{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
        try:
            with _shard_lock(path.parent):
                old = self.read(path)
                if old is not None:
                    return old
                try:
                    os.link(tmp, path)
                except FileExistsError:
                    old = self.read(path)
                    if old is not None:
                        return old
                    os.replace(tmp, path)
                except OSError:
                    os.replace(tmp, path)
                return rec
        finally:
            if tmp.exists():
                tmp.unlink()


def clean_messages(messages: list[dict]) -> list[dict]:
    """LiteLLM-format messages -> plain OpenAI chat messages (drop None tool_calls and the extra 'name' key LiteLLM
    puts on each tool call). This is what is sent and what the key hashes."""
    out = []
    for m in messages:
        m = {k: v for k, v in m.items() if v is not None or k == "content"}
        if m.get("tool_calls"):
            m["tool_calls"] = [{"id": t["id"], "type": "function",
                                "function": {"name": t["function"]["name"],
                                             "arguments": t["function"]["arguments"]}} for t in m["tool_calls"]]
        else:
            m.pop("tool_calls", None)
        out.append(m)
    return out


def request_key(model: str, messages: list[dict], tools, tool_choice, settings: dict, tag: str) -> str:
    blob = json.dumps({"model": model, "messages": messages, "tools": tools, "tool_choice": tool_choice,
                       "settings": settings, "tag": tag}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode()).hexdigest()


class LocalCompletion:
    def __init__(self, cache_dir: str, api_bases: list[str], tag: str, call_log: str | None = None,
                 cache_only: bool = False, timeout: float = 1800.0, min_answer_tokens: int = 1024,
                 external_models: frozenset = frozenset(), retry_log: str | None = None):
        self.cache = DiskCache(cache_dir)
        self.retry_log = retry_log
        self.bases = [b.rstrip("/") for b in api_bases]
        self.tag = tag
        self.call_log = call_log
        self.cache_only = cache_only
        self.timeout = timeout
        self.min_answer = min_answer_tokens
        self.owner: dict[str, int] = {}
        # Models allowed to leave the cluster (only tau.score's official NL judge, once the user has set the key
        # in the environment; this code never reads it - LiteLLM does). Their calls are cached the same way.
        self.external = frozenset(external_models)
        self.external_kwargs: dict = {}
        self.real_completion = None
        self.external_calls = self.external_new = 0
        self.external_tokens = [0, 0]
        self._lock = threading.Lock()
        self.new_calls = 0

    def assign(self, task_ids):
        """Round robin over the sorted task ids: balanced, and each task's requests go to one server."""
        self.owner = {t: i % max(1, len(self.bases)) for i, t in enumerate(sorted(set(task_ids), key=_task_sort))}

    def _server(self) -> int:
        t = CURRENT_TASK.get()
        if t is None or not self.bases:
            return 0
        if t not in self.owner:
            with self._lock:
                self.owner.setdefault(t, int(hashlib.sha256(t.encode()).hexdigest(), 16) % len(self.bases))
        return self.owner[t]

    # the signature LiteLLM's completion is called with by tau2.utils.llm_utils._generate_once
    def __call__(self, model: str, messages: list[dict], tools=None, tool_choice=None, **kwargs):
        role = (kwargs.get("metadata") or {}).get("tau_role", "unknown")
        meter = CURRENT_METER.get()
        if model in self.external:
            if role != "user":                           # the judge (no conversation meter, no retry guard)
                return self._external(model, messages, tools, tool_choice, **kwargs)
            # external user simulator (Part A pilot): same retry guard as the local simulator; tokens metered
            settings = dict(kwargs)
            fetch = lambda st_: self._external(model, messages, tools, tool_choice, meter=meter, raw=True, **st_)
        else:
            if model not in LOCAL_MODELS:
                raise ExternalModelRefused(f"model {model!r} is not the local model; external APIs are not used")
            msgs = clean_messages(messages)
            settings = {k: kwargs[k] for k in KEY_FIELDS if kwargs.get(k) is not None}
            if meter is not None and meter.keep_prompts:
                meter.prompts.append((role, msgs))
            fetch = lambda st_: self._local(msgs, tools, tool_choice, st_, role, meter)
        resp = fetch(settings)
        # Simulator guard (user decision 2026-11-29; our wrapper, not tau2): an empty reply, or one cut off inside
        # its thinking, is retried with the next seed (seed+1, seed+2), at most SIM_RETRIES times; every retry is
        # logged. If it still fails, the empty reply goes back to tau2, which ends the conversation (simulator crash).
        r = 0
        while role == "user" and r < SIM_RETRIES and _bad_sim_reply(resp) and "seed" in settings:
            r += 1
            why = _bad_sim_reply(resp)
            settings = {**settings, "seed": settings["seed"] + 1}
            if meter is not None:
                meter.events.append({"kind": "sim_retry", "retry": r, "reason": why, "seed": settings["seed"]})
            if self.retry_log:
                with self._lock, open(self.retry_log, "a") as f:
                    f.write(json.dumps({"task": CURRENT_TASK.get(), "retry": r, "reason": why,
                                        "new_seed": settings["seed"], "t": time.time()}) + "\n")
            resp = fetch(settings)
        from litellm import ModelResponse as _MR
        return _MR(**resp)

    def _local(self, msgs, tools, tool_choice, settings, role, meter) -> dict:
        key = request_key(MODEL_ALIAS, msgs, tools, tool_choice, settings, self.tag)
        rec = self.cache.get(key)
        hit = rec is not None
        if not hit:
            if self.cache_only:
                raise LookupError(f"cache miss in cache-only mode (role {role})")
            rec = self.cache.put_first(key, self._call(msgs, tools, tool_choice, settings, role))
        resp = rec["response"]
        u = resp.get("usage") or {}
        ch = resp["choices"][0]
        content = ch["message"].get("content") or ""
        malformed = "<tool_call>" in content and not ch["message"].get("tool_calls")
        if meter is not None:
            meter.calls.append({"role": role, "prompt_tokens": u.get("prompt_tokens", 0),
                                "completion_tokens": u.get("completion_tokens", 0), "hit": hit,
                                "finish_reason": ch.get("finish_reason"), "malformed": malformed,
                                "max_tokens_used": rec.get("max_tokens_used")})
        return resp

    def _external(self, model, messages, tools, tool_choice, meter=None, raw=False, **kwargs):
        from litellm import ModelResponse

        kw = {k: v for k, v in kwargs.items() if k != "metadata"}
        settings = {k: (v if isinstance(v, (str, int, float, bool, type(None), dict, list)) else str(v))
                    for k, v in kw.items() if k not in ("num_retries",)}
        # The judge prompt is a fixed function of (assertions, rendered trajectory), so this key is the user's
        # (judge model, assertions, trajectory hash) plus the judge's own (official, unchanged) settings.
        key = request_key(model, messages, tools, tool_choice, settings, "external")
        rec = self.cache.get(key)
        hit = rec is not None
        if rec is None:
            if self.cache_only:
                raise LookupError(f"cache miss in cache-only mode (external {model})")
            # endpoint (not part of the key; the key is never touched here - LiteLLM reads it from the environment)
            for attempt in range(6):                  # transient proxy errors are retried, not scored as failures
                try:
                    r = self.real_completion(model=model, messages=messages, tools=tools, tool_choice=tool_choice,
                                             **kw, **self.external_kwargs)
                    break
                except Exception as e:  # noqa: BLE001
                    if attempt == 5:
                        raise RuntimeError(f"server external {model} failed: {type(e).__name__}") from None
                    time.sleep(10 * (attempt + 1))
            rec = self.cache.put_first(key, {"response": r.to_dict(), "external": model})
            with self._lock:
                self.external_new += 1
        self.check_version(model, rec["response"])
        u = rec["response"].get("usage") or {}
        with self._lock:
            self.external_calls += 1
            self.external_tokens[0] += u.get("prompt_tokens") or 0
            self.external_tokens[1] += u.get("completion_tokens") or 0
        if meter is not None:
            ch = rec["response"]["choices"][0]
            meter.calls.append({"role": "user", "prompt_tokens": u.get("prompt_tokens") or 0,
                                "completion_tokens": u.get("completion_tokens") or 0, "hit": hit,
                                "finish_reason": ch.get("finish_reason"), "malformed": False,
                                "max_tokens_used": None, "external": model,
                                "served": rec["response"].get("model")})   # the version the provider reports
        return rec["response"] if raw else ModelResponse(**rec["response"])

    # ---- served-version guard (user 2026-12-08): every external call's returned model name / version is recorded;
    # if it ever differs from the first one seen for that requested model in this run, the job is aborted (no mixing
    # of versions in one comparison). version_file is set by the driver (one JSON file per run directory).
    version_file = None

    def check_version(self, model: str, resp: dict):
        if not self.version_file:
            return
        served = {"model": resp.get("model"), "system_fingerprint": resp.get("system_fingerprint")}
        with self._lock:
            vf = Path(self.version_file)
            seen = json.load(open(vf)) if vf.exists() else {}
            first = seen.get(model)
            if first is None:
                seen[model] = {**served, "first_seen": time.time()}
                tmp = vf.with_suffix(".tmp")
                json.dump(seen, open(tmp, "w"), indent=1)
                tmp.replace(vf)
                return
            if first.get("model") != served["model"]:
                msg = (f"ABORT: served version changed for {model}: first {first.get('model')!r}, now "
                       f"{served['model']!r} (user rule 2026-12-08: do not mix versions)")
                with open(vf.with_name("VERSION_ABORT.txt"), "a") as f:
                    f.write(msg + "\n")
                print(msg, flush=True)
                import os
                os._exit(17)

    def _call(self, msgs, tools, tool_choice, settings, role) -> dict:
        body = {"model": MODEL_ALIAS, "messages": msgs, **{k: v for k, v in settings.items() if k != "extra_body"},
                **(settings.get("extra_body") or {})}
        if tools:
            body["tools"] = tools
            body["tool_choice"] = tool_choice or "auto"
        srv = self._server()
        url = self.bases[srv] + "/chat/completions"
        mt = body.get("max_tokens")
        t0 = time.time()
        attempt = cuts = 0
        resp = None
        while resp is None:
            try:
                resp = _post(url, body, self.timeout)
            except urllib.error.HTTPError as e:
                text = e.read().decode("utf-8", "replace")
                n, exact = _prompt_tokens_from_error(text) if e.code == 400 else (None, False)
                if n is not None and mt and cuts < 4:
                    cuts += 1
                    if exact:                          # same request, the answer budget cut to what fits
                        room = MAX_MODEL_LEN - n - 16
                        if room < self.min_answer:
                            raise ContextLimit(f"prompt {n} tokens leaves {room} < {self.min_answer}") from None
                        body["max_tokens"] = room
                    elif body.get("max_tokens") != self.min_answer:
                        body["max_tokens"] = self.min_answer   # count not exact: try the smallest answer budget
                    else:
                        raise ContextLimit(f"prompt longer than {MAX_MODEL_LEN - self.min_answer} tokens") from None
                    continue
                if n is not None:
                    raise ContextLimit(text[:300]) from None
                if e.code >= 500 and attempt < 5:
                    attempt += 1
                    time.sleep(5 * attempt)
                    continue
                raise RuntimeError(f"HTTP {e.code}: {text[:500]}") from None
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                if attempt < 5:
                    attempt += 1
                    time.sleep(10 * attempt)
                    continue
                raise RuntimeError(f"server {url} unreachable: {e}") from None
        dt = time.time() - t0
        with self._lock:
            self.new_calls += 1
        if self.call_log:
            u = resp.get("usage") or {}
            line = json.dumps({"role": role, "task": CURRENT_TASK.get(), "server": srv, "seconds": round(dt, 2),
                               "prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens"),
                               "finish_reason": resp["choices"][0].get("finish_reason"), "t_end": time.time(),
                               "max_tokens_used": body.get("max_tokens")})
            with self._lock, open(self.call_log, "a") as f:
                f.write(line + "\n")
        return {"response": resp, "max_tokens_used": body.get("max_tokens")}


def _post(url: str, body: dict, timeout: float) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def _prompt_tokens_from_error(text: str) -> tuple[int | None, bool]:
    """(prompt tokens, exact?) from vLLM's context-length errors; (None, False) for any other error.
    vLLM 0.19 says '... your prompt contains [at least ]N input tokens ...' (exact unless 'at least'), or
    '... your prompt contains N characters ...' (no token count: not exact)."""
    if "maximum context length" not in text:
        return None, False
    m = re.search(r"contains (at least )?(\d+) input tokens", text) or re.search(r"request has (\d+) input tokens", text)
    if m and m.re.pattern.startswith("contains"):
        return int(m.group(2)), m.group(1) is None
    if m:
        return int(m.group(1)), True
    return 0, False


def _task_sort(t: str):
    return (0, int(t)) if str(t).isdigit() else (1, str(t))


_INSTALLED: LocalCompletion | None = None


def install(lc: LocalCompletion) -> LocalCompletion:
    """Point tau2's LLM seam at the local, cached model (runtime attribute swap; benchmark files unchanged)."""
    global _INSTALLED
    import litellm
    import tau2.utils.llm_utils as lu

    # a zero price for the local model, so tau2's cost bookkeeping does not fail on an unknown model
    litellm.register_model({m: {"input_cost_per_token": 0.0, "output_cost_per_token": 0.0,
                                "litellm_provider": "openai", "mode": "chat"} for m in (MODEL_ALIAS, *LOCAL_MODELS)})
    lc.real_completion = lu.completion
    lu.completion = lc
    _INSTALLED = lc
    return lc


def installed() -> LocalCompletion | None:
    return _INSTALLED
