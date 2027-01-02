"""Chat client for the local gpt-oss-120b servers with native tool calls (vLLM --tool-call-parser openai).

Sampling as in the earlier Frontier-Eng runs (feng/llm.py): temperature 1.0, top_p 1.0, reasoning effort medium,
max_tokens 32768; a node may override temperature / reasoning effort (its sampling parameters). Every call is
appended to calls.jsonl (role, usage, seconds; not the text). Retries move the seed on.
"""
from __future__ import annotations

import http.client
import itertools
import json
import threading
import time
import urllib.error
import urllib.request

from feng.llm import MODEL, SAMPLING


class ToolLLM:
    def __init__(self, bases: list[str], log_path=None, model: str | None = None, sampling: dict | None = None,
                 reasoning_effort_ok: bool = True):
        """model / sampling: defaults are Frontier-Eng's gpt-oss settings (unchanged); NewtonBench passes Qwen3.5's
        (newton/llm_config.py, 2026-12-29). reasoning_effort_ok=False drops a node's reasoning_effort (not a Qwen
        setting)."""
        self.model = model or MODEL
        self.sampling = dict(SAMPLING if sampling is None else sampling)
        self.reasoning_effort_ok = reasoning_effort_ok
        self.bases = [b.rstrip("/") for b in bases]
        self.rr = itertools.cycle(range(len(self.bases)))
        self.down: dict = {}              # base -> time of the last refused connection
        self.lock = threading.Lock()
        self.log_path = log_path

    def chat(self, messages, tools=None, seed=0, role="agent", temperature=None, reasoning_effort=None,
             max_tokens=None, tag="", tool_choice="auto") -> dict:
        body = {"model": self.model, "messages": messages, **self.sampling}
        if temperature is not None:
            body["temperature"] = float(temperature)
        if reasoning_effort and self.reasoning_effort_ok:
            body["reasoning_effort"] = reasoning_effort
        if max_tokens:
            body["max_tokens"] = int(max_tokens)
        if tools:
            body["tools"] = tools
            body["tool_choice"] = tool_choice      # "none": tools listed but disabled (M6, NewtonBench)
        err = None
        for attempt in range(8):
            with self.lock:   # skip servers that refused a connection in the last 120 s (2027-01-02), if any is up
                base = None
                for _ in range(len(self.bases)):
                    b = self.bases[next(self.rr)]
                    if time.time() - self.down.get(b, 0) > 120:
                        base = b
                        break
                base = base or self.bases[next(self.rr)]
            body["seed"] = (seed + 1000003 * attempt) % (2 ** 31)
            t0 = time.time()
            try:
                req = urllib.request.Request(base + "/chat/completions", data=json.dumps(body).encode(),
                                             headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=3600) as f:
                    r = json.load(f)
                ch = r["choices"][0]
                msg = ch["message"]
                out = {"content": msg.get("content") or "", "reasoning": msg.get("reasoning_content")
                       or msg.get("reasoning") or "", "tool_calls": msg.get("tool_calls") or [],
                       "finish_reason": ch.get("finish_reason"), "usage": r.get("usage") or {},
                       "seconds": time.time() - t0, "message": msg}
                self._log(role, tag, out, attempt)
                return out
            except urllib.error.HTTPError as e:
                err = e
                if e.code == 400:            # bad request (e.g. context too long): retrying cannot help
                    detail = e.read().decode(errors="replace")[:300]
                    raise RuntimeError(f"model call rejected (400): {detail}") from e
                time.sleep(5 * (attempt + 1))
            except (urllib.error.URLError, TimeoutError, KeyError, ValueError, ConnectionError,
                    http.client.HTTPException, OSError) as e:
                err = e
                if isinstance(e, (urllib.error.URLError, ConnectionError)) and not isinstance(e, urllib.error.HTTPError):
                    with self.lock:
                        self.down[base] = time.time()
                time.sleep(5 * (attempt + 1))
        raise RuntimeError(f"model call failed after retries: {type(err).__name__}: {str(err)[:300]}")

    def _log(self, role, tag, out, attempt):
        if not self.log_path:
            return
        with self.lock, open(self.log_path, "a") as f:
            f.write(json.dumps({"t": time.time(), "role": role, "tag": tag, "usage": out["usage"],
                                "seconds": round(out["seconds"], 2), "finish": out["finish_reason"],
                                "n_tool_calls": len(out["tool_calls"]), "attempt": attempt}) + "\n")
