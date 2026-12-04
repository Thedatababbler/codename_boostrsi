"""Local gpt-oss-120b client (vLLM OpenAI-compatible chat API, no key: the local servers are started without one).

Sampling = OpenAI's recommendation for gpt-oss (model card / openai/gpt-oss README: "temperature=1.0 and top_p=1.0"),
reasoning effort at the model's default ("medium"). max_tokens 32768 = the benchmark's own llm default
(frontier_eval/conf/llm/openai_compatible.yaml). Every call is appended to calls.jsonl by the caller (tokens, seconds).
"""
from __future__ import annotations

import json
import threading
import time
import urllib.request

SAMPLING = {"temperature": 1.0, "top_p": 1.0, "max_tokens": 32768, "reasoning_effort": "medium"}
MODEL = "gpt-oss-120b"


class LLM:
    def __init__(self, bases: list[str], timeout: float = 1800.0):
        self.bases = [b.rstrip("/") for b in bases]
        self.timeout = timeout
        self._rr = 0
        self._lock = threading.Lock()

    def chat(self, messages: list[dict], seed: int | None = None, server: int | None = None) -> dict:
        if server is None:
            with self._lock:
                server = self._rr % len(self.bases)
                self._rr += 1
        last = None
        for attempt in range(5):
            # A degenerate sample can fail the server's harmony parsing (HTTP 500); a retry with the same seed would
            # repeat it, so the seed moves on with the attempt.
            body = {"model": MODEL, "messages": messages, **SAMPLING}
            if seed is not None:
                body["seed"] = int(seed) + 1000003 * attempt
            data = json.dumps(body).encode()
            try:
                req = urllib.request.Request(self.bases[server] + "/chat/completions", data=data,
                                             headers={"Content-Type": "application/json"})
                t0 = time.time()
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    out = json.loads(resp.read())
                ch = out["choices"][0]
                msg = ch["message"]
                u = out.get("usage") or {}
                return {"content": msg.get("content") or "",
                        "reasoning": msg.get("reasoning_content") or msg.get("reasoning") or "",
                        "finish_reason": ch.get("finish_reason"), "seconds": time.time() - t0,
                        "usage": {"prompt_tokens": u.get("prompt_tokens", 0),
                                  "completion_tokens": u.get("completion_tokens", 0)}, "server": server}
            except Exception as e:  # noqa: BLE001 - server busy / transient; retried, then raised
                last = e
                time.sleep(5 * (attempt + 1))
        raise RuntimeError(f"llm call failed after retries: {type(last).__name__}: {last}")
