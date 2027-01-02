"""Client for the planner and the failure classifier (gpt-6-luna through the relay used in tau2), 2027-01-02.

Endpoint and key come ONLY from the environment: NEWTON_RELAY_BASE (OpenAI-compatible base URL, e.g.
http://<host>:<port>/v1) and NEWTON_RELAY_KEY. Nothing else is looked for; if either is missing the caller stops.
The key is sent in the Authorization header and never printed, logged or written to a file.

Settings as the tau2 planner (tau/sa/evaluator.py PLANNER_ARGS): temperature 0.6, top_p 0.95, max_tokens 32768,
a seed per call. Every call is cached on disk by (model, messages, settings, seed) - the cache holds the request and
the reply text, not the key. Version check: the model name returned with every call is recorded; if it ever differs
from the first one seen in this output directory, VersionChanged is raised and the run stops.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

MODEL = "gpt-6-luna"
SETTINGS = {"temperature": 0.6, "top_p": 0.95, "max_tokens": 32768}


class VersionChanged(RuntimeError):
    pass


def relay_configured() -> bool:
    return bool(os.environ.get("NEWTON_RELAY_BASE")) and bool(os.environ.get("NEWTON_RELAY_KEY"))


class Relay:
    def __init__(self, out: Path, model: str = MODEL, settings: dict | None = None, cache_only: bool = False):
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.model, self.settings = model, dict(settings or SETTINGS)
        self.cache_only = cache_only
        self.base = (os.environ.get("NEWTON_RELAY_BASE") or "").rstrip("/")
        self._key = os.environ.get("NEWTON_RELAY_KEY") or ""
        if not cache_only and not (self.base and self._key):
            raise SystemExit("NEWTON_RELAY_BASE / NEWTON_RELAY_KEY are not set: the planner and classifier relay is "
                             "needed; stopping (no key is looked for elsewhere).")
        self.cache_path = self.out / "relay_cache.jsonl"
        self.log_path = self.out / "relay_calls.jsonl"
        self.version_path = self.out / "served_versions.json"
        self.lock = threading.Lock()
        self.cache: dict = {}
        if self.cache_path.exists():
            for line in open(self.cache_path):
                try:
                    r = json.loads(line)
                    self.cache[r["key"]] = r["resp"]
                except (json.JSONDecodeError, KeyError):
                    pass
        self.first = json.load(open(self.version_path))["first"] if self.version_path.exists() else None
        self.usage: dict = {}

    def _key_of(self, messages, seed) -> str:
        return hashlib.sha256(json.dumps([self.model, messages, self.settings, int(seed)], sort_keys=True,
                                         ensure_ascii=False).encode()).hexdigest()

    def _check_version(self, served: str | None):
        with self.lock:
            if self.first is None:
                self.first = served
                json.dump({"first": served, "model_requested": self.model, "t": time.time()},
                          open(self.version_path, "w"))
            elif served != self.first:
                (self.out / "VERSION_ABORT.txt").write_text(f"requested {self.model}; first served {self.first!r}, "
                                                            f"now {served!r}\n")
                raise VersionChanged(f"relay served {served!r}, first was {self.first!r}")

    def chat(self, messages: list[dict], role: str, seed: int) -> dict:
        k = self._key_of(messages, seed)
        hit = k in self.cache
        t0 = time.time()
        if hit:
            resp = self.cache[k]
        else:
            if self.cache_only:
                raise RuntimeError("relay: cache miss in cache-only mode")
            body = {"model": self.model, "messages": messages, **self.settings, "seed": int(seed)}
            err = None
            for attempt in range(6):
                try:
                    req = urllib.request.Request(self.base + "/chat/completions", data=json.dumps(body).encode(),
                                                 headers={"Content-Type": "application/json",
                                                          "Authorization": "Bearer " + self._key})
                    with urllib.request.urlopen(req, timeout=1800) as f:
                        r = json.load(f)
                    resp = {"content": r["choices"][0]["message"].get("content") or "",
                            "finish": r["choices"][0].get("finish_reason"), "served": r.get("model"),
                            "usage": r.get("usage") or {}}
                    break
                except urllib.error.HTTPError as e:          # the error body may echo request data, never the key
                    err = f"HTTP {e.code}"
                except Exception as e:  # noqa: BLE001
                    err = type(e).__name__
                time.sleep(min(60, 5 * 2 ** attempt))
            else:
                raise RuntimeError(f"relay call failed after retries ({err})")
            with self.lock:
                self.cache[k] = resp
                with open(self.cache_path, "a") as f:
                    f.write(json.dumps({"key": k, "role": role, "resp": resp}, ensure_ascii=False) + "\n")
        self._check_version(resp.get("served"))
        u = resp.get("usage") or {}
        with self.lock:
            s = self.usage.setdefault(role, {"calls": 0, "new": 0, "prompt_tokens": 0, "completion_tokens": 0})
            s["calls"] += 1
            s["new"] += 0 if hit else 1
            s["prompt_tokens"] += u.get("prompt_tokens") or 0
            s["completion_tokens"] += u.get("completion_tokens") or 0
            with open(self.log_path, "a") as f:
                f.write(json.dumps({"t": time.time(), "role": role, "seed": int(seed), "hit": hit,
                                    "served": resp.get("served"), "finish": resp.get("finish"),
                                    "prompt_tokens": u.get("prompt_tokens"), "completion_tokens":
                                    u.get("completion_tokens"), "seconds": round(time.time() - t0, 2)}) + "\n")
        return {"content": resp["content"], "usage": u, "served": resp.get("served")}
