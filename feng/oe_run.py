"""B_oe (user plan 2026-12-03): the benchmark's own OpenEvolve integration (frontier_eval, algorithm=openevolve,
openevolve==0.2.26 defaults), same model and budget (algorithm.iterations=100: 100 evaluated children; the initial
program's evaluation is extra, as in the benchmark).

Settings changed from the benchmark's defaults, and why:
- llm.model / llm.api_base: local gpt-oss-120b, reached through a local recording proxy (tokens per call); the local
  vLLM servers take no key, so llm.api_key is the placeholder string "EMPTY" (not a credential);
- llm.temperature=1.0: the model's recommended sampling (OpenEvolve's top_p default is unset = 1.0 at the server);
- llm.timeout=1800 (benchmark: 60 s): a gpt-oss call with long prompts on shared servers can exceed 60 s;
- algorithm.oe.random_seed=<seed> (OpenEvolve default 42) for the two seeds;
- evaluator timeout = the v1 matrix's per-task value.
Everything else (prompts, islands, diff-based evolution, artifacts in prompts, parallelism) is OpenEvolve's default as
wired by the benchmark.
"""
from __future__ import annotations

import json
import os
import subprocess
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from feng import bench
from feng.llm import MODEL


class _Proxy(BaseHTTPRequestHandler):
    upstreams: list[str] = []
    log_path: Path = None
    lock = threading.Lock()
    rr = [0]

    def log_message(self, *a):  # quiet
        pass

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        with self.lock:
            up = self.upstreams[self.rr[0] % len(self.upstreams)]
            self.rr[0] += 1
        path = self.path[len("/v1"):] if self.path.startswith("/v1") else self.path
        t0 = time.time()
        try:
            req = urllib.request.Request(up + path, data=body, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=3600) as r:
                data, code = r.read(), r.status
        except urllib.error.HTTPError as e:
            data, code = e.read(), e.code
        except Exception as e:  # noqa: BLE001
            data, code = json.dumps({"error": str(e)}).encode(), 502
        try:
            u = json.loads(data).get("usage") or {}
        except Exception:  # noqa: BLE001
            u = {}
        with self.lock, open(self.log_path, "a") as f:
            f.write(json.dumps({"t": t0, "seconds": round(time.time() - t0, 1), "status": code,
                                "prompt_tokens": u.get("prompt_tokens", 0),
                                "completion_tokens": u.get("completion_tokens", 0)}) + "\n")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def run_oe(task: dict, seed: int, out: Path, upstreams: list[str], budget: int = 100) -> dict:
    out = Path(out).resolve()            # frontier_eval runs with cwd = the benchmark repo
    out.mkdir(parents=True, exist_ok=True)
    handler = type("P", (_Proxy,), {"upstreams": upstreams, "log_path": out / "llm_calls.jsonl",
                                    "lock": threading.Lock(), "rr": [0]})
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    port = srv.server_address[1]
    name = "engdesign" if task["conf"] == "engdesign" else "unified"
    cmd = [str(bench.FE / ".venvs" / "frontier-eval-driver" / "bin" / "python"), "-m", "frontier_eval",
           f"task={name}", *task["overrides"], "algorithm=openevolve", f"algorithm.iterations={budget}",
           f"algorithm.oe.evaluator.timeout={task['timeout']}", f"+algorithm.oe.random_seed={seed}",
           f"llm.api_base=http://127.0.0.1:{port}/v1", f"llm.model={MODEL}", "llm.api_key=EMPTY",
           "llm.temperature=1.0", "llm.timeout=1800", f"run.output_dir={out / 'fe'}"]
    t0 = time.time()
    env = dict(os.environ, PYTHONNOUSERSITE="1", PYTHONUTF8="1")
    env.pop("OPENAI_API_KEY", None)
    env.pop("OPENAI_API_BASE", None)
    with open(out / "frontier_eval.log", "w") as lf:
        rc = subprocess.call(cmd, cwd=str(bench.FE), stdout=lf, stderr=subprocess.STDOUT, env=env)
    wall = time.time() - t0
    srv.shutdown()
    return summarize(task, seed, out, rc, wall, budget)


def summarize(task, seed, out: Path, rc: int, wall: float, budget: int = 100) -> dict:
    idx = out / "fe" / "openevolve" / "history" / "index.jsonl"
    progs = [json.loads(line) for line in open(idx)] if idx.exists() else []
    progs.sort(key=lambda p: p["iteration"])
    start = next((p for p in progs if p["parent_id"] is None), None)
    # iteration 0 holds the initial program and its per-island copies (not evaluations of new candidates)
    children = [p for p in progs if p["iteration"] >= 1]
    best, curve, infeas, reasons = None, [], 0, {}
    for p in children:
        m = p["metrics"]
        why = bench.infeasible_reason(m)
        reasons[why or "feasible"] = reasons.get(why or "feasible", 0) + 1
        if bench.feasible(m):
            sc = bench.score(m)
            best = sc if best is None or sc > best else best
        else:
            infeas += 1
        curve.append(best)
    calls = [json.loads(line) for line in open(out / "llm_calls.jsonl")] if (out / "llm_calls.jsonl").exists() else []
    res = {"task": task["id"], "method": "B_oe", "seed": seed, "rc": rc,
           "start": bench.score(start["metrics"]) if start and bench.feasible(start["metrics"]) else None,
           "best": best, "n_eval": len(children), "infeasible": infeas, "reasons": reasons,
           "no_candidate_iterations": budget - len(children),
           "tokens": {"prompt": sum(c["prompt_tokens"] for c in calls),
                      "completion": sum(c["completion_tokens"] for c in calls)},
           "llm_calls": len(calls), "llm_errors": sum(c["status"] != 200 for c in calls),
           "wall_s": wall, "curve": curve}
    (out / "result.json").write_text(json.dumps(res, indent=1))
    return res
