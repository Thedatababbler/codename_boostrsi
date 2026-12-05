"""The task as tools (design doc 5.2 / section 8 "Tools for the agent"), for one Frontier-Eng task.

- list_task_files / read_task_file: the files the benchmark gives an agent (its agent_files list and constraints),
  English versions only (files whose name ends in _zh-CN are left out); read on demand, in chunks.
- try_run(code, time_limit): runs the benchmark's own evaluation pipeline on the candidate with a short time limit
  and returns only whether it finished in time, the wall time and the tails of stdout / stderr, with every line that
  could carry the score removed (lines naming a score / metric / objective word, and JSON lines); no score, no
  validity flag.
- evaluate(code): the formal evaluation with the task's time limit: feasible or not, score, the evaluator's full
  output (error message, failure summary, the evaluator's own artifacts, non-numeric metrics, stdout / stderr tails),
  wall time. The full raw result is saved for every call.
Each evaluation runs in its own process (feng/sa/evalproc.py); the evaluator is not modified.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import threading
import time
import uuid
from pathlib import Path

from feng import bench

REPO = Path(__file__).resolve().parents[2]
FE = REPO / "third_party" / "Frontier-Engineering"
DRIVER_PY = FE / ".venvs" / "frontier-eval-driver" / "bin" / "python"
SCORE_WORDS = re.compile(r"score|metric|combined|fitness|objective|reward|valid|feasib|makespan|itae|ratio|speed|"
                         r"efficien|gap|error_rate|accuracy|loss|cost|result", re.I)
EVAL_SEM = threading.Semaphore(int(os.environ.get("FENG_SA_EVAL_SLOTS", "16")))


NUM_ASSIGN = re.compile(r"[A-Za-z_][\w .()/-]*\s*[=:]\s*[-+]?(\d|\.\d|inf|nan)", re.I)


def redact(text: str) -> str:
    """Drop every line that could carry the score: lines naming a score-like word, JSON lines, and any
    `name = number` / `name: number` line (task-specific metric names outside the word list)."""
    keep = [ln for ln in (text or "").splitlines()
            if not SCORE_WORDS.search(ln) and not ln.strip().startswith(("{", "["))
            and not NUM_ASSIGN.search(ln)]
    return "\n".join(keep)


def tail(s: str, n: int) -> str:
    s = s or ""
    return s if len(s) <= n else "...[truncated]...\n" + s[-n:]


class TaskEnv:
    def __init__(self, t: dict, work: Path):
        self.t = t
        self.spec = bench.spec_of(t)
        self.dir = Path(self.spec.benchmark_dir)
        self.work = Path(work).resolve()
        self.work.mkdir(parents=True, exist_ok=True)
        self.rel = self.spec.candidate_destination_rel or self.spec.initial_program_rel
        self.suffix = Path(self.spec.initial_program_rel).suffix or ".txt"
        self.start_code = Path(self.spec.initial_program_path).read_text()
        files = [str(f) for f in self.spec.agent_files]
        rels = []
        for f in files:
            p = Path(f)
            r = str(p.relative_to(self.dir)) if p.is_absolute() and str(p).startswith(str(self.dir)) else f
            if re.search(r"_zh-CN\.", r) or r.endswith("_zh-CN"):
                continue
            rels.append(r)
        cpath = Path(self.spec.constraints_path) if self.spec.constraints_path else None
        if cpath is not None and cpath.exists():
            cr = str(cpath.relative_to(self.dir)) if str(cpath).startswith(str(self.dir)) else str(cpath)
            if cr not in rels:
                rels.append(cr)
        self.files = rels
        self.constraints = self.spec.constraints_text or ""

    # ---- task files ---------------------------------------------------------------------------------------------
    def _path(self, rel: str) -> Path | None:
        rel = (rel or "").strip().lstrip("./")
        if rel not in self.files:
            return None
        return self.dir / rel

    def list_task_files(self) -> str:
        out = []
        for r in self.files:
            p = self.dir / r
            if p.is_dir():
                out.append(f"{r}/ (directory: {', '.join(sorted(x.name for x in p.iterdir())[:50])})")
            elif p.exists():
                out.append(f"{r} ({p.stat().st_size} bytes)")
        return "\n".join(out)

    def read_task_file(self, path: str, offset: int = 0, max_chars: int = 20000) -> str:
        p = self._path(path)
        if p is None:
            return f"Error: {path!r} is not one of the task files: {self.files}"
        if p.is_dir():
            return "directory: " + ", ".join(sorted(x.name for x in p.iterdir()))
        txt = p.read_text(errors="replace")
        offset, max_chars = max(0, int(offset or 0)), max(1000, min(int(max_chars or 20000), 40000))
        chunk = txt[offset:offset + max_chars]
        more = len(txt) - (offset + len(chunk))
        return chunk + (f"\n...[{more} more characters; read again with offset={offset + len(chunk)}]" if more > 0
                        else "")

    def statement(self) -> str:
        """The English task statement (Task.md, else README.md) for the base skill's task header."""
        for name in ("Task.md", "README.md"):
            if name in self.files:
                return (self.dir / name).read_text(errors="replace")
        return ""

    # ---- running ------------------------------------------------------------------------------------------------
    def _run(self, code: str, timeout: float, tag: str) -> dict:
        d = self.work / "evals"
        d.mkdir(exist_ok=True)
        uid = f"{tag}_{uuid.uuid4().hex[:8]}"
        cand = d / f"{uid}{self.suffix}"
        cand.write_text(code)
        out = d / f"{uid}.json"
        env = {**os.environ, "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2",
               "NUMEXPR_NUM_THREADS": "2", "VECLIB_MAXIMUM_THREADS": "2", "PYTHONPATH": str(REPO)}
        t0 = time.time()
        with EVAL_SEM:
            t1 = time.time()
            try:
                p = subprocess.run([str(DRIVER_PY), "-m", "feng.sa.evalproc", self.t["id"], str(cand),
                                    str(timeout), str(out)], cwd=str(FE), env=env, capture_output=True, text=True,
                                   timeout=timeout + 600)
            except subprocess.TimeoutExpired as e:
                p = subprocess.CompletedProcess(e.cmd, -9, "", f"evaluation process hung past {timeout + 600} s")
        if out.exists():
            r = json.load(open(out))
        else:
            r = {"metrics": {}, "artifacts": {"error_message": "evaluation process failed: " + tail(p.stderr, 2000)},
                 "seconds": time.time() - t1}
        r["queue_s"], r["wall_s"], r["file"], r["candidate_file"] = t1 - t0, time.time() - t1, str(out), str(cand)
        return r

    def evaluate(self, code: str, tag: str) -> dict:
        r = self._run(code, float(self.t["timeout"]), tag)
        m = r["metrics"]
        r["feasible"] = bench.feasible(m) if m else False
        r["score"] = bench.score(m) if r["feasible"] else None
        r["reason"] = None if r["feasible"] else bench.infeasible_reason(m or None, "")
        if not m:
            r["reason"] = "crash"
        return r

    def try_run(self, code: str, time_limit: float, tag: str) -> dict:
        lim = max(5.0, min(float(time_limit or 60), float(self.t["timeout"])))
        r = self._run(code, lim, tag)
        m, a = r["metrics"], r["artifacts"]
        finished = bool(m) and float(m.get("timeout", 0) or 0) == 0
        rc = m.get("benchmark_returncode") if m else None
        return {"finished": finished, "exit_code": None if rc is None else int(float(rc)),
                "crashed": (not m) or (rc is not None and float(rc) != 0), "time_limit_s": lim, "wall_s": round(float(m.get("runtime_s", r["seconds"])
                                                                                 if m else r["seconds"]), 1),
                "stdout_tail": tail(redact(a.get("benchmark_stdout", "")), 3000),
                "stderr_tail": tail(redact(a.get("benchmark_stderr", "")), 3000), "file": r["file"]}

    @staticmethod
    def eval_report(r: dict, limit: int = 6000) -> str:
        """The evaluator's output as the model sees it (full raw result is in r["file"])."""
        a, m = r["artifacts"], r["metrics"]
        parts = [f"feasible: {r['feasible']}", f"score: {r['score']}", f"wall time: {r['seconds']:.1f} s"]
        if not r["feasible"]:
            parts.append(f"failure: {r['reason']}")
        nums = {k: v for k, v in m.items() if k not in ("combined_score",)}
        if nums:
            parts.append("metrics: " + json.dumps(nums, default=str)[:1500])
        for k in ("error_message", "failure_summary", "metrics_non_numeric", "stdout_json_non_numeric",
                  "readonly_violations", "source_tree_violations"):
            if a.get(k):
                parts.append(f"{k}: {tail(a[k], 1500)}")
        for k, v in a.items():
            if k.startswith("user_artifact::") and k[15:] not in ("error_message", "failure_summary"):
                parts.append(f"{k[15:]}: {tail(str(v), 800)}")
        for k in ("benchmark_stderr", "benchmark_stdout"):
            if a.get(k):
                parts.append(f"{k} (tail): {tail(a[k], 1500)}")
        s = "\n".join(parts)
        return s if len(s) <= limit else s[:limit] + "\n...[truncated]"
