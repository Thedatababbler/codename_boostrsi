"""Evaluate one submitted law with the benchmark's own module.evaluate_law, in a separate process.

stdin: {"task": id, "law": "<def discovered_law ...>", "seed": int}; stdout: one JSON line with the final metrics
only (rmsle, symbolic_equivalent, error) - never the ground-truth formula or the test points. The benchmark draws its
5000 test points from numpy's global generator without a seed; we seed numpy and random first (per task) so that the
score of a law is deterministic. The benchmark code itself is not changed.
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from newton import bench as B  # noqa: E402  (blocks credential loading first)


def main():
    import contextlib
    import io

    import numpy as np
    req = json.loads(sys.stdin.read())
    t = B.parse_task(req["task"])
    np.random.seed(int(req["seed"]) % (2 ** 32))
    random.seed(int(req["seed"]))
    # No judge call (user 2026-12-24: no external model for judging until a key is named). The benchmark's
    # evaluate_law calls modules.common.evaluation.llm_symbolic_equivalence_judge by module-global name; it is
    # replaced in this process by a stub that makes no request and records "not judged". Laws are saved with task
    # and seed so symbolic accuracy can be judged later.
    import socket

    def _no_network(*a, **k):
        raise OSError("network disabled in the NewtonBench evaluation process")
    socket.socket.connect = _no_network         # evaluation needs no network; any request fails before it is sent
    socket.socket.connect_ex = _no_network
    socket.create_connection = _no_network
    import modules.common.evaluation as EV
    EV.llm_symbolic_equivalence_judge = lambda *a, **k: False
    EV.call_llm_api = None
    mod = B.module(t["domain"])
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        r = mod.evaluate_law(req["law"], param_description=mod.PARAM_DESCRIPTION, difficulty=t["difficulty"],
                             law_version=t["version"], judge_model_name="nemotron-ultra",
                             trial_info={"trial_id": "eval"})
    out = {"rmsle": r.get("rmsle"), "symbolic_equivalent": None, "symbolic_msg": "not judged", "error": (r.get("error") or None)}
    sys.stdout.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
