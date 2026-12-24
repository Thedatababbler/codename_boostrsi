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
    mod = B.module(t["domain"])
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        r = mod.evaluate_law(req["law"], param_description=mod.PARAM_DESCRIPTION, difficulty=t["difficulty"],
                             law_version=t["version"], judge_model_name="nemotron-ultra",
                             trial_info={"trial_id": "eval"})
    out = {"rmsle": r.get("rmsle"), "symbolic_equivalent": bool(r.get("symbolic_equivalent")),
           "symbolic_msg": (r.get("symbolic_msg") or "")[:300], "error": (r.get("error") or None)}
    sys.stdout.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
